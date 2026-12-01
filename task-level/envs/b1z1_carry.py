"""B1Z1: walk to a table, grasp an upright bottle, carry it to a second table, set it down.

Task definition and success: carry_common. The bottle replaces the cube. A second table
sits 1.20 m along -y, beside the start table. Train with stop_pick and near_goal_stop off
(embodiments/b1z1_carry): either one freezes the base once the bottle is in reach,
and the second walk needs the base. With H2Q_AUTO_CARRY=1 the env drives that walk once
the bottle is held, and H2Q_FROZEN_POLICY hands the goal stance to a place policy, as in
g1d1_carry.
"""
import logging
import math
import os

import torch
from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import (euler_from_quat, quat_apply, quat_from_angle_axis, quat_from_euler_xyz, quat_mul,
                                  quat_rotate_inverse, torch_rand_float)

from .b1z1_base import B1Z1Base
from .b1z1_pickmulti import B1Z1PickMulti
from .carry_common import CarryTask, load_bottle

logger = logging.getLogger(__name__)

GRIP_REWARD_LO = -3.0  # rewards see actions[:, 6] in [GRIP_REWARD_LO, 1]; the rest stay in [-1, 1]


class B1Z1Carry(CarryTask, B1Z1PickMulti):
    MANIFEST = "b1z1_carry"

    def __init__(self, table_height=None, *args, **kwargs):
        cfg = kwargs["cfg"]
        E = cfg["env"]
        if os.environ.get("H2Q_EP_LEN"):
            E["maxEpisodeLength"] = int(os.environ["H2Q_EP_LEN"])
        if os.environ.get("H2Q_NUM_ENVS"):
            # a cap: video and eval ask for fewer and must keep their count
            E["numEnvs"] = min(int(E["numEnvs"]), int(os.environ["H2Q_NUM_ENVS"]))
        self._carry_read_cfg(E)
        self.num_actors = 4
        self.jaw_offset = [float(v) for v in cfg["env"]["carry"].get("jawOffset", [-0.02, 0.0, 0.03])]
        self.ee_rpy_init = [float(v) for v in cfg["env"]["carry"].get("eeGoalRpyInit", [1.5707963, 0.0, 0.0])]
        A = cfg["env"]["carry"].get("autoCarry") or {}
        self.auto_carry = bool(A.get("enabled", False)) or os.environ.get("H2Q_AUTO_CARRY") == "1"
        self.ac_hold_steps = int(A.get("holdSteps", 10))
        self.ac_lost_steps = int(A.get("lostSteps", 5))
        self.ac_turn_wz = float(A.get("turnWz", 0.6))
        self.ac_back_vx = float(A.get("backVx", -0.25))
        self.ac_back_steps = int(A.get("backSteps", 5))
        self.ac_walk_vx = float(A.get("walkVx", 0.4))
        self.ac_hold_wz = float(A.get("holdWz", 0.45))
        self.ac_hold_vx = float(A.get("holdVx", 0.25))
        self.ac_yaw_tol = float(A.get("yawTol", 0.12))
        self.ac_row_y = float(A.get("rowY", -0.80))
        self.ac_align_x = float(A.get("alignX", 0.0))
        self.ac_align_tol = float(A.get("alignTol", 0.05))
        self.ac_align_max = int(A.get("alignMaxSteps", 40))
        self.ac_reach_y = float(A.get("reachY", 0.25))
        self.place_level_hand = bool(A.get("placeLevelHand", True))
        if os.environ.get("H2Q_PLACE_LEVEL_HAND"):
            self.place_level_hand = os.environ["H2Q_PLACE_LEVEL_HAND"] == "1"
        self.place_stand_back = float(os.environ.get("H2Q_PLACE_STAND_BACK", A.get("placeStandBack", 0.0)))
        B1Z1Base.__init__(self, *args, **kwargs)
        self.near_goal_stop = self.cfg["env"].get("near_goal_stop", False)
        self.obj_move_prob = 0.0
        self.table_heights_fix = self.table_top
        self._frozen = self._load_frozen_policy(os.environ.get("H2Q_FROZEN_POLICY"))

    # ------------------------------------------------------- place skill hand-off
    # H2Q_FROZEN_POLICY=<carry checkpoint>: that policy acts until the env reaches the goal
    # stance (auto-carry phase 5), the trained policy acts from there on (as g1d1_carry).
    def place_owned(self):
        return self.ac_phase == 5

    def place_action_dims(self):
        """Action dims that change anything at the goal stance."""
        dead = {7, 8} if self.auto_carry else set()   # _auto_carry_commands drives the base in phase 5
        if self.cfg["env"].get("lockEeOrientation", False):
            dead |= {3, 4, 5}
        return [i for i in range(self.num_actions) if i not in dead]

    def _load_frozen_policy(self, path):
        if not path:
            return None
        assert self.auto_carry, "H2Q_FROZEN_POLICY hands off at auto-carry phase 5; set H2Q_AUTO_CARRY=1"
        ck = torch.load(path, map_location=self.device)
        sd, sp = ck["policy"], ck["state_preprocessor"]
        layers = [(sd[f"net.{i}.weight"].float(), sd[f"net.{i}.bias"].float()) for i in (0, 2, 4, 6)]
        assert layers[0][0].shape[1] == self.num_obs and layers[-1][0].shape[0] == self.num_actions, \
            f"frozen policy {path} does not fit obs {self.num_obs} / actions {self.num_actions}"
        logger.info(f"[b1z1_carry] frozen policy before the goal stance: {path}")
        return {"layers": layers, "mean": sp["running_mean"].float(), "std": sp["running_variance"].float().sqrt(),
                "clip": 5.0, "act_std": sd["log_std_parameter"].float().exp(),
                "sample": os.environ.get("H2Q_FROZEN_SAMPLE", "0") == "1"}

    @torch.no_grad()
    def _frozen_actions(self):
        F = self._frozen
        x = torch.clamp(self.obs_buf, -self.clip_obs, self.clip_obs)
        h = torch.clamp((x - F["mean"]) / (F["std"] + 1e-8), -F["clip"], F["clip"])
        for i, (w, b) in enumerate(F["layers"]):
            h = torch.nn.functional.linear(h, w, b)
            if i < len(F["layers"]) - 1:
                h = torch.nn.functional.elu(h)
        if F["sample"]:
            h = h + F["act_std"] * torch.randn_like(h)
        return h

    def step(self, actions):
        if getattr(self, "_frozen", None) is not None:
            own = self.place_owned()
            self.extras["place_policy_frac"] = own.float().mean().item()
            if not own.all():
                actions = torch.where(own.unsqueeze(1), actions, self._frozen_actions())
        return super().step(actions)

    def _extra_env_settings(self):
        super()._extra_env_settings()
        self.cube_half_size = self.bottle_half_h
        self.cube_size = self.bottle_height

    # ------------------------------------------------------------------ build
    def _create_envs(self):
        self.bottle_asset = load_bottle(self.gym, self.sim, self.bottle_friction)
        B1Z1PickMulti._create_envs(self)
        wsc = os.environ.get("H2Q_WRIST_SELF_COLLISION")
        if bool(int(wsc)) if wsc else self.cfg["env"]["carry"].get("wristSelfCollision", True):
            return
        # The coarse link04 and link06 hulls overlap near the wrist-pitch limit: reaching down
        # at the goal table they press ~0.5 kN on each other, pinning the wrist and the hand.
        # Shapes that share a filter bit do not collide with each other.
        bit = 1 << 3
        for e, h in zip(self.envs, self.robot_handles):
            ranges = self.gym.get_actor_rigid_body_shape_indices(e, h)
            props = self.gym.get_actor_rigid_shape_properties(e, h)
            for name in ("link04", "link06"):
                b = self.gym.find_actor_rigid_body_index(e, h, name, gymapi.DOMAIN_ACTOR)
                for s in range(ranges[b].start, ranges[b].start + ranges[b].count):
                    props[s].filter |= bit
            self.gym.set_actor_rigid_shape_properties(e, h, props)

    def _create_extra(self, env_i):
        e = self.envs[env_i]
        z = self.table_top - self.table_dimz / 2.0
        start = gymapi.Transform()
        start.p = gymapi.Vec3(self.start_xy[0], self.start_xy[1], z)
        th = self.gym.create_actor(e, self.table_asset, start, "table", env_i, 0, 1)
        bottle = gymapi.Transform()
        bottle.p = gymapi.Vec3(self.start_xy[0], self.start_xy[1], self.table_top + self.bottle_half_h)
        ch = self.gym.create_actor(e, self.bottle_asset, bottle, "cube", env_i, 0, 2)
        goal = gymapi.Transform()
        goal.p = gymapi.Vec3(self.goal_xy[0], self.goal_xy[1], z)
        self.gym.create_actor(e, self.table_asset, goal, "goal", env_i, 0, 1)
        self.table_heights[env_i] = self.table_top
        self.init_height[env_i] = self.bottle_half_h
        self.init_quat[env_i] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)
        self.table_handles.append(th)
        self.cube_handles.append(ch)

    def _init_tensors(self):
        super()._init_tensors()
        ar = torch.arange(self.num_envs, device=self.device, dtype=torch.int32)
        root = self._root_states.view(self.num_envs, self.num_actors, self._actor_root_state.shape[-1])
        self._goal_root_states = root[:, 3]
        self._goal_actor_ids = self.num_actors * ar + 3
        self.jaw_offset_t = torch.tensor(self.jaw_offset, device=self.device).repeat(self.num_envs, 1)
        if not hasattr(self, "min_base_obj_dis"):
            self.min_base_obj_dis = torch.full((self.num_envs,), 2.0, device=self.device)
        self._carry_init_buffers()
        N, d = self.num_envs, self.device
        self.ac_phase = torch.zeros(N, dtype=torch.long, device=d)
        self.ac_phase_ctr = torch.zeros(N, dtype=torch.long, device=d)
        self.ac_held_ctr = torch.zeros(N, dtype=torch.long, device=d)
        self.ac_lost_ctr = torch.zeros(N, dtype=torch.long, device=d)
        self.ac_hold_x = torch.zeros(N, device=d)

    # -------------------------------------------------------- CarryTask hooks
    def _bottle_root(self):
        return self._cube_root_states

    def _jaw_point(self):
        return self.ee_pos + quat_apply(self.ee_orn, self.jaw_offset_t)

    def _jaw_forces(self):
        # collapse_fixed_joints merges gripperStator into link06, so stator_idx is -1
        # (the goal table, always 0 N). The fixed jaw's shapes live on link06.
        if not hasattr(self, "_fixed_jaw_idx"):
            self._fixed_jaw_idx = self.gym.find_actor_rigid_body_index(
                self.envs[0], self.robot_handles[0], "link06", gymapi.DOMAIN_ENV)
            assert self._fixed_jaw_idx >= 0
        return torch.stack([torch.norm(self._contact_forces[:, self._fixed_jaw_idx], dim=-1),
                            torch.norm(self._contact_forces[:, self.mover_idx], dim=-1)], 1)

    def _gripper_closed(self):
        return self._grip_cmd() < 0

    def _grip_cmd(self):
        """Gripper sign the jaws follow: the policy's, except at the goal stance once the place
        latch is on (closed until it latches open, open after)."""
        a6 = self.actions[:, 6]
        if not hasattr(self, "grip_latched"):
            return a6
        stance = self.ac_phase == 5
        one = torch.ones_like(a6)
        return torch.where(self.grip_latched & stance, one, torch.where(stance, -one, a6))

    def set_gripper(self):
        # Same targets as B1Z1Base.set_gripper, driven by _grip_cmd. self.actions keeps the
        # policy's own command, which is what the rewards read.
        u = self._grip_cmd().unsqueeze(-1)
        lo, hi = self.dof_limits_lower, self.dof_limits_upper
        if self.num_gripper_dof == 1:
            self.gripper_dof_pos[:] = torch.where(u >= 0, lo[-1].item(), hi[-1].item())
        elif self.num_gripper_dof == 2:
            self.gripper_dof_pos[:, -2] = torch.where(u >= 0, lo[-2].item(), hi[-2].item())
            self.gripper_dof_pos[:, -1] = torch.where(u >= 0, lo[-1].item(), hi[-1].item())
        else:
            raise NotImplementedError

    # ------------------------------------------------------------ auto-carry
    def pre_physics_step(self, action_tensor):
        gp_prev = self.curr_ee_goal_cart.clone()
        ee_goal_cart, ee_goal_orn_quat = super().pre_physics_step(action_tensor)
        if not self.auto_carry:
            return ee_goal_cart, ee_goal_orn_quat
        self._place_hand(gp_prev)
        self._auto_carry_commands()
        ee_goal_cart = quat_apply(self._robot_root_states[:, 3:7], self.curr_ee_goal_cart) + self.arm_base
        return ee_goal_cart, self._place_level_orn(ee_goal_orn_quat)

    def _place_level_orn(self, ee_goal_orn_quat):
        """At the goal stance the body pitches ~0.22 rad nose-down and the IK loses another
        ~0.15 rad low on the table, so a body-fixed wrist goal sets the bottle down at
        bottle_up ~0.86, below uprightMin. Instead, while held, aim the hand so the bottle axis
        is world-vertical; once the jaws latch open, keep that goal."""
        if not self.place_level_hand or not hasattr(self, "grip_latched"):
            return ee_goal_orn_quat
        N, d = self.num_envs, self.device
        if not hasattr(self, "p5_orn"):
            self.p5_orn = torch.zeros(N, 4, device=d)
            self.p5_orn[:, 3] = 1.0
            self.p5_orn_set = torch.zeros(N, dtype=torch.bool, device=d)
        stance = self.ac_phase == 5
        self.p5_orn_set &= stance
        bax = quat_apply(self._bottle_root()[:, 3:7], self._bottle_up_axis)
        z = self._bottle_up_axis
        axis = torch.cross(bax, z, dim=-1)
        s = torch.norm(axis, dim=-1)
        ang = torch.atan2(s, (bax * z).sum(-1))
        axis = torch.where((s > 1e-6).unsqueeze(1), axis / s.clamp(min=1e-6).unsqueeze(1),
                           torch.zeros_like(axis) + torch.tensor([1.0, 0.0, 0.0], device=d))
        corr = quat_from_angle_axis(ang, axis)
        ee = self.ee_orn / torch.norm(self.ee_orn, dim=-1, keepdim=True)
        level = quat_mul(corr, ee)
        aim = stance & ~self.grip_latched & self.bottle_held
        down = aim & (self.carry_height < 0.012)
        level = torch.where(down.unsqueeze(1), ee, level)
        self.p5_orn = torch.where(aim.unsqueeze(1), level, self.p5_orn)
        self.p5_orn_set |= aim
        use = stance & self.p5_orn_set
        return torch.where(use.unsqueeze(1), self.p5_orn, ee_goal_orn_quat)

    def _place_hand(self, gp_prev):
        """At the goal stance, as g1d1_carry._apply_actions:
        1. Before the bottle touches the goal table, keep the gripper closed and steer the hand
           goal xy from its arrival value toward the goal-table centre (the base cannot strafe,
           so the arm takes up the turn-back drift, at most reachY across).
        2. Once touching (on_goal & carry_height < 0.012), hold the goal steady until K steps of
           a6 >= 0 latch the jaws open.
        3. On latch, snap the goal to the current hand, step the fixed jaw off the bottle, and
           floor its height at the release height so a0 < 0 backs straight off."""
        default_k = "2" if getattr(self, "_frozen", None) is not None else "1"
        k = int(os.environ.get("H2Q_PLACE_OPEN_STEPS", default_k))
        if k <= 1:
            return
        N, d = self.num_envs, self.device
        if not hasattr(self, "grip_latched"):
            self.grip_open_ctr = torch.zeros(N, dtype=torch.long, device=d)
            self.grip_latched = torch.zeros(N, dtype=torch.bool, device=d)
            self.p5_xy = torch.zeros(N, 2, device=d)
            self.p5_tgt = torch.zeros(N, 2, device=d)
            self.latch_z = torch.zeros(N, device=d)
        q = self._robot_root_states[:, 3:7]
        stance = self.ac_phase == 5
        err = quat_rotate_inverse(q, self.place_pos - self.bottle_pos)[:, :2]
        err[:, 0] = torch.clamp(err[:, 0], -self.ac_align_tol, self.ac_align_tol + self.place_stand_back)
        err[:, 1] = torch.clamp(err[:, 1], -self.ac_reach_y, self.ac_reach_y)
        self.p5_tgt = torch.where(stance.unsqueeze(1), self.p5_tgt, gp_prev[:, :2] + err)
        self.p5_xy = torch.where(stance.unsqueeze(1), self.p5_xy, gp_prev[:, :2])
        touching = stance & self.on_goal & (self.carry_height < 0.012)
        prev_latched = self.grip_latched & stance
        counting = touching & ~prev_latched
        self.grip_open_ctr = torch.where(counting & (self.actions[:, 6] >= 0.0), self.grip_open_ctr + 1,
                                         torch.zeros_like(self.grip_open_ctr))
        self.grip_latched = prev_latched | (self.grip_open_ctr >= k)
        just_latched = self.grip_latched & ~prev_latched
        pre_latch = stance & ~self.grip_latched
        if pre_latch.any():
            step = torch.clamp(self.p5_tgt - self.p5_xy, -0.01, 0.01)
            self.p5_xy = torch.where((pre_latch & ~touching).unsqueeze(1), self.p5_xy + step, self.p5_xy)
            self.curr_ee_goal_cart[pre_latch, :2] = self.p5_xy[pre_latch]
        hold_on_table = touching & ~self.grip_latched
        if hold_on_table.any():
            self.curr_ee_goal_cart[hold_on_table, 2] = gp_prev[hold_on_table, 2]
        # Once the bottle is down, steering or pushing the hand presses the fixed jaw into it
        # (~1 kN) and the jaw drags it over on release: hold the hand where it is.
        down = pre_latch & (self.carry_height < 0.012)
        if down.any():
            ee_d = quat_rotate_inverse(q, self.ee_pos - self.arm_base)
            g = self.curr_ee_goal_cart
            g[:, :2] = torch.where(down.unsqueeze(1), ee_d[:, :2], g[:, :2])
            g[:, 2] = torch.where(down, torch.maximum(g[:, 2], ee_d[:, 2]), g[:, 2])
            self.p5_xy = torch.where(down.unsqueeze(1), ee_d[:, :2], self.p5_xy)
            self.p5_tgt = torch.where(down.unsqueeze(1), ee_d[:, :2], self.p5_tgt)
        if self.grip_latched.any():
            ee_l = quat_rotate_inverse(q, self.ee_pos - self.arm_base)
            if just_latched.any():
                ez = quat_apply(self.ee_orn, torch.tensor([0.0, 0.0, 1.0], device=d).repeat(N, 1))
                off = quat_rotate_inverse(q, -0.02 * ez)
                self.curr_ee_goal_cart[just_latched] = ee_l[just_latched] + off[just_latched]
                self.latch_z[just_latched] = ee_l[just_latched, 2]
            g = self.curr_ee_goal_cart
            g[:, 2] = torch.where(self.grip_latched, torch.maximum(g[:, 2], self.latch_z), g[:, 2])
            lead = torch.clamp(g - ee_l, -0.06, 0.06)
            self.curr_ee_goal_cart[:] = torch.where(self.grip_latched.unsqueeze(1), ee_l + lead, g)
        self.set_gripper()

    # Phases: 0 policy base (walk in, grasp), 1 back off a step and turn right to face -y
    # (turning in place swings the hip into the start table), 2 walk -y to the goal-table row, 3 turn left back to face +x,
    # 4 step forward or back until the held bottle is over the goal-table centre line, 5 stand
    # (place), 6 hold lost en route: policy base again. B1 drifts another 0.4-0.6 m along -y
    # on the turn back, so the walk stops at y = -0.80. Commands below 0.15 m/s and
    # 0.35 rad/s are zeroed by the walk policy, so yaw and x holds are bang-bang.
    def _auto_carry_commands(self):
        held = self.bottle_held
        one = torch.ones_like(self.ac_held_ctr)
        self.ac_held_ctr = torch.where(held, self.ac_held_ctr + one, torch.zeros_like(one))
        self.ac_lost_ctr = torch.where(held, torch.zeros_like(one), self.ac_lost_ctr + one)
        rs = self._robot_root_states
        yaw = euler_from_quat(rs[:, 3:7])[2]
        yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
        sx, sy = self.start_xy
        half_pi, tol = 0.5 * math.pi, self.ac_yaw_tol
        ex = self.goal_xy[0] + self.ac_align_x - self.place_stand_back - self.bottle_pos[:, 0]
        ph0 = self.ac_phase
        ph = ph0
        en_route = (ph >= 1) & (ph <= 4)
        ph = torch.where(en_route & (self.ac_lost_ctr >= self.ac_lost_steps), torch.full_like(ph, 6), ph)
        ph = torch.where((ph == 0) & (self.ac_held_ctr >= self.ac_hold_steps), torch.full_like(ph, 1), ph)
        ph = torch.where((ph == 1) & (yaw < -half_pi + tol), torch.full_like(ph, 2), ph)
        ph = torch.where((ph == 2) & (rs[:, 1] < sy + self.ac_row_y), torch.full_like(ph, 3), ph)
        ph = torch.where((ph == 3) & (yaw > -tol), torch.full_like(ph, 4), ph)
        aligned = ((ex.abs() < self.ac_align_tol) & (self.ac_phase_ctr >= 4)) | (self.ac_phase_ctr > self.ac_align_max)
        ph = torch.where((ph == 4) & (ph0 == 4) & aligned, torch.full_like(ph, 5), ph)
        changed = ph != ph0
        self.ac_phase_ctr = torch.where(changed, torch.zeros_like(one), self.ac_phase_ctr + one)
        self.ac_hold_x = torch.where(changed & (ph == 5), rs[:, 0], self.ac_hold_x)
        self.ac_phase[:] = ph

        def bang(e, dead, mag):
            return torch.where(e.abs() > dead, torch.sign(e) * mag, torch.zeros_like(e))

        wrap = lambda a: torch.atan2(torch.sin(a), torch.cos(a))
        z = torch.zeros_like(yaw)
        w = self.ac_turn_wz
        face_s = bang(wrap(-half_pi - yaw), 0.08, self.ac_hold_wz)
        face_x = bang(wrap(-yaw), 0.10, self.ac_hold_wz)
        stand_x = bang(self.ac_hold_x - rs[:, 0], 0.04, self.ac_hold_vx)
        latched = getattr(self, "grip_latched", torch.zeros_like(held)) & (ph == 5)
        backing = (ph == 1) & (self.ac_phase_ctr < self.ac_back_steps)
        vx = torch.where(backing, z + self.ac_back_vx,
             torch.where(ph == 2, z + self.ac_walk_vx,
             torch.where(ph == 4, bang(ex, 0.04, self.ac_hold_vx),
             torch.where((ph == 5) & ~latched, stand_x, z))))
        wz = torch.where(ph == 1, z - w,
             torch.where(ph == 2, face_s,
             torch.where(ph == 3, z + w,
             torch.where((ph == 4) | ((ph == 5) & ~latched), face_x, z))))
        drive = (ph >= 1) & (ph <= 5)
        self.commands[:, 0] = torch.where(drive, vx, self.commands[:, 0])
        self.commands[:, 1] = torch.where(drive, z, self.commands[:, 1])
        self.commands[:, 2] = torch.where(drive, wz, self.commands[:, 2])

    # ------------------------------------------------------ pick-env overrides
    def update_roboinfo(self):
        B1Z1PickMulti.update_roboinfo(self)
        if not hasattr(self, "bottle_pos"):
            return
        self.min_base_obj_dis = torch.minimum(self.min_base_obj_dis, self.base_obj_dis)
        self._carry_update()

    def _update_curr_dist(self):
        super()._update_curr_dist()
        if hasattr(self, "bottle_pos"):
            self._carry_update()

    def _reset_table(self, env_ids):
        if len(env_ids) == 0:
            return
        z = self.table_top - self.table_dimz / 2.0
        ident = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)
        self._table_root_states[env_ids, 0] = self.start_xy[0]
        self._table_root_states[env_ids, 1] = self.start_xy[1]
        self._table_root_states[env_ids, 2] = z
        self._table_root_states[env_ids, 3:7] = ident
        self._table_root_states[env_ids, 7:13] = 0.0
        self.table_heights[env_ids] = self.table_top
        self._goal_root_states[env_ids, 0] = self.goal_xy[0]
        self._goal_root_states[env_ids, 1] = self.goal_xy[1]
        self._goal_root_states[env_ids, 2] = z
        self._goal_root_states[env_ids, 3:7] = ident
        self._goal_root_states[env_ids, 7:13] = 0.0

    def _reset_objs(self, env_ids):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        # Table centre: the Z1 folds when its base is closer than 0.60 m to the bottle, and
        # the body must stay clear of the box, so the bottle sits 0.30 m inside the edge.
        self._cube_root_states[env_ids, 0] = self.start_xy[0] + torch_rand_float(-0.02, 0.02, (n, 1), device=self.device).squeeze(1)
        self._cube_root_states[env_ids, 1] = self.start_xy[1] + torch_rand_float(-0.08, 0.08, (n, 1), device=self.device).squeeze(1)
        # 2 mm drop: spawned flush, float error leaves some bottles inside the top and the
        # contact solver flips them on the first step.
        self._cube_root_states[env_ids, 2] = self.table_heights[env_ids] + self.bottle_half_h + 0.002
        # The collision is a 5 cm box under a cylinder visual. Near-square to the robot it
        # fits between the jaws; at 45 deg it is 7 cm across.
        yaw = torch_rand_float(-0.15, 0.15, (n, 1), device=self.device).squeeze(1)
        z = torch.zeros_like(yaw)
        self._cube_root_states[env_ids, 3:7] = quat_from_euler_xyz(z, z, yaw)
        self._cube_root_states[env_ids, 7:13] = 0.0

    def _reset_envs(self, env_ids):
        super()._reset_envs(env_ids)
        if len(env_ids) == 0:
            return
        rpy = torch.tensor(self.ee_rpy_init, device=self.device)
        if self.local_step_counter == 0:
            self.curr_ee_goal_orn_rpy[:] = rpy
        else:
            self.curr_ee_goal_orn_rpy[env_ids] = rpy

    def _reset_env_tensors(self, env_ids):
        B1Z1Base._reset_env_tensors(self, env_ids)
        rid = self._robot_actor_ids[env_ids]
        ids = torch.cat([rid, self._table_actor_ids[env_ids], self._cube_actor_ids[env_ids], self._goal_actor_ids[env_ids]])
        self.gym.set_dof_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self._dof_state),
                                              gymtorch.unwrap_tensor(rid), len(rid))
        self.gym.set_actor_root_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self._root_states),
                                                     gymtorch.unwrap_tensor(ids), len(ids))
        self.lifted_object[env_ids] = 0
        self.curr_height[env_ids] = 0.0
        self.highest_object[env_ids] = -1.0
        self._carry_reset(env_ids)
        self.ac_phase[env_ids] = 0
        self.ac_phase_ctr[env_ids] = 0
        self.ac_held_ctr[env_ids] = 0
        self.ac_lost_ctr[env_ids] = 0
        if hasattr(self, "grip_open_ctr"):
            self.grip_open_ctr[env_ids] = 0
            self.grip_latched[env_ids] = False
            self.p5_xy[env_ids] = 0.0
            self.p5_tgt[env_ids] = 0.0
            self.latch_z[env_ids] = 0.0

    def check_termination(self):
        B1Z1Base.check_termination(self)
        # The base also resets when the hand lags its goal by 0.2 m near the table.
        # Reaching down to a 0.40 m table crosses that gap, so drop only that term.
        r, p, _ = euler_from_quat(self._robot_root_states[:, 3:7])
        fell = (torch.abs(r) > 0.8) | (torch.abs(p) > 0.8) | (self._robot_root_states[:, 2] < 0.1)
        bottle_fall = self._cube_root_states[:, 2] < (self.table_top - 0.05)
        bottle_tip = self.bottle_up < self.tip_reset_up
        self.reset_buf[:] = self.timeout_buf | fell | bottle_fall | bottle_tip

    def render_record(self, mode="rgb_array"):
        cams = getattr(self, "_rendering_camera_handles", None)
        if not cams or not hasattr(self, "place_pos"):
            return None
        for i, cam in enumerate(cams):
            pel = self._robot_root_states[i, :3]
            mid = 0.5 * (pel + self.place_pos[i])
            mid[2] = 0.7
            yq = self.base_yaw_quat[i:i + 1]
            eye = mid + quat_apply(yq, torch.tensor([[0.2, -1.6, 0.55]], device=self.device))[0]
            self.gym.set_camera_location(cam, self.envs[i], gymapi.Vec3(*eye.tolist()), gymapi.Vec3(*mid.tolist()))
        # Without this the renderer draws stale poses: the robot shows up inside the table.
        self.gym.fetch_results(self.sim, True)
        self.gym.step_graphics(self.sim)
        self.gym.render_all_camera_sensors(self.sim)
        imgs = []
        for i, cam in enumerate(cams):
            img = self.gym.get_camera_image(self.sim, self.envs[i], cam, gymapi.IMAGE_COLOR)
            w, h = img.shape
            imgs.append(img.reshape([w, h // 4, 4]))
        return imgs

    # ------------------------------------------------------------ eureka reward
    def _eureka_state(self):
        S = self._carry_reward_state()
        S.update(ee_pos=self._jaw_point(), ee_orn=self.ee_orn, base_yaw_quat=self.base_yaw_quat,
                 robot_base_pos=self._robot_root_states[:, :3], robot_base_vel=self._robot_root_states[:, 7:10],
                 dof_vel=self._dof_vel, actions=self._reward_actions(self.actions),
                 last_actions=self._reward_actions(self.last_actions), commands=self.commands)
        return S

    @staticmethod
    def _reward_actions(a):
        # As g1d1_carry: a holding policy sits well below -1 on the gripper, and clamped at -1
        # a release term reads a constant, so opening (>= 0) is never found.
        out = torch.clamp(a, -1.0, 1.0)
        out[:, 6] = torch.clamp(a[:, 6], GRIP_REWARD_LO, 1.0)
        return out

    def compute_reward(self):
        self.rew_buf[:] = 0.0
        if not hasattr(self, "placed"):
            return
        self._carry_metrics()
        if os.environ.get("EUREKA_REWARD_PATH") or os.environ.get("EUREKA_REWARD_PATHS"):
            try:
                if os.environ.get("EUREKA_PURE_COMPOSE", "1") != "1":
                    raise RuntimeError("B1Z1Carry supports pure composition only")
                comp = self._carry_eureka_reward()
                if not hasattr(self, "_pure_compose_logged"):
                    self._pure_compose_logged = True
                    logger.info(f"[pure_compose] summing {len(self._eureka_reward_fns)} eureka layers")
                if int(self.global_step_counter) % 500 == 0:
                    logger.info(self._carry_behavior_line())
                self.rew_dict = comp
                for k, v in comp.items():
                    self.extras[k] = v.mean()
                    if k not in self.episode_sums:
                        self.episode_sums[k] = torch.zeros(self.num_envs, device=self.device)
                    self.episode_sums[k] += v
                self._stance_grip_neutral()
                self._place_release_reward()
            except Exception as e:
                import traceback
                logger.warning(f"[EurekaReward] {type(e).__name__}: {e}\n{traceback.format_exc()}")
        self.extras["gt_reward"] = self.extras["placed_rate"]
        self.extras["gpt_reward"] = self.rew_buf.mean().item()

    def _stance_grip_neutral(self):
        """At the goal stance the jaws are held shut until touchdown, but the frozen grasp and carry
        layers still pay the gripper command (B1: close_reward, and gripper_closed_reward up to
        a6 = -3), so the policy drives it below -2 and never makes the a6 >= 0 that latches the
        release. Their term dicts do not sum to their totals, so instead of cutting terms by name,
        re-evaluate those layers with a6 = 0 there and use that total."""
        if not self.auto_carry or len(self._eureka_reward_fns) < 2:
            return
        st = self.ac_phase == 5
        if not st.any():
            return
        S = self._eureka_state()
        acts = S["actions"]
        zero = acts.clone()
        zero[:, 6] = 0.0

        def frozen(a):
            S["actions"] = a
            args = [S[n] for n in self._sig_names[:-1]]
            tot = torch.zeros_like(self.rew_buf)
            for fn, prm in zip(self._eureka_reward_fns[:-1], self._eureka_params_list[:-1]):
                tot = tot + fn(*args, prm)[0]
            return tot

        delta = (frozen(zero) - frozen(acts)) * st.float()
        self.rew_buf += delta
        self.extras["place/frozen_grip_neutral"] = delta.mean().item()

    def _place_release_reward(self):
        """As g1d1_carry: once the bottle is on the goal, stop paying the grasp layer to hug it,
        gate open pay on physical touchdown (<1.2 cm), and pay for retreating the open hand."""
        if not self.auto_carry:
            return
        on = self.on_goal
        latched = getattr(self, "grip_latched", torch.zeros_like(on))
        active = on | latched
        if not active.any():
            return
        rd = getattr(self, "rew_dict", None) or {}
        act_f = active.float()
        for key, v in list(rd.items()):
            if not (key.endswith("/reach_reward") or key.endswith("/arm_aim_reward")
                    or key.endswith("/gripper_close_reward")):
                continue
            cut = v * act_f
            self.rew_buf -= cut
            if key in self.episode_sums:
                self.episode_sums[key] -= cut
            kept = v - cut
            rd[key] = kept
            self.extras[key] = kept.mean()
        w_retreat, w_placed, w_open, w_down = 50.0, 150.0, 150.0, 20.0
        params = getattr(self, "_eureka_params_list", None)
        if params:
            p_last = params[-1]
            w_retreat = float(p_last.get("w_retreat", w_retreat))
            w_placed = float(p_last.get("w_placed", w_placed))
            w_open = float(p_last.get("w_open", w_open))
            w_down = float(p_last.get("w_down_action", w_down))
        air_on = on & (self.carry_height >= 0.012) & ~latched
        if air_on.any():
            air_f = air_on.float()
            for key, v in list(rd.items()):
                if key.endswith("/open_action_reward"):
                    cut = v * air_f
                    self.rew_buf -= cut
                    if key in self.episode_sums:
                        self.episode_sums[key] -= cut
                    rd[key] = v - cut
                    self.extras[key] = rd[key].mean()
            self.rew_buf += w_down * -torch.clamp(self.actions[:, 2], -1.0, 1.0) * air_f
        touch = (on & (self.carry_height < 0.012)) | latched
        if touch.any():
            self.rew_buf += 0.5 * w_open * touch.float() * torch.clamp(self.actions[:, 6], 0.0, 1.0)
        rel = on & ~self._gripper_closed()
        if rel.any():
            pre = rel & ~self.placed
            bridge = w_placed * pre.float() * torch.clamp(self.curr_dist / self.clear_dist, 0.0, 1.0)
            ret_dist = w_retreat * pre.float() * torch.clamp(self.curr_dist, 0.0, 0.3) / 0.3
            ret_act = w_retreat * rel.float() * (
                torch.clamp(-self.actions[:, 0], -1.0, 1.0) + 0.5 * torch.clamp(self.actions[:, 2], -1.0, 1.0))
            bonus = bridge + ret_dist + ret_act
            self.rew_buf += bonus
            self.extras["place/retreat_before_placed"] = bonus.mean().item()
