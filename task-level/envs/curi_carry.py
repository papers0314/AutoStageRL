"""CURI: drive to a table, grasp an upright bottle, carry it to a second table, set it down.

Task definition and success: carry_common. The bottle replaces the cube. Both tops live in
one table asset (the pick env's root tensor is three actors). Train with stop_pick and
near_goal_stop off (embodiments/curi_carry): either one freezes the base while the bottle
is in the hand. With H2Q_AUTO_CARRY=1 the env drives the walk once the bottle is held,
and H2Q_FROZEN_POLICY hands the goal stance to a place policy, as in g1d1_carry.

Phase 0 still cuts the base inside baseObjectDisThreshold while the bottle is not held.
That is the lift task's chest stop. A held bottle sits inside that distance, so the cut
does not apply then, and auto-carry overwrites the commands on the way to the goal.
"""
import math
import os

import numpy as np
import torch
from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import quat_apply, quat_from_euler_xyz, quat_rotate_inverse, to_torch, torch_rand_float

from .carry_common import CarryTask, load_bottle, load_tables
from .curi_pickmulti import ARM7, CURIPickMulti, JAW_BOX, get_euler_xyz, logger

GRIP_REWARD_LO = -3.0  # rewards see actions[:, 6] in [GRIP_REWARD_LO, 1]; the rest stay in [-1, 1]


class CURICarry(CarryTask, CURIPickMulti):
    MANIFEST = "curi_carry"

    def __init__(self, cfg, *args, **kwargs):
        E = cfg["env"]
        self._carry_read_cfg(E)
        E["cubeSize"] = self.bottle_height
        E["tableTopRange"] = [self.table_top, self.table_top]
        A = E["carry"].get("autoCarry") or {}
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
        self.ac_reach_y = float(A.get("reachY", 0.40))
        self.place_stand_back = float(os.environ.get("H2Q_PLACE_STAND_BACK", A.get("placeStandBack", 0.0)))
        # During the drive (phases 1-4) the env holds the hand at the pose where the
        # route started and keeps the jaws closed. armHoldLift adds a raise; 0.12 m
        # pulls a weak grasp apart. H2Q_CARRY_ARM_HOLD=0 leaves the arm to
        # the policy.
        hold_flag = os.environ.get("H2Q_CARRY_ARM_HOLD")
        if hold_flag == "0":
            self.carry_arm_hold = False
        elif hold_flag == "1":
            self.carry_arm_hold = True
        else:
            self.carry_arm_hold = bool(A.get("armHold", False))
        self.carry_arm_lift = float(A.get("armHoldLift", 0.12))
        # 1.0 is the scripted route speed. A slower drive can outlast the 300-step episode.
        self.carry_drive_scale = float(os.environ.get("H2Q_CARRY_DRIVE_SCALE") or A.get("driveScale", 1.0))
        self.lock_ee_orn = bool(E.get("lockEeOrientation", True))
        self.goal_table_clear = float(E.get("armGoalTableClearance", 0.03))
        C = E["carry"]
        self.arm_tuck_x = float(C.get("armTuckX", 0.45))
        self.arm_tuck_z = float(C.get("armTuckZ", 1.10))
        # Hover above the cap until the goal is lined up. H2Q_CAP_GUARD=1 forces it
        # on and =0 forces it off; otherwise the yaml capGuard key decides.
        flag = os.environ.get("H2Q_CAP_GUARD")
        if flag == "1":
            self.cap_guard = True
        elif flag == "0":
            self.cap_guard = False
        else:
            self.cap_guard = bool(C.get("capGuard", False))
        self.cap_guard_r = float(C.get("capGuardR", 0.15))
        self.cap_guard_xy = float(C.get("capGuardXY", 0.025))
        z_env = os.environ.get("H2Q_CAP_GUARD_Z")
        self.cap_guard_z = float(z_env) if z_env else float(C.get("capGuardZ", 0.20))
        # Base drive before the hold: face the bottle and stop at a stance the arm reaches.
        # H2Q_AUTO_APPROACH=1 forces it on and =0 forces it off.
        P = C.get("autoApproach") or {}
        flag = os.environ.get("H2Q_AUTO_APPROACH")
        self.auto_approach = (flag == "1") if flag in ("0", "1") else bool(P.get("enabled", False))
        self.ap_stand_x = float(os.environ.get("H2Q_APPROACH_X") or P.get("standX", 0.80))
        self.ap_off_y = float(os.environ.get("H2Q_APPROACH_Y") or P.get("offY", 0.0))
        self.ap_vx = float(P.get("maxVx", 0.4))
        self.ap_wz = float(P.get("maxWz", 0.6))
        self.ap_wz_min = float(os.environ.get("H2Q_APPROACH_WZMIN") or P.get("minWz", 0.35))
        if self.auto_carry and not os.environ.get("H2Q_EP_LEN"):
            E["maxEpisodeLength"] = max(int(E["maxEpisodeLength"]), int(A.get("episodeLength", 0)))
        # Run 1 trained approach and grasp with PhysX contact_offset 0.005 (carry/place: 0.001).
        if os.environ.get("H2Q_CONTACT_OFFSET"):
            cfg["sim"]["physx"]["contact_offset"] = float(os.environ["H2Q_CONTACT_OFFSET"])
        super().__init__(cfg, *args, **kwargs)
        r_env = os.environ.get("H2Q_REACH_R")
        r = float(r_env) if r_env else float(C.get("reachRadius", 0.0))
        if r > 0:
            self.reach_radius = r
        self._frozen = self._load_frozen_policy(os.environ.get("H2Q_FROZEN_POLICY"))

    # ------------------------------------------------------- place skill hand-off
    def place_owned(self):
        return self.ac_phase == 5

    def place_action_dims(self):
        """Action dims that change anything at the goal stance."""
        dead = set()
        if self.lock_ee_orn:
            dead |= {3, 4, 5}
        if self.auto_carry:
            dead |= {7, 8}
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
        logger.info(f"[curi_carry] frozen policy before the goal stance: {path}")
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

    # ------------------------------------------------------------------ build
    def _set_finger_friction(self, robot, friction):
        names = self.gym.get_asset_rigid_body_names(robot)
        ranges = self.gym.get_asset_rigid_body_shape_indices(robot)
        props = self.gym.get_asset_rigid_shape_properties(robot)
        want = {"panda_right_leftfinger", "panda_right_rightfinger"}
        n = 0
        for i, name in enumerate(names):
            if name not in want:
                continue
            span = ranges[i]
            for s in range(span.start, span.start + span.count):
                props[s].friction = float(friction)
                n += 1
        assert n > 0, "right finger collision shapes not found"
        self.gym.set_asset_rigid_shape_properties(robot, props)
        print(f"[curi_carry] right-finger shapes={n} friction={friction:g}", flush=True)

    def _create_envs(self):
        # Thin tops, both in one asset, so the root tensor stays three actors.
        self.table_dims = gymapi.Vec3(0.60, 1.00, 0.04)
        assert abs(self.table_xy[0] - 0.60) < 1e-6 and abs(self.table_xy[1] - 1.00) < 1e-6
        assert abs(self.goal_xy[0] - self.start_xy[0]) < 1e-6
        assert abs((self.goal_xy[1] - self.start_xy[1]) - (-1.20)) < 1e-6
        E = self.cfg["env"]
        A = E["asset"]
        tl = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        root = A["assetRoot"] if os.path.isabs(A["assetRoot"]) else os.path.join(tl, A["assetRoot"])
        o = gymapi.AssetOptions()
        o.collapse_fixed_joints = False
        o.replace_cylinder_with_capsule = True
        o.flip_visual_attachments = True
        o.fix_base_link = False
        o.density = 0.001
        o.armature = 0.01
        o.thickness = float(E.get("shapeThickness", 0.01))
        o.default_dof_drive_mode = 3
        o.disable_gravity = False
        o.angular_damping = 0.0
        o.linear_damping = 0.0
        o.max_angular_velocity = 1000.0
        o.max_linear_velocity = 1000.0
        robot = self.gym.load_asset(self.sim, root, A["assetFileRobot"], o)
        assert robot is not None, f"failed to load {root}/{A['assetFileRobot']}"
        # The bottle slides along the finger pads. At a 5 cm pinch, the
        # squeeze is still on when the hold check drops, so the pads are set
        # stickier than the bottle.
        mu = float(E["carry"].get("fingerFriction", 4.0))
        self._set_finger_friction(robot, mu)
        self.dof_names = list(self.gym.get_asset_dof_names(robot))
        self.num_dofs = len(self.dof_names)
        self.num_robot_bodies = self.gym.get_asset_rigid_body_count(robot)
        props = self.gym.get_asset_dof_properties(robot)
        self.dof_lower = to_torch(props["lower"], device=self.device)
        self.dof_upper = to_torch(props["upper"], device=self.device)
        self.dof_effort = to_torch(props["effort"], device=self.device)
        self.arm_list = [self.dof_names.index(n) for n in ARM7]
        self.rarm_idx = torch.tensor(self.arm_list, device=self.device, dtype=torch.long)
        self.fing = [self.dof_names.index("panda_right_finger_joint1"),
                     self.dof_names.index("panda_right_finger_joint2")]
        self.wp_idx = self.dof_names.index("waist_pitch_joint") if "waist_pitch_joint" in self.dof_names else None
        self.kd_leg = torch.tensor([0.0, 0.0, 0.0], device=self.device)
        self.kp_arm = torch.full((7,), self.arm_kp, device=self.device)
        self.kd_arm = torch.full((7,), self.arm_kd, device=self.device)
        G = E.get("gripper", {})
        self.grip_close_q = float(G.get("closeTarget", 0.0))
        for i, n in enumerate(self.dof_names):
            if "finger" in n:
                props["driveMode"][i] = 1
                props["stiffness"][i] = float(G.get("kp", 800.0))
                props["damping"][i] = float(G.get("kd", 100.0))
                props["effort"][i] = float(G.get("effort", 20.0))
            elif "wheel" in n:
                props["driveMode"][i] = 3
                props["stiffness"][i] = 0.0
                props["damping"][i] = 0.0
            elif n.startswith("panda_right_joint") or n.startswith("panda_left_joint"):
                props["driveMode"][i] = 1
                props["stiffness"][i] = self.arm_kp
                props["damping"][i] = self.arm_kd
            else:
                props["driveMode"][i] = 1
                props["stiffness"][i] = 2000.0
                props["damping"][i] = 80.0

        table = load_tables(self.gym, self.sim, float(E.get("tableFriction", 0.5)))
        cube = load_bottle(self.gym, self.sim, self.bottle_friction)
        sp = float(E.get("envSpacing", 5.0))
        lower, upper = gymapi.Vec3(-sp, -sp, 0.0), gymapi.Vec3(sp, sp, sp)
        per_row = int(np.sqrt(self.num_envs))
        rp = gymapi.Transform()
        rp.p = gymapi.Vec3(*self.robot_start_pose)
        z = self.table_top - self.table_dims.z / 2.0
        tp = gymapi.Transform()
        tp.p = gymapi.Vec3(self.start_xy[0], self.start_xy[1], z)
        cp = gymapi.Transform()
        cp.p = gymapi.Vec3(self.start_xy[0], self.start_xy[1], self.table_top + self.bottle_half_h)
        self.envs = []
        for i in range(self.num_envs):
            e = self.gym.create_env(self.sim, lower, upper, per_row)
            r = self.gym.create_actor(e, robot, rp, "curi", i, 1, 0)
            self.gym.set_actor_dof_properties(e, r, props)
            self.gym.create_actor(e, table, tp, "table", i, 0, 1)
            self.gym.create_actor(e, cube, cp, "cube", i, 0, 2)
            self.envs.append(e)
        self.rec_cam = None
        if self.record_video:
            n_rec = max(1, min(int(os.environ.get("H2Q_RECORD_ENVS", "1")), self.num_envs))
            self.rec_wh = tuple(int(v) for v in os.environ.get("H2Q_RECORD_TILE", "640x480").split("x"))
            cp_ = gymapi.CameraProperties()
            cp_.width, cp_.height = self.rec_wh
            self.rec_cam = [self.gym.create_camera_sensor(self.envs[i], cp_) for i in range(n_rec)]
        self.pad_body = self.gym.find_actor_rigid_body_index(self.envs[0], 0, "panda_right_hand", gymapi.DOMAIN_ENV)
        self.torso_body = self.gym.find_actor_rigid_body_index(self.envs[0], 0, "summit_xls_base_link", gymapi.DOMAIN_ENV)
        assert self.pad_body >= 0 and self.torso_body >= 0
        self.sh_body = self.gym.find_actor_rigid_body_index(self.envs[0], 0, "panda_right_link0", gymapi.DOMAIN_ENV)
        self.finger_bodies = [self.gym.find_actor_rigid_body_index(self.envs[0], 0, n, gymapi.DOMAIN_ENV)
                              for n in ("panda_right_leftfinger", "panda_right_rightfinger")]
        assert self.sh_body >= 0 and min(self.finger_bodies) >= 0
        bnames = list(self.gym.get_actor_rigid_body_names(self.envs[0], 0))
        bprops = self.gym.get_actor_rigid_body_properties(self.envs[0], 0)
        arm_b = [i for i, n in enumerate(bnames) if "panda_right" in n]
        self.arm_bodies = torch.tensor(arm_b, device=self.device, dtype=torch.long)
        self.arm_mass = torch.tensor([bprops[i].mass for i in arm_b], device=self.device)
        self.arm_com = torch.tensor([[bprops[i].com.x, bprops[i].com.y, bprops[i].com.z] for i in arm_b],
                                    device=self.device)
        print(f"[curi] gravity-comp bodies: {[bnames[i] for i in arm_b]} total mass {float(self.arm_mass.sum()):.3f} kg")

    def _init_tensors(self):
        super()._init_tensors()
        self.init_height[:] = self.bottle_half_h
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
        return self.ee_pos

    def _jaw_forces(self):
        """Per-finger force, counted only while the bottle centre is inside JAW_BOX.

        Raw finger contact also includes the table and climbs into the kN range. Those
        readings are not a hold. Outside the box both jaws read 0.
        """
        lc = quat_rotate_inverse(self.ee_orn, self.bottle_pos - self.ee_pos)
        # A real squeeze sits 2-3 cm off along the pad, so the lift
        # task's 1.5 cm cut reported 0 N. At a 5 cm pinch the same squeeze is
        # still on when the centre is about 4 cm off and the pad is 0.10 m from
        # the centre. 5 cm across the pad and 2.5 cm across the gap keep that.
        x_lim = 0.050
        y_lim = 0.025
        z_lim = max(JAW_BOX[2], self.bottle_half_h)
        in_jaw = (lc[:, 0].abs() <= x_lim) & (lc[:, 1].abs() <= y_lim) & (lc[:, 2].abs() <= z_lim)
        f = torch.stack([torch.norm(self._cf[:, b], dim=-1) for b in self.finger_bodies], 1)
        return f * in_jaw.unsqueeze(1).float()

    def _gripper_closed(self):
        return self.gripper_close

    # -------------------------------------------------------------- actions
    def _apply_actions(self, actions):
        if getattr(self, "_frozen", None) is not None:
            own = self.place_owned()
            self.extras["place_policy_frac"] = own.float().mean().item()
            if not own.all():
                actions = torch.where(own.unsqueeze(1), actions, self._frozen_actions())
        actions = actions.clone()
        if self.lock_ee_orn:
            actions[:, 3:6] = 0.0
        # On the drive, drop the arm command before it moves the hand. A full
        # opposing command is 2 cm, the same as the hold correction, so the lift
        # never finished and the base was held still (held_ep 59%, stance
        # 0.2%). The reward still sees the policy command.
        routed = actions
        hold = None
        if self.carry_arm_hold and hasattr(self, "carry_goal_set"):
            hold = self.carry_goal_set & (self.ac_phase >= 1) & (self.ac_phase <= 4)
            if hold.any():
                routed = actions.clone()
                routed[hold, 0:6] = 0.0
        gp_prev = self.goal_pos.clone()
        super()._apply_actions(routed)
        if hold is not None and hold.any():
            self.actions[:] = actions
        self._place_hand(gp_prev)
        self._goal_table_floor()
        self._cap_guard()
        self._phase0_stop()
        if self.auto_approach:
            self._auto_approach_commands()
        if self.auto_carry:
            self._auto_carry_commands()
        self._center_close()
        self._carry_route_hold()

    def _center_close(self):
        """Do not close, and do not keep driving the hand, until the jaws are centred.

        Closing while the pad is only near the bottle shoves it across the table.
        Close only once the centre is between the fingers, then park the hand goal
        on the pad.
        The policy action is unchanged, so a reward still sees the close command.
        """
        if not hasattr(self, "bottle_pos") or not hasattr(self, "ac_phase"):
            return
        if not hasattr(self, "grasp_shut"):
            self.grasp_shut = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        lc = quat_rotate_inverse(self.ee_orn, self.bottle_pos - self.ee_pos)
        centered = (lc[:, 0].abs() <= 0.012) & (lc[:, 1].abs() <= 0.010) \
            & (lc[:, 2] > 0.04) & (lc[:, 2] < 0.08)
        phase0 = self.ac_phase == 0
        want = self.gripper_close
        keep = self.grasp_shut & want
        allow = (~phase0) | centered | keep | self.bottle_held
        self.gripper_close = want & allow
        self.grasp_shut = phase0 & self.gripper_close & (centered | self.grasp_shut)
        # Freeze the goal where the grasp latched. Copying the goal onto the pad
        # every step lets the bottle push the hand aside.
        if not hasattr(self, "grasp_goal"):
            self.grasp_goal = torch.zeros(self.num_envs, 3, device=self.device)
            self.grasp_goal_set = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        pel = self._robot_root_states[:, :3]
        ee_l = quat_rotate_inverse(self.base_yaw_quat, self.ee_pos - pel)
        just = self.grasp_shut & ~self.grasp_goal_set
        self.grasp_goal[just] = ee_l[just]
        self.grasp_goal_set = self.grasp_shut
        if self.grasp_shut.any():
            self.goal_pos[self.grasp_shut] = self.grasp_goal[self.grasp_shut]

    def _carry_route_hold(self):
        """Phases 1-4: ease the hand to the lifted grasp pose and keep the jaws shut.

        Runs after _center_close, which only parks the hand during phase 0. The policy
        action is left as commanded, so the reward still sees it. Phase 5 (place) and
        phase 6 (hold lost) are not touched.
        """
        if not self.carry_arm_hold or not hasattr(self, "carry_goal_set"):
            return
        m = self.carry_goal_set & (self.ac_phase >= 1) & (self.ac_phase <= 4)
        if not m.any():
            return
        step = torch.clamp(self.carry_goal - self.goal_pos, -0.02, 0.02)
        self.goal_pos[m] = (self.goal_pos + step)[m]
        self.gripper_close[m] = True

    def _phase0_stop(self):
        """Lift chest stop, only while the policy is driving and the bottle is not held.

        base_obj_dis of a held bottle is the grasp distance, inside 1.00 m. Cutting there
        would freeze the carry. Phases 1-5 are overwritten by _auto_carry_commands.
        """
        if not hasattr(self, "ac_phase"):
            return
        policy = (self.ac_phase == 0) | (self.ac_phase == 6)
        stop = policy & (~self.bottle_held) & (self.base_obj_dis < self.base_object_distace_threshold)
        self.commands[:, 0] = torch.where(stop, torch.zeros_like(self.commands[:, 0]), self.commands[:, 0])
        self.commands[:, 2] = torch.where(stop, torch.zeros_like(self.commands[:, 2]), self.commands[:, 2])

    def _auto_approach_commands(self):
        """While the policy owns the base (phase 0 or 6), the env drives it instead.

        The spawn yaw is random to 0.8 rad and the base cannot sidestep. A scripted
        forward walk left 34 of 64 bases 1.38 m out, past arm reach.
        Turn so the bottle sits offY across from the base, walk until it is standX
        ahead, then hold. A held bottle keeps the base still until auto-carry takes it.
        """
        if not hasattr(self, "ac_phase") or not hasattr(self, "bottle_pos"):
            return
        pel = self._robot_root_states[:, :3]
        loc = quat_rotate_inverse(self.base_yaw_quat, self.bottle_pos - pel)
        bear = torch.atan2(loc[:, 1] - self.ap_off_y, loc[:, 0].clamp(min=0.05))
        # Below about 0.3 rad/s the chassis servo stalls.
        wz = torch.sign(bear) * torch.clamp(1.5 * bear.abs(), self.ap_wz_min, self.ap_wz)
        wz = torch.where(bear.abs() < 0.02, torch.zeros_like(wz), wz)
        ex = loc[:, 0] - self.ap_stand_x
        vx = torch.clamp(1.0 * ex, -0.25, self.ap_vx)
        vx = torch.where(ex.abs() < 0.02, torch.zeros_like(vx), vx)
        vx = torch.where(bear.abs() < 0.15, vx, torch.zeros_like(vx))
        held = self.bottle_held
        vx = torch.where(held, torch.zeros_like(vx), vx)
        wz = torch.where(held, torch.zeros_like(wz), wz)
        own = (self.ac_phase == 0) | (self.ac_phase == 6)
        self.commands[:, 0] = torch.where(own, vx, self.commands[:, 0])
        self.commands[:, 1] = torch.where(own, torch.zeros_like(vx), self.commands[:, 1])
        self.commands[:, 2] = torch.where(own, wz, self.commands[:, 2])

    def _goal_table_floor(self):
        """The pick floor only covers the start table. Keep the pad above the goal top too."""
        pel = self._robot_root_states[:, :3]
        gw = pel + quat_apply(self.base_yaw_quat, self.goal_pos)
        off = torch.tensor([self.goal_xy[0] - self.start_xy[0], self.goal_xy[1] - self.start_xy[1]],
                           device=self.device)
        gp = self._table_root_states[:, :2] + off
        over = ((gw[:, 0] - gp[:, 0]).abs() <= 0.5 * self.table_xy[0] + 0.05) & \
               ((gw[:, 1] - gp[:, 1]).abs() <= 0.5 * self.table_xy[1] + 0.05)
        zf = self.table_top + self.goal_table_clear - pel[:, 2]
        at_floor = over & (self.goal_pos[:, 2] < zf)
        self.goal_pos[:, 2] = torch.where(at_floor, zf, self.goal_pos[:, 2])
        self.goal_clamped |= at_floor

    def _cap_guard(self):
        """Keep the hand above the cap until the pad is lined up over the bottle.

        The goal alone is not enough. With this
        guard on, still swept the pad within 0.10 m of the bottle while it was
        more than 2.5 cm off to the side. While approaching, if either the goal
        or the pad is within capGuardR sideways but more than capGuardXY off,
        the goal is held at least capGuardZ above the bottle centre. Once the
        pad and the goal are both over the bottle, a pinch can descend.
        """
        if not getattr(self, "cap_guard", False) or not hasattr(self, "ac_phase"):
            return
        if not hasattr(self, "bottle_pos"):
            return
        active = (self.ac_phase == 0) & (~self.bottle_held)
        pel = self._robot_root_states[:, :3]
        gw = pel + quat_apply(self.base_yaw_quat, self.goal_pos)
        dxy_goal = torch.norm(gw[:, :2] - self.bottle_pos[:, :2], dim=-1)
        dxy_pad = torch.norm(self.ee_pos[:, :2] - self.bottle_pos[:, :2], dim=-1)
        off = ((dxy_goal < self.cap_guard_r) & (dxy_goal > self.cap_guard_xy)) | (
            (dxy_pad < self.cap_guard_r) & (dxy_pad > self.cap_guard_xy))
        z_min = self.bottle_pos[:, 2] + self.cap_guard_z - pel[:, 2]
        lift = active & off & (self.goal_pos[:, 2] < z_min)
        self.goal_pos[:, 2] = torch.where(lift, z_min, self.goal_pos[:, 2])

    def _place_hand(self, gp_prev):
        """At the goal stance, as g1d1_carry, with B1's pre-touch xy steer.

        The base cannot sidestep, so before touchdown the hand goal steps toward the goal
        centre (at most reachY across, and placeStandBack short in x). Once the bottle is
        down the hand holds still. K steps of a6 >= 0 then latch the jaws open and the
        hand may back off without dropping through the top.
        """
        default_k = "2" if getattr(self, "_frozen", None) is not None else "1"
        k = int(os.environ.get("H2Q_PLACE_OPEN_STEPS", default_k))
        if k <= 1 or not self.auto_carry:
            return
        N, d = self.num_envs, self.device
        if not hasattr(self, "grip_latched"):
            self.grip_open_ctr = torch.zeros(N, dtype=torch.long, device=d)
            self.grip_latched = torch.zeros(N, dtype=torch.bool, device=d)
            self.p5_xy = torch.zeros(N, 2, device=d)
            self.p5_tgt = torch.zeros(N, 2, device=d)
            self.latch_z = torch.zeros(N, device=d)
        q = self.base_yaw_quat
        pel = self._robot_root_states[:, :3]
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
            self.goal_pos[pre_latch, :2] = self.p5_xy[pre_latch]
        hold_on_table = touching & ~self.grip_latched
        if hold_on_table.any():
            self.goal_pos[hold_on_table, 2] = gp_prev[hold_on_table, 2]
        down = pre_latch & (self.carry_height < 0.012)
        if down.any():
            ee_d = quat_rotate_inverse(q, self.ee_pos - pel)
            g = self.goal_pos
            g[:, :2] = torch.where(down.unsqueeze(1), ee_d[:, :2], g[:, :2])
            g[:, 2] = torch.where(down, torch.maximum(g[:, 2], ee_d[:, 2]), g[:, 2])
            self.p5_xy = torch.where(down.unsqueeze(1), ee_d[:, :2], self.p5_xy)
            self.p5_tgt = torch.where(down.unsqueeze(1), ee_d[:, :2], self.p5_tgt)
        if self.grip_latched.any():
            ee_l = quat_rotate_inverse(q, self.ee_pos - pel)
            if just_latched.any():
                self.goal_pos[just_latched] = ee_l[just_latched]
                self.latch_z[just_latched] = ee_l[just_latched, 2]
            g = self.goal_pos
            g[:, 2] = torch.where(self.grip_latched, torch.maximum(g[:, 2], self.latch_z), g[:, 2])
            lead = torch.clamp(g - ee_l, -0.06, 0.06)
            self.goal_pos[:] = torch.where(self.grip_latched.unsqueeze(1), ee_l + lead, g)
        self.gripper_close[:] = torch.where(
            self.grip_latched, torch.zeros_like(self.gripper_close),
            torch.where(stance, torch.ones_like(self.gripper_close), self.gripper_close))

    # Phases follow b1z1_carry: 0 policy base, 1 back off and turn right, 2 walk -y,
    # 3 turn left to face +x, 4 step until the bottle is placeStandBack short of the goal
    # centre, 5 stand, 6 hold lost: policy base again. The base cannot sidestep.
    def _auto_carry_commands(self):
        held = self.bottle_held
        one = torch.ones_like(self.ac_held_ctr)
        self.ac_held_ctr = torch.where(held, self.ac_held_ctr + one, torch.zeros_like(one))
        self.ac_lost_ctr = torch.where(held, torch.zeros_like(one), self.ac_lost_ctr + one)
        rs = self._robot_root_states
        yaw = get_euler_xyz(rs[:, 3:7])[2]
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
        if self.carry_arm_hold:
            # Snapshot the base-frame hand goal at the moment the drive starts, and
            # raise it so the bottle sits armHoldLift above the table.
            start = changed & (ph0 == 0) & (ph == 1)
            if start.any():
                if not hasattr(self, "carry_goal"):
                    self.carry_goal = torch.zeros(self.num_envs, 3, device=self.device)
                    self.carry_goal_set = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                g = self.goal_pos.clone()
                g[:, 2] = g[:, 2] + torch.clamp(self.carry_arm_lift - self.carry_height, min=0.0)
                g = torch.max(torch.min(g, self.goal_hi), self.goal_lo)
                self.carry_goal[start] = g[start]
                self.carry_goal_set[start] = True
        self.ac_phase_ctr = torch.where(changed, torch.zeros_like(one), self.ac_phase_ctr + one)
        self.ac_hold_x = torch.where(changed & (ph == 5), rs[:, 0], self.ac_hold_x)
        self.ac_phase[:] = ph

        def bang(e, dead, mag):
            return torch.where(e.abs() > dead, torch.sign(e) * mag, torch.zeros_like(e))

        def wrap(a):
            return torch.atan2(torch.sin(a), torch.cos(a))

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
        vx = vx * self.carry_drive_scale
        wz = wz * self.carry_drive_scale
        self.commands[:, 0] = torch.where(drive, vx, self.commands[:, 0])
        self.commands[:, 1] = torch.where(drive, z, self.commands[:, 1])
        self.commands[:, 2] = torch.where(drive, wz, self.commands[:, 2])

    def _resolve_pending_goals(self):
        m = self.goal_pending.clone()
        super()._resolve_pending_goals()
        # The seed pose holds the pad 0.86 m ahead, at the bottle. Driving in with that
        # goal sweeps the hand through the bottle, so the start goal is pulled back and up.
        if m.any():
            self.goal_pos[m, 0] = torch.clamp(self.goal_pos[m, 0], max=self.arm_tuck_x)
            self.goal_pos[m, 2] = torch.maximum(
                self.goal_pos[m, 2], torch.full_like(self.goal_pos[m, 2], self.arm_tuck_z))

    def _update_task_state(self):
        super()._update_task_state()
        if hasattr(self, "bottle_pos"):
            self._carry_update()

    def check_termination(self):
        timeout = self.progress_buf >= self.max_episode_length - 1
        wander = torch.norm(self._robot_root_states[:, :2] - self._table_root_states[:, :2], dim=1) > self.max_wander
        tgt, _ = self.goal_world()
        # The pick check uses base_obj_dis < 1.00, which is true for the whole carry once the
        # bottle is in the hand. Keep it on the approach only.
        ik_fail = ((self.ee_pos[:, 2] - tgt[:, 2]) > 0.2) & (self.base_obj_dis < self.base_object_distace_threshold) \
            & (~self.goal_pending) & (self.ac_phase == 0) & (~self.bottle_held)
        cube_h = self._cube_root_states[:, 2]
        d1 = torch.norm(self._cube_root_states[:, :3] - self.ee_pos, dim=-1)
        self.lifted_now = ((cube_h - self.table_heights) > (self.cube_half_size + self.lifted_success_threshold)) & (d1 < 0.1)
        latched = getattr(self, "grip_latched", torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))
        # Same 0.10 m leave-the-pad test as the lift task. A place release is not a drop.
        drop = self.lifted_object & (d1 >= 0.1) & ~self.placed & ~latched
        self.lifted_object = ((cube_h - self.table_heights - self.init_height) > self.lifted_success_threshold) & (d1 < 0.1)
        bottle_fall = cube_h < (self.table_top - 0.05)
        bottle_tip = self.bottle_up < self.tip_reset_up
        bad = (~torch.isfinite(self._robot_root_states).all(1)) | (~torch.isfinite(self._dof_pos).all(1)) \
            | (self._robot_root_states[:, 7:13].abs().max(1).values > 50.0) | (self._robot_root_states[:, 2] > 3.0) \
            | (~torch.isfinite(self._cube_root_states).all(1))
        if bad.any():
            self._root_states[:] = torch.nan_to_num(self._root_states, nan=0.0, posinf=0.0, neginf=0.0)
            self._dof_state[:] = torch.nan_to_num(self._dof_state, nan=0.0, posinf=0.0, neginf=0.0)
        self.timeout_buf[:] = timeout
        self.reset_buf[:] = timeout | ik_fail | drop | bad | wander | bottle_fall | bottle_tip
        for k, v in (("timeout", timeout), ("ik_fail", ik_fail), ("drop", drop), ("bad", bad),
                     ("wander", wander), ("bottle_fall", bottle_fall), ("bottle_tip", bottle_tip)):
            self.term_counts[k] = self.term_counts.get(k, 0) + int(v.sum())
        self.extras["fell_rate"] = 0.0

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        top = self.table_heights[env_ids]
        # 10 cm in from the robot-side edge of the 0.60 m top. Yaw stays near square to the jaws:
        # the collision is a 5 cm box, and at 45 deg it is 7 cm across.
        self._cube_root_states[env_ids, 0] = self.start_xy[0] - 0.20 + torch_rand_float(
            -0.02, 0.02, (n, 1), device=self.device).squeeze(1)
        self._cube_root_states[env_ids, 1] = self.start_xy[1] + torch_rand_float(
            -0.08, 0.08, (n, 1), device=self.device).squeeze(1)
        self._cube_root_states[env_ids, 2] = top + self.bottle_half_h + 0.002
        yr = float(os.environ.get("H2Q_BOTTLE_YAW") or self.cfg["env"]["carry"].get("bottleYaw", 0.15))
        yaw = torch_rand_float(-yr, yr, (n, 1), device=self.device).squeeze(1)
        z = torch.zeros_like(yaw)
        self._cube_root_states[env_ids, 3:7] = quat_from_euler_xyz(z, z, yaw)
        self._cube_root_states[env_ids, 7:13] = 0.0
        self._table_root_states[env_ids, 0] = self.start_xy[0]
        self._table_root_states[env_ids, 1] = self.start_xy[1]
        self._table_root_states[env_ids, 2] = top - self.table_dims.z / 2.0
        ids = torch.cat([self.robot_ids[env_ids], self.table_ids[env_ids], self.cube_ids[env_ids]])
        self.gym.set_actor_root_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self._root_states),
                                                     gymtorch.unwrap_tensor(ids), len(ids))
        self._carry_reset(env_ids)
        self.ac_phase[env_ids] = 0
        self.ac_phase_ctr[env_ids] = 0
        self.ac_held_ctr[env_ids] = 0
        self.ac_lost_ctr[env_ids] = 0
        if hasattr(self, "grasp_shut"):
            self.grasp_shut[env_ids] = False
            self.grasp_goal_set[env_ids] = False
        if hasattr(self, "carry_goal_set"):
            self.carry_goal_set[env_ids] = False
        if hasattr(self, "grip_open_ctr"):
            self.grip_open_ctr[env_ids] = 0
            self.grip_latched[env_ids] = False
            self.p5_xy[env_ids] = 0.0
            self.p5_tgt[env_ids] = 0.0
            self.latch_z[env_ids] = 0.0

    def _compute_observations(self, env_ids=None):
        super()._compute_observations(env_ids)
        # Actions are the last 9 dims, so the gripper (index 6) is obs[:, -3]. G1's is -4
        # because that robot has 10 actions.
        if hasattr(self, "grip_latched"):
            stance = self.ac_phase == 5
            if stance.any():
                self.obs_buf[stance, -3] = torch.where(
                    self.grip_latched[stance],
                    torch.ones_like(self.obs_buf[stance, -3]),
                    -torch.ones_like(self.obs_buf[stance, -3]))
        return self.obs_buf

    def render_record(self, mode="rgb_array"):
        if self.rec_cam is None or not hasattr(self, "place_pos"):
            return super().render_record(mode)
        for i, cam in enumerate(self.rec_cam):
            pel = self._robot_root_states[i, :3]
            mid = 0.5 * (pel + self.place_pos[i])
            mid[2] = 1.05
            yq = self.base_yaw_quat[i:i + 1]
            eye = mid + quat_apply(yq, torch.tensor([[1.6, -1.6, 0.9]], device=self.device))[0]
            self.gym.set_camera_location(cam, self.envs[i], gymapi.Vec3(*eye.tolist()), gymapi.Vec3(*mid.tolist()))
        self.gym.fetch_results(self.sim, True)
        self.gym.step_graphics(self.sim)
        self.gym.render_all_camera_sensors(self.sim)
        w, h = self.rec_wh
        return [self.gym.get_camera_image(self.sim, self.envs[i], cam, gymapi.IMAGE_COLOR).reshape(h, w, 4)
                for i, cam in enumerate(self.rec_cam)]

    # ------------------------------------------------------------ eureka reward
    def _eureka_state(self):
        S = self._carry_reward_state()
        S.update(ee_pos=self.ee_pos, ee_orn=self.ee_orn, base_yaw_quat=self.base_yaw_quat,
                 robot_base_pos=self._robot_root_states[:, :3], robot_base_vel=self._robot_root_states[:, 7:10],
                 dof_vel=self._dof_vel, actions=self._reward_actions(self.actions),
                 last_actions=self._reward_actions(self.last_actions), commands=self.commands)
        return S

    @staticmethod
    def _reward_actions(a):
        out = torch.clamp(a, -1.0, 1.0)
        out[:, 6] = torch.clamp(a[:, 6], GRIP_REWARD_LO, 1.0)
        return out

    def compute_reward(self):
        self.rew_buf[:] = 0.0
        if not hasattr(self, "placed"):
            return
        self._carry_metrics()
        if os.environ.get("EUREKA_REWARD_PATH") or os.environ.get("EUREKA_REWARD_PATHS"):
            if os.environ.get("EUREKA_PURE_COMPOSE", "1") != "1":
                raise RuntimeError("CURICarry supports pure composition only")
            comp = self._carry_eureka_reward()
            if not hasattr(self, "_pure_compose_logged"):
                self._pure_compose_logged = True
                logger.info(f"[pure_compose] summing {len(self._eureka_reward_fns)} eureka layers")
            # H2Q_STEP_OFFSET keeps the mark on the absolute step. A 250-step restart
            # chunk never reaches a raw multiple of 500, so the stage gate would see
            # no closest_dist line.
            if (int(self.global_step_counter) + self.behavior_step0) % 500 == 0:
                logger.info(self._carry_behavior_line())
            self.rew_dict = comp
            for k, v in comp.items():
                self.extras[k] = v.mean()
                if k not in self.episode_sums:
                    self.episode_sums[k] = torch.zeros(self.num_envs, device=self.device)
                self.episode_sums[k] += v
            self._stance_grip_neutral()
            self._place_release_reward()
        self.extras["gt_reward"] = self.extras.get("placed_rate", 0.0)
        self.extras["gpt_reward"] = self.rew_buf.mean().item()

    def _stance_grip_neutral(self):
        """At the goal stance the jaws stay shut until touchdown, but a frozen carry layer can
        still pay for a closed gripper command. Re-score those layers with a6 = 0 and use that
        total. B1's carry dict did not sum to its total, so this does not match key names."""
        if not self.auto_carry or not hasattr(self, "_eureka_reward_fns") or len(self._eureka_reward_fns) < 2:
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
        gate open pay on physical touchdown, and pay for retreating the open hand."""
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
        rel = on & ~self.gripper_close
        if rel.any():
            pre = rel & ~self.placed
            bridge = w_placed * pre.float() * torch.clamp(self.curr_dist / self.clear_dist, 0.0, 1.0)
            ret_dist = w_retreat * pre.float() * torch.clamp(self.curr_dist, 0.0, 0.3) / 0.3
            ret_act = w_retreat * rel.float() * (
                torch.clamp(-self.actions[:, 0], -1.0, 1.0) + 0.5 * torch.clamp(self.actions[:, 2], -1.0, 1.0))
            self.rew_buf += bridge + ret_dist + ret_act
            self.extras["place/retreat_before_placed"] = (bridge + ret_dist + ret_act).mean().item()
