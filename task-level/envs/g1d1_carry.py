"""G1 + Dex1-1: walk to a table, grasp an upright bottle, carry it to a second table, set it down.

Task definition and success: carry_common. Tops are 0.75 m, so the bottle centre is at
standing hand height and the auto squat is off (g1d1_carry.yaml). Train with
stop_pick and near_goal_stop off (embodiments/g1d1_carry): both freeze the base while
the bottle is in the hand, and the second walk needs the base.
"""
import os

import numpy as np
import torch
from isaacgym import gymapi
from isaacgym.torch_utils import quat_apply, quat_from_euler_xyz, quat_rotate_inverse, to_torch, torch_rand_float

from .carry_common import CarryTask, load_bottle, load_tables
from .g1d1_pickmulti import G1D1PickMulti, H27, KD, KP, _gain, get_euler_xyz, logger

GRIP_REWARD_LO = -3.0  # rewards see actions[:, 6] in [GRIP_REWARD_LO, 1]; the rest stay in [-1, 1]


class G1D1Carry(CarryTask, G1D1PickMulti):
    MANIFEST = "g1d1_carry"

    def __init__(self, cfg, *args, **kwargs):
        self._carry_read_cfg(cfg["env"])
        self.arm_tuck_x = float(cfg["env"]["carry"].get("armTuckX", 0.22))
        A = cfg["env"]["carry"].get("autoCarry") or {}
        self.auto_carry = bool(A.get("enabled", False)) or os.environ.get("H2Q_AUTO_CARRY") == "1"
        self.ac_hold_steps = int(A.get("holdSteps", 10))
        self.ac_lost_steps = int(A.get("lostSteps", 5))
        self.ac_turn_wz = float(A.get("turnWz", 0.6))
        self.ac_walk_vx = float(A.get("walkVx", 0.36))
        self.ac_creep_vx = float(A.get("creepVx", 0.24))
        self.ac_yaw_gain = float(A.get("yawGain", 1.8))
        self.ac_yaw_tol = float(A.get("yawTol", 0.08))
        self.ac_row_y = float(A.get("rowY", -0.75))
        self.ac_stance_x = float(A.get("stanceX", -0.33))
        if self.auto_carry and not os.environ.get("H2Q_EP_LEN"):
            cfg["env"]["maxEpisodeLength"] = max(int(cfg["env"]["maxEpisodeLength"]), int(A.get("episodeLength", 0)))
        cfg["env"]["cubeSize"] = self.bottle_height  # centre sits one half-height above the top
        super().__init__(cfg, *args, **kwargs)
        self._frozen = self._load_frozen_policy(os.environ.get("H2Q_FROZEN_POLICY"))

    # ------------------------------------------------------- place skill hand-off
    # H2Q_FROZEN_POLICY=<carry checkpoint>: that policy acts until the env reaches the goal
    # stance (auto-carry phase 5), the trained policy acts from there on. The carry policy
    # holds the bottle at its carry height with a stiff reflex (: a2 +0.15 per cm
    # lower), so fine-tuning it to place moved the hold height about 2 cm per 5k steps.
    # The frozen policy acts on its mean (H2Q_FROZEN_SAMPLE=1 adds its action noise): sampled,
    # 44 of 256 envs reach the stance holding the bottle, on the mean ~100 of 128.
    def place_owned(self):
        return self.ac_phase == 5

    def place_action_dims(self):
        """Action dims that change anything at the goal stance."""
        dead = set()
        if self.lock_ee_orn:
            dead |= {3, 4, 5}
        if self.auto_carry:
            dead |= {7, 8}          # _auto_carry_commands drives the base in phase 5
        if self.height_mode == "auto" and self.auto_resid == 0.0:
            dead.add(9)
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
        logger.info(f"[g1d1_carry] frozen policy before the goal stance: {path}")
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
    def _create_object_asset(self, E):
        return load_bottle(self.gym, self.sim, self.bottle_friction)

    def _table_object_start_poses(self):
        z = self.table_top - self.table_dims.z / 2.0
        tp = gymapi.Transform()
        tp.p = gymapi.Vec3(self.start_xy[0], self.start_xy[1], z)
        cp = gymapi.Transform()
        cp.p = gymapi.Vec3(self.start_xy[0], self.start_xy[1], self.table_top + self.bottle_half_h)
        return tp, cp

    def _create_envs(self):
        # Same actor order as the pick env (robot, table, bottle). Both tops live in the
        # Both tops live in the table asset, goal beside the start table along -y, so the
        # root tensor stays three actors. Isaac Gym will not accept a fourth actor after the loop.
        assert abs(self.table_dims.x - 0.60) < 1e-6 and abs(self.table_dims.y - 1.00) < 1e-6
        assert abs(self.table_dims.z - 0.04) < 1e-6, self.table_dims.z
        assert abs(self.goal_xy[0] - self.start_xy[0]) < 1e-6
        assert abs((self.goal_xy[1] - self.start_xy[1]) - (-1.20)) < 1e-6
        E = self.cfg["env"]; A = E["asset"]
        tl = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        root = A["assetRoot"] if os.path.isabs(A["assetRoot"]) else os.path.join(tl, A["assetRoot"])
        o = gymapi.AssetOptions()
        o.collapse_fixed_joints = False; o.replace_cylinder_with_capsule = True; o.flip_visual_attachments = False
        o.fix_base_link = False; o.density = 0.001; o.armature = 0.01; o.thickness = 0.01
        o.default_dof_drive_mode = 3; o.disable_gravity = False
        o.angular_damping = 0.0; o.linear_damping = 0.0
        o.max_angular_velocity = 1000.0; o.max_linear_velocity = 1000.0
        robot = self.gym.load_asset(self.sim, root, A["assetFileRobot"], o)
        assert robot is not None, f"failed to load {root}/{A['assetFileRobot']}"
        self.dof_names = list(self.gym.get_asset_dof_names(robot))
        self.num_dofs = len(self.dof_names)
        self.num_robot_bodies = self.gym.get_asset_rigid_body_count(robot)
        props = self.gym.get_asset_dof_properties(robot)
        # Closing stop just inside the bottle width. Without it the jaws sink into the light
        # bottle, contact force climbs into the kN range and PhysX crashes.
        jaw_min = os.environ.get("H2Q_JAW_MIN_POS") or E.get("carry", {}).get("jawMinPos")
        if jaw_min is not None and jaw_min != "off":
            for n in ("right_dex1_finger_joint_1", "right_dex1_finger_joint_2"):
                i = self.dof_names.index(n)
                props["lower"][i] = max(float(props["lower"][i]), float(jaw_min))
        self.dof_lower = to_torch(props["lower"], device=self.device)
        self.dof_upper = to_torch(props["upper"], device=self.device)
        self.dof_effort = to_torch(props["effort"], device=self.device)
        self.idx27 = torch.tensor([self.dof_names.index(n) for n in H27], device=self.device, dtype=torch.long)
        self.leg_idx, self.rarm_idx = self.idx27[:12], self.idx27[20:27]
        self.jaw_dofs = [self.dof_names.index("right_dex1_finger_joint_1"),
                         self.dof_names.index("right_dex1_finger_joint_2")]
        self.fing = self.jaw_dofs
        self.wp_idx = self.dof_names.index("waist_pitch_joint") if "waist_pitch_joint" in self.dof_names else None
        self.kp_leg = torch.tensor([_gain(n, KP) for n in H27[:12]], device=self.device)
        self.kd_leg = torch.tensor([_gain(n, KD) for n in H27[:12]], device=self.device)
        self.kp_arm = torch.full((7,), self.arm_kp, device=self.device)
        self.kd_arm = torch.full((7,), self.arm_kd, device=self.device)
        for i, n in enumerate(self.dof_names):
            if n in H27[:12] or i in self.fing:
                props["driveMode"][i] = 3; props["stiffness"][i] = 0.0; props["damping"][i] = 0.0
            elif n in H27[20:27]:
                props["driveMode"][i] = 1; props["stiffness"][i] = self.arm_kp; props["damping"][i] = self.arm_kd
            else:
                props["driveMode"][i] = 1; props["stiffness"][i] = _gain(n, KP); props["damping"][i] = _gain(n, KD)

        table = load_tables(self.gym, self.sim, float(E.get("tableFriction", 0.5)))
        cube = self._create_object_asset(E)
        sp = float(E.get("envSpacing", 5.0))
        lower, upper = gymapi.Vec3(-sp, -sp, 0.0), gymapi.Vec3(sp, sp, sp)
        per_row = int(np.sqrt(self.num_envs))
        rp = gymapi.Transform(); rp.p = gymapi.Vec3(*self.robot_start_pose)
        tp, cp = self._table_object_start_poses()
        self.envs = []
        for i in range(self.num_envs):
            e = self.gym.create_env(self.sim, lower, upper, per_row)
            r = self.gym.create_actor(e, robot, rp, "g1", i, 1, 0)
            self.gym.set_actor_dof_properties(e, r, props)
            self.gym.create_actor(e, table, tp, "table", i, 0, 1)
            self.gym.create_actor(e, cube, cp, "cube", i, 0, 2)
            self.envs.append(e)
        self.rec_cam = None
        if self.record_video:
            n_rec = max(1, min(int(os.environ.get("H2Q_RECORD_ENVS", "1")), self.num_envs))
            self.rec_wh = tuple(int(v) for v in os.environ.get("H2Q_RECORD_TILE", "640x480").split("x"))
            cp_ = gymapi.CameraProperties(); cp_.width, cp_.height = self.rec_wh
            self.rec_cam = [self.gym.create_camera_sensor(self.envs[i], cp_) for i in range(n_rec)]
        self.pad_body = self.gym.find_actor_rigid_body_index(self.envs[0], 0, "right_dex1_base_link", gymapi.DOMAIN_ENV)
        self.torso_body = self.gym.find_actor_rigid_body_index(self.envs[0], 0, "torso_link", gymapi.DOMAIN_ENV)
        assert self.pad_body >= 0 and self.torso_body >= 0
        self.sh_body = self.gym.find_actor_rigid_body_index(self.envs[0], 0, "right_shoulder_pitch_link", gymapi.DOMAIN_ENV)
        self.jaw_bodies = [self.gym.find_actor_rigid_body_index(self.envs[0], 0, n, gymapi.DOMAIN_ENV)
                           for n in ("right_dex1_finger_link_1", "right_dex1_finger_link_2")]
        self.finger_bodies = self.jaw_bodies
        assert self.sh_body >= 0 and min(self.jaw_bodies) >= 0
        bnames = list(self.gym.get_actor_rigid_body_names(self.envs[0], 0))
        bprops = self.gym.get_actor_rigid_body_properties(self.envs[0], 0)
        keys = ("shoulder", "elbow", "wrist", "dex1", "hand")
        arm_b = [i for i, n in enumerate(bnames) if n.startswith("right_") and any(k in n for k in keys)]
        self.arm_bodies = torch.tensor(arm_b, device=self.device, dtype=torch.long)
        self.arm_mass = torch.tensor([bprops[i].mass for i in arm_b], device=self.device)
        self.arm_com = torch.tensor([[bprops[i].com.x, bprops[i].com.y, bprops[i].com.z] for i in arm_b], device=self.device)
        print(f"[g1d1] gravity-comp bodies: {[bnames[i] for i in arm_b]} total mass {float(self.arm_mass.sum()):.3f} kg")

    def _init_tensors(self):
        super()._init_tensors()
        self.init_height[:] = self.bottle_half_h
        self._carry_init_buffers()
        N, d = self.num_envs, self.device
        self.ac_phase = torch.zeros(N, dtype=torch.long, device=d)
        self.ac_held_ctr = torch.zeros(N, dtype=torch.long, device=d)
        self.ac_lost_ctr = torch.zeros(N, dtype=torch.long, device=d)

    # -------------------------------------------------------- CarryTask hooks
    def _bottle_root(self):
        return self._cube_root_states

    def _jaw_point(self):
        # Pad centre. The jaws close through this point, so it is the middle of the gripper.
        return self.ee_pos

    def _auto_height(self, a, h_prev):
        h = super()._auto_height(a, h_prev)
        # The shared squat frees the arm after 40 steps even if the pelvis is still high.
        # Reaching while the body is still dropping braces the hand on the bottle and
        # shoves the robot backward. Wait until the squat has arrived.
        if self.auto_reach_after_squat and hasattr(self, "_squat_cmd"):
            at_depth = self._robot_root_states[:, 2] <= (self._squat_cmd + 0.03)
            self.reach_armed &= at_depth | self.lift_latch
        return h

    def _resolve_pending_goals(self):
        m = self.goal_pending.clone()
        super()._resolve_pending_goals()
        # The reset arm pose holds the hand 0.36 m ahead at bottle height. Walking in to
        # the 0.40 m grasp distance would push it through the bottle, so the start goal
        # is pulled back.
        if m.any():
            self.goal_pos[m, 0] = torch.clamp(self.goal_pos[m, 0], max=self.arm_tuck_x)

    def _jaw_forces(self):
        return torch.stack([torch.norm(self._cf[:, b], dim=-1) for b in self.jaw_bodies], 1)

    def _gripper_closed(self):
        return self.gripper_close

    # ------------------------------------------------------ pick-env overrides
    def _apply_actions(self, actions):
        if getattr(self, "_frozen", None) is not None:
            own = self.place_owned()
            self.extras["place_policy_frac"] = own.float().mean().item()
            if not own.all():
                actions = torch.where(own.unsqueeze(1), actions, self._frozen_actions())
        # At the goal stance:
        # 1. While lowering (before the bottle touches the goal table, carry_height < 0.012),
        #    keep the gripper closed and hold horizontal goal_pos[:, :2] at the arrival xy so
        #    a6/a0 exploration cannot drop the bottle in mid-air or pull it off the table.
        # 2. Once touching the goal table (on_goal & carry_height < 0.012), hold goal_pos steady
        #    until K steps of a6 >= 0 latch the jaws open.
        # 3. On latch, snap goal_pos to the current hand pose ee_l (wiping lowering/carry windup)
        #    and floor goal_pos[:, 2] at the release height so a0 < 0 backs the open jaws straight
        #    off the bottle without dragging into the tabletop.
        default_k = "2" if getattr(self, "_frozen", None) is not None else "1"
        k = int(os.environ.get("H2Q_PLACE_OPEN_STEPS", default_k))
        gp_prev = self.goal_pos.clone()
        super()._apply_actions(actions)
        yq, pel = self.base_yaw_quat, self._robot_root_states[:, :3]
        if k > 1 and self.auto_carry:
            if not hasattr(self, "grip_open_ctr"):
                self.grip_open_ctr = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
                self.grip_latched = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                self.p5_xy = torch.zeros(self.num_envs, 2, device=self.device)
                self.latch_z = torch.zeros(self.num_envs, device=self.device)
            stance = self.ac_phase == 5
            self.p5_xy = torch.where(stance.unsqueeze(1), self.p5_xy, gp_prev[:, :2])
            touching = stance & self.on_goal & (self.carry_height < 0.012)
            prev_latched = self.grip_latched & stance
            counting = touching & ~prev_latched
            self.grip_open_ctr = torch.where(counting & (actions[:, 6] >= 0.0), self.grip_open_ctr + 1,
                                             torch.zeros_like(self.grip_open_ctr))
            self.grip_latched = prev_latched | (self.grip_open_ctr >= k)
            just_latched = self.grip_latched & ~prev_latched
            pre_latch = stance & ~self.grip_latched
            # The pelvis stops at x=-0.33 and on_xy needs the bottle past x=-0.27. Holding the
            # arrival xy leaves some bottles on the near lip. Creep the hand forward only once
            # the bottle is already low and still short of the table, so the carry stance is unchanged.
            if pre_latch.any():
                lip = self.place_pos[:, 0] - 0.20
                creep = pre_latch & (self.carry_height < 0.08) & (self.bottle_pos[:, 0] < lip) & (self.p5_xy[:, 0] < 0.14)
                self.p5_xy[:, 0] = torch.where(creep, torch.minimum(self.p5_xy[:, 0] + 0.01,
                                                                   torch.full_like(self.p5_xy[:, 0], 0.14)),
                                               self.p5_xy[:, 0])
                self.goal_pos[pre_latch, :2] = self.p5_xy[pre_latch]
            hold_on_table = touching & ~self.grip_latched
            if hold_on_table.any():
                self.goal_pos[hold_on_table, 2] = gp_prev[hold_on_table, 2]
            if self.grip_latched.any():
                ee_l = quat_rotate_inverse(yq, self.ee_pos - pel)
                if just_latched.any():
                    self.goal_pos[just_latched] = ee_l[just_latched]
                    self.latch_z[just_latched] = ee_l[just_latched, 2]
                self.goal_pos[:, 2] = torch.where(
                    self.grip_latched, torch.maximum(self.goal_pos[:, 2], self.latch_z), self.goal_pos[:, 2])
                lead = torch.clamp(self.goal_pos - ee_l, -0.06, 0.06)
                self.goal_pos[:] = torch.where(self.grip_latched.unsqueeze(1), ee_l + lead, self.goal_pos)
            self.gripper_close[:] = torch.where(
                self.grip_latched, torch.zeros_like(self.gripper_close),
                torch.where(stance, torch.ones_like(self.gripper_close), self.gripper_close))
        # The pick floor only covers the start table. Keep the hand above the goal top too.
        gw = pel + quat_apply(yq, self.goal_pos)
        off = torch.tensor([self.goal_xy[0] - self.start_xy[0], self.goal_xy[1] - self.start_xy[1]], device=self.device)
        gp = self._table_root_states[:, :2] + off
        over = ((gw[:, 0] - gp[:, 0]).abs() <= 0.5 * self.table_dims.x + 0.05) & \
               ((gw[:, 1] - gp[:, 1]).abs() <= 0.5 * self.table_dims.y + 0.05)
        zf = self.table_top + self.goal_table_clear - pel[:, 2]
        at_floor = over & (self.goal_pos[:, 2] < zf)
        self.goal_pos[:, 2] = torch.where(at_floor, zf, self.goal_pos[:, 2])
        self.goal_clamped |= at_floor
        if self.auto_carry:
            self._auto_carry_commands()

    # Phases: 0 policy base (walk in, grasp), 1 turn right to face -y, 2 walk -y to the
    # goal-table row, 3 turn left back to face +x, 4 step in to the goal-table edge,
    # 5 stand (place), 6 hold lost en route: policy base again. The held bottle sits
    # ~0.3 m right of the pelvis, so walking along -y alone ends with it ~0.7 m from the
    # goal centre; the turn back puts it over the goal table.
    def _auto_carry_commands(self):
        held = self.bottle_held
        one = torch.ones_like(self.ac_held_ctr)
        self.ac_held_ctr = torch.where(held, self.ac_held_ctr + one, torch.zeros_like(one))
        self.ac_lost_ctr = torch.where(held, torch.zeros_like(one), self.ac_lost_ctr + one)
        rs = self._robot_root_states
        yaw = get_euler_xyz(rs[:, 3:7])[2]
        yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
        sx, sy = self.start_xy
        half_pi, tol = 0.5 * np.pi, self.ac_yaw_tol
        ph = self.ac_phase
        en_route = (ph >= 1) & (ph <= 4)
        ph = torch.where(en_route & (self.ac_lost_ctr >= self.ac_lost_steps), torch.full_like(ph, 6), ph)
        ph = torch.where((ph == 0) & (self.ac_held_ctr >= self.ac_hold_steps), torch.full_like(ph, 1), ph)
        ph = torch.where((ph == 1) & (yaw < -half_pi + tol), torch.full_like(ph, 2), ph)
        ph = torch.where((ph == 2) & (rs[:, 1] < sy + self.ac_row_y), torch.full_like(ph, 3), ph)
        ph = torch.where((ph == 3) & (yaw > -tol), torch.full_like(ph, 4), ph)
        ph = torch.where((ph == 4) & (rs[:, 0] > sx + self.ac_stance_x), torch.full_like(ph, 5), ph)
        self.ac_phase[:] = ph
        w = self.ac_turn_wz
        hold_s = torch.clamp(self.ac_yaw_gain * torch.atan2(torch.sin(-half_pi - yaw), torch.cos(-half_pi - yaw)), -w, w)
        hold_x = torch.clamp(self.ac_yaw_gain * torch.atan2(torch.sin(-yaw), torch.cos(-yaw)), -w, w)
        z = torch.zeros_like(yaw)
        vx = torch.where(ph == 2, z + self.ac_walk_vx, torch.where(ph == 4, z + self.ac_creep_vx, z))
        wz = torch.where(ph == 1, z - w, torch.where(ph == 2, hold_s, torch.where(ph == 3, z + w,
                         torch.where(ph == 4, hold_x, z))))
        drive = (ph >= 1) & (ph <= 5)
        self.commands[:, 0] = torch.where(drive, vx, self.commands[:, 0])
        self.commands[:, 2] = torch.where(drive, wz, self.commands[:, 2])

    def _update_task_state(self):
        super()._update_task_state()
        self._carry_update()

    def check_termination(self):
        rq = self._robot_root_states[:, 3:7]
        grav = quat_rotate_inverse(rq, self.gvec)
        fell = (torch.norm(grav[:, :2], dim=1) > 0.8) | (torch.norm(self._cf[:, self.torso_body], dim=1) > 10.0) \
            | (self._robot_root_states[:, 2] < 0.15)
        timeout = self.progress_buf >= self.max_episode_length - 1
        wander = torch.norm(self._robot_root_states[:, :2] - self._table_root_states[:, :2], dim=1) > self.max_wander
        tgt, _ = self.goal_world()
        ik_fail = ((self.ee_pos[:, 2] - tgt[:, 2]) > 0.2) & (self.base_obj_dis < self.base_object_distace_threshold) \
            & (~self.goal_pending)
        bottle_fall = self._cube_root_states[:, 2] < (self.table_top - 0.05)
        bottle_tip = self.bottle_up < self.tip_reset_up
        bad = (~torch.isfinite(self._robot_root_states).all(1)) | (~torch.isfinite(self._dof_pos).all(1)) \
            | (self._robot_root_states[:, 7:13].abs().max(1).values > 50.0) | (self._robot_root_states[:, 2] > 3.0) \
            | (~torch.isfinite(self._cube_root_states).all(1))
        if bad.any():
            self._root_states[:] = torch.nan_to_num(self._root_states, nan=0.0, posinf=0.0, neginf=0.0)
            self._dof_state[:] = torch.nan_to_num(self._dof_state, nan=0.0, posinf=0.0, neginf=0.0)
        self.timeout_buf[:] = timeout
        self.reset_buf[:] = fell | timeout | ik_fail | bad | wander | bottle_fall | bottle_tip
        for k, v in (("fell", fell), ("timeout", timeout), ("ik_fail", ik_fail), ("bad", bad),
                     ("wander", wander), ("bottle_fall", bottle_fall), ("bottle_tip", bottle_tip)):
            self.term_counts[k] = self.term_counts.get(k, 0) + int(v.sum())
        self.extras["fell_rate"] = fell.float().mean().item()

    def _place_task_objects(self, r, env_ids):
        n = len(env_ids)
        z = torch.zeros(n, device=self.device)
        # Collision is a 5 cm box under a cylinder visual; keep it near-square to the jaws.
        yaw = torch_rand_float(-0.15, 0.15, (n, 1), device=self.device).squeeze(1)
        # Near the robot-side edge. The centre of the 0.60 m top is out of a standing reach.
        r[:, 2, 0] = self.start_xy[0] - 0.20 + torch_rand_float(-0.02, 0.02, (n, 1), device=self.device).squeeze(1)
        r[:, 2, 1] = self.start_xy[1] + torch_rand_float(-0.08, 0.08, (n, 1), device=self.device).squeeze(1)
        r[:, 2, 2] = self.table_heights[env_ids] + self.bottle_half_h + 0.002  # flush spawns can start inside the top
        r[:, 2, 3:7] = quat_from_euler_xyz(z, z, yaw)
        r[:, 2, 7:] = 0.0

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        if len(env_ids) == 0:
            return
        self._carry_reset(env_ids)
        self.ac_phase[env_ids] = 0
        self.ac_held_ctr[env_ids] = 0
        self.ac_lost_ctr[env_ids] = 0
        if hasattr(self, "grip_open_ctr"):
            self.grip_open_ctr[env_ids] = 0
            self.grip_latched[env_ids] = False
            self.p5_xy[env_ids] = 0.0
            self.latch_z[env_ids] = 0.0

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
        # The grasp and carry policies hold the gripper at about -1.7 (std 0.34). Clamped at -1
        # a release term reads a constant and opening (>= 0, 5 std away) is never found.
        # clamp(-a6, 0, 1), the frozen grasp pay, is unchanged by the wider range.
        out = torch.clamp(a, -1.0, 1.0)
        out[:, 6] = torch.clamp(a[:, 6], GRIP_REWARD_LO, 1.0)
        return out

    def compute_reward(self):
        super().compute_reward()
        self._place_release_reward()
        self.extras["gt_reward"] = self.extras.get("placed_rate", 0.0)
        self.extras["pelvis_height"] = self._robot_root_states[:, 2].mean().item()

    def _place_release_reward(self):
        """Once the bottle is on the goal, stop paying the grasp layer to hug it, gate open pay
        on physical touchdown (<1.2 cm), and pay for retreating the open hand across 0..8 cm."""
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
        # Before physical touchdown (carry_height >= 1.2 cm), keep lowering instead of opening in mid-air.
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
            down_cont = w_down * -torch.clamp(self.actions[:, 2], -1.0, 1.0) * air_f
            self.rew_buf += down_cont
        touch = (on & (self.carry_height < 0.012)) | latched
        if touch.any():
            open_cont = 0.5 * w_open * touch.float() * torch.clamp(self.actions[:, 6], 0.0, 1.0)
            self.rew_buf += open_cont
        rel = on & ~self.gripper_close
        if rel.any():
            pre = rel & ~self.placed
            bridge = w_placed * pre.float() * torch.clamp(self.curr_dist / self.clear_dist, 0.0, 1.0)
            ret_dist = w_retreat * pre.float() * torch.clamp(self.curr_dist, 0.0, 0.3) / 0.3
            ret_act = w_retreat * rel.float() * (
                torch.clamp(-self.actions[:, 0], -1.0, 1.0) + 0.5 * torch.clamp(self.actions[:, 2], -1.0, 1.0))
            bonus = bridge + ret_dist + ret_act
            self.rew_buf += bonus
            self.extras["place/retreat_before_placed"] = bonus.mean().item()

    def _compute_observations(self, env_ids=None):
        super()._compute_observations(env_ids)
        if hasattr(self, "grip_latched"):
            stance = self.ac_phase == 5
            if stance.any():
                self.obs_buf[stance, -4] = torch.where(
                    self.grip_latched[stance],
                    torch.ones_like(self.obs_buf[stance, -4]),
                    -torch.ones_like(self.obs_buf[stance, -4]))
        return self.obs_buf

    def _log_behavior(self):
        if (int(self.global_step_counter) + self.behavior_step0) % 500 != 0:
            return
        if "placed_rate" not in self.extras:
            return
        logger.info(self._carry_behavior_line()
                    + f" pelvis[mean]={self._robot_root_states[:, 2].mean().item():.3f}")

    def render_record(self, mode="rgb_array"):
        if self.rec_cam is None:
            return None
        for i, cam in enumerate(self.rec_cam):
            pel = self._robot_root_states[i, :3]
            mid = 0.5 * (pel + self.place_pos[i])
            mid[2] = 0.7
            yq = self.base_yaw_quat[i:i + 1]
            eye = mid + quat_apply(yq, torch.tensor([[0.2, -1.6, 0.55]], device=self.device))[0]
            self.gym.set_camera_location(cam, self.envs[i], gymapi.Vec3(*eye.tolist()), gymapi.Vec3(*mid.tolist()))
        self.gym.fetch_results(self.sim, True)
        self.gym.step_graphics(self.sim)
        self.gym.render_all_camera_sensors(self.sim)
        w, h = self.rec_wh
        return [self.gym.get_camera_image(self.sim, self.envs[i], cam, gymapi.IMAGE_COLOR).reshape(h, w, 4)
                for i, cam in enumerate(self.rec_cam)]
