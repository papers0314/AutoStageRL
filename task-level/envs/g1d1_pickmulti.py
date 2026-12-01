"""G1 + Dex1-1 pick-and-lift env (task name G1D1PickMulti).

Task layer mirrors b1z1_pickmulti.py / b1z1_base.py: table at origin (0.6x1.0x0.25
slab), cube 5 cm spawned x+-0.15 / y+-0.1 / yaw+-pi, robot at (-2,0) +-0.2 with
yaw +-0.8, curr_height / lifted_* definitions, cube-fall and drop resets.
Table-top range: same 0.5 m width as B1Z1, shifted to the G1 reach.
The lower body uses the HOMIE controller (yaw command scale 0.5). The right
arm is a 6D damped least-squares IK target in the pelvis-yaw frame. The Dex1
gripper jaws are force-coupled (open is the upper limit).
Timing identical to B1Z1: sim dt 0.005, 4 sim steps per controller step (50 Hz),
8 controller steps per policy step.
"""
import math
import os

import numpy as np
import torch
from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import (quat_apply, quat_conjugate, quat_from_euler_xyz,
                                  quat_mul, quat_rotate_inverse, to_torch, torch_rand_float)

from .reward_vec_task import RewardVecTask

import logging
logger = logging.getLogger(__name__)

LEG = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
H27 = [f"{s}_{j}_joint" for s in ("left", "right") for j in LEG] + ["waist_yaw_joint"] + \
      [f"{s}_{j}_joint" for s in ("left", "right") for j in ARM]
KP = {"hip_yaw": 100, "hip_roll": 100, "hip_pitch": 100, "knee": 150, "ankle": 40,
      "waist": 300, "shoulder": 200, "wrist": 20, "elbow": 100}
KD = {"hip_yaw": 2, "hip_roll": 2, "hip_pitch": 2, "knee": 4, "ankle": 2,
      "waist": 5, "shoulder": 4, "wrist": 0.5, "elbow": 1}
SEED_ARM = [-0.8, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0]
PAD_C = [0.11, 0.0, 0.0]
GOAL_LO, GOAL_HI = [0.0, -0.6, -0.6], [0.8, 0.50, 0.65]  # +y widened for a right-arm side grasp
JAW_BOX = (0.045, 0.01, 0.02)   # held cube centre in the pad frame (x along jaws, y jaw gap, z jaw thickness)
GRASP_MIN_FORCE = 2.0           # a real hold is at least 5.9 N per jaw; free air is 0 N
LIN_VEL_X_CLIP, ANG_VEL_YAW_CLIP = 0.15, 0.35
OBS_DIM, ACT_DIM, H_OBS, H_LEN = 59, 10, 76, 6


def get_euler_xyz(q):
    """(roll, pitch, yaw) in [-pi, pi] from quaternions [x, y, z, w] (local; not in this Isaac Gym build)."""
    qx, qy, qz, qw = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = torch.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    pitch = torch.asin(torch.clamp(2.0 * (qw * qy - qz * qx), -1.0, 1.0))
    yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return roll, pitch, yaw


def _gain(n, d):
    for k, v in d.items():
        if k in n:
            return float(v)
    return 0.0


def _wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


def _skew(v):
    z = torch.zeros_like(v[:, 0])
    return torch.stack([torch.stack([z, -v[:, 2], v[:, 1]], 1),
                        torch.stack([v[:, 2], z, -v[:, 0]], 1),
                        torch.stack([-v[:, 1], v[:, 0], z], 1)], 1)


def _quat_err(qd, qc):
    cc = qc.clone(); cc[:, :3] = -cc[:, :3]
    qe = quat_mul(qd, cc)
    return 2.0 * qe[:, :3] * torch.sign(qe[:, 3:4] + 1e-9)


class G1D1PickMulti(RewardVecTask):
    MANIFEST = "g1d1"   # embodiments/<MANIFEST>/manifest.yaml supplies the reward signature

    def __init__(self, cfg, rl_device, sim_device, graphics_device_id, headless,
                 virtual_screen_capture=False, force_render=False,
                 mask_arm=False, stop_pick=False, robot_start_pose=(-2.0, 0.0, 0.78),
                 eval=False, table_height=None, **kwargs):
        self.cfg = cfg
        E = cfg["env"]
        self.mask_arm = bool(mask_arm)
        self.stop_pick = bool(stop_pick)
        _nx = os.environ.get("H2Q_NEAR_START")
        self.robot_start_pose = (-float(_nx) if _nx else float(robot_start_pose[0]), float(robot_start_pose[1]), 0.78)
        if os.environ.get("H2Q_EP_LEN"):
            E["maxEpisodeLength"] = int(os.environ["H2Q_EP_LEN"])
        if os.environ.get("H2Q_NUM_ENVS"):
            # a cap: video and eval envs ask for fewer and must keep their count
            E["numEnvs"] = min(int(E["numEnvs"]), int(os.environ["H2Q_NUM_ENVS"]))
        # absolute step of the resumed checkpoint (train_sample_resilient); keeps [behavior]
        # lines on absolute 500-step marks when chunks are shorter than 500 steps
        self.behavior_step0 = int(os.environ.get("H2Q_STEP_OFFSET") or 0)
        self.eval = eval
        self.table_height_fix = table_height
        self.control_freq_low = int(E.get("controlFrequencyLow", 8))
        self.max_episode_length = int(E.get("maxEpisodeLength", 150))
        self.small_value_set_zero = bool(E.get("smallValueSetZero", True))
        self.cube_size = float(E.get("cubeSize", 0.05)) * float(os.environ.get("H2Q_CUBE_SCALE") or 1.0)
        self.cube_half_size = self.cube_size / 2.0
        self.lifted_success_threshold = float(E["liftedSuccessThreshold"])
        self.lifted_init_threshold = float(E["liftedInitThreshold"])
        self.base_object_distace_threshold = float(E["baseObjectDisThreshold"])  # B1Z1 spelling kept
        self.hold_steps = int(E.get("holdSteps", 25))
        self.table_top_range = [float(x) for x in E.get("tableTopRange", [0.25, 0.75])]
        # tableThickness: 0.25 is a solid block. A thin top leaves room for the knees under the table.
        self.table_dims = gymapi.Vec3(0.6, 1.0, float(E.get("tableThickness", 0.25)))
        if os.environ.get("H2Q_TABLE_THICK"): self.table_dims.z = float(os.environ["H2Q_TABLE_THICK"])
        self.height_rate = float(E.get("heightRateLimit", 0.03))
        # heightActionMode: "target" (a9 sets the target height; any a9 >= 0 stands, a flat
        # region that blocks squat exploration) or "delta" (a9 moves the commanded height by height_rate*a9 per step)
        self.height_mode = str(E.get("heightActionMode", "target"))
        self.lock_ee_orn = bool(E.get("lockEeOrientation", False))   # rotation actions ignored
        # auto mode: squat is automatic at the table, stand-up after a firm hold; a9 = +-residual
        self.auto_dist = float(E.get("autoSquatDist", 0.44))
        self.auto_slope = float(E.get("autoSquatSlope", 0.37))
        self.auto_icpt = float(E.get("autoSquatIntercept", 0.18))
        self.auto_resid = float(E.get("autoSquatResidual", 0.10))
        self.auto_lift_steps = int(E.get("autoLiftHoldSteps", 5))
        self.auto_contact_n = float(E.get("autoSquatContactN", 20.0))
        self.auto_ready_tol = float(E.get("autoSquatReadyTol", 0.04))
        self.auto_reach_arm_h = float(E.get("autoReachArmHeight", 0.60))
        self.auto_micro_dist = float(E.get("autoMicroStepDist", 0.05))
        self.auto_micro_stop = float(E.get("autoMicroStepStop", 0.24))
        self.auto_micro_vx = float(E.get("autoMicroStepVx", 0.25))
        self.auto_micro_wz = float(E.get("autoMicroStepWz", 0.40))
        self.auto_align_yaw = float(E.get("autoAlignYaw", 1.57))
        self.auto_reach_after_squat = bool(E.get("autoReachAfterSquat", True))
        self.no_walk_below = float(E.get("noWalkBelowHeight", 0.70))
        self.ik_w_ori = float(E.get("ikOriWeight", 0.5))
        self.arm_kp = float(E.get("armStiffness", 400.0))   # b1z1: 400/40; HOMIE upper-body 200/100/20 was too soft to track IK
        self.arm_kd = float(E.get("armDamping", 40.0))
        self.ik_pos_clip = float(E.get("ikPosClip", 0.25))  # b1z1 uses the full error; keep a safety clamp
        self.goal_table_clear = float(E.get("armGoalTableClearance", 0.02))  # jaws reach 1.46 cm below the pad centre
        self.arm_lead_max = float(E.get("armLeadMax", 0.0))  # rad; 0 = off. Caps how far arm joint targets lead measured q (anti-windup)
        self.reach_radius = float(E.get("armReachRadius", 0.0))    # 0 = no sphere clamp
        self.cube_edge_band = [float(x) for x in E.get("cubeEdgeBand", [0.05, 0.25])]  # distance in from the near edge
        self.max_wander = float(E.get("maxWanderDist", 3.5))   # cap the occupied region: PhysX broad-phase cost scales with it
        self.near_goal_stop = bool(E.get("near_goal_stop", False))
        self.record_video = bool(cfg.get("record_video", False))
        if self.record_video:
            cfg["enableCameraSensors"] = True
        self.grav_comp = bool(E.get("armGravityComp", True))
        self.arm_seed = [float(x) for x in E.get("armSeed", SEED_ARM)]
        E["numObservations"] = OBS_DIM
        E["numActions"] = ACT_DIM
        super().__init__(config=cfg, rl_device=rl_device, sim_device=sim_device,
                         graphics_device_id=graphics_device_id, headless=headless,
                         virtual_screen_capture=virtual_screen_capture, force_render=force_render)
        self.dt = self.control_freq_inv * self.sim_params.dt
        self._init_tensors()
        self._load_controller()
        self.global_step_counter = int(E.get("globalStepCounter", 0))
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        self._compute_observations()

    # ------------------------------------------------------------------ build
    def create_sim(self):
        self.up_axis_idx = 2
        self.sim = super().create_sim(self.device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        pp = gymapi.PlaneParams()
        pp.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        pp.static_friction = 1.0; pp.dynamic_friction = 1.0; pp.restitution = 0.0
        self.gym.add_ground(self.sim, pp)
        self._create_envs()

    def _create_envs(self):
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
        self.dof_lower = to_torch(props["lower"], device=self.device)
        self.dof_upper = to_torch(props["upper"], device=self.device)
        self.dof_effort = to_torch(props["effort"], device=self.device)
        self.idx27 = torch.tensor([self.dof_names.index(n) for n in H27], device=self.device, dtype=torch.long)
        self.leg_idx, self.rarm_idx = self.idx27[:12], self.idx27[20:27]
        # URDF joint names still say "finger"; these are the two jaws of the right gripper.
        self.jaw_dofs = [self.dof_names.index("right_dex1_finger_joint_1"),
                         self.dof_names.index("right_dex1_finger_joint_2")]
        self.fing = self.jaw_dofs  # alias used by shared observation packing
        self.wp_idx = self.dof_names.index("waist_pitch_joint") if "waist_pitch_joint" in self.dof_names else None
        if self.wp_idx is not None:
            print(f"[g1d1] waist_pitch is free (dof {self.wp_idx}); driven as a lean command", flush=True)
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

        to = gymapi.AssetOptions(); to.fix_base_link = True
        table = self.gym.create_box(self.sim, self.table_dims.x, self.table_dims.y, self.table_dims.z, to)
        tsp = self.gym.get_asset_rigid_shape_properties(table); tsp[0].friction = float(E.get("tableFriction", 0.5))
        self.gym.set_asset_rigid_shape_properties(table, tsp)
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
        # URDF body names still say "finger_link"; these are the two jaw pads.
        self.jaw_bodies = [self.gym.find_actor_rigid_body_index(self.envs[0], 0, n, gymapi.DOMAIN_ENV)
                           for n in ("right_dex1_finger_link_1", "right_dex1_finger_link_2")]
        self.finger_bodies = self.jaw_bodies  # alias
        assert self.sh_body >= 0 and min(self.jaw_bodies) >= 0
        bnames = list(self.gym.get_actor_rigid_body_names(self.envs[0], 0))
        bprops = self.gym.get_actor_rigid_body_properties(self.envs[0], 0)
        keys = ("shoulder", "elbow", "wrist", "dex1", "hand")
        arm_b = [i for i, n in enumerate(bnames) if n.startswith("right_") and any(k in n for k in keys)]
        self.arm_bodies = torch.tensor(arm_b, device=self.device, dtype=torch.long)
        self.arm_mass = torch.tensor([bprops[i].mass for i in arm_b], device=self.device)
        self.arm_com = torch.tensor([[bprops[i].com.x, bprops[i].com.y, bprops[i].com.z] for i in arm_b], device=self.device)
        print(f"[g1d1] gravity-comp bodies: {[bnames[i] for i in arm_b]} total mass {float(self.arm_mass.sum()):.3f} kg")

    def _create_object_asset(self, E):
        co = gymapi.AssetOptions(); co.density = float(E.get("cubeDensity", 100.0))
        cube = self.gym.create_box(self.sim, self.cube_size, self.cube_size, self.cube_size, co)
        csp = self.gym.get_asset_rigid_shape_properties(cube); csp[0].friction = float(E.get("cubeFriction", 2.0))
        self.gym.set_asset_rigid_shape_properties(cube, csp)
        return cube

    def _table_object_start_poses(self):
        top0 = self.table_top_range[0]
        tp = gymapi.Transform(); tp.p = gymapi.Vec3(0.0, 0.0, top0 - self.table_dims.z / 2)
        cp = gymapi.Transform(); cp.p = gymapi.Vec3(0.0, 0.0, top0 + self.cube_half_size)
        return tp, cp

    def _obj_pos(self):
        """World position the task is about (cube centre here)."""
        return self._cube_root_states[:, :3]

    def _init_tensors(self):
        N, d, g = self.num_envs, self.device, self.gym
        self._root_states = gymtorch.wrap_tensor(g.acquire_actor_root_state_tensor(self.sim))
        self._root = self._root_states.view(N, 3, 13)
        self._robot_root_states = self._root[:, 0]
        self._table_root_states = self._root[:, 1]
        self._cube_root_states = self._root[:, 2]
        self._dof_state = gymtorch.wrap_tensor(g.acquire_dof_state_tensor(self.sim))
        self._dof = self._dof_state.view(N, self.num_dofs, 2)
        self._dof_pos = self._dof[..., 0]
        self._dof_vel = self._dof[..., 1]
        self._rb = gymtorch.wrap_tensor(g.acquire_rigid_body_state_tensor(self.sim)).view(N, -1, 13)
        self._cf = gymtorch.wrap_tensor(g.acquire_net_contact_force_tensor(self.sim)).view(N, -1, 3)
        self._jac = gymtorch.wrap_tensor(g.acquire_jacobian_tensor(self.sim, "g1"))
        self.jac_cols = self.rarm_idx + 6 if self._jac.shape[-1] == self.num_dofs + 6 else self.rarm_idx
        g.refresh_actor_root_state_tensor(self.sim); g.refresh_dof_state_tensor(self.sim)
        g.refresh_rigid_body_state_tensor(self.sim); g.refresh_net_contact_force_tensor(self.sim)
        g.refresh_jacobian_tensors(self.sim)
        self._initial_root = self._root.clone()
        self.spawn_xy = self._root[:, 0, :2].clone()
        self._initial_root[:, :, 7:] = 0.0
        ar = torch.arange(N, device=d, dtype=torch.int32)
        self.robot_ids, self.table_ids, self.cube_ids = 3 * ar, 3 * ar + 1, 3 * ar + 2

        self.D27 = torch.zeros(27, device=d)
        for s in (0, 6):
            self.D27[s] = -0.1; self.D27[s + 3] = 0.3; self.D27[s + 4] = -0.2
        self.cmd_scale = torch.tensor([2.0, 2.0, float(self.cfg["env"].get("controller", {}).get("yawScale", 0.5))], device=d)
        self.default_dof = torch.zeros(self.num_dofs, device=d)
        self.default_dof[self.idx27] = self.D27
        self.default_dof[self.rarm_idx] = torch.max(torch.min(torch.tensor(self.arm_seed, device=d),
                                                              self.dof_upper[self.rarm_idx]), self.dof_lower[self.rarm_idx])
        lf = [i for i, n in enumerate(self.dof_names) if "dex1_finger" in n]
        self.default_dof[lf] = self.dof_upper[lf]
        self.pos_tgt = self.default_dof.repeat(N, 1).contiguous()
        self.torque = torch.zeros(N, self.num_dofs, device=d)
        self.hist = torch.zeros(N, H_OBS * H_LEN, device=d)
        self.low_act = torch.zeros(N, 12, device=d)
        self.leg_tgt = self.D27[:12].repeat(N, 1)
        self.tau_g = torch.zeros(N, 7, device=d)
        self._prev_goff = torch.zeros(N, 7, device=d)
        self.lean_target = torch.zeros(N, device=d)
        self.commands = torch.zeros(N, 4, device=d); self.commands[:, 3] = 0.74
        self.actions = torch.zeros(N, ACT_DIM, device=d)
        self.last_actions = torch.zeros(N, ACT_DIM, device=d)
        self.gripper_close = torch.zeros(N, dtype=torch.bool, device=d)
        self.goal_pos = torch.zeros(N, 3, device=d)
        self.goal_rpy = torch.zeros(N, 3, device=d)
        self.goal_pending = torch.ones(N, dtype=torch.bool, device=d)
        self.goal_lo = torch.tensor(GOAL_LO, device=d); self.goal_hi = torch.tensor(GOAL_HI, device=d)
        self.table_heights = torch.zeros(N, device=d)
        self.init_height = torch.full((N,), self.cube_half_size, device=d)
        self.curr_dist = torch.zeros(N, device=d)
        self.closest_dist = -torch.ones(N, device=d)
        self.base_obj_dis = torch.zeros(N, device=d)
        self.min_base_obj_dis = torch.full((N,), 2.0, device=d)
        self.curr_height = torch.zeros(N, device=d)
        self.highest_object = -torch.ones(N, device=d)
        self.lifted_object = torch.zeros(N, dtype=torch.bool, device=d)
        self.lifted_now = torch.zeros(N, dtype=torch.bool, device=d)
        self.ee_pos = torch.zeros(N, 3, device=d)
        self.ee_orn = torch.zeros(N, 4, device=d); self.ee_orn[:, 3] = 1.0
        self.base_yaw_quat = torch.zeros(N, 4, device=d); self.base_yaw_quat[:, 3] = 1.0
        self.success_counter = torch.zeros(N, dtype=torch.long, device=d)
        self.pick_counter = torch.zeros(N, dtype=torch.long, device=d)
        self.reach_counter = torch.zeros(N, dtype=torch.long, device=d)
        self.episode_counter = torch.zeros(N, dtype=torch.long, device=d)
        self.episode_sums = {}
        self.rew_dict = {}
        self.ee_forward_dot_cube = torch.zeros(N, device=d)
        self.ee_palm_dot_down = torch.zeros(N, device=d)
        self.cube_z_vel = torch.zeros(N, device=d)
        self.goal_clamped = torch.zeros(N, dtype=torch.bool, device=d)
        self.term_counts = {"fell": 0, "timeout": 0, "drop": 0, "cubefall": 0}
        self.gvec = torch.tensor([0.0, 0.0, -1.0], device=d).repeat(N, 1)
        self.padc = torch.tensor(PAD_C, device=d).repeat(N, 1)
        self.eye6 = torch.eye(6, device=d).expand(N, 6, 6) * 0.05 ** 2
        G = self.cfg["env"].get("gripper", {})
        self.grip_force = float(G.get("force", 15.0)); self.grip_kc = float(G.get("kc", 2000.0))
        self.grip_kdc = float(G.get("kdc", 50.0))

    def _load_controller(self):
        from onnx2torch import convert
        tl = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        p = self.cfg["env"]["controller"]["onnx"]
        p = p if os.path.isabs(p) else os.path.join(tl, p)
        self.ctrl = convert(p).eval().to(self.device)
        for prm in self.ctrl.parameters():
            prm.requires_grad_(False)

    # --------------------------------------------------------------- helpers
    def _refresh(self):
        g = self.gym
        g.refresh_actor_root_state_tensor(self.sim); g.refresh_dof_state_tensor(self.sim)
        g.refresh_rigid_body_state_tensor(self.sim); g.refresh_net_contact_force_tensor(self.sim)
        g.refresh_jacobian_tensors(self.sim)
        q = self._rb[:, self.pad_body, 3:7]
        self.ee_orn[:] = q
        self.ee_pos[:] = self._rb[:, self.pad_body, :3] + quat_apply(q, self.padc)
        _, _, yaw = get_euler_xyz(self._robot_root_states[:, 3:7])
        z = torch.zeros_like(yaw)
        self.base_yaw_quat[:] = quat_from_euler_xyz(z, z, yaw)
        self.base_obj_dis[:] = torch.norm(self._obj_pos()[:, :2] - self._robot_root_states[:, :2], dim=1)

    def _jaw_contact(self):
        # Net jaw contact also counts table contact, so it is trusted only while
        # the cube centre is inside the measured jaw box.
        lc = quat_rotate_inverse(self.ee_orn, self._obj_pos() - self.ee_pos)
        in_jaw = (lc[:, 0].abs() <= JAW_BOX[0]) & (lc[:, 1].abs() <= JAW_BOX[1]) & (lc[:, 2].abs() <= JAW_BOX[2])
        f = torch.stack([torch.norm(self._cf[:, b], dim=-1) for b in self.jaw_bodies], 1)
        return in_jaw, f

    def _grasp_mask(self):
        in_jaw, f = self._jaw_contact()
        return self.gripper_close & in_jaw & (f.min(1).values > GRASP_MIN_FORCE)

    def _cube_jaw_force(self):
        in_jaw, f = self._jaw_contact()
        return f.mean(1) * in_jaw.float()

    def _cube_finger_force(self):
        return self._cube_jaw_force()

    def _ensure_auto_latches(self):
        if hasattr(self, "reach_armed"):
            return
        N, d = self.num_envs, self.device
        if not hasattr(self, "squat_latch"):
            self.squat_latch = torch.zeros(N, dtype=torch.bool, device=d)
            self.lift_latch = torch.zeros(N, dtype=torch.bool, device=d)
            self.hold_ctr = torch.zeros(N, dtype=torch.long, device=d)
        self.reach_armed = torch.zeros(N, dtype=torch.bool, device=d)
        self.squat_stall = torch.zeros(N, dtype=torch.long, device=d)
        names = self.gym.get_actor_rigid_body_names(self.envs[0], 0)
        # Thin table: knees under the top are expected; only torso/pelvis/left-arm abort deepen.
        self._squat_guard_ids = [i for i, n in enumerate(names)
                                 if (n == "pelvis" or "torso" in n
                                     or (n.startswith("left_") and any(k in n for k in ("shoulder", "elbow", "wrist", "dex1"))))]
        self._head_body = names.index("head_link") if "head_link" in names else None

    def _auto_height(self, a, h_prev):
        """Automatic squat (heightActionMode: auto). Standing until close + roughly facing the cube,
        then lower to a table-dependent height; after a firm hold, stand back up. a9 = +-auto_resid.
        With autoReachAfterSquat: freeze arm until squat settles (reach_armed), then allow reach;
        micro-step if the hand is still short. Knee contact under a thin table is allowed."""
        self._ensure_auto_latches()
        yq, pel = self.base_yaw_quat, self._robot_root_states[:, :3]
        cube_l = quat_rotate_inverse(yq, self._obj_pos() - pel)
        _dist = torch.norm(cube_l[:, :2], dim=1)
        heading = torch.atan2(cube_l[:, 1], cube_l[:, 0])
        aligned = heading.abs() < self.auto_align_yaw
        self.squat_latch |= (_dist < self.auto_dist) & aligned
        self.hold_ctr = torch.where(self._grasp_mask(), self.hold_ctr + 1, torch.clamp(self.hold_ctr - 1, min=0))
        self.lift_latch |= self.hold_ctr >= self.auto_lift_steps
        # 0.37*table+0.18 (floor 0.24) put the pelvis under a low table and the
        # head through the top. Keep the pelvis at least 6 cm above the top and
        # at least 0.46 m, and stop descending when the head is within 12 cm.
        squat_cmd = torch.clamp(self.auto_slope * self.table_heights + self.auto_icpt, 0.46, 0.74)
        close_enough = self.curr_dist < 0.08
        res = self.auto_resid * torch.clamp(a[:, 9], -1.0, 1.0)
        tgt_sq = torch.clamp(squat_cmd + res, 0.46, 0.74)
        tgt_lift = torch.clamp(0.74 + res, 0.24, 0.74)
        h_tgt = torch.where(self.lift_latch, tgt_lift,
                            torch.where(self.squat_latch, tgt_sq, torch.full_like(squat_cmd, 0.74)))
        at_depth = h_prev <= squat_cmd + 0.05
        h_tgt = torch.where(self.squat_latch & close_enough & at_depth & (~self.lift_latch) & (h_tgt < h_prev),
                            h_prev, h_tgt)
        blocked = self._cf[:, self._squat_guard_ids].norm(dim=-1).max(1).values > self.auto_contact_n
        h_tgt = torch.where(blocked & (h_tgt < h_prev), h_prev, h_tgt)  # hold, don't bounce upward
        if self._head_body is not None:
            near = self.base_obj_dis < 0.50
            head_clear = self._rb[:, self._head_body, 2] - self.table_heights
            low_head = self.squat_latch & (~self.lift_latch) & near & (head_clear < 0.12) & (h_tgt < h_prev)
            h_tgt = torch.where(low_head, h_prev, h_tgt)
        self.squat_stall = torch.where(self.squat_latch & (~self.lift_latch),
                                       self.squat_stall + 1, torch.zeros_like(self.squat_stall))
        self.reach_armed |= self.squat_latch & (
            (h_prev <= squat_cmd + self.auto_ready_tol)
            | close_enough
            | (h_prev < self.auto_reach_arm_h))
        self.reach_armed |= self.lift_latch
        self.reach_armed |= self.squat_latch & (self.squat_stall >= 40)
        self._squat_cmd = squat_cmd
        # Drop 1 cm per step. The old 4 cm step pitched the head in before the legs bent.
        return h_prev + torch.clamp(h_tgt - h_prev, -0.01, self.height_rate)

    def goal_world(self):
        yq, pel = self.base_yaw_quat, self._robot_root_states[:, :3]
        tq = quat_mul(yq, quat_from_euler_xyz(self.goal_rpy[:, 0], self.goal_rpy[:, 1], self.goal_rpy[:, 2]))
        return pel + quat_apply(yq, self.goal_pos), tq

    def _apply_actions(self, actions):
        self.last_actions[:] = self.actions
        self.actions[:] = actions
        if self.lock_ee_orn:   # gripper orientation held
            self.actions[:, 3:6] = 0.0
        if self.mask_arm:
            self.actions[:, 0:6] = 0.0
            self.actions[:, 6] = 1.0
            self.actions[:, 9] = 0.0   # hold pelvis height: walk training pushed the squat action to ~+1.2
        # squat-then-reach: freeze arm until squat has settled
        if self.height_mode == "auto" and self.auto_reach_after_squat:
            self._ensure_auto_latches()
            freeze = ~self.reach_armed
            self.actions[freeze, 0:6] = 0.0
            self.actions[freeze, 6] = 1.0
        if self.near_goal_stop:  # == b1z1_pickmulti.step: zero base commands within threshold
            self.extras["replaced_action"] = torch.clone(self.actions)
            near = self.base_obj_dis < self.base_object_distace_threshold
            self.actions[near, 7:9] = 0.0
        a = torch.clamp(self.actions, -1.0, 1.0)
        self.goal_pos[:] = torch.max(torch.min(self.goal_pos + 0.02 * a[:, 0:3], self.goal_hi), self.goal_lo)
        yq, pel = self.base_yaw_quat, self._robot_root_states[:, :3]
        sh = quat_rotate_inverse(yq, self._rb[:, self.sh_body, :3] - pel)
        v = self.goal_pos - sh
        nv = torch.norm(v, dim=1, keepdim=True)
        rr = self.reach_radius if self.reach_radius > 0 else 1e9
        self.goal_clamped[:] = (nv.squeeze(1) > rr) | (self.goal_pos <= self.goal_lo + 1e-4).any(1) | (self.goal_pos >= self.goal_hi - 1e-4).any(1)
        self.goal_pos[:] = sh + v * torch.clamp(rr / (nv + 1e-9), max=1.0)
        # A closed gripper pressed into the table reads 22/36/72 N at 5/10/20 mm and
        # spikes far higher in some environments. Floor the pad-centre goal above the tabletop when over the table.
        gw = pel + quat_apply(yq, self.goal_pos)
        tp = self._table_root_states[:, :2]
        over = ((gw[:, 0] - tp[:, 0]).abs() <= 0.5 * self.table_dims.x + 0.05) & \
               ((gw[:, 1] - tp[:, 1]).abs() <= 0.5 * self.table_dims.y + 0.05)
        zf = self.table_heights + self.goal_table_clear - pel[:, 2]
        at_floor = over & (self.goal_pos[:, 2] < zf)
        self.goal_pos[:, 2] = torch.where(at_floor, zf, self.goal_pos[:, 2])
        self.goal_clamped |= at_floor
        self.goal_rpy[:] = _wrap(self.goal_rpy + 0.05 * a[:, 3:6])
        self.gripper_close[:] = a[:, 6] < 0.0
        vx, wz = 0.6 * a[:, 7], 0.6 * a[:, 8]
        h_prev = self.commands[:, 3]
        if self.height_mode == "auto":
            h = self._auto_height(a, h_prev)
        elif self.height_mode == "delta":
            h = torch.clamp(h_prev + self.height_rate * torch.clamp(a[:, 9], -1.0, 1.0), 0.24, 0.74)
        else:
            h_tgt = 0.74 + 0.5 * torch.clamp(a[:, 9], -1.0, 0.0)
            h = h_prev + torch.clamp(h_tgt - h_prev, -self.height_rate, self.height_rate)
        if self.small_value_set_zero:
            keep = ((vx.abs() > LIN_VEL_X_CLIP) | (wz.abs() > ANG_VEL_YAW_CLIP)).float()
            vx, wz = vx * keep, wz * keep
        # Creep while squatted if hand still short / off-center; stop shoving on hard hand contact.
        squatted = h < self.no_walk_below
        micro = torch.zeros_like(squatted)
        if self.height_mode == "auto" and self.auto_reach_after_squat and hasattr(self, "squat_latch"):
            err = quat_rotate_inverse(yq, self._obj_pos() - self.ee_pos)
            hand_short = self.curr_dist > self.auto_micro_dist
            room = self.base_obj_dis > self.auto_micro_stop
            want = squatted & self.squat_latch & (~self.lift_latch) & (~self.gripper_close)
            hand_ids = [self.pad_body] + list(self.jaw_bodies)
            hand_f = self._cf[:, hand_ids].norm(dim=-1).max(1).values
            soft = hand_f < 8.0
            pel_z = self._robot_root_states[:, 2]
            if self._head_body is not None:
                head_clear = self._rb[:, self._head_body, 2] - self.table_heights
            else:
                head_clear = torch.ones_like(pel_z)
            # Creeping while the squat is still dropping, or with the head near the top, shoves the robot in.
            settled = (pel_z <= self._squat_cmd + 0.05) & (head_clear > 0.12) & (pel_z > 0.42)
            micro_fwd = want & hand_short & room & soft & settled & (err[:, 0] > 0.01)
            need_yaw = want & soft & settled & (err[:, 1].abs() > 0.02)
            vx = torch.where(micro_fwd, torch.full_like(vx, self.auto_micro_vx), vx)
            wz = torch.where(need_yaw, torch.clamp(2.0 * err[:, 1], -self.auto_micro_wz, self.auto_micro_wz), wz)
            wz = torch.where(need_yaw & (wz.abs() > 0) & (wz.abs() < ANG_VEL_YAW_CLIP + 1e-3),
                             torch.sign(wz) * (ANG_VEL_YAW_CLIP + 0.05), wz)
            micro = micro_fwd | need_yaw
        vx = torch.where(squatted & ~micro, torch.zeros_like(vx), vx)
        wz = torch.where(squatted & ~micro, torch.zeros_like(wz), wz)
        if self.stop_pick:
            vx = torch.where(self.gripper_close, torch.zeros_like(vx), vx)
            wz = torch.where(self.gripper_close, torch.zeros_like(wz), wz)
        self.commands[:, 0] = vx; self.commands[:, 1] = 0.0; self.commands[:, 2] = wz; self.commands[:, 3] = h
        if self.wp_idx is not None:
            self.pos_tgt[:, self.wp_idx] = torch.clamp(self.lean_target, -0.50, 0.50)

    def _controller_obs(self):
        rq = self._robot_root_states[:, 3:7]
        angv = quat_rotate_inverse(rq, self._robot_root_states[:, 10:13])
        grav = quat_rotate_inverse(rq, self.gvec)
        return torch.cat([self.commands[:, :3] * self.cmd_scale, self.commands[:, 3:4], angv * 0.5, grav,
                          self._dof_pos[:, self.idx27] - self.D27, self._dof_vel[:, self.idx27] * 0.05,
                          self.low_act], 1)

    def _arm_ik(self):
        tgt, tq = self.goal_world()
        q = self.ee_orn
        rr = quat_apply(q, self.padc)
        Ja = self._jac[:, self.pad_body, 3:, :][:, :, self.jac_cols]
        J = self._jac[:, self.pad_body, :3, :][:, :, self.jac_cols] - torch.bmm(_skew(rr), Ja)
        e = tgt - self.ee_pos
        e = e * torch.clamp(self.ik_pos_clip / (torch.norm(e, dim=1, keepdim=True) + 1e-9), max=1.0)
        eo = _quat_err(tq, q)
        eo = eo * torch.clamp(0.3 / (torch.norm(eo, dim=1, keepdim=True) + 1e-9), max=1.0)
        J6 = torch.cat([J, self.ik_w_ori * Ja], 1)
        e6 = torch.cat([e, self.ik_w_ori * eo], 1)
        dq = torch.bmm(J6.transpose(1, 2),
                       torch.linalg.solve(torch.bmm(J6, J6.transpose(1, 2)) + self.eye6, e6.unsqueeze(-1))).squeeze(-1)
        dq = torch.nan_to_num(dq).clamp(-0.05, 0.05)
        dq[self.goal_pending] = 0.0
        ri = self.rarm_idx
        # integrate on the commanded target: rebasing on measured q stalls when the arm lags
        g_off = torch.clamp(self.tau_g / self.kp_arm, -0.3, 0.3) * float(self.grav_comp)
        base = self.pos_tgt[:, ri] - self._prev_goff
        cmd = base + dq
        if self.arm_lead_max > 0:
            qm = self._dof_pos[:, ri]
            cmd = torch.max(torch.min(cmd, qm + self.arm_lead_max), qm - self.arm_lead_max)
        self.pos_tgt[:, ri] = torch.max(torch.min(cmd + g_off, self.dof_upper[ri]), self.dof_lower[ri])
        self._prev_goff = g_off

    def _resolve_pending_goals(self):
        if not self.goal_pending.any():
            return
        m = self.goal_pending
        yq, pel = self.base_yaw_quat, self._robot_root_states[:, :3]
        gp = quat_rotate_inverse(yq, self.ee_pos - pel)
        r, p, y = get_euler_xyz(quat_mul(quat_conjugate(yq), self.ee_orn))
        self.goal_pos[m] = gp[m]
        self.goal_rpy[m] = _wrap(torch.stack([r, p, y], 1))[m]
        self.goal_pending[:] = False

    def _arm_gravity_torque(self):
        B, nb = self.arm_bodies, len(self.arm_bodies)
        J = self._jac[:, B][..., self.jac_cols]                       # (N, nb, 6, 7)
        rot = self._rb[:, B, 3:7].reshape(-1, 4)
        r = quat_apply(rot, self.arm_com.repeat(self.num_envs, 1)).view(self.num_envs, nb, 3)
        Jl, Ja = J[:, :, :3], J[:, :, 3:]
        sk = _skew(r.reshape(-1, 3)).view(self.num_envs, nb, 3, 3)
        Jc = Jl - sk @ Ja                                               # COM point jacobian
        F = torch.zeros(nb, 3, device=self.device); F[:, 2] = 9.81 * self.arm_mass
        return torch.einsum('nbij,bi->nj', Jc, F)                      # counter-gravity torque

    def _controller_step(self):
        with torch.no_grad():
            a = self.ctrl(self.hist)
        self.low_act = torch.clamp(a, -100.0, 100.0)
        self.leg_tgt = self.D27[:12] + 0.25 * self.low_act
        self.tau_g = self._arm_gravity_torque()
        self._arm_ik()

    def _substep(self):
        li = self.leg_idx
        tau = self.kp_leg * (self.leg_tgt - self._dof_pos[:, li]) - self.kd_leg * self._dof_vel[:, li]
        eff = self.dof_effort[li]
        self.torque.zero_()
        self.torque[:, li] = torch.max(torch.min(tau, eff), -eff)
        f0, f1 = self.fing
        q1, q2 = self._dof_pos[:, f0], self._dof_pos[:, f1]
        v1, v2 = self._dof_vel[:, f0], self._dof_vel[:, f1]
        eo, ev = q1 - q2, v1 - v2
        c = self.gripper_close
        t1 = torch.where(c, -self.grip_force - self.grip_kc * eo - self.grip_kdc * ev - 5.0 * v1,
                         2000.0 * (self.dof_upper[f0] - q1) - 50.0 * v1)
        t2 = torch.where(c, -self.grip_force + self.grip_kc * eo + self.grip_kdc * ev - 5.0 * v2,
                         2000.0 * (self.dof_upper[f1] - q2) - 50.0 * v2)
        self.torque[:, f0] = torch.clamp(t1, -20.0, 20.0)
        self.torque[:, f1] = torch.clamp(t2, -20.0, 20.0)
        self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torque))
        self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(self.pos_tgt))
        self.gym.simulate(self.sim)
        if self.device == "cpu":
            self.gym.fetch_results(self.sim, True)
        self.gym.refresh_dof_state_tensor(self.sim)

    # ------------------------------------------------------------------ loop
    def step(self, actions):
        import time as _t
        if not hasattr(self, '_tm'):
            self._tm = {'n': 0, 'env': 0.0, 'phys': 0.0, 'wall0': _t.time()}
        torch.cuda.synchronize(); _t0 = _t.time()
        self._apply_actions(actions.to(self.device))
        for _ in range(self.control_freq_low):
            self._controller_step()
            torch.cuda.synchronize(); _p0 = _t.time()
            for _ in range(self.control_freq_inv):
                self._substep()
            torch.cuda.synchronize(); self._tm['phys'] += _t.time() - _p0
            self._refresh()
            self._resolve_pending_goals()
            self._update_task_state()
            self.hist = torch.cat([self.hist[:, H_OBS:], self._controller_obs()], 1)
            if not self.headless:
                self.render()
        self.post_physics_step()
        torch.cuda.synchronize(); self._tm['env'] += _t.time() - _t0; self._tm['n'] += 1
        if self._tm['n'] >= 100:
            n = self._tm['n']; wall = (_t.time() - self._tm['wall0']) / n
            logger.info(f"[timing] env_step={self._tm['env']/n:.3f}s physics={self._tm['phys']/n:.3f}s "
                        f"policy_step(wall)={wall:.3f}s resets={dict(self.term_counts)}")
            self._tm = {'n': 0, 'env': 0.0, 'phys': 0.0, 'wall0': _t.time()}
            for k in self.term_counts: self.term_counts[k] = 0
        self.extras["time_outs"] = self.timeout_buf.to(self.rl_device)
        self.obs_dict["obs"] = torch.clamp(self.obs_buf, -self.clip_obs, self.clip_obs).to(self.rl_device)
        return self.obs_dict, self.rew_buf.to(self.rl_device), self.reset_buf.to(self.rl_device), self.extras

    def post_physics_step(self):
        self.progress_buf += 1
        self.global_step_counter += 1
        self._update_task_state()
        self.check_termination()
        self.compute_reward()
        ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if len(ids) > 0:
            self.reset_idx(ids)
        self._compute_observations()

    def _update_task_state(self):
        # == b1z1_pickmulti._update_curr_dist (definitions, extras names) ==
        cube = self._cube_root_states[:, :3]
        self.curr_dist[:] = torch.norm(self.ee_pos - cube, dim=-1)
        self.closest_dist = torch.where(self.closest_dist < 0, self.curr_dist, torch.minimum(self.closest_dist, self.curr_dist))
        self.min_base_obj_dis = torch.minimum(self.min_base_obj_dis, self.base_obj_dis)
        self.extras["base_obj_dis"] = self.base_obj_dis.mean().item()
        self.extras["min_base_obj_dis"] = self.min_base_obj_dis.mean().item()
        # Near-table mean. Population min_base_obj_dis floors ~0.45 because of the
        # walk-in slice, so it cannot certify the 0.34 m squat stop.
        from eureka_extensions.approach_stop import arrived_base_obj_dis as _arrived_base
        self.extras["arrived_base_obj_dis"] = _arrived_base(self.base_obj_dis)
        self.extras["curr_dist"] = self.curr_dist.mean().item()
        self.extras["closest_dist"] = self.closest_dist.mean().item()
        self.curr_height[:] = cube[:, 2] - self.table_heights - self.init_height
        self.highest_object = torch.where(self.highest_object < 0, self.curr_height,
                                          torch.maximum(self.highest_object, self.curr_height))
        grip6 = self.actions[:, 6]
        gmask = self._grasp_mask()
        self.extras["grasp_rate"] = gmask.float().mean().item()
        hmask = gmask & (self.curr_height > 0.005) & (self.ee_forward_dot_cube > 0.3)
        self.extras["held_rate"] = hmask.float().mean().item()
        self.extras["lifted_rate"] = self.lifted_object.float().mean().item()
        ng = gmask.float().sum().item()
        if ng > 0:
            self.extras["diag_grasp_mean_height"] = (self.curr_height * gmask.float()).sum().item() / ng
            self.extras["diag_grasp_mean_dist"] = (self.curr_dist * gmask.float()).sum().item() / ng
        else:
            self.extras["diag_grasp_mean_height"] = 0.0
            self.extras["diag_grasp_mean_dist"] = 0.0
        self.extras["diag_frac_gripper_closed"] = (grip6 < -0.3).float().mean().item()
        self.extras["pelvis_height"] = self._robot_root_states[:, 2].mean().item()
        self.extras["diag_frac_cube_offtable"] = (self.curr_height > 0.01).float().mean().item()
        mv = self.curr_height > 0.01
        nmv = mv.float().sum().item()
        self.extras["diag_offtable_mean_dist"] = ((self.curr_dist * mv.float()).sum().item() / nmv) if nmv > 0 else 0.0

    def check_termination(self):
        rq = self._robot_root_states[:, 3:7]
        grav = quat_rotate_inverse(rq, self.gvec)
        fell = (torch.norm(grav[:, :2], dim=1) > 0.8) | (torch.norm(self._cf[:, self.torso_body], dim=1) > 10.0) \
            | (self._robot_root_states[:, 2] < 0.15)
        timeout = self.progress_buf >= self.max_episode_length - 1
        # distance from the TABLE, not the spawn point: the robot must be free to walk 2 m in
        wander = torch.norm(self._robot_root_states[:, :2] - self._table_root_states[:, :2], dim=1) > self.max_wander
        # b1z1_base: ik_fail near the table (goal-vs-hand height gap > 0.2 m)
        tgt, _ = self.goal_world()
        ik_fail = ((self.ee_pos[:, 2] - tgt[:, 2]) > 0.2) & (self.base_obj_dis < self.base_object_distace_threshold) \
            & (~self.goal_pending)
        # == b1z1_pickmulti.check_termination ==
        cube_h = self._cube_root_states[:, 2]
        d1 = torch.norm(self._cube_root_states[:, :3] - self.ee_pos, dim=-1)
        self.lifted_now = ((cube_h - self.table_heights) > (self.cube_half_size + self.lifted_success_threshold)) & (d1 < 0.1)
        drop = (~self.lifted_now) & self.lifted_object
        self.lifted_object = ((cube_h - self.table_heights - self.init_height) > self.lifted_success_threshold) & (d1 < 0.1)
        cubefall = cube_h < self.table_heights
        if float(os.environ.get("NO_CUBEFALL_RESET", "0")) >= 0.5:
            cubefall = torch.zeros_like(cubefall)
        bad = (~torch.isfinite(self._robot_root_states).all(1)) | (~torch.isfinite(self._dof_pos).all(1)) \
            | (self._robot_root_states[:, 7:13].abs().max(1).values > 50.0) | (self._robot_root_states[:, 2] > 3.0) \
            | (~torch.isfinite(self._cube_root_states).all(1))
        if bad.any():
            self._root_states[:] = torch.nan_to_num(self._root_states, nan=0.0, posinf=0.0, neginf=0.0)
            self._dof_state[:] = torch.nan_to_num(self._dof_state, nan=0.0, posinf=0.0, neginf=0.0)
        self.timeout_buf[:] = timeout
        self.reset_buf[:] = fell | timeout | ik_fail | drop | cubefall | bad | wander
        for k, v in (("fell", fell), ("timeout", timeout), ("drop", drop), ("cubefall", cubefall), ("ik_fail", ik_fail), ("bad", bad), ("wander", wander)):
            self.term_counts[k] = self.term_counts.get(k, 0) + int(v.sum())
        self.extras["fell_rate"] = fell.float().mean().item()

    # ------------------------------------------------------------ eureka reward
    def _load_eureka_params(self, params_path):
        import json
        if not os.path.isfile(params_path):
            raise FileNotFoundError(params_path)
        data = json.load(open(params_path))
        if "schema" not in data:
            raise ValueError(f"[EurekaReward] params file missing 'schema' block: {params_path}")
        out = {}
        for k, ent in data["schema"].items():
            if not isinstance(ent, dict) or "value" not in ent:
                raise ValueError(f"[EurekaReward] schema entry '{k}' malformed in {params_path}")
            out[k] = float(ent["value"])
        return out

    def _eureka_load(self):
        import importlib.util as ilu
        import yaml
        multi = os.environ.get("EUREKA_REWARD_PATHS")
        paths = [os.path.abspath(x.strip()) for x in multi.split(",") if x.strip()] if multi \
            else [os.path.abspath(os.environ["EUREKA_REWARD_PATH"])]
        for _p in paths:
            if not os.path.isfile(_p):
                raise FileNotFoundError(f"reward file not found: {_p} (cwd={os.getcwd()}); pass absolute paths")
        mp = os.environ.get("EUREKA_PARAMS_PATHS")
        if mp:
            pps = [x.strip() for x in mp.split(",")]
        else:
            sp = os.environ.get("EUREKA_PARAMS_PATH")
            pps = [sp] if sp else [None] * len(paths)
        while len(pps) < len(paths):
            pps.append(None)
        fns, ppaths, plist, pmt = [], [], [], []
        for i, path in enumerate(paths):
            spec = ilu.spec_from_file_location(f"eureka_reward_stage{i}", path)
            mod = ilu.module_from_spec(spec); spec.loader.exec_module(mod)
            fns.append(mod.compute_reward_eureka)
            logger.info(f"[EurekaReward] Stage {i}: loaded reward from {path}")
            pp = os.path.abspath(pps[i] or os.path.join(os.path.dirname(path), "eureka_params.json"))
            ppaths.append(pp)
            try:
                plist.append(self._load_eureka_params(pp))
                pmt.append(os.path.getmtime(pp))
            except FileNotFoundError:
                plist.append({})
                pmt.append(0.0)
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        man = yaml.safe_load(open(os.path.join(repo, "embodiments", self.MANIFEST, "manifest.yaml")))
        self._sig_names = [a["name"] for a in man["reward_signature"]]
        # assign only after everything loaded, so a failed load is retried and its real error logged
        self._eureka_params_paths, self._eureka_params_list, self._eureka_params_mtimes = ppaths, plist, pmt
        self._eureka_reward_fns = fns
        assert self._sig_names[-1] == "params", "manifest signature must end with params"

    def _eureka_reload_current(self):
        k = len(self._eureka_params_paths) - 1
        pp = self._eureka_params_paths[k]
        try:
            mt = os.path.getmtime(pp)
        except OSError:
            return
        if mt > self._eureka_params_mtimes[k]:
            try:
                self._eureka_params_list[k] = self._load_eureka_params(pp)
                logger.info(f"[EurekaReward] Reloaded stage {k} params ({len(self._eureka_params_list[k])} keys) from {pp}")
            except Exception as e:
                logger.error(f"[EurekaReward] Failed to reload stage {k} params: {type(e).__name__}: {e}. Continuing with previous values.")
            self._eureka_params_mtimes[k] = mt

    def _eureka_state(self):
        fwd = quat_apply(self.ee_orn, torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1))
        ov = self._cube_root_states[:, :3] - self.ee_pos
        on = torch.norm(ov, dim=1, keepdim=True).clamp(min=1e-6)
        self.ee_forward_dot_cube = torch.sum(fwd * (ov / on), dim=1)
        up = quat_apply(self.ee_orn, torch.tensor([0.0, 0.0, 1.0], device=self.device).repeat(self.num_envs, 1))
        self.ee_palm_dot_down = -up[:, 2]
        self.cube_z_vel = self._cube_root_states[:, 9]
        return dict(
            curr_dist=self.curr_dist, curr_height=self.curr_height, base_obj_dis=self.base_obj_dis,
            lifted_object=self.lifted_object.float(), lifted_now=self.lifted_now.float(),
            highest_object=self.highest_object, ee_pos=self.ee_pos, ee_orn=self.ee_orn,
            base_yaw_quat=self.base_yaw_quat, cube_pos=self._cube_root_states[:, :3],
            robot_base_pos=self._robot_root_states[:, :3], robot_base_vel=self._robot_root_states[:, 7:10],
            dof_vel=self._dof_vel, actions=torch.clamp(self.actions, -1.0, 1.0),
            last_actions=torch.clamp(self.last_actions, -1.0, 1.0), commands=self.commands,
            table_heights=self.table_heights,
            lifted_success_threshold=float(self.lifted_success_threshold),
            lifted_init_threshold=float(self.lifted_init_threshold),
            base_object_distance_threshold=float(self.base_object_distace_threshold),
            global_step_counter=float(self.global_step_counter),
            ee_forward_dot_cube=self.ee_forward_dot_cube, ee_palm_dot_down=self.ee_palm_dot_down,
            cube_z_vel=self.cube_z_vel, closest_dist=self.closest_dist, min_base_obj_dis=self.min_base_obj_dis,
            gripper_force=self._cube_jaw_force())

    def _eureka_stage_rewards(self):
        S = self._eureka_state()
        args = [S[n] for n in self._sig_names[:-1]]
        outs = []
        for fn, prm in zip(self._eureka_reward_fns, self._eureka_params_list):
            outs.append(fn(*args, prm))
        return outs

    def compute_reward(self):
        self.rew_buf[:] = 0.0
        if os.environ.get("EUREKA_REWARD_PATH") or os.environ.get("EUREKA_REWARD_PATHS"):
            try:
                if not hasattr(self, "_eureka_reward_fns"):
                    self._eureka_load()
                self._eureka_reload_current()
                if os.environ.get("EUREKA_PURE_COMPOSE", "1") != "1":
                    raise RuntimeError("G1D1PickMulti supports pure composition only (legacy gates are B1Z1-specific)")
                outs = self._eureka_stage_rewards()
                tags = ["nav", "manip", "lift"]
                comp = {}
                for i, (r, rd) in enumerate(outs):
                    tag = tags[i] if i < len(tags) else f"stage{i}"
                    for k, v in rd.items():
                        comp[f"{tag}/{k}"] = v
                self.rew_buf[:] = torch.stack([r for r, _ in outs], 0).sum(0)
                if not hasattr(self, "_pure_compose_logged"):
                    self._pure_compose_logged = True
                    logger.info(f"[pure_compose] summing {len(outs)} eureka layers; legacy gates/bonuses inactive")
                self._log_behavior()
                self.rew_dict = comp
                for k, v in comp.items():
                    self.extras[k] = v.mean()
                    if k not in self.episode_sums:
                        self.episode_sums[k] = torch.zeros(self.num_envs, device=self.device)
                    self.episode_sums[k] += v
            except Exception as e:
                import traceback
                logger.warning(f"[EurekaReward] {type(e).__name__}: {e}\n{traceback.format_exc()}")
        # gt_reward: same functions as b1z1_base (reward_vec_task)
        try:
            ga, _ = self._reward_approaching()
            gl, _ = self._reward_lifting()
            gp, _ = self._reward_pick_up()
            self.extras["gt_reward"] = (ga + gl + gp).mean().item()
            self.extras["gpt_reward"] = self.rew_buf.mean().item()
        except Exception as e:
            self.extras["gpt_reward"] = self.rew_buf.mean().item()
            if not hasattr(self, "_gt_warned"):
                self._gt_warned = True
                logger.warning(f"[gt_reward] unavailable: {type(e).__name__}: {e}")

    def _log_behavior(self):
        if (int(self.global_step_counter) + self.behavior_step0) % 500 != 0:
            return
        cd, close, grip, ch = self.curr_dist, self.closest_dist, self.actions[:, 6], self.curr_height
        sr = self.lifted_object.float().mean().item()
        cm = self._grasp_mask().float()
        gr = cm.mean().item()
        fc = (grip < -0.3).float().mean().item()
        ng = cm.sum().item()
        gh = (ch * cm).sum().item() / ng if ng > 0 else 0.0
        gd = (cd * cm).sum().item() / ng if ng > 0 else 0.0
        off = (ch > 0.01).float().mean().item()
        mv = (ch > 0.01).float(); nmv = mv.sum().item()
        off_d = (cd * mv).sum().item() / nmv if nmv > 0 else 0.0
        ffall = torch.stack([torch.norm(self._cf[:, b], dim=-1) for b in self.jaw_bodies], 1).max(1).values
        fq90, fmx = torch.quantile(ffall, 0.9).item(), ffall.max().item()
        bm, mbm = self.base_obj_dis.mean().item(), self.min_base_obj_dis.mean().item()
        _ab = float(self.extras.get("arrived_base_obj_dis", 2.0))
        _nrb = self.num_robot_bodies   # contact partners: table body, then cube body
        tfm = self._cf[:, _nrb].norm(dim=-1).max().item(); cfm = self._cf[:, _nrb + 1].norm(dim=-1).max().item()
        if not hasattr(self, '_diag_ids'):
            _nm = self.gym.get_actor_rigid_body_names(self.envs[0], 0)
            self._diag_ids = ([i for i, n in enumerate(_nm) if n.startswith('left_') and any(k in n for k in ('shoulder', 'elbow', 'wrist', 'hand', 'rubber', 'dex1'))],
                              [i for i, n in enumerate(_nm) if 'knee' in n or 'hip' in n])
        lam = self._cf[:, self._diag_ids[0]].norm(dim=-1).max().item() if self._diag_ids[0] else float('nan')
        lgm = self._cf[:, self._diag_ids[1]].norm(dim=-1).max().item()
        _near = self.base_obj_dis < 0.5   # squat diagnostics at the table
        if int(_near.sum().item()) > 0:
            _a9 = self.actions[_near, 9]
            a9m, a9neg = _a9.mean().item(), (_a9 < 0).float().mean().item()
            hcn, pln = self.commands[_near, 3].mean().item(), self._robot_root_states[_near, 2].mean().item()
            cdn = self.curr_dist[_near].mean().item()
        else:
            a9m = a9neg = hcn = pln = cdn = float('nan')
        lc = quat_rotate_inverse(self.ee_orn, self._cube_root_states[:, :3] - self.ee_pos)
        if ng > 0:
            lx = (lc[:, 0] * cm).sum().item() / ng; ly = (lc[:, 1] * cm).sum().item() / ng
            lz = (lc[:, 2] * cm).sum().item() / ng; lay = (lc[:, 1].abs() * cm).sum().item() / ng
            ff = torch.stack([torch.norm(self._cf[:, b], dim=-1) for b in self.jaw_bodies], 1).mean(1)
            gf = (ff * cm).sum().item() / ng
            q = torch.quantile(ff[cm.bool()], torch.tensor([0.1, 0.5, 0.9], device=self.device))
            q10, q50, q90 = q[0].item(), q[1].item(), q[2].item()
            az = (self.actions[:, 2] * cm).sum().item() / ng
            dz = (0.02 * torch.clamp(self.actions[:, 2], -1, 1) * cm).sum().item() / ng
            gz = (self.goal_pos[:, 2] * cm).sum().item() / ng
            atc = (self.goal_clamped.float() * cm).sum().item() / ng
        else:
            lx = ly = lz = lay = gf = q10 = q50 = q90 = az = dz = gz = atc = 0.0
        fwd = self.ee_forward_dot_cube.mean().item(); palm = self.ee_palm_dot_down.mean().item()
        logger.info(f"[behavior] step={int(self.global_step_counter)} "
                    f"curr_dist[min/mean/max]={cd.min().item():.3f}/{cd.mean().item():.3f}/{cd.max().item():.3f} "
                    f"closest[min/mean]={close.min().item():.3f}/{close.mean().item():.3f} "
                    f"gripper[min/mean/max]={grip.min().item():+.3f}/{grip.mean().item():+.3f}/{grip.max().item():+.3f} "
                    f"height[max]={ch.max().item():.3f} "
                    f"orn[fwd/palm]={fwd:+.2f}/{palm:+.2f} "
                    f"grasp_rate={gr:.2%} "
                    f"held_rate={0.0:.2%} "
                    f"lifted_rate={sr:.2%} "
                    f"| DIAG frac_closed={fc:.2%} grasp_h={gh:.3f} grasp_d={gd:.3f} offtable={off:.2%} pelvis[mean]={self._robot_root_states[:, 2].mean():.3f} "
                    f"| GRASPLOCAL x={lx:+.4f} y={ly:+.4f} z={lz:+.4f} |y|={lay:.4f} GRIPF={gf:.2f} q10/50/90={q10:.1f}/{q50:.1f}/{q90:.1f} "
                    f"| ARM az={az:+.3f} dz={dz:+.5f} goalz={gz:+.3f} clamped={atc:.1%} off_d={off_d:.3f} GRIPF_all_q90/max={fq90:.1f}/{fmx:.1f} bdist[mean]={bm:.3f} bdist_min[mean]={mbm:.3f} arrived[mean]={_ab:.3f} NEAR a9={a9m:+.2f} a9neg={a9neg:.0%} hcmd={hcn:.3f} pel={pln:.3f} cd={cdn:.3f} TBLF_max={tfm:.0f} CUBF_max={cfm:.0f} LARM_max={lam:.0f} LEG_max={lgm:.0f}")

    def _compute_observations(self, env_ids=None):
        yq, pel = self.base_yaw_quat, self._robot_root_states[:, :3]
        rq = self._robot_root_states[:, 3:7]
        cube_l = quat_rotate_inverse(yq, self._obj_pos() - pel)
        tab_l = quat_rotate_inverse(yq, self._table_root_states[:, :3] - pel)
        tab = torch.cat([tab_l[:, :2], (self.table_heights - pel[:, 2]).unsqueeze(1)], 1)
        ee_l = quat_rotate_inverse(yq, self.ee_pos - pel)
        ee_q = quat_mul(quat_conjugate(yq), self.ee_orn)
        lin = quat_rotate_inverse(rq, self._robot_root_states[:, 7:10])
        ang = quat_rotate_inverse(rq, self._robot_root_states[:, 10:13])
        grav = quat_rotate_inverse(rq, self.gvec)
        ri = self.rarm_idx
        self.obs_buf[:] = torch.cat([
            cube_l, tab, ee_l, ee_q, self.goal_pos, self.goal_rpy, lin, ang, grav, self.commands,
            self._dof_pos[:, ri], self._dof_vel[:, ri] * 0.05, self._dof_pos[:, self.fing] * 10.0,
            pel[:, 2:3], torch.clamp(self.actions, -1.0, 1.0)], 1)

    def reset(self):
        return super().reset()

    def render_record(self, mode="rgb_array"):
        if self.rec_cam is None:
            return None
        for i, cam in enumerate(self.rec_cam):
            pel = self._robot_root_states[i, :3]; cube = self._cube_root_states[i, :3]
            yq = self.base_yaw_quat[i:i + 1]
            mid = 0.5 * (pel + cube); mid[2] = 0.75
            eye = mid + quat_apply(yq, torch.tensor([[0.35, -1.15, 0.35]], device=self.device))[0]
            self.gym.set_camera_location(cam, self.envs[i], gymapi.Vec3(*eye.tolist()), gymapi.Vec3(*mid.tolist()))
        self.gym.fetch_results(self.sim, True)
        self.gym.step_graphics(self.sim)
        self.gym.render_all_camera_sensors(self.sim)
        w, h = self.rec_wh
        return [self.gym.get_camera_image(self.sim, self.envs[i], cam, gymapi.IMAGE_COLOR).reshape(h, w, 4)
                for i, cam in enumerate(self.rec_cam)]

    def _place_task_objects(self, r, env_ids):
        """Edit the reset root states r (n, 3, 13) of table/object before they are written."""
        pass

    def _dof_reset_ids(self, env_ids):
        return self.robot_ids[env_ids]

    def reset_idx(self, env_ids):
        n, d = len(env_ids), self.device
        if n == 0:
            return
        r = self._initial_root[env_ids].clone()
        r[:, 0, :2] += torch_rand_float(-0.2, 0.2, (n, 2), device=d)
        yaw = torch_rand_float(-0.8, 0.8, (n, 1), device=d).squeeze(1)
        z = torch.zeros_like(yaw)
        r[:, 0, 3:7] = quat_from_euler_xyz(z, z, yaw)
        if self.table_height_fix is None:
            lo, hi = self.table_top_range
        else:
            lo = hi = float(self.table_height_fix)
        top = torch_rand_float(lo, hi, (n, 1), device=d).squeeze(1) if hi > lo else torch.full((n,), lo, device=d)
        r[:, 1, 2] = top - self.table_dims.z / 2.0
        self.table_heights[env_ids] = top
        lo_e, hi_e = self.cube_edge_band
        near_edge = -self.table_dims.x / 2.0
        r[:, 2, 0] = near_edge + torch_rand_float(lo_e, hi_e, (n, 1), device=d).squeeze(1)
        r[:, 2, 1] = torch_rand_float(-0.1, 0.1, (n, 1), device=d).squeeze(1)
        r[:, 2, 2] = top + self.init_height[env_ids]
        cyaw = torch_rand_float(-3.15, 3.15, (n, 1), device=d).squeeze(1)
        r[:, 2, 3:7] = quat_from_euler_xyz(z, z, cyaw)
        r[:, :, 7:] = 0.0
        self._place_task_objects(r, env_ids)
        self._root[env_ids] = r
        ids = torch.cat([self.robot_ids[env_ids], self.table_ids[env_ids], self.cube_ids[env_ids]])
        self.gym.set_actor_root_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self._root_states),
                                                     gymtorch.unwrap_tensor(ids), len(ids))
        self._dof_pos[env_ids] = self.default_dof
        self._dof_vel[env_ids] = 0.0
        rid = self._dof_reset_ids(env_ids)
        self.gym.set_dof_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self._dof_state),
                                              gymtorch.unwrap_tensor(rid), len(rid))
        self.pos_tgt[env_ids] = self.default_dof
        self._prev_goff[env_ids] = 0.0
        self.hist[env_ids] = 0.0
        self.low_act[env_ids] = 0.0
        self.leg_tgt[env_ids] = self.D27[:12]
        self.commands[env_ids] = 0.0; self.commands[env_ids, 3] = 0.74
        self.actions[env_ids] = 0.0; self.last_actions[env_ids] = 0.0
        self.gripper_close[env_ids] = False
        self.goal_pending[env_ids] = True
        # First episode per env starts at a random progress so envs don't reset in lockstep: lockstep resets made
        # every 1500-step [behavior] snapshot land on a reset and blocked sustain_readings conditions.
        if hasattr(self, "squat_latch"):   # auto squat: new episode starts standing
            self.squat_latch[env_ids] = False; self.lift_latch[env_ids] = False; self.hold_ctr[env_ids] = 0
            if hasattr(self, "reach_armed"):
                self.reach_armed[env_ids] = False
            if hasattr(self, "squat_stall"):
                self.squat_stall[env_ids] = 0
        _first = self.episode_counter[env_ids] == 0
        self.progress_buf[env_ids] = torch.where(_first, torch.randint_like(self.progress_buf[env_ids], 0, self.max_episode_length),
                                                 torch.zeros_like(self.progress_buf[env_ids]))
        self.reset_buf[env_ids] = 0
        self.timeout_buf[env_ids] = 0
        self.curr_dist[env_ids] = 0.0
        self.closest_dist[env_ids] = -1.0
        self.min_base_obj_dis[env_ids] = 2.0
        self.curr_height[env_ids] = 0.0
        self.highest_object[env_ids] = -1.0
        self.lifted_object[env_ids] = False
        self.lifted_now[env_ids] = False
        self.pick_counter[env_ids] = 0
        self.spawn_xy[env_ids] = self._root[env_ids, 0, :2]
        self.episode_counter[env_ids] += 1
