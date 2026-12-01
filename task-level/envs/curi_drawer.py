"""CURI: drive to the Sektion cabinet and pull the top drawer open (paper task 2).

Task definition and success: drawer_common. The cabinet replaces the cube actor and the
table is parked under the floor. The lift seed points the fingers down, so a roll about
that pose leaves the jaws horizontal. On goal resolve the fingers are pointed along base
+X and then rolled about hand +Z (wristRollDeg) so the jaws close vertically. That
orientation is held. Inside 1.00 m, drive toward the handle is capped at creep speed.
Inside creepInner that drive is switched off, including sideways drive that would
curve in. Turning and moving clearly away stay free. The check runs on every
controller step from the current yaw. Train with stop_pick on, as g1d1_drawer:
a closed gripper stops the base and the arm does the pull.
"""
import math
import os

import torch
from isaacgym.torch_utils import quat_apply, quat_from_euler_xyz, quat_mul, quat_rotate_inverse

from .curi_pickmulti import CURIPickMulti, JAW_BOX, _wrap, get_euler_xyz, logger
from .drawer_common import DrawerTask, configure_cabinet, drawer_body_index, load_cabinet


def _quat_from_columns(x, y, z):
    """(N,4) xyzw rotation whose columns are the images of the basis vectors."""
    R = torch.stack([x, y, z], -1)
    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    tr = m00 + m11 + m22
    q = torch.zeros(x.shape[0], 4, device=x.device, dtype=x.dtype)

    def _put(mask, qw, qx, qy, qz):
        q[:, 0] = torch.where(mask, qx, q[:, 0])
        q[:, 1] = torch.where(mask, qy, q[:, 1])
        q[:, 2] = torch.where(mask, qz, q[:, 2])
        q[:, 3] = torch.where(mask, qw, q[:, 3])

    c0 = tr > 0
    s0 = torch.sqrt((tr + 1.0).clamp(min=1e-12)) * 2
    _put(c0, 0.25 * s0, (m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0)
    c1 = (~c0) & (m00 > m11) & (m00 > m22)
    s1 = torch.sqrt((1.0 + m00 - m11 - m22).clamp(min=1e-12)) * 2
    _put(c1, (m21 - m12) / s1, 0.25 * s1, (m01 + m10) / s1, (m02 + m20) / s1)
    c2 = (~c0) & (~c1) & (m11 > m22)
    s2 = torch.sqrt((1.0 + m11 - m00 - m22).clamp(min=1e-12)) * 2
    _put(c2, (m02 - m20) / s2, (m01 + m10) / s2, 0.25 * s2, (m12 + m21) / s2)
    c3 = (~c0) & (~c1) & (~c2)
    s3 = torch.sqrt((1.0 + m22 - m00 - m11).clamp(min=1e-12)) * 2
    _put(c3, (m10 - m01) / s3, (m02 + m20) / s3, (m12 + m21) / s3, 0.25 * s3)
    return q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)


class CURIDrawer(DrawerTask, CURIPickMulti):
    MANIFEST = "curi_drawer"

    def __init__(self, cfg, *args, **kwargs):
        D = cfg["env"]["drawer"]
        self._drawer_read_cfg(cfg["env"])
        self.wrist_roll = math.radians(float(D.get("wristRollDeg", 90.0)))
        self.arrived_gate = float(D.get("arrivedGateDist", 1.20))
        self.lock_ee_orn = bool(cfg["env"].get("lockEeOrientation", True))
        self.creep_inner = float(cfg["env"].get("creepInner", 0.87))
        self.creep_max_drive = float(cfg["env"].get("creepMaxDrive", 0.4))
        # sign(drive) * cos(bearing) must be below this to count as moving away.
        self._drive_away_cos = -0.2
        super().__init__(cfg, *args, **kwargs)

    # ------------------------------------------------------------------ build
    def _create_object_asset(self, E):
        asset, self.cab_dof_names = load_cabinet(self.gym, self.sim, self.cab_friction)
        return asset

    def _table_object_start_poses(self):
        return self._hidden_table_transform(), self._cabinet_transform()

    def _create_envs(self):
        super()._create_envs()
        self.robot_dofs = self.num_dofs
        self.num_dofs = self.robot_dofs + len(self.cab_dof_names)
        for e in self.envs:
            self.drawer_local = configure_cabinet(self.gym, e, self.gym.get_actor_handle(e, 2), self.cab_dof_names,
                                                  self.drawer_damping, self.drawer_friction)
        self.drawer_dof = self.robot_dofs + self.drawer_local
        self.drawer_body = drawer_body_index(self.gym, self.envs[0], self.gym.get_actor_handle(self.envs[0], 2))
        print(f"[curi_drawer] robot_dofs={self.robot_dofs} cabinet_dofs={self.cab_dof_names} "
              f"drawer_dof={self.drawer_dof} drawer_body={self.drawer_body}", flush=True)

    def _init_tensors(self):
        super()._init_tensors()
        # The Jacobian belongs to the robot actor. num_dofs now includes the cabinet,
        # so the pick check (num_dofs + 6) misses and drops the floating-base column offset.
        if self._jac.shape[-1] == self.robot_dofs + 6:
            self.jac_cols = self.rarm_idx + 6
            self.jac_pad = self.pad_body
        self._drawer_init_buffers()
        self.table_heights[:] = 0.0
        self._jaw_y = torch.tensor([0.0, 1.0, 0.0], device=self.device).repeat(self.num_envs, 1)
        rpy = self._vertical_jaw_rpy(1)
        q = quat_from_euler_xyz(rpy[:, 0], rpy[:, 1], rpy[:, 2])
        yb = quat_apply(q, self._jaw_y[:1])
        zb = quat_apply(q, torch.tensor([[0.0, 0.0, 1.0]], device=self.device))
        if float(yb[0, 2].abs()) < 0.9 or float(zb[0, 0]) < 0.9:
            raise RuntimeError(f"vertical-jaw goal is wrong: hand+Y {yb.tolist()} hand+Z {zb.tolist()}")

    # ------------------------------------------------------- DrawerTask hooks
    def _drawer_body_state(self):
        return self._rb[:, self.drawer_body]

    def _drawer_dof_state(self):
        return self._dof[:, self.drawer_dof]

    def _jaw_point(self):
        return self.ee_pos

    def _jaw_forces(self):
        """Per-finger force. Cabinet-face contact is dropped unless the handle point is in JAW_BOX."""
        f = torch.stack([torch.norm(self._cf[:, b], dim=-1) for b in self.finger_bodies], 1)
        lc = quat_rotate_inverse(self.ee_orn, self.handle_pos - self.ee_pos)
        in_jaw = (lc[:, 0].abs() <= JAW_BOX[0]) & (lc[:, 1].abs() <= JAW_BOX[1]) & (lc[:, 2].abs() <= JAW_BOX[2])
        return f * in_jaw.unsqueeze(1).float()

    def _gripper_closed(self):
        return self.gripper_close

    def _jaw_axis(self):
        return quat_apply(self.ee_orn, self._jaw_y)

    def _obj_pos(self):
        return self._handle_point()

    # ------------------------------------------------------ pick-env overrides
    def _vertical_jaw_rpy(self, n):
        """Fingers along base +X, then wrist_roll about hand +Z (jaws close vertically at +90 deg)."""
        d = self.device
        x = torch.tensor([0.0, 0.0, -1.0], device=d).expand(n, 3)
        y = torch.tensor([0.0, 1.0, 0.0], device=d).expand(n, 3)
        z = torch.tensor([1.0, 0.0, 0.0], device=d).expand(n, 3)
        q_fwd = _quat_from_columns(x, y, z)
        zz = torch.zeros(n, device=d)
        q = quat_mul(q_fwd, quat_from_euler_xyz(zz, zz, torch.full((n,), self.wrist_roll, device=d)))
        r, p, yaw = get_euler_xyz(q)
        return _wrap(torch.stack([r, p, yaw], 1))

    def _resolve_pending_goals(self):
        m = self.goal_pending.clone()
        super()._resolve_pending_goals()
        if self.wrist_roll == 0.0 or not bool(m.any()):
            return
        self.goal_rpy[m] = self._vertical_jaw_rpy(int(m.sum()))

    def _heading_to_handle(self):
        """Bearing of the handle from the base heading, in [-pi, pi]. 0 faces the handle."""
        yaw = self._base_yaw()
        delta = self._obj_pos()[:, :2] - self._robot_root_states[:, :2]
        hx, hy = torch.cos(yaw), torch.sin(yaw)
        return torch.atan2(hx * delta[:, 1] - hy * delta[:, 0], hx * delta[:, 0] + hy * delta[:, 1])

    def _drive_toward_cosine(self, drive):
        """sign(drive) * cos(bearing). Positive is motion toward the handle.

        Positive drive moves along the heading. The handle is in front when the
        heading-to-handle cosine is positive, so the product is positive for forward
        drive facing the handle and for reverse drive with the handle behind.
        """
        yaw = self._base_yaw()
        delta = self._obj_pos()[:, :2] - self._robot_root_states[:, :2]
        dist = torch.norm(delta, dim=-1).clamp(min=1e-6)
        cosine = (torch.cos(yaw) * delta[:, 0] + torch.sin(yaw) * delta[:, 1]) / dist
        return torch.sign(drive) * cosine, dist

    def _arrived_base_distances(self):
        """arrived_base_obj_dis ignores robots that are not facing the handle."""
        facing = self._heading_to_handle().abs() <= 0.5
        return torch.where(facing, self.base_obj_dis, torch.full_like(self.base_obj_dis, 2.0))

    def _apply_actions(self, actions):
        # Parent near_goal_stop zeros drive and turn. This task keeps the turn, and
        # limits drive on every controller step from the yaw at that step.
        # H2Q_DRAWER_DIRSTOP=0 keeps the old forward-only clamp (back-in is allowed).
        actions = actions.clone()
        if self.lock_ee_orn:
            actions[:, 3:6] = 0.0
        stop = self.near_goal_stop
        self.near_goal_stop = False
        try:
            if stop and os.environ.get("H2Q_DRAWER_DIRSTOP", "1") == "0":
                near = self.base_obj_dis < self.base_object_distace_threshold
                actions[near, 7] = torch.clamp(actions[near, 7], max=0.0)
            out = super()._apply_actions(actions)
            # Policy vx, after the deadband and stop_pick. The controller step
            # re-applies the stance limit from this, so a block can release after a turn.
            self._policy_vx = self.commands[:, 0].clone()
            return out
        finally:
            self.near_goal_stop = stop

    def _limit_creep_drive(self):
        """Cap or zero the drive command that closes on the handle.

        Called every controller step from the yaw at that step. The servo still
        coasts, so _brake_closing raises the brake when the real velocity is
        closing too fast.
        """
        if not self.near_goal_stop or not hasattr(self, "_policy_vx"):
            return
        if os.environ.get("H2Q_DRAWER_DIRSTOP", "1") == "0":
            return
        vx = self._policy_vx
        score, dist = self._drive_toward_cosine(vx)
        inner, band = self._stance_zones(dist)
        blocked = inner & (score >= self._drive_away_cos)
        cap = 0.6 * self.creep_max_drive
        toward = band & (score > 0.0)
        limited = torch.where(blocked, torch.zeros_like(vx), vx)
        limited = torch.where(toward, torch.clamp(limited, min=-cap, max=cap), limited)
        self.commands[:, 0] = limited

    def _stance_zones(self, dist):
        """Inner stop, and the creep band outside it.

        A fast turn swings tangential speed into the handle between controller
        steps, so the stop line moves out 5 cm while the base is yawing.
        Straight in, the line stays at creep_inner.
        """
        yaw_rate = self._robot_root_states[:, 12].abs()
        line = torch.where(yaw_rate > 0.25, torch.full_like(dist, self.creep_inner + 0.05),
                           torch.full_like(dist, self.creep_inner))
        inner = dist < line
        band = (dist < self.base_object_distace_threshold) & ~inner
        return inner, band

    def _brake_closing(self):
        """Kill closing speed the soft 3000 N/(m/s) servo would otherwise coast through.

        The force uses a stale velocity for the whole controller step, so one
        step of target offset removes the excess. tau is m/k from that servo
        (about 0.29 s on this base).
        """
        if not self.near_goal_stop or os.environ.get("H2Q_DRAWER_DIRSTOP", "1") == "0":
            return
        delta = self._obj_pos()[:, :2] - self._robot_root_states[:, :2]
        dist = torch.norm(delta, dim=-1).clamp(min=1e-6)
        inner, band = self._stance_zones(dist)
        need = inner | band
        if not bool(need.any()):
            return
        radial = delta / dist.unsqueeze(-1)
        closing = (self._robot_root_states[:, 7:9] * radial).sum(-1)
        cap = 0.6 * self.creep_max_drive
        max_close = torch.where(inner, torch.zeros_like(closing), torch.full_like(closing, cap))
        excess = torch.clamp(closing - max_close, min=0.0)
        tgt = self.base_vel_tgt[:, :2]
        tgt_close = (tgt * radial).sum(-1)
        hard = closing - (0.29 / 0.02) * excess
        new_close = torch.where(excess > 0, hard, tgt_close)
        tangential = tgt - tgt_close.unsqueeze(-1) * radial
        new_xy = tangential + new_close.unsqueeze(-1) * radial
        self.base_vel_tgt[:, :2] = torch.where(need.unsqueeze(-1), new_xy, tgt)

    def _controller_step(self):
        self._limit_creep_drive()
        super()._controller_step()
        self._brake_closing()

    def _update_task_state(self):
        self.min_base_obj_dis = torch.minimum(self.min_base_obj_dis, self.base_obj_dis)
        self._drawer_update()

    def check_termination(self):
        timeout = self.progress_buf >= self.max_episode_length - 1
        wander = torch.norm(self._robot_root_states[:, :2] - self._table_root_states[:, :2], dim=1) > self.max_wander
        tgt, _ = self.goal_world()
        ik_fail = ((self.ee_pos[:, 2] - tgt[:, 2]) > 0.2) & (self.base_obj_dis < self.base_object_distace_threshold) \
            & (~self.goal_pending)
        bad = (~torch.isfinite(self._robot_root_states).all(1)) | (~torch.isfinite(self._dof_pos).all(1)) \
            | (self._robot_root_states[:, 7:13].abs().max(1).values > 50.0) | (self._robot_root_states[:, 2] > 3.0)
        if bad.any():
            self._root_states[:] = torch.nan_to_num(self._root_states, nan=0.0, posinf=0.0, neginf=0.0)
            self._dof_state[:] = torch.nan_to_num(self._dof_state, nan=0.0, posinf=0.0, neginf=0.0)
        self.timeout_buf[:] = timeout
        self.reset_buf[:] = timeout | ik_fail | bad | wander
        for k, v in (("timeout", timeout), ("ik_fail", ik_fail), ("bad", bad), ("wander", wander)):
            self.term_counts[k] = self.term_counts.get(k, 0) + int(v.sum())
        self.extras["fell_rate"] = 0.0

    def _place_task_objects(self, r, env_ids):
        n = len(env_ids)
        r[:, 1, :3] = torch.tensor([self.cab_pos[0], self.cab_pos[1], -2.0], device=self.device)
        r[:, 1, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)
        r[:, 2, :3] = torch.tensor(self.cab_pos, device=self.device)
        r[:, 2, 3:7] = self._cabinet_quat(n)
        r[:, 1:, 7:] = 0.0
        self.table_heights[env_ids] = 0.0

    def _dof_reset_ids(self, env_ids):
        return torch.cat([self.robot_ids[env_ids], self.cube_ids[env_ids]])

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        if len(env_ids) > 0:
            self._drawer_reset(env_ids)

    # ------------------------------------------------------------ eureka reward
    def _eureka_state(self):
        S = self._drawer_reward_state()
        S.update(ee_pos=self._jaw_point(), ee_orn=self.ee_orn, base_yaw_quat=self.base_yaw_quat,
                 robot_base_pos=self._robot_root_states[:, :3], robot_base_vel=self._robot_root_states[:, 7:10],
                 dof_vel=self._dof_vel[:, :self.robot_dofs], actions=torch.clamp(self.actions, -1.0, 1.0),
                 last_actions=torch.clamp(self.last_actions, -1.0, 1.0), commands=self.commands)
        return S

    def compute_reward(self):
        self._drawer_metrics(self.actions[:, 6])
        super().compute_reward()
        self.extras["gt_reward"] = self.extras["opened_rate"]

    def _log_behavior(self):
        if (int(self.global_step_counter) + self.behavior_step0) % 500 != 0:
            return
        bearing = self._heading_to_handle()
        facing = (bearing.abs() <= 0.5).float().mean().item()
        logger.info(self._drawer_behavior_line(self.actions[:, 6])
                    + f" |bearing|={bearing.abs().mean().item():.2f} facing={facing:.2f}")

    def render_record(self, mode="rgb_array"):
        """Side view of the robot and the cabinet, same framing as the G1 and B1 drawer videos.

        Stay to the side of the line from the body to the handle. Stepping toward the
        cabinet puts the camera on the drawer and the body never enters the frame.
        The CURI base is taller, so this camera sits higher and a little further out.
        """
        if getattr(self, "rec_cam", None) is None or not hasattr(self, "handle_pos"):
            return None
        from isaacgym import gymapi
        for i, cam in enumerate(self.rec_cam):
            pel, hp = self._robot_root_states[i, :3], self.handle_pos[i]
            yq = self.base_yaw_quat[i:i + 1]
            mid = 0.5 * (pel + hp)
            mid[2] = 0.85
            eye = mid + quat_apply(yq, torch.tensor([[0.0, -2.4, 0.9]], device=self.device))[0]
            self.gym.set_camera_location(cam, self.envs[i], gymapi.Vec3(*eye.tolist()), gymapi.Vec3(*mid.tolist()))
        self.gym.fetch_results(self.sim, True)
        self.gym.step_graphics(self.sim)
        self.gym.render_all_camera_sensors(self.sim)
        w, h = self.rec_wh
        return [self.gym.get_camera_image(self.sim, self.envs[i], cam, gymapi.IMAGE_COLOR).reshape(h, w, 4)
                for i, cam in enumerate(self.rec_cam)]
