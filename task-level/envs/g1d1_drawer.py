"""G1 + Dex1-1: walk to the Sektion cabinet, squat, pull the top drawer open (paper task 2).

Task definition and success: drawer_common. G1-specific task settings (reported with the
results): the locked gripper orientation is rolled 90 deg about the approach axis so the
jaws pinch the horizontal handle bar top/bottom, and the automatic squat goes to the
0.46 m floor (autoSquatSlope 0, autoSquatIntercept 0.46) and never stands back up.
"""
import math

import torch
from isaacgym.torch_utils import quat_apply, quat_from_euler_xyz, quat_mul, quat_rotate_inverse

from .drawer_common import (DrawerTask, configure_cabinet, drawer_body_index, load_cabinet)
from .g1d1_pickmulti import G1D1PickMulti, _wrap, get_euler_xyz, logger


class G1D1Drawer(DrawerTask, G1D1PickMulti):
    MANIFEST = "g1d1_drawer"

    def __init__(self, cfg, *args, **kwargs):
        D = cfg["env"]["drawer"]
        self._drawer_read_cfg(cfg["env"])
        self.wrist_roll = math.radians(float(D.get("wristRollDeg", 90.0)))
        self.arrived_gate = float(D.get("arrivedGateDist", 0.75))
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

    def _init_tensors(self):
        super()._init_tensors()
        if self._jac.shape[-1] == self.robot_dofs + 6:
            self.jac_cols = self.rarm_idx + 6
        self._drawer_init_buffers()
        self.table_heights[:] = 0.0
        self._jaw_y = torch.tensor([0.0, 1.0, 0.0], device=self.device).repeat(self.num_envs, 1)

    # ------------------------------------------------------- DrawerTask hooks
    def _drawer_body_state(self):
        return self._rb[:, self.drawer_body]

    def _drawer_dof_state(self):
        return self._dof[:, self.drawer_dof]

    def _jaw_point(self):
        return self.ee_pos

    def _jaw_forces(self):
        return torch.stack([torch.norm(self._cf[:, b], dim=-1) for b in self.jaw_bodies], 1)

    def _gripper_closed(self):
        return self.gripper_close

    def _jaw_axis(self):
        return quat_apply(self.ee_orn, self._jaw_y)

    # ------------------------------------------------------ pick-env overrides
    def _obj_pos(self):
        return self._handle_point()

    def _jaw_contact(self):
        in_jaw = torch.norm(self.ee_pos - self._obj_pos(), dim=-1) < self.held_dist
        return in_jaw, self._jaw_forces()

    def _grasp_mask(self):
        in_jaw, f = self._jaw_contact()
        return self.gripper_close & in_jaw & (f.min(1).values > self.held_min_force)

    def _resolve_pending_goals(self):
        m = self.goal_pending.clone()
        super()._resolve_pending_goals()
        if self.wrist_roll == 0.0 or not bool(m.any()):
            return
        g = self.goal_rpy[m]
        z = torch.zeros(len(g), device=self.device)
        q = quat_mul(quat_from_euler_xyz(g[:, 0], g[:, 1], g[:, 2]),
                     quat_from_euler_xyz(torch.full_like(z, self.wrist_roll), z, z))
        r, p, y = get_euler_xyz(q)
        self.goal_rpy[m] = _wrap(torch.stack([r, p, y], 1))

    def _update_task_state(self):
        self.min_base_obj_dis = torch.minimum(self.min_base_obj_dis, self.base_obj_dis)
        self._drawer_update()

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
        bad = (~torch.isfinite(self._robot_root_states).all(1)) | (~torch.isfinite(self._dof_pos).all(1)) \
            | (self._robot_root_states[:, 7:13].abs().max(1).values > 50.0) | (self._robot_root_states[:, 2] > 3.0)
        if bad.any():
            self._root_states[:] = torch.nan_to_num(self._root_states, nan=0.0, posinf=0.0, neginf=0.0)
            self._dof_state[:] = torch.nan_to_num(self._dof_state, nan=0.0, posinf=0.0, neginf=0.0)
        self.timeout_buf[:] = timeout
        self.reset_buf[:] = fell | timeout | ik_fail | bad | wander
        for k, v in (("fell", fell), ("timeout", timeout), ("ik_fail", ik_fail), ("bad", bad), ("wander", wander)):
            self.term_counts[k] = self.term_counts.get(k, 0) + int(v.sum())
        self.extras["fell_rate"] = fell.float().mean().item()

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
        S.update(ee_pos=self.ee_pos, ee_orn=self.ee_orn, base_yaw_quat=self.base_yaw_quat,
                 robot_base_pos=self._robot_root_states[:, :3], robot_base_vel=self._robot_root_states[:, 7:10],
                 dof_vel=self._dof_vel[:, :self.robot_dofs], actions=torch.clamp(self.actions, -1.0, 1.0),
                 last_actions=torch.clamp(self.last_actions, -1.0, 1.0), commands=self.commands)
        return S

    def compute_reward(self):
        self._drawer_metrics(self.actions[:, 6])
        self.extras["pelvis_height"] = self._robot_root_states[:, 2].mean().item()
        super().compute_reward()
        self.extras["gt_reward"] = self.extras["opened_rate"]

    def _log_behavior(self):
        if (int(self.global_step_counter) + self.behavior_step0) % 500 != 0:
            return
        near = self.base_obj_dis < self.arrived_gate
        if bool(near.any()):
            pel = self._robot_root_states[near, 2].mean().item()
            hc = self.commands[near, 3].mean().item()
            cdn = self.curr_dist[near].mean().item()
        else:
            pel = hc = cdn = float("nan")
        logger.info(self._drawer_behavior_line(self.actions[:, 6])
                    + f" pelvis[mean]={self._robot_root_states[:, 2].mean().item():.3f}"
                    f" NEAR pel={pel:.3f} hcmd={hc:.3f} cd={cdn:.3f}")

    def render_record(self, mode="rgb_array"):
        if self.rec_cam is None:
            return None
        from isaacgym import gymapi
        for i, cam in enumerate(self.rec_cam):
            pel, hp = self._robot_root_states[i, :3], self.handle_pos[i]
            yq = self.base_yaw_quat[i:i + 1]
            mid = 0.5 * (pel + hp); mid[2] = 0.65
            eye = mid + quat_apply(yq, torch.tensor([[0.35, -1.15, 0.35]], device=self.device))[0]
            self.gym.set_camera_location(cam, self.envs[i], gymapi.Vec3(*eye.tolist()), gymapi.Vec3(*mid.tolist()))
        self.gym.fetch_results(self.sim, True)
        self.gym.step_graphics(self.sim)
        self.gym.render_all_camera_sensors(self.sim)
        w, h = self.rec_wh
        return [self.gym.get_camera_image(self.sim, self.envs[i], cam, gymapi.IMAGE_COLOR).reshape(h, w, 4)
                for i, cam in enumerate(self.rec_cam)]
