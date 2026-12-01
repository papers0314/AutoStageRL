"""B1Z1: walk to the Sektion cabinet and pull the top drawer open (paper task 2).

Task definition and success: drawer_common. The cabinet replaces the cube actor and the
table is parked under the floor. Observation layout is the pick env's, with the handle
grasp point in the object slot. Train with stop_pick off (embodiments/b1z1_drawer).
"""
import logging
import os

import torch
from isaacgym import gymtorch
from isaacgym.torch_utils import quat_apply

from .b1z1_base import B1Z1Base
from .b1z1_pickmulti import B1Z1PickMulti
from .drawer_common import (HIDDEN_TABLE_Z, DrawerTask, configure_cabinet, drawer_body_index,
                            load_cabinet)

logger = logging.getLogger(__name__)


class B1Z1Drawer(DrawerTask, B1Z1PickMulti):
    MANIFEST = "b1z1_drawer"

    def __init__(self, *args, **kwargs):
        cfg = kwargs["cfg"]
        D = cfg["env"]["drawer"]
        self._drawer_read_cfg(cfg["env"])
        self.jaw_offset = [float(v) for v in D.get("jawOffset", [0.0, 0.0, 0.0])]
        self.arrived_gate = float(D.get("arrivedGateDist", 0.85))
        self.ee_rpy_init = [float(v) for v in D.get("eeGoalRpyInit", [1.5707963, 0.0, 0.0])]
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------ build
    def _create_envs(self):
        self.cabinet_asset, self.cab_dof_names = load_cabinet(self.gym, self.sim, self.cab_friction)
        super()._create_envs()
        for i, e in enumerate(self.envs):
            self.drawer_local = configure_cabinet(self.gym, e, self.cube_handles[i], self.cab_dof_names,
                                                  self.drawer_damping, self.drawer_friction)
        self.drawer_body = drawer_body_index(self.gym, self.envs[0], self.cube_handles[0])
        self.rec_cam = None
        if self.cfg.get("record_video", False):
            from isaacgym import gymapi
            n_rec = max(1, min(int(os.environ.get("H2Q_RECORD_ENVS", "1")), self.num_envs))
            self.rec_wh = tuple(int(v) for v in os.environ.get("H2Q_RECORD_TILE", "640x480").split("x"))
            props = gymapi.CameraProperties()
            props.width, props.height = self.rec_wh
            self.rec_cam = [self.gym.create_camera_sensor(self.envs[i], props) for i in range(n_rec)]

    def _create_extra(self, env_i):
        e = self.envs[env_i]
        th = self.gym.create_actor(e, self.table_asset, self._hidden_table_transform(), "table", env_i, 0, 1)
        ch = self.gym.create_actor(e, self.cabinet_asset, self._cabinet_transform(), "cube", env_i, 0, 2)
        self.table_heights[env_i] = 0.0
        self.init_height[env_i] = 0.0
        self.init_quat[env_i] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)
        self.table_handles.append(th)
        self.cube_handles.append(ch)

    def _init_tensors(self):
        super()._init_tensors()
        self.drawer_dof = self.num_dofs + self.drawer_local
        self._dof_view = self._dof_state.view(self.num_envs, self.dof_per_env, 2)
        self._rb_view = self._rigid_body_state.view(self.num_envs, -1, 13)
        if not hasattr(self, "min_base_obj_dis"):
            self.min_base_obj_dis = torch.full((self.num_envs,), 2.0, device=self.device)
        self.jaw_offset_t = torch.tensor(self.jaw_offset, device=self.device).repeat(self.num_envs, 1)
        self._jaw_z = torch.tensor([0.0, 0.0, 1.0], device=self.device).repeat(self.num_envs, 1)
        self._drawer_init_buffers()

    # ------------------------------------------------------- DrawerTask hooks
    def _drawer_body_state(self):
        return self._rb_view[:, self.drawer_body]

    def _drawer_dof_state(self):
        return self._dof_view[:, self.drawer_dof]

    def _jaw_point(self):
        return self.ee_pos + quat_apply(self.ee_orn, self.jaw_offset_t)

    def _jaw_forces(self):
        return torch.stack([torch.norm(self._contact_forces[:, self.stator_idx], dim=-1),
                            torch.norm(self._contact_forces[:, self.mover_idx], dim=-1)], 1)

    def _gripper_closed(self):
        return self.actions[:, 6] < 0

    def _jaw_axis(self):
        return quat_apply(self.ee_orn, self._jaw_z)

    # ------------------------------------------------------ pick-env overrides
    def step(self, actions):
        # The inherited near_goal_stop slice [-2:-0] is empty without pred_success, so it never
        # stopped the base. Inside the stance radius a forward walk pushes the held drawer shut;
        # walking back (the pull) stays free.
        if self.near_goal_stop:
            actions = actions.clone()
            near = self.base_obj_dis < self.base_object_distace_threshold
            actions[near, 7] = torch.clamp(actions[near, 7], max=0.0)
        return super().step(actions)

    def update_roboinfo(self):
        B1Z1Base.update_roboinfo(self)
        if not hasattr(self, "handle_pos"):
            return
        hp = self._handle_point()
        self.base_obj_dis = torch.norm(hp[:, :2] - self.arm_base[:, :2], dim=-1)
        self.min_base_obj_dis = torch.minimum(self.min_base_obj_dis, self.base_obj_dis)
        self._drawer_update()

    def _refresh_sim_tensors(self):
        B1Z1Base._refresh_sim_tensors(self)

    def _reset_table(self, env_ids):
        if len(env_ids) == 0:
            return
        self._table_root_states[env_ids, :3] = torch.tensor([self.cab_pos[0], self.cab_pos[1], HIDDEN_TABLE_Z], device=self.device)
        self._table_root_states[env_ids, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)
        self._table_root_states[env_ids, 7:13] = 0.0
        self.table_heights[env_ids] = 0.0

    def _reset_objs(self, env_ids):
        if len(env_ids) == 0:
            return
        self._cube_root_states[env_ids, :3] = torch.tensor(self.cab_pos, device=self.device)
        self._cube_root_states[env_ids, 3:7] = self._cabinet_quat(len(env_ids))
        self._cube_root_states[env_ids, 7:13] = 0.0
        self._dof_view[env_ids, self.num_dofs:, :] = 0.0

    def _reset_envs(self, env_ids):
        super()._reset_envs(env_ids)
        if len(env_ids) > 0:
            rpy = torch.tensor(self.ee_rpy_init, device=self.device)
            if self.local_step_counter == 0:
                self.curr_ee_goal_orn_rpy[:] = rpy
            else:
                self.curr_ee_goal_orn_rpy[env_ids] = rpy

    def _reset_env_tensors(self, env_ids):
        B1Z1Base._reset_env_tensors(self, env_ids)
        rid, tid, cid = self._robot_actor_ids[env_ids], self._table_actor_ids[env_ids], self._cube_actor_ids[env_ids]
        dof_ids = torch.cat([rid, cid])
        root_ids = torch.cat([rid, tid, cid])
        self.gym.set_dof_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self._dof_state),
                                              gymtorch.unwrap_tensor(dof_ids), len(dof_ids))
        self.gym.set_actor_root_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self._root_states),
                                                     gymtorch.unwrap_tensor(root_ids), len(root_ids))
        self.lifted_object[env_ids] = 0
        self.curr_height[env_ids] = 0.0
        self.highest_object[env_ids] = -1.0
        self._drawer_reset(env_ids)

    def check_termination(self):
        B1Z1Base.check_termination(self)

    def _compute_robot_obs(self, env_ids=None):
        real = self._cube_root_states
        self._cube_root_states = torch.cat([self.handle_pos, real[:, 3:13]], 1)
        try:
            return super()._compute_robot_obs(env_ids)
        finally:
            self._cube_root_states = real

    def get_all_pos_targets(self, ee_goal_cart, ee_goal_orn_quat):
        arm = super().get_all_pos_targets(ee_goal_cart, ee_goal_orn_quat)
        full = torch.zeros(self.num_envs, self.dof_per_env, device=self.device)
        full[:, :arm.shape[1]] = arm
        return full

    def get_torques(self):
        t = super().get_torques()
        full = torch.zeros(self.num_envs, self.dof_per_env, device=self.device)
        full[:, :t.shape[1]] = t
        return full

    def render_record(self, mode="rgb_array"):
        """Side view of the robot and the cabinet, same framing as the G1 drawer video.

        The old offset stepped toward the cabinet from the midpoint. B1 stands about
        1.5 m back, so that camera landed on the drawer and the body never entered
        the frame. Stay to the side of the line from the body to the handle.
        """
        if getattr(self, "rec_cam", None) is None or not hasattr(self, "handle_pos"):
            return None
        from isaacgym import gymapi
        for i, cam in enumerate(self.rec_cam):
            pel = self._robot_root_states[i, :3]
            hp = self.handle_pos[i]
            yq = self.base_yaw_quat[i:i + 1]
            mid = 0.5 * (pel + hp)
            mid[2] = 0.60
            eye = mid + quat_apply(yq, torch.tensor([[0.0, -2.2, 0.7]], device=self.device))[0]
            self.gym.set_camera_location(cam, self.envs[i], gymapi.Vec3(*eye.tolist()), gymapi.Vec3(*mid.tolist()))
        self.gym.fetch_results(self.sim, True)
        self.gym.step_graphics(self.sim)
        self.gym.render_all_camera_sensors(self.sim)
        w, h = self.rec_wh
        return [self.gym.get_camera_image(self.sim, self.envs[i], cam, gymapi.IMAGE_COLOR).reshape(h, w, 4)
                for i, cam in enumerate(self.rec_cam)]

    # ------------------------------------------------------------ eureka reward
    def _eureka_state(self):
        S = self._drawer_reward_state()
        S.update(ee_pos=self._jaw_point(), ee_orn=self.ee_orn, base_yaw_quat=self.base_yaw_quat,
                 robot_base_pos=self._robot_root_states[:, :3], robot_base_vel=self._robot_root_states[:, 7:10],
                 dof_vel=self._dof_vel, actions=torch.clamp(self.actions, -1.0, 1.0),
                 last_actions=torch.clamp(self.last_actions, -1.0, 1.0), commands=self.commands)
        return S

    def compute_reward(self):
        self.rew_buf[:] = 0.0
        self._drawer_metrics(self.actions[:, 6])
        if os.environ.get("EUREKA_REWARD_PATH") or os.environ.get("EUREKA_REWARD_PATHS"):
            try:
                if os.environ.get("EUREKA_PURE_COMPOSE", "1") != "1":
                    raise RuntimeError("B1Z1Drawer supports pure composition only")
                comp = self._drawer_eureka_reward()
                if not hasattr(self, "_pure_compose_logged"):
                    self._pure_compose_logged = True
                    logger.info(f"[pure_compose] summing {len(self._eureka_reward_fns)} eureka layers")
                if int(self.global_step_counter) % 500 == 0:
                    logger.info(self._drawer_behavior_line(self.actions[:, 6]))
                self.rew_dict = comp
                for k, v in comp.items():
                    self.extras[k] = v.mean()
                    if k not in self.episode_sums:
                        self.episode_sums[k] = torch.zeros(self.num_envs, device=self.device)
                    self.episode_sums[k] += v
            except Exception as e:
                import traceback
                logger.warning(f"[EurekaReward] {type(e).__name__}: {e}\n{traceback.format_exc()}")
        self.extras["gt_reward"] = self.extras["opened_rate"]
        self.extras["gpt_reward"] = self.rew_buf.mean().item()
