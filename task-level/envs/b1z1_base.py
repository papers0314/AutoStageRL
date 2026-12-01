import numpy as np
import os
import torch
import cv2
import random
from typing import Dict, Any, Tuple, List, Set
from collections import defaultdict

from .reward_vec_task import RewardVecTask
from utils.low_level_model import ActorCritic

from isaacgym import gymapi
from isaacgym import gymtorch
from isaacgym import gymutil
from isaacgym.torch_utils import *
from torch import Tensor
from torchvision import transforms

LIN_VEL_X_CLIP = 0.15
ANG_VEL_YAW_CLIP = 0.35
ANG_VEL_PITCH_CLIP = 0.35
GAIT_WAIT_TIME = 35

@torch.jit.script
def torch_rand_int(lower, upper, shape, device):
    # type: (int, int, Tuple[int, int], str) -> Tensor
    return torch.randint(lower, upper, shape, device=device)

class AddGaussianNoise(object):
    def __init__(self, mean=0., std=1.):
        self.std = std
        self.mean = mean
        
    def __call__(self, tensor):
        return tensor + torch.randn(tensor.size(), device=tensor.device) * self.std + self.mean
    
    def __repr__(self):
        return self.__class__.__name__ + '(mean={0}, std={1})'.format(self.mean, self.std)

class B1Z1Base(RewardVecTask):
    def __init__(self, cfg, rl_device, sim_device, graphics_device_id, headless, 
                 virtual_screen_capture: bool = False, force_render: bool = False, 
                 use_roboinfo: bool = True, observe_gait_commands: bool = True, 
                 no_feature: bool = False, mask_arm: bool = False, depth_random=False,
                 robot_start_pose: tuple =(-2.00, 0, 0.55), stu_distill=False, 
                 commands_curriculum=True, pitch_control=False, pred_success=False,
                 rand_control=False, arm_delay=False, num_gripper_dof=1, rand_cmd_scale=False,
                 rand_depth_clip=False, stop_pick=False, eval=False,
                 *args, **kwargs
                ):
        self.cfg = cfg
        self.floating_base = self.cfg["env"].get("floatingBase", False)
        self.use_roboinfo = use_roboinfo
        self.observe_gait_commands = observe_gait_commands and (not self.floating_base)
        self.no_feature = no_feature
        self.mask_arm = mask_arm
        self.num_features = 0
        self.depth_random = depth_random
        self.stu_distill = stu_distill
        self.commands_curriculum = commands_curriculum
        self.pitch_control = pitch_control
        self.pred_success = pred_success
        self.rand_control = rand_control
        self.arm_delay = arm_delay
        self.num_gripper_dof = num_gripper_dof
        self.rand_cmd_scale = rand_cmd_scale
        self.rand_depth_clip = rand_depth_clip
        self.stop_pick = stop_pick
        self.eval = eval
        
        self.num_torques = 18
        if sim_device == "cpu":
            self.sim_id = 0
        else:
            self.sim_id = int(sim_device.split(":")[1])
        
        self.debug_vis = self.cfg["env"]["enableDebugVis"]
        self.camera_mode = self.cfg["env"]["cameraMode"]
        self.plane_static_friction = self.cfg["env"]["plane"]["staticFriction"]
        self.plane_dynamic_friction = self.cfg["env"]["plane"]["dynamicFriction"]
        self.plane_restitution = self.cfg["env"]["plane"]["restitution"]
        self.max_episode_length = self.cfg["env"]["maxEpisodeLength"]
        self.control_freq_low_init = self.cfg["env"].get("controlFrequencyLow", 7)
        self.control_freq_low = self.control_freq_low_init
        self.hold_steps = self.cfg["env"].get("holdSteps", 10)
        self.img_delay_frame = self.cfg["env"].get("imgDelayFrame", 5) # 0.08s5
        self.enable_camera = self.cfg["sensor"].get("enableCamera", False)
        self.depth_clip_lower = self.cfg["sensor"].get("depth_clip_lower", 0.15)
        self.depth_clip_rand_range = self.cfg["sensor"].get("depth_clip_rand_range", [0.18, 0.25])

        if self.enable_camera and self.img_delay_frame:
            assert self.img_delay_frame <= self.control_freq_low, "control_freq_low < img_delay_frame, may have bug when get imgs"
        if self.enable_camera:
            self.resize_transform = transforms.Resize((self.cfg["sensor"]["resized_resolution"][1], self.cfg["sensor"]["resized_resolution"][0]))
        if self.enable_camera and self.cfg["env"]["numEnvs"] > 40:
            self.cfg["env"]["numEnvs"] = 400
            if self.depth_random:
                self.cfg["env"]["numEnvs"] = 300
            if self.camera_mode == "seperate":
                self.cfg["env"]["numEnvs"] = 240
            
        self.robot_start_pose = robot_start_pose
        # Same override as G1: eval mode otherwise spawns at x=-0.85, which is not the training task.
        _nx = os.environ.get("H2Q_NEAR_START")
        if _nx:
            self.robot_start_pose = (-float(_nx), float(robot_start_pose[1]), float(robot_start_pose[2]))

        self._extra_env_settings()
        
        self._setup_obs_and_action_info()
        
        self.reward_scales = self.cfg["reward"]["scales"]
        
        self.randomize = False
        
        super().__init__(cfg, rl_device, sim_device, graphics_device_id, headless, virtual_screen_capture=virtual_screen_capture, force_render=force_render, *args, **kwargs)
        
        if not self.floating_base:
            self.low_level_policy = self._load_low_level_model()
        else:
            self.num_gripper_joints = 1
        
        self._prepare_reward_function()
        
        self.dt = self.control_freq_inv * self.sim_params.dt
        
        self._init_tensors()
        self.global_step_counter = cfg["env"].get("globalStepCounter", 0)
        self.local_step_counter = 0
        
        if self.viewer is not None:
            self._init_camera()
        
        self.depth_transform = None
        if self.depth_random:
            # Random Erase + Gaussian Blur + Gaussian Noise + Random Rotation
            from torchvision.transforms import v2
            self.depth_transform = v2.Compose([
                # v2.RandomAffine(translate=(10,10)),
                v2.RandomErasing(p=0.4, scale=(0.02, 0.1), ratio=(0.3, 3.3), value=-2, inplace=False),
                v2.RandomErasing(p=0.4, scale=(0.02, 0.1), ratio=(0.3, 3.3), value=0, inplace=False),
                v2.GaussianBlur(kernel_size=5, sigma=(0.01, 0.1)),
                AddGaussianNoise(mean=0, std=0.005),
                v2.RandomRotation(degrees=5)
            ])
            self.mask_transform = v2.Compose([
                v2.GaussianBlur(kernel_size=5, sigma=(0.01, 0.1)),
                AddGaussianNoise(mean=0, std=0.01),
                v2.RandomRotation(degrees=5)
            ])
            
    def render_record(self, mode="rgb_array"):
        self.gym.step_graphics(self.sim)
        self.gym.render_all_camera_sensors(self.sim)
        imgs = []
        for i in range(self.num_envs):
            cam = self._rendering_camera_handles[i]
            root_pos = self._robot_root_states[i, :3].cpu().numpy()
            cam_pos = root_pos + np.array([0, 2, 0.3]) # np.array([0, 2, 1])
            # cam_pos = root_pos + np.array([2, 2, 2])
            lookat_pos = root_pos # + np.array([0, 0, 1])
            self.gym.set_camera_location(cam, self.envs[i], gymapi.Vec3(*cam_pos), gymapi.Vec3(*root_pos))
            # self.gym.set_camera_location(cam, self.envs[i], gymapi.Vec3(*cam_pos), gymapi.Vec3(*lookat_pos))
            
            img = self.gym.get_camera_image(self.sim, self.envs[i], cam, gymapi.IMAGE_COLOR)
            w, h = img.shape
            imgs.append(img.reshape([w, h // 4, 4]))
        return imgs

    def _extra_env_settings(self):
        """
        Extrta settings for the environment, different from each environment.
        """
        pass
        
    def _setup_obs_and_action_info(self, removed_dim, num_action=9, num_obs=38):
        """Setup observation and action space:
            self.cfg["env"]["numObservations"] = _
            self.cfg["env"]["numActions"] = _
        """
        _num_action = num_action
        if self.floating_base:
            _num_action += 1
        if self.pitch_control:
            _num_action += 1
        _num_obs = num_obs + _num_action
        if (not self.floating_base) and self.use_roboinfo:
            _num_obs += 25
        self.cfg["env"]["numObservations"] = _num_obs
        self.cfg["env"]["numActions"] = _num_action
        if self.enable_camera:
            # TODO: modify input image channels
            if self.camera_mode == "full" or self.camera_mode == "seperate":
                _num_states = self.cfg["sensor"]["resized_resolution"][0] * self.cfg["sensor"]["resized_resolution"][1] * 12 + (_num_obs - removed_dim) - self.num_features
            elif self.camera_mode == "wrist_seg":
                _num_states = self.cfg["sensor"]["resized_resolution"][0] * self.cfg["sensor"]["resized_resolution"][1] * 9 + (_num_obs - removed_dim) - self.num_features
            elif self.camera_mode == "front_only":
                _num_states = self.cfg["sensor"]["resized_resolution"][0] * self.cfg["sensor"]["resized_resolution"][1] * 6 + (_num_obs - removed_dim) - self.num_features
            elif self.camera_mode == "rgb":
                _num_states = self.cfg["sensor"]["resized_resolution"][0] * self.cfg["sensor"]["resized_resolution"][1] * 18 + (_num_obs - removed_dim) - self.num_features
            self.cfg["env"]["numStates"] = _num_states

    def _process_rigid_body_props(self, props, i):
        rng_mass = [0., 15.]
        rand_mass = np.random.uniform(rng_mass[0], rng_mass[1])
        # rand_mass = np.linspace(rng_mass[0], rng_mass[1], self.num_envs)[i]
        props[1].mass += rand_mass

        rng_com_x = [-0.1, 0.1]
        rng_com_y = [-0.1, 0.1]
        rng_com_z = [-0.1, 0.1]
        rand_com = np.random.uniform([rng_com_x[0], rng_com_y[0], rng_com_z[0]], [rng_com_x[1], rng_com_y[1], rng_com_z[1]], size=(3, ))
        # rand_com_x = np.linspace(rng_com_x[0], rng_com_x[1], self.num_envs)[i]
        # rand_com_y = np.linspace(rng_com_y[0], rng_com_y[1], self.num_envs)[i]
        # rand_com_z = np.linspace(rng_com_z[0], rng_com_z[1], self.num_envs)[i]
        # rand_com = np.array([rand_com_x, rand_com_y, rand_com_z])
        props[1].com += gymapi.Vec3(*rand_com)
        
        return props
    
    def _init_tensors(self):
        """Init necessary tensors and buffers for b1z1
        """
        
        self._actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        self._dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        self._rigid_body_state = self.gym.acquire_rigid_body_state_tensor(self.sim)
        self._contact_force_tensor = self.gym.acquire_net_contact_force_tensor(self.sim)
        self._jacobian_tensor = self.gym.acquire_jacobian_tensor(self.sim, "robot")
        self._force_sensor_tensor = self.gym.acquire_force_sensor_tensor(self.sim)
        
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_jacobian_tensors(self.sim)
        self.gym.refresh_force_sensor_tensor(self.sim)
        
        self._root_states = gymtorch.wrap_tensor(self._actor_root_state)
        
        self._robot_root_states = self._root_states.view(self.num_envs, self.num_actors, self._actor_root_state.shape[-1])[..., 0, :]
        self._initial_robot_root_states = self._robot_root_states.clone()
        self._initial_robot_root_states[:, 7:13] = 0.0

        self._robot_actor_ids = self.num_actors * torch.arange(self.num_envs, device=self.device, dtype=torch.int32)

        self._dof_state = gymtorch.wrap_tensor(self._dof_state_tensor)
        self.dof_per_env = self._dof_state.shape[0] // self.num_envs
        self._dof_pos = self._dof_state.view(self.num_envs, self.dof_per_env, 2)[..., :self.num_dofs, 0]
        self._dof_vel = self._dof_state.view(self.num_envs, self.dof_per_env, 2)[..., :self.num_dofs, 1]
        self._last_dof_vel = self._dof_vel.clone()
        
        self._initial_dof_pos = self._dof_pos.clone()
        self._initial_dof_vel = self._dof_vel.clone()

        self._rigid_body_state = gymtorch.wrap_tensor(self._rigid_body_state)
        bodies_per_env = self._rigid_body_state.shape[0] // self.num_envs
        rigid_body_state_reshaped = self._rigid_body_state.view(self.num_envs, bodies_per_env, 13)
        
        self._rigid_body_pos = rigid_body_state_reshaped[..., 0:3]
        self._rigid_body_rot = rigid_body_state_reshaped[..., 3:7]
        self._rigid_body_vel = rigid_body_state_reshaped[..., 7:10]
        self._rigid_body_ang_vel = rigid_body_state_reshaped[..., 10:13]

        self.jacobian_whole = gymtorch.wrap_tensor(self._jacobian_tensor)
        self.gripper_idx = self.gym.find_actor_rigid_body_index(self.envs[0], self.robot_handles[0], "ee_gripper_link", gymapi.DOMAIN_ENV)
        self.ee_j_eef = self.jacobian_whole[:, self.gripper_idx, :6, -(6 + self.num_gripper_dof):-self.num_gripper_dof]
        self.ee_pos = rigid_body_state_reshaped[:, self.gripper_idx, 0:3]
        self.ee_orn = rigid_body_state_reshaped[:, self.gripper_idx, 3:7]
        
        self.wrist_idx = self.gym.find_actor_rigid_body_index(self.envs[0], self.robot_handles[0], "link06", gymapi.DOMAIN_ENV)
        self.stator_idx = self.gym.find_actor_rigid_body_index(self.envs[0], self.robot_handles[0], "gripperStator", gymapi.DOMAIN_ENV)
        self.mover_idx  = self.gym.find_actor_rigid_body_index(self.envs[0], self.robot_handles[0], "gripperMover", gymapi.DOMAIN_ENV)
        self.stator_pos = rigid_body_state_reshaped[:, self.stator_idx, 0:3]
        self.mover_pos  = rigid_body_state_reshaped[:, self.mover_idx, 0:3]
        # GRASP_POS: ee_gripper_link is a massless IK marker ~0.086m ahead of the
        # jaw hinge. Grasp rewards must target the jaw gap, not the marker.
        self.grasp_offset = float(__import__("os").environ.get("GRASP_OFFSET", 0.09))
        self.flange_idx = self.gym.find_actor_rigid_body_index(self.envs[0], self.robot_handles[0], "link05", gymapi.DOMAIN_ENV)

        self.gripper_dof_pos = torch.zeros(self.num_envs, self.num_gripper_dof, device=self.device)
        self.gripper_dof_vel = torch.zeros(self.num_envs, self.num_gripper_dof, device=self.device)
        
        self.last_actions = torch.zeros(self.num_envs, self.num_actions, device=self.device, dtype=torch.float32)
        self.actions = torch.zeros(self.num_envs, self.num_actions, device=self.device, dtype=torch.float32)
        self.clipped_actions = torch.zeros(self.num_envs, self.num_actions, device=self.device, dtype=torch.float32)
        
        contact_force_tensor = gymtorch.wrap_tensor(self._contact_force_tensor)
        self._contact_forces = contact_force_tensor.view(self.num_envs, bodies_per_env, 3)
        
        if not self.floating_base:
            self.force_sensor_tensor = gymtorch.wrap_tensor(self._force_sensor_tensor).view(self.num_envs, -1, 6)
            self.foot_contacts_from_sensor = self.force_sensor_tensor.norm(dim=-1) > 2.0
        
        self._terminate_buf = torch.ones(self.num_envs, device=self.device, dtype=torch.long)
        self.reset_buf = self._terminate_buf.clone()
        
        self.last_low_actions = torch.zeros(self.num_envs, 18, device=self.device, dtype=torch.float32)
        
        self.commands = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False)
        
        self.gait_indices = torch.zeros(self.num_envs, dtype=torch.float, device=self.device,
                                        requires_grad=False)
        self.clock_inputs = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device,
                                        requires_grad=False)
        self.gait_wait_timer = torch.zeros(self.num_envs, dtype=torch.int, device=self.device,
                                        requires_grad=False)
        self.is_walking = torch.zeros(self.num_envs, dtype=torch.int, device=self.device,
                                        requires_grad=False)
        
        if not self.floating_base:
            self.low_obs_history_buf = torch.zeros(self.num_envs, 10, self.num_proprio, dtype=torch.float, device=self.device, requires_grad=False)
        
        if self.rand_cmd_scale:
            self.command_scale = torch.ones(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        if self.rand_depth_clip:
            self.depth_clip_lower = self.depth_clip_lower*torch.ones(self.num_envs, 1, 1, dtype=torch.float, device=self.device, requires_grad=False)
        
        # self.motor_strength = torch.ones(self.num_envs, 18, device=self.device, dtype=torch.float32)
        self.motor_strength = torch.cat([
                    torch_rand_float(0.7, 1.3, (self.num_envs, 12), device=self.device),
                    torch_rand_float(0.7, 1.3, (self.num_envs, 6), device=self.device)
                ], dim=1)
        
        if not self.floating_base:
            low_action_scale = [0.4, 0.45, 0.45] * 2 + [0.4, 0.45, 0.45] * 2 + [2.1, 0.6, 0.6, 0, 0, 0]
            self.low_action_scale = torch.tensor(low_action_scale, device=self.device)
            
            self.p_gains = torch.zeros(self.num_torques, dtype=torch.float, device=self.device, requires_grad=False)
            self.d_gains = torch.zeros(self.num_torques, dtype=torch.float, device=self.device, requires_grad=False)
            
            for i in range(self.num_torques):
                name = self.dof_names[i]
                found = False
                for dof_name in self.cfg["env"]["asset"]["control"]["stiffness"].keys():
                    if dof_name in name:
                        self.p_gains[i] = self.cfg["env"]["asset"]["control"]["stiffness"][dof_name]
                        self.d_gains[i] = self.cfg["env"]["asset"]["control"]["damping"][dof_name]
                        found = True
                    if not found:
                        self.p_gains[i] = 0.
                        self.d_gains[i] = 0.
        
        self.default_dof_pos_wo_gripper = self._initial_dof_pos[:, :-self.num_gripper_joints]
        self.dof_pos_wo_gripper = self._dof_pos[:, :-self.num_gripper_joints]
        self.dof_vel_wo_gripper = self._dof_vel[:, :-self.num_gripper_joints]
        self.dof_pos_gripper = self._dof_pos[:, -self.num_gripper_joints:]
        self.dof_vel_gripper = self._dof_vel[:, -self.num_gripper_joints:]
        self.gripper_torques_zero = torch.zeros(self.num_envs, self.num_gripper_joints, device=self.device, dtype=torch.float32)
        
        self.last_ee_pos = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float)
        self.curr_ee_goal_sphere = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float)
        self.curr_ee_goal_cart = torch.tensor([0.46, 0.0, 0.55], device=self.device).repeat(self.num_envs, 1)  # Initialize to valid IK goal to prevent ik_fail on step 0
        self.curr_ee_goal_orn_rpy = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float)
        self.ee_goal_center_offset = torch.tensor([0.3, 0.0, 0.7], device=self.device).repeat(self.num_envs, 1)

        self.closest_dist = -torch.ones(self.num_envs, device=self.device, dtype=torch.float)
        self.curr_dist = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        
        self.action_history_buf = torch.zeros(self.num_envs, 3, self.num_actions, device=self.device, dtype=torch.float)
        self.command_history_buf = torch.zeros(self.num_envs, 3, self.num_actions, device=self.device, dtype=torch.float)
        self.episode_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long) - 1
        self.success_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        
        self.reach_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.pick_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        
        self.masked_forward = torch.zeros(self.num_envs, 2, device=self.device, dtype=torch.float)
        self.masked_wrist = torch.zeros(self.num_envs, 2, device=self.device, dtype=torch.float)

        # --------- get camera image -------- #
        self.camera_sensor_dict = defaultdict(list)
        if self.enable_camera:
            self.camera_history_len = 3
            if self.camera_mode == "full" or self.camera_mode == "seperate":
                num_channels = 4
            elif self.camera_mode == "wrist_seg":
                num_channels = 3
            elif self.camera_mode == "front_only":
                num_channels = 2
            elif self.camera_mode == "rgb":
                num_channels = 6
            self.camera_history_buf = torch.zeros(self.num_envs, self.camera_history_len, self.cfg["sensor"]["resized_resolution"][0] * self.cfg["sensor"]["resized_resolution"][1] * num_channels, device=self.device, dtype=torch.float) # TODO: modify input image channels
            for env_i, env_handle in enumerate(self.envs):
                self.camera_sensor_dict["forward_depth"].append(gymtorch.wrap_tensor(
                    self.gym.get_camera_image_gpu_tensor(
                        self.sim,
                        env_handle,
                        self.camera_handles[env_i][0],
                        gymapi.IMAGE_DEPTH,
                )))
                self.camera_sensor_dict["forward_seg"].append(gymtorch.wrap_tensor(
                    self.gym.get_camera_image_gpu_tensor(
                        self.sim,
                        env_handle,
                        self.camera_handles[env_i][0],
                        gymapi.IMAGE_SEGMENTATION,
                )))
                self.camera_sensor_dict["wrist_depth"].append(gymtorch.wrap_tensor(
                    self.gym.get_camera_image_gpu_tensor(
                        self.sim,
                        env_handle,
                        self.camera_handles[env_i][1],
                        gymapi.IMAGE_DEPTH,
                )))
                self.camera_sensor_dict["wrist_seg"].append(gymtorch.wrap_tensor(
                    self.gym.get_camera_image_gpu_tensor(
                        self.sim,
                        env_handle,
                        self.camera_handles[env_i][1],
                        gymapi.IMAGE_SEGMENTATION,
                )))
                if self.camera_mode == "rgb":
                    self.camera_sensor_dict["forward_rgb"].append(gymtorch.wrap_tensor(
                        self.gym.get_camera_image_gpu_tensor(self.sim, env_handle, self.camera_handles[env_i][0], gymapi.IMAGE_COLOR)))
                    self.camera_sensor_dict["wrist_rgb"].append(gymtorch.wrap_tensor(
                        self.gym.get_camera_image_gpu_tensor(self.sim, env_handle, self.camera_handles[env_i][1], gymapi.IMAGE_COLOR)))
        
    def _init_camera(self):
        cam_pos = gymapi.Vec3(10, 3, 0.4)
        cam_target = gymapi.Vec3(10, 0, 0)
        self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)
        return
    
    def create_sim(self):
        self.up_axis_idx = 2 # Y=1, Z=2;
        self.sim = super().create_sim(self.sim_id, self.sim_id if (not self.headless or self.cfg.get("record_video", False)) else -1, self.physics_engine, self.sim_params)
        
        self._create_grond_plane()
        self._create_envs()
        if self.randomize:
            self.apply_randomizations(self.randomization_params)
        return
    
    def _create_grond_plane(self):
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = self.plane_static_friction
        plane_params.dynamic_friction = self.plane_dynamic_friction
        plane_params.restitution = self.plane_restitution
        self.gym.add_ground(self.sim, plane_params)
        return
    
    def _create_onboard_cameras(self, env_handle, actor_handle, i):
        camera_props = gymapi.CameraProperties()
        camera_props.enable_tensors = True
        camera_props.height = self.cfg["sensor"]["onboard_camera"]["resolution"][1]
        camera_props.width = self.cfg["sensor"]["onboard_camera"]["resolution"][0]
        # if hasattr(getattr(self.cfg.sensor, sensor_name), "horizontal_fov"):
        if self.cfg["sensor"]["onboard_camera"].get("horizontal_fov", None) is not None:
            camera_props.horizontal_fov = np.random.uniform(
                self.cfg["sensor"]["onboard_camera"]["horizontal_fov"][0],
                self.cfg["sensor"]["onboard_camera"]["horizontal_fov"][1]
            ) if isinstance(self.cfg["sensor"]["onboard_camera"]["horizontal_fov"], (list, tuple)) else self.cfg["sensor"]["onboard_camera"]["horizontal_fov"]
            # camera_props.horizontal_fov = np.linspace(
            #     self.cfg["sensor"]["onboard_camera"]["horizontal_fov"][0],
            #     self.cfg["sensor"]["onboard_camera"]["horizontal_fov"][1], self.num_envs
            # )[i] if isinstance(self.cfg["sensor"]["onboard_camera"]["horizontal_fov"], (list, tuple)) else self.cfg["sensor"]["onboard_camera"]["horizontal_fov"]
        camera_handle = self.gym.create_camera_sensor(env_handle, camera_props)
        local_transform = gymapi.Transform()
        local_pos = self.cfg["sensor"]["onboard_camera"]["position"].copy()
        local_pos[0] += np.random.uniform(-0.01, 0.01)
        local_pos[1] += np.random.uniform(-0.01, 0.01)
        local_pos[2] += np.random.uniform(-0.01, 0.01)
        # local_pos[0] += np.linspace(-0.01,0.01,self.num_envs)[i]
        # local_pos[1] += np.linspace(-0.01,0.01,self.num_envs)[i]
        # local_pos[2] += np.linspace(-0.01,0.01,self.num_envs)[i]
        local_transform.p = gymapi.Vec3(*local_pos)
        local_rot = self.cfg["sensor"]["onboard_camera"]["rotation"].copy()
        local_rot[1] += np.random.uniform(-0.087, 0.087)
        # local_rot[1] += np.linspace(-0.087, 0.087, self.num_envs)[i]
        local_transform.r = gymapi.Quat.from_euler_zyx(*local_rot)
        self.gym.attach_camera_to_body(
            camera_handle,
            env_handle,
            actor_handle,
            local_transform,
            gymapi.FOLLOW_TRANSFORM,
        )
        return camera_handle
    
    def _create_wrist_cameras(self, env_handle, actor_handle, i):
        wrist_handle = self.gym.find_actor_rigid_body_handle(env_handle, actor_handle, "link06")
        camera_props = gymapi.CameraProperties()
        camera_props.enable_tensors = True
        camera_props.height = self.cfg["sensor"]["wrist_camera"]["resolution"][1]
        camera_props.width = self.cfg["sensor"]["wrist_camera"]["resolution"][0]
        if self.cfg["sensor"]["wrist_camera"].get("horizontal_fov", None) is not None:
            camera_props.horizontal_fov = np.random.uniform(
                self.cfg["sensor"]["wrist_camera"]["horizontal_fov"][0],
                self.cfg["sensor"]["wrist_camera"]["horizontal_fov"][1]
            ) if isinstance(self.cfg["sensor"]["wrist_camera"]["horizontal_fov"], (list, tuple)) else self.cfg["sensor"]["wrist_camera"]["horizontal_fov"]
            # camera_props.horizontal_fov = np.linspace(
            #     self.cfg["sensor"]["wrist_camera"]["horizontal_fov"][0],
            #     self.cfg["sensor"]["wrist_camera"]["horizontal_fov"][1], self.num_envs
            # )[i] if isinstance(self.cfg["sensor"]["wrist_camera"]["horizontal_fov"], (list, tuple)) else self.cfg["sensor"]["wrist_camera"]["horizontal_fov"]
        camera_handle = self.gym.create_camera_sensor(env_handle, camera_props)
        local_pos = self.cfg["sensor"]["wrist_camera"]["position"].copy()
        wrist_cam_randomize = self.cfg["sensor"]["wrist_camera"].get("rand_position", [0.01, 0.01, 0.01])
        local_pos[0] += np.random.uniform(-wrist_cam_randomize[0], wrist_cam_randomize[0])
        local_pos[1] += np.random.uniform(-wrist_cam_randomize[1], wrist_cam_randomize[1])
        local_pos[2] += np.random.uniform(-wrist_cam_randomize[2], wrist_cam_randomize[2])
        # local_pos[0] += np.linspace(-wrist_cam_randomize[0], wrist_cam_randomize[0], self.num_envs)[i]
        # local_pos[1] += np.linspace(-wrist_cam_randomize[1], wrist_cam_randomize[1], self.num_envs)[i]
        # local_pos[2] += np.linspace(-wrist_cam_randomize[2], wrist_cam_randomize[2], self.num_envs)[i]
        local_rot = self.cfg["sensor"]["wrist_camera"]["rotation"].copy()
        local_rot[2] += np.random.uniform(-0.087, 0.087)
        # local_rot[2] += np.linspace(-0.087, 0.087, self.num_envs)[i]
        # local_transform.r = gymapi.Quat.from_euler_zyx(*self.cfg["sensor"]["onboard_camera"]["rotation"])
        local_transform = gymapi.Transform()
        local_transform.p = gymapi.Vec3(*local_pos)
        local_transform.r = gymapi.Quat.from_euler_zyx(*local_rot)
        self.gym.attach_camera_to_body(
            camera_handle,
            env_handle,
            wrist_handle,
            local_transform,
            gymapi.FOLLOW_TRANSFORM,
        )
        return camera_handle
    
    # def draw_link06(self, i):
    #     axes_geom = gymutil.AxesGeometry(scale=0.2)
    #     gymutil.draw_lines(axes_geom, self.gym, self.viewer, self.envs[i], self._rigid_body_state[:, self.wrist_idx, :3])
        
    def _set_default_joint_angles_dict(self):
        if self.floating_base:
            default_joint_angles = { # = target angles [rad] when action = 0.0
                'z1_waist': 0.0,
                'z1_shoulder': 1.48,
                'z1_elbow': -0.63,
                'z1_wrist_angle': -0.84,
                'z1_forearm_roll': 0.0,
                'z1_wrist_rotate': 1.57, #1.57,
                'z1_jointGripper': -1.57,#-0.785,
            }
        else:
            default_joint_angles = { # = target angles [rad] when action = 0.0
                'FL_hip_joint': 0.2,   # [rad]
                'FL_thigh_joint': 0.8,     # [rad]
                'FL_calf_joint': -1.5,   # [rad]

                'RL_hip_joint': 0.2,   # [rad]
                'RL_thigh_joint': 0.8,   # [rad]
                'RL_calf_joint': -1.5,    # [rad]

                'FR_hip_joint': -0.2 ,  # [rad]
                'FR_thigh_joint': 0.8,     # [rad]
                'FR_calf_joint': -1.5,  # [rad]

                'RR_hip_joint': -0.2,   # [rad]
                'RR_thigh_joint': 0.8,   # [rad]
                'RR_calf_joint': -1.5,    # [rad]

                'z1_waist': 0.0,
                'z1_shoulder': 1.48,
                'z1_elbow': -1.5, # -0.63,
                'z1_wrist_angle': 0, # -0.84,
                'z1_forearm_roll': 0.0,
                'z1_wrist_rotate': 1.57, # 0.0,
                'z1_jointGripper': -1.57, # -0.785,
            }
        return default_joint_angles
    
    def _create_envs(self):
        """Create environments, including load assets and
        create actors.
        """
        
        spacing = self.cfg["env"]["envSpacing"]
        lower = gymapi.Vec3(-spacing, -spacing, 0.0)
        upper = gymapi.Vec3(spacing, spacing, spacing)
        
        num_per_row = int(np.sqrt(self.num_envs))
        
        asset_root = self.cfg["env"]["asset"]["assetRoot"]
        asset_file_robot = self.cfg["env"]["asset"]["assetFileRobot"]
        
        asset_options = gymapi.AssetOptions()
        asset_options.default_dof_drive_mode = 3
        asset_options.collapse_fixed_joints = True
        asset_options.replace_cylinder_with_capsule = True
        asset_options.flip_visual_attachments = False
        asset_options.fix_base_link = False
        asset_options.density = 1000.0
        asset_options.angular_damping = 0.
        asset_options.linear_damping = 0.
        asset_options.max_angular_velocity = 1000.
        asset_options.max_linear_velocity = 1000.
        asset_options.armature = 0.
        asset_options.thickness = 0.01
        asset_options.disable_gravity = False
        asset_options.use_mesh_materials = True
        # asset_options.vhacd_enabled = True
        # asset_options.mesh_normal_mode = gymapi.COMPUTE_PER_VERTEX
        
        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file_robot, asset_options)
        self.num_dofs = self.gym.get_asset_dof_count(robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset)
        self.dof_limits_lower, self.dof_limits_upper, self.torque_limits = [], [], []
        for i in range(self.num_dofs):
            self.dof_limits_lower.append(dof_props_asset['lower'][i])
            self.dof_limits_upper.append(dof_props_asset['upper'][i])
            # self.dof_limits_upper.append(-0.15)
            self.torque_limits.append(dof_props_asset['effort'][i])
            
        self.dof_limits_lower = to_torch(self.dof_limits_lower, device=self.device)
        self.dof_limits_upper = to_torch(self.dof_limits_upper, device=self.device)
        self.torque_limits = to_torch(self.torque_limits, device=self.device)
        
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset)
        self.body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        self.body_names_to_idx = self.gym.get_asset_rigid_body_dict(robot_asset)
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        self.dof_names_to_idx = self.gym.get_asset_dof_dict(robot_asset)
        
        for i in range(len(rigid_shape_props_asset)):
            rigid_shape_props_asset[i].friction = 2.0
        self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props_asset)

        # default dof
        default_joint_angles = self._set_default_joint_angles_dict()
        robot_dof_dict = self.gym.get_asset_dof_dict(robot_asset)
        initial_pos = np.zeros(self.num_dofs, dtype=np.float32)
        for k, v in default_joint_angles.items():
            initial_pos[robot_dof_dict[k]] = v
        initial_dof_state = np.zeros(self.num_dofs, dtype=gymapi.DofState.dtype)
        initial_dof_state['pos'] = initial_pos
        self.initial_robo_pos = to_torch(initial_pos, device=self.device)
        
        robot_body_dict = self.gym.get_asset_rigid_body_dict(robot_asset)
        robot_body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        feet_names = [s for s in robot_body_names if "foot" in s]
        self.sensor_indices = []
        for name in feet_names:
            foot_idx = robot_body_dict[name]
            sensor_pose = gymapi.Transform(gymapi.Vec3(0.0, 0.0, -0.05))
            sensor_idx = self.gym.create_asset_force_sensor(robot_asset, foot_idx, sensor_pose)
            self.sensor_indices.append(sensor_idx)

        self.robot_handles = []
        self.camera_handles = []
        self.envs = []
        
        friction_range = [0.5, 3.0]
        num_buckets = 128
        friction_buckets = torch_rand_float(friction_range[0], friction_range[1], (num_buckets,1), device='cpu')
        
        # arm_kp_range = np.linspace(300,400, self.num_envs)
        # gripper_kp_range = np.linspace(1.5,3, self.num_envs)
        
        for i in range(self.num_envs):
            arm_kp = 400 # np.random.uniform(300,400)
            gripper_kp = np.random.uniform(2,5)
            
            if self.floating_base:
                dof_props_asset['driveMode'][:].fill(gymapi.DOF_MODE_POS)  # set arm to pos control
                dof_props_asset['stiffness'][:-self.num_gripper_dof].fill(arm_kp)
                dof_props_asset['damping'][:-self.num_gripper_dof].fill(40.0)
                # TODO: find proper gripper kp and kd   
                dof_props_asset['stiffness'][-self.num_gripper_dof:].fill(gripper_kp)
                dof_props_asset['damping'][-self.num_gripper_dof:].fill(2.5)
            else:
                dof_props_asset['driveMode'][12:].fill(gymapi.DOF_MODE_POS)  # set arm to pos control
                dof_props_asset['stiffness'][12:-self.num_gripper_dof].fill(arm_kp)
                dof_props_asset['damping'][12:-self.num_gripper_dof].fill(40.0)
                # TODO: find proper gripper kp and kd   
                dof_props_asset['stiffness'][-self.num_gripper_dof:].fill(gripper_kp)
                dof_props_asset['damping'][-self.num_gripper_dof:].fill(2.5)
        
            env_ptr = self.gym.create_env(self.sim, lower, upper, num_per_row)
            self.envs.append(env_ptr)
            col_group = i
            col_filter = 0

            for k in range(len(rigid_shape_props_asset)):
                rigid_shape_props_asset[k].friction = friction_buckets[np.random.randint(0, num_buckets)]

            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props_asset)
            robot_start_pose = gymapi.Transform()
            robot_start_pose.p = gymapi.Vec3(*self.robot_start_pose) # gymapi.Vec3(-1.55, 0, 0.55) # 0.95 - 1.35
            robot_start_pose.r = gymapi.Quat(0, 0, 0, 1)
            robot_handle = self.gym.create_actor(env_ptr, robot_asset, robot_start_pose, "robot", col_group, col_filter, 0)
            self.robot_handles.append(robot_handle)
            
            body_props = self.gym.get_actor_rigid_body_properties(env_ptr, robot_handle)
            body_props = self._process_rigid_body_props(body_props, i)
            self.gym.set_actor_rigid_body_properties(env_ptr, robot_handle, body_props, recomputeInertia=True)
            self.gym.set_actor_dof_properties(env_ptr, robot_handle, dof_props_asset)
            self.gym.set_actor_dof_states(env_ptr, robot_handle, initial_dof_state, gymapi.STATE_ALL)

            self._create_extra(i)
            
            if self.enable_camera:
                camera_handle = self._create_onboard_cameras(env_ptr, robot_handle, i)
                wrist_camera_handle = self._create_wrist_cameras(env_ptr, robot_handle, i)
                self.camera_handles.append([camera_handle, wrist_camera_handle])
                
        if self.cfg.get("record_video", False):
            camera_props = gymapi.CameraProperties()
            camera_props.width, camera_props.height = 720, 480
            self._rendering_camera_handles = []
            for i in range(self.num_envs):
                # root_pos = self.root_states[i, :3].cpu().numpy()
                # cam_pos = root_pos + np.array([0, 1, 0.5])
                cam_pos = np.array([0, 1, 0.5])
                camera_handle = self.gym.create_camera_sensor(self.envs[i], camera_props)
                self._rendering_camera_handles.append(camera_handle)
                self.gym.set_camera_location(camera_handle, self.envs[i], gymapi.Vec3(*cam_pos), gymapi.Vec3(*0*cam_pos))

    def _create_extra(self, env_i):
        """Create extra objects for each environment.
        """
        pass
    
    def _load_low_level_model(self, num_priv=5 + 1 + 12, stochastic=False):
        low_level_kwargs = {
            "continue_from_last_std": True,
            "init_std": [[0.8, 1.0, 1.0] * 4 + [1.0] * 6],
            "actor_hidden_dims": [128],
            "critic_hidden_dims": [128],
            "activation": 'elu', # can be elu, relu, selu, crelu, lrelu, tanh, sigmoid
            "output_tanh": False,
            "leg_control_head_hidden_dims": [128, 128],
            "arm_control_head_hidden_dims": [128, 128],
            "priv_encoder_dims": [64, 20],
            "num_leg_actions": 12,
            "num_arm_actions": 6,
            "adaptive_arm_gains": False,
            "adaptive_arm_gains_scale": 10.0
        }
        num_actions = 18
        self.num_priv = num_priv
        self.num_gripper_joints = self.num_gripper_dof
        self.num_proprio = 2 + 3 + 18 + 18 + 12 + 4 + 3 + 3 + 3
        self.num_proprio += 5 if self.observe_gait_commands else 0
        self.history_len = 10
        low_actor_critic: ActorCritic = ActorCritic(self.num_proprio,
                                                    self.num_proprio,
                                                    num_actions,
                                                    **low_level_kwargs,
                                                    num_priv=self.num_priv,
                                                    num_hist=self.history_len,
                                                    num_prop=self.num_proprio,
                                                    )
        policy_path = self.cfg["env"]["low_policy_path"]
        loaded_dict = torch.load(policy_path, map_location=self.device)
        low_actor_critic.load_state_dict(loaded_dict["model_state_dict"])
        low_actor_critic = low_actor_critic.to(self.device)
        low_actor_critic.eval()
        print("Low level pretrained policy loaded!")
        if not stochastic:
            return low_actor_critic.act_inference
        else:
            return low_actor_critic.act
        
    def reset(self):
        """override the vec env reset
        """
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()  
                
        if len(env_ids) > 0:
            self.reset_idx(env_ids)
        return super().reset()
    
    def reset_idx(self, env_ids=None):
        if env_ids is None:
            env_ids = to_torch(np.arange(self.num_envs), device=self.device, dtype=torch.long)
        self._reset_envs(env_ids)
        return
    
    def _reset_actors(self, env_ids):
        self._robot_root_states[env_ids] = self._initial_robot_root_states[env_ids]
        self._robot_root_states[env_ids, :2] += torch_rand_float(-0.2, 0.2, (len(env_ids), 2), device=self.device) # small randomization
        rand_yaw_robot = torch_rand_float(-0.8, 0.8, (len(env_ids), 1), device=self.device).squeeze(1)
        if self.enable_camera:
            self._robot_root_states[env_ids, 3:7] = quat_from_euler_xyz(0*rand_yaw_robot, 0*rand_yaw_robot, 0.2*rand_yaw_robot)
        else:
            self._robot_root_states[env_ids, 3:7] = quat_from_euler_xyz(0*rand_yaw_robot, 0*rand_yaw_robot, rand_yaw_robot)
        # self._robot_root_states[env_ids, 3:7] = quat_from_euler_xyz(0*rand_yaw_robot, 0*rand_yaw_robot, 0*rand_yaw_robot)
        # self._dof_pos[env_ids] = self._initial_dof_pos[env_ids] * torch_rand_float(0.8, 1.2, (len(env_ids), 1), device=self.device)
        self._dof_pos[env_ids] = self._initial_dof_pos[env_ids]
        self._dof_vel[env_ids] = self._initial_dof_vel[env_ids]
        
        # Randomize arm joint
        self.dof_pos_gripper[env_ids] += torch_rand_float(-0.5, 0.5, (len(env_ids), self.num_gripper_joints), device=self.device) # small randomization
        
        # Get current ee pos local
        self.update_roboinfo()
        self.last_ee_pos = quat_rotate_inverse(self._robot_root_states[:, 3:7], self.ee_pos - self.arm_base)

    def _reset_env_tensors(self, env_ids):
        self.progress_buf[env_ids] = 0
        self.reset_buf[env_ids] = 0
        self._terminate_buf[env_ids] = 0
        for key in self.episode_sums:
            self.episode_sums[key][env_ids] = 0.0
        
        self.last_actions[env_ids, :] = 0
        self.last_low_actions[env_ids, :] = 0
        self.clipped_actions[env_ids, :] = 0
        self.commands[env_ids, :] = 0
        self.action_history_buf[env_ids, :, :] = 0
        self.command_history_buf[env_ids, :, :] = 0

        self.curr_dist[env_ids] = 0.
        self.closest_dist[env_ids] = -1.
        if hasattr(self, 'min_base_obj_dis'):
            self.min_base_obj_dis[env_ids] = 2.0
        
        self.reach_counter[env_ids] = 0
        self.pick_counter[env_ids] = 0
        # self.success_counter[env_ids] = 0
        
        if self.rand_cmd_scale:
            self.command_scale[env_ids] = torch_rand_float(0.5, 1.0, (len(env_ids),1), device=self.device).squeeze()

    def _refresh_sim_tensors(self):
        self._last_dof_vel = self._dof_vel.clone()
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        self.gym.refresh_force_sensor_tensor(self.sim)
        self.gym.refresh_dof_force_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_jacobian_tensors(self.sim)
        
        if not self.floating_base:
            self.foot_contacts_from_sensor = self.force_sensor_tensor.norm(dim=-1) > 2.0

        self._update_base_yaw_quat()
    
    def _update_base_yaw_quat(self):
        base_yaw = euler_from_quat(self._robot_root_states[:, 3:7])[2]
        self.base_yaw_euler = torch.cat([torch.zeros(self.num_envs, 2, device=self.device), base_yaw.view(-1, 1)], dim=1)
        self.base_yaw_quat = quat_from_euler_xyz(torch.tensor(0), torch.tensor(0), base_yaw)
    
    def _reset_envs(self, env_ids):
        if len(env_ids) > 0:
            self.episode_counter[env_ids] += 1
            self._reset_actors(env_ids)
            self._reset_env_tensors(env_ids)
            self._refresh_sim_tensors()
            self._compute_observations(env_ids)
            
            if self.local_step_counter == 0:
                self.curr_ee_goal_orn_rpy[:, :] = torch.tensor([np.pi/2, 0., 0.], device=self.device)
                self.curr_ee_goal_cart[:] = torch.tensor([0.46, 0.0, 0.55], device=self.device).repeat(self.num_envs, 1)
                self.init_ee_goal_cart = self.curr_ee_goal_cart.clone()
            else:
                self.curr_ee_goal_cart[env_ids, :] = self.init_ee_goal_cart[env_ids, :]
                self.curr_ee_goal_orn_rpy[env_ids, :] = torch.tensor([np.pi/2, 0., 0.], device=self.device)
                 
            # Randomize env
            if self.randomize:
                self.apply_randomizations(self.randomization_params, env_ids)
        return
    
    def _compute_observations(self, env_ids=None):
        if env_ids is None:
            env_ids = to_torch(np.arange(self.num_envs), device=self.device, dtype=torch.long)
        obs = self._compute_robot_obs(env_ids)

        return obs

    def _compute_robot_obs(self, env_ids=None):
        """Compute robot observations.
        """
        raise NotImplementedError
    
    def _compute_low_level_observations(self):
        self._step_contact_targets()
        base_ang_vel = quat_rotate_inverse(self._robot_root_states[:, 3:7], self._robot_root_states[:, 10:13])
        commands = self.commands.clone()
        if self.rand_cmd_scale:
            commands[:, 0] *= self.command_scale
        low_level_obs_buf = torch.cat((self.get_body_orientation(), # dim 2
                                       base_ang_vel, # dim 3
                                       reindex_all(self._dof_pos - self._initial_dof_pos)[:, :-self.num_gripper_joints], # dim 19 or 20
                                       reindex_all(self._dof_vel * 0.05)[:, :-self.num_gripper_joints], # dim 19 or 20
                                       reindex_all(self.last_low_actions)[:, :12],
                                       reindex_feet(self.foot_contacts_from_sensor),
                                       commands[:, :3],
                                    #    self.curr_ee_goal_sphere,
                                       self.curr_ee_goal_cart,
                                       0*self.curr_ee_goal_cart,
                                       ), dim=-1)
        if self.mask_arm:
            arm_pos_obs = reindex_all(self._dof_pos - self._initial_dof_pos)[:, :-self.num_gripper_joints]
            arm_pos_obs[:, 12:] = 0
            arm_vel_obs = reindex_all(self._dof_vel * 0.05)[:, :-self.num_gripper_joints]
            arm_vel_obs[:, 12:] = 0
            low_level_obs_buf = torch.cat((self.get_body_orientation(), # dim 2
                                       base_ang_vel, # dim 3
                                       arm_pos_obs, # dim 19 or 20
                                       arm_vel_obs, # dim 19 or 20
                                       reindex_all(self.last_low_actions)[:, :12],
                                       reindex_feet(self.foot_contacts_from_sensor),
                                       commands[:, :3],
                                    #    self.curr_ee_goal_sphere,
                                       torch.tensor([0.46, 0.0, 0.31], device=self.device).repeat(self.num_envs, 1),
                                       0*self.curr_ee_goal_cart,
                                       ), dim=-1)
        if self.observe_gait_commands:
            low_level_obs_buf = torch.cat((low_level_obs_buf,
                                      self.gait_indices.unsqueeze(1), self.clock_inputs), dim=-1)
        
        self.low_obs_history_buf = torch.where(
            (self.progress_buf < 1)[:, None, None],
            torch.stack([low_level_obs_buf] * 10, dim=1),
            self.low_obs_history_buf
        )
        
        self.low_obs_buf = torch.cat([low_level_obs_buf, self.low_obs_history_buf.view(self.num_envs, -1)], dim=-1)
        
        self.low_obs_history_buf = torch.cat([
            self.low_obs_history_buf[:, 1:],
            low_level_obs_buf.unsqueeze(1)
        ], dim=1)
    
    def get_body_orientation(self, return_yaw=False):
        r, p, y = euler_from_quat(self._robot_root_states[:, 3:7])
        body_angles = torch.stack([r, p, y], dim=-1)
        if not return_yaw:
            return body_angles[:, :-1]
        else:
            return body_angles
        
    def get_ee_goal_spherical_center(self):
        center = torch.cat([self._robot_root_states[:, :2], torch.zeros(self.num_envs, 1, device=self.device)], dim=1)
        center = center + quat_apply(self.base_yaw_quat, self.ee_goal_center_offset)
        return center
        
    def _compute_torques(self, actions):
        actions_scaled = actions * self.motor_strength * self.low_action_scale

        default_torques = self.p_gains * (actions_scaled + self.default_dof_pos_wo_gripper - self.dof_pos_wo_gripper) - self.d_gains * self.dof_vel_wo_gripper
        default_torques[:, -6:] = 0
        torques = torch.cat([default_torques, self.gripper_torques_zero], dim=-1)
        
        return torch.clip(torques, -self.torque_limits, self.torque_limits)
        
    def control_ik(self, dpose):
        j_eef_T = torch.transpose(self.ee_j_eef, 1, 2)
        lmbda = torch.eye(6, device=self.device) * (0.05 ** 2)
        A = torch.bmm(self.ee_j_eef, j_eef_T) + lmbda[None, ...]
        u = torch.bmm(j_eef_T, torch.linalg.solve(A, dpose))
        return u.squeeze(-1)
    
    def _draw_camera_sensors(self):
        self.gym.clear_lines(self.viewer)
        sphere_geom = gymutil.WireframeSphereGeometry(0.03, 4, 4, None, color=(0.329, 0.831, 0.29))
        relative_camera_pos = to_torch(self.cfg["sensor"]["onboard_camera"]["position"], device=self.device).repeat(self.num_envs, 1)
        camera_pos = self._robot_root_states[:, :3] + quat_apply(self._robot_root_states[:, 3:7], relative_camera_pos)
        
        relative_wrist_camera_pos = to_torch(self.cfg["sensor"]["wrist_camera"]["position"], device=self.device).repeat(self.num_envs, 1)
        wrist_pos = self._rigid_body_pos[:, self.wrist_idx]
        wrist_rot = self._rigid_body_rot[:, self.wrist_idx]
        wrist_camera_pos = wrist_pos + quat_apply(wrist_rot, relative_wrist_camera_pos)
        
        for i in range(self.num_envs):
            heights = camera_pos[i].cpu().numpy()
            x = heights[0]
            y = heights[1]
            z = heights[2]
            sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
            gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], sphere_pose)
        
        for i in range(self.num_envs):
            wrist_heights = wrist_camera_pos[i].cpu().numpy()
            x = wrist_heights[0]
            y = wrist_heights[1]
            z = wrist_heights[2]
            sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
            gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], sphere_pose)
    
    def _draw_ee_goal_target(self):
        self.gym.clear_lines(self.viewer)
        sphere_geom = gymutil.WireframeSphereGeometry(0.03, 4, 4, None, color=(1, 0.129, 0))
        ee_goal_local = self.curr_ee_goal_cart
        arm_base_local = torch.tensor([0.3, 0.0, 0.09], device=self.device).repeat(self.num_envs, 1)
        arm_base = quat_apply(self._robot_root_states[:, 3:7], arm_base_local) + self._robot_root_states[:, :3]
        ee_goal_global = quat_apply(self._robot_root_states[:, 3:7], ee_goal_local) + arm_base
        for i in range(self.num_envs):
            heights = ee_goal_global[i].cpu().numpy()
            x = heights[0]
            y = heights[1]
            z = heights[2]
            sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
            gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], sphere_pose)
    
    def _get_seg_id(self):
        return 2
    
    def _get_camera_obs(self):
        """ Retrieve the camera images from camera sensors and normalize both depth and rgb images;
        """
        seg_id = self._get_seg_id()
        seg_image = torch.stack(self.camera_sensor_dict["forward_seg"]).to(self.device)
        forward_mask = (seg_image == seg_id)
        wrist_seg_image = torch.stack(self.camera_sensor_dict["wrist_seg"]).to(self.device)
        wrist_mask = (wrist_seg_image == seg_id)
        wrist_mask_image = wrist_mask.float()
        # noise_wrists_mask = torch.bernoulli(torch.full_like(wrist_mask_image, 0.07))
        # wrist_mask_image = torch.logical_or(noise_wrists_mask, wrist_mask_image).float()
        forward_mask_image = forward_mask.float()
        # noise_forward_mask = torch.bernoulli(torch.full_like(forward_mask_image, 0.07))
        # forward_mask_image = torch.logical_or(noise_forward_mask, forward_mask_image).float()
        # wrist_mask_image = self.resize_transform(wrist_mask_image)
        # forward_mask_image = self.resize_transform(forward_mask_image)
        
        # if self.depth_random:
        #     wrist_mask_image = self.mask_transform(wrist_mask_image)
        #     forward_mask_image = self.mask_transform(forward_mask_image)
            
        wrist_mask_image[wrist_mask_image > 0.5] = 1.
        wrist_mask_image[wrist_mask_image <= 0.5] = 0.
        forward_mask_image[forward_mask_image > 0.5] = 1.
        forward_mask_image[forward_mask_image <= 0.5] = 0.
        
        depth_image = torch.stack(self.camera_sensor_dict["forward_depth"]).to(self.device)
        
        depth_image[depth_image < -2] = -2
        depth_image[depth_image > -self.depth_clip_lower] = 0
        if self.depth_random:
            depth_image = self.depth_transform(depth_image)
            
        depth_image *= -1
        normalized_depth = (depth_image - 0.) / (2. - 0.)
        
        wirst_depth_image = torch.stack(self.camera_sensor_dict["wrist_depth"]).to(self.device)
        
        wirst_depth_image[wirst_depth_image < -2] = -2
        wirst_depth_image[wirst_depth_image > -self.depth_clip_lower] = 0
        if self.depth_random:
            wirst_depth_image = self.depth_transform(wirst_depth_image)

        wirst_depth_image *= -1
        normalized_wrist_depth = (wirst_depth_image - 0.) / (2. - 0.)
        
        # normalized_depth = self.resize_transform(normalized_depth)
        # normalized_wrist_depth = self.resize_transform(normalized_wrist_depth)
        
        forward_seg_depth = normalized_depth * forward_mask_image
        wrist_seg_depth = normalized_wrist_depth * wrist_mask_image
        
        if self.cfg["sensor"]["wrist_camera"].get("resized_resolution", False):
            wrist_mask_image = self.resize_transform(wrist_mask_image)
            wrist_seg_depth = self.resize_transform(wrist_seg_depth)
        
        return normalized_depth.flatten(start_dim=1), normalized_wrist_depth.flatten(start_dim=1), \
            forward_mask_image.flatten(start_dim=1), wrist_mask_image.flatten(start_dim=1), \
            forward_seg_depth.flatten(start_dim=1), wrist_seg_depth.flatten(start_dim=1)
            
    def _get_wrist_camera_obs(self):
        """ Retrieve the camera images from camera sensors and normalize both depth and rgb images;
        """
        seg_id = self._get_seg_id()
        wrist_seg_image = torch.stack(self.camera_sensor_dict["wrist_seg"]).to(self.device).clone()
        wrist_mask = (wrist_seg_image == seg_id)
        wrist_mask_image = wrist_mask.float()
      
        wrist_mask_image[wrist_mask_image > 0.5] = 1.
        wrist_mask_image[wrist_mask_image <= 0.5] = 0.
        
        wirst_depth_image = torch.stack(self.camera_sensor_dict["wrist_depth"]).to(self.device).clone()
        
        wirst_depth_image[wirst_depth_image < -2] = -2
        wirst_depth_image[wirst_depth_image > -self.depth_clip_lower] = 0
        if self.depth_random:
            wirst_depth_image = self.depth_transform(wirst_depth_image)

        wirst_depth_image *= -1
        normalized_wrist_depth = (wirst_depth_image - 0.) / (2. - 0.)
     
        wrist_seg_depth = normalized_wrist_depth * wrist_mask_image
        
        if self.cfg["sensor"]["wrist_camera"].get("resized_resolution", False):
            wrist_mask_image = self.resize_transform(wrist_mask_image)
            wrist_seg_depth = self.resize_transform(wrist_seg_depth)
        
        return normalized_wrist_depth.flatten(start_dim=1), \
            wrist_mask_image.flatten(start_dim=1), \
            wrist_seg_depth.flatten(start_dim=1)
    
    def _get_front_camera_obs(self):
        """ Retrieve the camera images from camera sensors and normalize both depth and rgb images;
        """
        seg_id = self._get_seg_id()
        seg_image = torch.stack(self.camera_sensor_dict["forward_seg"]).to(self.device).clone()
        forward_mask = (seg_image == seg_id)
      
        forward_mask_image = forward_mask.float()
  
        forward_mask_image[forward_mask_image > 0.5] = 1.
        forward_mask_image[forward_mask_image <= 0.5] = 0.
        
        depth_image = torch.stack(self.camera_sensor_dict["forward_depth"]).to(self.device).clone()
        
        depth_image[depth_image < -2] = -2
        depth_image[depth_image > -self.depth_clip_lower] = 0
        if self.depth_random:
            depth_image = self.depth_transform(depth_image)
            
        depth_image *= -1
        normalized_depth = (depth_image - 0.) / (2. - 0.)
        
        
        forward_seg_depth = normalized_depth * forward_mask_image
        
        return normalized_depth.flatten(start_dim=1), \
            forward_mask_image.flatten(start_dim=1), \
            forward_seg_depth.flatten(start_dim=1)

    def check_termination(self):
        """
        Add early stop to prevent the agent from gaining too much useless data
        """
        base_quat = self._robot_root_states[:, 3:7]
        r, p, _ = euler_from_quat(base_quat)
        z = self._robot_root_states[:, 2]
        
        r_term = torch.abs(r) > 0.8
        p_term = torch.abs(p) > 0.8
        z_term = z < 0.1
        self.timeout_buf = self.progress_buf >= self.max_episode_length
        # print("terms", r_term[0], p_term[0], z_term[0])
        # print("timeout", self.timeout_buf[0], self.progress_buf[0], self.max_episode_length)

        curr_ee_pos_local = quat_rotate_inverse(self._robot_root_states[:, 3:7], self.ee_pos - self.arm_base)
        # curr_ee_orn_local = quat_mul(quat_conjugate(self._robot_root_states[:, 3:7]), self.ee_orn)
        # curr_ee_orn_local_rpy = torch.stack(euler_from_quat(curr_ee_orn_local), dim=-1)
        # print("curr_ee_pos_local", curr_ee_pos_local)
        # print("curr_ee_orn_local", curr_ee_orn_local_rpy)
        # curr_flange_local = quat_rotate_inverse(self._robot_root_states[:, 3:7], self._rigid_body_pos[:, self.flange_idx] - arm_base)
        # flange_too_low = curr_flange_local[:, 2] < 0.
        # Only apply ik_fail when robot is near table (phase 2 - manipulation)
        _ik_dist = (self.curr_ee_goal_cart[:, -1:] - curr_ee_pos_local[:, -1:]).norm(dim=-1)
        _near_table = (self.base_obj_dis < self.base_object_distace_threshold) if hasattr(self, "base_obj_dis") else torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        ik_fail = (_ik_dist > 0.2) & _near_table
        # ik_fail &= (torch.div(self.curr_ee_goal_cart[:, -1], curr_ee_pos_local[:, -1]) < 0)
        if self.global_step_counter < 5:
            with open("/tmp/ikfail_debug.txt", "a") as _f:
                _f.write(f"step={self.global_step_counter} ikfail={ik_fail[0].item()} goal_z={self.curr_ee_goal_cart[0,-1].item():.3f} ee_z_local={curr_ee_pos_local[0,-1].item():.3f} diff={abs(self.curr_ee_goal_cart[0,-1].item()-curr_ee_pos_local[0,-1].item()):.3f}\n")
        
        # curr_to_goal = self.curr_ee_goal_cart - curr_ee_pos_local
        # curr_ee_vel_unorm = curr_ee_pos_local - self.last_ee_pos
        # ik_fail = (torch.nn.CosineSimilarity(dim=1, eps=1e-6)(curr_to_goal, curr_ee_vel_unorm) <= 0) & (torch.norm(curr_ee_vel, dim=-1) > 0.02)
        
        self.reset_buf[:] = self.timeout_buf | r_term | p_term | z_term | ik_fail
        # Debug logging
        if self.global_step_counter < 200 and (r_term | p_term | z_term | ik_fail).any():
            for i in range(min(4, self.num_envs)):
                if (r_term | p_term | z_term | ik_fail)[i]:
                    with open("/tmp/reset_debug.txt", "a") as _dbf:
                        _dbf.write(f"RESET env={i} step={self.global_step_counter} r={r_term[i].item()} p={p_term[i].item()} z={z_term[i].item()} ik={ik_fail[i].item()} ik_diff={abs(self.curr_ee_goal_cart[i,-1].item()-curr_ee_pos_local[i,-1].item()):.3f}\n")
        
        self.last_ee_pos = curr_ee_pos_local

    def _prepare_reward_function(self):
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale == 0:
                self.reward_scales.pop(key)
        
        self.reward_functions, self.reward_names = [], []
        for name, scale in self.reward_scales.items():
            if name == "termination":
                continue
            self.reward_names.append(name)
            name = "_reward_" + name
            self.reward_functions.append(getattr(self, name))
        
        self.episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                             for name in self.reward_scales.keys()}
        self.episode_metric_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                                    for name in list(self.reward_scales.keys()) + list(self.reward_scales.keys())}
    
    def _load_eureka_params(self, params_path):
        """
        Phase 2.5: Load eureka_params.json and extract flat params dict.

        File format (Phase 2.5 schema-with-metadata):
            {
              "_meta": {...},
              "schema": {
                "<key>": {"value": <float>, "min": <float>, "max": <float>, "description": "..."},
                ...
              }
            }

        Returns: flat dict {key: value} for direct use by reward function.
        Raises: FileNotFoundError, json.JSONDecodeError, ValueError on invalid schema.
        """
        import json as _json
        import os as _os
        if not _os.path.isfile(params_path):
            raise FileNotFoundError(f"[EurekaReward] params file not found: {params_path}")
        with open(params_path) as _f:
            _data = _json.load(_f)
        if "schema" not in _data:
            raise ValueError(f"[EurekaReward] params file missing 'schema' block: {params_path}")
        _schema = _data["schema"]
        _flat = {}
        for _k, _entry in _schema.items():
            if not isinstance(_entry, dict) or "value" not in _entry:
                raise ValueError(f"[EurekaReward] schema entry '{_k}' malformed in {params_path}")
            _flat[_k] = float(_entry["value"])
        return _flat

    def _reload_eureka_params(self, idx=None):
        """
        Phase 2.5: Re-read params JSON and update self._eureka_params in-place.

        Used by micro-iteration: VLM rewrites JSON, env reloads on next step.
        Does NOT re-import the reward function code (only values change).

        Composition mode (idx given): refreshes self._eureka_params_list[idx]
        Single-stage mode (idx=None): refreshes self._eureka_params (legacy)
        """
        import logging as _lg
        # Composition mode: idx-based reload of current stage's params
        if idx is not None:
            if not hasattr(self, '_eureka_params_paths') or idx >= len(self._eureka_params_paths):
                _lg.getLogger(__name__).warning(
                    f"[EurekaReward] _reload_eureka_params(idx={idx}) called before list init; skipping"
                )
                return
            _path = self._eureka_params_paths[idx]
            if not _path:
                return
            try:
                _new = self._load_eureka_params(_path)
                self._eureka_params_list[idx] = _new
                _lg.getLogger(__name__).info(
                    f"[EurekaReward] Reloaded stage {idx} params ({len(_new)} keys) from {_path}"
                )
            except Exception as _e:
                _lg.getLogger(__name__).error(
                    f"[EurekaReward] Failed to reload stage {idx} params: {type(_e).__name__}: {_e}. "
                    f"Continuing with previous values."
                )
            return
        # Legacy single-stage mode
        if not hasattr(self, '_eureka_params_path'):
            _lg.getLogger(__name__).warning(
                "[EurekaReward] _reload_eureka_params called before initial load; skipping"
            )
            return
        try:
            _new = self._load_eureka_params(self._eureka_params_path)
            self._eureka_params = _new
            _lg.getLogger(__name__).info(
                f"[EurekaReward] Reloaded params ({len(_new)} keys) from {self._eureka_params_path}"
            )
        except Exception as _e:
            _lg.getLogger(__name__).error(
                f"[EurekaReward] Failed to reload params: {type(_e).__name__}: {_e}. "
                f"Continuing with previous values."
            )

    def compute_reward(self):
        """
            When EUREKA_REWARD_PATH is set, the controller reward is bypassed and
            the generated reward, loaded via importlib, is the only learning
            signal. When unset, the controller reward is unchanged.

            gt_reward is logged from approaching+lifting+pick_up as the analog
            to upstream Eureka's gt_reward correlation metric.
        """
        import os as _os, importlib.util as _ilu, logging as _lg
        self.rew_buf[:] = 0.0

        if not _os.environ.get("EUREKA_REWARD_PATH"):
            # Controller reward when no generated reward is loaded.
            for i in range(len(self.reward_functions)):
                name = self.reward_names[i]
                rew, metric = self.reward_functions[i]()
                rew *= self.reward_scales[name]
                self.rew_buf += rew
                self.episode_sums[name] += rew
                self.episode_metric_sums[name] += metric
            if self.cfg["reward"]["only_positive_rewards"]:
                self.rew_buf[:] = torch.clip(self.rew_buf, min=0.0)
            if "termination" in self.reward_scales:
                rew, metric = self._reward_termination()
                rew *= self.reward_scales["termination"]
                self.rew_buf += rew
                self.episode_sums["termination"] += rew
                self.episode_metric_sums["termination"] += metric
        else:
            # Eureka injection: LLM reward via importlib
            # Composition mode (Step 1): if EUREKA_REWARD_PATHS is set,
            # load multiple reward functions and compose them with task-based gating.
            # Else fall back to single-path behavior (EUREKA_REWARD_PATH).
            try:
                if not hasattr(self, "_eureka_reward_fns"):
                    # Determine paths: prefer multi-path env var, fall back to single
                    _multi = _os.environ.get("EUREKA_REWARD_PATHS")
                    if _multi:
                        _reward_paths = [_os.path.abspath(p.strip()) for p in _multi.split(",") if p.strip()]
                    else:
                        _reward_paths = [_os.path.abspath(_os.environ["EUREKA_REWARD_PATH"])]

                    # Determine params paths: prefer multi-path env var, fall back to per-reward dir
                    _multi_p = _os.environ.get("EUREKA_PARAMS_PATHS")
                    if _multi_p:
                        _params_paths_explicit = [p.strip() for p in _multi_p.split(",")]
                    else:
                        _single_p = _os.environ.get("EUREKA_PARAMS_PATH")
                        _params_paths_explicit = [_single_p] if _single_p else [None] * len(_reward_paths)

                    # Pad params list if shorter than rewards
                    while len(_params_paths_explicit) < len(_reward_paths):
                        _params_paths_explicit.append(None)

                    # Load all reward functions and params dicts
                    self._eureka_reward_fns = []
                    self._eureka_params_paths = []
                    self._eureka_params_list = []
                    self._eureka_params_mtimes = []
                    for _i, _path in enumerate(_reward_paths):
                        _spec = _ilu.spec_from_file_location(f"eureka_reward_stage{_i}", _path)
                        _mod = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_mod)
                        self._eureka_reward_fns.append(_mod.compute_reward_eureka)
                        _lg.getLogger(__name__).info(f"[EurekaReward] Stage {_i}: loaded reward from {_path}")

                        # Resolve params path for this stage
                        _pp = _params_paths_explicit[_i]
                        if not _pp:
                            _pp = _os.path.join(_os.path.dirname(_path), "eureka_params.json")
                        _pp = _os.path.abspath(_pp)
                        self._eureka_params_paths.append(_pp)

                        # Load params for this stage
                        try:
                            _p = self._load_eureka_params(_pp)
                            self._eureka_params_list.append(_p)
                            self._eureka_params_mtimes.append(_os.path.getmtime(_pp))
                            _lg.getLogger(__name__).info(
                                f"[EurekaReward] Stage {_i}: loaded params from {_pp} ({len(_p)} keys)"
                            )
                        except FileNotFoundError:
                            self._eureka_params_list.append({})
                            self._eureka_params_mtimes.append(0.0)
                            _lg.getLogger(__name__).info(
                                f"[EurekaReward] Stage {_i}: no params file at {_pp}; using empty dict"
                            )

                    # Legacy attrs for backward compat (point to last/current stage)
                    self._eureka_reward_fn = self._eureka_reward_fns[-1]
                    self._eureka_params = self._eureka_params_list[-1]
                    self._eureka_params_path = self._eureka_params_paths[-1]
                    self._eureka_params_mtime = self._eureka_params_mtimes[-1]

                # Phase 2.5 (Hook 5): mtime-triggered reload of CURRENT stage params only.
                # Earlier stages are frozen (researcher-decided architecture: previous-stage
                # rewards do not change once their iter completes). Only the last entry
                # in _eureka_params_paths corresponds to the currently-training stage.
                _last_idx = len(self._eureka_params_paths) - 1
                _last_path = self._eureka_params_paths[_last_idx]
                if _last_path:
                    try:
                        _mt = _os.path.getmtime(_last_path)
                        if _mt > self._eureka_params_mtimes[_last_idx]:
                            self._reload_eureka_params(idx=_last_idx)
                            self._eureka_params_mtimes[_last_idx] = _mt
                            # Keep legacy alias in sync
                            self._eureka_params = self._eureka_params_list[_last_idx]
                            self._eureka_params_mtime = _mt
                    except OSError:
                        pass

                # Auxiliary features computed in Python (TorchScript quat ops are flaky inline)
                _fwd_local = torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1)
                _ee_fwd_world = quat_apply(self.ee_orn, _fwd_local)
                _obj_vec = self._cube_root_states[:, :3] - self.ee_pos
                _obj_norm = torch.norm(_obj_vec, dim=1, keepdim=True).clamp(min=1e-6)
                self.ee_forward_dot_cube = torch.sum(_ee_fwd_world * (_obj_vec / _obj_norm), dim=1)
                _up_local = torch.tensor([0.0, 0.0, 1.0], device=self.device).repeat(self.num_envs, 1)
                _ee_up_world = quat_apply(self.ee_orn, _up_local)
                self.ee_palm_dot_down = -_ee_up_world[:, 2]
                self.cube_z_vel = self._cube_root_states[:, 9]

                # Ensure min_base_obj_dis exists (lazy-init in _update_curr_dist)
                if not hasattr(self, 'min_base_obj_dis'):
                    self.min_base_obj_dis = torch.ones(self.num_envs, device=self.device) * 2.0

                # Action-contract fix: reward layers were designed/validated for
                # actions in [-1,1]; env actions are raw Gaussian outputs (|a6| up
                # to ~74). Clamp at the reward boundary only; physics path untouched.
                _act_c = torch.clamp(self.actions, -1.0, 1.0)
                _lact_c = torch.clamp(self.last_actions, -1.0, 1.0)
                # Call each stage's reward function and accumulate results
                _stage_rewards = []
                _composed_rew_dict = {}
                for _i, (_fn, _params) in enumerate(zip(self._eureka_reward_fns, self._eureka_params_list)):
                    _r, _rd = _fn(
                        self.curr_dist, self.curr_height, self.base_obj_dis,
                        self.lifted_object.float(), self.lifted_now.float(),
                        self.highest_object, self.ee_pos, self.ee_orn,
                        self.base_yaw_quat, self._cube_root_states[:, :3],
                        self._robot_root_states[:, :3], self._robot_root_states[:, 7:10],
                        self._dof_vel, _act_c, _lact_c, self.commands,
                        self.table_heights,
                        float(self.lifted_success_threshold),
                        float(self.lifted_init_threshold),
                        float(self.base_object_distace_threshold),
                        float(self.global_step_counter),
                        self.ee_forward_dot_cube, self.ee_palm_dot_down, self.cube_z_vel,
                        self.closest_dist, self.min_base_obj_dis,
                        _params,
                    )
                    _stage_rewards.append(_r)
                    # Prefix component names with stage tag to avoid name collisions
                    _stage_tags = ["nav", "manip", "lift"]
                    _tag = _stage_tags[_i] if _i < len(_stage_tags) else f"stage{_i}"
                    for _k, _v in _rd.items():
                        _composed_rew_dict[f"{_tag}/{_k}"] = _v

                # Compose stages with task-based soft gating.
                # Legacy composition (EUREKA_PURE_COMPOSE=0):
                #   total = nav_reward + nav_gate * manip_reward + manip_gate * lift_reward
                # nav_gate fades with base_obj_dis around 0.7 m.
                # manip_gate fires when the gripper is at the cube and closed.
                # That path sums only the first three layers, and it adds an
                # environment hold bonus on proximity plus closure.
                # Default: sum every stage layer, with no environment reward.
                if _os.environ.get("EUREKA_PURE_COMPOSE", "1") == "1":
                    _total = torch.stack(_stage_rewards, dim=0).sum(dim=0)
                    self.rew_buf[:] = _total
                    _pure_composed = True
                    if not hasattr(self, '_pure_compose_logged'):
                        self._pure_compose_logged = True
                        import logging as _lgpc
                        _lgpc.getLogger(__name__).info(
                            f'[pure_compose] summing {len(_stage_rewards)} eureka layers; '
                            f'legacy gates/bonuses inactive')
                else:
                    _pure_composed = False
                if not _pure_composed:
                    _total = _stage_rewards[0]
                # legacy nav/manip arithmetic runs ONLY on the legacy
                # path. It used to run as dead compute under pure compose; run 10c
                # showed the composition's catch-all try silently swallows anything
                # thrown before the behavior logger (the actual thrower there was a
                # malformed params file, but the exposure class is general).
                if (not _pure_composed) and len(_stage_rewards) >= 2:
                    _nav_gate = torch.exp(-(self.base_obj_dis - 0.7) ** 2 / 0.2)
                    # GRASP-RETIRE: once the gripper is closed on the
                    # cube the manip layer has met its sub-goal. Left at full weight
                    # it OPPOSES the lift layer: reach and grasp both scale as
                    # exp(-k*curr_dist), and raising the cube increases curr_dist.
                    # Measured at curr_dist=0.029: reach=35.7 + grasp=29.9 lost vs
                    # arm_raise=0.25 gained, a 260:1 ratio against lifting. The
                    # policy correctly learned to press DOWN (az +0.053 -> -0.22
                    # while grasp_rate rose 54%->89%). A frozen layer must retire
                    # when its sub-goal is achieved, not persist and compete.
                    # Only applies when a lift layer is present (3 layers).
                    if len(_stage_rewards) >= 3:
                        _rf = float(__import__("os").environ.get("GRASP_RETIRE_FRAC", 0.0))
                        _grasp_done = ((self.curr_dist < 0.08) & (self.actions[:, 6] < 0.0)
                                        & (self.curr_height > -0.02)).float()  # no hold pay for cube on the floor
                        _retire = 1.0 - _rf * _grasp_done
                        _hb = float(__import__("os").environ.get("GRASP_HOLD_BONUS", 0.0))
                        _hbs = float(__import__("os").environ.get("GRASP_HOLD_BONUS_SHAPED", 0.0))
                        _lp = float(__import__("os").environ.get("LIFT_PROGRESS_W", 0.0))
                        _zw = float(__import__("os").environ.get("LIFT_ZVEL_W", 0.0))
                        _dw = float(__import__("os").environ.get("LIFT_DELTA_W", 0.0))
                        if not hasattr(self, "_prev_highest_obj"):
                            self._prev_highest_obj = self.highest_object.clone()
                        _dh = torch.clamp(self.highest_object - self._prev_highest_obj, min=0.0, max=0.02)
                        self._prev_highest_obj = self.highest_object.clone()
                        _hold_pay = (_hb + _hbs * torch.exp(-(self.curr_dist ** 2) / 0.01)
                                     + _lp * torch.clamp(self.curr_height, 0.0, 0.4)
                                     + _zw * torch.clamp(self.cube_z_vel, 0.0, 1.0)
                                     + _dw * _dh) * _grasp_done
                        _sb = float(__import__("os").environ.get("LIFT_SUCCESS_BONUS", 0.0))
                        _hold_pay = _hold_pay + _sb * self.lifted_now.float()
                        _total = _total + _nav_gate * (_retire * _stage_rewards[1] + _hold_pay)
                        self.extras["retire"] = _retire.mean().item()
                        self.extras["hold_frac"] = _grasp_done.mean().item()
                    else:
                        _total = _total + _nav_gate * _stage_rewards[1]
                    self.extras["nav_gate"] = _nav_gate.mean().item()
                if (not _pure_composed) and len(_stage_rewards) >= 3:
                    _gripper_closed = (self.actions[:, 6] < 0.0).float()
                    # Bandwidth 0.02 keeps manip_gate above 0.5 at curr_dist=0.10 m.
                    # At 0.005 the gate falls to 0.14 there, so the lift reward
                    # is nearly zero at the distance the grasp stage reaches.
                    _manip_gate = torch.exp(-(self.curr_dist ** 2) / 0.02) * _gripper_closed
                    _total = _total + _manip_gate * _stage_rewards[2]
                    self.extras["manip_gate"] = _manip_gate.mean().item()
                if not _pure_composed:
                    self.rew_buf[:] = _total
                # Behavior log every 500 steps.
                if hasattr(self, 'global_step_counter') and int(self.global_step_counter) % 500 == 0:
                    import logging as _lg21
                    _l21 = _lg21.getLogger(__name__)
                    _cd = self.curr_dist
                    _close = self.closest_dist if hasattr(self, 'closest_dist') else _cd
                    _grip = self.actions[:, 6]
                    _ch = self.curr_height if hasattr(self, 'curr_height') else _cd * 0
                    _lifted = self.lifted_object.float() if hasattr(self, 'lifted_object') else _cd * 0
                    _success_rate = _lifted.mean().item()
                    # HONEST METRICS (revised): grasp_rate = gripper CLOSED at the cube.
                    # Geometry: ee_gripper_link is 0.135m fwd of gripperStator; fingers grip
                    # ~0.05-0.10m fwd, so curr_dist ~0.05-0.08 = cube IN the jaws (not "7cm short").
                    # Env's own lifted_object uses d1<0.10. Threshold 0.08 = closed AT the cube.
                    _contact_mask = ((_cd < 0.08) & (_grip < -0.3)).float()
                    _grasp_rate = _contact_mask.mean().item()
                    # closing_at_contact over all envs (same as grasp_rate now; kept name for logs)
                    # held_rate REMOVED: with a binary position-commanded gripper there is no
                    # accurate static-hold signal (it fired ~0.8 while the cube never moved and
                    # grasp_d stayed 0.07). A real hold is only observable via cube motion (iter2).
                    _held_rate = 0.0  # deprecated; not a trustworthy signal in iter1
                    # GROUND-TRUTH DIAG
                    _diag_frac_closed = (_grip < -0.3).float().mean().item()
                    # grasp_d/h computed over the TRUE-contact mask (closed at <3cm), so grasp_d
                    # reflects how close the gripper is WHEN it closes at the cube (<0.08).
                    _n_g = _contact_mask.sum().item()
                    if _n_g > 0:
                        _diag_grasp_h = (_ch * _contact_mask).sum().item() / _n_g
                        _diag_grasp_d = (_cd * _contact_mask).sum().item() / _n_g
                    else:
                        _diag_grasp_h = 0.0; _diag_grasp_d = 0.0
                    # also report the honest raw min-distance achieved (not mask-gated)
                    _diag_curr_dist_min = _cd.min().item()
                    _diag_offtable = (_ch > 0.01).float().mean().item()
                    _lc = quat_rotate_inverse(self.ee_orn, self._cube_root_states[:,:3] - self.ee_pos)
                    _gm = _contact_mask; _ng = _gm.sum().item()
                    if _ng > 0:
                        _lx=(_lc[:,0]*_gm).sum().item()/_ng; _ly=(_lc[:,1]*_gm).sum().item()/_ng
                        _lz=(_lc[:,2]*_gm).sum().item()/_ng; _lay=(_lc[:,1].abs()*_gm).sum().item()/_ng
                        _fmv=torch.norm(self._contact_forces[:,self.mover_idx,:],dim=-1)
                        _gf=(_fmv*_gm).sum().item()/_ng
                        _gsel=_fmv[_gm.bool()]
                        _q=torch.quantile(_gsel,torch.tensor([0.1,0.5,0.9],device=_gsel.device))
                        _q10,_q50,_q90=_q[0].item(),_q[1].item(),_q[2].item()
                        _az=(self.actions[:,2]*_gm).sum().item()/_ng
                        _dz=(self.delta_goal_cart[:,2]*_gm).sum().item()/_ng
                        _gz=(self.curr_ee_goal_cart[:,2]*_gm).sum().item()/_ng
                        _atclamp=((self.curr_ee_goal_cart[:,2]>0.595).float()*_gm).sum().item()/_ng
                    else:
                        _lx=_ly=_lz=_lay=_gf=_q10=_q50=_q90=_az=_dz=_gz=_atclamp=0.0
                    _fwd = quat_apply(self.ee_orn, torch.tensor([1.,0.,0.], device=self.device).repeat(self.num_envs,1))
                    self.grasp_pos = self.ee_pos - self.grasp_offset * _fwd
                    _cpos = self._cube_root_states[:, :3]
                    _dg = torch.norm(self.grasp_pos - _cpos, dim=-1)
                    _gap = torch.norm(self.grasp_pos - self.mover_pos, dim=-1)
                    _ds = torch.norm(self.stator_pos - _cpos, dim=-1)
                    _dm = torch.norm(self.mover_pos  - _cpos, dim=-1)
                    _fs = torch.norm(self._contact_forces[:, self.stator_idx, :], dim=-1)
                    _fm = torch.norm(self._contact_forces[:, self.mover_idx, :], dim=-1)
                    _cm = _contact_mask
                    _ncm = _cm.sum().item()
                    if _ncm > 0:
                        _jaw_ds=(_ds*_cm).sum().item()/_ncm; _jaw_dm=(_dm*_cm).sum().item()/_ncm
                        _jaw_fs=(_fs*_cm).sum().item()/_ncm; _jaw_fm=(_fm*_cm).sum().item()/_ncm
                    else:
                        _jaw_ds=_jaw_dm=_jaw_fs=_jaw_fm=0.0
                    _mv = (_ch > 0.01).float(); _nmv = _mv.sum().item()
                    _diag_off_d = ((_cd*_mv).sum().item()/_nmv) if _nmv>0 else 0.0
                    # Gripper orientation, mean across environments.
                    # ee_forward_dot_cube > 0 means the gripper points toward the cube.
                    # ee_palm_dot_down > 0 means the palm faces down. Both should be near +1.
                    _fwd = self.ee_forward_dot_cube.mean().item() if hasattr(self, 'ee_forward_dot_cube') else 0.0
                    _palm = self.ee_palm_dot_down.mean().item() if hasattr(self, 'ee_palm_dot_down') else 0.0
                    # Full-training stage gates read approach metrics from this line only.
                    _bd = self.base_obj_dis.mean().item() if hasattr(self, 'base_obj_dis') else -1.0
                    _bdm = self.min_base_obj_dis.mean().item() if hasattr(self, 'min_base_obj_dis') else -1.0
                    _l21.info(f"[behavior] step={int(self.global_step_counter)} "
                              f"curr_dist[min/mean/max]={_cd.min().item():.3f}/{_cd.mean().item():.3f}/{_cd.max().item():.3f} "
                              f"closest[min/mean]={_close.min().item():.3f}/{_close.mean().item():.3f} "
                              f"gripper[min/mean/max]={_grip.min().item():+.3f}/{_grip.mean().item():+.3f}/{_grip.max().item():+.3f} "
                              f"height[max]={_ch.max().item():.3f} "
                              f"orn[fwd/palm]={_fwd:+.2f}/{_palm:+.2f} "
                              f"grasp_rate={_grasp_rate:.2%} "
                              f"held_rate={_held_rate:.2%} "
                              f"lifted_rate={_success_rate:.2%} "
                              f"| DIAG frac_closed={_diag_frac_closed:.2%} grasp_h={_diag_grasp_h:.3f} grasp_d={_diag_grasp_d:.3f} offtable={_diag_offtable:.2%} | GRASPLOCAL x={_lx:+.4f} y={_ly:+.4f} z={_lz:+.4f} |y|={_lay:.4f} GRIPF={_gf:.2f} q10/50/90={_q10:.1f}/{_q50:.1f}/{_q90:.1f} | ARM az={_az:+.3f} dz={_dz:+.5f} goalz={_gz:+.3f} clamped={_atclamp:.1%} off_d={_diag_off_d:.3f} | JAW d_stat={_jaw_ds:.3f} d_mov={_jaw_dm:.3f} f_stat={_jaw_fs:.2f} f_mov={_jaw_fm:.2f} | GPOS off={self.grasp_offset:.3f} d_cube={_dg.mean().item():.3f} gap_to_jaw={_gap.mean().item():.3f} "
                              f"| bdist[mean]={_bd:.3f} bdist_min[mean]={_bdm:.3f}")
                self.rew_dict = _composed_rew_dict

                for _rew_name in self.rew_dict:
                    self.extras[_rew_name] = self.rew_dict[_rew_name].mean()
                    if _rew_name not in self.episode_sums:
                        self.episode_sums[_rew_name] = torch.zeros(self.num_envs, device=self.device)
                    self.episode_sums[_rew_name] += self.rew_dict[_rew_name]
            except Exception as _e:
                import traceback as _tb
                _lg.getLogger(__name__).warning(f"[EurekaReward] {type(_e).__name__}: {_e}\n{_tb.format_exc()}")

        # gt_reward logged for upstream Eureka's correlation metric (always, both branches)
        try:
            _gt_a, _ = self._reward_approaching()
            _gt_l, _ = self._reward_lifting()
            _gt_p, _ = self._reward_pick_up()
            _gt = (_gt_a + _gt_l + _gt_p)
            self.extras["gt_reward"]  = _gt.mean().item()
            self.extras["gpt_reward"] = self.rew_buf.mean().item()
        except Exception:
            pass

    def get_walking_cmd_mask(self, env_ids=None, return_all=False):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        walking_mask0 = torch.abs(self.commands[env_ids, 0]) > LIN_VEL_X_CLIP
        walking_mask1 = torch.abs(self.commands[env_ids, 1]) > ANG_VEL_PITCH_CLIP
        walking_mask2 = torch.abs(self.commands[env_ids, 2]) > ANG_VEL_YAW_CLIP
        walking_mask = walking_mask0 | walking_mask1 | walking_mask2
        if return_all:
            return walking_mask0, walking_mask1, walking_mask2, walking_mask
        return walking_mask
            
    def _step_contact_targets(self):
        if self.observe_gait_commands:
            frequencies = 2
            phases = 0.5
            offsets = 0
            bounds = 0
            durations = 0.5
            self.gait_indices = torch.remainder(self.gait_indices + self.dt * frequencies, 1.0)
            
            is_walking = self.get_walking_cmd_mask()
            
            # suddenly want to stop
            suddenstop_indices = (self.gait_wait_timer > 0) | ((~is_walking) & (self.is_walking))
            if len(self.gait_indices[suddenstop_indices]) > 0:     
                self.gait_indices[suddenstop_indices] += 1
            overdue_indices = self.gait_wait_timer >= GAIT_WAIT_TIME
            if len(self.gait_indices[overdue_indices]) > 0:
                self.gait_indices[overdue_indices] = torch.zeros(self.num_envs, dtype=torch.float, 
                                                                                    device=self.device, requires_grad=False) 
                self.gait_wait_timer[overdue_indices] = 0
            # command to stop, last status is stop
            elseindices = (self.gait_wait_timer == 0) & ((~is_walking) & (~self.is_walking))
            elseindices = elseindices.to(torch.bool)
            if len(self.gait_indices[elseindices]) > 0:
                self.gait_wait_timer[elseindices] = 0
                self.gait_indices[elseindices] = 0

            # # No tricks
            # self.gait_indices[~is_walking] = 0

            self.is_walking = is_walking

            foot_indices = [self.gait_indices + phases + offsets + bounds,
                            self.gait_indices + offsets,
                            self.gait_indices + bounds,
                            self.gait_indices + phases]

            self.clock_inputs[:, 0] = torch.sin(2 * np.pi * foot_indices[0])
            self.clock_inputs[:, 1] = torch.sin(2 * np.pi * foot_indices[1])
            self.clock_inputs[:, 2] = torch.sin(2 * np.pi * foot_indices[2])
            self.clock_inputs[:, 3] = torch.sin(2 * np.pi * foot_indices[3])
    
    def get_all_pos_targets(self, ee_goal_cart, ee_goal_orn_quat):
        dpos = ee_goal_cart - self.ee_pos
        drot = orientation_error(ee_goal_orn_quat, self.ee_orn / torch.norm(self.ee_orn, dim=-1).unsqueeze(-1))
        dpose = torch.cat([dpos, drot], dim=-1).unsqueeze(-1)
        arm_pos_targets = self.control_ik(dpose) + self._dof_pos[:, -(6 + self.num_gripper_joints):-self.num_gripper_joints]
        all_pos_targets = torch.zeros_like(self._dof_pos)
        all_pos_targets[:, -(6 + self.num_gripper_joints):-self.num_gripper_joints] = arm_pos_targets
        all_pos_targets[:, -self.num_gripper_joints:] = self.gripper_dof_pos
        
        return all_pos_targets
    
    def get_torques(self):
        self.torques = self._compute_torques(self.last_low_actions)
        
        return self.torques
    
    def floating_base_control(self):
        actor_root_state_copy = self._root_states.clone()
        x_vel_local = self.commands[:, 0]
        vel_global = quat_apply(self._robot_root_states[:, 3:7], torch.cat([x_vel_local.unsqueeze(-1), torch.zeros_like(x_vel_local.unsqueeze(-1)), torch.zeros_like(x_vel_local.unsqueeze(-1))], dim=-1))
        yaw_vel_local = self.commands[:, 2]
        yaw_vel_global = quat_apply(self._robot_root_states[:, 3:7], torch.cat([torch.zeros_like(yaw_vel_local.unsqueeze(-1)), torch.zeros_like(yaw_vel_local.unsqueeze(-1)), yaw_vel_local.unsqueeze(-1)], dim=-1))
        actor_root_state_copy[self._robot_actor_ids, 7:10] = vel_global.squeeze(-1)
        actor_root_state_copy[self._robot_actor_ids, 9] = self.commands[:, 1]
        actor_root_state_copy[self._robot_actor_ids, 12] = yaw_vel_global[:, -1]
        actor_root_state_copy[self._robot_actor_ids, 2] = torch.clip(actor_root_state_copy[self._robot_actor_ids, 2], 0.4, 0.55)
        self.gym.set_actor_root_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(actor_root_state_copy),
                                                        gymtorch.unwrap_tensor(self._robot_actor_ids), self.num_envs)

    def step(self, actions: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Step the physics of the environment.

        Args:
            actions: actions to apply
        Returns:
            Observations, rewards, resets, info
            Observations are dict of observations (currently only one member called 'obs')
        """
        
        if self.pred_success:
            if actions.shape[-1] == (self.action_space.shape[-1]+1):
                actions, _ = actions[...,:-1], actions[...,-1]
                
        if self.rand_control:
            self.control_freq_low = random.randint(self.control_freq_low_init-1, self.control_freq_low_init)
        
        # randomize actions
        if self.dr_randomizations.get('actions', None):
            actions = self.dr_randomizations['actions']['noise_lambda'](actions)

        action_tensor = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        # action_tensor[:, -2:] = 0.
        # action_tensor[:, -3] = torch.sigmoid(action_tensor[:, -3]) # TODO: remove this for older version
        # apply actions
        ee_goal_cart, ee_goal_orn_quat = self.pre_physics_step(action_tensor)
        
        img_delay_frame = self.img_delay_frame
        if self.img_delay_frame >= 1:
            img_delay_frame = random.randint(self.img_delay_frame-1, self.img_delay_frame) # random the delay
        # front_img_delay_frame = random.randint(self.img_delay_frame-1, self.img_delay_frame+1) 
        # wrist_img_delay_frame = random.randint(front_img_delay_frame, self.img_delay_frame+1)
        # -------------------------query low level and simulate--------------------------
        for low_step in range(self.control_freq_low):
            if not self.floating_base:
                self._compute_low_level_observations()
                with torch.no_grad():
                    low_actions = self.low_level_policy(self.low_obs_buf.detach(), hist_encoding=True)
                low_actions = reindex_all(low_actions)
            
                self.last_low_actions[:] = low_actions[:]

            if self.floating_base:
                all_pos_targets = self.get_all_pos_targets(ee_goal_cart, ee_goal_orn_quat)
                self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(all_pos_targets))
                self.floating_base_control()
                
            # step physics and render each frame
            for i in range(self.control_freq_inv):
                if self.floating_base:
                    pass
                    # self.floating_base_control()
                else:
                    env_torques = self.get_torques()
                    all_pos_targets = self.get_all_pos_targets(ee_goal_cart, ee_goal_orn_quat)
                    self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(all_pos_targets))
                    self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(env_torques))
                self.gym.simulate(self.sim)
                self._refresh_sim_tensors()
            if not self.headless:
                self.render()
            
            if self.enable_camera:
                if ((self.control_freq_low - low_step - 1) == img_delay_frame): # simulate the real delay, 0.1s
                    self.obtain_imgs()
                    # self.obtain_front_imgs()
                    
                # if ((self.control_freq_low - low_step - 1) == front_img_delay_frame): # simulate the real delay, 0.1s
                #     self.obtain_front_imgs()
                    
                # if ((self.control_freq_low - low_step - 1) == wrist_img_delay_frame): # simulate the real delay, 0.1s
                #     self.obtain_wrist_imgs()
            
        # to fix!
        if self.device == 'cpu':
            self.gym.fetch_results(self.sim, True)

        # compute observations, rewards, resets, ...
        self.post_physics_step()

        self.control_steps += 1

        # fill time out buffer: set to 1 if we reached the max episode length AND the reset buffer is 1. Timeout == 1 makes sense only if the reset buffer is 1.
        self.timeout_buf = (self.progress_buf >= self.max_episode_length - 1) & (self.reset_buf != 0)

        # randomize observations
        if self.dr_randomizations.get('observations', None):
            self.obs_buf = self.dr_randomizations['observations']['noise_lambda'](self.obs_buf)

        self.extras["time_outs"] = self.timeout_buf.to(self.rl_device)

        self.obs_dict["obs"] = torch.clamp(self.obs_buf, -self.clip_obs, self.clip_obs).to(self.rl_device)

        # asymmetric actor-critic
        if self.num_states > 0:
            self.obs_dict["states"] = self.get_state()

        return self.obs_dict, self.rew_buf.to(self.rl_device), self.reset_buf.to(self.rl_device), self.extras
    
    def pre_physics_step(self, action_tensor):
        if (not self.stu_distill) and self.global_step_counter <= 15000:
            action_delay = 0
        else:
            action_delay = 1
            
        # -------------------------receive commands----------------------------
        self.action_history_buf = torch.cat([self.action_history_buf[:, 1:], action_tensor[:, None, :]], dim=1)
        action_tensor = self.action_history_buf[:, -action_delay - 1]
        if self.arm_delay and (action_delay > 0):
            action_tensor[:, :7] =  self.action_history_buf[:, -action_delay - 2, :7] # Arm uses one more step delay
        self.actions[:] = action_tensor[:]
        # Stage-1 nav-only freeze: when mask_arm is set, prevent the policy
        # from commanding any arm motion. Without this, mask_arm only hides
        # arm state from the observation; arm deltas still accumulate into
        # curr_ee_goal_cart and IK keeps tracking, so the arm flails blindly
        # during the navigation stage. Setting deltas to 0 keeps
        # curr_ee_goal_cart at its init [0.46, 0.0, 0.55]. Setting gripper
        # action to +1.0 keeps gripper open AND avoids the line-1621
        # `actions[:, 6] < 0` gate that would zero base nav commands.
        if self.mask_arm:
            self.actions[:, 0:6] = 0.0
            self.actions[:, 6]   = 1.0
        if self.cfg["env"].get("lockEeOrientation", False):
            self.actions[:, 3:6] = 0.0
        # Without tanh, clip(a, +-0.02) makes any |a| > 0.02 a full step: at PPO's arm std
        # (~0.6) the goal random-walks 2 cm and 0.06 rad per step and the jaws never settle.
        scaled_arm = self.cfg["env"]["useTanh"] or self.cfg["env"].get("scaledArmActions", False)
        # -------------------------delta based on current ee pos----------------------------
        # arm_base_local = torch.tensor([0.3, 0.0, 0.09], device=self.device).repeat(self.num_envs, 1)
        # arm_base = quat_apply(self._robot_root_states[:, 3:7], arm_base_local) + self._robot_root_states[:, :3]
        # ee_cart = quat_rotate_inverse(self._robot_root_states[:, 3:7], self.ee_pos - arm_base)
        # ee_goal_cart_local = ee_cart + torch.clip(actions[:, :3], -0.1, 0.1)
        # ee_goal_cart = quat_apply(self._robot_root_states[:, 3:7], ee_goal_cart_local) + arm_base
        # self.curr_ee_goal_cart[:] = ee_goal_cart
        
        # ee_goal_orn_delta_rpy = torch.clip(actions[:, 3:6], -0.5, 0.5)
        # ee_local_orn = quat_mul(quat_conjugate(self._robot_root_states[:, 3:7]), self.ee_orn)
        # ee_local_orn_rpy = torch.stack(euler_from_quat(ee_local_orn), dim=-1)
        # ee_goal_orn_rpy_local = ee_local_orn_rpy + ee_goal_orn_delta_rpy
        # ee_goal_orn_quat_local = quat_from_euler_xyz(ee_goal_orn_rpy_local[:, 0], ee_goal_orn_rpy_local[:, 1], ee_goal_orn_rpy_local[:, 2])
        # ee_goal_orn_quat = quat_mul(self._robot_root_states[:, 3:7], ee_goal_orn_quat_local)
        # -------------------------delta based on current ee pos----------------------------
        
        # -------------------------delta based on current ee goal----------------------------
        if False: # self.cfg["env"].get("lastCommands", False) and (self.global_step_counter > 50000 or self.enable_camera):
            if self.cfg["env"]["useTanh"]:
                self.delta_goal_cart = self.actions[:, :3] * 0.015
            else:
                self.delta_goal_cart = torch.clip(self.actions[:, :3], -0.015, 0.015)
        else:
            if scaled_arm:
                self.delta_goal_cart = torch.clamp(self.actions[:, :3], -1.0, 1.0) * 0.02
            else:
                self.delta_goal_cart = torch.clip(self.actions[:, :3], -0.02, 0.02)
        self.curr_ee_goal_cart[:] = self.curr_ee_goal_cart + self.delta_goal_cart
        # self.curr_ee_goal_cart[:, 0] = torch.clip(self.curr_ee_goal_cart[:, 0], 0.0, 0.9)
        self.curr_ee_goal_cart[:, 0] = torch.clip(self.curr_ee_goal_cart[:, 0], 0., 0.7)
        self.curr_ee_goal_cart[:, 1] = torch.clip(self.curr_ee_goal_cart[:, 1], -0.7, 0.7)
        self.curr_ee_goal_cart[:, 2] = torch.clip(self.curr_ee_goal_cart[:, 2], -0.6, 0.6)
        ee_goal_cart = quat_apply(self._robot_root_states[:, 3:7], self.curr_ee_goal_cart) + self.arm_base
        
        if scaled_arm:
            self.delta_goal_orn = torch.clamp(self.actions[:, 3:6], -1.0, 1.0) * 0.06
        else:
            self.delta_goal_orn = torch.clip(self.actions[:, 3:6], -0.06, 0.06)
        self.curr_ee_goal_orn_rpy[:] = self.curr_ee_goal_orn_rpy + self.delta_goal_orn
        # self.curr_ee_goal_orn_rpy[:] = self.curr_ee_goal_orn_rpy + torch.clip(actions[:, 3:6], -0.04, 0.04)
        # self.curr_ee_goal_orn_rpy[:] = self.curr_ee_goal_orn_rpy + torch.clip(actions[:, 3:6], -0.02, 0.02)
        ee_goal_local_orn = quat_from_euler_xyz(self.curr_ee_goal_orn_rpy[:, 0], self.curr_ee_goal_orn_rpy[:, 1], self.curr_ee_goal_orn_rpy[:, 2])
        ee_goal_orn_quat = quat_mul(self._robot_root_states[:, 3:7], ee_goal_local_orn)
        # -------------------------delta based on current ee goal----------------------------
        self.set_gripper()
        self.clip_commands()
        if (not self.pitch_control) and (not self.floating_base):
            self.commands[:, 1] = 0
        if self.pitch_control:
            if self.cfg["env"]["useTanh"]:
                self.commands[:, 1] = self.actions[:, 9] * 0.6
            else:
                self.commands[:, 1] = torch.clip(self.actions[:, 9], -0.6, 0.6)
        
        if self.floating_base:
            if self.cfg["env"]["useTanh"]:
                self.commands[:, 1] = self.actions[:, 9] * 0.3
            else:
                self.commands[:, 1] = torch.clip(self.actions[:, 9], -0.3, 0.3)
        
        if self.cfg["env"]["useTanh"]:
            self.commands[:, 2] = self.actions[:, 8] * 0.6
        else:
            self.commands[:, 2] = torch.clip(self.actions[:, 8], -0.6, 0.6)
        # set small commands to zero
        if self.cfg["env"].get("smallValueSetZero", False):
            self.commands[:, :] *= (torch.logical_or(torch.abs(self.commands[:, 0]) > LIN_VEL_X_CLIP, torch.abs(self.commands[:, 2]) > ANG_VEL_YAW_CLIP)).unsqueeze(1)
        # -------------------------receive commands----------------------------
        self.clipped_actions[:, :3] = self.delta_goal_cart[:].clone()
        self.clipped_actions[:, 3:6] = self.delta_goal_orn[:].clone()
        self.clipped_actions[:, 6] = self.actions[:,6].clone()
        if self.pitch_control:
            self.clipped_actions[:, 7:] = self.commands[:].clone()
        else:
            self.clipped_actions[:, 7] = self.commands[:,0].clone()
            self.clipped_actions[:, 8] = self.commands[:,2].clone()
        self.command_history_buf = torch.cat([self.command_history_buf[:, 1:], self.clipped_actions[:, None, :]], dim=1)
        
        if self.stop_pick:
            self.commands = torch.where(self.actions[:, 6].unsqueeze(-1) < 0, torch.zeros_like(self.commands), self.commands) # Start to close then we should stop
        
        if self.rand_depth_clip:
            self.depth_clip_lower = torch_rand_float(self.depth_clip_rand_range[0], self.depth_clip_rand_range[1], (self.num_envs,1), device=self.device).unsqueeze(-1)

        return ee_goal_cart, ee_goal_orn_quat
    
    def set_gripper(self):
        u_gripper = self.actions[:, 6].unsqueeze(-1)
        if self.num_gripper_dof == 1:
            self.gripper_dof_pos[:] = torch.where(u_gripper >= 0, self.dof_limits_lower[-1].item(), self.dof_limits_upper[-1].item()) # >= 0 open
        elif self.num_gripper_dof == 2:
            # TODO: May check this; dof limits lower or higher corresponds to gripper open or close
            self.gripper_dof_pos[:, -2] = torch.where(u_gripper >= 0, self.dof_limits_lower[-2].item(), self.dof_limits_upper[-2].item())
            self.gripper_dof_pos[:, -1] = torch.where(u_gripper >= 0, self.dof_limits_lower[-1].item(), self.dof_limits_upper[-1].item())
        else:
            raise NotImplementedError
    
    # def clip_commands(self):
    #     if not self.commands_curriculum:
    #         if self.cfg["env"]["useTanh"]:
    #             self.commands[:, 0] = self.actions[:, 7] * 0.4
    #         else:
    #             self.commands[:, 0] = torch.clip(self.actions[:, 7], -0.4, 0.4)
    #         return

    #     if self.cfg["env"]["useTanh"]:
    #         if (self.global_step_counter > 30000) or self.stu_distill:
    #             self.commands[:, 0] = self.actions[:, 7] * 0.22
    #         elif self.global_step_counter > 20000:
    #             self.commands[:, 0] = self.actions[:, 7] * 0.3
    #         elif self.global_step_counter > 10000:
    #             self.commands[:, 0] = self.actions[:, 7] * 0.38
    #         else:
    #             self.commands[:, 0] = self.actions[:, 7] * 0.45
    #     else:
    #         if (self.global_step_counter > 30000) or self.stu_distill:
    #             self.commands[:, 0] = torch.clip(self.actions[:, 7], -0.22, 0.22)
    #         elif self.global_step_counter > 20000:
    #             self.commands[:, 0] = torch.clip(self.actions[:, 7], -0.3, 0.3)
    #         elif self.global_step_counter > 10000:
    #             self.commands[:, 0] = torch.clip(self.actions[:, 7], -0.38, 0.38)
    #         else:
    #             self.commands[:, 0] = torch.clip(self.actions[:, 7], -0.45, 0.45)
    
    # For random gripper kp
    def clip_commands(self):
        if not self.commands_curriculum:
            if self.cfg["env"]["useTanh"]:
                self.commands[:, 0] = self.actions[:, 7] * 0.4
            else:
                self.commands[:, 0] = torch.clip(self.actions[:, 7], -0.4, 0.4)
            return

        if self.cfg["env"]["useTanh"]:
            if (self.global_step_counter > 45000) or self.stu_distill:
                self.commands[:, 0] = self.actions[:, 7] * 0.22
            elif self.global_step_counter > 30000:
                self.commands[:, 0] = self.actions[:, 7] * 0.3
            elif self.global_step_counter > 15000:
                self.commands[:, 0] = self.actions[:, 7] * 0.38
            else:
                self.commands[:, 0] = self.actions[:, 7] * 0.45
        else:
            if (self.global_step_counter > 45000) or self.stu_distill:
                self.commands[:, 0] = torch.clip(self.actions[:, 7], -0.22, 0.22)
            elif self.global_step_counter > 30000:
                self.commands[:, 0] = torch.clip(self.actions[:, 7], -0.3, 0.3)
            elif self.global_step_counter > 15000:
                self.commands[:, 0] = torch.clip(self.actions[:, 7], -0.38, 0.38)
            else:
                self.commands[:, 0] = torch.clip(self.actions[:, 7], -0.45, 0.45)
    
    def _compute_states_buf(self):
        self.states_buf[:] = torch.cat([self.camera_history_buf.view(self.num_envs, -1), self.obs_buf[:, (self.num_features + 6):-(self.num_actions + 3)], self.obs_buf[:, -self.num_actions:]], dim=-1)
        
    def update_roboinfo(self):
        # Arm base
        base_quat = self._robot_root_states[:, 3:7]
        arm_base_local = torch.tensor([0.3, 0.0, 0.09], device=self.device).repeat(self.num_envs, 1)
        self.arm_base = quat_apply(base_quat, arm_base_local) + self._robot_root_states[:, :3]
        
    def obtain_imgs(self):
        self.gym.fetch_results(self.sim, True)
        self.gym.step_graphics(self.sim)
        self.gym.render_all_camera_sensors(self.sim)
        self.gym.start_access_image_tensors(self.sim)
        self.depth_image_flat, self.wrist_depth_image_flat, self.forward_mask, self.wrist_mask, self.forward_depth_seg, self.wrist_depth_seg = self._get_camera_obs()
        if self.camera_mode == "rgb":
            self.forward_rgb, self.wrist_rgb = self._get_rgb_obs()
        self.gym.end_access_image_tensors(self.sim)
        
    def _get_rgb_obs(self):
        """RGB from both cameras: uint8 RGBA (N,H,W,4) -> float RGB in [0,1],
        channel-first (N,3,H,W), flattened to (N, 3*H*W)."""
        fwd = torch.stack(self.camera_sensor_dict["forward_rgb"]).to(self.device)[..., :3].float() / 255.0
        fwd = fwd.permute(0, 3, 1, 2).contiguous()
        wr = torch.stack(self.camera_sensor_dict["wrist_rgb"]).to(self.device)[..., :3].float() / 255.0
        wr = wr.permute(0, 3, 1, 2).contiguous()
        if self.cfg["sensor"]["wrist_camera"].get("resized_resolution", False):
            wr = self.resize_transform(wr)
        return fwd.flatten(start_dim=1), wr.flatten(start_dim=1)

    def make_img_obs(self):
        if self.camera_mode == "full" or self.camera_mode == "seperate":
            tensor_obs = torch.cat([self.forward_mask, self.wrist_mask, self.forward_depth_seg, self.wrist_depth_seg], dim=-1)
        elif self.camera_mode == "wrist_seg":
            tensor_obs = torch.cat([self.forward_mask, self.wrist_mask, self.forward_depth_seg], dim=-1)
        elif self.camera_mode == "front_only":
            tensor_obs = torch.cat([self.forward_mask, self.forward_depth_seg], dim=-1)
        elif self.camera_mode == "rgb":
            tensor_obs = torch.cat([self.forward_rgb, self.wrist_rgb], dim=-1)
        self.camera_history_buf = torch.where(
            (self.progress_buf <= 1)[:, None, None],
            torch.stack([tensor_obs] * self.camera_history_len, dim=1),
            self.camera_history_buf
        )
        self.camera_history_buf = torch.cat([
            self.camera_history_buf[:, 1:],
            tensor_obs.unsqueeze(1)
        ], dim=1)
        
    def obtain_front_imgs(self):
        self.gym.fetch_results(self.sim, True)
        self.gym.step_graphics(self.sim)
        self.gym.render_all_camera_sensors(self.sim)
        self.gym.start_access_image_tensors(self.sim)
        self.depth_image_flat, self.forward_mask, self.forward_depth_seg = self._get_front_camera_obs()
        self.gym.end_access_image_tensors(self.sim)
    
    def obtain_wrist_imgs(self):
        self.gym.fetch_results(self.sim, True)
        self.gym.step_graphics(self.sim)
        self.gym.render_all_camera_sensors(self.sim)
        self.gym.start_access_image_tensors(self.sim)
        self.wrist_depth_image_flat, self.wrist_mask, self.wrist_depth_seg = self._get_wrist_camera_obs()
        self.gym.end_access_image_tensors(self.sim)
    
    def post_physics_step(self):
        self.progress_buf += 1
        self.global_step_counter += 1
        self.local_step_counter += 1
        # print("global step: ", self.global_step_counter)
        self._refresh_sim_tensors()
        self.update_roboinfo()
        self.check_termination()
        self.compute_reward()
        self.last_actions[:] = self.actions[:]
        self._compute_observations()
        if self.enable_camera: 
            # self.obtain_imgs() # We do not obtain here, to simulate the camera delay
            # self.obtain_wrist_imgs()
            self.make_img_obs()
            self._compute_states_buf()
        
        if self.debug_vis:
            env_id = 0
            if self.enable_camera:
                forward_depth_window_name = "Forward Depth Image"
                wrist_depth_window_name = "Wrist Depth Image"
                forward_mask_window_name = "Forward Mask Image"
                wrist_mask_window_name = "Wrist Mask Image"
                forward_depth_seg_window_name = "Forward Depth Seg Image"
                wrist_depth_seg_window_name = "Wrist Depth Seg Image"
                cv2.namedWindow(forward_depth_window_name, cv2.WINDOW_NORMAL)
                cv2.namedWindow(wrist_depth_window_name, cv2.WINDOW_NORMAL)
                cv2.namedWindow(forward_mask_window_name, cv2.WINDOW_NORMAL)
                cv2.namedWindow(wrist_mask_window_name, cv2.WINDOW_NORMAL)
                cv2.namedWindow(forward_depth_seg_window_name, cv2.WINDOW_NORMAL)
                cv2.namedWindow(wrist_depth_seg_window_name, cv2.WINDOW_NORMAL)
                forward_depth, wrist_depth, forward_mask, wrist_mask, forward_depth_seg, wrist_depth_seg = self.depth_image_flat, self.wrist_depth_image_flat, self.forward_mask, self.wrist_mask, self.forward_depth_seg, self.wrist_depth_seg
                # forward_depth, wrist_depth, forward_mask, wrist_mask, forward_depth_seg, wrist_depth_seg = self._get_camera_obs()
                img_width = self.cfg["sensor"]["resized_resolution"][0]
                img_height = self.cfg["sensor"]["resized_resolution"][1]
                forward_depth_image = forward_depth[env_id].reshape(img_height, img_width)
                wrist_depth_image = wrist_depth[env_id].reshape(img_height, img_width)
                forward_mask_image = forward_mask[env_id].reshape(img_height, img_width)
                wrist_mask_image = wrist_mask[env_id].reshape(img_height, img_width)
                forward_depth_seg_image = forward_depth_seg[env_id].reshape(img_height, img_width)
                wrist_depth_seg_image = wrist_depth_seg[env_id].reshape(img_height, img_width)
                
                cv2.imshow("Forward Depth Image", forward_depth_image.cpu().numpy())
                cv2.imshow("Wrist Depth Image", wrist_depth_image.cpu().numpy())
                cv2.imshow("Forward Mask Image", forward_mask_image.cpu().numpy())
                cv2.imshow("Wrist Mask Image", wrist_mask_image.cpu().numpy())
                cv2.imshow("Forward Depth Seg Image", forward_depth_seg_image.cpu().numpy())
                cv2.imshow("Wrist Depth Seg Image", wrist_depth_seg_image.cpu().numpy())
                cv2.waitKey(1)
                
                # self._draw_ee_goal_target()
            else:
                self._draw_camera_sensors()
                # self._draw_ee_goal_target()
        
        self.extras["terminate"] = self._terminate_buf.to(self.rl_device)
        return
    
@torch.jit.script
def reindex_all(vec):
    # type: (Tensor) -> Tensor
    return torch.hstack((vec[:, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]], vec[:, 12:]))

@torch.jit.script
def reindex_feet(vec):
    return vec[:, [1, 0, 3, 2]]
