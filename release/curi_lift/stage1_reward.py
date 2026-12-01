from typing import Tuple, Dict
import math
import torch
from torch import Tensor

@torch.jit.script
def compute_reward_eureka(
    curr_dist: torch.Tensor, curr_height: torch.Tensor, base_obj_dis: torch.Tensor,
    lifted_object: torch.Tensor, lifted_now: torch.Tensor, highest_object: torch.Tensor,
    ee_pos: torch.Tensor, ee_orn: torch.Tensor, base_yaw_quat: torch.Tensor,
    cube_pos: torch.Tensor, robot_base_pos: torch.Tensor, robot_base_vel: torch.Tensor,
    dof_vel: torch.Tensor, actions: torch.Tensor, last_actions: torch.Tensor,
    commands: torch.Tensor, table_heights: torch.Tensor,
    lifted_success_threshold: float, lifted_init_threshold: float,
    base_object_distance_threshold: float, global_step_counter: float,
    ee_forward_dot_cube: torch.Tensor, ee_palm_dot_down: torch.Tensor,
    cube_z_vel: torch.Tensor,
    closest_dist: torch.Tensor, min_base_obj_dis: torch.Tensor,
    finger_force: torch.Tensor,
    params: Dict[str, float],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

    # Distance Constants
    k_dist = params.get("k_dist", 5.0)
    w_dist = params.get("w_dist", 10.0)
    dist_offset = params.get("dist_offset", 0.01)

    # Arm Aim Constants
    w_aim = params.get("w_aim", 2.0)
    action_step_size = params.get("action_step_size", 0.02)

    # Grasp Close Constants
    w_close = params.get("w_close", 10.0)
    close_margin = params.get("close_margin", 0.035)
    close_range = params.get("close_range", 0.015)

    # Posture/Force Constants
    w_palm = params.get("w_palm", 2.0)
    w_force = params.get("w_force", 10.0)
    force_norm = params.get("force_norm", 40.0)

    # 1. Distance Reward (Progress to object)
    dist_reward = w_dist * torch.clamp_min(torch.exp(-k_dist * curr_dist) - dist_offset, 0.0)

    # 2. Aim Reward (Arm step matching)
    # Convert global gap to base yaw frame using inverse of base_yaw_quat
    # Inverse of a yaw-only quaternion (0, 0, sin, cos) is (0, 0, -sin, cos)
    target_vec = cube_pos - ee_pos
    q_w = base_yaw_quat[:, 3:4]
    q_vec = -base_yaw_quat[:, 0:3] 
    
    # Fast Hamilton product to rotate target_vec by inverse yaw quaternion
    a = target_vec * (2.0 * q_w ** 2 - 1.0)
    b = torch.cross(q_vec, target_vec, dim=-1) * q_w * 2.0
    c = q_vec * torch.sum(q_vec * target_vec, dim=-1, keepdim=True) * 2.0
    target_vec_local = a + b + c
    
    # Calculate optimal action scaled to 0.02m step size, clamped to valid bounds [-1, 1]
    target_action = torch.clamp(target_vec_local / action_step_size, -1.0, 1.0)
    
    # Safe norms to prevent NaN gradients (1e-8)
    target_norm = torch.sqrt(torch.sum(target_action**2, dim=-1) + 1e-8)
    diff_norm = torch.sqrt(torch.sum((actions[:, 0:3] - target_action)**2, dim=-1) + 1e-8)
    
    # Formulate strictly as a symmetric shaping reward: exactly 0.0 if agent does nothing (action=0)
    # Mask it out entirely if gripper is commanded closed (prevents fighting future lift translation)
    gripper_open = (actions[:, 6] >= 0.0).float()
    aim_reward = w_aim * gripper_open * (target_norm - diff_norm)

    # 3. Grasp/Close Reward
    # A clamped slope that stays 0 outside ~0.035m to prevent premature shutting,
    # reaching maximum when safely wrapping the cube.
    close_action = (actions[:, 6] < 0.0).float()
    close_ready = torch.clamp((close_margin - curr_dist) / close_range, 0.0, 1.0)
    close_reward = w_close * close_action * close_ready

    # 4. Palm Down Penalty
    # Zero when perfectly pointed down, scales linearly with angular error
    palm_reward = w_palm * (ee_palm_dot_down - 1.0)

    # 5. Force Reward
    # Reward legitimate holding pressure on the cube between the pads
    force_reward = w_force * torch.clamp(finger_force / force_norm, 0.0, 1.0)

    # Compose total
    total_reward = dist_reward + aim_reward + close_reward + palm_reward + force_reward

    reward_dict = {
        "dist_reward": dist_reward,
        "aim_reward": aim_reward,
        "close_reward": close_reward,
        "palm_reward": palm_reward,
        "force_reward": force_reward
    }

    return total_reward, reward_dict
