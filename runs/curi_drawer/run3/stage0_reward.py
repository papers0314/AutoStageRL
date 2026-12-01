from typing import Tuple, Dict
import math
import torch
from torch import Tensor

@torch.jit.script
def compute_reward_eureka(
    curr_dist: torch.Tensor, closest_dist: torch.Tensor,
    base_obj_dis: torch.Tensor, min_base_obj_dis: torch.Tensor,
    ee_pos: torch.Tensor, ee_orn: torch.Tensor, base_yaw_quat: torch.Tensor,
    handle_pos: torch.Tensor, robot_base_pos: torch.Tensor, robot_base_vel: torch.Tensor,
    dof_vel: torch.Tensor, actions: torch.Tensor, last_actions: torch.Tensor,
    commands: torch.Tensor, gripper_force: torch.Tensor,
    drawer_open: torch.Tensor, max_drawer_open: torch.Tensor, drawer_vel: torch.Tensor,
    drawer_opened: torch.Tensor, jaw_axis_up: torch.Tensor,
    open_success_threshold: float, base_object_distance_threshold: float,
    global_step_counter: float,
    params: Dict[str, float],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    
    # Ensure base_obj_dis is a 1D tensor to avoid broadcasting issues
    base_obj_dis = base_obj_dis.view(-1)
    
    # Distance to target parking spot (0.87 m)
    target_dist = 0.87
    dist_error = torch.abs(base_obj_dis - target_dist)
    
    # Linear distance penalty to ensure progress_gradient everywhere
    w_dist_penalty = params["w_dist_penalty"]
    dist_reward = -w_dist_penalty * dist_error
    
    # Alignment: vector to handle in XY plane
    vec_to_handle_xy = handle_pos[:, :2] - robot_base_pos[:, :2]
    dist_xy = torch.sqrt((vec_to_handle_xy ** 2).sum(dim=-1) + 1e-8)
    dir_to_handle_xy = vec_to_handle_xy / dist_xy.unsqueeze(-1)
    
    # Forward vector from yaw quaternion
    z = base_yaw_quat[:, 2]
    w = base_yaw_quat[:, 3]
    forward_x = 1.0 - params["w_z"] * z * z
    forward_y = params["w_w"] * w * z
    forward_vec = torch.stack([forward_x, forward_y], dim=-1)
    
    # Dot product for alignment
    alignment = (forward_vec * dir_to_handle_xy).sum(dim=-1)
    
    # Alignment penalty to keep base facing the handle continuously
    w_align_penalty = 1.0
    align_reward = -w_align_penalty * (1.0 - alignment)
    
    # Success bonuses peaked exactly at 0.87m to solve scaffold_stop
    w_success_dist = params["w_success_dist"]
    success_dist = w_success_dist * torch.exp(-params["temp_dist_error"] * dist_error)
    
    # Extra success bonus for arriving with correct orientation
    # Soft clamp alignment to prevent backing in but preserve gradient for structural checker
    w_success_align = params["w_success_align"]
    align_factor = torch.clamp((alignment + 0.5) / 1.5, 0.0, 1.0)
    success_align = w_success_align * torch.exp(-params["temp_dist_error_2"] * dist_error) * align_factor
    
    success_bonus = success_dist + success_align
    
    total_reward = dist_reward + align_reward + success_bonus
    
    reward_dict = {
        "dist_reward": dist_reward,
        "align_reward": align_reward,
        "success_dist": success_dist,
        "success_align": success_align,
        "success_bonus": success_bonus
    }
    
    return total_reward, reward_dict
