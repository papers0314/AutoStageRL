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
    
    # Target standing distance
    target_dist = params.get("target_dist", 0.45)
    
    # Calculate distance error (clamped to 0 when we reach or go below target distance)
    # The success condition is being < 0.45, so we don't penalize for getting closer.
    dist_error = torch.clamp(base_obj_dis - target_dist, min=0.0)
    
    # 1. Linear Progress Reward
    # Provides a continuous, non-vanishing gradient from any starting distance,
    # ensuring every step of progress pays immediately.
    w_lin = params.get("w_lin", 1.0)
    linear_reward = -w_lin * dist_error
    
    # 2. Exponential Closeness Reward
    # Provides a sharp positive reinforcement peak when the robot arrives at the target distance.
    w_exp = params.get("w_exp", 2.0)
    temp = params.get("temp", 3.0)
    exp_reward = w_exp * torch.exp(-temp * dist_error)
    
    # Total reward
    total_reward = linear_reward + exp_reward
    
    reward_dict = {
        "linear_progress_reward": linear_reward,
        "exp_close_reward": exp_reward
    }
    
    return total_reward, reward_dict
