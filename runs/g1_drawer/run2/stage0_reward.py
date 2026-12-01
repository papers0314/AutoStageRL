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
    
    # The stage requires arriving at base_obj_dis < 0.48. 
    # We use 0.47 as the target for a slight safety margin.
    target_dist = params.get("approach_target_dist", 0.47)
    
    # Calculate the distance error. It clamps to 0 once the robot is within reaching distance, 
    # preventing it from overshooting and crashing into the cabinet just to maximize reward.
    dist_error = torch.clamp(base_obj_dis - target_dist, min=0.0)
    
    # 1. Dense asymptotic reward: 
    # Provides a smooth, increasingly strong signal as the robot nears the target distance.
    w_dense = params.get("approach_w_dense", 2.0)
    scale = params.get("approach_scale", 2.0)
    dense_reward = w_dense / (1.0 + scale * dist_error)
    
    # 2. Linear distance penalty:
    # Provides a constant, non-vanishing gradient to guarantee no dead zones from the 
    # starting state (up to 3.5m away), prompting genuine progress from the very first step.
    w_linear = params.get("approach_w_linear", 0.5)
    linear_reward = -w_linear * dist_error
    
    # Accumulate total reward directly tied to solving this specific stage
    total_reward = dense_reward + linear_reward
    
    reward_dict = {
        "approach_dense_reward": dense_reward,
        "approach_linear_reward": linear_reward,
    }
    
    return total_reward, reward_dict
