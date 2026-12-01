from typing import Tuple, Dict
import math
import torch
from torch import Tensor

@torch.jit.script
def compute_reward_eureka(
    curr_dist: torch.Tensor, closest_dist: torch.Tensor,
    base_obj_dis: torch.Tensor, min_base_obj_dis: torch.Tensor,
    ee_pos: torch.Tensor, ee_orn: torch.Tensor, base_yaw_quat: torch.Tensor,
    bottle_pos: torch.Tensor, robot_base_pos: torch.Tensor, robot_base_vel: torch.Tensor,
    dof_vel: torch.Tensor, actions: torch.Tensor, last_actions: torch.Tensor,
    commands: torch.Tensor, gripper_force: torch.Tensor,
    goal_dist: torch.Tensor,
    carry_height: torch.Tensor, max_carry_height: torch.Tensor,
    bottle_up: torch.Tensor, on_goal: torch.Tensor, placed: torch.Tensor,
    base_object_distance_threshold: float,
    global_step_counter: float,
    params: Dict[str, float],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    
    # Target distance is set slightly below the 0.95m success threshold to ensure completion
    target_dist = 0.90
    dist_error = torch.clamp(base_obj_dis - target_dist, min=0.0)
    
    # Exponential reward for approaching the target distance safely
    w_approach = 1.0
    temp_approach = params["w_approach"]
    approach_reward = w_approach * torch.exp(-temp_approach * dist_error)
    
    total_reward = approach_reward
    reward_dict_with_components = {
        "approach_reward": approach_reward
    }
    
    return total_reward, reward_dict_with_components
