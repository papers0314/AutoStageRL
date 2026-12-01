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
    
    # The objective is for the robot to walk forward until the pelvis is within 
    # reaching distance of the handle (base_obj_dis < 0.48).
    target_dist = params.get("target_dist", 0.48)
    
    # Calculate distance error, strictly clamped at 0 once the target is reached
    # This prevents penalizing the agent once it successfully enters the 0.48m threshold.
    dist_error = torch.clamp(base_obj_dis - target_dist, min=0.0)
    
    # Linear penalty provides a constant gradient from the very first step of improvement,
    # ensuring progress is rewarded at large entry distances.
    linear_weight = params.get("linear_approach_weight", 1.0)
    linear_reward = -linear_weight * dist_error
    
    # Exponential reward provides precise shaping and a smooth peak near the goal
    exp_weight = params.get("exp_approach_weight", 1.0)
    temperature = params.get("approach_temperature", 3.0)
    exp_reward = exp_weight * torch.exp(-temperature * dist_error)
    
    approach_reward = linear_reward + exp_reward
    total_reward = approach_reward
    
    reward_dict = {
        "approach_reward": approach_reward,
        "approach_linear": linear_reward,
        "approach_exp": exp_reward
    }
    
    return total_reward, reward_dict
