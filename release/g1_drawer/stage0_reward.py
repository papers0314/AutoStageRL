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
    
    # Target horizontal distance from pelvis to handle to count as arrived
    target_dist = 0.48
    
    # Distance error (clamped to 0 if the robot is already at or closer than the target)
    dist_error = torch.clamp(base_obj_dis - target_dist, min=0.0)
    
    # 1. Exponential approach reward: Heavily rewards getting precisely to the target distance
    w_approach_exp = 2.0
    approach_temp = 3.0
    approach_exp_reward = w_approach_exp * torch.exp(-approach_temp * dist_error)
    
    # 2. Linear approach penalty: Provides a steady, non-vanishing gradient to move forward when far away
    w_approach_lin = -1.0
    approach_lin_reward = w_approach_lin * dist_error
    
    # 3. Forward walk command reward: Encourages the policy to output forward walk actions 
    # (action index 7) as long as it's outside the auto-squat threshold (0.56m).
    w_walk = 0.5
    is_far = (base_obj_dis > 0.56).float()
    walk_forward_reward = w_walk * torch.clamp(actions[:, 7], min=0.0) * is_far
    
    # Sum up all reward components
    total_reward = approach_exp_reward + approach_lin_reward + walk_forward_reward
    
    # Dictionary for tracking individual components
    reward_dict = {
        "approach_exp_reward": approach_exp_reward,
        "approach_lin_reward": approach_lin_reward,
        "walk_forward_reward": walk_forward_reward
    }
    
    return total_reward, reward_dict
