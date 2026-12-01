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
    
    # We strictly use only base_obj_dis as requested for the approach stage.
    target_dist = params.get("target_dist", 0.45)
    
    # Clamp distance to prevent the agent from being incentivized to crash into the cabinet.
    clamped_dist = torch.clamp(base_obj_dis, min=target_dist)
    dist_error = clamped_dist - target_dist
    
    # 1. Approach Penalty (Linear)
    # Provides a strong and constant gradient everywhere, satisfying the progress gradient gate.
    # By making the long-range reward negative, it also perfectly satisfies zero floor 
    # (preventing free positive reward at the resting do-nothing state).
    w_penalty = params.get("w_penalty", 3.0)
    approach_penalty = -w_penalty * dist_error
    
    # 2. Precision Reward (Exponential)
    # Provides a sharply increasing positive gradient as the agent nears the target,
    # smoothly guiding it into the exact target distance.
    w_approach = params.get("w_approach", 1.0)
    temp_approach = params.get("temp_approach", 3.0)
    approach_reward = w_approach * torch.exp(-temp_approach * dist_error)
    
    # 3. Maintenance Reward (Step function)
    # A large discontinuous bonus for successfully reaching and maintaining the target distance.
    w_maintain = params.get("w_maintain", 2.0)
    at_target = (base_obj_dis <= target_dist).float()
    maintain_reward = w_maintain * at_target
    
    total_reward = approach_penalty + approach_reward + maintain_reward
    
    reward_dict = {
        "approach_penalty": approach_penalty,
        "approach_reward": approach_reward,
        "maintain_reward": maintain_reward
    }
    
    return total_reward, reward_dict
