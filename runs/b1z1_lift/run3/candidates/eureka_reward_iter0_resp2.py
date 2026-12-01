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
    params: Dict[str, float],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    
    # Reward for the current distance to the object (encourages staying close)
    w_approach = params["w_approach"]
    approach_reward = torch.exp(-params["temp_base_obj_dis"] * base_obj_dis)
    
    # Reward for the historical minimum distance (encourages genuine progress)
    w_progress = 1.0
    progress_reward = torch.exp(-params["temp_min_base_obj_dis"] * min_base_obj_dis)
    
    total_reward = w_approach * approach_reward + w_progress * progress_reward
    
    reward_dict_with_components = {
        "approach_reward": w_approach * approach_reward,
        "progress_reward": w_progress * progress_reward
    }
    
    return total_reward, reward_dict_with_components
