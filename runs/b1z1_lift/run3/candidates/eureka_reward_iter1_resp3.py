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
    
    w_reach = params["w_reach"]
    reach_temp = params["w_reach_2"]
    reach_reward = w_reach * torch.exp(-reach_temp * curr_dist)
    
    w_closest = params["w_closest"]
    closest_reward = w_closest * torch.exp(-reach_temp * closest_dist)
    
    w_dist_penalty = params["w_dist_penalty"]
    dist_penalty = -w_dist_penalty * curr_dist
    
    total_reward = reach_reward + closest_reward + dist_penalty
    
    reward_dict_with_components = {
        "reach_reward": reach_reward,
        "closest_reward": closest_reward,
        "dist_penalty": dist_penalty
    }
    
    return total_reward, reward_dict_with_components
