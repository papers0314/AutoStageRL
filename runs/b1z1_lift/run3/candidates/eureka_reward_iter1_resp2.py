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
    w_reach_dist = params["w_reach_dist"]
    reach_dist_reward = -w_reach_dist * curr_dist
    
    w_reach_exp = 1.0
    w_reach_exp_rate = params["w_reach_exp_rate"]
    reach_exp_reward = w_reach_exp * torch.exp(-w_reach_exp_rate * curr_dist)
    
    w_closest_dist = 1.0
    closest_dist_reward = -w_closest_dist * closest_dist
    
    total_reward = reach_dist_reward + reach_exp_reward + closest_dist_reward
    
    reward_dict = {
        "reach_dist_reward": reach_dist_reward,
        "reach_exp_reward": reach_exp_reward,
        "closest_dist_reward": closest_dist_reward,
    }
    
    return total_reward, reward_dict
