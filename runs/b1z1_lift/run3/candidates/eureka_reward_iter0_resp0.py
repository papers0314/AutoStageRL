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
    
    # Linear shaping with strong weight to ensure sufficient non-vanishing gradient from start
    w_approach_lin = params["w_approach_lin"]
    approach_lin_reward = -w_approach_lin * base_obj_dis

    # Exponential shaping for precision near the goal
    w_approach_exp = params["w_approach_exp"]
    approach_exp_reward = w_approach_exp * torch.exp(-params["temp_base_obj_dis"] * base_obj_dis)
    
    # Reward for achieving the stage success criterion
    w_success = params["w_success"]
    success_reward = w_success * (min_base_obj_dis <= 0.65).float()
    
    total_reward = approach_lin_reward + approach_exp_reward + success_reward
    
    reward_dict_with_components = {
        "approach_lin_reward": approach_lin_reward,
        "approach_exp_reward": approach_exp_reward,
        "success_reward": success_reward
    }
    
    return total_reward, reward_dict_with_components
