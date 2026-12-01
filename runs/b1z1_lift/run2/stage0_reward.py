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
    # We want to encourage the base to move towards the object until the distance is within 0.65m.
    target_dist = 0.65
    
    # Calculate distance error, clipping to 0 once within the target threshold
    dist_error = torch.clamp(base_obj_dis - target_dist, min=0.0)
    
    # Exponential reward for proximity (very effective near the target)
    w_approach_exp = 1.0
    approach_exp = w_approach_exp * torch.exp(-params["temp_dist_error"] * dist_error)
    
    # Linear penalty to guarantee a constant progress gradient far from the target
    w_approach_lin = 1.0
    approach_lin = -w_approach_lin * dist_error
    
    total_reward = approach_exp + approach_lin
    reward_dict_with_components = {
        "approach_exp": approach_exp,
        "approach_lin": approach_lin
    }
    
    return total_reward, reward_dict_with_components
