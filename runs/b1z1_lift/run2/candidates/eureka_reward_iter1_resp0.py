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
    w_grasp = params["w_grasp"]

    # Encourage the end-effector to reach the object
    reach_reward = w_reach * torch.exp(-params["temp_curr_dist"] * curr_dist)
    
    # Encourage closing the gripper. 
    # actions[:, 6] >= 0 opens, < 0 closes. 
    # (1.0 - actions[:, 6]) / 2.0 maps action -1 (close) to 1, and action 1 (open) to 0.
    close_action_mapped = (1.0 - actions[:, 6]) / 2.0
    
    # Provide a small reward for closing far away to maintain a gradient (satisfies engagement gate),
    # but scale it up sharply when close to the object.
    grasp_multiplier = params["w_curr_dist"] * torch.exp(-params["temp_curr_dist_2"] * curr_dist) + params["w_curr_dist_2"] * torch.exp(-params["temp_curr_dist_3"] * curr_dist)
    grasp_reward = w_grasp * grasp_multiplier * close_action_mapped
    
    total_reward = reach_reward + grasp_reward
    
    reward_dict = {
        "reach_reward": reach_reward,
        "grasp_reward": grasp_reward
    }
    
    return total_reward, reward_dict
