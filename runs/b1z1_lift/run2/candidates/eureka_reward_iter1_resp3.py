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
    
    # Linear reaching penalty to continuously encourage moving towards the object
    reach_lin_reward = -curr_dist
    
    # Exponential reaching reward for fine-tuning proximity
    reach_exp_reward = torch.exp(-params["temp_curr_dist"] * curr_dist)
    
    # Grasping reward: encourage closing the gripper (actions[:, 6] < 0)
    # We use a slower decay (-2.0) and a larger weight to ensure a significant gradient 
    # at the entry state (~0.65m), satisfying engagement checks, while prioritizing 
    # grasping when near the object. (1.0 - action) maps closing (-1) to 2.0 and open (1) to 0.0.
    grasp_reward = (1.0 - actions[:, 6]) * torch.exp(-params["temp_curr_dist_2"] * curr_dist)
    
    w_reach_lin = params["w_reach_lin"]
    w_reach_exp = params["w_reach_exp"]
    w_grasp = params["w_grasp"]
    
    total_reward = (w_reach_lin * reach_lin_reward + 
                    w_reach_exp * reach_exp_reward + 
                    w_grasp * grasp_reward)
    
    reward_dict = {
        "reach_lin_reward": w_reach_lin * reach_lin_reward,
        "reach_exp_reward": w_reach_exp * reach_exp_reward,
        "grasp_reward": w_grasp * grasp_reward
    }
    
    return total_reward, reward_dict
