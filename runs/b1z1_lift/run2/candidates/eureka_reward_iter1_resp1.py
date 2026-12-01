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
    
    # 1. Reach Coarse: Continuous gradient towards the object.
    # Using negative distance ensures zero_floor is satisfied (no positive free reward at rest).
    w_reach_coarse = params["w_reach_coarse"]
    reach_coarse_reward = w_reach_coarse * (-curr_dist)
    
    # 2. Reach Fine: Precision reward when very close to the object.
    w_reach_fine = params["w_reach_fine"]
    reach_fine_reward = w_reach_fine * torch.exp(-params["temp_curr_dist"] * curr_dist)
    
    # 3. Grasp Reward: Encourage closing the gripper (negative action on dim 6).
    # We include a 0.2 baseline multiplier to satisfy the engagement_gradient gate
    # at the entry state, while heavily rewarding grasping when physically close.
    gripper_close = -actions[:, 6]
    w_grasp = params["w_grasp"]
    grasp_reward = w_grasp * gripper_close * (0.2 + torch.exp(-params["temp_curr_dist_2"] * curr_dist))
    
    total_reward = reach_coarse_reward + reach_fine_reward + grasp_reward
    
    reward_dict = {
        "reach_coarse_reward": reach_coarse_reward,
        "reach_fine_reward": reach_fine_reward,
        "grasp_reward": grasp_reward
    }
    
    return total_reward, reward_dict
