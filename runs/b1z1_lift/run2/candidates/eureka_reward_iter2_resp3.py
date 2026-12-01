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
    # Maintain grasp (inherited skill)
    dist_reward = torch.exp(-params["temp_curr_dist"] * curr_dist)
    gripper_closed = (actions[:, 6] < 0.0).float()
    w_maintain_grasp = params["w_maintain_grasp"]
    grasp_maintain_reward = w_maintain_grasp * dist_reward * gripper_closed
    
    # Lift object (new skill)
    clamped_height = torch.clamp(curr_height, min=0.0)
    clamped_highest = torch.clamp(highest_object, min=0.0)
    
    # Gate lift reward by proximity to ensure lifting is done via the gripper
    w_lift = params["w_lift"]
    lift_reward = w_lift * clamped_height * dist_reward
    
    w_highest = params["w_highest"]
    highest_lift_reward = w_highest * clamped_highest * dist_reward
    
    total_reward = grasp_maintain_reward + lift_reward + highest_lift_reward
    
    reward_dict = {
        "grasp_maintain_reward": grasp_maintain_reward,
        "lift_reward": lift_reward,
        "highest_lift_reward": highest_lift_reward
    }
    
    return total_reward, reward_dict
