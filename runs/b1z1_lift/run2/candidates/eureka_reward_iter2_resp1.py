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
    
    w_maintain_grasp = params["w_maintain_grasp"]
    w_lift_height = params["w_lift_height"]
    w_lift_success = params["w_lift_success"]
    
    # Inherited skill maintenance: ensure gripper is close to object and closed (action[6] < 0)
    gripper_closed = (actions[:, 6] < 0.0).float()
    maintain_grasp_reward = w_maintain_grasp * torch.exp(-params["temp_curr_dist"] * curr_dist) * gripper_closed
    
    # Gate lift rewards on having a decent grasp to prevent rewarding accidental knock-ups
    is_grasped = (curr_dist < 0.08) & (actions[:, 6] < 0.0)
    is_grasped_float = is_grasped.float()
    
    # Primary objective: lift the object smoothly to the threshold
    lift_progress = torch.clamp(curr_height, min=0.0, max=lifted_success_threshold) / (lifted_success_threshold + 1e-5)
    lift_height_reward = w_lift_height * lift_progress * is_grasped_float
    
    # Success bonus once the threshold is crossed
    lift_success_reward = w_lift_success * (curr_height >= lifted_success_threshold).float() * is_grasped_float
    
    total_reward = maintain_grasp_reward + lift_height_reward + lift_success_reward
    
    reward_dict = {
        "maintain_grasp_reward": maintain_grasp_reward,
        "lift_height_reward": lift_height_reward,
        "lift_success_reward": lift_success_reward
    }
    
    return total_reward, reward_dict
