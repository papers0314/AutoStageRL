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
    
    w_grasp = 0.5
    w_lift = params["w_lift"]
    w_hold = params["w_hold"]
    
    # Grasp reward: encourage the gripper action to be negative (closing)
    # actions[:, 6] is bounded in [-1, 1]. A value of -1 indicates fully closing.
    grasp_reward = w_grasp * (0.5 - 0.5 * actions[:, 6])
    
    # Lift reward: continuous reward for increasing the object's height above the table
    # Clamped to avoid penalizing the agent if the object temporarily falls below the table level
    lift_reward = w_lift * torch.clamp(curr_height, min=0.0)
    
    # Hold reward: binary reward for successfully achieving and maintaining the target lift height
    hold_reward = w_hold * lifted_now.float()
    
    total_reward = grasp_reward + lift_reward + hold_reward
    
    reward_dict = {
        "grasp_reward": grasp_reward,
        "lift_reward": lift_reward,
        "hold_reward": hold_reward
    }
    
    return total_reward, reward_dict
