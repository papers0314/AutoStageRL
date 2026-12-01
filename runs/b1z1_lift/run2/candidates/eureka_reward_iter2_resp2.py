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
    
    w_active_grasp = 1.0
    w_grasp_loss = params["w_grasp_loss"]
    w_lift = params["w_lift"]
    w_delta_lift = params["w_delta_lift"]

    # Proximity measure to the object
    grasp_proximity = torch.exp(-params["temp_curr_dist"] * curr_dist)
    
    # 1. Maintain inherited grasp skill
    # Gated positive reward for actively closing the gripper. At rest (zero action), this is 0, passing the zero_floor gate.
    gripper_closing = torch.clamp(-actions[:, 6], 0.0, 1.0)
    active_grasp_reward = w_active_grasp * grasp_proximity * gripper_closing
    
    # Penalty for moving away from the object. This is <= 0 and gracefully prevents skill degradation before lifting starts.
    grasp_loss_penalty = w_grasp_loss * (grasp_proximity - 1.0)
    
    # 2. Lift progress
    # Continuous reward for elevation, conditional on grasp proximity. 0 at rest.
    lift_reward = w_lift * curr_height * grasp_proximity
    
    # Delta progress to strongly encourage upward movement records.
    delta_lift_reward = w_delta_lift * torch.clamp(curr_height - highest_object, min=0.0) * grasp_proximity

    total_reward = active_grasp_reward + grasp_loss_penalty + lift_reward + delta_lift_reward

    reward_dict = {
        "active_grasp_reward": active_grasp_reward,
        "grasp_loss_penalty": grasp_loss_penalty,
        "lift_reward": lift_reward,
        "delta_lift_reward": delta_lift_reward
    }

    return total_reward, reward_dict
