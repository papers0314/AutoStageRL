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
    
    # Gated inherited behavior to avoid zero-floor penalty
    # Only reward grasping when the agent is actively closing the gripper
    is_gripping = (actions[:, 6] < 0.0).float()
    grasp_maintenance_reward = is_gripping * torch.exp(-params["temp_curr_dist"] * curr_dist)
    w_grasp = params["w_grasp"]
    
    # Object elevation rewards
    # Using continuous curr_height provides a direct gradient to lift the object
    lift_height_reward = curr_height
    w_lift = params["w_lift"]
    
    # Delta-progress style via highest_object banks max progress made
    highest_lift_reward = highest_object
    w_highest = params["w_highest"]
    
    total_reward = (w_grasp * grasp_maintenance_reward + 
                    w_lift * lift_height_reward + 
                    w_highest * highest_lift_reward)
    
    reward_dict = {
        "grasp_maintenance_reward": grasp_maintenance_reward,
        "lift_height_reward": lift_height_reward,
        "highest_lift_reward": highest_lift_reward
    }
    
    return total_reward, reward_dict
