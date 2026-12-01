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
    finger_force: torch.Tensor,
    params: Dict[str, float],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    
    # Target distance to trigger the automatic squat
    target_dis = params.get("target_dis", 0.34)
    approach_temp = params.get("approach_temp", 1.0)
    approach_weight = params.get("approach_weight", 1.0)
    
    # Calculate how far the robot is from the target distance boundary
    # We clamp the error to 0.0 so that any distance under 0.34 gives the max reward
    dist_error = torch.clamp(base_obj_dis - target_dis, min=0.0)
    
    # Dense exponential reward to encourage the robot to close the distance
    # Starts paying off instantly and increases smoothly as error approaches 0
    approach_reward = torch.exp(-dist_error / approach_temp) * approach_weight
    
    total_reward = approach_reward
    reward_dict = {
        "approach_reward": approach_reward
    }
    
    return total_reward, reward_dict
