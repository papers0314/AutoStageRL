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
    
    w_gripper = params["w_gripper"]
    # Reward for negative gripper action (closing the gripper)
    gripper_reward = w_gripper * torch.clamp(-actions[:, 6], min=0.0)
    
    w_height = params["w_height"]
    height_reward = w_height * torch.clamp(curr_height, min=0.0)
    
    w_highest = params["w_highest"]
    highest_reward = w_highest * torch.clamp(highest_object, min=0.0)
    
    w_success = params["w_success"]
    success_reward = w_success * lifted_now.float()
    
    total_reward = gripper_reward + height_reward + highest_reward + success_reward
    
    reward_dict_with_components = {
        "gripper_reward": gripper_reward,
        "height_reward": height_reward,
        "highest_reward": highest_reward,
        "success_reward": success_reward
    }
    
    return total_reward, reward_dict_with_components
