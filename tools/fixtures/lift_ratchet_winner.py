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
    
    # Reward for lifting the object higher (main progress signal)
    w_height = params["w_height"]
    height_reward = torch.clamp(curr_height, min=0.0) * w_height
    
    # Penalty for dropping the object below its historically achieved maximum height
    w_drop = params["w_drop"]
    drop_penalty = torch.clamp(highest_object - curr_height, min=0.0) * -w_drop
    
    # Bonus for holding the object at or above the success threshold
    w_lifted = params["w_lifted"]
    lifted_bonus = lifted_now.float() * w_lifted
    
    total_reward = height_reward + drop_penalty + lifted_bonus
    
    reward_dict_with_components = {
        "height_reward": height_reward,
        "drop_penalty": drop_penalty,
        "lifted_bonus": lifted_bonus
    }
    
    return total_reward, reward_dict_with_components
