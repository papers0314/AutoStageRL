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
    
    w_height_lin = params["w_height_lin"]
    w_grasp = params["w_grasp"]
    w_lifted = params["w_lifted"]
    
    # Ensure we only reward positive heights above the table surface.
    clamped_height = torch.clamp(curr_height, min=0.0)
    
    # Linear reward for continuous progress towards success height.
    # Using a purely linear term avoids massive rewards for tiny physics noise at rest (zero_floor constraint)
    # while ensuring no dead zones from the very first step of improvement.
    reward_height_lin = clamped_height
    
    # Reward for maintaining a closed gripper once the object begins to lift to prevent dropping.
    # Gripper action < 0 means closing. Gated by height to ensure no free reward at rest.
    reward_grasp = torch.where((actions[:, 6] < 0.0) & (clamped_height > 0.01), 1.0, 0.0)
    
    # Strong reward for achieving and maintaining the success state.
    reward_lifted = lifted_now.float()
    
    total_reward = (w_height_lin * reward_height_lin + 
                    w_grasp * reward_grasp + 
                    w_lifted * reward_lifted)
    
    reward_dict = {
        "reward_height_lin": reward_height_lin,
        "reward_grasp": reward_grasp,
        "reward_lifted": reward_lifted
    }
    
    return total_reward, reward_dict
