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
    
    # 1. Target parameters
    target_dist = params.get("target_dist", 1.0)
    
    # 2. Distance Error Calculation (clamps to 0 when the base is within the target reach)
    dist_error = torch.clamp(base_obj_dis - target_dist, min=0.0)
    min_dist_error = torch.clamp(min_base_obj_dis - target_dist, min=0.0)
    
    # 3. Distance penalty
    # Replaced positive inverse-distance rewards with penalties. This avoids the `zero_floor` failure 
    # where the agent gets a free positive reward for doing nothing at the starting state.
    w_dist_penalty = params.get("w_dist_penalty", 0.2)
    dist_penalty = -w_dist_penalty * dist_error
    
    # 4. Minimum distance penalty
    # Acts as a ratchet: encourages the agent to explore closer to the object, penalizing based on the best historical distance.
    w_min_dist_penalty = params.get("w_min_dist_penalty", 0.2)
    min_dist_penalty = -w_min_dist_penalty * min_dist_error
    
    # 5. Success reward 
    # Dense positive reward ONLY active when the agent has successfully reached the target zone.
    # The magnitude is kept large enough to ensure reaching the goal is much better than suiciding to escape the distance penalties.
    is_close = (base_obj_dis <= target_dist).float()
    w_success = params.get("w_success", 2.0)
    success_reward = w_success * is_close
    
    # 6. Stop penalty 
    # Penalizes movement commands (vx and wz) once within reach to encourage stopping.
    cmd_sq = torch.square(commands[:, 0]) + torch.square(commands[:, 2])
    w_stop = params.get("w_stop", 0.5)
    stop_penalty = -w_stop * is_close * cmd_sq
    
    # Total reward composition
    total_reward = dist_penalty + min_dist_penalty + success_reward + stop_penalty
    
    reward_dict = {
        "dist_penalty": dist_penalty,
        "min_dist_penalty": min_dist_penalty,
        "success_reward": success_reward,
        "stop_penalty": stop_penalty
    }
    
    return total_reward, reward_dict
