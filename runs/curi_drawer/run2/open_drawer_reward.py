from typing import Tuple, Dict
import math
import torch
from torch import Tensor

@torch.jit.script
def compute_reward_eureka(
    curr_dist: torch.Tensor, closest_dist: torch.Tensor,
    base_obj_dis: torch.Tensor, min_base_obj_dis: torch.Tensor,
    ee_pos: torch.Tensor, ee_orn: torch.Tensor, base_yaw_quat: torch.Tensor,
    handle_pos: torch.Tensor, robot_base_pos: torch.Tensor, robot_base_vel: torch.Tensor,
    dof_vel: torch.Tensor, actions: torch.Tensor, last_actions: torch.Tensor,
    commands: torch.Tensor, gripper_force: torch.Tensor,
    drawer_open: torch.Tensor, max_drawer_open: torch.Tensor, drawer_vel: torch.Tensor,
    drawer_opened: torch.Tensor, jaw_axis_up: torch.Tensor,
    open_success_threshold: float, base_object_distance_threshold: float,
    global_step_counter: float,
    params: Dict[str, float],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    
    # Maintenance conditions based on documented requirements
    is_close = (curr_dist < 0.04).float()
    is_closing = (actions[:, 6] < 0.0).float()
    has_force = (gripper_force > 1.0).float()
    
    # Maintain reach: Keep gripper pad close to the handle grasp point.
    # Gated by is_closing to ensure zero reward at the trivial rest state.
    w_reach = params["w_reach"]
    reach_reward = w_reach * torch.exp(-params["temp_curr_dist"] * curr_dist) * is_closing
    
    # Maintain grasp: Requires being close, applying closing action, and exerting holding force.
    w_grasp = params["w_grasp"]
    grasp_reward = w_grasp * is_close * is_closing * has_force
    
    # Drawer opening progress: Linear reward directly proportional to the pull distance.
    # High coefficient ensures a steep, strictly positive gradient from the very first step.
    w_open = params["w_open"]
    open_reward = w_open * drawer_open
    
    # Success bonus: Awarded only when success criteria (distance + held) are fully met.
    w_success = params["w_success"]
    success_reward = w_success * drawer_opened
    
    total_reward = reach_reward + grasp_reward + open_reward + success_reward
    
    reward_dict = {
        "reach_reward": reach_reward,
        "grasp_reward": grasp_reward,
        "open_reward": open_reward,
        "success_reward": success_reward
    }
    
    return total_reward, reward_dict
