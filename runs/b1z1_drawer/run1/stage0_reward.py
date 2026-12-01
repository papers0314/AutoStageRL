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
    
    # 1. Base Approach
    # We use a linear penalty to provide a dense gradient from the very first step, ensuring progress_gradient is met.
    # The error is clamped to 0 once the base is close enough (e.g., 0.6m).
    target_base_dist = params.get("target_base_dist", 0.6)
    base_dist_err = torch.clamp(base_obj_dis - target_base_dist, min=0.0)
    
    base_linear_weight = params.get("base_linear_weight", 1.0)
    base_linear_reward = -base_linear_weight * base_dist_err
    
    # We keep the exponential term for strong precision near the target
    base_exp_weight = params.get("base_exp_weight", 0.5)
    base_exp_scale = params.get("base_exp_scale", 15.0)
    base_exp_reward = base_exp_weight * torch.exp(-base_exp_scale * base_dist_err)
    
    # 2. Reaching
    # Absolute linear penalty on curr_dist guarantees a non-flat gradient at initial ranges (progress_gradient).
    # Since it is negative, it avoids rewarding a do-nothing state at the start (resolves zero_floor).
    reach_linear_weight = params.get("reach_linear_weight", 2.0)
    reach_linear_reward = -reach_linear_weight * curr_dist
    
    # Exponential reaching reward provides an accelerating pull as the gripper gets extremely close to the handle.
    reach_exp_weight = params.get("reach_exp_weight", 3.0)
    reach_exp_scale = params.get("reach_exp_scale", 15.0)
    reach_exp_reward = reach_exp_weight * torch.exp(-reach_exp_scale * curr_dist)
    
    # 3. Jaw Orientation
    # Gated by curr_dist to prevent trivial free rewards at a distance; only pays when near the handle.
    jaw_gate_scale = params.get("jaw_gate_scale", 15.0)
    jaw_gate = torch.exp(-jaw_gate_scale * curr_dist)
    jaw_up_weight = params.get("jaw_up_weight", 1.0)
    jaw_up_reward = jaw_up_weight * jaw_axis_up * jaw_gate
    
    # Compute total reward
    total_reward = base_linear_reward + base_exp_reward + reach_linear_reward + reach_exp_reward + jaw_up_reward
    
    # Populate the reward dictionary
    reward_dict = {
        "base_linear_reward": base_linear_reward,
        "base_exp_reward": base_exp_reward,
        "reach_linear_reward": reach_linear_reward,
        "reach_exp_reward": reach_exp_reward,
        "jaw_up_reward": jaw_up_reward
    }
    
    return total_reward, reward_dict
