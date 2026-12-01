from typing import Tuple, Dict
import math
import torch
from torch import Tensor

@torch.jit.script
def compute_reward_eureka(
    curr_dist: torch.Tensor, closest_dist: torch.Tensor,
    base_obj_dis: torch.Tensor, min_base_obj_dis: torch.Tensor,
    ee_pos: torch.Tensor, ee_orn: torch.Tensor, base_yaw_quat: torch.Tensor,
    bottle_pos: torch.Tensor, robot_base_pos: torch.Tensor, robot_base_vel: torch.Tensor,
    dof_vel: torch.Tensor, actions: torch.Tensor, last_actions: torch.Tensor,
    commands: torch.Tensor, gripper_force: torch.Tensor,
    goal_dist: torch.Tensor,
    carry_height: torch.Tensor, max_carry_height: torch.Tensor,
    bottle_up: torch.Tensor, on_goal: torch.Tensor, placed: torch.Tensor,
    base_object_distance_threshold: float,
    global_step_counter: float,
    params: Dict[str, float],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    
    # We aim to arrive at base_obj_dis < 0.40m. 
    # Target distance set slightly below that threshold.
    target_d = params.get("target_d", 0.38)
    
    # ----------------------------------------------------------------------
    # 1. Progress Gradient (Linear Distance Penalty)
    # Using a linear penalty ensures every step of progress pays immediately
    # from the very beginning, avoiding flat regions (fixes Gate 1).
    # Since it's a negative reward far away, do-nothing states earn no free 
    # positive reward (fixes Gate 2).
    # ----------------------------------------------------------------------
    dist_error = torch.clamp(base_obj_dis - target_d, min=0.0)
    w_dist_lin = params.get("w_dist_lin", 1.5)
    reward_dist_lin = -w_dist_lin * dist_error
    
    # A ratchet on minimum distance to discourage backtracking
    min_dist_error = torch.clamp(min_base_obj_dis - target_d, min=0.0)
    w_min_dist_lin = params.get("w_min_dist_lin", 1.5)
    reward_min_dist_lin = -w_min_dist_lin * min_dist_error

    # ----------------------------------------------------------------------
    # 2. Precision and Maintenance
    # Exponential term provides high precision when near the goal.
    # ----------------------------------------------------------------------
    w_close = params.get("w_close", 2.0)
    temp_close = params.get("temp_close", 5.0)
    reward_close = w_close * torch.exp(-temp_close * dist_error)
    
    # ----------------------------------------------------------------------
    # 3. Stopping Reward
    # The robot must stop in a stable position near the bottle.
    # We gate this strictly on being near the bottle.
    # ----------------------------------------------------------------------
    near_thresh = params.get("near_thresh", 0.45)
    near_bottle = (base_obj_dis < near_thresh).float()
    
    # Penalize 2D velocity when near target to encourage stopping
    vel_norm = torch.norm(robot_base_vel[:, :2], dim=-1)
    stop_sigma = params.get("stop_sigma", 3.0)
    w_stop = params.get("w_stop", 1.5)
    
    reward_stop = w_stop * near_bottle * torch.exp(-stop_sigma * vel_norm)
    
    # ----------------------------------------------------------------------
    # Combine Components
    # ----------------------------------------------------------------------
    total_reward = reward_dist_lin + reward_min_dist_lin + reward_close + reward_stop
    
    reward_dict = {
        "reward_dist_lin": reward_dist_lin,
        "reward_min_dist_lin": reward_min_dist_lin,
        "reward_close": reward_close,
        "reward_stop": reward_stop,
    }
    
    return total_reward, reward_dict
