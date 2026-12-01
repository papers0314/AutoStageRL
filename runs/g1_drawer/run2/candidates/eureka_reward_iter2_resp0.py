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
    
    # ---------------- Parameters ----------------
    w_dist = params.get("w_dist", 20.0)
    w_force = params.get("w_force", 5.0)
    w_action_grasp = params.get("w_action_grasp", 2.0)
    
    w_drawer_pos = params.get("w_drawer_pos", 100.0)
    w_drawer_vel = params.get("w_drawer_vel", 20.0)
    w_drawer_opened = params.get("w_drawer_opened", 200.0)
    
    dist_threshold = params.get("dist_threshold", 0.04)
    force_target = params.get("force_target", 15.0)

    # ---------------- 1. Grasp Maintenance (Inherited Skill) ----------------
    # Linear penalty ensures constant gradient pushing towards a perfect grasp without dead zones.
    reward_dist = -w_dist * curr_dist
    
    is_close = (curr_dist < dist_threshold).float()
    
    # Positive rewards for firm grasp and active closing action command (< 0 closes)
    reward_force = w_force * (gripper_force / force_target).clamp(0.0, 1.0) * is_close
    reward_action_grasp = w_action_grasp * (-actions[:, 6]).clamp(min=0.0) * is_close
    
    # Unconditional offset to prevent positive maintenance rewards from yielding a free >0 reward at rest (Fixes Gate 2).
    # By subtracting the maximum possible static reward, the net maintenance reward maxes out at 0.
    # If the robot drops the handle, this offset actively penalizes it.
    reward_offset = -(w_force + w_action_grasp) * torch.ones_like(curr_dist)

    # ---------------- 2. Open Drawer (New Objective) ----------------
    # Linear progress reward for opening the drawer (Fixes Gate 1: progress gradient).
    # Ungated so that every step of positional progress pays immediately.
    reward_drawer_pos = w_drawer_pos * drawer_open
    
    # Delta-progress for opening velocity.
    # Gated by grasping proximity to ensure the drawer is pulled, not bumped.
    reward_drawer_vel = w_drawer_vel * drawer_vel.clamp(min=0.0) * is_close
    
    # Final goal achievement (drawer_opened inherently requires open >= 0.1m AND held with > 1 N)
    reward_drawer_opened = w_drawer_opened * drawer_opened

    # ---------------- Summation ----------------
    total_reward = (
        reward_dist + 
        reward_force + 
        reward_action_grasp + 
        reward_offset + 
        reward_drawer_pos + 
        reward_drawer_vel + 
        reward_drawer_opened
    )

    reward_dict = {
        "reward_dist": reward_dist,
        "reward_force": reward_force,
        "reward_action_grasp": reward_action_grasp,
        "reward_offset": reward_offset,
        "reward_drawer_pos": reward_drawer_pos,
        "reward_drawer_vel": reward_drawer_vel,
        "reward_drawer_opened": reward_drawer_opened
    }

    return total_reward, reward_dict
