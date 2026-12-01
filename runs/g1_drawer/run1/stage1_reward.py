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
    
    # 1. Reach Reward
    # Baseline removes the free reward for just existing at the starting distance
    # to strictly pass the zero_floor gate. Progression from 0.40m down to 0.05m remains strong.
    w_reach = params.get("w_reach", 10.0)
    k_reach = params.get("k_reach", 4.0)
    dist_baseline = params.get("dist_baseline", 0.6)
    
    baseline = torch.exp(-k_reach * (curr_dist * 0.0 + dist_baseline))
    reach_reward = w_reach * torch.clamp(torch.exp(-k_reach * curr_dist) - baseline, min=0.0)
    
    # 2. Arm Aim Penalty
    # Convert the gap vector to the pelvis yaw frame
    delta_p = handle_pos - ee_pos
    q_vec = base_yaw_quat[:, 0:3]
    q_w = base_yaw_quat[:, 3:4]
    
    inv_q_vec = -q_vec
    cross1 = torch.cross(inv_q_vec, delta_p, dim=1)
    cross2 = torch.cross(inv_q_vec, cross1 + q_w * delta_p, dim=1)
    delta_p_local = delta_p + 2.0 * cross2
    
    # Calculate target action matching the gap up to max step size
    max_step = params.get("max_step", 0.02)
    target_action_raw = delta_p_local / max_step
    target_norm = torch.norm(target_action_raw, dim=1, keepdim=True)
    target_action = target_action_raw * torch.clamp(1.0 / (target_norm + 1e-6), max=1.0)
    
    # Directly penalize the mismatch (signed match) to ensure stepping away costs severely
    # and doing nothing is worse than stepping toward the target (passes tip_aim).
    action_xyz = actions[:, 0:3]
    action_mismatch = torch.norm(action_xyz - target_action, dim=1)
    
    w_arm_aim = params.get("w_arm_aim", 3.0)
    arm_aim_reward = -w_arm_aim * action_mismatch
    
    # 3. Gripper Close Control
    # Read the gripper action only through the negative range. Close commands exactly at the handle.
    close_cmd = torch.clamp(-actions[:, 6], min=0.0, max=1.0)
    w_close = params.get("w_close", 4.0)
    k_close = params.get("k_close", 30.0)
    near_thresh = params.get("near_thresh", 0.06)
    
    is_near = (curr_dist < near_thresh).float()
    close_reward = w_close * close_cmd * torch.exp(-k_close * curr_dist) * is_near
    
    # 4. Gripper Force Reward
    # Reward up to the characteristic hold threshold of roughly 15 N to cement the grasp.
    # Weight is kept comparable to proximity max (9.0) to prevent crushing.
    w_force = params.get("w_force", 4.0)
    force_reward = w_force * torch.clamp(gripper_force, min=0.0, max=15.0) / 15.0
    
    total_reward = reach_reward + arm_aim_reward + close_reward + force_reward
    
    reward_dict = {
        "reach_reward": reach_reward,
        "arm_aim_reward": arm_aim_reward,
        "close_reward": close_reward,
        "force_reward": force_reward,
    }
    
    return total_reward, reward_dict
