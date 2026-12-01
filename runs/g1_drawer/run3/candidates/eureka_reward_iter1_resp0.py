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
    
    # 1. Distance Reward (Progress to the handle)
    # Uses a dual-exponential sum to guarantee steep gradients both far away and very near.
    w_dist_far = params.get("w_dist_far", 10.0)
    k_dist_far = params.get("k_dist_far", 5.0)
    w_dist_near = params.get("w_dist_near", 5.0)
    k_dist_near = params.get("k_dist_near", 20.0)
    
    reward_dist = w_dist_far * torch.exp(-k_dist_far * curr_dist) + \
                  w_dist_near * torch.exp(-k_dist_near * curr_dist)
                  
    # 2. Arm Aim Reward (Direction and size matching)
    # Calculate the vector to the handle in world frame
    target_dir_world = handle_pos - ee_pos
    
    # Rotate the vector into the pelvis yaw frame using the inverse of base_yaw_quat (conjugate)
    q_w = base_yaw_quat[:, 3:4]
    q_vec = -base_yaw_quat[:, 0:3] 
    cross = torch.cross(q_vec, target_dir_world, dim=-1)
    target_dir_local = target_dir_world + 2.0 * q_w * cross + 2.0 * torch.cross(q_vec, cross, dim=-1)
    
    # Actions dictate a 0.02 m step per axis; target optimal step scales perfectly with gap size
    target_action = torch.clamp(target_dir_local / 0.02, min=-1.0, max=1.0)
    
    # Negative norm enforces exact alignment and correctly sized steps when near target.
    # Increased weight ensures exact sizing decisively out-pays full overshooting steps.
    w_aim = params.get("w_aim", 5.0)
    reward_aim = -w_aim * torch.norm(actions[:, 0:3] - target_action, dim=-1)
    
    # 3. Gripper Close Action (Near-handle)
    # Extracts closure intention continuously where open (action > 0) scores 0.
    close_action = torch.clamp(-actions[:, 6], min=0.0, max=1.0)
    
    # Strictly limit close reward to when the jaws are properly placed around the handle (~0.035 m).
    # Increased weight ensures closing at the handle distinctly outperforms hovering open.
    w_close = params.get("w_close", 12.0)
    k_close = params.get("k_close", 30.0)
    close_bonus_mask = (curr_dist < 0.035).float()
    reward_close = w_close * close_action * torch.exp(-k_close * curr_dist) * close_bonus_mask
    
    # 4. Gripper Force Reward (Establish firm grasp)
    # 15 N represents a real hold; reward scale of 15.0 stays well comparable with proximity max.
    w_force = params.get("w_force", 15.0)
    reward_force = w_force * torch.clamp(gripper_force / 15.0, min=0.0, max=1.0)
    
    # Total Reward Construction
    total_reward = reward_dist + reward_aim + reward_close + reward_force
    
    reward_dict = {
        "reward_dist": reward_dist,
        "reward_aim": reward_aim,
        "reward_close": reward_close,
        "reward_force": reward_force,
    }
    
    return total_reward, reward_dict
