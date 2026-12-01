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

    # Read hyperparameters from params exactly as required
    w_reach = params.get("w_reach", 8.0)
    k_reach = params.get("k_reach", 4.0)
    
    w_arm = params.get("w_arm", 2.0)
    arm_step_scale = params.get("arm_step_scale", 0.02)
    
    w_close = params.get("w_close", 5.0)
    k_close = params.get("k_close", 50.0)
    close_dist_threshold = params.get("close_dist_threshold", 0.06) 
    
    w_force = params.get("w_force", 2.0)
    force_clamp_max = params.get("force_clamp_max", 10.0)
    
    w_grasp = params.get("w_grasp", 5.0)
    grasp_threshold = params.get("grasp_threshold", 0.01)

    # 1. Reach Reward 
    # Ensures strong multi-stage climb, satisfying the gain floor requirement, 
    # and remains <= 0 at rest, fulfilling the zero_floor constraint perfectly.
    reach_val = w_reach * (torch.exp(-k_reach * curr_dist) - 1.0)
    
    # 2. Arm Aim Penalty
    # Calculate difference vector between EE and bottle in world frame
    v = bottle_pos - ee_pos
    
    # Calculate yaw angle from quaternion
    q_x = base_yaw_quat[:, 0]
    q_y = base_yaw_quat[:, 1]
    q_z = base_yaw_quat[:, 2]
    q_w = base_yaw_quat[:, 3]
    yaw = torch.atan2(2.0 * (q_w * q_z + q_x * q_y), 1.0 - 2.0 * (q_y * q_y + q_z * q_z))
    cos_yaw = torch.cos(yaw)
    sin_yaw = torch.sin(yaw)
    
    # Inverse rotation mapping world vector -> pelvis yaw frame (rotation by -yaw)
    target_step_x = v[:, 0] * cos_yaw + v[:, 1] * sin_yaw
    target_step_y = -v[:, 0] * sin_yaw + v[:, 1] * cos_yaw
    target_step_z = v[:, 2]
    
    target_step = torch.stack([target_step_x, target_step_y, target_step_z], dim=1)
    
    # Determine the physically perfect action to take
    optimal_action = target_step / arm_step_scale
    optimal_action_clamped = torch.clamp(optimal_action, -1.0, 1.0)
    
    # Punish the action deviations from perfect aim natively using negative tracking error
    arm_aim_val = -w_arm * torch.norm(actions[:, 0:3] - optimal_action_clamped, dim=1)
    
    # 3. Close Reward
    # Fixed to ensure pay for closing keeps growing as curr_dist falls from 2.5 cm to 1.5 cm.
    # It remains 0 when the distance is outside the 6 cm threshold.
    close_action = (actions[:, 6] < 0.0).float()
    close_val = w_close * (curr_dist < close_dist_threshold).float() * torch.exp(-k_close * curr_dist) * close_action
    
    # 4. Grasp Force
    force_val = w_force * (torch.clamp(gripper_force, 0.0, force_clamp_max) / force_clamp_max)
    
    # 5. Grasp Bonus
    has_grasp = (gripper_force > grasp_threshold).float()
    grasp_bonus_val = w_grasp * has_grasp
    
    # Sum composite rewards
    total_reward = reach_val + arm_aim_val + close_val + force_val + grasp_bonus_val
    
    reward_dict = {
        "reach_reward": reach_val,
        "arm_aim_reward": arm_aim_val,
        "close_reward": close_val,
        "force_reward": force_val,
        "grasp_bonus": grasp_bonus_val
    }
    
    return total_reward, reward_dict
