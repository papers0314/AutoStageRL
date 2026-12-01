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

    # 1. Base distance reward (linear for far reach, exponential for close tip-in)
    w_reach_lin = params["w_reach_lin"]
    w_reach_exp = params["w_reach_exp"]
    k_reach = 15.0
    reach_reward = -w_reach_lin * curr_dist + w_reach_exp * torch.exp(-k_reach * curr_dist)
    
    # 2. Arm aim penalty (aligning directional step commands with the target in local yaw frame)
    # Compute target position with a hover offset to avoid knocking the bottle over
    xy_dist = torch.norm(ee_pos[:, :2] - bottle_pos[:, :2], dim=1)
    hover_mask = torch.clamp((xy_dist - 0.025) / 0.025, 0.0, 1.0)
    target_z_offset = 0.056 + hover_mask * (0.15 - 0.056)
    
    target_pos = bottle_pos.clone()
    target_pos[:, 2] = target_pos[:, 2] + target_z_offset
    diff_world = target_pos - ee_pos
    
    # Extract yaw from base quaternion
    x = base_yaw_quat[:, 0]
    y = base_yaw_quat[:, 1]
    z = base_yaw_quat[:, 2]
    w = base_yaw_quat[:, 3]
    yaw = torch.atan2(params["w_w"] * (w * z + x * y), 1.0 - params["w_y"] * (y**2 + z**2))
    
    # Rotate world difference vector into base yaw frame (inverse rotation: -yaw)
    cos_yaw = torch.cos(-yaw)
    sin_yaw = torch.sin(-yaw)
    diff_local_x = diff_world[:, 0] * cos_yaw - diff_world[:, 1] * sin_yaw
    diff_local_y = diff_world[:, 0] * sin_yaw + diff_world[:, 1] * cos_yaw
    diff_local_z = diff_world[:, 2]
    diff_local = torch.stack((diff_local_x, diff_local_y, diff_local_z), dim=1)
    
    # actions[:, 0:3] correspond to 0.02m steps
    ideal_action = torch.clamp(diff_local / 0.02, -1.0, 1.0)
    
    # Grasp indicator disables aim penalties when securely holding
    has_grasp = (gripper_force > 0.1).float()
    
    w_arm = params["w_arm"]
    arm_aim_penalty = (1.0 - has_grasp) * (-w_arm * torch.norm(actions[:, :3] - ideal_action, dim=1))
    
    # 3. Close gripper command reward (active only when near the bottle)
    w_close = params["w_close"]
    close_cmd = (actions[:, 6] < 0.0).float()
    close_mask = torch.clamp((0.10 - curr_dist) / 0.02, 0.0, 1.0)
    close_reward = w_close * close_cmd * close_mask * torch.exp(-params["temp_curr_dist"] * curr_dist)
    
    # 4. Grasp success bonus
    w_grasp = params["w_grasp"]
    grasp_reward = w_grasp * has_grasp
    
    # 5. Bottle tipping penalty
    w_tip = params["w_tip"]
    tip_penalty = -w_tip * (1.0 - bottle_up)
    
    total_reward = reach_reward + arm_aim_penalty + close_reward + grasp_reward + tip_penalty
    
    reward_dict = {
        "reach_reward": reach_reward,
        "arm_aim_penalty": arm_aim_penalty,
        "close_reward": close_reward,
        "grasp_reward": grasp_reward,
        "tip_penalty": tip_penalty
    }
    
    return total_reward, reward_dict
