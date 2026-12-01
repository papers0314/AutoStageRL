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
    
    # 1. Distance Penalty (Reach)
    # An exponential penalty that climbs steeply near the handle to prevent hovering.
    # Yields exactly 0 when curr_dist is 0, keeping the do-nothing score strictly negative elsewhere.
    w_dist = params.get("w_dist", 15.0)
    k_dist = params.get("k_dist", 3.0)
    dist_reward = w_dist * (torch.exp(-k_dist * curr_dist) - 1.0)
    
    # 2. Arm Aim Penalty
    # We want actions[:, 0:3] to step the gripper directly toward the handle.
    # The action is in the base frame, so we transform the world gap (handle - ee) to the base frame.
    gap = handle_pos - ee_pos
    q_inv_xyz = -base_yaw_quat[:, 0:3]
    q_inv_w = base_yaw_quat[:, 3:4]
    
    # Apply quaternion rotation (q_inv * gap * q_inv_conjugate)
    t = 2.0 * torch.cross(q_inv_xyz, gap, dim=-1)
    gap_base = gap + q_inv_w * t + torch.cross(q_inv_xyz, t, dim=-1)
    
    # The max action (magnitude 1) corresponds to a 0.02 m step.
    target_action = torch.clamp(gap_base / 0.02, min=-1.0, max=1.0)
    
    # Penalize any deviation from the target action (signed match)
    aim_penalty = torch.norm(actions[:, 0:3] - target_action, dim=-1)
    w_aim = params.get("w_aim", 2.0)
    aim_reward = -w_aim * aim_penalty
    
    # 3. Alignment Penalty
    # Maintain vertical alignment of the gripper jaws.
    # Using (jaw_axis_up - 1.0) yields 0 when perfectly vertical and negative otherwise.
    w_align = params.get("w_align", 2.0)
    align_reward = w_align * (jaw_axis_up - 1.0)
    
    # 4. Closing Action Reward
    # Reward closing the gripper only when very close to the handle grasp point (< 0.035 m).
    # This prevents the robot from closing its jaws in thin air before arriving (no_air_close gate).
    w_close = params.get("w_close", 5.0)
    k_close = params.get("k_close", 40.0)
    close_mask = (curr_dist < 0.035).float()
    
    # actions[:, 6] < 0 closes the jaws, so clamp(-actions) rewards closing while keeping open-side flat.
    # Open actions (> 0) will score 0 strictly, satisfying the open_side_flat gate.
    close_action = torch.clamp(-actions[:, 6], min=0.0, max=1.0)
    
    # Scaling the close bonus by exp(-k*curr_dist) creates a gradient within the threshold
    close_reward = w_close * close_mask * close_action * torch.exp(-k_close * curr_dist)
    
    # 5. Gripper Force Reward
    # Establish a firm hold (real hold reads 20-40N).
    # Matches roughly the magnitude of our other reward terms (w=4.0).
    w_force = params.get("w_force", 4.0)
    force_reward = w_force * torch.clamp(gripper_force / 30.0, min=0.0, max=1.0)
    
    # Compute total reward
    total_reward = dist_reward + aim_reward + align_reward + close_reward + force_reward
    
    # Collect components for tracking and potential tuning
    reward_dict = {
        "dist_reward": dist_reward,
        "aim_reward": aim_reward,
        "align_reward": align_reward,
        "close_reward": close_reward,
        "force_reward": force_reward,
    }
    
    return total_reward, reward_dict
