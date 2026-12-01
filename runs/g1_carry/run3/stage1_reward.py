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
    
    # 1. Reach Reward
    # Exponential reward to guide the gripper to the bottle center.
    w_reach = params.get("w_reach", 10.0)
    reach_temp = params.get("reach_temp", 5.0)
    reach_reward = w_reach * torch.exp(-reach_temp * curr_dist)
    
    # 2. Arm Aim Reward
    # Compute relative vector from gripper to bottle center
    v = bottle_pos - ee_pos
    
    # Rotate v into pelvis yaw frame using the inverse of base_yaw_quat
    q_vec = base_yaw_quat[:, 0:3]
    q_w = base_yaw_quat[:, 3:4]
    
    # Inverse of a yaw-only quaternion is its conjugate: [-x, -y, -z, w]
    q_inv_vec = -q_vec
    q_inv_w = q_w
    
    # Standard quaternion rotation: v_rot = v + 2 * q_w * (q_vec x v) + 2 * (q_vec x (q_vec x v))
    uv = torch.cross(q_inv_vec, v, dim=-1)
    uuv = torch.cross(q_inv_vec, uv, dim=-1)
    v_local = v + 2.0 * (q_inv_w * uv + uuv)
    
    # Map the relative vector to the [-1, 1] action space (0.02 m per step)
    action_scale = params.get("action_scale", 0.02)
    target_action = torch.clamp(v_local / action_scale, min=-1.0, max=1.0)
    
    # Apply arm aim penalty only when not securely grasping to avoid fighting later stages
    aim_mask = (gripper_force < 0.1).float()
    w_aim = params.get("w_aim", 2.0)
    
    # Penalize Euclidean distance from the desired directional action step.
    arm_aim_reward = -w_aim * aim_mask * torch.norm(actions[:, 0:3] - target_action, dim=-1)
    
    # 3. Gripper Action Reward (Fixed for no_early_close)
    # Read the gripper ONLY through the closing side. 
    # Any open action (0 to 1) results in 0.0, rendering the open side perfectly flat.
    close_action = torch.clamp(-actions[:, 6], min=0.0, max=1.0)
    
    # Keep the close reward strictly silent when far from the bottle.
    # Pay for closing only once curr_dist is about 0.03 m so jaws shut with bottle in between.
    close_threshold = params.get("close_threshold", 0.03)
    close_mask = (curr_dist < close_threshold).float()
    
    # Multiply the close by a distance term that keeps rising as curr_dist falls toward the center.
    w_close = params.get("w_close", 5.0)
    close_temp = params.get("close_temp", 50.0)
    
    gripper_close_reward = w_close * close_mask * torch.exp(-close_temp * curr_dist) * close_action
    
    # 4. Gripper Force Reward
    # Encourage contact force, bounded soft exponential so it doesn't cause violent squeezing
    w_force = params.get("w_force", 5.0)
    force_temp = params.get("force_temp", 0.2)
    force_reward = w_force * (1.0 - torch.exp(-force_temp * gripper_force))
    
    # Total Reward Aggregation
    total_reward = reach_reward + arm_aim_reward + gripper_close_reward + force_reward
    
    reward_dict = {
        "reach_reward": reach_reward,
        "arm_aim_reward": arm_aim_reward,
        "gripper_close_reward": gripper_close_reward,
        "force_reward": force_reward,
    }
    
    return total_reward, reward_dict
