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
    
    # Setup tunable parameters
    w_reach = params.get("w_reach", 8.0)
    reach_temp = params.get("reach_temp", 5.0)
    
    w_arm = params.get("w_arm", 1.5)
    
    w_close = params.get("w_close", 4.0)
    close_temp = params.get("close_temp", 50.0)
    
    w_force = params.get("w_force", 4.0)
    force_max = params.get("force_max", 15.0)

    # 1. Reach Reward: Monotonically increasing exponential that scales up strongly as distance falls
    reach_reward = w_reach * torch.exp(-reach_temp * curr_dist)

    # 2. Arm Aim Penalty: Align gripper spatial translation actions with handle gap in pelvis yaw frame
    gap = handle_pos - ee_pos
    
    # Inverse of base_yaw_quat [x, y, z, w] for rotation
    inv_quat = base_yaw_quat.clone()
    inv_quat[:, 0:3] = -inv_quat[:, 0:3] 
    
    q_vec = inv_quat[:, 0:3]
    q_w = inv_quat[:, 3:4]
    
    # Fast batched quaternion rotation: v' = (2*w^2 - 1)*v + 2*w*(q_vec x v) + 2*(q_vec . v)*q_vec
    a = gap * (2.0 * q_w ** 2 - 1.0)
    b = torch.cross(q_vec, gap, dim=-1) * q_w * 2.0
    c = q_vec * torch.sum(q_vec * gap, dim=-1, keepdim=True) * 2.0
    local_gap = a + b + c
    
    # Convert local physical gap to desired action step (actions encode 0.02m steps)
    gap_norm = torch.norm(local_gap, dim=-1, keepdim=True) + 1e-8
    target_action = torch.where(gap_norm > 0.02, local_gap / gap_norm, local_gap / 0.02)
    
    # Apply a signed penalty for missing the targeted approach direction.
    # Fade this penalty out if firmly grasped (e.g. force > 5N) to avoid interfering with pulling phases.
    arm_weight_multiplier = torch.clamp(1.0 - gripper_force / 5.0, 0.0, 1.0)
    arm_reward = -w_arm * torch.norm(actions[:, 0:3] - target_action, dim=-1) * arm_weight_multiplier

    # 3. Gripper Close Reward: Encourage gripping jaws only as distance closes near the handle
    # Extracts exactly the closing effort from the action and silences rewards when > 3.5cm away
    close_action = torch.clamp(-actions[:, 6], 0.0, 1.0)
    close_reward = torch.where(
        curr_dist < 0.035,
        w_close * close_action * torch.exp(-close_temp * curr_dist),
        torch.zeros_like(curr_dist)
    )

    # 4. Gripper Force Reward: Maintain stable clamping pressure once on the handle
    force_reward = w_force * torch.clamp(gripper_force / force_max, 0.0, 1.0)

    # Total reward composition
    total_reward = reach_reward + arm_reward + close_reward + force_reward

    reward_dict_with_components = {
        "reach_reward": reach_reward,
        "arm_reward": arm_reward,
        "close_reward": close_reward,
        "force_reward": force_reward,
    }

    return total_reward, reward_dict_with_components
