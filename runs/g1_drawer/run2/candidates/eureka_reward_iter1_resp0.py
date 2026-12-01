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
    
    # 1. Distance reward: pull the gripper towards the handle
    # A negative penalty formulation (0 at goal) prevents "free reward" at rest
    w_dist = params.get("w_dist", 10.0)
    dist_reward = w_dist * (torch.exp(-5.0 * curr_dist) - 1.0)
    
    # 2. Alignment reward: jaws should close vertically (jaw_axis_up close to 1.0)
    w_align = params.get("w_align", 2.0)
    align_reward = w_align * (torch.clamp(jaw_axis_up, min=0.0) - 1.0)
    
    # 3. Arm aim reward: strictly guide the gripper step towards the handle
    # Rotate (handle_pos - ee_pos) by the inverse of base_yaw_quat into the pelvis yaw frame
    # base_yaw_quat is [x, y, z, w], so inverse is [-x, -y, -z, w]
    u = -base_yaw_quat[:, 0:3]
    w = base_yaw_quat[:, 3].unsqueeze(-1)
    target_vec = handle_pos - ee_pos
    
    uv = torch.cross(u, target_vec, dim=-1)
    uuv = torch.cross(u, uv, dim=-1)
    target_vec_pelvis = target_vec + 2.0 * w * uv + 2.0 * uuv
    
    # Calculate ideal fractional action mapping to the 0.02 m physical step limit
    ideal_action_xyz = torch.clamp(target_vec_pelvis / 0.02, min=-1.0, max=1.0)
    
    # Penalize deviation from ideal action. 
    # Not fading this out guarantees that sized gaps outpay full steps 
    # and actively helps later stages precisely track the handle while moving.
    w_arm_aim = params.get("w_arm_aim", 2.0)
    action_aim_reward = -w_arm_aim * torch.norm(actions[:, 0:3] - ideal_action_xyz, p=2.0, dim=-1)
    
    # 4. Gripper close reward: close jaws only when right at the handle
    # Pay for closing only once curr_dist is <= 0.035 m.
    close_scale = torch.clamp((0.035 - curr_dist) / 0.015, min=0.0, max=1.0)
    # Read only closing intent (-actions > 0)
    close_action = torch.clamp(-actions[:, 6], min=0.0, max=1.0)
    
    w_close = params.get("w_close", 4.0)
    close_reward = w_close * close_action * close_scale
    
    # 5. Force reward: secure the grasp with sufficient force (max evaluated is 15.0 N)
    w_force = params.get("w_force", 5.0)
    force_reward = w_force * torch.clamp(gripper_force, min=0.0, max=15.0) / 15.0
    
    total_reward = dist_reward + align_reward + action_aim_reward + close_reward + force_reward
    
    reward_dict = {
        "dist_reward": dist_reward,
        "align_reward": align_reward,
        "action_aim_reward": action_aim_reward,
        "close_reward": close_reward,
        "force_reward": force_reward,
    }
    
    return total_reward, reward_dict
