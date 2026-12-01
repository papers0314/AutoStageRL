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
    
    # -------------------------------------------------------------------------
    # 1. Distance Reward (Reach)
    # -------------------------------------------------------------------------
    w_dist = params.get("w_dist", 15.0)
    w_dist_close = params.get("w_dist_close", 5.0)
    
    # Subtracting 0.01 guarantees that at distances > 0.46m this is exactly 0,
    # preventing free rest reward away from the target.
    dist_reward = (
        w_dist * torch.clamp(torch.exp(-10.0 * curr_dist) - 0.01, min=0.0) +
        w_dist_close * torch.exp(-50.0 * curr_dist)
    )
    
    # -------------------------------------------------------------------------
    # 2. Arm Aiming Reward (Directional Step)
    # -------------------------------------------------------------------------
    # Increased w_aim ensures that the marginal penalty for overstepping 
    # out-pays the threshold for sub-step gap matching.
    w_aim = params.get("w_aim", 15.0)
    step_size = 0.02
    
    diff = handle_pos - ee_pos
    
    # Inverse of base_yaw_quat (conjugate of yaw quaternion is [-x, -y, -z, w])
    q_inv_vec = -base_yaw_quat[:, :3]
    q_inv_w = base_yaw_quat[:, 3:4]
    
    # Rotate difference vector into pelvis yaw frame to match actions[:, 0:3]
    uv = torch.cross(q_inv_vec, diff, dim=-1)
    uuv = torch.cross(q_inv_vec, uv, dim=-1)
    diff_yaw = diff + 2.0 * (q_inv_w * uv + uuv)
    
    diff_yaw_norm = torch.norm(diff_yaw, dim=-1, keepdim=True)
    safe_norm = torch.clamp(diff_yaw_norm, min=1e-6)
    
    # If gap is larger than step_size, we want a full step of length 1 in that direction.
    # If gap is smaller, we want an exact matching sub-step.
    desired_step_yaw = torch.where(
        diff_yaw_norm > step_size,
        diff_yaw / safe_norm,
        diff_yaw / step_size
    )
    
    # Reward is max when action perfectly aligns with desired step.
    aim_reward = w_aim * (1.0 - torch.norm(actions[:, 0:3] - desired_step_yaw, dim=-1))
    
    # -------------------------------------------------------------------------
    # 3. Alignment Reward
    # -------------------------------------------------------------------------
    w_align = params.get("w_align", 4.0)
    # Reward vertical alignment only when approaching (< 0.3m).
    align_reward = w_align * torch.clamp(jaw_axis_up, min=0.0, max=1.0) * torch.clamp(1.0 - curr_dist / 0.3, min=0.0)
    
    # -------------------------------------------------------------------------
    # 4. Gripper Action Reward (Close ONLY when very near)
    # -------------------------------------------------------------------------
    # Increased w_close to ensure the close bonus exceeds the required fraction of open-hand reward rise
    w_close = params.get("w_close", 15.0)
    
    # actions[:, 6] < 0 closes the jaws. Reading only via clamp(-action) guarantees
    # the open side of the action space (0 to 1) is completely flat and identical.
    close_action = torch.clamp(-actions[:, 6], min=0.0, max=1.0)
    
    # Pay for closing ONLY once curr_dist is <= 0.06 m (was 0.03m). 
    # Expanding the radius to 6 cm allows it to meaningfully out-pay the open-hand tip-in
    # well before the gripper force begins reading nonzero upon success.
    close_dist_factor = torch.clamp(1.0 - curr_dist / 0.06, min=0.0)
    close_action_reward = w_close * close_action * close_dist_factor
    
    # -------------------------------------------------------------------------
    # 5. Grasp Force Reward
    # -------------------------------------------------------------------------
    w_force = params.get("w_force", 15.0)
    # Real hold is ~15N. We cap at 1 to prevent violent squeezing from dominating
    force_reward = w_force * torch.clamp(gripper_force / 15.0, min=0.0, max=1.0)
    
    # -------------------------------------------------------------------------
    # Total Reward
    # -------------------------------------------------------------------------
    total_reward = (
        dist_reward + 
        aim_reward + 
        align_reward + 
        close_action_reward + 
        force_reward
    )
    
    reward_dict = {
        "dist_reward": dist_reward,
        "aim_reward": aim_reward,
        "align_reward": align_reward,
        "close_action_reward": close_action_reward,
        "force_reward": force_reward,
    }
    
    return total_reward, reward_dict
