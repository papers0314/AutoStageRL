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
    
    # 1. Tunable Parameters
    w_dist = params.get("w_dist", 3.0)
    w_force = params.get("w_force", 1.5)
    w_open_prog = params.get("w_open_prog", 10.0)
    w_open_vel = params.get("w_open_vel", 5.0)
    w_success = params.get("w_success", 20.0)
    
    # 2. Inherited Skill Maintenance: Reach & Grasp
    # To pass the zero_floor gate (no free rewards at rest), we gate the distance maintenance
    # reward so it only activates when the agent is actively trying to grasp (closing jaws or exerting force).
    is_forceful = (gripper_force > 0.5).float()
    is_closing = (actions[:, 6] < -0.05).float()
    is_active_grasp = torch.clamp(is_forceful + is_closing, 0.0, 1.0)
    
    reward_dist = w_dist * torch.exp(-20.0 * curr_dist) * is_active_grasp
    
    # Force reward only applies strictly when near the handle (to prevent squeezing thin air)
    near_handle = (curr_dist < 0.04).float()
    reward_force = w_force * torch.clamp(gripper_force / 15.0, 0.0, 1.0) * near_handle
    
    # 3. Stage Objective: Open Drawer
    # Progress scaled relative to success threshold (capped slightly above 1.0)
    # Gated by near_handle to heavily penalize letting go, strictly enforcing the grasp constraint
    drawer_prog = torch.clamp(drawer_open / open_success_threshold, 0.0, 1.2)
    reward_drawer_prog = w_open_prog * drawer_prog * near_handle
    
    # Reward for positive drawer opening velocity (pulling)
    reward_drawer_vel = w_open_vel * torch.clamp(drawer_vel, 0.0, 1.0) * near_handle
    
    # 4. Ultimate Success
    # drawer_opened is 1.0 strictly when open_success_threshold is met AND correctly held
    reward_success = w_success * drawer_opened
    
    # 5. Total Reward Composition
    total_reward = (
        reward_dist +
        reward_force +
        reward_drawer_prog +
        reward_drawer_vel +
        reward_success
    )
    
    reward_dict = {
        "dist_reward": reward_dist,
        "force_reward": reward_force,
        "drawer_prog_reward": reward_drawer_prog,
        "drawer_vel_reward": reward_drawer_vel,
        "success_reward": reward_success
    }
    
    return total_reward, reward_dict
