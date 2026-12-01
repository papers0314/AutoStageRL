from typing import Tuple, Dict
import math
import torch
from torch import Tensor

@torch.jit.script
def compute_reward_eureka(
    curr_dist: torch.Tensor, curr_height: torch.Tensor, base_obj_dis: torch.Tensor,
    lifted_object: torch.Tensor, lifted_now: torch.Tensor, highest_object: torch.Tensor,
    ee_pos: torch.Tensor, ee_orn: torch.Tensor, base_yaw_quat: torch.Tensor,
    cube_pos: torch.Tensor, robot_base_pos: torch.Tensor, robot_base_vel: torch.Tensor,
    dof_vel: torch.Tensor, actions: torch.Tensor, last_actions: torch.Tensor,
    commands: torch.Tensor, table_heights: torch.Tensor,
    lifted_success_threshold: float, lifted_init_threshold: float,
    base_object_distance_threshold: float, global_step_counter: float,
    ee_forward_dot_cube: torch.Tensor, ee_palm_dot_down: torch.Tensor,
    cube_z_vel: torch.Tensor,
    closest_dist: torch.Tensor, min_base_obj_dis: torch.Tensor,
    finger_force: torch.Tensor,
    params: Dict[str, float],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Straight held lift: the episode no longer ends at the
    # bar (liftKeepsEpisode), so height and success pay every step the cube stays up, and
    # sideways (a0, a1) and wrist (a3-a5) commands cost while the cube is in the hand.
    w_grasp = params.get("w_grasp", 10.0)
    w_up = params.get("w_up", 40.0)
    w_height = params.get("w_height", 150.0)
    w_vel = params.get("w_vel", 10.0)
    w_success = params.get("w_success", 100.0)
    w_steady = params.get("w_steady", 25.0)
    w_rate = params.get("w_rate", 10.0)

    dist_temp = params.get("dist_temp", 10.0)
    max_force = params.get("max_force", 30.0)
    soft_max_force = params.get("soft_max_force", 10.0)

    dist_score = torch.exp(-dist_temp * curr_dist)
    force_score = torch.clamp(finger_force, 0.0, max_force) / max_force
    grasp_maintenance_reward = w_grasp * dist_score * force_score

    is_held = ((curr_dist < 0.06) & (actions[:, 6] < 0.0)).float()
    safe_threshold = max(lifted_success_threshold, 1e-4)
    height_score = torch.clamp(curr_height, 0.0, safe_threshold) / safe_threshold

    # pay for "up" only until the bar, so the hand stops at the bar instead of pinning the goal box
    up_reward = w_up * torch.clamp(actions[:, 2], -1.0, 1.0) * is_held * (1.0 - height_score)

    soft_force_score = torch.clamp(finger_force, 0.0, soft_max_force) / soft_max_force
    is_grasped = dist_score * soft_force_score
    height_reward = w_height * height_score * is_grasped

    vel_reward = w_vel * torch.clamp(cube_z_vel, 0.0, 0.5) * is_grasped

    success_reward = w_success * lifted_now

    side = torch.abs(actions[:, 0]) + torch.abs(actions[:, 1])
    wrist = torch.abs(actions[:, 3]) + torch.abs(actions[:, 4]) + torch.abs(actions[:, 5])
    steady_penalty = -w_steady * is_held * (side + wrist) / 5.0

    rate = torch.sum((actions[:, 0:6] - last_actions[:, 0:6]) ** 2, dim=1) / 6.0
    rate_penalty = -w_rate * is_held * rate

    total_reward = (grasp_maintenance_reward + up_reward + height_reward + vel_reward
                    + success_reward + steady_penalty + rate_penalty)

    reward_dict = {
        "grasp_maintenance_reward": grasp_maintenance_reward,
        "up_reward": up_reward,
        "height_reward": height_reward,
        "vel_reward": vel_reward,
        "success_reward": success_reward,
        "steady_penalty": steady_penalty,
        "rate_penalty": rate_penalty,
    }
    return total_reward, reward_dict
