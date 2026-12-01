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

    # 1. Distance Penalty (Fixes progress_gradient and zero_floor)
    # Using a continuous linear penalty directly on the progress variable provides a strict gradient
    # from the very first step. Because it is a penalty, a do-nothing policy at the start receives
    # negative reward, ensuring no "free" reward is given at rest.
    target_dist = params.get("target_dist", 0.65)
    dist_err = torch.abs(base_obj_dis - target_dist)
    dist_reward = -params.get("w_dist", 3.0) * dist_err

    # 2. Yaw Penalty (Encourages facing the start table/bottle)
    x = base_yaw_quat[:, 0]
    y = base_yaw_quat[:, 1]
    z = base_yaw_quat[:, 2]
    w = base_yaw_quat[:, 3]
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    yaw_reward = -params.get("w_yaw", 1.0) * torch.abs(yaw)

    # Boolean mask defining whether the robot has reached the target zone
    success_dist = params.get("success_dist", 0.7)
    at_target = (base_obj_dis < success_dist)

    # 3. Moving Reward (Fixes suicide/termination issues)
    # Rewards active forward walking to offset the distance penalty and encourage task completion.
    # We gate this by `~at_target` to ensure the robot stops wanting to move once it arrives.
    # At rest (`commands[:, 0] == 0`), this pays 0, maintaining zero_floor.
    moving_reward = params.get("w_move", 3.0) * torch.clamp(commands[:, 0], min=0.0) * (~at_target).float()

    # 4. Target Bonus
    # A large, constant bonus applied only once the robot has entered the arm-reach zone.
    # This prevents the robot from stepping backward out of the zone once reached.
    target_reward = params.get("w_target", 5.0) * at_target.float()

    # 5. Stop Penalty
    # To satisfy the "stop there" instruction, we lightly penalize any base velocity
    # once the robot is within the target distance.
    vel_norm = torch.hypot(robot_base_vel[:, 0], robot_base_vel[:, 1])
    stop_penalty = -params.get("w_stop", 2.0) * vel_norm * at_target.float()

    total_reward = dist_reward + yaw_reward + moving_reward + target_reward + stop_penalty

    reward_dict = {
        "dist_reward": dist_reward,
        "yaw_reward": yaw_reward,
        "moving_reward": moving_reward,
        "target_reward": target_reward,
        "stop_penalty": stop_penalty,
    }

    return total_reward, reward_dict
