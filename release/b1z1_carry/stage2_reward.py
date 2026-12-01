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

    # 1. Grasp Maintenance (Maintain the certified skill from the previous stage)
    # We provide positive terms for maintaining the grasp, but subtract a baseline 
    # so that simply standing still does not yield a free positive reward (fixes zero_floor).
    # If the agent drops the bottle, these terms drop to 0, resulting in a strong penalty.
    w_dist = params.get("w_dist", 2.0)
    dist_temp = params.get("dist_temp", 10.0)
    dist_reward = w_dist * torch.exp(-dist_temp * curr_dist)

    w_force = params.get("w_force", 1.0)
    max_force = params.get("max_force", 20.0)
    force_reward = w_force * (torch.clamp(gripper_force, 0.0, max_force) / max_force)

    w_gripper = params.get("w_gripper", 1.0)
    # actions[:, 6] <= 0 closes the gripper. Clamp up to magnitude 3.0.
    gripper_closed_reward = w_gripper * (torch.clamp(-actions[:, 6], 0.0, 3.0) / 3.0)

    # Baseline shift to guarantee the sum of maintenance components at the do-nothing state is <= 0.
    baseline = params.get("baseline", 4.0)
    maintenance_reward = dist_reward + force_reward + gripper_closed_reward - baseline

    # 2. Carry Objective (Lift bottle clear of the table)
    # This ensures that lifting the bottle yields a high enough positive reward to overcome the maintenance baseline.
    w_carry = params.get("w_carry", 4.0)
    target_carry_height = params.get("target_carry_height", 0.15)
    carry_ratio = torch.clamp(carry_height, 0.0, target_carry_height) / target_carry_height
    carry_reward = w_carry * carry_ratio

    # 3. Bottle Upright
    # Scaled by carry_ratio so the agent does not harvest upright reward while the bottle rests on the table.
    w_upright = params.get("w_upright", 2.0)
    upright_reward = w_upright * (carry_ratio * torch.clamp(bottle_up, 0.0, 1.0))

    # 4. Progress to Goal Table
    # The environment walks the base when the bottle is held.
    # We use a pure linear term (initial goal_dist is ~1.22) so that every step of progress 
    # pays immediately without being blocked by carry_ratio (fixes progress_gradient and success_signal).
    w_goal_dist = params.get("w_goal_dist", 5.0)
    initial_goal_dist = params.get("initial_goal_dist", 1.22)
    goal_dist_reward = w_goal_dist * (initial_goal_dist - goal_dist)

    # Sum all components
    total_reward = (
        maintenance_reward + 
        carry_reward + 
        upright_reward + 
        goal_dist_reward
    )

    # Logging dictionary
    reward_dict = {
        "dist_reward": dist_reward,
        "force_reward": force_reward,
        "gripper_closed_reward": gripper_closed_reward,
        "maintenance_reward": maintenance_reward,
        "carry_reward": carry_reward,
        "upright_reward": upright_reward,
        "goal_dist_reward": goal_dist_reward,
    }

    return total_reward, reward_dict
