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
    
    w_tip = params["w_tip"]
    w_lower = params["w_lower"]
    w_arm_down = params["w_arm_down"]
    w_on_goal = params["w_on_goal"]
    w_open = params["w_open"]
    w_placed = params["w_placed"]

    # 1. Bottle upright penalty
    # Penalize tilting to ensure the bottle is placed stably on the table.
    bottle_up_penalty = -w_tip * (1.0 - bottle_up)

    # 2. Lowering the bottle when near the goal
    # Rises linearly as carry_height falls when positioned over the goal table.
    # Overcomes the frozen loss of carry rewards as the bottle is set down.
    lower_reward = w_lower * (0.25 - carry_height) * (goal_dist < 0.35).float()

    # 3. Action penalty to move arm down when held
    # Pays the signed down-command directly, so outputting -1 (down) gives a positive reward,
    # and outputting +1 (up) gives a penalty, neutralizing jittering behavior.
    is_held = (curr_dist < 0.06).float()
    over_goal = (goal_dist < 0.35).float()
    above_table = (carry_height > 0.02).float()
    arm_down_reward = -w_arm_down * torch.clamp(actions[:, 2], -1.0, 1.0) * is_held * over_goal * above_table

    # 4. Bonus for bottle being on the goal table
    # Active when the bottle rests upright on the goal table, compensating for lost height rewards.
    on_goal_bonus = w_on_goal * on_goal

    # 5. Open gripper when on the goal
    # The gripper action is closed at negative values and opens at >= 0.0.
    # We provide a ramp through the closed range to guide the action towards opening.
    open_cmd = torch.clamp((actions[:, 6] + 2.0) / 2.0, 0.0, 1.0)
    open_reward = w_open * open_cmd * on_goal

    # 6. Placed bonus
    # Massive final bonus to complete the open-and-clear criteria.
    placed_bonus = w_placed * placed

    total_reward = bottle_up_penalty + lower_reward + arm_down_reward + on_goal_bonus + open_reward + placed_bonus

    reward_dict = {
        "bottle_up_penalty": bottle_up_penalty,
        "lower_reward": lower_reward,
        "arm_down_reward": arm_down_reward,
        "on_goal_bonus": on_goal_bonus,
        "open_reward": open_reward,
        "placed_bonus": placed_bonus
    }

    return total_reward, reward_dict
