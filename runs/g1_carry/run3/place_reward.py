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

    # Read parameters from dictionary to allow retuning
    w_lower_h = params.get("w_lower_h", 200.0)
    w_lower_a = params.get("w_lower_a", 10.0)
    w_on_goal = params.get("w_on_goal", 100.0)
    w_open    = params.get("w_open", 60.0)
    w_away    = params.get("w_away", 100.0)
    w_placed  = params.get("w_placed", 200.0)

    # Boolean-like masks for gating rewards
    over_goal = (goal_dist < 0.35).float()
    held = (curr_dist < 0.06).float()

    # 1. Reward for lowering the bottle when over the goal table.
    # The bottle starts at ~0.23 m above the table top.
    # This linearly increases as carry_height drops to 0, providing a steep enough gradient 
    # to outcompete the frozen carry reward which favors keeping it lifted.
    h_lower = torch.clamp(0.25 - carry_height, min=0.0, max=0.25)
    reward_lower_h = w_lower_h * over_goal * h_lower

    # 2. Reward for commanding the hand down while holding the bottle over the goal table.
    # actions[:, 2] is the z-target change (-1 is down, +1 is up).
    # We pay a signed term to reward downward commands and proportionately penalize upward commands 
    # so that alternating up and down (jittering) does not yield net positive reward.
    action_z = torch.clamp(actions[:, 2], min=-1.0, max=1.0)
    reward_lower_a = w_lower_a * over_goal * held * (carry_height > 0.02).float() * (-action_z)

    # 3. Reward for the bottle successfully resting on the goal table.
    # A large bonus here compensates for the frozen hold/carry reward lost below 0.02 m.
    reward_on_goal = w_on_goal * on_goal

    # 4. Reward for actively opening the gripper once the bottle is on the goal.
    # The carry policy holds actions[:, 6] at about -1.7. We map [-2.0, 0.0] to [0.0, 1.0] 
    # to provide a continuous gradient for opening the hand instead of waiting for it to be open.
    open_action = torch.clamp((actions[:, 6] + 2.0) / 2.0, min=0.0, max=1.0)
    reward_open = w_open * on_goal * open_action

    # 5. Reward for moving the gripper away from the bottle once placed.
    reward_away = w_away * on_goal * torch.clamp(curr_dist, min=0.0, max=0.2)

    # 6. Ultimate goal state: successfully placed on the goal, gripper open, and arm safely clear.
    reward_placed = w_placed * placed

    # Total combined reward
    total_reward = (reward_lower_h + reward_lower_a + reward_on_goal + 
                    reward_open + reward_away + reward_placed)

    # Component dictionary for logging
    reward_dict = {
        "reward_lower_h": reward_lower_h,
        "reward_lower_a": reward_lower_a,
        "reward_on_goal": reward_on_goal,
        "reward_open": reward_open,
        "reward_away": reward_away,
        "reward_placed": reward_placed
    }

    return total_reward, reward_dict
