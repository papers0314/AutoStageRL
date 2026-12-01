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
    
    # Retrieve hyperparameters
    w_lower_state = params.get("w_lower_state", 100.0)
    w_lower_action = params.get("w_lower_action", 10.0)
    w_lower_pen = params.get("w_lower_pen", 10.0)
    w_open_action = params.get("w_open_action", 20.0)
    w_on_goal = params.get("w_on_goal", 15.0)
    w_placed = params.get("w_placed", 100.0)
    w_retreat = params.get("w_retreat", 50.0)
    w_bottle_up = params.get("w_bottle_up", 10.0)
    
    # Gating boolean masks
    over_goal = (goal_dist < 0.35).float()
    not_over_goal = 1.0 - over_goal
    
    # 1. Lowering State Reward
    # Counteracts the frozen carry reward that pays for height.
    # Linear ramp that pays increasingly as the bottle gets closer to the goal table (carry_height -> 0).
    height_drop = torch.clamp(0.25 - carry_height, 0.0, 0.3)
    lower_state_reward = over_goal * height_drop * w_lower_state
    
    # 2. Lowering Action Reward / Penalty
    # actions[:, 2] < 0 means commanding the hand down. Use the signed command to prevent jitter.
    signed_down = -torch.clamp(actions[:, 2], -1.0, 1.0)
    # We turn this reward off once the bottle is on the goal (on_goal == 1) so the hand can retreat (move up/away) without penalty.
    lower_action_reward = over_goal * (1.0 - on_goal) * signed_down * w_lower_action
    
    # Penalize lowering away from the goal to prevent premature dropping
    lower_action_penalty = -not_over_goal * torch.clamp(signed_down, 0.0, 1.0) * w_lower_pen
    
    # 3. Open Gripper Action Ramp
    # The carry policy typically holds the gripper at actions[:, 6] ~ -1.7.
    # We provide a steady linear gradient through the closed range, paying more as it moves toward >= 0 (open).
    open_ramp = torch.clamp((actions[:, 6] + 2.0) / 2.0, 0.0, 1.0)
    open_action_reward = on_goal * open_ramp * w_open_action
    
    # 4. Success State Bumps
    # Distinct spikes for resting the bottle on the table and fully placing it
    on_goal_reward = on_goal * w_on_goal
    placed_reward = placed * w_placed
    
    # 5. Retreat / Releasing
    # Once the bottle rests on the table and the hand commands to open, 
    # reward increasing curr_dist to overcome frozen proximity/grasp terms and pull the hand away.
    retreat_reward = on_goal * open_ramp * curr_dist * w_retreat
    
    # 6. Stability
    # Bonus for keeping the bottle securely upright while manipulating it over the goal
    bottle_up_reward = over_goal * torch.clamp(bottle_up - 0.5, 0.0, 0.5) * w_bottle_up
    
    # Summation
    total_reward = (
        lower_state_reward +
        lower_action_reward +
        lower_action_penalty +
        open_action_reward +
        on_goal_reward +
        placed_reward +
        retreat_reward +
        bottle_up_reward
    )
    
    reward_dict = {
        "lower_state_reward": lower_state_reward,
        "lower_action_reward": lower_action_reward,
        "lower_action_penalty": lower_action_penalty,
        "open_action_reward": open_action_reward,
        "on_goal_reward": on_goal_reward,
        "placed_reward": placed_reward,
        "retreat_reward": retreat_reward,
        "bottle_up_reward": bottle_up_reward
    }
    
    return total_reward, reward_dict
