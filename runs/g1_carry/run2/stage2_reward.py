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
    
    # Retrieve tunable parameters
    w_maintain = params.get("w_maintain", 5.0)
    w_force = params.get("w_force", 2.0)
    w_lift = params.get("w_lift", 10.0)
    w_goal_dist = params.get("w_goal_dist", 5.0)
    w_goal_exp = params.get("w_goal_exp", 5.0)
    w_upright = params.get("w_upright", 5.0)

    # Grasping condition: gripper pad is sufficiently close to the bottle centre
    is_grasped = (curr_dist < 0.08).float()
    
    # Lifted condition: bottle is noticeably off the table
    # We gate the maintenance rewards by this to ensure 0 free reward at the start resting state
    is_lifted = (carry_height > 0.02).float()

    # 1. Maintain the inherited skill (grasping the bottle)
    # Continues to pay for the certified grasp behavior, but strictly gated by lifting 
    # to avoid the do-nothing state violation.
    reward_maintain = is_grasped * is_lifted

    # 2. Lift the bottle
    # Smooth continuous progress for lifting the bottle up to 0.15m
    reward_lift = is_grasped * torch.clamp(carry_height / 0.15, min=0.0, max=1.0)

    # 3. Maintain secure grasp force
    # Bounded to max 1.0; pays only while securely holding and lifting
    reward_force = is_grasped * is_lifted * torch.clamp(gripper_force / 5.0, min=0.0, max=1.0)

    # 4. Bring the bottle close to the goal location
    # Use a linear penalty (-goal_dist) as suggested to provide an immediate, flat-free gradient
    # from the very first step of improvement, avoiding zero-gradient dead zones.
    reward_goal_dist_val = -goal_dist
    
    # Exponential term provides high precision when approaching the exact goal coordinates
    reward_goal_exp_val = torch.exp(-5.0 * goal_dist)

    # 5. Keep the bottle upright
    reward_upright = is_grasped * is_lifted * torch.clamp(bottle_up, min=0.0, max=1.0)

    # Aggregate total reward
    total_reward = (
        w_maintain * reward_maintain +
        w_force * reward_force +
        w_lift * reward_lift +
        w_goal_dist * reward_goal_dist_val +
        w_goal_exp * reward_goal_exp_val +
        w_upright * reward_upright
    )

    # Compile reward components dictionary
    reward_dict = {
        "maintain": reward_maintain * w_maintain,
        "force": reward_force * w_force,
        "lift": reward_lift * w_lift,
        "goal_dist": reward_goal_dist_val * w_goal_dist,
        "goal_exp": reward_goal_exp_val * w_goal_exp,
        "upright": reward_upright * w_upright
    }

    return total_reward, reward_dict
