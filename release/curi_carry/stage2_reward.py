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
    is_grasped = (gripper_force > 0.1).float()
    
    # Inherited aim behavior
    w_reach_exp = 1.0
    w_reach_lin = params["w_reach_lin"]
    aim_reward = (1.0 - is_grasped) * (w_reach_exp * torch.exp(-params["temp_curr_dist"] * curr_dist) - w_reach_lin * curr_dist)
    
    # Inherited close behavior
    w_close = 1.0
    is_closing = (actions[:, 6] < 0.0).float()
    close_weight = torch.clamp((0.10 - curr_dist) / 0.02, min=0.0, max=1.0)
    close_reward = w_close * is_closing * close_weight
    
    # Inherited grasp behavior
    w_grasp = params["w_grasp"]
    grasp_reward = w_grasp * is_grasped
    
    # Lift behavior
    w_lift = params["w_lift"]
    lift_reward = w_lift * carry_height
    
    # Transport behavior: linear gradient to pay for every step of progress
    w_transport = params["w_transport"]
    transport_reward = -w_transport * goal_dist
    
    # Maintenance: bottle upright penalty
    w_tip = params["w_tip"]
    tip_penalty = -w_tip * (1.0 - bottle_up)
    
    total_reward = aim_reward + close_reward + grasp_reward + lift_reward + transport_reward + tip_penalty
    
    reward_dict = {
        "aim_reward": aim_reward,
        "close_reward": close_reward,
        "grasp_reward": grasp_reward,
        "lift_reward": lift_reward,
        "transport_reward": transport_reward,
        "tip_penalty": tip_penalty
    }
    
    return total_reward, reward_dict
