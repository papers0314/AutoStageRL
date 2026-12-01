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
    
    # Expose tunable parameters
    w_grasp_dist = params.get("w_grasp_dist", 2.0)
    w_force = params.get("w_force", 1.0)
    w_drawer_open = params.get("w_drawer_open", 15.0)
    w_drawer_opened = params.get("w_drawer_opened", 50.0)
    
    # --- ZERO-FLOOR FIX: Gate inherited skill rewards ---
    # To prevent giving a "free" continuous reward when the agent does nothing at the start state,
    # we softly gate the grasp maintenance rewards on the condition that the drawer is actually 
    # being pulled open (condition false at rest). The gate reaches 1.0 when opened by 1 cm.
    pull_gate = torch.clamp(drawer_open / 0.01, 0.0, 1.0)
    
    # 1. Maintain Inherited Skill: Grasp Handle & Force (Gated)
    # The exponential distance reward and force reward only fully activate once pulling begins.
    grasp_dist_reward = torch.exp(-15.0 * curr_dist) * pull_gate
    
    # Maintain physical contact force on the jaws (a real hold reads about 15 N).
    # Weight kept comparable to proximity to prevent violent squeezing.
    force_reward = torch.clamp(gripper_force / 15.0, 0.0, 1.0) * pull_gate
    
    # 2. Stage Objective: Open Drawer
    # Reward absolute progress of pulling the drawer backward, scaled to the success threshold.
    # Because drawer_open is 0 at rest, this component natively satisfies the zero-floor property
    # while providing an immediate, strong gradient as soon as the drawer moves.
    open_progress = drawer_open / open_success_threshold
    drawer_open_reward = torch.clamp(open_progress, 0.0, 1.5)
    
    # 3. Success Bonus
    # Binary 1.0 when the drawer is open >= threshold AND properly held
    drawer_opened_bonus = drawer_opened
    
    # Aggregate total reward
    total_reward = (w_grasp_dist * grasp_dist_reward +
                    w_force * force_reward +
                    w_drawer_open * drawer_open_reward +
                    w_drawer_opened * drawer_opened_bonus)
    
    # Construct dictionary of individual reward components for logging
    reward_dict = {
        "grasp_dist_reward": grasp_dist_reward * w_grasp_dist,
        "force_reward": force_reward * w_force,
        "drawer_open_reward": drawer_open_reward * w_drawer_open,
        "drawer_opened_bonus": drawer_opened_bonus * w_drawer_opened
    }
    
    return total_reward, reward_dict
