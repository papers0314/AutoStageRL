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
    
    # ----------------------------------------------------------------------
    # Tunable parameters exposed via params dict
    # ----------------------------------------------------------------------
    w_maintain_grasp = params.get("w_maintain_grasp", 1.0)
    w_open_progress = params.get("w_open_progress", 4.0)
    w_open_vel = params.get("w_open_vel", 2.0)
    w_success = params.get("w_success", 10.0)
    max_force = params.get("max_force", 15.0)
    
    # ----------------------------------------------------------------------
    # 1. Maintain Inherited Skill: Grasping the Handle
    # ----------------------------------------------------------------------
    # The previous stage 'reach_and_grasp' trained the agent to hold the handle.
    # The true certified behavior is actually holding the handle with force 
    # (gripper_force > 0 is only true when jaws are closed AND within 0.04m of handle).
    # Since gripper_force is 0 at the start of the episode before the agent acts,
    # this term evaluates to 0 at rest, perfectly solving the zero_floor issue.
    maintain_grasp_reward = torch.clamp(gripper_force, 0.0, max_force) / max_force
    
    # ----------------------------------------------------------------------
    # 2. Drawer Opening Progress & Velocity
    # ----------------------------------------------------------------------
    # Reward for pulling the drawer open up to the success threshold.
    # It evaluates to 0 at rest (since the drawer starts closed).
    # We leave this term un-gated so it doesn't heavily penalize letting go of the 
    # drawer in later frozen stages where the robot must reach inside.
    open_progress = torch.clamp(drawer_open, 0.0, open_success_threshold) / open_success_threshold
    open_progress_reward = open_progress
    
    # Encourage positive opening velocity, but strictly gated by actually 
    # maintaining the grasp. This enforces the constraint that the robot must pull 
    # the drawer "while strictly maintaining its grasp".
    open_vel_reward = torch.clamp(drawer_vel, 0.0, 1.0) * maintain_grasp_reward
    
    # ----------------------------------------------------------------------
    # 3. Success Bonus
    # ----------------------------------------------------------------------
    # drawer_opened flag: 1.0 when >= open_success_threshold AND properly held.
    # 0 at rest.
    success_bonus = drawer_opened
    
    # ----------------------------------------------------------------------
    # Total Reward and Dictionary Assembly
    # ----------------------------------------------------------------------
    total_reward = (w_maintain_grasp * maintain_grasp_reward +
                    w_open_progress * open_progress_reward +
                    w_open_vel * open_vel_reward +
                    w_success * success_bonus)
                    
    reward_dict = {
        "maintain_grasp_reward": w_maintain_grasp * maintain_grasp_reward,
        "open_progress_reward": w_open_progress * open_progress_reward,
        "open_vel_reward": w_open_vel * open_vel_reward,
        "success_bonus": w_success * success_bonus,
    }
    
    return total_reward, reward_dict
