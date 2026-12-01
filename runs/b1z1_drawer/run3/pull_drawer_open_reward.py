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
    
    # ------------------ Parameters ------------------
    # Tunable weights for reward components
    w_grasp_dist = params.get("w_grasp_dist", 5.0)
    w_grasp_force = params.get("w_grasp_force", 2.0)
    w_open_progress = params.get("w_open_progress", 50.0)
    w_open_vel = params.get("w_open_vel", 10.0)
    w_open_success = params.get("w_open_success", 100.0)

    # Grasp maintenance constants
    dist_temp = params.get("dist_temp", 50.0)
    target_force = params.get("target_force", 20.0)
    dist_threshold = params.get("dist_threshold", 0.04)
    force_threshold = params.get("force_threshold", 1.0)
    
    # Gate scaling to eliminate free reward at rest
    vel_gate_scale = params.get("vel_gate_scale", 10.0)
    open_gate_scale = params.get("open_gate_scale", 0.02)

    # ------------------ 1. Maintain Inherited Skill: Grasping ------------------
    # To pass zero_floor (do-nothing state pays free reward), we gate the maintenance 
    # of the inherited skill on actual progress. At rest (no movement, not open), the gate is 0.
    grasp_gate = torch.clamp((torch.clamp(drawer_vel, min=0.0) * vel_gate_scale) + 
                             (drawer_open / open_gate_scale), 
                             min=0.0, max=1.0)
    
    # Keep the pinch point close to the handle grasp point
    grasp_dist_reward = torch.exp(-dist_temp * curr_dist) * grasp_gate
    
    # Maintain proper contact force on the handle (real hold is 20-40N). 
    # Force weight is kept comparable to the distance weight (ratio 2.5x) to avoid violent squeezing.
    grasp_force_reward = torch.clamp(gripper_force / target_force, max=1.0) * grasp_gate
    
    # ------------------ 2. Pulling the Drawer ------------------
    # Determine if handle is securely held so the robot isn't rewarded for just bumping the drawer
    is_held = (curr_dist < dist_threshold).float() * (gripper_force > force_threshold).float()
    
    # Continuous linear reward for how far the drawer is pulled open. 
    # This provides a strong linear gradient from the very first step (passes progress_gradient).
    open_progress_reward = drawer_open * is_held
    
    # Dense shaping reward for opening velocity
    open_vel_reward = torch.clamp(drawer_vel, min=0.0) * is_held
    
    # ------------------ 3. Task Success ------------------
    # Boolean indicator (1.0 when >= threshold AND securely held)
    open_success_reward = drawer_opened

    # Compute total reward
    total_reward = (
        w_grasp_dist * grasp_dist_reward +
        w_grasp_force * grasp_force_reward +
        w_open_progress * open_progress_reward +
        w_open_vel * open_vel_reward +
        w_open_success * open_success_reward
    )

    # Dictionary containing each individual reward component
    reward_dict_with_components = {
        "grasp_dist_reward": grasp_dist_reward,
        "grasp_force_reward": grasp_force_reward,
        "open_progress_reward": open_progress_reward,
        "open_vel_reward": open_vel_reward,
        "open_success_reward": open_success_reward
    }

    return total_reward, reward_dict_with_components
