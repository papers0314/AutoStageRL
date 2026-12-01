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

    # Tunable parameters for reward terms
    w_dist = params.get("w_dist", 2.0)
    w_force = params.get("w_force", 1.0)
    w_open = params.get("w_open", 50.0)
    w_vel = params.get("w_vel", 5.0)
    w_success = params.get("w_success", 50.0)

    # 1. Inherited skill maintenance: Keep the hand close to the handle and apply grasping force.
    # [FIX: zero_floor] Gate the positive maintenance reward by requiring the agent to actively output
    # a closing command for the gripper jaws (action[6] < 0). This prevents yielding a free positive
    # reward when doing nothing at rest, while still robustly paying for the certified grasping behavior.
    actively_grasping = (actions[:, 6] < 0.0).float()
    
    dist_reward = actively_grasping * w_dist * torch.exp(-15.0 * curr_dist)
    
    # 15 N is typical for a solid hold. Clamped at 1.5x to prevent violent squeezing. 
    # Weight matches proximity constraint.
    force_reward = actively_grasping * w_force * torch.clamp(gripper_force / 15.0, 0.0, 1.5)
    
    grasp_maintenance_reward = dist_reward + force_reward

    # 2. Open drawer task progress
    # [FIX: progress_gradient] Use a direct, strongly-weighted linear term on the exact state variable
    # `drawer_open` to guarantee a substantial and monotonic gradient from the very first step of motion.
    drawer_open_reward = w_open * drawer_open
    
    # Velocity reward to encourage continuous pulling movement
    drawer_vel_reward = w_vel * torch.clamp(drawer_vel, 0.0, 1.0)
    
    # 3. Task Success
    # Strong reward for reaching the threshold while maintaining the hold
    drawer_opened_reward = w_success * drawer_opened

    # Sum up all components
    total_reward = grasp_maintenance_reward + drawer_open_reward + drawer_vel_reward + drawer_opened_reward

    # Populate the reward dictionary
    reward_dict_with_components = {
        "grasp_maintenance_reward": grasp_maintenance_reward,
        "dist_reward": dist_reward,
        "force_reward": force_reward,
        "drawer_open_reward": drawer_open_reward,
        "drawer_vel_reward": drawer_vel_reward,
        "drawer_opened_reward": drawer_opened_reward,
    }

    return total_reward, reward_dict_with_components
