from typing import Tuple, Dict
import math
import torch
from torch import Tensor

@torch.jit.script
def compute_reward_eureka(
    curr_dist: torch.Tensor, curr_height: torch.Tensor, base_obj_dis: torch.Tensor,
    lifted_object: torch.Tensor, lifted_now: torch.Tensor, highest_object: torch.Tensor,
    ee_pos: torch.Tensor, ee_orn: torch.Tensor, base_yaw_quat: torch.Tensor,
    cube_pos: torch.Tensor, robot_base_pos: torch.Tensor, robot_base_vel: torch.Tensor,
    dof_vel: torch.Tensor, actions: torch.Tensor, last_actions: torch.Tensor,
    commands: torch.Tensor, table_heights: torch.Tensor,
    lifted_success_threshold: float, lifted_init_threshold: float,
    base_object_distance_threshold: float, global_step_counter: float,
    ee_forward_dot_cube: torch.Tensor, ee_palm_dot_down: torch.Tensor,
    cube_z_vel: torch.Tensor,
    closest_dist: torch.Tensor, min_base_obj_dis: torch.Tensor,
    gripper_force: torch.Tensor,
    params: Dict[str, float],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    
    # Expose weights to params dict to allow tuning during training
    w_maintain = params.get("w_maintain", 10.0)
    w_lift_action = params.get("w_lift_action", 100.0)
    w_height = params.get("w_height", 400.0)
    w_z_vel = params.get("w_z_vel", 10.0)
    w_lift_success = params.get("w_lift_success", 100.0)
    
    # Boolean tensor indicating if the object is currently held.
    # The condition ensures that the agent only gets rewarded when a firm grasp is established.
    is_held = (curr_dist < 0.06) & (actions[:, 6] < 0.0)
    
    # 1. Inherited skill maintenance: maintain close distance and closed gripper
    # Crucial to retain the grasping behavior learned in the previous frozen phase.
    dist_reward = torch.exp(-10.0 * curr_dist)
    maintain_reward = dist_reward * is_held.float()
    
    # 2. Lift action reward
    # Pay for commanding the gripper target up (Z-axis via actions[:, 2]) while holding the object.
    # We clamp between -1.0 and 1.0 so that moving down is actively penalized, counteracting frozen grasp reward noise.
    action_up = torch.clamp(actions[:, 2], min=-1.0, max=1.0)
    lift_action_reward = is_held.float() * action_up
    
    # 3. Lifting height reward
    # Heavily weighted so that holding the object and gaining height is highly profitable.
    height_reward = torch.clamp(curr_height, min=0.0, max=lifted_success_threshold) * is_held.float()
    
    # 4. Upward velocity reward
    # Grants step-to-step guidance for actively moving the object upwards before success.
    is_below_target = (curr_height < lifted_success_threshold).float()
    z_vel_reward = torch.clamp(cube_z_vel, min=0.0) * is_below_target * is_held.float()
    
    # 5. Lifted success bonus
    # Heavily rewards the agent for meeting all success criteria of this stage.
    lift_success_reward = lifted_now
    
    # Compute total additive reward
    total_reward = (w_maintain * maintain_reward +
                    w_lift_action * lift_action_reward +
                    w_height * height_reward +
                    w_z_vel * z_vel_reward +
                    w_lift_success * lift_success_reward)
    
    # Populate dictionary with individual components for logging
    reward_dict = {
        "maintain_grasp_reward": w_maintain * maintain_reward,
        "lift_action_reward": w_lift_action * lift_action_reward,
        "height_reward": w_height * height_reward,
        "z_vel_reward": w_z_vel * z_vel_reward,
        "lift_success_reward": w_lift_success * lift_success_reward,
    }
    
    return total_reward, reward_dict
