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
    params: Dict[str, float],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    
    # Confirm that the gripper is close to the cube and commanded to be closed
    is_near_cube = (curr_dist < 0.10).float()
    is_gripper_closed = (actions[:, 6] < 0.0).float()
    is_valid_grasp = is_near_cube * is_gripper_closed
    
    # Continuous Height Reward: Progress from initial liftoff to success threshold
    # Using delta from init_threshold prevents unwarranted reward at the trivial rest state
    height_progress = torch.clamp((curr_height - lifted_init_threshold) / (lifted_success_threshold - lifted_init_threshold + 1e-6), min=0.0, max=1.0)
    height_reward = height_progress * is_valid_grasp
    
    # Vertical Velocity Reward: Encourage upward motion of the cube when grasped
    z_vel_reward = torch.clamp(cube_z_vel, min=0.0, max=1.0) * is_valid_grasp
    
    # Intermediate Milestone Reward: Bridge the gap between liftoff and success threshold
    interm_threshold = lifted_init_threshold + params["w_lifted_success_threshold"] * (lifted_success_threshold - lifted_init_threshold)
    interm_reward = (curr_height > interm_threshold).float() * is_valid_grasp
    
    # Success & Sustain Reward: Reward reaching and holding the success threshold
    success_bonus = (curr_height >= lifted_success_threshold).float() * is_valid_grasp
    sustain_reward = lifted_now.float()
    
    # Anti-Drop Penalty: Penalize opening the gripper when the cube is already lifted
    is_gripper_open = (actions[:, 6] >= 0.0).float()
    drop_penalty = is_gripper_open * lifted_object.float()
    
    # Smoothness Penalty
    action_penalty = torch.sum(torch.square(actions - last_actions), dim=-1)
    
    w_height = params["w_height"]
    w_z_vel = params["w_z_vel"]
    w_interm = params["w_interm"]
    w_sustain = params["w_sustain"]
    w_success = params["w_success"]
    w_drop_pen = params["w_drop_pen"]
    w_action_smooth = params["w_action_smooth"]
    
    total_reward = (
        w_height * height_reward +
        w_z_vel * z_vel_reward +
        w_interm * interm_reward +
        w_sustain * sustain_reward +
        w_success * success_bonus -
        w_drop_pen * drop_penalty -
        w_action_smooth * action_penalty
    )
    
    reward_dict = {
        "height_reward": height_reward,
        "z_vel_reward": z_vel_reward,
        "interm_reward": interm_reward,
        "sustain_reward": sustain_reward,
        "success_bonus": success_bonus,
        "drop_penalty": drop_penalty,
        "action_penalty": action_penalty
    }
    
    return total_reward, reward_dict
