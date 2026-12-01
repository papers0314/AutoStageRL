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
    
    w_grasp = params["w_grasp"]
    w_lift = params["w_lift"]

    # Inherited skill: maintain reach and grasp
    # Gated by gripper_closed so it evaluates to 0 when actions are 0 (do-nothing state)
    gripper_closed = (actions[:, 6] < 0.0).float()
    reach_exp = torch.exp(-params["temp_curr_dist"] * curr_dist)
    grasp_reward = reach_exp * gripper_closed
    
    # Current skill: lift object
    # curr_height is 0 at reset, providing an unconditional gradient for lifting
    lift_reward = curr_height

    total_reward = w_grasp * grasp_reward + w_lift * lift_reward

    reward_dict = {
        "grasp_reward": grasp_reward,
        "lift_reward": lift_reward
    }

    return total_reward, reward_dict
