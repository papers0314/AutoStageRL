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
    
    w_gripper_close = 0.5
    w_lift = params["w_lift"]
    w_highest = params["w_highest"]
    w_lifted = params["w_lifted"]

    # Encourage closing the gripper (negative action values)
    gripper_action = actions[:, 6]
    gripper_close_reward = w_gripper_close * (0.0 - gripper_action)

    # Reward current object height to encourage lifting and holding
    lift_reward = w_lift * curr_height

    # Reward banked highest height to encourage exploring new heights
    highest_reward = w_highest * highest_object

    # Bonus for reaching the target success height
    lifted_reward = w_lifted * lifted_now.float()

    total_reward = gripper_close_reward + lift_reward + highest_reward + lifted_reward
    
    reward_dict = {
        "gripper_close_reward": gripper_close_reward,
        "lift_reward": lift_reward,
        "highest_reward": highest_reward,
        "lifted_reward": lifted_reward,
    }
    
    return total_reward, reward_dict
