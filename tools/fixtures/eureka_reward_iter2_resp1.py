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

    # Gate for lifting: gripper is near the cube and gripper is closed
    is_grasping = (curr_dist < 0.10) & (actions[:, 6] < 0.0)
    is_grasping_float = is_grasping.float()

    # Continuous height reward
    # Increases linearly from 0 to lifted_success_threshold
    w_height = params["w_height"]
    height_ratio = torch.clamp(curr_height / lifted_success_threshold, 0.0, 1.0)
    height_reward = w_height * height_ratio * is_grasping_float

    # Intermediate milestones
    # Bridging the gap between initial lift and full success
    w_milestones = params["w_milestones"]
    milestone_1 = (curr_height > 0.10).float()
    milestone_2 = (curr_height > 0.20).float()
    milestone_3 = (curr_height > 0.30).float()
    milestone_reward = w_milestones * (milestone_1 + milestone_2 + milestone_3) * is_grasping_float

    # Upward velocity reward
    w_z_vel = 1.0
    z_vel_reward = w_z_vel * torch.clamp(cube_z_vel, 0.0, 1.0) * is_grasping_float

    # Sustained lift success bonus
    w_success = params["w_success"]
    success_reward = w_success * lifted_now.float()

    # Anti-drop penalty: penalize opening the gripper while the object is lifted
    w_drop = -params["w_drop"]
    is_opening = (actions[:, 6] > 0.0).float()
    drop_penalty = w_drop * is_opening * lifted_object.float()

    total_reward = height_reward + milestone_reward + z_vel_reward + success_reward + drop_penalty

    reward_dict_with_components = {
        "height_reward": height_reward,
        "milestone_reward": milestone_reward,
        "z_vel_reward": z_vel_reward,
        "success_reward": success_reward,
        "drop_penalty": drop_penalty
    }

    return total_reward, reward_dict_with_components
