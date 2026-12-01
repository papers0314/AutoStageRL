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

    # Gate continuous lifting rewards: gripper must be near the cube and closed
    is_grasped = (curr_dist < 0.10) & (actions[:, 6] < 0.0)
    is_grasped_float = is_grasped.float()

    # Continuous height reward: scales linearly to provide a gradient through the full height range
    w_height = params["w_height"]
    height_reward = w_height * is_grasped_float * curr_height

    # Upward velocity reward: encourage upward movement while grasped
    w_z_vel = params["w_z_vel"]
    z_vel_reward = w_z_vel * is_grasped_float * torch.clamp(cube_z_vel, min=0.0, max=1.0)

    # Intermediate milestones: bridge the gap between initial lift and full success
    w_interm = params["w_interm"]
    interm_15 = (curr_height > 0.15).float()
    interm_25 = (curr_height > 0.25).float()
    interm_reward = w_interm * is_grasped_float * (interm_15 + interm_25)

    # Sustained hold reward at the target full height
    w_sustain = params["w_sustain"]
    sustain_reward = w_sustain * lifted_now.float()

    # Anti-drop penalty: penalize opening the gripper once the object has been lifted
    w_anti_drop = -params["w_anti_drop"]
    anti_drop_reward = w_anti_drop * lifted_object.float() * (actions[:, 6] > 0.0).float()

    # Action rate penalty to ensure smooth lifting motion
    w_action_rate = -0.5
    action_rate_reward = w_action_rate * torch.sum(torch.square(actions - last_actions), dim=-1)

    total_reward = height_reward + z_vel_reward + interm_reward + sustain_reward + anti_drop_reward + action_rate_reward

    reward_dict_with_components = {
        "height_reward": height_reward,
        "z_vel_reward": z_vel_reward,
        "interm_reward": interm_reward,
        "sustain_reward": sustain_reward,
        "anti_drop_reward": anti_drop_reward,
        "action_rate_reward": action_rate_reward
    }

    return total_reward, reward_dict_with_components
