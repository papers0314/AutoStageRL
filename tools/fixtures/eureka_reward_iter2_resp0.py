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

    # Gating conditions: gripper is at the cube and closed
    gripper_at_cube = curr_dist < 0.10
    gripper_closed = actions[:, 6] < 0.0
    is_lifting = gripper_at_cube & gripper_closed

    # Cube resting height is roughly 0.025m (half of 0.05m cube)
    # Subtracting 0.025 ensures height progress starts at ~0 when resting on table
    actual_lift = torch.clamp(curr_height - 0.025, min=0.0)

    # 1. Continuous height reward
    # Linearly scaled to ensure consistent gradient across the full range up to success threshold
    height_progress = torch.clamp(actual_lift / lifted_success_threshold, 0.0, 1.0)
    height_reward = height_progress * is_lifting.float()

    # 2. Velocity reward
    # Encourage upward movement when the cube is grasped
    vel_reward = torch.clamp(cube_z_vel, 0.0, 1.0) * is_lifting.float()

    # 3. Intermediate milestone reward
    # Fires when the cube reaches the initial lift threshold to bridge the reward gap
    intermediate_milestone = (curr_height > lifted_init_threshold) & is_lifting
    intermediate_reward = intermediate_milestone.float()

    # 4. Success and sustain bonuses
    # Reward for reaching the full height (sparse) and holding it there
    success_reward = (lifted_object > 0.5).float()
    sustain_reward = (lifted_now > 0.5).float()

    # 5. Anti-drop penalty
    # Penalize opening the gripper once the object has been successfully lifted
    # Avoid using .bool() to ensure TorchScript compatibility
    gripper_opened = actions[:, 6] > 0.0
    anti_drop_penalty = ((lifted_object > 0.5) & gripper_opened).float()

    # Weights for individual reward components
    w_height = params["w_height"]
    w_vel = params["w_vel"]
    w_intermediate = params["w_intermediate"]
    w_success = params["w_success"]
    w_sustain = params["w_sustain"]
    w_anti_drop = -params["w_anti_drop"]

    # Compute total reward
    total_reward = (
        w_height * height_reward +
        w_vel * vel_reward +
        w_intermediate * intermediate_reward +
        w_success * success_reward +
        w_sustain * sustain_reward +
        w_anti_drop * anti_drop_penalty
    )

    # Compile reward components dictionary
    reward_dict = {
        "height_reward": w_height * height_reward,
        "vel_reward": w_vel * vel_reward,
        "intermediate_reward": w_intermediate * intermediate_reward,
        "success_reward": w_success * success_reward,
        "sustain_reward": w_sustain * sustain_reward,
        "anti_drop_penalty": w_anti_drop * anti_drop_penalty
    }

    return total_reward, reward_dict
