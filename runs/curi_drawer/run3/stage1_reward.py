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
    
    w_dist_linear = params["w_dist_linear"]
    w_dist_exp = params["w_dist_exp"]
    w_aim = params["w_aim"]
    w_close = params["w_close"]
    w_force = params["w_force"]

    # 1. Distance Rewards: Continuous gradient from far entry down to the handle
    reward_dist_linear = -w_dist_linear * curr_dist
    reward_dist_exp = w_dist_exp * torch.exp(-params["temp_curr_dist"] * curr_dist)
    
    # 2. Arm Aim Reward: Align arm actions with the direction to the handle
    # Rotate the gap vector (world frame) into the base yaw frame using inverse base yaw quaternion
    q_xyz = -base_yaw_quat[:, :3]
    q_w = base_yaw_quat[:, 3:]
    v = handle_pos - ee_pos
    t = params["w_q_xyz"] * torch.cross(q_xyz, v, dim=-1)
    v_yaw = v + q_w * t + torch.cross(q_xyz, t, dim=-1)
    
    # Calculate desired action and penalize deviation (actions span [-1, 1], representing 0.02m step)
    desired_action = torch.clamp(v_yaw / 0.02, -1.0, 1.0)
    reward_aim = -w_aim * torch.norm(actions[:, 0:3] - desired_action, dim=-1)
    
    # 3. Gripper Close Reward: Encourage closing scaled by distance to handle, silent far away
    # This prevents closing the jaws before the handle is fully between them while still growing as it gets closer.
    close_action = (actions[:, 6] < 0.0).float()
    reward_close = w_close * close_action * torch.exp(-params["temp_curr_dist_2"] * curr_dist) * (curr_dist < 0.03).float()
    
    # 4. Gripper Force Reward: Encourage a firm holding force once grasped
    reward_force = w_force * torch.clamp(gripper_force / 8.0, 0.0, 1.0)
    
    total_reward = reward_dist_linear + reward_dist_exp + reward_aim + reward_close + reward_force
    
    reward_dict = {
        "reward_dist_linear": reward_dist_linear,
        "reward_dist_exp": reward_dist_exp,
        "reward_aim": reward_aim,
        "reward_close": reward_close,
        "reward_force": reward_force
    }
    
    return total_reward, reward_dict
