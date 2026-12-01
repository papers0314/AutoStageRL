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
    
    # 1. Reach Distance Reward (Progress)
    # Steep enough so that the open-hand value climbs substantially across the approach bands.
    k_reach = params.get("k_reach", 5.0)
    w_reach = params.get("w_reach", 8.0)
    reach_reward = torch.exp(-k_reach * curr_dist)

    # 2. Arm Aim Reward (Action Alignment)
    # Convert vector from end effector to cube into the pelvis yaw frame
    target_vec = cube_pos - ee_pos
    q_w = base_yaw_quat[:, 3:4]
    q_vec = -base_yaw_quat[:, 0:3] # Inverse quaternion vector part
    
    uv = torch.cross(q_vec, target_vec, dim=1)
    uuv = torch.cross(q_vec, uv, dim=1)
    target_vec_local = target_vec + 2.0 * (q_w * uv + uuv)
    
    # actions[:, 0:3] command 0.02 m per step. We identify the ideal step within the [-1, 1] limits.
    action_step_size = params.get("action_step_size", 0.02)
    optimal_arm_action = torch.clamp(target_vec_local / action_step_size, min=-1.0, max=1.0)
    
    # Penalize deviation from optimal arm step.
    arm_aim_reward = -torch.norm(actions[:, 0:3] - optimal_arm_action, dim=1)
    w_aim = params.get("w_aim", 2.0)

    # 3. Grasp / Close Reward
    # Read gripper strictly through closing actions to keep the open-side completely flat.
    close_action = torch.clamp(-actions[:, 6], min=0.0, max=1.0)
    
    # Scale grasp reward by proximity, paying only once the distance drops below 0.03m 
    # to ensure the jaws close only when the cube is properly between them.
    close_dist_threshold = params.get("close_dist_threshold", 0.03)
    close_multiplier = torch.clamp((close_dist_threshold - curr_dist) / close_dist_threshold, min=0.0)
    close_reward = close_action * close_multiplier
    # Increased the weight for near-cube close actions significantly to compensate for stricter threshold
    w_close = params.get("w_close", 16.0) 

    # 4. Contact Force Reward
    # Max force is about 6 N; we keep its weight within 2-3x of the primary proximity terms
    # to avoid encouraging destructive crushing forces.
    force_max = params.get("force_max", 6.0)
    force_reward = torch.clamp(gripper_force / force_max, min=0.0, max=1.0)
    w_force = params.get("w_force", 15.0)

    total_reward = (
        w_reach * reach_reward +
        w_aim * arm_aim_reward +
        w_close * close_reward +
        w_force * force_reward
    )

    reward_dict = {
        "reach_reward": reach_reward,
        "arm_aim_reward": arm_aim_reward,
        "close_reward": close_reward,
        "force_reward": force_reward
    }

    return total_reward, reward_dict
