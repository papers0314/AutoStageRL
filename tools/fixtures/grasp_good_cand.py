
import torch
from typing import Tuple, Dict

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
    
    # Compute a proximity factor that is high (~1) when the gripper is very close to the object
    # and decays exponentially as the distance increases. We use a length scale of 0.05m (5cm).
    proximity = torch.exp(-curr_dist / 0.05)
    
    # The gripper action is located at actions[:, 6]. 
    # A negative value commands the gripper to close. We encourage the policy to output 
    # highly negative values when it is close to the object by rewarding the negative of the action.
    grasp_reward = -actions[:, 6] * proximity
    
    # Total reward for the current stage
    total_reward = grasp_reward
    
    reward_dict_with_components = {
        "grasp_reward": grasp_reward
    }
    
    return total_reward, reward_dict_with_components
