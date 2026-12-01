import torch
from isaacgym.torch_utils import *

class ManipLoco_rewards:
    def __init__(self, env):
        self.env = env

    def load_env(self, env):
        self.env = env
    
    # -------------B2 Gait Control Rewards----------------
    def _reward_tracking_contacts_shaped_force(self):
        if not self.env.cfg.env.observe_gait_commands:
            return 0,0
        foot_forces = torch.norm(self.env.contact_forces[:, self.env.feet_indices, :], dim=-1)
        desired_contact = self.env.desired_contact_states

        reward = 0
        for i in range(4):
            reward += - (1 - desired_contact[:, i]) * (
                        1 - torch.exp(-1 * foot_forces[:, i] ** 2 / self.env.cfg.rewards.gait_force_sigma))
        
        cmd_stop_flag = ~self.env._get_walking_cmd_mask()
        reward[cmd_stop_flag] = 0
        return reward / 4, reward / 4

    def _reward_tracking_contacts_shaped_vel(self):
        if not self.env.cfg.env.observe_gait_commands:
            return 0,0
        foot_velocities = torch.norm(self.env.foot_velocities, dim=2).view(self.env.num_envs, -1)
        desired_contact = self.env.desired_contact_states
        reward = 0
        for i in range(4):
            reward += - (desired_contact[:, i] * (
                        1 - torch.exp(-1 * foot_velocities[:, i] ** 2 / self.env.cfg.rewards.gait_vel_sigma)))
        cmd_stop_flag = ~self.env._get_walking_cmd_mask()
        reward[cmd_stop_flag] = 0
        
        return reward / 4, reward / 4

    def _reward_feet_air_time(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        first_contact = (self.env.feet_air_time > 0.) * self.env.foot_contacts_from_sensor  #self.env.contact_filt
        self.env.feet_air_time += self.env.dt

        if self.env.cfg.rewards.feet_aritime_allfeet:
            # rew_airTime = torch.sum((self.env.feet_air_time - 0.5) * first_contact, dim=1)
            rew_airTime = torch.sum((self.env.feet_air_time - 1.0) * first_contact, dim=1)
        else:
            # rew_airTime = torch.sum((self.env.feet_air_time[:, :2] - 0.5) * first_contact[:, :2], dim=1)
            rew_airTime = torch.sum((self.env.feet_air_time[:, :2] - 1.0) * first_contact[:, :2], dim=1)
        
        rew_airTime *= self.env._get_walking_cmd_mask()  # reward for stepping for any of the 3 motions
        
        self.env.feet_air_time *= ~ self.env.foot_contacts_from_sensor  #self.env.contact_filt
        return rew_airTime, -rew_airTime
    
    def _reward_feet_height(self):
        feet_height_tracking = self.env.cfg.rewards.feet_height_target

        if self.env.cfg.rewards.feet_height_allfeet:
            feet_height = self.env.rigid_body_state[:, self.env.feet_indices, 2] # All feet
        else:
            feet_height = self.env.rigid_body_state[:, self.env.feet_indices[:2], 2] # Only front feet

        rew = torch.clamp(torch.norm(feet_height, dim=-1) - feet_height_tracking, max=0)
        cmd_stop_flag = ~self.env._get_walking_cmd_mask()
        rew[cmd_stop_flag] = 0
        return rew, rew


    # -------------B2: Reward functions----------------
    def _reward_tracking_ang_vel(self):
        ang_vel_error = torch.square(self.env.commands[:, 2] - self.env.base_ang_vel[:, 2])
        return torch.exp(-ang_vel_error/self.env.cfg.rewards.tracking_sigma), ang_vel_error
    
    def _reward_tracking_lin_vel(self):
        # Tracking of linear velocity commands (xy axes)
        lin_vel_error = torch.sum(torch.square(self.env.commands[:, :2] - self.env.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-lin_vel_error/self.env.cfg.rewards.tracking_sigma), lin_vel_error

    def _reward_torques(self):
        # Penalize torques
        torque = torch.sum(torch.square(self.env.torques), dim=1)
        return torque, torque
    
    def _reward_delta_torques(self):
        rew = torch.sum(torch.square(self.env.torques - self.env.last_torques)[:, :12], dim=1)
        return rew, rew

    def _reward_dof_acc(self):
        rew = torch.sum(torch.square((self.env.last_dof_vel - self.env.dof_vel)[:, :12] / self.env.dt), dim=1)
        return rew, rew
    
    def _reward_action_rate(self):
        action_rate = torch.sum(torch.square(self.env.last_actions[:, :12] - self.env.actions[:, :12]), dim=1)
        return action_rate, action_rate
    
    def _reward_dof_pos_limits(self):
        out_of_limits = -(self.env.dof_pos - 0.9*self.env.dof_pos_limits[:, 0]).clip(max=0.) # lower limit
        out_of_limits += (self.env.dof_pos - 0.9*self.env.dof_pos_limits[:, 1]).clip(min=0.) # upper limit
        rew = torch.sum(out_of_limits[:, :12], dim=1)
        return rew, -rew
    
    def _reward_collision(self):
        rew = torch.sum(1.*(torch.norm(self.env.contact_forces[:, self.env.penalized_contact_indices, :], dim=-1) > 0.1), dim=1)
        return rew, -rew
    
    def _reward_alive(self):
        return 1., -1.


    def _reward_hip_pos(self):
        rew = torch.sum(torch.square(self.env.dof_pos[:, self.env.hip_indices] - self.env.default_dof_pos[self.env.hip_indices]), dim=1)
        return rew, rew

    def _reward_feet_jerk(self):
        if not hasattr(self, "last_contact_forces"):            
            result = torch.zeros(self.env.num_envs).to(self.env.device)
        else:
            result = torch.sum(torch.norm(self.env.force_sensor_tensor - self.env.last_contact_forces, dim=-1), dim=-1)
        
        self.env.last_contact_forces = self.env.force_sensor_tensor.clone()
        result[self.env.episode_length_buf<50] = 0.
        return result, result
    
    def _reward_feet_drag(self):
        feet_xyz_vel = torch.abs(self.env.rigid_body_state[:, self.env.feet_indices, 7:10]).sum(dim=-1)
        dragging_vel = self.env.foot_contacts_from_sensor * feet_xyz_vel
        rew = dragging_vel.sum(dim=-1)
        return rew, -rew
    
    
    def _reward_base_height(self):
        # Penalize base height away from target
        base_height = torch.mean(self.env.root_states[:, 2].unsqueeze(1), dim=1)
        return torch.abs(base_height - self.env.cfg.rewards.base_height_target), base_height

    # -------------Z1: Reward functions----------------

    def _reward_tracking_ee_world(self):
        ee_pos_error = torch.sum(torch.abs(self.env.ee_pos - self.env.curr_ee_goal_cart_world), dim=1)
        rew = torch.exp(-ee_pos_error/self.env.cfg.rewards.tracking_ee_sigma * 2)
        return rew, ee_pos_error

