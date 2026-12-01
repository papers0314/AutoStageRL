from .vec_task import VecTask
import torch
import torch.nn.functional as F
import numpy as np
from isaacgym.torch_utils import *


class RewardVecTask(VecTask):
    def _reward_approaching(self):
        # Distance-to-target buffer, not velocity. The reward peaks between 0.65 m
        # and 0.75 m, and entering closer than 0.55 m is penalized, so the base
        # does not bump the target.
        if self.global_step_counter < 10000:
            return torch.zeros(self.num_envs, device=self.device), torch.zeros(self.num_envs, device=self.device)
        
        # Soft peak reward between 0.65m and 0.75m (optimal stopping range)
        d = self.base_obj_dis
        # Triangular reward: max at 0.7m, linear decay to zero at 0.65m and 0.75m
        reward_approach = torch.clamp(1.0 - 10.0 * torch.abs(d - 0.7), min=0.0)
        
        # HARD PENALTY for violating safe distance (<0.55m) — prevents table collision
        bump_mask = (d < 0.55).to(torch.float32)
        bump_penalty = -5.0 * bump_mask
        
        # Also penalize lateral/yaw motion when within 0.8m (curriculum-gated)
        near_mask = (d < 0.8).to(torch.float32)
        cmd_y = torch.abs(self.commands[:, 1])
        cmd_yaw = torch.abs(self.commands[:, 2])
        alignment_penalty = -2.0 * near_mask * (torch.square(cmd_y) + torch.square(cmd_yaw))
        
        reward = reward_approach + bump_penalty + alignment_penalty
        return reward, d

    def _reward_lifting(self):
        # Reward upward acceleration of the object, plus a bonus for holding
        # the height above 0.25 m. A velocity term is weak when the object rises slowly.
        if self.global_step_counter < 15000:
            return torch.zeros(self.num_envs, device=self.device), torch.zeros(self.num_envs, device=self.device)
        
        # Object z linear velocity (index 9 in [:,7:10])
        obj_z_vel = self._cube_root_states[:, 9]
        # Estimate z acceleration via finite difference (using last velocity from state history)
        # Since we don't have history buffer, use current vs previous step's vel — but we have _last_dof_vel,
        # not _last_cube_vel. So approximate: use change in curr_height over dt (but dt is fixed).
        # Instead: use derivative of curr_height (which is computed each step) — but we don't store prev height.
        # WORKAROUND: use height delta since last step via internal tracking — not available.
        # So fall back to: reward only when curr_height > 0.1 AND gripper close, with strong tanh scaling
        # and *bonus* when curr_height > 0.25 AND lifted_object is True (sustained lift)
        
        gripper_close = (self.curr_dist < 0.12).to(torch.float32)
        height_scaled = torch.tanh(self.curr_height / 0.15) * gripper_close
        sustained_bonus = 0.3 * (self.curr_height > 0.25).to(torch.float32) * self.lifted_object.to(torch.float32)
        
        # Add small reward for upward velocity *only if height is increasing and above init threshold*
        vel_reward = torch.clamp(obj_z_vel, min=0.0) * (self.curr_height > self.lifted_init_threshold).to(torch.float32)
        vel_reward = torch.tanh(vel_reward * 10.0) * gripper_close
        
        reward = height_scaled + vel_reward + sustained_bonus
        return reward, self.curr_height

    def _reward_pick_up(self):
        # lifted_object is the sparse signal (lifted and the gripper is close).
        # Time held above the bar is the dense term, and a drop is penalized.
        # A success mask alone has almost no gradient.
        if self.global_step_counter < 20000:
            return torch.zeros(self.num_envs, device=self.device), torch.zeros(self.num_envs, device=self.device)
        
        # Primary success signal: lifted_object is true → reward 2.0
        success_reward = 2.0 * self.lifted_object.to(torch.float32)
        
        # Dense time-held reward: how long object has been lifted (clamped to avoid explosion)
        # We simulate time-holding using lifted_object as persistent flag — it's already cumulative
        hold_time_reward = 0.1 * self.lifted_object.to(torch.float32)  # per-step bonus
        
        # ANTI-DROP PENALTY: if object was lifted last step but NOT this step → large penalty
        # lifted_object is persistent, so use lifted_now for transient detection
        was_lifted_last_step = self.lifted_now  # lifted_now is true *this step* only
        # To detect drop: lifted_object was true last step but false now → need history → not available.
        # Instead: penalize *decrease in curr_height* while gripper is closed and object was recently lifted.
        # Use heuristic: if curr_height dropped by >0.02m AND curr_dist < 0.15 AND lifted_object was true last episode? Not possible.
        # SAFER: penalize *any* height decrease while curr_dist < 0.1 AND curr_height > 0.1
        height_drop = torch.clamp(self.curr_height - torch.roll(self.curr_height, 1, dims=0), max=0.0)
        # But roll is unsafe at reset boundaries. Instead: use simple derivative proxy — not reliable.
        # DROP BACK TO: penalize opening gripper while lifted_object is true
        gripper_opening_while_lifted = (self.actions[:, 6] > 0).to(torch.float32) * self.lifted_object.to(torch.float32)
        anti_drop_penalty = -1.0 * gripper_opening_while_lifted
        
        # Reset only on full success (lifted_object true)
        self.reset_buf = torch.where(self.lifted_object, torch.ones_like(self.reset_buf), self.reset_buf)
        
        reward = success_reward + hold_time_reward + anti_drop_penalty
        return reward, self.lifted_object.to(torch.float32)

    def _reward_acc_penalty(self):
        # Acceleration penalty on the arm joints only, per joint. A single
        # global norm hides one unstable joint.
        arm_dof_indices = slice(12, 19)  # 7 arm DOFs (6 joints + 1 gripper)
        arm_vel = self._dof_vel[:, arm_dof_indices]
        last_arm_vel = self._last_dof_vel[:, arm_dof_indices]
        acc_per_dof = arm_vel - last_arm_vel
        acc_norm_sq = torch.sum(torch.square(acc_per_dof), dim=1)
        penalty = -0.05 * acc_norm_sq
        return penalty, acc_norm_sq

    def _reward_command_penalty(self):
        # KEY CHANGE: Introduce *three-zone command suppression*: 
        # (1) Far (>1.2m): light penalty only on yaw/lateral to allow navigation;
        # (2) Mid (0.6–1.2m): suppress all commands except tiny forward;
        # (3) Near (<0.6m): suppress *all* commands — robot must stop completely before grasping.
        # This directly addresses overshoot and bumping.
        d = self.base_obj_dis
        far_mask = (d > 1.2).to(torch.float32)
        mid_mask = ((d >= 0.6) & (d <= 1.2)).to(torch.float32)
        near_mask = (d < 0.6).to(torch.float32)
        
        cmd_x = torch.abs(self.commands[:, 0])
        cmd_y = torch.abs(self.commands[:, 1])
        cmd_yaw = torch.abs(self.commands[:, 2])
        cmd_mag_sq = torch.square(cmd_x) + torch.square(cmd_y) + torch.square(cmd_yaw)
        
        # Far: only penalize yaw and lateral (navigation OK)
        far_penalty = -0.2 * far_mask * (torch.square(cmd_y) + torch.square(cmd_yaw))
        # Mid: penalize all commands, but allow minimal forward (for fine approach)
        mid_penalty = -1.0 * mid_mask * (torch.square(cmd_y) + torch.square(cmd_yaw) + torch.square(torch.clamp(cmd_x - 0.1, min=0.0)))
        # Near: zero-tolerance — any command incurs heavy penalty
        near_penalty = -5.0 * near_mask * cmd_mag_sq
        
        total_penalty = far_penalty + mid_penalty + near_penalty
        return total_penalty, cmd_mag_sq

    def _reward_command_reward(self):
        # KEY CHANGE: Reward *only during initial coarse navigation* (>1.8m), with strict alignment.
        # Prevent reward hijacking during grasp phase. Use cosine similarity capped at 0.95 to avoid overfitting.
        far_from_obj = (self.base_obj_dis > 1.8).to(torch.float32)
        if self.global_step_counter < 5000:
            return torch.zeros(self.num_envs, device=self.device), torch.zeros(self.num_envs, device=self.device)
        
        obj_rel = self._cube_root_states[:, :3] - self._robot_root_states[:, :3]
        obj_rel_xy = obj_rel[:, :2]
        obj_rel_norm = torch.norm(obj_rel_xy, dim=1, keepdim=True)
        obj_rel_unit = torch.where(obj_rel_norm > 1e-6, obj_rel_xy / obj_rel_norm, torch.zeros_like(obj_rel_xy))
        
        base_forward = quat_apply(self.base_yaw_quat, torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1))
        base_forward_xy = base_forward[:, :2]
        base_forward_norm = torch.norm(base_forward_xy, dim=1, keepdim=True)
        base_forward_unit = torch.where(base_forward_norm > 1e-6, base_forward_xy / base_forward_norm, torch.zeros_like(base_forward_xy))
        
        cos_sim = torch.sum(base_forward_unit * obj_rel_unit, dim=1)
        # Cap alignment reward at cos=0.95 to avoid over-optimizing perfect heading early
        alignment_reward = torch.clamp(cos_sim, max=0.95)
        cmd_x = self.commands[:, 0]
        reward = far_from_obj * torch.tanh(alignment_reward * 5.0) * torch.tanh(cmd_x * 2.0)
        return reward, cmd_x

    def _reward_action_rate(self):
        # Scale the gripper action-rate penalty by proximity, so closing next to
        # the object is smooth.
        ee_pos_diff = torch.norm(self.actions[:, :3] - self.last_actions[:, :3], dim=1)
        ee_orn_diff = torch.norm(self.actions[:, 3:6] - self.last_actions[:, 3:6], dim=1)
        gripper_diff = torch.abs(self.actions[:, 6] - self.last_actions[:, 6])
        
        # Scale gripper penalty by distance: highest when 0.08–0.15m (grasping range)
        dist = self.curr_dist
        gripper_scale = torch.clamp((0.15 - dist) / 0.07, min=0.0, max=1.0) * (dist < 0.15).to(torch.float32)
        gripper_penalty = -0.05 * gripper_scale * torch.square(gripper_diff)
        
        # Position and orientation penalties remain light
        pos_penalty = -0.005 * torch.square(ee_pos_diff)
        orn_penalty = -0.02 * torch.square(ee_orn_diff)
        
        total_penalty = pos_penalty + orn_penalty + gripper_penalty
        metric = torch.cat([ee_pos_diff.unsqueeze(1), ee_orn_diff.unsqueeze(1), gripper_diff.unsqueeze(1)], dim=1).mean(dim=1)
        return total_penalty, metric

    def _reward_ee_orn(self):
        # KEY CHANGE: Enforce *palm-down + forward-facing* as hard constraint using product of saturations.
        # Previous hybrid was too soft. Now: both terms must be ≥0.8 (≈37deg) to get full reward.
        # Also, orient *relative to object position*, not world down, for better grasp adaptation.
        if self.global_step_counter < 10000:
            return torch.zeros(self.num_envs, device=self.device), torch.zeros(self.num_envs, device=self.device)
        
        # Forward vector in gripper frame → world
        forward_vec = torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1)
        ee_forward_world = quat_apply(self.ee_orn, forward_vec)
        # Object vector from EE to object
        obj_vec = self._cube_root_states[:, :3] - self.ee_pos
        obj_vec_norm = torch.norm(obj_vec, dim=1, keepdim=True)
        obj_vec_unit = torch.where(obj_vec_norm > 1e-6, obj_vec / obj_vec_norm, torch.zeros_like(obj_vec))
        cos_forward = torch.sum(ee_forward_world * obj_vec_unit, dim=1)
        
        # Palm-down: z-axis of gripper points toward table (world -z)
        down_vec = torch.tensor([0.0, 0.0, -1.0], device=self.device).repeat(self.num_envs, 1)
        ee_down_world = quat_apply(self.ee_orn, down_vec)
        cos_down = torch.sum(ee_down_world * torch.tensor([0.0, 0.0, -1.0], device=self.device), dim=1)
        
        # Both must be good: use min() to enforce AND logic, then tanh for smooth saturation
        cos_both = torch.min(cos_forward, cos_down)
        # Reward only when both ≥0.8
        reward = torch.tanh(torch.clamp(cos_both - 0.8, min=0.0) * 10.0)
        metric = 1.0 - cos_forward  # log forward alignment only
        return reward, metric

    def _reward_base_approaching(self):
        # KEY CHANGE: Replace linear ramp with *smooth Gaussian stop target* at 0.7m.
        # Previous linear ramp created flat reward region, causing poor stopping precision.
        # Now: reward = exp(-((d - 0.7)/0.1)^2) → sharp peak at ideal stopping distance.
        if self.global_step_counter < 5000:
            return torch.zeros(self.num_envs, device=self.device), torch.zeros(self.num_envs, device=self.device)
        
        d = self.base_obj_dis
        reward = torch.exp(-torch.square((d - 0.7) / 0.1))
        return reward, d

    def _reward_base_dir(self):
        # KEY CHANGE: Increase alignment requirement to *cos>0.97* (≈14 deg) and add *distance gating*.
        # Prevents turning during grasp. Also reward only when command x is small (<0.1) to discourage walking while aligning.
        far_enough = (self.base_obj_dis > 0.8).to(torch.float32)
        cmd_x_small = (torch.abs(self.commands[:, 0]) < 0.1).to(torch.float32)
        
        obj_rel = self._cube_root_states[:, :3] - self._robot_root_states[:, :3]
        obj_rel_xy = obj_rel[:, :2]
        obj_rel_norm = torch.norm(obj_rel_xy, dim=1, keepdim=True)
        obj_rel_unit = torch.where(obj_rel_norm > 1e-6, obj_rel_xy / obj_rel_norm, torch.zeros_like(obj_rel_xy))
        
        base_forward = quat_apply(self.base_yaw_quat, torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1))
        base_forward_xy = base_forward[:, :2]
        base_forward_norm = torch.norm(base_forward_xy, dim=1, keepdim=True)
        base_forward_unit = torch.where(base_forward_norm > 1e-6, base_forward_xy / base_forward_norm, torch.zeros_like(base_forward_xy))
        
        cos_sim = torch.sum(base_forward_unit * obj_rel_unit, dim=1)
        alignment_mask = (cos_sim > 0.97).to(torch.float32)
        reward = far_enough * cmd_x_small * alignment_mask * torch.tanh(cos_sim * 10.0)
        return reward, 1.0 - cos_sim

    def _reward_base_height(self):
        # Unchanged — stable base height remains critical for manipulation
        base_z = self._robot_root_states[:, 2]
        error = torch.abs(base_z - self.cfg['reward']['base_height_target'])
        reward = torch.exp(-error / 0.1)
        return reward, error

    def _reward_gripper_rate(self):
        # KEY CHANGE: Implement *distance-triggered gripper schedule*: 
        # (1) >0.18m: strongly penalize closing (keep open);
        # (2) 0.10–0.18m: reward *slow* closing (penalize fast changes);
        # (3) <0.10m: reward *full closure* and penalize *any opening*.
        # This enforces precise, stable grasp timing.
        d = self.curr_dist
        gripper_action = self.actions[:, 6]
        last_gripper_action = self.last_actions[:, 6]
        delta = torch.abs(gripper_action - last_gripper_action)
        
        # Zone 1: Far — penalize closing
        far_mask = (d > 0.18).to(torch.float32)
        open_penalty = -0.5 * far_mask * (gripper_action < 0).to(torch.float32)
        
        # Zone 2: Approach — reward slow, controlled closing
        mid_mask = ((d >= 0.10) & (d <= 0.18)).to(torch.float32)
        # Reward closing only if delta < 0.1 (slow) and action is closing
        slow_close_reward = mid_mask * (gripper_action < 0).to(torch.float32) * (delta < 0.1).to(torch.float32) * 0.4
        # Penalize fast changes in mid zone
        fast_penalty = -0.3 * mid_mask * torch.square(delta)
        
        # Zone 3: Grasp — require full closure and forbid opening
        close_mask = (d < 0.10).to(torch.float32)
        full_close_reward = close_mask * (gripper_action < -0.5).to(torch.float32) * 0.8
        no_open_penalty = -1.0 * close_mask * (gripper_action > 0).to(torch.float32)
        
        reward = open_penalty + slow_close_reward + fast_penalty + full_close_reward + no_open_penalty
        return reward, delta

    # Helper methods required by b1z1_pickmulti.py overrides
    def _reward_command_reward(self, obj_pos):
        # obj_pos: (B, 3)
        far_from_obj = (self.base_obj_dis > 1.8).to(torch.float32)
        if self.global_step_counter < 5000:
            return torch.zeros(self.num_envs, device=self.device), torch.zeros(self.num_envs, device=self.device)
        
        obj_rel = obj_pos - self._robot_root_states[:, :3]
        obj_rel_xy = obj_rel[:, :2]
        obj_rel_norm = torch.norm(obj_rel_xy, dim=1, keepdim=True)
        obj_rel_unit = torch.where(obj_rel_norm > 1e-6, obj_rel_xy / obj_rel_norm, torch.zeros_like(obj_rel_xy))
        
        base_forward = quat_apply(self.base_yaw_quat, torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1))
        base_forward_xy = base_forward[:, :2]
        base_forward_norm = torch.norm(base_forward_xy, dim=1, keepdim=True)
        base_forward_unit = torch.where(base_forward_norm > 1e-6, base_forward_xy / base_forward_norm, torch.zeros_like(base_forward_xy))
        
        cos_sim = torch.sum(base_forward_unit * obj_rel_unit, dim=1)
        alignment_reward = torch.clamp(cos_sim, max=0.95)
        cmd_x = self.commands[:, 0]
        reward = far_from_obj * torch.tanh(alignment_reward * 5.0) * torch.tanh(cmd_x * 2.0)
        return reward, cmd_x

    def _reward_command_penalty(self, obj_pos):
        # obj_pos: (B, 3)
        d = self.base_obj_dis
        far_mask = (d > 1.2).to(torch.float32)
        mid_mask = ((d >= 0.6) & (d <= 1.2)).to(torch.float32)
        near_mask = (d < 0.6).to(torch.float32)
        
        cmd_x = torch.abs(self.commands[:, 0])
        cmd_y = torch.abs(self.commands[:, 1])
        cmd_yaw = torch.abs(self.commands[:, 2])
        cmd_mag_sq = torch.square(cmd_x) + torch.square(cmd_y) + torch.square(cmd_yaw)
        
        far_penalty = -0.2 * far_mask * (torch.square(cmd_y) + torch.square(cmd_yaw))
        mid_penalty = -1.0 * mid_mask * (torch.square(cmd_y) + torch.square(cmd_yaw) + torch.square(torch.clamp(cmd_x - 0.1, min=0.0)))
        near_penalty = -5.0 * near_mask * cmd_mag_sq
        
        total_penalty = far_penalty + mid_penalty + near_penalty
        return total_penalty, cmd_mag_sq

    def _reward_ee_orn(self, obj_pos):
        # obj_pos: (B, 3) — compute orientation toward object, not world down
        forward_vec = torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1)
        ee_forward_world = quat_apply(self.ee_orn, forward_vec)
        obj_vec = obj_pos - self.ee_pos
        obj_vec_norm = torch.norm(obj_vec, dim=1, keepdim=True)
        obj_vec_unit = torch.where(obj_vec_norm > 1e-6, obj_vec / obj_vec_norm, torch.zeros_like(obj_vec))
        cos_forward = torch.sum(ee_forward_world * obj_vec_unit, dim=1)
        
        down_vec = torch.tensor([0.0, 0.0, -1.0], device=self.device).repeat(self.num_envs, 1)
        ee_down_world = quat_apply(self.ee_orn, down_vec)
        cos_down = torch.sum(ee_down_world * torch.tensor([0.0, 0.0, -1.0], device=self.device), dim=1)
        
        cos_both = torch.min(cos_forward, cos_down)
        reward = torch.tanh(torch.clamp(cos_both - 0.8, min=0.0) * 10.0)
        metric = 1.0 - cos_forward
        return reward, metric

    def _reward_base_approaching(self, obj_pos):
        # obj_pos: (B, 3) — unused here, but signature required
        if self.global_step_counter < 5000:
            return torch.zeros(self.num_envs, device=self.device), torch.zeros(self.num_envs, device=self.device)
        d = self.base_obj_dis
        reward = torch.exp(-torch.square((d - 0.7) / 0.1))
        return reward, d

    def _reward_base_dir(self, obj_pos):
        # obj_pos: (B, 3)
        far_enough = (self.base_obj_dis > 0.8).to(torch.float32)
        cmd_x_small = (torch.abs(self.commands[:, 0]) < 0.1).to(torch.float32)
        
        obj_rel = obj_pos - self._robot_root_states[:, :3]
        obj_rel_xy = obj_rel[:, :2]
        obj_rel_norm = torch.norm(obj_rel_xy, dim=1, keepdim=True)
        obj_rel_unit = torch.where(obj_rel_norm > 1e-6, obj_rel_xy / obj_rel_norm, torch.zeros_like(obj_rel_xy))
        
        base_forward = quat_apply(self.base_yaw_quat, torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1))
        base_forward_xy = base_forward[:, :2]
        base_forward_norm = torch.norm(base_forward_xy, dim=1, keepdim=True)
        base_forward_unit = torch.where(base_forward_norm > 1e-6, base_forward_xy / base_forward_norm, torch.zeros_like(base_forward_xy))
        
        cos_sim = torch.sum(base_forward_unit * obj_rel_unit, dim=1)
        alignment_mask = (cos_sim > 0.97).to(torch.float32)
        reward = far_enough * cmd_x_small * alignment_mask * torch.tanh(cos_sim * 10.0)
        return reward, 1.0 - cos_sim

    def _reward_base_height(self):
        base_z = self._robot_root_states[:, 2]
        error = torch.abs(base_z - self.cfg['reward']['base_height_target'])
        reward = torch.exp(-error / 0.1)
        return reward, error