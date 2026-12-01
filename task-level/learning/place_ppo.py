"""PPO for a skill that acts on part of the state space only (place skill, envs/g1d1_carry).

A frozen policy overrides the actions outside the skill's states, but skrl still stores
the learner's own samples there. Those actions were never executed, so their advantages
are unrelated to them and only add variance that uses up grad_norm_clip and the KL
budget. Here the policy loss, the advantage normalisation and the KL are taken over the
owned transitions only. The value function trains on every transition, since GAE
bootstraps through the frozen part.

own_fn() -> bool (num_envs,) is read at act() time, before the env applies the actions.
act_dims: the action dims that act in the owned states. The others still get sampled but
change nothing there, so their noise only enters the ratio and the KL; the log-probability
is taken over act_dims (6 of 10 dims were unused at the goal stance).
"""
import itertools

import torch
import torch.nn as nn
import torch.nn.functional as F
from skrl.agents.torch.ppo import PPO
from skrl.resources.schedulers.torch import KLAdaptiveLR


class OwnedPPO(PPO):
    def __init__(self, *args, own_fn=None, act_dims=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._own_fn = own_fn
        self._cur_own = None
        self._act_dims = list(act_dims) if act_dims is not None else None
        if self.memory is not None:
            self.memory.create_tensor(name="own", size=1, dtype=torch.float32)

    def _log_prob(self, actions):
        dist = self.policy._g_distribution["policy"]
        lp = dist.log_prob(actions)
        if self._act_dims is not None:
            lp = lp[:, self._act_dims]
        return lp.sum(-1, keepdim=True)

    def act(self, states, timestep, timesteps):
        self._cur_own = self._own_fn() if self._own_fn is not None else None
        actions, log_prob, outputs = super().act(states, timestep, timesteps)
        if self._act_dims is not None:
            log_prob = self._log_prob(actions)
            self._current_log_prob = log_prob
        return actions, log_prob, outputs

    def record_transition(self, states, actions, rewards, next_states, terminated, truncated, infos, timestep, timesteps):
        idx = self.memory.memory_index if self.memory is not None else None
        super().record_transition(states, actions, rewards, next_states, terminated, truncated, infos, timestep, timesteps)
        if idx is not None:
            own = self._cur_own if self._cur_own is not None else torch.ones(states.shape[0], device=states.device, dtype=torch.bool)
            self.memory.tensors["own"][idx].copy_(own.float().view(-1, 1))

    def _update(self, timestep, timesteps):
        with torch.no_grad():
            self.value.train(False)
            last_values, _, _ = self.value.act({"states": self._state_preprocessor(self._current_next_states.float())}, role="value")
            self.value.train(True)
        last_values = self._value_preprocessor(last_values, inverse=True)

        values = self.memory.get_tensor_by_name("values")
        rewards = self.memory.get_tensor_by_name("rewards")
        not_dones = self.memory.get_tensor_by_name("terminated").logical_not()
        own = self.memory.get_tensor_by_name("own") > 0.5
        advantage = 0
        advantages = torch.zeros_like(rewards)
        for i in reversed(range(rewards.shape[0])):
            next_values = values[i + 1] if i < rewards.shape[0] - 1 else last_values
            advantage = rewards[i] - values[i] + self._discount_factor * not_dones[i] * (next_values + self._lambda * advantage)
            advantages[i] = advantage
        returns = advantages + values
        n_own = int(own.sum())
        if n_own > 1:
            a = advantages[own]
            advantages = torch.where(own, (advantages - a.mean()) / (a.std() + 1e-8), torch.zeros_like(advantages))
        else:
            advantages = torch.zeros_like(advantages)
        self.track_data("Place / owned fraction", n_own / own.numel())

        self.memory.set_tensor_by_name("values", self._value_preprocessor(values, train=True))
        self.memory.set_tensor_by_name("returns", self._value_preprocessor(returns, train=True))
        self.memory.set_tensor_by_name("advantages", advantages)
        sampled_batches = self.memory.sample_all(names=self._tensors_names + ["own"], mini_batches=self._mini_batches)

        cum_policy, cum_value, cum_entropy = 0.0, 0.0, 0.0
        for epoch in range(self._learning_epochs):
            kl_divergences = []
            for s_states, s_actions, s_log_prob, s_values, s_returns, s_adv, s_own in sampled_batches:
                s_states = self._state_preprocessor(s_states, train=not epoch)
                m = s_own > 0.5
                m_n = m.sum().clamp(min=1)
                _, next_log_prob, _ = self.policy.act({"states": s_states, "taken_actions": s_actions}, role="policy")
                if self._act_dims is not None:
                    next_log_prob = self._log_prob(s_actions)
                with torch.no_grad():
                    ratio = next_log_prob - s_log_prob
                    kl = (((torch.exp(ratio) - 1) - ratio) * m).sum() / m_n
                    if m.any():
                        kl_divergences.append(kl)
                if self._kl_threshold and kl > self._kl_threshold:
                    break
                entropy_loss = -self._entropy_loss_scale * self.policy.get_entropy(role="policy").mean() \
                    if self._entropy_loss_scale else 0
                ratio = torch.exp(next_log_prob - s_log_prob)
                surrogate = s_adv * ratio
                surrogate_clipped = s_adv * torch.clip(ratio, 1.0 - self._ratio_clip, 1.0 + self._ratio_clip)
                policy_loss = -(torch.min(surrogate, surrogate_clipped) * m).sum() / m_n
                predicted_values, _, _ = self.value.act({"states": s_states}, role="value")
                if self._clip_predicted_values:
                    predicted_values = s_values + torch.clip(predicted_values - s_values, min=-self._value_clip, max=self._value_clip)
                value_loss = self._value_loss_scale * F.mse_loss(s_returns, predicted_values)

                self.optimizer.zero_grad()
                (policy_loss + entropy_loss + value_loss).backward()
                if self._grad_norm_clip > 0:
                    params = self.policy.parameters() if self.policy is self.value else \
                        itertools.chain(self.policy.parameters(), self.value.parameters())
                    nn.utils.clip_grad_norm_(params, self._grad_norm_clip)
                self.optimizer.step()
                cum_policy += policy_loss.item()
                cum_value += value_loss.item()
                if self._entropy_loss_scale:
                    cum_entropy += entropy_loss.item()

            # A rollout with no owned transitions has no KL signal; stepping KLAdaptiveLR
            # on zero would raise the lr by lr_factor every such update.
            if self._learning_rate_scheduler and kl_divergences:
                if isinstance(self.scheduler, KLAdaptiveLR):
                    self.scheduler.step(torch.tensor(kl_divergences).mean())
                else:
                    self.scheduler.step()

        n = self._learning_epochs * self._mini_batches
        self.track_data("Loss / Policy loss", cum_policy / n)
        self.track_data("Loss / Value loss", cum_value / n)
        if self._entropy_loss_scale:
            self.track_data("Loss / Entropy loss", cum_entropy / n)
        if self._learning_rate_scheduler:
            self.track_data("Learning / Learning rate", self.scheduler.get_last_lr()[0])
