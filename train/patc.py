"""Training-only PPO controller for PARD-CLIP.

PATC observes exponential moving averages of five unweighted objective
families and samples bounded controls for clean, adversarial, and separation
weights, the learning-rate multiplier, and the global MCNI noise ceiling.
The controller is intentionally independent of the CLIP optimizer and is
discarded at inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PATCAction:
    state: torch.Tensor
    raw_action: torch.Tensor
    old_log_prob: torch.Tensor
    clean_weight: float
    adv_weight: float
    sep_weight: float
    lr_multiplier: float
    noise_max: float


class PATCController:
    """Gaussian actor--critic optimized with clipped PPO."""

    LOSS_KEYS = ("clean", "adv", "sep", "mcni", "pres")

    def __init__(
        self,
        *,
        device: torch.device,
        lr: float = 3e-4,
        gamma: float = 0.99,
        clip_eps: float = 0.2,
        rollout_size: int = 20,
        ppo_epochs: int = 4,
        ema_decay: float = 0.9,
        clean_range: tuple[float, float] = (0.2, 2.0),
        adv_range: tuple[float, float] = (1.0, 5.0),
        sep_range: tuple[float, float] = (0.2, 5.0),
        lr_range: tuple[float, float] = (0.5, 2.0),
        noise_range: tuple[float, float] = (0.1 / 255.0, 1.0 / 255.0),
        reward_adv_multiplier: float = 1.0,
        clean_dominance_penalty: float = 0.5,
        control_noise: bool = False,
        fixed_noise_max: float = 1.0 / 255.0,
    ) -> None:
        self.device = device
        self.gamma = gamma
        self.clip_eps = clip_eps
        self.rollout_size = rollout_size
        self.ppo_epochs = ppo_epochs
        self.ema_decay = ema_decay
        self.clean_range = clean_range
        self.adv_range = adv_range
        self.sep_range = sep_range
        self.lr_range = lr_range
        self.noise_range = noise_range
        self.reward_adv_multiplier = reward_adv_multiplier
        self.clean_dominance_penalty = clean_dominance_penalty
        self.control_noise = control_noise
        self.fixed_noise_max = fixed_noise_max
        self.action_dim = 5 if control_noise else 4

        self.actor = nn.Sequential(
            nn.Linear(6, 64),
            nn.Tanh(),
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, self.action_dim),
        ).to(device)
        self.critic = nn.Sequential(
            nn.Linear(6, 64),
            nn.Tanh(),
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        ).to(device)
        self.log_std = nn.Parameter(
            torch.full((self.action_dim,), -1.0, device=device)
        )

        # Start at the midpoint of every interval. The repaired controller uses
        # ranges centered on the static baseline, so its initial policy does
        # not silently weaken MCNI or the optimizer.
        with torch.no_grad():
            nn.init.zeros_(self.actor[-1].weight)
            self.actor[-1].bias.zero_()

        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters())
            + list(self.critic.parameters())
            + [self.log_std],
            lr=lr,
        )
        self.ema: Dict[str, float] = {key: 0.0 for key in self.LOSS_KEYS}
        self.ema_initialized = False
        self.states: list[torch.Tensor] = []
        self.actions: list[torch.Tensor] = []
        self.old_log_probs: list[torch.Tensor] = []
        self.rewards: list[float] = []
        # Credit an action with the losses observed on the following batch.
        # Rewarding it with losses computed before its optimizer update would
        # make the reward effectively independent of the sampled controls.
        self.pending_action: PATCAction | None = None
        self.probe_state: Dict[str, float] | None = None
        self.update_count = 0

    @staticmethod
    def _map(value: torch.Tensor, limits: tuple[float, float]) -> torch.Tensor:
        lower, upper = limits
        return lower + torch.sigmoid(value) * (upper - lower)

    def _state(self, progress: float) -> torch.Tensor:
        if self.probe_state is not None:
            clean_loss = max(self.probe_state.get("clean_loss", 0.0), 0.0)
            adv_loss = max(self.probe_state.get("adv_loss", 0.0), 0.0)
            clean_acc = min(max(
                self.probe_state.get("clean_acc", 0.0) / 100.0, 0.0
            ), 1.0)
            adv_acc = min(max(
                self.probe_state.get("adv_acc", 0.0) / 100.0, 0.0
            ), 1.0)
            values = [
                torch.log1p(torch.tensor(clean_loss)),
                torch.log1p(torch.tensor(adv_loss)),
                torch.tensor(clean_acc),
                torch.tensor(adv_acc),
                torch.tensor(max(clean_acc - adv_acc, 0.0)),
                torch.tensor(min(max(progress, 0.0), 1.0)),
            ]
            return torch.stack(values).to(
                self.device, dtype=torch.float32
            )
        # log1p prevents a single large objective family from saturating the
        # actor while preserving the ordering of the EMA loss statistics.
        values = [
            torch.log1p(torch.tensor(max(self.ema[key], 0.0)))
            for key in self.LOSS_KEYS
        ]
        values.append(torch.tensor(min(max(progress, 0.0), 1.0)))
        return torch.stack(values).to(self.device, dtype=torch.float32)

    def sample(
        self,
        progress: float,
        probe_metrics: Dict[str, float] | None = None,
    ) -> PATCAction:
        if probe_metrics is not None:
            self.probe_state = dict(probe_metrics)
        state = self._state(progress)
        mean = self.actor(state)
        std = self.log_std.exp().clamp(0.05, 1.5)
        distribution = torch.distributions.Normal(mean, std)
        raw_action = distribution.sample()
        old_log_prob = distribution.log_prob(raw_action).sum()

        mapped = [
            self._map(raw_action[0], self.clean_range),
            self._map(raw_action[1], self.adv_range),
            self._map(raw_action[2], self.sep_range),
            self._map(raw_action[3], self.lr_range),
        ]
        noise_max = (
            self._map(raw_action[4], self.noise_range)
            if self.control_noise
            else torch.tensor(self.fixed_noise_max, device=self.device)
        )
        return PATCAction(
            state=state.detach(),
            raw_action=raw_action.detach(),
            old_log_prob=old_log_prob.detach(),
            clean_weight=float(mapped[0].detach()),
            adv_weight=float(mapped[1].detach()),
            sep_weight=float(mapped[2].detach()),
            lr_multiplier=float(mapped[3].detach()),
            noise_max=float(noise_max.detach()),
        )

    def observe_probe_reward(
        self,
        action: PATCAction,
        reward: float,
        probe_metrics: Dict[str, float],
    ) -> Dict[str, float | int | bool]:
        """Record a causal reward measured after one controlled train block."""
        self.probe_state = dict(probe_metrics)
        dominance = max(
            action.clean_weight
            / max(action.adv_weight + action.sep_weight, 1e-8)
            - 1.0,
            0.0,
        )
        adjusted_reward = float(reward) - (
            self.clean_dominance_penalty * dominance
        )
        adjusted_reward = min(max(adjusted_reward, -5.0), 5.0)
        self.states.append(action.state.cpu())
        self.actions.append(action.raw_action.cpu())
        self.old_log_probs.append(action.old_log_prob.cpu())
        self.rewards.append(adjusted_reward)

        updated = False
        update_metrics: Dict[str, float] = {}
        if len(self.rewards) >= self.rollout_size:
            update_metrics = self._ppo_update()
            updated = True
        result: Dict[str, float | int | bool] = {
            "reward": adjusted_reward,
            "observed": True,
            "updated": updated,
            "update_count": self.update_count,
        }
        result.update(update_metrics)
        return result

    def observe(
        self,
        action: PATCAction,
        component_losses: Dict[str, float],
    ) -> Dict[str, float | int | bool]:
        values = {
            key: max(float(component_losses.get(key, 0.0)), 0.0)
            for key in self.LOSS_KEYS
        }
        if not self.ema_initialized:
            self.ema.update(values)
            self.ema_initialized = True

        normalized = {}
        for key in self.LOSS_KEYS:
            baseline = self.ema[key]
            if baseline <= 1e-8:
                baseline = values[key] if values[key] > 0.0 else 1.0
            normalized[key] = values[key] / baseline
        weighted_sum = (
            normalized["clean"]
            + self.reward_adv_multiplier * normalized["adv"]
            + normalized["sep"]
            + normalized["mcni"]
            + normalized["pres"]
        )
        normalizer = 4.0 + self.reward_adv_multiplier
        for key in self.LOSS_KEYS:
            self.ema[key] = (
                self.ema_decay * self.ema[key]
                + (1.0 - self.ema_decay) * values[key]
            )

        credited_action = self.pending_action
        self.pending_action = action
        if credited_action is None:
            return {
                "reward": 0.0,
                "observed": False,
                "updated": False,
                "update_count": self.update_count,
            }

        dominance = max(
            credited_action.clean_weight
            / max(
                credited_action.adv_weight + credited_action.sep_weight,
                1e-8,
            )
            - 1.0,
            0.0,
        )
        reward = (
            -weighted_sum / normalizer
            - self.clean_dominance_penalty * dominance
        )

        self.states.append(credited_action.state.cpu())
        self.actions.append(credited_action.raw_action.cpu())
        self.old_log_probs.append(credited_action.old_log_prob.cpu())
        self.rewards.append(float(reward))

        updated = False
        update_metrics: Dict[str, float] = {}
        if len(self.rewards) >= self.rollout_size:
            update_metrics = self._ppo_update()
            updated = True

        result: Dict[str, float | int | bool] = {
            "reward": float(reward),
            "observed": True,
            "normalized_clean": normalized["clean"],
            "normalized_adv": normalized["adv"],
            "normalized_sep": normalized["sep"],
            "normalized_mcni": normalized["mcni"],
            "normalized_pres": normalized["pres"],
            "updated": updated,
            "update_count": self.update_count,
        }
        result.update(update_metrics)
        return result

    def update_statistics(self, component_losses: Dict[str, float]) -> None:
        """Warm the EMA state without collecting a policy transition."""
        values = {
            key: max(float(component_losses.get(key, 0.0)), 0.0)
            for key in self.LOSS_KEYS
        }
        if not self.ema_initialized:
            self.ema.update(values)
            self.ema_initialized = True
            return
        for key in self.LOSS_KEYS:
            self.ema[key] = (
                self.ema_decay * self.ema[key]
                + (1.0 - self.ema_decay) * values[key]
            )

    def _ppo_update(self) -> Dict[str, float]:
        states = torch.stack(self.states).to(self.device)
        actions = torch.stack(self.actions).to(self.device)
        old_log_probs = torch.stack(self.old_log_probs).to(self.device)

        returns_values = []
        discounted = 0.0
        for reward in reversed(self.rewards):
            discounted = reward + self.gamma * discounted
            returns_values.insert(0, discounted)
        returns = torch.tensor(
            returns_values, dtype=torch.float32, device=self.device
        )
        if returns.numel() > 1:
            returns = (returns - returns.mean()) / (
                returns.std(unbiased=False) + 1e-8
            )

        with torch.no_grad():
            advantages = returns - self.critic(states).squeeze(-1)
            if advantages.numel() > 1:
                advantages = (advantages - advantages.mean()) / (
                    advantages.std(unbiased=False) + 1e-8
                )

        last_policy = torch.zeros((), device=self.device)
        last_value = torch.zeros((), device=self.device)
        for _ in range(self.ppo_epochs):
            mean = self.actor(states)
            std = self.log_std.exp().clamp(0.05, 1.5)
            distribution = torch.distributions.Normal(mean, std)
            new_log_probs = distribution.log_prob(actions).sum(dim=-1)
            ratio = (new_log_probs - old_log_probs).exp()
            surrogate_1 = ratio * advantages
            surrogate_2 = torch.clamp(
                ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps
            ) * advantages
            policy_loss = -torch.minimum(
                surrogate_1, surrogate_2
            ).mean()
            value_loss = F.mse_loss(
                self.critic(states).squeeze(-1), returns
            )
            objective = policy_loss + 0.5 * value_loss

            self.optimizer.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.actor.parameters())
                + list(self.critic.parameters())
                + [self.log_std],
                1.0,
            )
            self.optimizer.step()
            with torch.no_grad():
                self.log_std.clamp_(-3.0, 0.5)
            last_policy = policy_loss.detach()
            last_value = value_loss.detach()

        mean_reward = sum(self.rewards) / max(len(self.rewards), 1)
        self.states.clear()
        self.actions.clear()
        self.old_log_probs.clear()
        self.rewards.clear()
        self.update_count += 1
        return {
            "policy_loss": float(last_policy),
            "value_loss": float(last_value),
            "rollout_reward": float(mean_reward),
        }

    def state_dict(self) -> Dict[str, object]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "log_std": self.log_std.detach().cpu(),
            "optimizer": self.optimizer.state_dict(),
            "ema": dict(self.ema),
            "ema_initialized": self.ema_initialized,
            "probe_state": self.probe_state,
            "update_count": self.update_count,
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        with torch.no_grad():
            self.log_std.copy_(state["log_std"].to(self.device))
        self.optimizer.load_state_dict(state["optimizer"])
        self.ema.update(state.get("ema", {}))
        self.ema_initialized = bool(state.get("ema_initialized", False))
        self.probe_state = state.get("probe_state")
        self.update_count = int(state.get("update_count", 0))
        self.pending_action = None
