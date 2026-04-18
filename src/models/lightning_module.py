from __future__ import annotations

from typing import Any

import torch

from src.models.routing_policy import RoutingPolicy
from src.routing.baselines import route_length

try:
    import lightning as L
except ImportError:  # pragma: no cover - depends on optional extra
    L = None


if L is not None:

    class ReinforceRoutingModule(L.LightningModule):
        def __init__(
            self,
            policy: RoutingPolicy,
            learning_rate: float = 3e-4,
            weight_decay: float = 1e-6,
            entropy_coef: float = 0.01,
            rollouts_per_instance: int = 4,
        ) -> None:
            super().__init__()
            self.policy = policy
            self.learning_rate = learning_rate
            self.weight_decay = weight_decay
            self.entropy_coef = entropy_coef
            self.rollouts_per_instance = rollouts_per_instance
            self.save_hyperparameters(ignore=["policy"])

        def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
            return self._shared_step(batch, "train")

        def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
            return self._shared_step(batch, "val")

        def configure_optimizers(self):
            return torch.optim.Adam(
                self.policy.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )

        def _shared_step(self, batch: dict[str, torch.Tensor], prefix: str) -> torch.Tensor:
            coords = batch["coords"].float()
            distances = batch["distance_matrix"].float()
            start_idx = batch["start_idx"].long()
            rewards = []
            log_prob_sums = []
            entropies = []
            lengths = []
            for _ in range(self.rollouts_per_instance):
                result = self.policy.sample_tour(coords, distances, start_idx, greedy=False)
                log_prob_sums.append(result["log_prob_sums"])
                entropies.append(result["entropies"])
                batch_lengths = torch.tensor(
                    [route_length(route, d.detach().cpu().numpy()) for route, d in zip(result["routes"], distances)],
                    dtype=coords.dtype,
                    device=coords.device,
                )
                lengths.append(batch_lengths)
                rewards.append(-batch_lengths)

            reward_t = torch.cat(rewards)
            log_prob_t = torch.cat(log_prob_sums)
            entropy_t = torch.cat(entropies)
            length_t = torch.cat(lengths)
            advantage = (reward_t - reward_t.mean()) / (reward_t.std() + 1e-8)
            policy_loss = -(advantage.detach() * log_prob_t).mean()
            entropy_bonus = entropy_t.mean()
            loss = policy_loss - self.entropy_coef * entropy_bonus
            self.log(f"{prefix}/loss", loss)
            self.log(f"{prefix}/mean_reward", reward_t.mean())
            self.log(f"{prefix}/mean_route_length", length_t.mean())
            self.log(f"{prefix}/entropy", entropy_bonus)
            self.log(f"{prefix}/advantage_std", advantage.std())
            return loss

else:

    class ReinforceRoutingModule:  # pragma: no cover - optional dependency shim
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("ReinforceRoutingModule requires `lightning`. Install with `pip install -e .[train]`.")

