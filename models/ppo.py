import numpy as np
import torch
import torch.nn.functional as F


class PPOTrainer:

    def __init__(
        self,
        model,
        learning_rate=3e-4,
        clip_ratio=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        epochs=4,
        batch_size=256
    ):

        self.model = model

        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            eps=1e-5
        )

        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.epochs = epochs
        self.batch_size = batch_size

    def update(self, buffer):

        n = buffer.position

        observations = torch.from_numpy(
            buffer.observations[:n]
        )

        states = torch.from_numpy(
            buffer.states[:n]
        )

        actions = torch.from_numpy(
            buffer.actions[:n]
        )

        old_log_probs = torch.from_numpy(
            buffer.log_probs[:n]
        )

        advantages = torch.from_numpy(
            buffer.advantages[:n].copy()
        )

        returns = torch.from_numpy(
            buffer.returns[:n]
        )

        advantages = (
            advantages - advantages.mean()
        ) / (
            advantages.std(unbiased=False) + 1e-8
        )

        metrics = {
            "actor_loss": [],
            "critic_loss": [],
            "entropy": [],
            "approx_kl": [],
            "clip_fraction": []
        }

        for epoch in range(self.epochs):

            indices = torch.randperm(n)

            for start in range(
                0, n, self.batch_size
            ):

                idx = indices[
                    start:start + self.batch_size
                ]

                log_probs, entropy, values = (
                    self.model.evaluate_actions(
                        observations[idx],
                        states[idx],
                        actions[idx]
                    )
                )

                log_ratio = (
                    log_probs - old_log_probs[idx]
                )

                ratio = torch.exp(log_ratio)

                adv = advantages[idx].unsqueeze(-1)

                surrogate1 = ratio * adv

                surrogate2 = torch.clamp(
                    ratio,
                    1.0 - self.clip_ratio,
                    1.0 + self.clip_ratio
                ) * adv

                actor_loss = -torch.min(
                    surrogate1,
                    surrogate2
                ).mean()

                critic_loss = F.mse_loss(
                    values,
                    returns[idx]
                )

                entropy_mean = entropy.mean()

                loss = (
                    actor_loss
                    + self.value_coef * critic_loss
                    - self.entropy_coef * entropy_mean
                )

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "Non-finite PPO loss"
                    )

                self.optimizer.zero_grad()

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.max_grad_norm
                )

                self.optimizer.step()

                with torch.no_grad():

                    approx_kl = (
                        (ratio - 1.0) - log_ratio
                    ).mean()

                    clip_fraction = (
                        (ratio - 1.0).abs()
                        > self.clip_ratio
                    ).float().mean()

                metrics["actor_loss"].append(
                    actor_loss.item()
                )

                metrics["critic_loss"].append(
                    critic_loss.item()
                )

                metrics["entropy"].append(
                    entropy_mean.item()
                )

                metrics["approx_kl"].append(
                    approx_kl.item()
                )

                metrics["clip_fraction"].append(
                    clip_fraction.item()
                )

        return {
            key: float(np.mean(values))
            for key, values in metrics.items()
        }
