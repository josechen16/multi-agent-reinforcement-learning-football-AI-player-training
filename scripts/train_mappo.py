import sys
import csv
import time
import random
import argparse
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

import numpy as np
import torch

from envs.football_wrapper import FootballWrapper
from envs.history_wrapper import HistoryFootballWrapper
from models.mappo import MAPPO
from models.buffer import RolloutBuffer
from models.ppo import PPOTrainer


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--steps", type=int, default=100000
    )

    parser.add_argument(
        "--rollout", type=int, default=2048
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--opponent",
        default="tactical_switch",
        choices=[
            "high_pressing",
            "compact_defense",
            "tactical_switch",
            "random_switch",
            "reverse_switch"
        ]
    )

    parser.add_argument(
        "--reward-shaping",
        action="store_true"
    )

    parser.add_argument(
        "--name", default="baseline"
    )

    parser.add_argument(
        "--model",
        choices=["baseline", "history"],
        default="baseline"
    )

    parser.add_argument(
        "--history-window",
        type=int,
        default=10
    )

    parser.add_argument(
        "--reward-mode",
        choices=["sparse", "progression", "dense"],
        default=None
    )

    args = parser.parse_args()

    if args.reward_mode is None:
        args.reward_mode = (
            "progression"
            if args.reward_shaping
            else "sparse"
        )

    if args.reward_shaping and args.reward_mode != "progression":
        parser.error(
            "--reward-shaping is only compatible "
            "with progression mode"
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    torch.set_num_threads(2)

    if args.model == "history":

        env = HistoryFootballWrapper(
            opponent=args.opponent,
            switch_step=500,
            reward_shaping=args.reward_shaping,
            reward_mode=args.reward_mode,
            seed=args.seed,
            history_window=args.history_window
        )

    else:

        env = FootballWrapper(
            opponent=args.opponent,
            switch_step=500,
            reward_shaping=args.reward_shaping,
            reward_mode=args.reward_mode,
            seed=args.seed
        )

    env.controller.rng = np.random.default_rng(
        args.seed
    )

    model = MAPPO(
        obs_dim=env.obs_dim,
        state_dim=env.state_dim,
        n_actions=env.n_actions
    )

    trainer = PPOTrainer(model)

    buffer = RolloutBuffer(
        capacity=args.rollout,
        n_agents=env.n_agents,
        obs_dim=env.obs_dim,
        state_dim=env.state_dim
    )

    Path("results").mkdir(exist_ok=True)
    Path("checkpoints").mkdir(exist_ok=True)

    episode_file = Path(
        f"results/{args.name}_episodes.csv"
    )

    update_file = Path(
        f"results/{args.name}_updates.csv"
    )

    checkpoint_file = Path(
        f"checkpoints/{args.name}_final.pt"
    )

    observations, state = env.reset()

    global_step = 0
    update_count = 0
    episode_count = 0

    episode_reward = 0.0
    episode_length = 0

    recent_rewards = []
    recent_goal_diff = []

    wins = 0
    draws = 0
    losses = 0

    start_time = time.perf_counter()

    print("===== MAPPO Training =====")
    print("Name:", args.name)
    print("Model type:", args.model)
    print("History window:",
          args.history_window if args.model == "history" else 0)
    print("Target steps:", args.steps)
    print("Opponent:", args.opponent)
    print("Reward shaping:", args.reward_shaping)
    print("Reward mode:", args.reward_mode)
    print("Seed:", args.seed)
    print("Observation dimension:", env.obs_dim)
    print("State dimension:", env.state_dim)

    with episode_file.open("w", newline="") as ef, \
         update_file.open("w", newline="") as uf:

        episode_writer = csv.DictWriter(
            ef,
            fieldnames=[
                "episode",
                "global_step",
                "episode_length",
                "reward",
                "goals_for",
                "goals_against",
                "goal_difference",
                "result"
            ]
        )

        update_writer = csv.DictWriter(
            uf,
            fieldnames=[
                "update",
                "global_step",
                "actor_loss",
                "critic_loss",
                "entropy",
                "approx_kl",
                "clip_fraction",
                "mean_reward_20",
                "mean_goal_diff_20",
                "steps_per_second"
            ]
        )

        episode_writer.writeheader()
        update_writer.writeheader()

        while global_step < args.steps:

            buffer.reset()

            rollout_steps = min(
                args.rollout,
                args.steps - global_step
            )

            for _ in range(rollout_steps):

                with torch.no_grad():

                    actions, log_probs, value = (
                        model.act(
                            torch.from_numpy(
                                observations
                            ),
                            torch.from_numpy(state)
                        )
                    )

                next_obs, next_state, rewards, done, info = (
                    env.step(actions.numpy())
                )

                reward = float(rewards.mean())

                buffer.add(
                    observations,
                    state,
                    actions.numpy(),
                    log_probs.numpy(),
                    reward,
                    value.item(),
                    done
                )

                observations = next_obs
                state = next_state

                global_step += 1
                episode_length += 1
                episode_reward += reward

                if done:

                    episode_count += 1

                    goals_for, goals_against = (
                        info["score"]
                    )

                    goal_diff = (
                        goals_for - goals_against
                    )

                    if goal_diff > 0:
                        result = "win"
                        wins += 1
                    elif goal_diff == 0:
                        result = "draw"
                        draws += 1
                    else:
                        result = "loss"
                        losses += 1

                    recent_rewards.append(
                        episode_reward
                    )

                    recent_goal_diff.append(
                        goal_diff
                    )

                    episode_writer.writerow({
                        "episode": episode_count,
                        "global_step": global_step,
                        "episode_length": episode_length,
                        "reward": episode_reward,
                        "goals_for": goals_for,
                        "goals_against": goals_against,
                        "goal_difference": goal_diff,
                        "result": result
                    })

                    ef.flush()

                    print(
                        f"Episode {episode_count:04d}"
                        f" | Step {global_step}"
                        f" | Score {goals_for}-{goals_against}"
                        f" | Reward {episode_reward:.3f}"
                    )

                    observations, state = env.reset()

                    episode_reward = 0.0
                    episode_length = 0

            with torch.no_grad():

                last_value = model.critic(
                    torch.from_numpy(state)
                ).item()

            buffer.compute_gae(last_value)

            metrics = trainer.update(buffer)

            update_count += 1

            elapsed = (
                time.perf_counter() - start_time
            )

            speed = global_step / elapsed

            mean_reward = (
                np.mean(recent_rewards[-20:])
                if recent_rewards else float("nan")
            )

            mean_goal_diff = (
                np.mean(recent_goal_diff[-20:])
                if recent_goal_diff else float("nan")
            )

            update_writer.writerow({
                "update": update_count,
                "global_step": global_step,
                **metrics,
                "mean_reward_20": mean_reward,
                "mean_goal_diff_20": mean_goal_diff,
                "steps_per_second": speed
            })

            uf.flush()

            print(
                f"Update {update_count:04d}"
                f" | Steps {global_step}/{args.steps}"
                f" | Actor {metrics['actor_loss']:.4f}"
                f" | Critic {metrics['critic_loss']:.4f}"
                f" | Entropy {metrics['entropy']:.4f}"
                f" | KL {metrics['approx_kl']:.4f}"
                f" | Mean GD {mean_goal_diff:.3f}"
                f" | SPS {speed:.1f}"
            )

            if update_count % 25 == 0:

                torch.save({
                    "model": model.state_dict(),
                    "optimizer": trainer.optimizer.state_dict(),
                    "global_step": global_step,
                    "args": vars(args),
                    "obs_dim": env.obs_dim,
                    "state_dim": env.state_dim
                }, Path(
                    f"checkpoints/{args.name}_{global_step}.pt"
                ))

    torch.save({
        "model": model.state_dict(),
        "optimizer": trainer.optimizer.state_dict(),
        "global_step": global_step,
        "args": vars(args),
        "obs_dim": env.obs_dim,
        "state_dim": env.state_dim
    }, checkpoint_file)

    env.close()

    elapsed = time.perf_counter() - start_time

    print("\n===== Training Completed =====")
    print("Total steps:", global_step)
    print("Total updates:", update_count)
    print("Completed episodes:", episode_count)
    print("Wins:", wins)
    print("Draws:", draws)
    print("Losses:", losses)
    print("Elapsed seconds:", round(elapsed, 2))
    print("Steps per second:", round(
        global_step / elapsed, 2
    ))
    print("Checkpoint:", checkpoint_file)
    print("Episode log:", episode_file)
    print("Update log:", update_file)


if __name__ == "__main__":
    main()
