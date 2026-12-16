import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

import numpy as np
import pandas as pd

from envs.football_wrapper import FootballWrapper
from envs.history_wrapper import HistoryFootballWrapper

records = []
episodes = []

for model_name in ["baseline", "history"]:

    print(f"\n===== {model_name.upper()} =====")

    kwargs = {
        "opponent": "random_switch",
        "reward_mode": "dense",
        "seed": 42
    }

    if model_name == "baseline":
        env = FootballWrapper(**kwargs)
        expected_dim = 86
    else:
        env = HistoryFootballWrapper(
            history_window=10,
            **kwargs
        )
        expected_dim = 186

    env.controller.rng = np.random.default_rng(42)
    rng = np.random.default_rng(42)

    for episode in range(5):

        observations, state = env.reset()

        assert observations.shape == (3, expected_dim)
        assert state.shape == (258,)

        done = False
        steps = 0
        total_reward = 0.0
        total_scoring = 0.0
        total_shaping = 0.0

        while not done:

            actions = rng.integers(
                0, 19, size=3
            )

            observations, state, rewards, done, info = (
                env.step(actions)
            )

            assert observations.shape == (3, expected_dim)
            assert state.shape == (258,)
            assert rewards.shape == (3,)

            assert np.isfinite(observations).all()
            assert np.isfinite(state).all()
            assert np.isfinite(rewards).all()

            scoring = info["scoring_reward"]
            shaping = info["shaping_reward"]
            components = info["reward_components"]

            assert info["reward_mode"] == "dense"

            assert np.allclose(
                rewards,
                scoring + shaping
            )

            assert np.isclose(
                shaping,
                sum(components.values())
            )

            assert abs(shaping) <= 0.031001

            assert not (
                components["recovery"] > 0
                and components["loss"] < 0
            )

            records.append({
                "model": model_name,
                "episode": episode + 1,
                "step": steps,
                "scoring_reward": scoring,
                "shaping_reward": shaping,
                "total_reward": float(rewards.mean()),
                "strategy": info["opponent_strategy"],
                **components
            })

            total_reward += float(rewards.mean())
            total_scoring += scoring
            total_shaping += shaping
            steps += 1

        gf, ga = info["score"]

        assert np.isclose(total_scoring, gf - ga)

        episodes.append({
            "model": model_name,
            "episode": episode + 1,
            "steps": steps,
            "goals_for": gf,
            "goals_against": ga,
            "scoring_reward": total_scoring,
            "shaping_reward": total_shaping,
            "total_reward": total_reward
        })

        print(
            f"Episode {episode+1}"
            f" | Steps {steps}"
            f" | Score {gf}-{ga}"
            f" | Scoring {total_scoring:+.4f}"
            f" | Shaping {total_shaping:+.4f}"
            f" | Total {total_reward:+.4f}"
        )

    env.close()

df = pd.DataFrame(records)
ep = pd.DataFrame(episodes)

Path("results").mkdir(exist_ok=True)

df.to_csv(
    "results/dense_integration_steps.csv",
    index=False
)

ep.to_csv(
    "results/dense_integration_episodes.csv",
    index=False
)

print("\n===== REWARD DISTRIBUTION =====")

metrics = [
    "possession",
    "recovery",
    "loss",
    "progression",
    "scoring_reward",
    "shaping_reward",
    "total_reward"
]

for model_name in ["baseline", "history"]:

    part = df[df["model"] == model_name]

    print(f"\n--- {model_name.upper()} ---")

    for metric in metrics:

        values = part[metric]

        print(
            f"{metric:<18}"
            f" | Mean {values.mean():+.6f}"
            f" | Sum {values.sum():+.4f}"
            f" | Min {values.min():+.4f}"
            f" | Max {values.max():+.4f}"
            f" | Nonzero {(values != 0).sum()}"
        )

print("\n===== EPISODE SUMMARY =====")
print(ep.round(4).to_string(index=False))

print("\nTotal episodes:", len(ep))
print("Total steps:", len(df))

print("\nALL GRF INTEGRATION TESTS PASSED")
