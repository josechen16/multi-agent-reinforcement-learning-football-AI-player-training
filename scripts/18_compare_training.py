from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = {
    "Baseline A": "baseline_500k_seed42",
    "History A": "history_500k_seed42",
    "Baseline B": "baseline_dense_500k_seed42",
    "History B": "history_dense_500k_seed42"
}

COLORS = {
    "Baseline A": "#1f77b4",
    "History A": "#ff7f0e",
    "Baseline B": "#2ca02c",
    "History B": "#d62728"
}

episodes = {}
updates = {}
summary = []
intervals = []

Path("figures").mkdir(exist_ok=True)

for label, name in MODELS.items():

    ep = pd.read_csv(
        f"results/{name}_episodes.csv"
    )

    up = pd.read_csv(
        f"results/{name}_updates.csv"
    )

    episodes[label] = ep
    updates[label] = up

    assert len(ep) == 499
    assert up["global_step"].iloc[-1] == 500000

    wins = (ep["goal_difference"] > 0).sum()
    draws = (ep["goal_difference"] == 0).sum()
    losses = (ep["goal_difference"] < 0).sum()

    summary.append({
        "model": label,
        "episodes": len(ep),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": wins / len(ep),
        "non_loss_rate": (wins + draws) / len(ep),
        "goals_for": ep["goals_for"].sum(),
        "goals_against": ep["goals_against"].sum(),
        "mean_goals_for": ep["goals_for"].mean(),
        "mean_goals_against": ep["goals_against"].mean(),
        "mean_goal_difference": ep["goal_difference"].mean(),
        "last_50_goal_difference":
            ep["goal_difference"].tail(50).mean(),
        "last_20_goal_difference":
            ep["goal_difference"].tail(20).mean(),
        "final_entropy": up["entropy"].iloc[-1],
        "final_critic_loss": up["critic_loss"].iloc[-1],
        "final_kl": up["approx_kl"].iloc[-1]
    })

    for start in range(0, 500000, 100000):

        end = start + 100000

        part = ep[
            (ep["global_step"] > start)
            & (ep["global_step"] <= end)
        ]

        intervals.append({
            "model": label,
            "interval": f"{start//1000}-{end//1000}K",
            "games": len(part),
            "goals_for": part["goals_for"].mean(),
            "goals_against": part["goals_against"].mean(),
            "goal_difference": part["goal_difference"].mean(),
            "non_loss_rate":
                (part["goal_difference"] >= 0).mean()
        })

summary = pd.DataFrame(summary)
intervals = pd.DataFrame(intervals)

summary.to_csv(
    "results/four_model_training_summary.csv",
    index=False
)

intervals.to_csv(
    "results/four_model_training_intervals.csv",
    index=False
)

print("\n===== FOUR MODEL TRAINING SUMMARY =====")
print(summary.round(4).to_string(index=False))

print("\n===== TRAINING INTERVALS =====")
print(intervals.round(4).to_string(index=False))


def plot_episode_metric(metric, ylabel, filename):

    plt.figure(figsize=(10, 5.5))

    for label, ep in episodes.items():

        rolling = ep[metric].rolling(
            50, min_periods=10
        ).mean()

        plt.plot(
            ep["global_step"],
            rolling,
            label=label,
            color=COLORS[label],
            linewidth=1.8
        )

    plt.xlabel("Environment Steps")
    plt.ylabel(ylabel)
    plt.title(f"Training Comparison: {ylabel}")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        f"figures/{filename}",
        dpi=300
    )

    plt.close()


def plot_update_metric(metric, ylabel, filename):

    plt.figure(figsize=(10, 5.5))

    for label, up in updates.items():

        rolling = up[metric].rolling(
            10, min_periods=3
        ).mean()

        plt.plot(
            up["global_step"],
            rolling,
            label=label,
            color=COLORS[label],
            linewidth=1.8
        )

    plt.xlabel("Environment Steps")
    plt.ylabel(ylabel)
    plt.title(f"Training Comparison: {ylabel}")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        f"figures/{filename}",
        dpi=300
    )

    plt.close()


plot_episode_metric(
    "goal_difference",
    "Goal Difference (50-game rolling mean)",
    "four_model_goal_difference.png"
)

plot_episode_metric(
    "goals_for",
    "Goals For (50-game rolling mean)",
    "four_model_goals_for.png"
)

plot_episode_metric(
    "goals_against",
    "Goals Against (50-game rolling mean)",
    "four_model_goals_against.png"
)

for label in episodes:

    episodes[label]["non_loss"] = (
        episodes[label]["goal_difference"] >= 0
    ).astype(float)

plot_episode_metric(
    "non_loss",
    "Non-loss Rate (50-game rolling mean)",
    "four_model_non_loss_rate.png"
)

plot_update_metric(
    "entropy",
    "Policy Entropy",
    "four_model_entropy.png"
)

plot_update_metric(
    "critic_loss",
    "Critic Loss",
    "four_model_critic_loss.png"
)

plot_update_metric(
    "approx_kl",
    "Approximate KL",
    "four_model_kl.png"
)

print("\n===== GENERATED FIGURES =====")

for p in sorted(Path("figures").glob("four_model_*.png")):
    print(p)

print("\nFOUR MODEL TRAINING ANALYSIS COMPLETED")
