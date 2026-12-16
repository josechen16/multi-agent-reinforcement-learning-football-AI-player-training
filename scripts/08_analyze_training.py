from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


Path("figures").mkdir(exist_ok=True)

runs = {
    "Standard MAPPO": "baseline_500k_seed42",
    "History MAPPO": "history_500k_seed42"
}

episode_data = {}
update_data = {}

for label, name in runs.items():

    ep = pd.read_csv(
        f"results/{name}_episodes.csv"
    )

    up = pd.read_csv(
        f"results/{name}_updates.csv"
    )

    episode_data[label] = ep
    update_data[label] = up

    print(f"\n===== {label} =====")

    print("Total episodes:", len(ep))
    print("Goals for:", ep["goals_for"].sum())
    print("Goals against:", ep["goals_against"].sum())
    print("Mean goal difference:",
          round(ep["goal_difference"].mean(), 4))
    print("Mean reward:",
          round(ep["reward"].mean(), 4))

    print("\nPerformance by training interval:")

    for start in range(0, 500000, 100000):

        end = start + 100000

        part = ep[
            (ep["global_step"] > start)
            & (ep["global_step"] <= end)
        ]

        print(
            f"{start//1000}K-{end//1000}K"
            f" | Games: {len(part)}"
            f" | GF/game: {part['goals_for'].mean():.3f}"
            f" | GA/game: {part['goals_against'].mean():.3f}"
            f" | GD: {part['goal_difference'].mean():.3f}"
            f" | Win rate: {(part['result']=='win').mean():.3%}"
            f" | Non-loss: {(part['result']!='loss').mean():.3%}"
        )


def save_plot(filename, title, ylabel, series):

    plt.figure(figsize=(10, 5))

    for label, x, y in series:

        plt.plot(
            x, y,
            label=label,
            linewidth=1.8
        )

    plt.title(title)
    plt.xlabel("Environment Steps")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    path = f"figures/{filename}.png"

    plt.savefig(path, dpi=300)
    plt.close()

    print("Saved:", path)


for column, filename, title, ylabel in [
    (
        "goal_difference",
        "pilot_goal_difference",
        "Training Goal Difference",
        "Mean Goal Difference"
    ),
    (
        "reward",
        "pilot_reward",
        "Training Reward",
        "Mean Episode Reward"
    ),
    (
        "goals_for",
        "pilot_goals_for",
        "Offensive Performance",
        "Goals Scored per Match"
    ),
    (
        "goals_against",
        "pilot_goals_against",
        "Defensive Performance",
        "Goals Conceded per Match"
    )
]:

    save_plot(
        filename,
        title + " (50-game rolling mean)",
        ylabel,
        [
            (
                label,
                df["global_step"],
                df[column].rolling(50).mean()
            )
            for label, df in episode_data.items()
        ]
    )


for column, filename, title in [
    ("entropy", "pilot_entropy", "Policy Entropy"),
    ("critic_loss", "pilot_critic_loss", "Critic Loss"),
    ("approx_kl", "pilot_kl", "Approximate KL Divergence")
]:

    save_plot(
        filename,
        title,
        title,
        [
            (
                label,
                df["global_step"],
                df[column].rolling(10).mean()
            )
            for label, df in update_data.items()
        ]
    )

print("\nTraining analysis completed.")
