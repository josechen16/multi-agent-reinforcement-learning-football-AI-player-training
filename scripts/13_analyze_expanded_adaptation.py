from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

Path("figures").mkdir(exist_ok=True)

df = pd.read_csv("results/expanded_eval_steps.csv")

metrics = [
    "possession",
    "recovery",
    "progression",
    "pass_attempt",
    "shot_attempt",
    "scoring_reward"
]

windows = [
    (-200, -100),
    (-100, 0),
    (0, 25),
    (25, 50),
    (50, 100),
    (100, 200),
    (200, 300)
]

records = []

for scenario in ["random_switch", "reverse_switch"]:

    for model in ["baseline", "history"]:

        sub = df[
            (df["scenario"] == scenario)
            & (df["model"] == model)
        ]

        for start, end in windows:

            part = sub[
                (sub["relative_step"] >= start)
                & (sub["relative_step"] < end)
            ]

            if part.empty:
                continue

            per_game = part.groupby("episode")[metrics].mean()

            record = {
                "scenario": scenario,
                "model": model,
                "window": f"{start}:{end}",
                "games": len(per_game),
                "steps": len(part)
            }

            for metric in metrics:
                record[metric] = per_game[metric].mean()

            records.append(record)

summary = pd.DataFrame(records)

summary.to_csv(
    "results/expanded_adaptation_windows.csv",
    index=False
)

for scenario in ["random_switch", "reverse_switch"]:

    print(f"\n===== {scenario.upper()} =====")

    sub = summary[summary["scenario"] == scenario]

    for metric in metrics:

        pivot = sub.pivot(
            index="window",
            columns="model",
            values=metric
        )

        order = [
            f"{start}:{end}"
            for start, end in windows
        ]

        pivot = pivot.reindex(order)

        pivot["history_minus_baseline"] = (
            pivot["history"] - pivot["baseline"]
        )

        print(f"\n--- {metric} ---")
        print(pivot.round(6).to_string())


# Event-aligned plots: 25-step bins

for scenario in ["random_switch", "reverse_switch"]:

    sub = df[
        (df["scenario"] == scenario)
        & (df["relative_step"] >= -200)
        & (df["relative_step"] < 300)
    ].copy()

    sub["time_bin"] = (
        np.floor(sub["relative_step"] / 25) * 25
    ).astype(int)

    for metric in metrics:

        plt.figure(figsize=(10, 5))

        for model in ["baseline", "history"]:

            part = sub[sub["model"] == model]

            per_game = part.groupby(
                ["episode", "time_bin"]
            )[metric].mean().reset_index()

            curve = per_game.groupby(
                "time_bin"
            )[metric].agg(["mean", "sem"])

            x = curve.index.to_numpy() + 12.5
            y = curve["mean"].to_numpy()
            se = curve["sem"].fillna(0).to_numpy()

            plt.plot(
                x, y,
                marker="o",
                markersize=3,
                label=model
            )

            plt.fill_between(
                x,
                y - se,
                y + se,
                alpha=0.15
            )

        plt.axvline(
            0,
            color="black",
            linestyle="--",
            label="Tactical switch"
        )

        plt.xlabel("Steps relative to tactical switch")
        plt.ylabel(metric.replace("_", " ").title())
        plt.title(
            f"{scenario.replace('_', ' ').title()}: "
            f"{metric.replace('_', ' ').title()}"
        )

        plt.legend()
        plt.grid(alpha=0.25)
        plt.tight_layout()

        path = (
            f"figures/expanded_adaptation_"
            f"{scenario}_{metric}.png"
        )

        plt.savefig(path, dpi=300)
        plt.close()

        print("Saved:", path)


# Compare changes before and after switching

changes = []

for scenario in ["random_switch", "reverse_switch"]:

    for model in ["baseline", "history"]:

        sub = df[
            (df["scenario"] == scenario)
            & (df["model"] == model)
        ]

        pre = sub[
            (sub["relative_step"] >= -100)
            & (sub["relative_step"] < 0)
        ].groupby("episode")[metrics].mean()

        post = sub[
            (sub["relative_step"] >= 0)
            & (sub["relative_step"] < 100)
        ].groupby("episode")[metrics].mean()

        delta = post - pre

        for metric in metrics:

            changes.append({
                "scenario": scenario,
                "model": model,
                "metric": metric,
                "pre_mean": pre[metric].mean(),
                "post_mean": post[metric].mean(),
                "change": delta[metric].mean()
            })

changes = pd.DataFrame(changes)

changes.to_csv(
    "results/expanded_adaptation_pre_post.csv",
    index=False
)

print("\n===== PRE VS POST SWITCH =====")

print(
    changes.round(6).to_string(index=False)
)

print("\nTactical adaptation analysis completed.")
