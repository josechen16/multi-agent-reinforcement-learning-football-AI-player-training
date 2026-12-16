from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("results/expanded_eval_steps.csv")

metrics = [
    "possession",
    "recovery",
    "progression",
    "pass_attempt",
    "shot_attempt",
    "scoring_reward"
]

rng = np.random.default_rng(42)

scenarios = {
    "random_switch": (
        "high_pressing",
        "compact_defense"
    ),
    "reverse_switch": (
        "compact_defense",
        "high_pressing"
    )
}

records = []

for scenario, (old, new) in scenarios.items():

    for model in ["baseline", "history"]:

        switched = df[
            (df["model"] == model)
            & (df["scenario"] == scenario)
        ]

        times = switched.groupby(
            "seed"
        )["switch_step"].first()

        for seed, switch_time in times.items():

            switch_time = int(switch_time)

            for condition in [scenario, old, new]:

                game = df[
                    (df["model"] == model)
                    & (df["scenario"] == condition)
                    & (df["seed"] == seed)
                ].copy()

                game["relative"] = (
                    game["step"] - switch_time
                )

                for start, end in [
                    (-100, 0),
                    (0, 100),
                    (100, 200),
                    (200, 300)
                ]:

                    part = game[
                        (game["relative"] >= start)
                        & (game["relative"] < end)
                    ]

                    assert len(part) == end - start

                    record = {
                        "scenario": scenario,
                        "model": model,
                        "seed": seed,
                        "condition": condition,
                        "window": f"{start}:{end}"
                    }

                    for metric in metrics:
                        record[metric] = part[metric].mean()

                    records.append(record)

data = pd.DataFrame(records)

data.to_csv(
    "results/stationary_reference_raw.csv",
    index=False
)

results = []

for scenario, (old, new) in scenarios.items():

    for metric in metrics:

        sub = data[
            data["scenario"] == scenario
        ]

        pivot = sub.pivot(
            index=["model", "seed"],
            columns=["condition", "window"],
            values=metric
        )

        switch_change = (
            pivot[(scenario, "0:100")]
            - pivot[(scenario, "-100:0")]
        )

        stationary_change = (
            pivot[(old, "0:100")]
            - pivot[(old, "-100:0")]
        )

        adjusted = switch_change - stationary_change

        baseline = adjusted.loc["baseline"]
        history = adjusted.loc["history"]

        paired = history.subtract(baseline).dropna()

        values = paired.to_numpy()

        bootstrap = rng.choice(
            values,
            size=(20000, len(values)),
            replace=True
        ).mean(axis=1)

        low, high = np.percentile(
            bootstrap, [2.5, 97.5]
        )

        results.append({
            "scenario": scenario,
            "metric": metric,
            "paired_games": len(values),
            "baseline_adjusted": baseline.mean(),
            "history_adjusted": history.mean(),
            "history_minus_baseline": values.mean(),
            "ci_lower": low,
            "ci_upper": high
        })

summary = pd.DataFrame(results)

summary.to_csv(
    "results/stationary_reference_summary.csv",
    index=False
)

print("\n===== STATIONARY-ADJUSTED EFFECT =====")
print(summary.round(6).to_string(index=False))

gaps = []

for scenario, (old, new) in scenarios.items():

    for model in ["baseline", "history"]:

        sub = data[
            (data["scenario"] == scenario)
            & (data["model"] == model)
        ]

        for window in ["0:100", "100:200", "200:300"]:

            part = sub[sub["window"] == window]

            pivot = part.pivot(
                index="seed",
                columns="condition",
                values="possession"
            )

            gap = pivot[scenario] - pivot[new]

            gaps.append({
                "scenario": scenario,
                "model": model,
                "window": window,
                "switch_possession": pivot[scenario].mean(),
                "target_possession": pivot[new].mean(),
                "signed_gap": gap.mean(),
                "mean_absolute_gap": gap.abs().mean()
            })

gaps = pd.DataFrame(gaps)

gaps.to_csv(
    "results/stationary_target_gap.csv",
    index=False
)

print("\n===== TARGET PERFORMANCE GAP =====")
print(gaps.round(6).to_string(index=False))

Path("figures").mkdir(exist_ok=True)

for scenario in scenarios:

    plt.figure(figsize=(9, 5))

    for model in ["baseline", "history"]:

        part = gaps[
            (gaps["scenario"] == scenario)
            & (gaps["model"] == model)
        ]

        plt.plot(
            [50, 150, 250],
            part["signed_gap"] * 100,
            marker="o",
            label=model
        )

    plt.axhline(
        0,
        color="black",
        linestyle="--"
    )

    plt.xlabel("Steps after tactical switch")
    plt.ylabel("Possession gap (percentage points)")
    plt.title(f"Stationary Target Reference: {scenario}")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        f"figures/stationary_reference_{scenario}.png",
        dpi=300
    )

    plt.close()

print("\nStationary reference analysis completed.")
