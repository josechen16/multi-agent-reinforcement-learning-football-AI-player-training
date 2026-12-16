from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

df = pd.read_csv("results/expanded_eval_steps.csv")

rng = np.random.default_rng(42)

metrics = [
    "possession",
    "recovery",
    "progression",
    "pass_attempt",
    "shot_attempt",
    "scoring_reward"
]

records = []

for scenario in ["random_switch", "reverse_switch"]:

    sub = df[df["scenario"] == scenario]

    pre = sub[
        (sub["relative_step"] >= -100)
        & (sub["relative_step"] < 0)
    ].groupby(["model", "seed"])[metrics].mean()

    post = sub[
        (sub["relative_step"] >= 0)
        & (sub["relative_step"] < 100)
    ].groupby(["model", "seed"])[metrics].mean()

    changes = post - pre

    baseline = changes.loc["baseline"]
    history = changes.loc["history"]

    paired = history.subtract(baseline).dropna()

    for metric in metrics:

        d = paired[metric].to_numpy()
        n = len(d)

        observed = d.mean()

        samples = rng.choice(
            d,
            size=(20000, n),
            replace=True
        ).mean(axis=1)

        ci_low, ci_high = np.percentile(
            samples, [2.5, 97.5]
        )

        if n <= 16:

            signs = np.array(
                list(product([-1, 1], repeat=n))
            )

            permuted = (signs * d).mean(axis=1)

            p_value = np.mean(
                np.abs(permuted)
                >= abs(observed) - 1e-12
            )

        else:

            signs = rng.choice(
                [-1, 1],
                size=(50000, n)
            )

            permuted = (signs * d).mean(axis=1)

            p_value = (
                1 + np.sum(
                    np.abs(permuted)
                    >= abs(observed) - 1e-12
                )
            ) / (len(permuted) + 1)

        records.append({
            "scenario": scenario,
            "metric": metric,
            "paired_games": n,
            "baseline_change":
                baseline.loc[paired.index, metric].mean(),
            "history_change":
                history.loc[paired.index, metric].mean(),
            "difference_in_differences": observed,
            "ci_lower": ci_low,
            "ci_upper": ci_high,
            "p_value": p_value
        })

result = pd.DataFrame(records)

# Holm adjustment across all tested outcomes
p = result["p_value"].to_numpy()
order = np.argsort(p)
adjusted = np.empty(len(p))

adjusted[order] = np.minimum(
    1.0,
    np.maximum.accumulate(
        p[order] * (len(p) - np.arange(len(p)))
    )
)

result["holm_adjusted_p"] = adjusted

result.to_csv(
    "results/expanded_statistical_analysis.csv",
    index=False
)

print("===== STATISTICAL ANALYSIS =====")

for scenario in result["scenario"].unique():

    print(f"\n===== {scenario.upper()} =====")

    print(
        result[
            result["scenario"] == scenario
        ].round(6).to_string(index=False)
    )

# Plot possession change and uncertainty

part = result[
    result["metric"] == "possession"
].copy()

values = (
    part["difference_in_differences"].to_numpy()
    * 100
)

lower = part["ci_lower"].to_numpy() * 100
upper = part["ci_upper"].to_numpy() * 100

plt.figure(figsize=(8, 5))

plt.errorbar(
    values,
    ["Random Switch", "Reverse Switch"],
    xerr=[
        np.maximum(0, values - lower),
        np.maximum(0, upper - values)
    ],
    fmt="o",
    capsize=6
)

plt.axvline(
    0,
    color="black",
    linestyle="--"
)

plt.xlabel(
    "History minus Baseline "
    "Possession Change (percentage points)"
)

plt.title(
    "Paired Tactical Switching Effects"
)

plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    "figures/expanded_possession_did_confidence_interval.png",
    dpi=300
)

plt.close()

print("\nStatistical analysis completed.")
