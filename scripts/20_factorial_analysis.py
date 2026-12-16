from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

Path("figures").mkdir(exist_ok=True)

rng = np.random.default_rng(2026)

METRICS = [
    "goal_difference",
    "possession_rate",
    "recoveries",
    "ball_progression",
    "pass_attempts",
    "shot_attempts"
]

SCENARIOS = [
    "compact_defense",
    "high_pressing",
    "random_switch",
    "reverse_switch"
]

a = pd.read_csv(
    "results/expanded_eval_episodes.csv"
)

b = pd.read_csv(
    "results/dense_expanded_eval_episodes.csv"
)

a["reward_mode"] = "A"
b["reward_mode"] = "B"

df = pd.concat([a, b], ignore_index=True)

df["condition"] = (
    df["model"] + "_" + df["reward_mode"]
)

assert len(df) == 800
assert not df.duplicated(
    ["condition", "scenario", "seed"]
).any()

assert set(df["seed"]) == set(range(3000, 3050))

CONDITIONS = [
    "baseline_A",
    "history_A",
    "baseline_B",
    "history_B"
]

for condition in CONDITIONS:
    for scenario in SCENARIOS:
        part = df[
            (df["condition"] == condition)
            & (df["scenario"] == scenario)
        ]
        assert len(part) == 50
        assert set(part["seed"]) == set(range(3000, 3050))

assert np.isfinite(
    df[METRICS].to_numpy()
).all()

print("===== DATA VALIDATION =====")
print("Total games:", len(df))
print("Conditions:", CONDITIONS)
print("Evaluation seeds: 3000-3049")
print("All paired-data checks passed.")


def paired_statistics(values):

    values = np.asarray(values, dtype=float)
    n = len(values)

    observed = values.mean()

    indices = rng.integers(
        0, n, size=(20000, n)
    )

    bootstrap = values[indices].mean(axis=1)

    low, high = np.percentile(
        bootstrap, [2.5, 97.5]
    )

    signs = rng.choice(
        [-1, 1], size=(50000, n)
    )

    null = (signs * values).mean(axis=1)

    p = (
        1 + np.sum(
            np.abs(null) >= abs(observed) - 1e-12
        )
    ) / (len(null) + 1)

    return observed, low, high, p


def holm_adjust(pvalues):

    pvalues = np.asarray(pvalues)

    order = np.argsort(pvalues)

    ranked = pvalues[order]

    adjusted = np.maximum.accumulate(
        ranked * (
            len(ranked) - np.arange(len(ranked))
        )
    )

    result = np.empty(len(pvalues))

    result[order] = np.minimum(
        adjusted, 1.0
    )

    return result


def calculate_effects(pivot):

    ba = pivot["baseline_A"]
    ha = pivot["history_A"]
    bb = pivot["baseline_B"]
    hb = pivot["history_B"]

    return {
        "history_effect_A": ha - ba,
        "history_effect_B": hb - bb,
        "reward_effect_baseline": bb - ba,
        "reward_effect_history": hb - ha,
        "interaction_effect":
            (hb - bb) - (ha - ba)
    }


records = []

for scenario in ["overall"] + SCENARIOS:

    if scenario == "overall":

        # Average scenarios within each seed.
        # Do not treat 200 games as independent seeds.
        part = (
            df.groupby(
                ["seed", "condition"],
                as_index=False
            )[METRICS].mean()
        )

    else:

        part = df[
            df["scenario"] == scenario
        ]

    for metric in METRICS:

        pivot = part.pivot(
            index="seed",
            columns="condition",
            values=metric
        )

        assert len(pivot) == 50
        assert not pivot.isna().any().any()

        effects = calculate_effects(pivot)

        for effect_name, values in effects.items():

            mean, low, high, p = (
                paired_statistics(values)
            )

            records.append({
                "scenario": scenario,
                "metric": metric,
                "effect": effect_name,
                "paired_seeds": len(values),
                "estimate": mean,
                "ci_lower": low,
                "ci_upper": high,
                "p_raw": p
            })

results = pd.DataFrame(records)

# Correct all overall comparisons as one family,
# and all scenario-specific comparisons as another.
results["p_holm"] = np.nan

for mask in [
    results["scenario"] == "overall",
    results["scenario"] != "overall"
]:

    results.loc[mask, "p_holm"] = holm_adjust(
        results.loc[mask, "p_raw"].to_numpy()
    )

results["significant"] = (
    results["p_holm"] < 0.05
)

results.to_csv(
    "results/factorial_statistics.csv",
    index=False
)

summary = (
    df.groupby("condition")[METRICS]
    .mean()
    .reindex(CONDITIONS)
)

summary.to_csv(
    "results/factorial_model_summary.csv"
)

print("\n===== FOUR MODEL EVALUATION =====")
print(summary.round(5).to_string())

overall = results[
    results["scenario"] == "overall"
]

print("\n===== OVERALL HISTORY EFFECTS =====")

print(
    overall[
        overall["effect"].isin([
            "history_effect_A",
            "history_effect_B"
        ])
    ].round(5).to_string(index=False)
)

print("\n===== OVERALL REWARD EFFECTS =====")

print(
    overall[
        overall["effect"].isin([
            "reward_effect_baseline",
            "reward_effect_history"
        ])
    ].round(5).to_string(index=False)
)

print("\n===== INTERACTION EFFECTS =====")

print(
    overall[
        overall["effect"] == "interaction_effect"
    ].round(5).to_string(index=False)
)

print("\n===== HOLM-SIGNIFICANT RESULTS =====")

significant = results[
    results["significant"]
]

if len(significant):
    print(
        significant.round(5).to_string(index=False)
    )
else:
    print("No Holm-significant effects.")


# Four-model evaluation charts

for metric in METRICS:

    means = summary[metric].to_numpy()

    plt.figure(figsize=(7, 4.8))

    plt.bar(
        ["Baseline A", "History A",
         "Baseline B", "History B"],
        means,
        color=[
            "#1f77b4", "#ff7f0e",
            "#2ca02c", "#d62728"
        ]
    )

    plt.axhline(0, color="black", linewidth=0.7)

    plt.ylabel(metric.replace("_", " ").title())

    plt.title(
        "Frozen Policy Evaluation: "
        + metric.replace("_", " ").title()
    )

    plt.grid(axis="y", alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        f"figures/factorial_{metric}.png",
        dpi=300
    )

    plt.close()


# History effects with confidence intervals

for metric in METRICS:

    part = overall[
        (overall["metric"] == metric)
        & overall["effect"].isin([
            "history_effect_A",
            "history_effect_B",
            "interaction_effect"
        ])
    ].copy()

    estimates = part["estimate"].to_numpy()

    errors = np.vstack([
        estimates - part["ci_lower"].to_numpy(),
        part["ci_upper"].to_numpy() - estimates
    ])

    plt.figure(figsize=(7, 4))

    plt.errorbar(
        estimates,
        np.arange(len(part)),
        xerr=np.maximum(errors, 0),
        fmt="o",
        capsize=5
    )

    plt.yticks(
        np.arange(len(part)),
        [
            "History Effect A",
            "History Effect B",
            "Interaction Effect"
        ]
    )

    plt.axvline(
        0, color="black",
        linestyle="--", alpha=0.6
    )

    plt.xlabel("Estimated Effect (95% Bootstrap CI)")

    plt.title(
        metric.replace("_", " ").title()
    )

    plt.grid(axis="x", alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        f"figures/effect_{metric}.png",
        dpi=300
    )

    plt.close()

print("\n===== GENERATED FILES =====")
print("results/factorial_statistics.csv")
print("results/factorial_model_summary.csv")

print("\nFACTORIAL ANALYSIS COMPLETED")
