from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(2026)

Path("figures").mkdir(exist_ok=True)

METRICS = [
    "possession",
    "recovery",
    "progression",
    "pass_attempt",
    "shot_attempt",
    "scoring_reward"
]

SCENARIOS = {
    "random_switch": "high_pressing",
    "reverse_switch": "compact_defense"
}

CONDITIONS = [
    "baseline_A",
    "history_A",
    "baseline_B",
    "history_B"
]

a = pd.read_csv("results/expanded_eval_steps.csv")
b = pd.read_csv("results/dense_expanded_eval_steps.csv")

a["reward_mode"] = "A"
b["reward_mode"] = "B"

df = pd.concat([a, b], ignore_index=True)

df["condition"] = (
    df["model"] + "_" + df["reward_mode"]
)

assert len(df) == 800800

assert not df.duplicated(
    ["condition", "scenario", "seed", "step"]
).any()

assert np.isfinite(
    df[METRICS].to_numpy()
).all()

groups = {
    key: part.sort_values("step").reset_index(drop=True)
    for key, part in df.groupby(
        ["condition", "scenario", "seed"]
    )
}

print("===== DATA VALIDATION =====")
print("Total steps:", len(df))
print("Total games:", len(groups))

assert len(groups) == 800

records = []
trajectory_checks = []
curves = []

CHECK_COLUMNS = [
    "action_1",
    "action_2",
    "action_3",
    "ball_x",
    "possession",
    "opponent_possession",
    "scoring_reward",
    "strategy"
]

for scenario, old_strategy in SCENARIOS.items():

    for seed in range(3000, 3050):

        switch_times = []

        for condition in CONDITIONS:

            game = groups[
                (condition, scenario, seed)
            ]

            reference = groups[
                (condition, old_strategy, seed)
            ]

            switch = int(
                game["switch_step"].iloc[0]
            )

            switch_times.append(switch)

            assert len(game) == 1001
            assert len(reference) == 1001

            pre_game = game[
                game["step"] < switch
            ]

            pre_ref = reference[
                reference["step"] < switch
            ]

            identical = (
                pre_game[CHECK_COLUMNS]
                .reset_index(drop=True)
                .equals(
                    pre_ref[CHECK_COLUMNS]
                    .reset_index(drop=True)
                )
            )

            trajectory_checks.append({
                "condition": condition,
                "scenario": scenario,
                "seed": seed,
                "switch_step": switch,
                "pre_switch_identical": identical
            })

            relative = game["step"] - switch

            pre = game[
                (relative >= -100)
                & (relative < 0)
            ]

            post = game[
                (relative >= 0)
                & (relative < 100)
            ]

            ref_relative = reference["step"] - switch

            ref_pre = reference[
                (ref_relative >= -100)
                & (ref_relative < 0)
            ]

            ref_post = reference[
                (ref_relative >= 0)
                & (ref_relative < 100)
            ]

            assert len(pre) == 100
            assert len(post) == 100
            assert len(ref_pre) == 100
            assert len(ref_post) == 100

            for metric in METRICS:

                pre_mean = pre[metric].mean()
                post_mean = post[metric].mean()

                change = post_mean - pre_mean

                ref_change = (
                    ref_post[metric].mean()
                    - ref_pre[metric].mean()
                )

                records.append({
                    "condition": condition,
                    "scenario": scenario,
                    "seed": seed,
                    "metric": metric,
                    "pre": pre_mean,
                    "post": post_mean,
                    "change": change,
                    "reference_change": ref_change,
                    "adjusted_change":
                        change - ref_change
                })

            for start in range(-200, 300, 25):

                window = game[
                    (relative >= start)
                    & (relative < start + 25)
                ]

                assert len(window) == 25

                curves.append({
                    "condition": condition,
                    "scenario": scenario,
                    "seed": seed,
                    "relative_step": start + 12.5,
                    **{
                        m: window[m].mean()
                        for m in METRICS
                    }
                })

        assert len(set(switch_times)) == 1

raw = pd.DataFrame(records)
checks = pd.DataFrame(trajectory_checks)
curve = pd.DataFrame(curves)

raw.to_csv(
    "results/tactical_adaptation_raw.csv",
    index=False
)

checks.to_csv(
    "results/trajectory_consistency.csv",
    index=False
)

print("\n===== PRE-SWITCH TRAJECTORY CHECK =====")

print(
    checks.groupby(
        ["condition", "scenario"]
    )["pre_switch_identical"]
    .agg(["sum", "count"])
    .to_string()
)

print(
    "\nIdentical recorded trajectories:",
    checks["pre_switch_identical"].sum(),
    "/",
    len(checks)
)

if not checks["pre_switch_identical"].all():
    print(
        "WARNING: Stationary-adjusted effects "
        "must be treated as descriptive."
    )


def statistics(values):

    x = np.asarray(values, dtype=float)
    n = len(x)

    mean = x.mean()

    indices = rng.integers(
        0, n, size=(20000, n)
    )

    boot = x[indices].mean(axis=1)

    low, high = np.percentile(
        boot, [2.5, 97.5]
    )

    signs = rng.choice(
        [-1, 1], size=(50000, n)
    )

    null = (signs * x).mean(axis=1)

    p = (
        1 + np.sum(
            np.abs(null) >= abs(mean) - 1e-12
        )
    ) / (len(null) + 1)

    return mean, low, high, p


def holm(pvalues):

    pvalues = np.asarray(pvalues)
    order = np.argsort(pvalues)

    adjusted = np.maximum.accumulate(
        pvalues[order]
        * (len(order) - np.arange(len(order)))
    )

    result = np.empty(len(order))
    result[order] = np.minimum(adjusted, 1.0)

    return result


results = []

for method in ["change", "adjusted_change"]:

    for scenario in SCENARIOS:

        for metric in METRICS:

            part = raw[
                (raw["scenario"] == scenario)
                & (raw["metric"] == metric)
            ]

            p = part.pivot(
                index="seed",
                columns="condition",
                values=method
            )

            assert len(p) == 50
            assert not p.isna().any().any()

            did_a = (
                p["history_A"]
                - p["baseline_A"]
            )

            did_b = (
                p["history_B"]
                - p["baseline_B"]
            )

            effects = {
                "DID_A": did_a,
                "DID_B": did_b,
                "DDD": did_b - did_a
            }

            for effect, values in effects.items():

                mean, low, high, pv = (
                    statistics(values)
                )

                results.append({
                    "method": method,
                    "scenario": scenario,
                    "metric": metric,
                    "effect": effect,
                    "paired_seeds": len(values),
                    "estimate": mean,
                    "ci_lower": low,
                    "ci_upper": high,
                    "p_raw": pv
                })

results = pd.DataFrame(results)

results["p_holm"] = np.nan

for method in results["method"].unique():

    mask = results["method"] == method

    results.loc[mask, "p_holm"] = holm(
        results.loc[mask, "p_raw"]
    )

results["significant"] = (
    results["p_holm"] < 0.05
)

results.to_csv(
    "results/tactical_adaptation_statistics.csv",
    index=False
)

print("\n===== PRE/POST POSSESSION =====")

print(
    raw[raw["metric"] == "possession"]
    .groupby(["scenario", "condition"])[
        ["pre", "post", "change", "adjusted_change"]
    ]
    .mean()
    .round(5)
    .to_string()
)

print("\n===== PRIMARY POSSESSION ANALYSIS =====")

print(
    results[
        results["metric"] == "possession"
    ].round(6).to_string(index=False)
)

print("\n===== ALL TRIPLE DIFFERENCE EFFECTS =====")

print(
    results[
        results["effect"] == "DDD"
    ].round(6).to_string(index=False)
)

print("\n===== HOLM-SIGNIFICANT RESULTS =====")

significant = results[
    results["significant"]
]

if len(significant):

    print(
        significant.round(6)
        .to_string(index=False)
    )

else:
    print("No Holm-significant effects.")


COLORS = {
    "baseline_A": "#1f77b4",
    "history_A": "#ff7f0e",
    "baseline_B": "#2ca02c",
    "history_B": "#d62728"
}

for scenario in SCENARIOS:

    for metric in METRICS:

        plt.figure(figsize=(9, 5))

        for condition in CONDITIONS:

            part = curve[
                (curve["scenario"] == scenario)
                & (curve["condition"] == condition)
            ]

            stats = (
                part.groupby("relative_step")[metric]
                .agg(["mean", "sem"])
                .reset_index()
            )

            x = stats["relative_step"].to_numpy()
            y = stats["mean"].to_numpy()
            sem = stats["sem"].to_numpy()

            plt.plot(
                x, y,
                label=condition,
                color=COLORS[condition],
                linewidth=1.8
            )

            plt.fill_between(
                x,
                y - sem,
                y + sem,
                color=COLORS[condition],
                alpha=0.12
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
            scenario.replace("_", " ").title()
            + ": "
            + metric.replace("_", " ").title()
        )

        plt.legend()
        plt.grid(alpha=0.2)
        plt.tight_layout()

        plt.savefig(
            f"figures/adaptation_{scenario}_{metric}.png",
            dpi=300
        )

        plt.close()

print("\n===== GENERATED FILES =====")
print("results/tactical_adaptation_raw.csv")
print("results/tactical_adaptation_statistics.csv")
print("results/trajectory_consistency.csv")
print("12 tactical adaptation figures")

print("\nTACTICAL ADAPTATION ANALYSIS COMPLETED")
