import sys
import csv
import time
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

import numpy as np
import gfootball.env as football_env

from opponents.switching import OpponentController


SCENARIOS = [
    "high_pressing",
    "compact_defense",
    "tactical_switch"
]

EPISODES = 10
SWITCH_STEP = 500

rng = np.random.default_rng(42)

rows = []


def create_env():

    return football_env.create_environment(
        env_name="custom_3_vs_3",
        representation="raw",
        rewards="scoring",
        number_of_left_players_agent_controls=3,
        number_of_right_players_agent_controls=3,
        render=False,
        write_goal_dumps=False,
        write_full_episode_dumps=False,
        write_video=False
    )


def collect_metrics(obs):

    players = np.asarray(
        obs["left_team"]
    )[1:]

    ball = np.asarray(obs["ball"][:2])

    center = players.mean(axis=0)

    distances = np.linalg.norm(
        players - ball,
        axis=1
    )

    return {
        "distance_to_ball": float(distances.mean()),
        "nearest_to_ball": float(distances.min()),
        "defensive_line_x": float(players[:, 0].mean()),
        "distance_to_own_goal": float(
            np.linalg.norm(
                players - np.array([-1.0, 0.0]),
                axis=1
            ).mean()
        ),
        "team_spread": float(
            np.linalg.norm(
                players - center,
                axis=1
            ).mean()
        ),
        "ball_owned_team": int(obs["ball_owned_team"])
    }


start = time.perf_counter()

for scenario in SCENARIOS:

    print(f"\n===== {scenario} =====")

    env = create_env()

    controller = OpponentController(
        scenario,
        switch_step=SWITCH_STEP
    )

    for episode in range(EPISODES):

        obs = env.reset()
        controller.reset()

        done = False
        step = 0

        while not done:

            strategy = controller.current_strategy()

            metrics = collect_metrics(obs[3])

            rows.append({
                "scenario": scenario,
                "episode": episode,
                "step": step,
                "strategy": strategy,
                **metrics
            })

            left_actions = rng.integers(
                0, 19, size=3
            ).tolist()

            right_actions = controller.act(obs[3:6])

            actions = left_actions + right_actions

            obs, reward, done, info = env.step(actions)

            step += 1

            if step > 1200:
                raise RuntimeError(
                    "Episode exceeded expected duration"
                )

        print(
            f"Episode {episode + 1:02d}"
            f" | Steps: {step}"
            f" | Score: {obs[0]['score']}"
        )

    env.close()


output = Path("results/04_opponent_metrics.csv")

with output.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)


print("\n===== Defensive Behavior Summary =====")

metric_names = [
    "distance_to_ball",
    "nearest_to_ball",
    "defensive_line_x",
    "distance_to_own_goal",
    "team_spread"
]

for scenario in SCENARIOS:

    for strategy in [
        "high_pressing",
        "compact_defense"
    ]:

        subset = [
            row for row in rows
            if row["scenario"] == scenario
            and row["strategy"] == strategy
            and row["ball_owned_team"] != 0
        ]

        if not subset:
            continue

        print(f"\nScenario: {scenario}")
        print(f"Strategy: {strategy}")
        print(f"Defensive samples: {len(subset)}")

        for metric in metric_names:

            values = [
                row[metric]
                for row in subset
            ]

            print(
                f"{metric}: "
                f"{np.mean(values):.4f}"
            )


print("\n===== Final Results =====")
print("Total records:", len(rows))
print("Elapsed seconds:", round(
    time.perf_counter() - start, 2
))
print("Saved:", output)
print("Opponent strategy test completed.")
