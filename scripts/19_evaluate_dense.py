import sys
import argparse
import random
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

import numpy as np
import pandas as pd
import torch

from models.mappo import MAPPO
from envs.football_wrapper import FootballWrapper
from envs.history_wrapper import HistoryFootballWrapper


parser = argparse.ArgumentParser()

parser.add_argument(
    "--episodes",
    type=int,
    default=10
)

parser.add_argument(
    "--seed",
    type=int,
    default=2027
)

parser.add_argument(
    "--deterministic",
    action="store_true"
)

parser.add_argument(
    "--name",
    default="pilot_eval"
)

args = parser.parse_args()

torch.set_num_threads(2)

Path("results").mkdir(exist_ok=True)

MODELS = {
    "baseline":
        "checkpoints/baseline_dense_500k_seed42_final.pt",

    "history":
        "checkpoints/history_dense_500k_seed42_final.pt"
}

SCENARIOS = [
    "high_pressing",
    "compact_defense",
    "random_switch",
    "reverse_switch"
]

episode_records = []
step_records = []


for model_name, checkpoint_path in MODELS.items():

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    model = MAPPO(
        obs_dim=checkpoint["obs_dim"],
        state_dim=checkpoint["state_dim"],
        n_actions=19
    )

    model.load_state_dict(checkpoint["model"])
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    for scenario in SCENARIOS:

        print(
            f"\n===== {model_name} | {scenario} =====",
            flush=True
        )

        for episode in range(args.episodes):

            episode_seed = args.seed + episode

            random.seed(episode_seed)
            np.random.seed(episode_seed)
            torch.manual_seed(episode_seed)

            kwargs = {
                "opponent": scenario,
                "switch_step": 500,
                "reward_shaping": False,
                "seed": episode_seed
            }

            if model_name == "history":

                env = HistoryFootballWrapper(
                    history_window=10,
                    **kwargs
                )

            else:

                env = FootballWrapper(**kwargs)

            env.controller.rng = (
                np.random.default_rng(episode_seed)
            )

            observations, state = env.reset()

            switch_step = (
                env.controller.actual_switch_step
            )

            if scenario in [
                "high_pressing",
                "compact_defense"
            ]:
                switch_step = -1

            done = False
            local_step = 0

            possession = 0
            opponent_possession = 0
            recoveries = 0
            progression = 0.0
            passes = 0
            shots = 0

            while not done:

                raw = env.raw_obs[0]

                previous_owner = int(
                    raw["ball_owned_team"]
                )

                previous_ball_x = float(
                    raw["ball"][0]
                )

                previous_mode = int(
                    raw["game_mode"]
                )

                owner_player = int(
                    raw["ball_owned_player"]
                )

                with torch.no_grad():

                    actions, _, _ = model.act(
                        torch.as_tensor(
                            observations,
                            dtype=torch.float32
                        ),
                        torch.as_tensor(
                            state,
                            dtype=torch.float32
                        ),
                        deterministic=args.deterministic
                    )

                actions = actions.cpu().numpy()

                pass_attempt = 0
                shot_attempt = 0

                if previous_owner == 0:

                    for i in range(3):

                        active = int(
                            env.raw_obs[i]["active"]
                        )

                        if active == owner_player:

                            if actions[i] in [9, 10, 11]:
                                pass_attempt += 1

                            if actions[i] == 12:
                                shot_attempt += 1

                observations, state, rewards, done, info = (
                    env.step(actions)
                )

                current_raw = env.raw_obs[0]

                current_owner = int(
                    current_raw["ball_owned_team"]
                )

                current_ball_x = float(
                    current_raw["ball"][0]
                )

                current_mode = int(
                    current_raw["game_mode"]
                )

                normal_play = (
                    previous_mode == 0
                    and current_mode == 0
                    and info["scoring_reward"] == 0
                )

                recovery = int(
                    normal_play
                    and previous_owner != 0
                    and current_owner == 0
                )

                forward_progress = 0.0

                if (
                    normal_play
                    and previous_owner == 0
                    and current_owner == 0
                ):

                    forward_progress = max(
                        0.0,
                        current_ball_x - previous_ball_x
                    )

                possession += int(current_owner == 0)

                opponent_possession += int(
                    current_owner == 1
                )

                recoveries += recovery
                progression += forward_progress
                passes += pass_attempt
                shots += shot_attempt

                if switch_step < 0:

                    phase = "stationary"
                    relative_step = None

                else:

                    relative_step = (
                        local_step - switch_step
                    )

                    phase = (
                        "pre_switch"
                        if relative_step < 0
                        else "post_switch"
                    )

                step_records.append({
                    "model": model_name,
                    "scenario": scenario,
                    "episode": episode + 1,
                    "seed": episode_seed,
                    "step": local_step,
                    "switch_step": switch_step,
                    "relative_step": relative_step,
                    "phase": phase,
                    "strategy": info["opponent_strategy"],
                    "possession": int(current_owner == 0),
                    "opponent_possession":
                        int(current_owner == 1),
                    "ball_x": current_ball_x,
                    "recovery": recovery,
                    "progression": forward_progress,
                    "pass_attempt": pass_attempt,
                    "shot_attempt": shot_attempt,
                    "scoring_reward":
                        info["scoring_reward"],
                    "action_1": int(actions[0]),
                    "action_2": int(actions[1]),
                    "action_3": int(actions[2])
                })

                local_step += 1

            gf, ga = info["score"]

            episode_records.append({
                "model": model_name,
                "scenario": scenario,
                "episode": episode + 1,
                "seed": episode_seed,
                "steps": local_step,
                "switch_step": switch_step,
                "goals_for": gf,
                "goals_against": ga,
                "goal_difference": gf - ga,
                "win": int(gf > ga),
                "draw": int(gf == ga),
                "possession_rate":
                    possession / local_step,
                "opponent_possession_rate":
                    opponent_possession / local_step,
                "recoveries": recoveries,
                "ball_progression": progression,
                "pass_attempts": passes,
                "shot_attempts": shots
            })

            env.close()

            print(
                f"Episode {episode+1:03d}"
                f" | Score {gf}-{ga}"
                f" | Possession "
                f"{possession/local_step:.2%}"
                f" | Passes {passes}"
                f" | Shots {shots}"
                f" | Switch {switch_step}",
                flush=True
            )

            pd.DataFrame(episode_records).to_csv(
                f"results/{args.name}_episodes.csv",
                index=False
            )


episodes_df = pd.DataFrame(episode_records)
steps_df = pd.DataFrame(step_records)

steps_df.to_csv(
    f"results/{args.name}_steps.csv",
    index=False
)

summary = episodes_df.groupby(
    ["model", "scenario"]
).agg(
    games=("episode", "count"),
    win_rate=("win", "mean"),
    draw_rate=("draw", "mean"),
    goals_for=("goals_for", "mean"),
    goals_against=("goals_against", "mean"),
    goal_difference=("goal_difference", "mean"),
    possession=("possession_rate", "mean"),
    recoveries=("recoveries", "mean"),
    progression=("ball_progression", "mean"),
    passes=("pass_attempts", "mean"),
    shots=("shot_attempts", "mean")
).reset_index()

summary.to_csv(
    f"results/{args.name}_summary.csv",
    index=False
)

print("\n===== EVALUATION SUMMARY =====")

print(summary.round(4).to_string(index=False))

print("\nTotal matches:", len(episodes_df))
print("Total recorded steps:", len(steps_df))
print("Evaluation completed.")
