import sys
import hashlib
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

import numpy as np

from envs.football_wrapper import FootballWrapper


def run(seed):

    env = FootballWrapper(
        opponent="random_switch",
        reward_shaping=True,
        seed=seed
    )

    env.controller.rng = np.random.default_rng(seed)

    action_rng = np.random.default_rng(999)

    digest = hashlib.sha256()

    scores = []
    switch_steps = []

    try:

        for episode in range(3):

            observations, state = env.reset()

            switch_steps.append(
                env.controller.actual_switch_step
            )

            digest.update(observations.tobytes())
            digest.update(state.tobytes())

            done = False

            while not done:

                actions = action_rng.integers(
                    0, 19, size=3
                )

                observations, state, rewards, done, info = (
                    env.step(actions)
                )

                digest.update(observations.tobytes())
                digest.update(state.tobytes())
                digest.update(rewards.tobytes())

            scores.append(info["score"])

    finally:

        env.close()

    result = {
        "seed": seed,
        "hash": digest.hexdigest(),
        "scores": scores,
        "switch_steps": switch_steps
    }

    print(result)

    return result


print("===== Reproducibility Test =====")

a = run(42)
b = run(42)
c = run(123)

assert a["hash"] == b["hash"], (
    "Same-seed trajectories differ"
)

assert a["switch_steps"] == b["switch_steps"]

assert a["hash"] != c["hash"], (
    "Different seeds produced identical trajectories"
)

print("Same-seed reproducibility: PASSED")
print("Different-seed variation: PASSED")
print("Opponent switching reproducibility: PASSED")
print("GRF seed test PASSED!")
