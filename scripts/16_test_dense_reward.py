import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

import numpy as np

from envs.reward import DenseReward


def obs(owner, x=0.0, mode=0):
    return {
        "ball_owned_team": owner,
        "ball": np.array([x, 0.0, 0.0]),
        "game_mode": mode
    }


reward = DenseReward()


def check(name, previous, current, expected, scoring=0.0):

    value, components = reward.compute(
        previous,
        current,
        scoring
    )

    assert np.isclose(value, expected), (
        name, value, expected
    )

    print(
        f"PASS | {name:<28} "
        f"| Reward: {value:+.4f}"
    )

    return value


print("===== DENSE REWARD UNIT TEST =====")

reward.reset(obs(0))

check(
    "Maintain possession",
    obs(0), obs(0), 0.001
)

check(
    "Forward progression",
    obs(0, 0.0), obs(0, 0.05), 0.006
)

check(
    "Backward progression",
    obs(0, 0.05), obs(0, 0.0), -0.004
)

check(
    "Pass: ball becomes loose",
    obs(0), obs(-1), 0.0
)

check(
    "Pass: teammate receives",
    obs(-1), obs(0), 0.001
)

check(
    "Ball lost to opponent",
    obs(0), obs(1), -0.02
)

check(
    "Opponent maintains ball",
    obs(1), obs(1), 0.0
)

check(
    "Opponent loses control",
    obs(1), obs(-1), 0.0
)

check(
    "Ball recovery",
    obs(-1), obs(0), 0.021
)

check(
    "Goal transition",
    obs(0), obs(-1), 0.0, scoring=1.0
)

check(
    "Set-piece transition",
    obs(-1), obs(0, mode=1), 0.0
)

reward.reset(obs(-1))

check(
    "Neutral ball acquisition",
    obs(-1), obs(0), 0.001
)

print("\nALL REWARD UNIT TESTS PASSED")
