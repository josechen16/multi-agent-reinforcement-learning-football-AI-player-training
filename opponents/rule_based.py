import numpy as np


IDLE = 0
LEFT = 1
TOP_LEFT = 2
TOP = 3
TOP_RIGHT = 4
RIGHT = 5
BOTTOM_RIGHT = 6
BOTTOM = 7
BOTTOM_LEFT = 8
LONG_PASS = 9
HIGH_PASS = 10
SHORT_PASS = 11
SHOT = 12
SPRINT = 13
RELEASE_DIRECTION = 14
RELEASE_SPRINT = 15
SLIDING = 16
DRIBBLE = 17
RELEASE_DRIBBLE = 18


DIRECTIONS = {
    LEFT: (-1, 0),
    TOP_LEFT: (-1, -1),
    TOP: (0, -1),
    TOP_RIGHT: (1, -1),
    RIGHT: (1, 0),
    BOTTOM_RIGHT: (1, 1),
    BOTTOM: (0, 1),
    BOTTOM_LEFT: (-1, 1),
}


def move_towards(position, target, tolerance=0.025):

    delta = np.asarray(target) - np.asarray(position)

    if np.linalg.norm(delta) < tolerance:
        return RELEASE_DIRECTION

    delta = delta / np.linalg.norm(delta)

    best_action = RELEASE_DIRECTION
    best_score = -np.inf

    for action, direction in DIRECTIONS.items():

        direction = np.asarray(direction, dtype=float)
        direction /= np.linalg.norm(direction)

        score = np.dot(delta, direction)

        if score > best_score:
            best_score = score
            best_action = action

    return best_action


def attacking_action(obs):

    active = int(obs["active"])
    position = np.asarray(obs["left_team"][active])
    ball = np.asarray(obs["ball"][:2])

    owns_ball = (
        obs["ball_owned_team"] == 0
        and obs["ball_owned_player"] == active
    )

    if owns_ball:

        if position[0] > 0.65:
            return SHOT

        opponents = np.asarray(obs["right_team"])
        nearest = np.min(
            np.linalg.norm(opponents - position, axis=1)
        )

        if nearest < 0.07:
            return SHORT_PASS

        return move_towards(position, [0.90, 0.0])

    lane = {
        1: -0.18,
        2: 0.0,
        3: 0.18
    }.get(active, 0.0)

    target = [
        np.clip(ball[0] + 0.12, -0.8, 0.85),
        lane
    ]

    return move_towards(position, target)


def high_pressing_action(obs):

    if obs["ball_owned_team"] == 0:
        return attacking_action(obs)

    active = int(obs["active"])
    position = np.asarray(obs["left_team"][active])
    ball = np.asarray(obs["ball"][:2])

    offset = {
        1: -0.045,
        2: 0.0,
        3: 0.045
    }.get(active, 0.0)

    target = ball + np.array([0.0, offset])

    return move_towards(position, target, tolerance=0.015)


def compact_defense_action(obs):

    if obs["ball_owned_team"] == 0:
        return attacking_action(obs)

    active = int(obs["active"])
    position = np.asarray(obs["left_team"][active])
    ball = np.asarray(obs["ball"][:2])

    line_x = np.clip(
        ball[0] - 0.25,
        -0.78,
        -0.35
    )

    lane = {
        1: -0.09,
        2: 0.0,
        3: 0.09
    }.get(active, 0.0)

    center_y = np.clip(ball[1] * 0.35, -0.12, 0.12)

    target = np.array([
        line_x,
        center_y + lane
    ])

    if active == 2:
        target[0] += 0.035

    teammates = np.asarray(obs["left_team"])[1:]

    distances = np.linalg.norm(
        teammates - ball,
        axis=1
    )

    nearest_player = int(np.argmin(distances)) + 1

    if (
        active == nearest_player
        and np.linalg.norm(position - ball) < 0.13
        and ball[0] < -0.25
    ):
        target = ball

    return move_towards(position, target)


def get_team_actions(observations, strategy):

    if strategy == "high_pressing":
        policy = high_pressing_action

    elif strategy == "compact_defense":
        policy = compact_defense_action

    else:
        raise ValueError(
            f"Unknown strategy: {strategy}"
        )

    return [
        int(policy(obs))
        for obs in observations
    ]
