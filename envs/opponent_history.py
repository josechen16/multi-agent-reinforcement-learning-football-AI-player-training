from collections import deque

import numpy as np


HISTORY_FEATURE_DIM = 10


def extract_opponent_features(obs):

    opponents = np.asarray(
        obs["right_team"],
        dtype=np.float32
    )[1:]

    directions = np.asarray(
        obs["right_team_direction"],
        dtype=np.float32
    )[1:]

    ball = np.asarray(
        obs["ball"][:2],
        dtype=np.float32
    )

    distances = np.linalg.norm(
        opponents - ball,
        axis=1
    )

    speeds = np.linalg.norm(
        directions,
        axis=1
    )

    defensive_line = float(
        -opponents[:, 0].mean()
    )

    center = opponents.mean(axis=0)

    team_spread = float(
        np.linalg.norm(
            opponents - center,
            axis=1
        ).mean()
    )

    nearest_distance = float(
        distances.min()
    )

    opponent_possession = float(
        obs["ball_owned_team"] == 1
    )

    features = np.concatenate([
        distances,
        speeds,
        np.array([
            defensive_line,
            team_spread,
            nearest_distance,
            opponent_possession
        ], dtype=np.float32)
    ]).astype(np.float32)

    assert features.shape == (
        HISTORY_FEATURE_DIM,
    )

    assert np.isfinite(features).all()

    return features


class OpponentHistory:

    def __init__(self, window=10):

        if window <= 0:
            raise ValueError(
                "History window must be positive"
            )

        self.window = window

        self.history = deque(
            maxlen=window
        )

    @property
    def dimension(self):

        return (
            self.window * HISTORY_FEATURE_DIM
        )

    def reset(self, obs):

        self.history.clear()

        initial = extract_opponent_features(obs)

        for _ in range(self.window):

            self.history.append(
                initial.copy()
            )

    def update(self, obs):

        self.history.append(
            extract_opponent_features(obs)
        )

    def vector(self):

        assert len(self.history) == self.window

        return np.concatenate(
            list(self.history)
        ).astype(np.float32)

    def augment(self, observations):

        history = self.vector()

        repeated_history = np.repeat(
            history[None, :],
            observations.shape[0],
            axis=0
        )

        return np.concatenate([
            observations,
            repeated_history
        ], axis=1).astype(np.float32)
