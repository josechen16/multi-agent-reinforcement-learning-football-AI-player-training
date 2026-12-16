import numpy as np


OBS_DIM = 86
STATE_DIM = 258
N_AGENTS = 3
N_ACTIONS = 19


def one_hot(index, size):

    result = np.zeros(size, dtype=np.float32)

    if 0 <= int(index) < size:
        result[int(index)] = 1.0

    return result


def encode_observation(obs):

    own_team = np.asarray(
        obs["left_team"], dtype=np.float32
    )

    opponent_team = np.asarray(
        obs["right_team"], dtype=np.float32
    )

    own_direction = np.asarray(
        obs["left_team_direction"],
        dtype=np.float32
    )

    opponent_direction = np.asarray(
        obs["right_team_direction"],
        dtype=np.float32
    )

    ball = np.asarray(
        obs["ball"], dtype=np.float32
    )

    ball_direction = np.asarray(
        obs["ball_direction"], dtype=np.float32
    )

    active = int(obs["active"])
    position = own_team[active]

    ownership = one_hot(
        int(obs["ball_owned_team"]) + 1,
        3
    )

    owner_player = one_hot(
        int(obs["ball_owned_player"]) + 1,
        5
    )

    agent_id = one_hot(active - 1, 3)

    relative_ball = ball[:2] - position

    relative_own = own_team - position

    relative_opponent = opponent_team - position

    sticky = np.asarray(
        obs["sticky_actions"],
        dtype=np.float32
    )

    score = obs["score"]

    score_difference = np.array([
        np.clip(
            (score[0] - score[1]) / 5.0,
            -1.0,
            1.0
        )
    ], dtype=np.float32)

    remaining_time = np.array([
        np.clip(
            obs["steps_left"] / 1000.0,
            0.0,
            1.0
        )
    ], dtype=np.float32)

    game_mode = one_hot(
        obs["game_mode"], 7
    )

    features = np.concatenate([
        own_team.flatten(),
        opponent_team.flatten(),
        own_direction.flatten(),
        opponent_direction.flatten(),
        ball,
        ball_direction,
        ownership,
        owner_player,
        agent_id,
        relative_ball,
        relative_own.flatten(),
        relative_opponent.flatten(),
        sticky.flatten(),
        score_difference,
        remaining_time,
        game_mode
    ]).astype(np.float32)

    assert features.shape == (OBS_DIM,), (
        features.shape
    )

    assert np.isfinite(features).all()

    return features


def encode_team_observations(observations):

    return np.stack([
        encode_observation(obs)
        for obs in observations[:N_AGENTS]
    ])


def encode_global_state(observations):

    return encode_team_observations(
        observations
    ).flatten()
