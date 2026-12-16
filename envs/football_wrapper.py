import numpy as np
import gfootball.env as football_env

from envs.observation import (
    encode_team_observations,
    encode_global_state,
    OBS_DIM,
    STATE_DIM,
    N_AGENTS,
    N_ACTIONS
)

from opponents.switching import OpponentController
from envs.reward import DenseReward


class FootballWrapper:

    def __init__(
        self,
        opponent="high_pressing",
        switch_step=500,
        reward_shaping=False, seed=None, reward_mode=None
    ):

        self.opponent = opponent
        self.reward_shaping = reward_shaping

        self.reward_mode = reward_mode or (
            "progression" if reward_shaping else "sparse"
        )

        if self.reward_mode not in [
            "sparse", "progression", "dense"
        ]:
            raise ValueError(self.reward_mode)

        self.dense_reward = DenseReward()

        self.n_agents = N_AGENTS
        self.n_actions = N_ACTIONS
        self.obs_dim = OBS_DIM
        self.state_dim = STATE_DIM

        self.seed = seed

        config_options = {}

        if seed is not None:
            config_options["game_engine_random_seed"] = int(seed)
            config_options["reverse_team_processing"] = False

        self.env = football_env.create_environment(
            env_name="custom_3_vs_3",
            representation="raw",
            rewards="scoring",
            number_of_left_players_agent_controls=3,
            number_of_right_players_agent_controls=3,
            render=False,
            write_goal_dumps=False,
            write_full_episode_dumps=False,
            write_video=False,
            other_config_options=config_options
        )

        self.controller = OpponentController(
            opponent,
            switch_step=switch_step
        )

        self.raw_obs = None
        self.step_count = 0

    def reset(self):

        self.raw_obs = self.env.reset()
        self.dense_reward.reset(self.raw_obs[0])
        self.controller.reset()
        self.step_count = 0

        observations = encode_team_observations(
            self.raw_obs
        )

        state = encode_global_state(
            self.raw_obs
        )

        return observations, state

    def step(self, actions):

        actions = np.asarray(
            actions, dtype=np.int64
        ).reshape(-1)

        assert actions.shape == (3,)
        assert np.all(actions >= 0)
        assert np.all(actions < self.n_actions)

        previous_obs = dict(self.raw_obs[0])
        previous_obs["ball"] = np.array(
            previous_obs["ball"], copy=True
        )

        strategy = self.controller.current_strategy()

        opponent_actions = self.controller.act(
            self.raw_obs[3:6]
        )

        all_actions = (
            actions.tolist() + opponent_actions
        )

        raw_obs, rewards, done, info = (
            self.env.step(all_actions)
        )

        self.raw_obs = raw_obs
        self.step_count += 1

        team_reward = float(
            np.mean(np.asarray(rewards)[:3])
        )

        scoring_reward = team_reward
        shaping_reward = 0.0

        reward_components = {}

        if self.reward_mode == "progression":

            previous_owner = int(
                previous_obs["ball_owned_team"]
            )

            current_owner = int(
                raw_obs[0]["ball_owned_team"]
            )

            previous_ball_x = float(
                previous_obs["ball"][0]
            )

            current_ball_x = float(
                raw_obs[0]["ball"][0]
            )

            if (
                previous_owner == 0
                and current_owner == 0
                and scoring_reward == 0.0
                and previous_obs["game_mode"] == 0
                and raw_obs[0]["game_mode"] == 0
            ):

                shaping_reward += 0.05 * np.clip(
                    current_ball_x - previous_ball_x,
                    -0.1,
                    0.1
                )

            team_reward += shaping_reward

        elif self.reward_mode == "dense":

            shaping_reward, reward_components = (
                self.dense_reward.compute(
                    previous_obs,
                    raw_obs[0],
                    scoring_reward
                )
            )

            team_reward += shaping_reward

        agent_rewards = np.full(
            3,
            team_reward,
            dtype=np.float32
        )

        observations = encode_team_observations(
            self.raw_obs
        )

        state = encode_global_state(
            self.raw_obs
        )

        info = dict(info)

        info.update({
            "score": list(raw_obs[0]["score"]),
            "step": self.step_count,
            "opponent_strategy": strategy,
            "scoring_reward": scoring_reward,
            "shaping_reward": float(shaping_reward),
            "reward_mode": self.reward_mode,
            "reward_components": reward_components,
            "ball_owned_team": int(
                raw_obs[0]["ball_owned_team"]
            )
        })

        return (
            observations,
            state,
            agent_rewards,
            bool(done),
            info
        )

    def close(self):

        self.env.close()
