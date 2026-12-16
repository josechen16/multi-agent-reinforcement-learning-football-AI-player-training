from envs.football_wrapper import FootballWrapper
from envs.opponent_history import OpponentHistory


class HistoryFootballWrapper(FootballWrapper):

    def __init__(
        self,
        opponent="tactical_switch",
        switch_step=500,
        reward_shaping=False,
        history_window=10,
        seed=None,
        reward_mode=None
    ):

        super().__init__(
            opponent=opponent,
            switch_step=switch_step,
            reward_shaping=reward_shaping,
            seed=seed,
            reward_mode=reward_mode
        )

        self.history = OpponentHistory(
            window=history_window
        )

        self.base_obs_dim = self.obs_dim

        self.obs_dim += self.history.dimension

    def reset(self):

        observations, state = super().reset()

        self.history.reset(
            self.raw_obs[0]
        )

        augmented = self.history.augment(
            observations
        )

        return augmented, state

    def step(self, actions):

        observations, state, rewards, done, info = (
            super().step(actions)
        )

        self.history.update(
            self.raw_obs[0]
        )

        augmented = self.history.augment(
            observations
        )

        return (
            augmented,
            state,
            rewards,
            done,
            info
        )
