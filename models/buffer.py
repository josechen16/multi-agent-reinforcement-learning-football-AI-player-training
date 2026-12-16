import numpy as np


class RolloutBuffer:

    def __init__(
        self,
        capacity=2048,
        n_agents=3,
        obs_dim=86,
        state_dim=258,
        gamma=0.99,
        gae_lambda=0.95
    ):

        self.capacity = capacity
        self.n_agents = n_agents
        self.gamma = gamma
        self.gae_lambda = gae_lambda

        self.observations = np.zeros(
            (capacity, n_agents, obs_dim),
            dtype=np.float32
        )

        self.states = np.zeros(
            (capacity, state_dim),
            dtype=np.float32
        )

        self.actions = np.zeros(
            (capacity, n_agents),
            dtype=np.int64
        )

        self.log_probs = np.zeros(
            (capacity, n_agents),
            dtype=np.float32
        )

        self.rewards = np.zeros(
            capacity, dtype=np.float32
        )

        self.values = np.zeros(
            capacity, dtype=np.float32
        )

        self.dones = np.zeros(
            capacity, dtype=np.float32
        )

        self.advantages = np.zeros(
            capacity, dtype=np.float32
        )

        self.returns = np.zeros(
            capacity, dtype=np.float32
        )

        self.position = 0

    def add(
        self,
        observations,
        state,
        actions,
        log_probs,
        reward,
        value,
        done
    ):

        i = self.position

        assert i < self.capacity

        self.observations[i] = observations
        self.states[i] = state
        self.actions[i] = actions
        self.log_probs[i] = log_probs
        self.rewards[i] = reward
        self.values[i] = value
        self.dones[i] = done

        self.position += 1

    def compute_gae(self, last_value):

        gae = 0.0

        for t in reversed(range(self.position)):

            if t == self.position - 1:
                next_value = last_value
            else:
                next_value = self.values[t + 1]

            non_terminal = 1.0 - self.dones[t]

            delta = (
                self.rewards[t]
                + self.gamma * next_value * non_terminal
                - self.values[t]
            )

            gae = (
                delta
                + self.gamma
                * self.gae_lambda
                * non_terminal
                * gae
            )

            self.advantages[t] = gae

        self.returns[:self.position] = (
            self.advantages[:self.position]
            + self.values[:self.position]
        )

    def reset(self):

        self.position = 0
