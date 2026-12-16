import numpy as np
import torch
import torch.nn as nn

from torch.distributions import Categorical


def init_layer(layer, gain=np.sqrt(2)):

    nn.init.orthogonal_(
        layer.weight,
        gain=gain
    )

    nn.init.constant_(layer.bias, 0.0)

    return layer


class Actor(nn.Module):

    def __init__(
        self,
        obs_dim=86,
        n_actions=19,
        hidden_dim=128
    ):

        super().__init__()

        self.network = nn.Sequential(
            init_layer(
                nn.Linear(obs_dim, hidden_dim)
            ),
            nn.Tanh(),
            init_layer(
                nn.Linear(hidden_dim, hidden_dim)
            ),
            nn.Tanh(),
            init_layer(
                nn.Linear(hidden_dim, n_actions),
                gain=0.01
            )
        )

    def forward(self, observations):

        return self.network(observations)


class Critic(nn.Module):

    def __init__(
        self,
        state_dim=258,
        hidden_dim=128
    ):

        super().__init__()

        self.network = nn.Sequential(
            init_layer(
                nn.Linear(state_dim, hidden_dim)
            ),
            nn.Tanh(),
            init_layer(
                nn.Linear(hidden_dim, hidden_dim)
            ),
            nn.Tanh(),
            init_layer(
                nn.Linear(hidden_dim, 1),
                gain=1.0
            )
        )

    def forward(self, state):

        return self.network(state).squeeze(-1)


class MAPPO(nn.Module):

    def __init__(
        self,
        obs_dim=86,
        state_dim=258,
        n_actions=19,
        hidden_dim=128
    ):

        super().__init__()

        self.actor = Actor(
            obs_dim,
            n_actions,
            hidden_dim
        )

        self.critic = Critic(
            state_dim,
            hidden_dim
        )

    def act(
        self,
        observations,
        state,
        deterministic=False
    ):

        logits = self.actor(observations)

        distribution = Categorical(
            logits=logits
        )

        if deterministic:
            actions = logits.argmax(dim=-1)
        else:
            actions = distribution.sample()

        log_probs = distribution.log_prob(
            actions
        )

        values = self.critic(state)

        return actions, log_probs, values

    def evaluate_actions(
        self,
        observations,
        states,
        actions
    ):

        logits = self.actor(observations)

        distribution = Categorical(
            logits=logits
        )

        log_probs = distribution.log_prob(
            actions
        )

        entropy = distribution.entropy()

        values = self.critic(states)

        return log_probs, entropy, values
