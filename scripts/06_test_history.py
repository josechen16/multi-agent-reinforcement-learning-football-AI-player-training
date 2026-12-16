import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

import numpy as np
import torch

from envs.history_wrapper import HistoryFootballWrapper
from models.mappo import MAPPO


torch.set_num_threads(2)
torch.manual_seed(42)

env = HistoryFootballWrapper(
    opponent="tactical_switch",
    switch_step=500,
    reward_shaping=True,
    history_window=10
)

observations, state = env.reset()

print("===== History Environment =====")
print("Base observation:", env.base_obs_dim)
print("History dimension:", env.history.dimension)
print("Augmented observation:", observations.shape)
print("Centralized state:", state.shape)

assert observations.shape == (3, 186)
assert state.shape == (258,)

initial_history = env.history.vector().copy()

model = MAPPO(
    obs_dim=env.obs_dim,
    state_dim=env.state_dim,
    n_actions=env.n_actions
)

print("\n===== Model Parameters =====")

print("Actor:", sum(
    p.numel()
    for p in model.actor.parameters()
))

print("Critic:", sum(
    p.numel()
    for p in model.critic.parameters()
))

print("Total:", sum(
    p.numel()
    for p in model.parameters()
))

print("\n===== Simulation Test =====")

history_changed = False
episodes = 0

for step in range(2002):

    with torch.no_grad():

        actions, log_probs, value = model.act(
            torch.from_numpy(observations),
            torch.from_numpy(state)
        )

    observations, state, rewards, done, info = (
        env.step(actions.numpy())
    )

    assert observations.shape == (3, 186)
    assert state.shape == (258,)
    assert np.isfinite(observations).all()

    if not np.allclose(
        initial_history,
        env.history.vector()
    ):

        history_changed = True

    if step % 250 == 0:

        print(
            "Step:", step,
            "| Strategy:", info["opponent_strategy"],
            "| Score:", info["score"],
            "| History norm:",
            round(
                np.linalg.norm(
                    env.history.vector()
                ), 4
            )
        )

    if done:

        episodes += 1

        observations, state = env.reset()

        history_matrix = (
            env.history.vector().reshape(10, 10)
        )

        assert np.allclose(
            history_matrix,
            history_matrix[0]
        )

        print("Episode reset: PASSED")

assert history_changed

print("\n===== Gradient Test =====")

actions, log_probs, value = model.act(
    torch.from_numpy(observations),
    torch.from_numpy(state)
)

loss = -log_probs.mean() + value.square().mean()

loss.backward()

assert all(
    p.grad is not None
    and torch.isfinite(p.grad).all()
    for p in model.parameters()
)

env.close()

print("History update: PASSED")
print("History reset: PASSED")
print("Actor gradient: PASSED")
print("Critic gradient: PASSED")
print("Completed episodes:", episodes)
print("Opponent-Aware MAPPO integration PASSED!")
