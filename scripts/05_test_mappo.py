import sys
import time
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

import numpy as np
import torch

from envs.football_wrapper import FootballWrapper
from models.mappo import MAPPO


torch.set_num_threads(2)
torch.manual_seed(42)

env = FootballWrapper(
    opponent="tactical_switch",
    switch_step=500,
    reward_shaping=False
)

observations, state = env.reset()

print("===== Environment Dimensions =====")
print("Observation shape:", observations.shape)
print("Global state shape:", state.shape)
print("Number of agents:", env.n_agents)
print("Number of actions:", env.n_actions)

model = MAPPO(
    obs_dim=env.obs_dim,
    state_dim=env.state_dim,
    n_actions=env.n_actions
)

actor_parameters = sum(
    p.numel()
    for p in model.actor.parameters()
)

critic_parameters = sum(
    p.numel()
    for p in model.critic.parameters()
)

print("\n===== Model Information =====")
print(model)
print("Actor parameters:", actor_parameters)
print("Critic parameters:", critic_parameters)
print(
    "Total parameters:",
    actor_parameters + critic_parameters
)

print("\n===== First Action =====")

with torch.no_grad():

    actions, log_probs, value = model.act(
        torch.from_numpy(observations),
        torch.from_numpy(state)
    )

print("Actions:", actions.numpy())
print("Log probabilities:", log_probs.numpy())
print("State value:", value.item())

print("\n===== Integrated Simulation =====")

total_reward = np.zeros(3)
start = time.perf_counter()
episodes = 0

for step in range(2000):

    with torch.no_grad():

        actions, log_probs, value = model.act(
            torch.from_numpy(observations),
            torch.from_numpy(state)
        )

    observations, state, rewards, done, info = (
        env.step(actions.numpy())
    )

    total_reward += rewards

    assert observations.shape == (3, 86)
    assert state.shape == (258,)
    assert rewards.shape == (3,)

    if step % 250 == 0:

        print(
            "Global step:", step,
            "| Episode step:", info["step"],
            "| Strategy:", info["opponent_strategy"],
            "| Score:", info["score"],
            "| Value:", round(value.item(), 4)
        )

    if done:

        episodes += 1

        print(
            "Episode completed:",
            episodes,
            "| Final score:", info["score"]
        )

        observations, state = env.reset()


print("\n===== Gradient Test =====")

model.zero_grad()

obs_tensor = torch.from_numpy(observations)
state_tensor = torch.from_numpy(state)

actions, log_probs, value = model.act(
    obs_tensor,
    state_tensor
)

loss = (
    -log_probs.mean()
    + value.square().mean()
)

loss.backward()

actor_gradients = [
    p.grad for p in model.actor.parameters()
]

critic_gradients = [
    p.grad for p in model.critic.parameters()
]

assert all(
    g is not None and torch.isfinite(g).all()
    for g in actor_gradients + critic_gradients
)

print("Actor gradient: PASSED")
print("Critic gradient: PASSED")

elapsed = time.perf_counter() - start

env.close()

print("\n===== Final Results =====")
print("Total steps:", 2000)
print("Completed episodes:", episodes)
print("Total reward:", total_reward)
print("Elapsed seconds:", round(elapsed, 2))
print("Steps per second:", round(2000 / elapsed, 2))
print("MAPPO integration test PASSED!")
