import time
import numpy as np
import gfootball.env as football_env

print("===== Custom 3v3 Environment =====")

env = football_env.create_environment(
    env_name="custom_3_vs_3",
    representation="raw",
    rewards="scoring",
    number_of_left_players_agent_controls=3,
    number_of_right_players_agent_controls=3,
    render=False,
    write_goal_dumps=False,
    write_full_episode_dumps=False,
    write_video=False
)

obs = env.reset()

print("Controlled agents:", len(obs))
print("Action space:", env.action_space)
print("Left team players:", len(obs[0]["left_team"]))
print("Right team players:", len(obs[0]["right_team"]))

print("Left team positions:")
print(obs[0]["left_team"])

print("Right team positions:")
print(obs[0]["right_team"])

print("Ball position:", obs[0]["ball"])

print("\n===== Agent Mapping =====")

for i, agent_obs in enumerate(obs):
    print(
        "Agent:", i,
        "| Active player:", agent_obs["active"],
        "| Position:",
        agent_obs["left_team"][agent_obs["active"]]
    )

assert len(obs) == 6
assert len(obs[0]["left_team"]) == 4
assert len(obs[0]["right_team"]) == 4
assert np.all(np.asarray(env.action_space.nvec) == 19)
assert len(env.action_space.nvec) == 6

print("\n===== Simulation =====")

total_reward = np.zeros(6)
episodes = 0
start = time.perf_counter()

for t in range(2000):

    actions = env.action_space.sample()

    obs, reward, done, info = env.step(actions)

    total_reward += np.asarray(reward)

    if (t + 1) % 250 == 0:
        print(
            "Step:", t + 1,
            "| Score:", obs[0]["score"],
            "| Steps left:", obs[0]["steps_left"],
            "| Ball ownership:", obs[0]["ball_owned_team"]
        )

    if done:
        episodes += 1
        obs = env.reset()

elapsed = time.perf_counter() - start

env.close()

print("\n===== Final Results =====")
print("Total steps:", 2000)
print("Completed episodes:", episodes)
print("Total reward:", total_reward)
print("Elapsed seconds:", round(elapsed, 2))
print("Steps per second:", round(2000 / elapsed, 2))
print("Custom 3v3 simulation PASSED!")
