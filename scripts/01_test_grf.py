import platform
import numpy as np
import gfootball.env as football_env

print("===== System Information =====")
print("Architecture:", platform.machine())
print("NumPy:", np.__version__)

print("\n===== Creating GRF Environment =====")

env = football_env.create_environment(
    env_name="academy_3_vs_1_with_keeper",
    representation="raw",
    rewards="scoring",
    number_of_left_players_agent_controls=3,
    number_of_right_players_agent_controls=0,
    render=False,
    write_goal_dumps=False,
    write_full_episode_dumps=False,
    write_video=False
)

obs = env.reset()

print("Environment created successfully!")
print("Number of controlled agents:", len(obs))
print("Action space:", env.action_space)

print("\n===== Observation Information =====")
print("Observation keys:", list(obs[0].keys()))
print("Left team positions:", obs[0]["left_team"])
print("Right team positions:", obs[0]["right_team"])
print("Ball position:", obs[0]["ball"])

print("\n===== Running Simulation =====")

total_reward = np.zeros(3)
steps = 0
episodes = 0

for t in range(500):
    actions = env.action_space.sample()

    obs, reward, done, info = env.step(actions)

    total_reward += np.asarray(reward)
    steps += 1

    if (t + 1) % 100 == 0:
        print(
            "Step:", t + 1,
            "| Score:", obs[0]["score"],
            "| Ball:", obs[0]["ball"]
        )

    if done:
        episodes += 1
        obs = env.reset()

env.close()

print("\n===== Final Results =====")
print("Total steps:", steps)
print("Completed episodes:", episodes)
print("Total reward:", total_reward)
print("GRF simulation test PASSED!")
