import numpy as np
import gfootball.env as football_env
from gfootball.env import football_action_set

print("===== GRF Action Mapping =====")

for i, action in enumerate(football_action_set.action_set_dict["default"]):
    print(i, action)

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

print("\n===== Left Agent Perspective =====")
print("Own team:", obs[0]["left_team"])
print("Opponent team:", obs[0]["right_team"])
print("Ball:", obs[0]["ball"])
print("Active player:", obs[0]["active"])

print("\n===== Right Agent Perspective =====")
print("Own team:", obs[3]["left_team"])
print("Opponent team:", obs[3]["right_team"])
print("Ball:", obs[3]["ball"])
print("Active player:", obs[3]["active"])

print("\n===== Coordinate Consistency =====")

print(
    "Mirrored team positions:",
    np.allclose(
        obs[0]["right_team"],
        -obs[3]["left_team"]
    )
)

print("\n===== Movement Direction Test =====")

before = np.array([
    o["left_team"][o["active"]].copy()
    for o in obs
])

for t in range(20):
    obs, reward, done, info = env.step([5] * 6)
    if done:
        raise RuntimeError("Unexpected episode termination")

after = np.array([
    o["left_team"][o["active"]].copy()
    for o in obs
])

for i in range(6):
    print(
        "Agent:", i,
        "| Before:", np.round(before[i], 4),
        "| After:", np.round(after[i], 4),
        "| Delta:", np.round(after[i] - before[i], 4)
    )

env.close()

print("\nAction inspection completed.")
