from . import *


def build_scenario(builder):

    config = builder.config()

    config.game_duration = 1000
    config.deterministic = False
    config.offsides = False

    config.end_episode_on_score = False
    config.end_episode_on_out_of_play = False
    config.end_episode_on_possession_change = False

    config.left_team_difficulty = 0.1
    config.right_team_difficulty = 0.1

    builder.SetBallPosition(0.0, 0.0)

    # Learning team
    builder.SetTeam(Team.e_Left)

    builder.AddPlayer(
        -1.0, 0.0,
        e_PlayerRole_GK,
        controllable=False
    )

    builder.AddPlayer(-0.25, -0.18, e_PlayerRole_LM)
    builder.AddPlayer(-0.10, 0.00, e_PlayerRole_CF)
    builder.AddPlayer(-0.25, 0.18, e_PlayerRole_RM)

    # Opponent team
    builder.SetTeam(Team.e_Right)

    builder.AddPlayer(
        -1.0, 0.0,
        e_PlayerRole_GK,
        controllable=False
    )

    builder.AddPlayer(-0.25, -0.18, e_PlayerRole_LM)
    builder.AddPlayer(-0.10, 0.00, e_PlayerRole_CF)
    builder.AddPlayer(-0.25, 0.18, e_PlayerRole_RM)
