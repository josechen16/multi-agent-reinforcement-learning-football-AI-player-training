import numpy as np


class DenseReward:

    def __init__(self):
        self.possession_weight = 0.001
        self.recovery_weight = 0.02
        self.loss_weight = 0.02
        self.progression_weight = 0.1

        self.last_owner = -1

    def reset(self, obs):
        self.last_owner = int(obs["ball_owned_team"])

    def compute(self, previous, current, scoring_reward):

        components = {
            "possession": 0.0,
            "recovery": 0.0,
            "loss": 0.0,
            "progression": 0.0
        }

        previous_owner = int(previous["ball_owned_team"])
        current_owner = int(current["ball_owned_team"])

        normal_play = (
            int(previous["game_mode"]) == 0
            and int(current["game_mode"]) == 0
            and scoring_reward == 0.0
        )

        if not normal_play:
            self.last_owner = current_owner
            return 0.0, components

        if current_owner == 0:

            components["possession"] = (
                self.possession_weight
            )

            if self.last_owner == 1:
                components["recovery"] = (
                    self.recovery_weight
                )

        if current_owner == 1 and self.last_owner == 0:

            components["loss"] = (
                -self.loss_weight
            )

        if previous_owner == 0 and current_owner == 0:

            dx = float(current["ball"][0]) - float(
                previous["ball"][0]
            )

            components["progression"] = (
                self.progression_weight
                * float(np.clip(dx, -0.1, 0.1))
            )

        if current_owner in [0, 1]:
            self.last_owner = current_owner

        reward = float(sum(components.values()))

        return reward, components
