import numpy as np

from opponents.rule_based import get_team_actions


class OpponentController:

    def __init__(
        self,
        scenario,
        switch_step=500,
        seed=None
    ):

        valid_scenarios = [
            "high_pressing",
            "compact_defense",
            "tactical_switch",
            "random_switch",
            "reverse_switch"
        ]

        if scenario not in valid_scenarios:
            raise ValueError(scenario)

        self.scenario = scenario
        self.switch_step = switch_step
        self.rng = np.random.default_rng(seed)

        self.reset()

    def reset(self):

        self.step_count = 0

        if self.scenario == "random_switch":

            self.actual_switch_step = int(
                self.rng.integers(300, 701)
            )

        else:

            self.actual_switch_step = self.switch_step

    def current_strategy(self):

        if self.scenario in [
            "high_pressing",
            "compact_defense"
        ]:

            return self.scenario

        if self.scenario == "reverse_switch":

            if self.step_count < self.actual_switch_step:
                return "compact_defense"

            return "high_pressing"

        if self.step_count < self.actual_switch_step:

            return "high_pressing"

        return "compact_defense"

    def act(self, observations):

        strategy = self.current_strategy()

        actions = get_team_actions(
            observations,
            strategy
        )

        self.step_count += 1

        return actions
