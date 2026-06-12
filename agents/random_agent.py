import numpy as np
from typing import Tuple
from agents.base_agent import BaseAgent

class RandomAgent(BaseAgent):
    def __init__(self, action_size: int = 4, seed: int = None):
        super().__init__(action_size)
        self.np_random = np.random.RandomState(seed)

    def act(self, state: Tuple[int, int, int], valid_actions: list = None, evaluation: bool = False) -> int:
        """
        Choose a random action.
        """
        if valid_actions is None:
            valid_actions = [0, 1, 2, 3]
        return int(self.np_random.choice(valid_actions))
