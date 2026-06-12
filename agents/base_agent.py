import abc
import numpy as np
from typing import Tuple, Any

class BaseAgent(abc.ABC):
    """
    Abstract Base class for all reinforcement learning and baseline agents.
    """
    def __init__(self, action_size: int = 4):
        self.action_size = action_size

    @abc.abstractmethod
    def act(self, state: Tuple[int, int, int], evaluation: bool = False) -> int:
        """
        Select an action for the given state.
        
        Args:
            state (tuple): The current state.
            evaluation (bool): If True, run in evaluation mode (e.g. epsilon = 0).
            
        Returns:
            action (int): The chosen action.
        """
        pass

    def update(self, state: Tuple[int, int, int], action: int, reward: float, 
               next_state: Tuple[int, int, int], done: bool) -> None:
        """
        Update the agent's internal model/Q-table based on the transition experience.
        (Optional: Baseline agents like random and heuristic do not need this).
        """
        pass
