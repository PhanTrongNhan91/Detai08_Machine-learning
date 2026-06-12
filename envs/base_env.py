import abc
from typing import Tuple, Any, Dict

class BaseEnv(abc.ABC):
    """
    Base class for custom Reinforcement Learning environments.
    Mimics Gymnasium structure but does not depend on it.
    """
    @abc.abstractmethod
    def reset(self, seed: int = None) -> Tuple[Any, Dict[str, Any]]:
        """
        Resets the environment to an initial state.
        
        Args:
            seed (int, optional): The seed that is used to initialize the RNG.
            
        Returns:
            observation (object): The initial observation of the space.
            info (dict): Auxiliary information.
        """
        pass

    @abc.abstractmethod
    def step(self, action: int) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        """
        Run one timestep of the environment's dynamics.
        
        Args:
            action (int): An action provided by the agent.
            
        Returns:
            observation (object): The next observation.
            reward (float): The amount of reward returned as a result of the action.
            terminated (bool): Whether a terminal state has been reached.
            truncated (bool): Whether the episode has been truncated (e.g. time limit reached).
            info (dict): Auxiliary information.
        """
        pass

    @abc.abstractmethod
    def render(self) -> None:
        """
        Renders the environment.
        """
        pass

    @abc.abstractmethod
    def state_encoder(self, state: Tuple) -> int:
        """
        Encodes a state tuple into a unique integer state index.
        """
        pass

    @abc.abstractmethod
    def state_decoder(self, state_idx: int) -> Tuple:
        """
        Decodes a state index back into the state tuple.
        """
        pass
