import numpy as np
from typing import Tuple
from agents.base_agent import BaseAgent
from envs.custom_env import encode_state

class SarsaAgent(BaseAgent):
    def __init__(self, action_size: int = 4, lr: float = 0.1, gamma: float = 0.95,
                 epsilon: float = 1.0, epsilon_decay: float = 0.995, epsilon_min: float = 0.01,
                 seed: int = None):
        """
        SARSA Agent.
        """
        super().__init__(action_size)
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # State space size: 480
        self.q_table = np.zeros((480, self.action_size))
        self.np_random = np.random.RandomState(seed)

    def act(self, state: Tuple[int, int, int], valid_actions: list = None, evaluation: bool = False) -> int:
        """
        Select action using Epsilon-Greedy policy.
        """
        state_idx = encode_state(state)
        eps = 0.0 if evaluation else self.epsilon
        
        if valid_actions is None:
            valid_actions = [0, 1, 2, 3]
            
        if self.np_random.rand() < eps:
            return int(self.np_random.choice(valid_actions))
        else:
            # Get max Q value action among valid actions, break ties randomly
            q_values = self.q_table[state_idx]
            valid_q = q_values[valid_actions]
            max_q = np.max(valid_q)
            best_valid_indices = np.where(valid_q == max_q)[0]
            best_actions = [valid_actions[i] for i in best_valid_indices]
            return int(self.np_random.choice(best_actions))

    def update(self, state: Tuple[int, int, int], action: int, reward: float, 
               next_state: Tuple[int, int, int], done: bool, next_action: int = None) -> None:
        """
        SARSA TD Update:
        Q(s, a) <- Q(s, a) + alpha * [r + gamma * Q(s', a') - Q(s, a)]
        """
        state_idx = encode_state(state)
        next_state_idx = encode_state(next_state)
        
        if done:
            target = reward
        else:
            if next_action is None:
                # Fallback to choosing next action on-policy
                next_action = self.act(next_state)
            target = reward + self.gamma * self.q_table[next_state_idx, next_action]
            
        td_error = target - self.q_table[state_idx, action]
        self.q_table[state_idx, action] += self.lr * td_error

    def decay_epsilon(self) -> None:
        """
        Decay epsilon at the end of each episode.
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
