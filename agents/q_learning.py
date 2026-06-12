import numpy as np
from typing import Tuple
from agents.base_agent import BaseAgent
from envs.custom_env import encode_state, decode_state

class QLearningAgent(BaseAgent):
    def __init__(self, action_size: int = 4, lr: float = 0.1, gamma: float = 0.95,
                 epsilon: float = 1.0, epsilon_decay: float = 0.995, epsilon_min: float = 0.01,
                 seed: int = None):
        """
        Q-Learning Agent.
        """
        super().__init__(action_size)
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # State space size: 5 * 3 * 32 = 480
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
               next_state: Tuple[int, int, int], done: bool) -> None:
        """
        Q-learning TD Update with action masking for bootstrapping:
        Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]
        """
        state_idx = encode_state(state)
        next_state_idx = encode_state(next_state)
        
        if done:
            target = reward
        else:
            # Mask invalid actions in next state to prevent bootstrapping from illegal actions
            next_floor = decode_state(next_state_idx)[0]
            next_valid_actions = []
            if next_floor < 4:
                next_valid_actions.append(0)  # UP
            if next_floor > 0:
                next_valid_actions.append(1)  # DOWN
            next_valid_actions.append(2)      # OPEN_DOOR
            next_valid_actions.append(3)      # WAIT
            
            target = reward + self.gamma * np.max(self.q_table[next_state_idx, next_valid_actions])
            
        td_error = target - self.q_table[state_idx, action]
        self.q_table[state_idx, action] += self.lr * td_error

    def decay_epsilon(self) -> None:
        """
        Decay epsilon at the end of each episode.
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
