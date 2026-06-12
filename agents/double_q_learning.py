import numpy as np
from typing import Tuple
from agents.base_agent import BaseAgent
from envs.custom_env import encode_state, decode_state

class DoubleQLearningAgent(BaseAgent):
    def __init__(self, action_size: int = 4, lr: float = 0.1, gamma: float = 0.95,
                 epsilon: float = 1.0, epsilon_decay: float = 0.995, epsilon_min: float = 0.01,
                 seed: int = None):
        """
        Double Q-Learning Agent.
        """
        super().__init__(action_size)
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Maintain two Q-tables
        self.q_a = np.zeros((480, self.action_size))
        self.q_b = np.zeros((480, self.action_size))
        
        self.np_random = np.random.RandomState(seed)

    def act(self, state: Tuple[int, int, int], valid_actions: list = None, evaluation: bool = False) -> int:
        """
        Select action using Epsilon-Greedy policy based on Q_A + Q_B.
        """
        state_idx = encode_state(state)
        eps = 0.0 if evaluation else self.epsilon
        
        if valid_actions is None:
            valid_actions = [0, 1, 2, 3]
            
        if self.np_random.rand() < eps:
            return int(self.np_random.choice(valid_actions))
        else:
            # Choose best action from the sum of Q_A and Q_B, break ties randomly
            combined_q = self.q_a[state_idx] + self.q_b[state_idx]
            valid_q = combined_q[valid_actions]
            max_q = np.max(valid_q)
            best_valid_indices = np.where(valid_q == max_q)[0]
            best_actions = [valid_actions[i] for i in best_valid_indices]
            return int(self.np_random.choice(best_actions))

    def update(self, state: Tuple[int, int, int], action: int, reward: float, 
               next_state: Tuple[int, int, int], done: bool) -> None:
        """
        Double Q-learning Update with action masking for bootstrapping:
        With 50% probability update Q_A using Q_B for target estimation,
        else update Q_B using Q_A for target estimation.
        """
        state_idx = encode_state(state)
        next_state_idx = encode_state(next_state)
        
        if done:
            target = reward
            if self.np_random.rand() < 0.5:
                td_error = target - self.q_a[state_idx, action]
                self.q_a[state_idx, action] += self.lr * td_error
            else:
                td_error = target - self.q_b[state_idx, action]
                self.q_b[state_idx, action] += self.lr * td_error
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
            
            if self.np_random.rand() < 0.5:
                # Update Q_A
                # Find best action among valid actions using Q_A
                q_a_valid = self.q_a[next_state_idx, next_valid_actions]
                best_valid_idx = np.argmax(q_a_valid)
                best_action = next_valid_actions[best_valid_idx]
                # Estimate value using Q_B
                target = reward + self.gamma * self.q_b[next_state_idx, best_action]
                
                td_error = target - self.q_a[state_idx, action]
                self.q_a[state_idx, action] += self.lr * td_error
            else:
                # Update Q_B
                # Find best action among valid actions using Q_B
                q_b_valid = self.q_b[next_state_idx, next_valid_actions]
                best_valid_idx = np.argmax(q_b_valid)
                best_action = next_valid_actions[best_valid_idx]
                # Estimate value using Q_A
                target = reward + self.gamma * self.q_a[next_state_idx, best_action]
                
                td_error = target - self.q_b[state_idx, action]
                self.q_b[state_idx, action] += self.lr * td_error

    def decay_epsilon(self) -> None:
        """
        Decay epsilon at the end of each episode.
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
    @property
    def q_table(self):
        """
        Return the combined Q-table for plotting/dashboard.
        """
        return (self.q_a + self.q_b) / 2.0
