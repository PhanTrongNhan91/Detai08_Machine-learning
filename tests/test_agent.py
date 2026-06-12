import unittest
import numpy as np
from agents.q_learning import QLearningAgent
from agents.sarsa import SarsaAgent
from agents.double_q_learning import DoubleQLearningAgent
from envs.custom_env import encode_state

class TestAgentUpdates(unittest.TestCase):
    def setUp(self):
        self.state = (1, 2, 4)      # (floor, direction, calls_mask)
        self.next_state = (2, 0, 8) # next floor=2, direction=UP (0)
        self.action = 2             # OPEN_DOOR
        self.reward = 10.0
        self.gamma = 0.95
        self.lr = 0.1

    def test_q_learning_terminal_update(self):
        agent = QLearningAgent(lr=self.lr, gamma=self.gamma, seed=42)
        state_idx = encode_state(self.state)
        next_state_idx = encode_state(self.next_state)
        
        # Initialize some values in Q-table
        agent.q_table[state_idx, self.action] = 5.0
        agent.q_table[next_state_idx, :] = [2.0, 3.0, 4.0, 1.0] # max valid action is OPEN_DOOR (idx 2) with value 4.0
        
        # Scenario 1: Terminal state (done = True) -> NO bootstrapping
        # Target = reward = 10.0
        # Q_new = 5.0 + 0.1 * (10.0 - 5.0) = 5.5
        agent.update(self.state, self.action, self.reward, self.next_state, done=True)
        self.assertAlmostEqual(agent.q_table[state_idx, self.action], 5.5)
        
        # Reset Q-table
        agent.q_table[state_idx, self.action] = 5.0
        
        # Scenario 2: Non-terminal state (done = False) -> WITH bootstrapping
        # Max Q(s') over valid actions at floor 2 (UP, OPEN, WAIT are valid)
        # Valid actions: 0 (2.0), 2 (4.0), 3 (1.0). Max is 4.0
        # Target = 10.0 + 0.95 * 4.0 = 13.8
        # Q_new = 5.0 + 0.1 * (13.8 - 5.0) = 5.88
        agent.update(self.state, self.action, self.reward, self.next_state, done=False)
        self.assertAlmostEqual(agent.q_table[state_idx, self.action], 5.88)

    def test_sarsa_terminal_update(self):
        agent = SarsaAgent(lr=self.lr, gamma=self.gamma, seed=42)
        state_idx = encode_state(self.state)
        next_state_idx = encode_state(self.next_state)
        next_action = 0 # UP
        
        # Initialize some values in Q-table
        agent.q_table[state_idx, self.action] = 5.0
        agent.q_table[next_state_idx, next_action] = 2.0
        
        # Scenario 1: Terminal state (done = True) -> NO bootstrapping
        # Target = reward = 10.0
        # Q_new = 5.0 + 0.1 * (10.0 - 5.0) = 5.5
        agent.update(self.state, self.action, self.reward, self.next_state, done=True, next_action=next_action)
        self.assertAlmostEqual(agent.q_table[state_idx, self.action], 5.5)
        
        # Reset Q-table
        agent.q_table[state_idx, self.action] = 5.0
        
        # Scenario 2: Non-terminal state (done = False) -> WITH bootstrapping
        # Target = 10.0 + 0.95 * Q(s', a') = 10.0 + 0.95 * 2.0 = 11.9
        # Q_new = 5.0 + 0.1 * (11.9 - 5.0) = 5.69
        agent.update(self.state, self.action, self.reward, self.next_state, done=False, next_action=next_action)
        self.assertAlmostEqual(agent.q_table[state_idx, self.action], 5.69)

    def test_double_q_learning_terminal_update(self):
        agent = DoubleQLearningAgent(lr=self.lr, gamma=self.gamma, seed=42)
        state_idx = encode_state(self.state)
        next_state_idx = encode_state(self.next_state)
        
        # Initialize some values in Q-tables
        agent.q_a[state_idx, self.action] = 5.0
        agent.q_b[state_idx, self.action] = 5.0
        
        agent.q_a[next_state_idx, :] = [2.0, 3.0, 4.0, 1.0] # max valid action for Q_A is OPEN (2) with 4.0
        agent.q_b[next_state_idx, :] = [1.5, 2.5, 3.5, 0.5] # matching Q_B value is 3.5
        
        # Force the random coin flip to update Q_A using Q_B target estimation
        # In double_q_learning.py update: np_random.rand() < 0.5 updates Q_A using Q_B.
        # Seed 42 is set. Let's manually set the random seed or patch random state to get consistent updates.
        agent.np_random = np.random.RandomState(42) # np_random.rand() < 0.5 will be consistent
        
        # Scenario 1: Terminal state (done = True) -> NO bootstrapping
        agent.update(self.state, self.action, self.reward, self.next_state, done=True)
        # Either Q_A or Q_B was updated with target = 10.0
        # Q_new = 5.0 + 0.1 * (10.0 - 5.0) = 5.5
        val_a = agent.q_a[state_idx, self.action]
        val_b = agent.q_b[state_idx, self.action]
        self.assertTrue(
            (val_a == 5.5 and val_b == 5.0) or
            (val_b == 5.5 and val_a == 5.0)
        )
        
        # Reset Q-tables
        agent.q_a[state_idx, self.action] = 5.0
        agent.q_b[state_idx, self.action] = 5.0
        
        # Scenario 2: Non-terminal state (done = False) -> WITH bootstrapping
        agent.update(self.state, self.action, self.reward, self.next_state, done=False)
        val_a = agent.q_a[state_idx, self.action]
        val_b = agent.q_b[state_idx, self.action]
        # If Q_A is updated: val_a = 5.8325, val_b = 5.0
        # If Q_B is updated: val_b = 5.88, val_a = 5.0
        self.assertTrue(
            (np.isclose(val_a, 5.8325) and val_b == 5.0) or
            (np.isclose(val_b, 5.88) and val_a == 5.0)
        )

if __name__ == '__main__':
    unittest.main()
