import unittest
import numpy as np
from envs.custom_env import ElevatorEnv

class TestElevatorEnv(unittest.TestCase):
    def test_seeding(self):
        """Test that identical seeds yield identical call generations."""
        env1 = ElevatorEnv(spawn_prob=0.5, max_active_calls=3, seed=42)
        env2 = ElevatorEnv(spawn_prob=0.5, max_active_calls=3, seed=42)
        
        # Reset should give identical states
        s1, _ = env1.reset(seed=42)
        s2, _ = env2.reset(seed=42)
        self.assertEqual(s1, s2)
        
        # Multiple steps with same actions should yield same transitions
        action_rng = np.random.RandomState(123)
        for _ in range(20):
            action = action_rng.choice([0, 1, 2, 3])
            ns1, r1, term1, trunc1, _ = env1.step(action)
            ns2, r2, term2, trunc2, _ = env2.step(action)
            self.assertEqual(ns1, ns2)
            self.assertEqual(r1, r2)
            self.assertEqual(term1, term2)
            self.assertEqual(trunc1, trunc2)

    def test_max_active_calls_limit(self):
        """Test that the environment respects the max_active_calls limit."""
        env = ElevatorEnv(spawn_prob=1.0, max_active_calls=3, seed=42)
        env.reset()
        
        # Step through environment, check that active calls never exceed 3
        for _ in range(50):
            action = env.np_random.choice([0, 1, 2, 3])
            state, _, _, _, info = env.step(action)
            active_calls = bin(state[2]).count('1')
            self.assertTrue(active_calls <= 3, f"Active calls {active_calls} exceeded limit 3")

    def test_episode_length(self):
        """Test that the episode ends after 100 steps."""
        env = ElevatorEnv()
        env.reset()
        
        terminated, truncated = False, False
        steps = 0
        while not (terminated or truncated):
            _, _, terminated, truncated, _ = env.step(3) # Wait
            steps += 1
            
        self.assertEqual(steps, 100)
        self.assertFalse(terminated)
        self.assertTrue(truncated)

    def test_invalid_action_value_error(self):
        """Test that passing an action outside the action space raises ValueError."""
        env = ElevatorEnv()
        env.reset()
        with self.assertRaises(ValueError):
            env.step(99)  # Invalid action

if __name__ == '__main__':
    unittest.main()
