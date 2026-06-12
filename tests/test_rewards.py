import unittest
from envs.custom_env import ElevatorEnv

class TestElevatorRewards(unittest.TestCase):
    def test_rewards_and_transitions(self):
        # Initialize env with spawn_prob = 0.0 to prevent random calls from interfering
        env = ElevatorEnv(spawn_prob=0.0, max_active_calls=3)
        
        # Manually reset and set state
        state, info = env.reset()
        self.assertEqual(env.floor, 0)
        self.assertEqual(env.calls_mask, 0)
        
        # Test 1: Open door with no calls
        # Base reward = - (calls pending) = 0
        # Open door penalty = -5
        # Expected reward = -5
        state, reward, terminated, truncated, info = env.step(2) # OPEN_DOOR
        self.assertEqual(reward, -5.0)
        
        # Test 2: Set calls_mask manually to include floor 1 (calls_mask = 2, binary 00010)
        # Also set call_generation_times
        env.calls_mask = 2
        env.call_generation_times = {1: env.current_step}
        env.floor = 0
        # Step: Action Wait (3)
        # Base reward = -1 (1 call pending)
        # Wait penalty when call is active = -3
        # Expected reward = -4
        state, reward, terminated, truncated, info = env.step(3) # WAIT
        self.assertEqual(reward, -4.0)
        
        # Test 3: Go up to floor 1
        # Base reward = -1 (1 call pending)
        # Action UP (0) -> floor becomes 1, direction UP (0)
        # Expected reward = -1
        state, reward, terminated, truncated, info = env.step(0) # UP
        self.assertEqual(env.floor, 1)
        self.assertEqual(env.direction, 0)
        self.assertEqual(reward, -1.0)
        
        # Test 4: Open door at floor 1 (where call is)
        # Base reward = -1 (1 call pending before step)
        # Open door at correct floor = +10
        # Clearing all calls = +30 (calls_mask goes from 2 to 0)
        # Expected reward = -1 + 10 + 30 = 39.0
        state, reward, terminated, truncated, info = env.step(2) # OPEN_DOOR
        self.assertEqual(env.calls_mask, 0)
        self.assertEqual(reward, 39.0)
        self.assertEqual(env.total_served_calls, 1)
        self.assertEqual(len(env.served_waiting_times), 1)
        
        # Test 5: Boundary violations
        # Elevator at floor 1. Let's move it to floor 4.
        env.floor = 4
        # Action UP (0) at floor 4 should stay at 4 and penalize -5
        # Base reward = -0 (no calls)
        # Boundary penalty = -5
        # Expected reward = -5
        state, reward, terminated, truncated, info = env.step(0) # UP
        self.assertEqual(env.floor, 4)
        self.assertEqual(reward, -5.0)
        self.assertEqual(env.invalid_action_count, 1)
        
        # Elevator at floor 0. Let's move it to floor 0.
        env.floor = 0
        # Action DOWN (1) at floor 0 should stay at 0 and penalize -5
        state, reward, terminated, truncated, info = env.step(1) # DOWN
        self.assertEqual(env.floor, 0)
        self.assertEqual(reward, -5.0)
        self.assertEqual(env.invalid_action_count, 2)

if __name__ == '__main__':
    unittest.main()
