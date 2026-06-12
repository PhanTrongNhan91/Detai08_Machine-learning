import unittest
from envs.custom_env import ElevatorEnv, encode_state, decode_state

class TestEncoderDecoder(unittest.TestCase):
    def setUp(self):
        self.env = ElevatorEnv()

    def test_bijectivity(self):
        """Test that decode_state(encode_state(state)) == state for all valid states."""
        count = 0
        for floor in range(5):
            for direction in range(3):
                for calls_mask in range(32):
                    state = (floor, direction, calls_mask)
                    
                    # Test standalone functions
                    state_idx = encode_state(state)
                    self.assertTrue(0 <= state_idx < 480, f"State index {state_idx} out of range [0, 479]")
                    decoded_state = decode_state(state_idx)
                    self.assertEqual(state, decoded_state, f"Mismatch: {state} encoded to {state_idx} and decoded to {decoded_state}")
                    
                    # Test environment methods
                    env_state_idx = self.env.state_encoder(state)
                    self.assertEqual(state_idx, env_state_idx)
                    env_decoded_state = self.env.state_decoder(env_state_idx)
                    self.assertEqual(state, env_decoded_state)
                    
                    count += 1
        self.assertEqual(count, 480, "Did not test all 480 states")

    def test_extreme_states(self):
        """Test encoding and decoding of extreme boundary states."""
        # Minimum state index
        min_state = (0, 0, 0)
        self.assertEqual(encode_state(min_state), 0)
        self.assertEqual(decode_state(0), min_state)

        # Maximum state index
        max_state = (4, 2, 31)
        max_idx = 4 * 96 + 2 * 32 + 31  # 384 + 64 + 31 = 479
        self.assertEqual(encode_state(max_state), max_idx)
        self.assertEqual(decode_state(max_idx), max_state)

if __name__ == '__main__':
    unittest.main()
