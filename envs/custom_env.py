import numpy as np
from typing import Tuple, Dict, Any, List
from envs.base_env import BaseEnv

def encode_state(state: Tuple[int, int, int]) -> int:
    """
    Encodes a state tuple (floor, direction, calls_mask) to an integer [0, 479].
    floor: 0-4
    direction: 0-2
    calls_mask: 0-31
    """
    floor, direction, calls_mask = state
    return floor * 96 + direction * 32 + calls_mask

def decode_state(state_idx: int) -> Tuple[int, int, int]:
    """
    Decodes a state index [0, 479] to a state tuple (floor, direction, calls_mask).
    """
    calls_mask = state_idx % 32
    direction = (state_idx // 32) % 3
    floor = state_idx // 96
    return (floor, direction, calls_mask)

class ElevatorEnv(BaseEnv):
    def __init__(self, spawn_prob: float = 0.2, max_active_calls: int = 3, seed: int = None):
        """
        Initialize the 5-story elevator control environment.
        
        Args:
            spawn_prob (float): Probability of spawning a new call at each step.
            max_active_calls (int): Maximum number of active calls in the system.
            seed (int, optional): Random seed.
        """
        self.num_floors = 5
        self.spawn_prob = spawn_prob
        self.max_active_calls = max_active_calls
        self.episode_length = 100
        
        # Action space: 0: UP, 1: DOWN, 2: OPEN_DOOR, 3: WAIT
        self.action_space = [0, 1, 2, 3]
        self.action_names = {0: "UP", 1: "DOWN", 2: "OPEN_DOOR", 3: "WAIT"}
        
        # State: (floor, direction, calls_mask)
        self.seed(seed)
        self.reset()

    def seed(self, seed: int = None) -> List[int]:
        self.np_random = np.random.RandomState(seed)
        return [seed]

    def reset(self, seed: int = None) -> Tuple[Tuple[int, int, int], Dict[str, Any]]:
        """
        Resets the environment.
        """
        if seed is not None:
            self.seed(seed)
            
        self.floor = 0
        self.direction = 2  # IDLE
        self.calls_mask = 0
        self.current_step = 0
        
        # Metrics tracking
        self.call_generation_times = {}  # floor -> step_generated
        self.served_waiting_times = []   # list of waiting times of served calls
        self.total_generated_calls = 0
        self.total_served_calls = 0
        self.invalid_action_count = 0
        self.total_door_openings = 0
        self.incorrect_door_openings = 0
        self.total_reward = 0.0
        
        # Spawn an initial call to start with some activity
        self._generate_calls()
        
        state = (self.floor, self.direction, self.calls_mask)
        info = self._get_info()
        return state, info

    def _generate_calls(self):
        """
        Helper method to generate calls with probability spawn_prob.
        """
        num_active_calls = bin(self.calls_mask).count('1')
        if num_active_calls >= self.max_active_calls:
            return
        
        if self.np_random.rand() < self.spawn_prob:
            # Find floors that don't have calls currently
            available_floors = [f for f in range(self.num_floors) if not ((self.calls_mask >> f) & 1)]
            if available_floors:
                new_call_floor = self.np_random.choice(available_floors)
                self.calls_mask |= (1 << new_call_floor)
                # Store the generation step
                self.call_generation_times[new_call_floor] = self.current_step
                self.total_generated_calls += 1

    def _get_info(self) -> Dict[str, Any]:
        return {
            "step": self.current_step,
            "total_generated_calls": self.total_generated_calls,
            "total_served_calls": self.total_served_calls,
            "invalid_action_count": self.invalid_action_count,
            "total_door_openings": self.total_door_openings,
            "incorrect_door_openings": self.incorrect_door_openings,
            "served_waiting_times": self.served_waiting_times.copy(),
            "call_generation_times": self.call_generation_times.copy(),
            "active_calls_count": bin(self.calls_mask).count('1')
        }

    def get_valid_actions(self, state: Tuple[int, int, int] = None) -> List[int]:
        """
        Returns a list of valid actions for the given state.
        Actions: 0: UP, 1: DOWN, 2: OPEN_DOOR, 3: WAIT
        """
        if state is None:
            floor = self.floor
        else:
            floor, direction, calls_mask = state
            
        valid_actions = []
        if floor < self.num_floors - 1:
            valid_actions.append(0)  # UP
        if floor > 0:
            valid_actions.append(1)  # DOWN
        valid_actions.append(2)      # OPEN_DOOR
        valid_actions.append(3)      # WAIT
        return valid_actions

    def step(self, action: int) -> Tuple[Tuple[int, int, int], float, bool, bool, Dict[str, Any]]:
        """
        Perform an action.
        """
        self.current_step += 1
        
        reward = 0.0
        invalid_move = False
        old_calls_mask = self.calls_mask
        
        # Count number of pending calls before action
        pending_calls_count = bin(old_calls_mask).count('1')
        
        # Base penalty for waiting calls at each step
        reward -= pending_calls_count
        
        # Execute Action
        if action == 0:  # UP
            if self.floor >= self.num_floors - 1:
                invalid_move = True
                self.invalid_action_count += 1
                reward -= 5
                # floor stays the same, direction UP or remain? Let's set direction to 0 (UP)
                self.direction = 0
            else:
                self.floor += 1
                self.direction = 0
                
        elif action == 1:  # DOWN
            if self.floor <= 0:
                invalid_move = True
                self.invalid_action_count += 1
                reward -= 5
                self.direction = 1
            else:
                self.floor -= 1
                self.direction = 1
                
        elif action == 2:  # OPEN_DOOR
            self.direction = 2  # IDLE when door is opened
            self.total_door_openings += 1
            # Check if there is a call at current floor
            if (self.calls_mask >> self.floor) & 1:
                # Success!
                reward += 10
                # Clear the call bit
                self.calls_mask &= ~(1 << self.floor)
                
                # Calculate waiting time
                gen_time = self.call_generation_times.pop(self.floor, self.current_step - 1)
                wait_time = self.current_step - gen_time
                self.served_waiting_times.append(wait_time)
                self.total_served_calls += 1
            else:
                # Open door at floor without call
                reward -= 5
                self.incorrect_door_openings += 1
                
        elif action == 3:  # WAIT
            self.direction = 2  # IDLE
            if pending_calls_count > 0:
                reward -= 3
                
        else:
            raise ValueError(f"Invalid action {action}")

        # Check if all calls are served in this step
        if old_calls_mask > 0 and self.calls_mask == 0:
            reward += 30
            
        # Spawn new calls for the next step
        self._generate_calls()
        
        # Update reward tracking
        self.total_reward += reward
        
        # Check termination & truncation
        terminated = False
        truncated = False
        
        if self.current_step >= self.episode_length:
            truncated = True
            
        state = (self.floor, self.direction, self.calls_mask)
        info = self._get_info()
        
        return state, reward, terminated, truncated, info

    def render(self) -> None:
        """
        Console render of the elevator environment.
        """
        print(f"Step: {self.current_step:3d} | Elevator Floor: {self.floor} | Dir: {self.action_names[self.direction] if self.direction in self.action_names else 'IDLE'} | Active Calls: {bin(self.calls_mask)[2:].zfill(5)}")
        for f in range(self.num_floors - 1, -1, -1):
            elevator_str = "[E]" if f == self.floor else "   "
            call_str = "[*]" if (self.calls_mask >> f) & 1 else "[ ]"
            print(f"Floor {f}: {elevator_str} {call_str}")
        print("-" * 40)

    def state_encoder(self, state: Tuple[int, int, int]) -> int:
        return encode_state(state)

    def state_decoder(self, state_idx: int) -> Tuple[int, int, int]:
        return decode_state(state_idx)
