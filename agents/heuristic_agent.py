from typing import Tuple
from agents.base_agent import BaseAgent

class HeuristicAgent(BaseAgent):
    def __init__(self, action_size: int = 4):
        super().__init__(action_size)

    def act(self, state: Tuple[int, int, int], valid_actions: list = None, evaluation: bool = False) -> int:
        """
        Heuristic: Move to the closest calling floor.
        If at a calling floor, open door.
        If no calls, wait.
        """
        floor, direction, calls_mask = state
        
        # If no calls in the system, wait
        if calls_mask == 0:
            return 3  # WAIT
            
        # If the current floor has an active call, open the door immediately
        if (calls_mask >> floor) & 1:
            return 2  # OPEN_DOOR
            
        # Get list of all floors with active calls
        calling_floors = [f for f in range(5) if (calls_mask >> f) & 1]
        
        # Find the closest calling floor
        closest_floor = None
        min_dist = 999
        for f in calling_floors:
            dist = abs(f - floor)
            if dist < min_dist:
                min_dist = dist
                closest_floor = f
            elif dist == min_dist:
                # Tie-breaking logic:
                # If we are already heading UP (direction == 0) and the floor is above, prefer it.
                if direction == 0 and f > floor:
                    closest_floor = f
                # If we are already heading DOWN (direction == 1) and the floor is below, prefer it.
                elif direction == 1 and f < floor:
                    closest_floor = f
                    
        if closest_floor is None:
            closest_floor = calling_floors[0]  # Fallback
            
        # Navigate to the closest floor
        if closest_floor > floor:
            return 0  # UP
        else:
            return 1  # DOWN
