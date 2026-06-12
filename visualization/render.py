import os
import time
import numpy as np
from envs.custom_env import ElevatorEnv
from agents.random_agent import RandomAgent
from agents.heuristic_agent import HeuristicAgent
from agents.q_learning import QLearningAgent
from agents.sarsa import SarsaAgent
from agents.double_q_learning import DoubleQLearningAgent

def run_console_demo(agent_name="q_learning", env_pattern="normal_calls", steps=100, sleep_time=0.1):
    # Set up environment based on pattern
    spawn_prob = 0.2
    max_active_calls = 3
    if env_pattern == "rare_calls":
        spawn_prob = 0.05
        max_active_calls = 2
    elif env_pattern == "peak_hours":
        spawn_prob = 0.5
        max_active_calls = 4
        
    env = ElevatorEnv(spawn_prob=spawn_prob, max_active_calls=max_active_calls, seed=42)
    
    # Initialize and load agent
    action_size = 4
    if agent_name == "random":
        agent = RandomAgent(action_size, seed=42)
    elif agent_name == "heuristic":
        agent = HeuristicAgent(action_size)
    elif agent_name == "q_learning":
        agent = QLearningAgent(action_size)
        q_path = os.path.join("experiments", "results", f"q_learning_{env_pattern}_q_table.npy")
        if os.path.exists(q_path):
            agent.q_table = np.load(q_path)
    elif agent_name == "sarsa":
        agent = SarsaAgent(action_size)
        q_path = os.path.join("experiments", "results", f"sarsa_{env_pattern}_q_table.npy")
        if os.path.exists(q_path):
            agent.q_table = np.load(q_path)
    elif agent_name == "double_q":
        agent = DoubleQLearningAgent(action_size)
        q_path = os.path.join("experiments", "results", f"double_q_{env_pattern}_q_table.npy")
        if os.path.exists(q_path):
            agent.q_a = np.load(q_path)
            agent.q_b = agent.q_a.copy()
            
    print(f"\n==========================================")
    print(f"DEMO RUN: {agent_name.upper()} on {env_pattern.upper()}")
    print(f"==========================================")
    
    state, info = env.reset(seed=42)
    env.render()
    time.sleep(sleep_time)
    
    for step_num in range(1, steps + 1):
        action = agent.act(state, evaluation=True)
        next_state, reward, terminated, truncated, info = env.step(action)
        print(f"\nStep {step_num} | Action chosen: {env.action_names[action]} | Reward: {reward:.1f}")
        env.render()
        state = next_state
        if terminated or truncated:
            print("Episode reached terminal or truncation step.")
            break
        time.sleep(sleep_time)
        
    print(f"\nDemo finished! Served calls: {env.total_served_calls} | Average wait time: {np.mean(env.served_waiting_times) if env.served_waiting_times else 0.0:.2f} steps.")

if __name__ == "__main__":
    # Run a default demo using Q-learning for a full 100-step episode
    run_console_demo("q_learning", "normal_calls", steps=100, sleep_time=0.05)
