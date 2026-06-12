import os
import yaml
import json
import numpy as np
from envs.custom_env import ElevatorEnv
from agents.q_learning import QLearningAgent
from agents.sarsa import SarsaAgent
from agents.double_q_learning import DoubleQLearningAgent

def train_agent(agent_type, env_name, env_params, train_params, seed):
    # Set up environment
    env = ElevatorEnv(
        spawn_prob=env_params['spawn_prob'],
        max_active_calls=env_params['max_active_calls'],
        seed=seed
    )
    
    # Initialize Agent
    action_size = len(env.action_space)
    if agent_type == "q_learning":
        agent = QLearningAgent(
            action_size=action_size,
            lr=train_params['lr'],
            gamma=train_params['gamma'],
            epsilon=train_params['epsilon_start'],
            epsilon_decay=train_params['epsilon_decay'],
            epsilon_min=train_params['epsilon_min'],
            seed=seed
        )
    elif agent_type == "sarsa":
        agent = SarsaAgent(
            action_size=action_size,
            lr=train_params['lr'],
            gamma=train_params['gamma'],
            epsilon=train_params['epsilon_start'],
            epsilon_decay=train_params['epsilon_decay'],
            epsilon_min=train_params['epsilon_min'],
            seed=seed
        )
    elif agent_type == "double_q":
        agent = DoubleQLearningAgent(
            action_size=action_size,
            lr=train_params['lr'],
            gamma=train_params['gamma'],
            epsilon=train_params['epsilon_start'],
            epsilon_decay=train_params['epsilon_decay'],
            epsilon_min=train_params['epsilon_min'],
            seed=seed
        )
    else:
        raise ValueError(f"Unknown agent type {agent_type}")

    # Metrics history
    history = {
        "episode_rewards": [],
        "served_calls": [],
        "invalid_actions": [],
        "avg_waiting_times": []
    }

    episodes = train_params['episodes']
    
    for ep in range(episodes):
        # Generate a seed for each episode based on base seed for reproducibility
        ep_seed = seed + ep if seed is not None else None
        state, info = env.reset(seed=ep_seed)
        
        done = False
        ep_reward = 0.0
        
        if agent_type == "sarsa":
            valid_actions = env.get_valid_actions(state)
            action = agent.act(state, valid_actions=valid_actions)
            while not done:
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                if not done:
                    next_valid_actions = env.get_valid_actions(next_state)
                    next_action = agent.act(next_state, valid_actions=next_valid_actions)
                else:
                    next_action = None
                    
                agent.update(state, action, reward, next_state, terminated, next_action)
                
                ep_reward += reward
                state = next_state
                action = next_action
        else:
            # Q-learning and Double Q-learning
            while not done:
                valid_actions = env.get_valid_actions(state)
                action = agent.act(state, valid_actions=valid_actions)
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                agent.update(state, action, reward, next_state, terminated)
                
                ep_reward += reward
                state = next_state
                
        # Decay epsilon at end of episode
        agent.decay_epsilon()
        
        # Calculate episode metrics
        history["episode_rewards"].append(ep_reward)
        history["served_calls"].append(info["total_served_calls"])
        history["invalid_actions"].append(info["invalid_action_count"])
        
        waiting_times = info["served_waiting_times"]
        avg_wait = np.mean(waiting_times) if len(waiting_times) > 0 else 0.0
        history["avg_waiting_times"].append(float(avg_wait))
        
        # Print progress periodically
        if seed == 42 and (ep + 1) % 500 == 0:
            print(f"[{agent_type.upper()} - {env_name.upper()}] Ep {ep+1}/{episodes} | Avg Reward: {np.mean(history['episode_rewards'][-100:]):.1f} | Avg Wait: {np.mean(history['avg_waiting_times'][-100:]):.2f} | Epsilon: {agent.epsilon:.3f}")
            
    return agent, history

def train_and_save_seed(agent_type, env_name, env_params, train_params, seed):
    try:
        agent, history = train_agent(
            agent_type=agent_type,
            env_name=env_name,
            env_params=env_params,
            train_params=train_params,
            seed=seed
        )
        # Save seed Q-table
        os.makedirs(os.path.join("experiments", "results"), exist_ok=True)
        q_table_path = os.path.join("experiments", "results", f"{agent_type}_{env_name}_q_table_seed_{seed}.npy")
        np.save(q_table_path, agent.q_table)
        
        # Save seed training history
        history_path = os.path.join("experiments", "results", f"{agent_type}_{env_name}_history_seed_{seed}.json")
        with open(history_path, "w") as h_file:
            json.dump(history, h_file, indent=2)
            
        # Also save the base seed (42) as the default files to keep compatibility
        if seed == 42:
            q_table_default_path = os.path.join("experiments", "results", f"{agent_type}_{env_name}_q_table.npy")
            np.save(q_table_default_path, agent.q_table)
            
            history_default_path = os.path.join("experiments", "results", f"{agent_type}_{env_name}_history.json")
            with open(history_default_path, "w") as h_file:
                json.dump(history, h_file, indent=2)
                
        print(f"Finished training {agent_type} on {env_name} with seed {seed}.")
        return True
    except Exception as e:
        print(f"Error training {agent_type} on {env_name} with seed {seed}: {e}")
        return False

def main():
    # Load configuration
    config_path = os.path.join(os.path.dirname(__file__), "configs.yaml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    os.makedirs(os.path.join("experiments", "results"), exist_ok=True)
    
    # We train all agents on all environment patterns
    agents = ["q_learning", "sarsa", "double_q"]
    env_patterns = config["environments"]
    train_params = config["training"]
    seeds = config["evaluation"]["seeds"]  # Use the same 10 seeds as evaluation
    
    from concurrent.futures import ProcessPoolExecutor
    
    tasks = []
    for pattern_name, pattern_params in env_patterns.items():
        for agent_name in agents:
            for seed in seeds:
                tasks.append((agent_name, pattern_name, pattern_params, train_params, seed))
                
    print(f"Starting parallel training of {len(tasks)} tasks across 10 seeds...")
    
    with ProcessPoolExecutor() as executor:
        futures = [executor.submit(train_and_save_seed, *task) for task in tasks]
        # Wait for all tasks to complete
        for future in futures:
            future.result()
            
    print("\nAll training tasks completed successfully!")

if __name__ == "__main__":
    main()
