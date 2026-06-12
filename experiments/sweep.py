import os
import yaml
import numpy as np
from envs.custom_env import ElevatorEnv
from agents.q_learning import QLearningAgent

def run_sweep():
    # Load default configs
    config_path = os.path.join(os.path.dirname(__file__), "configs.yaml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    env_params = config["environments"]["normal_calls"]
    
    # Define sweep search space
    lrs = [0.05, 0.1, 0.2]
    gammas = [0.90, 0.95, 0.99]
    decays = [0.99, 0.995, 0.998]
    
    episodes = 500  # Smaller budget for sweep to keep execution fast
    seeds = [42, 101, 2023]  # Evaluate on 3 seeds
    
    best_reward = -999999
    best_params = {}
    
    print("Starting hyperparameter sweep...")
    print(f"{'LR':<6} | {'Gamma':<6} | {'Decay':<6} | {'Mean Reward':<12}")
    print("-" * 40)
    
    for lr in lrs:
        for gamma in gammas:
            for decay in decays:
                # 1. Train agent on seed 42 (single train seed for sweep)
                train_env = ElevatorEnv(
                    spawn_prob=env_params['spawn_prob'],
                    max_active_calls=env_params['max_active_calls'],
                    seed=42
                )
                
                agent = QLearningAgent(
                    action_size=4,
                    lr=lr,
                    gamma=gamma,
                    epsilon=1.0,
                    epsilon_decay=decay,
                    epsilon_min=0.01,
                    seed=42
                )
                
                # Training loop
                for ep in range(episodes):
                    state, _ = train_env.reset(seed=42+ep)
                    done = False
                    while not done:
                        action = agent.act(state)
                        next_state, reward, terminated, truncated, _ = train_env.step(action)
                        done = terminated or truncated
                        agent.update(state, action, reward, next_state, terminated)
                        state = next_state
                    agent.decay_epsilon()
                
                # 2. Evaluate agent on evaluation seeds (with epsilon = 0)
                eval_rewards = []
                for seed in seeds:
                    eval_env = ElevatorEnv(
                        spawn_prob=env_params['spawn_prob'],
                        max_active_calls=env_params['max_active_calls'],
                        seed=seed
                    )
                    state, _ = eval_env.reset(seed=seed)
                    done = False
                    ep_reward = 0.0
                    while not done:
                        action = agent.act(state, evaluation=True)
                        state, reward, terminated, truncated, _ = eval_env.step(action)
                        done = terminated or truncated
                        ep_reward += reward
                    eval_rewards.append(ep_reward)
                    
                mean_reward = np.mean(eval_rewards)
                print(f"{lr:<6} | {gamma:<6} | {decay:<6} | {mean_reward:<12.2f}")
                
                if mean_reward > best_reward:
                    best_reward = mean_reward
                    best_params = {"lr": lr, "gamma": gamma, "epsilon_decay": decay}
                    
    print("\nSweep Complete!")
    print(f"Best Parameters: {best_params}")
    print(f"Best Mean Evaluation Reward: {best_reward:.2f}")
    
    # Save sweep results to experiments
    sweep_results_path = os.path.join("experiments", "results", "best_sweep_params.yaml")
    with open(sweep_results_path, "w") as f:
        yaml.dump(best_params, f)
    print(f"Saved best sweep parameters to {sweep_results_path}.")

if __name__ == "__main__":
    run_sweep()
