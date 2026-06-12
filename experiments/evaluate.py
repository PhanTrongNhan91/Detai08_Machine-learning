import os
import yaml
import json
import numpy as np
from envs.custom_env import ElevatorEnv
from agents.random_agent import RandomAgent
from agents.heuristic_agent import HeuristicAgent
from agents.q_learning import QLearningAgent
from agents.sarsa import SarsaAgent
from agents.double_q_learning import DoubleQLearningAgent

def evaluate_agent(agent, env_name, env_params, seeds):
    rewards = []
    served_calls = []
    invalid_actions = []
    waiting_times = []
    wrong_open_door_rates = []
    completion_rates = []

    for seed in seeds:
        env = ElevatorEnv(
            spawn_prob=env_params['spawn_prob'],
            max_active_calls=env_params['max_active_calls'],
            seed=seed
        )
        # Reset the env with the evaluation seed
        state, info = env.reset(seed=seed)
        done = False
        ep_reward = 0.0

        while not done:
            # Act in evaluation mode (epsilon = 0) with action masking
            valid_actions = env.get_valid_actions(state)
            action = agent.act(state, valid_actions=valid_actions, evaluation=True)
            state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_reward += reward

        rewards.append(ep_reward)
        served_calls.append(info["total_served_calls"])
        invalid_actions.append(info["invalid_action_count"])
        
        # Calculate wrong open door rate
        total_open = info["total_door_openings"]
        wrong_open = info["incorrect_door_openings"]
        wrong_rate = (wrong_open / total_open) * 100.0 if total_open > 0 else 0.0
        wrong_open_door_rates.append(wrong_rate)

        # Average waiting time for this episode
        w_times = info["served_waiting_times"]
        avg_w = np.mean(w_times) if len(w_times) > 0 else 0.0
        waiting_times.append(avg_w)

        # Task completion rate (success rate)
        total_gen = info["total_generated_calls"]
        total_serv = info["total_served_calls"]
        comp_rate = (total_serv / total_gen) * 100.0 if total_gen > 0 else 100.0
        completion_rates.append(comp_rate)

    return {
        "reward_mean": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
        "served_mean": float(np.mean(served_calls)),
        "served_std": float(np.std(served_calls)),
        "invalid_mean": float(np.mean(invalid_actions)),
        "invalid_std": float(np.std(invalid_actions)),
        "wait_mean": float(np.mean(waiting_times)),
        "wait_std": float(np.std(waiting_times)),
        "wrong_open_mean": float(np.mean(wrong_open_door_rates)),
        "wrong_open_std": float(np.std(wrong_open_door_rates)),
        "completion_mean": float(np.mean(completion_rates)),
        "completion_std": float(np.std(completion_rates))
    }

def main():
    # Load configuration
    config_path = os.path.join(os.path.dirname(__file__), "configs.yaml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    seeds = config["evaluation"]["seeds"]
    env_patterns = config["environments"]
    
    results = {}

    for pattern_name, pattern_params in env_patterns.items():
        print(f"\n==========================================")
        print(f"EVALUATING ON PATTERN: {pattern_name.upper()}")
        print(f"==========================================")
        
        results[pattern_name] = {}
        
        # Initialize agents
        # Random
        random_agent = RandomAgent(action_size=4, seed=42)
        
        # Heuristic
        heuristic_agent = HeuristicAgent(action_size=4)
        
        # Load trained Q-tables
        # Q-learning
        ql_agent = QLearningAgent(action_size=4)
        ql_q_path = os.path.join("experiments", "results", f"q_learning_{pattern_name}_q_table.npy")
        if os.path.exists(ql_q_path):
            ql_agent.q_table = np.load(ql_q_path)
            ql_trained = True
        else:
            ql_trained = False
            
        # SARSA
        sarsa_agent = SarsaAgent(action_size=4)
        sarsa_q_path = os.path.join("experiments", "results", f"sarsa_{pattern_name}_q_table.npy")
        if os.path.exists(sarsa_q_path):
            sarsa_agent.q_table = np.load(sarsa_q_path)
            sarsa_trained = True
        else:
            sarsa_trained = False

        # Double Q-learning
        double_q_agent = DoubleQLearningAgent(action_size=4)
        double_q_path = os.path.join("experiments", "results", f"double_q_{pattern_name}_q_table.npy")
        if os.path.exists(double_q_path):
            # Khi save, q_table = (q_a + q_b)/2. Khi load lại để evaluate,
            # gán q_a = q_b = saved_table để tổng Q_A+Q_B = 2*saved = đúng scale
            double_q_agent.q_a = np.load(double_q_path)
            double_q_agent.q_b = double_q_agent.q_a.copy()
            double_q_trained = True
        else:
            double_q_trained = False

        # Evaluate all
        agent_evals = {
            "Random": (random_agent, True),
            "Heuristic": (heuristic_agent, True),
            "Q-Learning": (ql_agent, ql_trained),
            "SARSA": (sarsa_agent, sarsa_trained),
            "Double Q-Learning": (double_q_agent, double_q_trained)
        }

        # Print table header
        print(f"{'Agent':<20} | {'Reward':<15} | {'Served':<12} | {'Avg Wait':<12} | {'Invalid Act':<12} | {'Wrong Open %':<12} | {'Completion %':<15}")
        print("-" * 115)
        
        for name, (agent, trained) in agent_evals.items():
            if not trained:
                print(f"{name:<20} | NOT TRAINED")
                continue
                
            res = evaluate_agent(agent, pattern_name, pattern_params, seeds)
            results[pattern_name][name] = res
            
            reward_str = f"{res['reward_mean']:.1f} ± {res['reward_std']:.1f}"
            served_str = f"{res['served_mean']:.1f} ± {res['served_std']:.1f}"
            wait_str = f"{res['wait_mean']:.2f} ± {res['wait_std']:.2f}"
            invalid_str = f"{res['invalid_mean']:.1f} ± {res['invalid_std']:.1f}"
            wrong_str = f"{res['wrong_open_mean']:.1f}% ± {res['wrong_open_std']:.1f}%"
            comp_str = f"{res['completion_mean']:.1f}% ± {res['completion_std']:.1f}%"
            
            print(f"{name:<20} | {reward_str:<15} | {served_str:<12} | {wait_str:<12} | {invalid_str:<12} | {wrong_str:<12} | {comp_str:<15}")

    # Save results to file
    out_path = os.path.join("experiments", "results", "evaluation_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved evaluation results to {out_path}.")

if __name__ == "__main__":
    main()
