import os
import json
import numpy as np
import matplotlib.pyplot as plt

def moving_average(data, window_size=50):
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

def moving_std(data, window_size=50):
    res = []
    for i in range(len(data) - window_size + 1):
        window = data[i : i + window_size]
        res.append(np.std(window))
    return np.array(res)

def plot_learning_curves(pattern_name="normal_calls"):
    results_dir = os.path.join("experiments", "results")
    agents = ["q_learning", "sarsa", "double_q"]
    agent_names = {
        "q_learning": "Q-Learning",
        "sarsa": "SARSA",
        "double_q": "Double Q-Learning"
    }
    seeds = [42, 101, 2023, 7, 99, 123, 456, 789, 888, 777]
    
    plt.figure(figsize=(14, 6))
    
    # Plot Reward
    plt.subplot(1, 2, 1)
    for agent in agents:
        all_rewards = []
        for seed in seeds:
            hist_path = os.path.join(results_dir, f"{agent}_{pattern_name}_history_seed_{seed}.json")
            # Fallback to default if seed files not found
            if not os.path.exists(hist_path) and seed == 42:
                hist_path = os.path.join(results_dir, f"{agent}_{pattern_name}_history.json")
            if os.path.exists(hist_path):
                with open(hist_path, "r") as f:
                    history = json.load(f)
                all_rewards.append(history["episode_rewards"])
                
        if len(all_rewards) > 0:
            rewards_arr = np.array(all_rewards)
            mean_rewards = np.mean(rewards_arr, axis=0)
            std_rewards = np.std(rewards_arr, axis=0)
            
            smoothed_mean = moving_average(mean_rewards, window_size=100)
            smoothed_std = moving_average(std_rewards, window_size=100)
            x = range(100, len(mean_rewards) + 1)
            
            plt.plot(x, smoothed_mean, label=agent_names[agent])
            plt.fill_between(x, smoothed_mean - smoothed_std, smoothed_mean + smoothed_std, alpha=0.15)
            
    plt.title(f"Learning Curve - Reward ({pattern_name.upper()})")
    plt.xlabel("Episodes")
    plt.ylabel("Smoothed Mean Reward ± Std (10 Seeds)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    
    # Plot Waiting Time
    plt.subplot(1, 2, 2)
    for agent in agents:
        all_waits = []
        for seed in seeds:
            hist_path = os.path.join(results_dir, f"{agent}_{pattern_name}_history_seed_{seed}.json")
            # Fallback to default if seed files not found
            if not os.path.exists(hist_path) and seed == 42:
                hist_path = os.path.join(results_dir, f"{agent}_{pattern_name}_history.json")
            if os.path.exists(hist_path):
                with open(hist_path, "r") as f:
                    history = json.load(f)
                all_waits.append(history["avg_waiting_times"])
                
        if len(all_waits) > 0:
            waits_arr = np.array(all_waits)
            mean_waits = np.mean(waits_arr, axis=0)
            std_waits = np.std(waits_arr, axis=0)
            
            smoothed_mean = moving_average(mean_waits, window_size=100)
            smoothed_std = moving_average(std_waits, window_size=100)
            x = range(100, len(mean_waits) + 1)
            
            plt.plot(x, smoothed_mean, label=agent_names[agent])
            plt.fill_between(x, smoothed_mean - smoothed_std, smoothed_mean + smoothed_std, alpha=0.15)
            
    plt.title(f"Learning Curve - Avg Waiting Time ({pattern_name.upper()})")
    plt.xlabel("Episodes")
    plt.ylabel("Smoothed Avg Wait Time (steps) ± Std (10 Seeds)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    
    plt.tight_layout()
    out_path = os.path.join("reports", "figures", f"learning_curves_{pattern_name}.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved learning curves to {out_path}.")

def plot_policy_heatmap(pattern_name="normal_calls"):
    results_dir = os.path.join("experiments", "results")
    q_table_path = os.path.join(results_dir, f"q_learning_{pattern_name}_q_table.npy")
    
    if not os.path.exists(q_table_path):
        print(f"Q-table not found for {pattern_name}, skipping heatmap.")
        return
        
    q_table = np.load(q_table_path)
    
    floors = list(range(5))
    single_calls = [1, 2, 4, 8, 16]
    call_labels = ["Call @ 0", "Call @ 1", "Call @ 2", "Call @ 3", "Call @ 4"]
    
    directions = [0, 1, 2]  # 0: UP, 1: DOWN, 2: IDLE
    dir_labels = ["UP", "DOWN", "IDLE"]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    
    # Custom color map for actions
    from matplotlib.colors import ListedColormap
    colors = ['#1f77b4', '#d62728', '#2ca02c', '#7f7f7f']
    cmap = ListedColormap(colors)
    action_names = {0: "UP", 1: "DOWN", 2: "OPEN", 3: "WAIT"}
    
    for d_idx, (direction, dir_lbl) in enumerate(zip(directions, dir_labels)):
        ax = axes[d_idx]
        policy_grid = np.zeros((len(floors), len(single_calls)))
        
        for f_idx, floor in enumerate(floors):
            for c_idx, mask in enumerate(single_calls):
                # Encode state (floor, direction, mask)
                state_idx = floor * 96 + direction * 32 + mask
                best_action = np.argmax(q_table[state_idx])
                policy_grid[f_idx, c_idx] = best_action
                
        cax = ax.matshow(policy_grid, cmap=cmap, vmin=0, vmax=3)
        
        # Set labels
        ax.set_xticks(range(len(single_calls)))
        ax.set_xticklabels(call_labels)
        ax.set_yticks(range(len(floors)))
        ax.set_yticklabels([f"Floor {f}" for f in floors])
        ax.set_xlabel("Call Request State")
        if d_idx == 0:
            ax.set_ylabel("Elevator Current Floor")
        ax.set_title(f"Direction = {dir_lbl}")
        
        # Add gridlines
        ax.set_xticks(np.arange(-.5, len(single_calls), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(floors), 1), minor=True)
        ax.grid(which='minor', color='w', linestyle='-', linewidth=3)
        
        # Annotate action numbers in the cells
        for i in range(len(floors)):
            for j in range(len(single_calls)):
                val = int(policy_grid[i, j])
                ax.text(j, i, action_names[val], ha='center', va='center', color='white', fontweight='bold')
                
    plt.suptitle(f"Learned Policy Heatmap per Direction (Q-Learning - {pattern_name.upper()})", fontsize=14, y=1.05)
    
    # Add colorbar legends manually
    import matplotlib.patches as mpatches
    legend_patches = [
        mpatches.Patch(color=colors[0], label='UP (0)'),
        mpatches.Patch(color=colors[1], label='DOWN (1)'),
        mpatches.Patch(color=colors[2], label='OPEN_DOOR (2)'),
        mpatches.Patch(color=colors[3], label='WAIT (3)')
    ]
    fig.legend(handles=legend_patches, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.08))
    
    plt.tight_layout()
    out_path = os.path.join("reports", "figures", f"policy_heatmap_{pattern_name}.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved policy heatmap to {out_path}.")

def main():
    plot_learning_curves("normal_calls")
    plot_learning_curves("rare_calls")
    plot_learning_curves("peak_hours")
    plot_policy_heatmap("normal_calls")
    plot_policy_heatmap("rare_calls")
    plot_policy_heatmap("peak_hours")

if __name__ == "__main__":
    main()
