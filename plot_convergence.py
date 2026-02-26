import re
import matplotlib.pyplot as plt

def parse_logs(filepaths):
    data = {} # chunk_num -> (reward, loss, entropy)
    
    current_chunk = None
    
    for filepath in filepaths:
        try:
            with open(filepath, 'r') as f:
                for line in f:
                    # Look for chunk start
                    m_chunk = re.search(r"--- Starting Chunk (\d+)/", line)
                    if m_chunk:
                        current_chunk = int(m_chunk.group(1))
                        
                    # Look for metrics
                    if line.startswith("Metrics:") and current_chunk is not None:
                        # Metrics: Reward=-2.3417, Loss=773.8406, Entropy=2.8379
                        m_metrics = re.search(r"Reward=([-\.\d]+), Loss=([-\.\d]+), Entropy=([-\.\d]+)", line)
                        if m_metrics:
                            reward = float(m_metrics.group(1))
                            loss = float(m_metrics.group(2))
                            entropy = float(m_metrics.group(3))
                            # We might overwrite if we resume, which is fine (takes the latest)
                            data[current_chunk] = (reward, loss, entropy)
        except Exception as e:
            print(f"Error reading {filepath}: {e}")

    return data

def smooth(scalars, weight=0.6):  # Weight between 0 and 1
    last = scalars[0]  # First value in the plot (first timestep)
    smoothed = []
    for point in scalars:
        smoothed_val = last * weight + (1 - weight) * point  # Calculate smoothed value
        smoothed.append(smoothed_val)                        # Save it
        last = smoothed_val                                  # Anchor the last smoothed value
    return smoothed

def plot_learning_curves():
    filepaths = [
        "/mnt/c/Users/aalam23/Documents/My Code/RL/Waymax-JAX-Native/transformer_output.log",
        "/mnt/c/Users/aalam23/Documents/My Code/RL/Waymax-JAX-Native/transformer_output_safe.log"
    ]
    
    data = parse_logs(filepaths)
    
    sorted_chunks = sorted(data.keys())
    x = [c for c in sorted_chunks] # chunks (each is 1M steps)
    rewards = [data[c][0] for c in sorted_chunks]
    losses = [data[c][1] for c in sorted_chunks]
    
    # Smooth data
    smoothed_rewards = smooth(rewards, weight=0.6)
    smoothed_losses = smooth(losses, weight=0.6)
    
    # 1. Plot Reward
    plt.figure(figsize=(8, 5))
    plt.plot(x, rewards, marker='', linewidth=1, color='#2ECC71', alpha=0.3, label='Raw Reward')
    plt.plot(x, smoothed_rewards, marker='o', linewidth=2.5, color='#27AE60', label='Smoothed (EMA)')
    plt.title('Training Convergence: Transformer Agent (10M Steps)', fontsize=14)
    plt.xlabel('Training Steps (Millions)', fontsize=12)
    plt.ylabel('Mean Reward', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig('/mnt/c/Users/aalam23/Documents/My Code/RL/Waymax-JAX-Native/convergence_reward.png', dpi=300)
    print("Saved convergence_reward.png")
    
    # 2. Plot Loss
    plt.figure(figsize=(8, 5))
    plt.plot(x, losses, marker='', linewidth=1, color='#E74C3C', alpha=0.3, label='Raw Loss')
    plt.plot(x, smoothed_losses, marker='o', linewidth=2.5, color='#C0392B', label='Smoothed (EMA)')
    plt.title('PPO Loss over Training', fontsize=14)
    plt.xlabel('Training Steps (Millions)', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig('/mnt/c/Users/aalam23/Documents/My Code/RL/Waymax-JAX-Native/convergence_loss.png', dpi=300)
    print("Saved convergence_loss.png")

if __name__ == "__main__":
    plot_learning_curves()
