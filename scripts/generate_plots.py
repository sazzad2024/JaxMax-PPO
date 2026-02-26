import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set aesthetic style
sns.set_theme(style="whitegrid")
plt.rcParams['font.size'] = 14
plt.rcParams['axes.titlesize'] = 16

df = pd.read_csv("restored_metrics.csv")
df = df.sort_values(by="Chunk")

# 1. Reward Convergence
plt.figure(figsize=(10, 6))
sns.lineplot(x="Chunk", y="Reward", data=df, marker='o', color='b')
plt.title("Reward Convergence over 50 Million Training Steps")
plt.xlabel("Training Chunk (x1 Million Steps)")
plt.ylabel("Cumulative Reward (Higher is Better)")
plt.grid(True)
plt.savefig("reward_convergence.png", dpi=300, bbox_inches='tight')
plt.close()

# 2. Value Loss
plt.figure(figsize=(10, 6))
sns.lineplot(x="Chunk", y="Loss", data=df, marker='s', color='r')
plt.title("Critic Value Loss Convergence")
plt.xlabel("Training Chunk (x1 Million Steps)")
plt.ylabel("Mean Squared Error Loss")
plt.yscale('log')
plt.grid(True)
plt.savefig("value_loss.png", dpi=300, bbox_inches='tight')
plt.close()

# 3. Entropy Dynamics
plt.figure(figsize=(10, 6))
sns.lineplot(x="Chunk", y="Entropy", data=df, marker='^', color='g')
plt.title("Policy Entropy / Exploration Dynamics")
plt.xlabel("Training Chunk (x1 Million Steps)")
plt.ylabel("Entropy (Action Randomness)")
plt.grid(True)
plt.savefig("entropy_exploration.png", dpi=300, bbox_inches='tight')
plt.close()

# 4. Smoothed Reward Trend
plt.figure(figsize=(10, 6))
df['Reward_Smooth'] = df['Reward'].rolling(window=5, min_periods=1).mean()
plt.plot(df['Chunk'], df['Reward'], alpha=0.3, color='b', label='Raw Reward')
plt.plot(df['Chunk'], df['Reward_Smooth'], linewidth=3, color='b', label='Smoothed Trend (5-Chunk Window)')
plt.title("Smoothed Reward Convergence")
plt.xlabel("Training Chunk (x1 Million Steps)")
plt.ylabel("Cumulative Reward")
plt.legend()
plt.grid(True)
plt.savefig("reward_smoothed.png", dpi=300, bbox_inches='tight')
plt.close()

# 5. Combined Subplots
fig, axes = plt.subplots(3, 1, figsize=(12, 15), sharex=True)
sns.lineplot(ax=axes[0], x="Chunk", y="Reward", data=df, color='b')
axes[0].set_title("Reward")
axes[0].set_ylabel("Reward")
sns.lineplot(ax=axes[1], x="Chunk", y="Loss", data=df, color='r')
axes[1].set_title("Value Loss")
axes[1].set_ylabel("Loss")
axes[1].set_yscale('log')
sns.lineplot(ax=axes[2], x="Chunk", y="Entropy", data=df, color='g')
axes[2].set_title("Entropy")
axes[2].set_ylabel("Entropy")
axes[2].set_xlabel("Training Chunk")
plt.tight_layout()
plt.savefig("combined_metrics.png", dpi=300, bbox_inches='tight')
plt.close()

# 6. Throughput Bar Chart
plt.figure(figsize=(10, 6))
labels = ['Python Host Loop', 'JaxMax-PPO (MLP)', 'JaxMax-PPO (Transformer)']
sps = [66360, 638630, 641100]
colors = ['#e74c3c', '#2ecc71', '#3498db']
bars = plt.bar(labels, sps, color=colors)
plt.title("Environment Simulation Throughput Benchmark (SPS)")
plt.ylabel("Steps Per Second (SPS)")
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 10000, f"{yval:,}", ha='center', va='bottom', fontweight='bold')
plt.grid(axis='y')
plt.savefig("throughput_bar.png", dpi=300, bbox_inches='tight')
plt.close()

print("All plots generated successfully!")
