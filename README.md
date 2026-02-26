# JaxMax-PPO: High-Throughput Autonomous Driving

This repository contains **JaxMax-PPO**, a high-performance, JAX-native implementation of Proximal Policy Optimization (PPO) for autonomous driving in the Waymax environment (Waymo Open Motion Dataset). Extensively tested on edge-hardware.

## 🚗 Performance
- **Throughput**: >600,000 Steps Per Second (SPS) on a single consumer GPU (GTX 1650 Mobile).
- **Architecture**: Fully compiled JAX pipeline (Simulation + Training + Evaluation) using pure XLA `jax.lax.scan`.
- **Frameworks**: Waymax, JAX, Flax, Optax, Orbax.

## 🎥 Agent Visualization
![Agent Demo](agent_demo.gif)
*Agent navigating an interactive scenario from the Waymo Open Motion Dataset.*

## 🛠️ Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: Requires JAX with CUDA support if running on GPU.*

2.  **Dataset**:
    Download the Waymo Open Motion Dataset (v1.2.0) and place the validation/training shards in a `data/` directory or configure the path in `train_jax.py`.

## 🚀 Training

To train the PPO agent:

```bash
```bash
python src/train_jax_transformer.py
```

**Key Features:**
- **JAX-Native**: simulation and training loop are fully JIT-compiled (`jax.lax.scan`).
- **Distributed/Batched**: Runs 64 parallel environments (32 objects each) on a single device.
- **Robust Checkpointing**: Uses `orbax` for reliable checkpoint management.

## 📊 Evaluation

To evaluate the trained agent's collision and success rates:

```bash
```bash
python src/evaluate_transformer.py
```

## 🎬 Visualization

To generate a video of the agent's driving behavior:

```bash
```bash
python scripts/visualize_transformer_video.py
```
This script loads the latest checkpoint and renders a simulation into `results/figures/transformer_demo.gif` (or `.mp4`).

## 🧠 Technical Details

- **Observation Space**: Local view (XY, Velocity, Yaw) for 32 nearest neighbors + SDC.
- **Action Space**: Continuous (Acceleration, Steering).
- **Algorithm**: PPO (Proximal Policy Optimization) with GAE (Generalized Advantage Estimation) natively hardcoded with zero-entropy coefficients.
- **Topology**: Concatenated MLP Baseline AND Set-Attention Transformer Architectures (Wayformer-Lite).
- **Environment**: Waymax (JAX-based Simulator for WOMD) running Direct Tensor integrations.

---
*Built with [Waymax](https://github.com/waymo-research/waymax) and JAX.*
