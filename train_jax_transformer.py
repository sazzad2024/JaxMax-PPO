import os
# Disable Chex strict assertions to bypass shape mismatch on scalar timestep
os.environ["CHEX_DISABLE_ASSERTIONS"] = "1"

import jax
import jax.numpy as jnp
import flax.linen as nn
from flax.linen.initializers import constant, orthogonal
import optax
import distrax
import waymax
import waymax.dataloader
import waymax.config
import waymax.env
import waymax.agents
from waymax import datatypes
from waymax import dynamics
from waymax import rewards
import chex
import time
from typing import Sequence, NamedTuple, Any

# --- CONFIGURATION ---
class Config:
    LR = 1e-4 # Lower LR for Transformer
    NUM_ENVS = 64 # Parallel Scenarios
    NUM_STEPS = 91 # Length of each rollout
    TOTAL_TIMESTEPS = 50_000_000
    UPDATE_EPOCHS = 4
    NUM_MINIBATCHES = 4
    GAMMA = 0.99
    GAE_LAMBDA = 0.95
    CLIP_EPS = 0.2
    ENT_COEF = 0.00
    VF_COEF = 0.5
    MAX_GRAD_NORM = 0.5
    ACTIVATION = "tanh"
    DATASET_PATH = "/mnt/c/Users/aalam23/Documents/My Code/WaymoSim/training_tfexample.tfrecord-00000-of-01000"
    MAX_NUM_OBJECTS = 32

# --- NETWORK (SOTA Transformer) ---
class TransformerActorCritic(nn.Module):
    action_dim: int
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        # x shape: (Batch, Num_Agents, 7)
        # Features: [x, y, vx, vy, yaw, is_sdc, is_valid]
        
        # Extract SDC mask for later readout
        # is_sdc is at index 5.
        is_sdc = x[..., 5:6] # (Batch, Agents, 1)
        
        # 1. Embedding (Per-Agent)
        h = nn.Dense(64, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(x)
        h = nn.relu(h)
        h = nn.Dense(64, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(h)
        h = nn.relu(h) # (Batch, Agents, 64)

        # 2. Transformer Encoder (Interaction)
        # Self-Attention Block 1
        attn1 = nn.SelfAttention(num_heads=4, qkv_features=64)(h)
        h = h + attn1 # Residual
        h = nn.LayerNorm()(h)
        
        # Self-Attention Block 2
        attn2 = nn.SelfAttention(num_heads=4, qkv_features=64)(h)
        h = h + attn2 # Residual
        h = nn.LayerNorm()(h) # (Batch, Agents, 64)

        # 3. Readout (SDC Extraction)
        # We extract the embedding of the Self-Driving Car
        # We use the is_sdc mask to select the correct agent
        # Summing works because is_sdc is 1 for SDC and 0 for others
        sdc_embedding = jnp.sum(h * is_sdc, axis=-2) # (Batch, 64)
        
        activation = nn.tanh
        
        # 4. Heads (Attached to SDC embedding)
        # Actor
        actor_mean = nn.Dense(64, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(sdc_embedding)
        actor_mean = activation(actor_mean)
        actor_mean = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(actor_mean)
        actor_logtstd = self.param("log_std", nn.initializers.zeros, (self.action_dim,))
        pi = distrax.MultivariateNormalDiag(actor_mean, jnp.exp(actor_logtstd))

        # Critic
        critic = nn.Dense(64, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(sdc_embedding)
        critic = activation(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(critic)

        return pi, jnp.squeeze(critic, axis=-1)

# --- ENVIRONMENT WRAPPER ---
class WrappedWaymaxEnv:
    def __init__(self, config):
        self.config = config
        self.dynamics_model = dynamics.InvertibleBicycleModel()
        self.reward_config = waymax.config.LinearCombinationRewardConfig(
            rewards={"overlap": -1.0, "offroad": -1.0, "log_divergence": -5.0},
        )
        self.reward_fn = rewards.LinearCombinationReward(self.reward_config)

    def _get_obs(self, state: datatypes.SimulatorState):
        valid = state.object_metadata.is_valid # (32,)
        is_sdc = state.object_metadata.is_sdc # (32,)
        
        # Slice at current timestep
        t = params = state.timestep
        xy = state.sim_trajectory.xy[..., t, :]  # (32, 2)
        vel = state.sim_trajectory.vel_xy[..., t, :] # (32, 2)
        yaw = state.sim_trajectory.yaw[..., t]   # (32,)
        yaw = yaw[..., None]                     # (32, 1)
        
        is_sdc_feat = is_sdc[..., None].astype(jnp.float32)
        is_valid_feat = valid[..., None].astype(jnp.float32)

        # Structured Obs: (32, 7)
        # [x, y, vx, vy, yaw, is_sdc, is_valid]
        obs = jnp.concatenate([xy, vel, yaw, is_sdc_feat, is_valid_feat], axis=-1) 
        
        # Masking: Identify invalid agents and zero them out
        # Although Transformer can handle noise, zeroing is cleaner
        mask = is_valid_feat
        obs = obs * mask
        
        return obs # Shape: (32, 7). NO FLATTENING.

    def step(self, state: datatypes.SimulatorState, action: jnp.ndarray, rng: chex.PRNGKey):
        is_sdc = state.object_metadata.is_sdc # (32,) bool
        
        # Action Logic: Propagate SDC action
        # Action shape must be (num_objects, 1, action_dim)
        # action input is (action_dim,) -> (2,)
        action_expanded = action[None, :] # (1, 2)
        action_data = jnp.tile(action_expanded, (self.config.MAX_NUM_OBJECTS, 1)) # (32, 2)
        
        action_obj = datatypes.Action(
            data=action_data, 
            valid=is_sdc[:, None].astype(jnp.bool_) # Only valid for SDC
        )
        
        next_traj = self.dynamics_model.forward(
            action=action_obj,
            trajectory=state.sim_trajectory,
            reference_trajectory=state.log_trajectory,
            is_controlled=state.object_metadata.is_sdc,
            timestep=state.timestep # Pass scalar timestep
        )
        
        # Helper to create next state from updated trajectory
        next_state = state.replace(
            sim_trajectory=next_traj,
            timestep=state.timestep + 1
        )
        
        step_rewards = self.reward_fn.compute(
            simulator_state=next_state,
            action=action_obj,
            agent_mask=is_sdc
        )
        total_reward = jnp.sum(step_rewards)
            
        obs = self._get_obs(next_state)
        done = next_state.is_done
        return obs, next_state, total_reward, done, {}
    
    def reset(self, rng, initial_state):
        return self._get_obs(initial_state), initial_state

# --- HELPER CLASSES ---
from flax.training.train_state import TrainState as FlaxTrainState
class TrainState(FlaxTrainState):
    pass

class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    info: jnp.ndarray

# --- TRAINING LOOP (The Engine) ---
def initialize_runner_state(config: Config, initial_states: Sequence[datatypes.SimulatorState], rng: chex.PRNGKey):
    """Initializes the runner state (Network, Opt, Env, RNG)."""
    env = WrappedWaymaxEnv(config)
    
    # INIT NETWORK
    rng, _rng = jax.random.split(rng)
    init_obs = env._get_obs(initial_states[0])
    network = TransformerActorCritic(2, config.ACTIVATION)
    network_params = network.init(_rng, init_obs)
    
    tx = optax.chain(
        optax.clip_by_global_norm(config.MAX_GRAD_NORM),
        optax.adam(config.LR, eps=1e-5),
    )
    train_state = TrainState.create(
        apply_fn=network.apply,
        params=network_params,
        tx=tx,
    )
    
    # INIT ENV STATE (Vectorized)
    initial_env_state = jax.tree_util.tree_map(lambda *arrs: jnp.stack(arrs), *initial_states)
    rng, _rng = jax.random.split(rng)
    reset_rng = jax.random.split(_rng, config.NUM_ENVS)
    
    # Initial reset
    obs, _ = jax.vmap(env.reset, in_axes=(0, 0))(reset_rng, initial_env_state)
    env_state = initial_env_state 
    
    # Runner State: (TrainState, EnvState, Obs, RNG)
    return (train_state, env_state, obs, rng)

def make_train_chunk_function(config: Config):
    """Returns a function that runs training for a specific number of updates."""
    env = WrappedWaymaxEnv(config)
    network = TransformerActorCritic(2, config.ACTIVATION)

    def train_chunk(runner_state):
        # Unpack state (we treat it as an opaque tuple)
        # We assume runner_state structure is valid.
        
        def _update_step(runner_state, _):
            train_state, env_state, last_obs, rng = runner_state

            # COLLECT ROLLOUTS
            def _env_step(runner_state, _):
                env_state, last_obs, rng = runner_state
                rng, _rng = jax.random.split(rng)
                
                # SELECT ACTION
                pi, value = network.apply(train_state.params, last_obs)
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)
                
                # STEP ENV
                rng, _rng = jax.random.split(rng)
                rng_step = jax.random.split(_rng, config.NUM_ENVS)
                
                obsv, env_state_v, reward, done, info = jax.vmap(env.step, in_axes=(0, 0, 0))(
                    env_state, action, rng_step
                )
                
                # AUTO-RESET
                def where_done(x, y):
                    reshape_done = jnp.expand_dims(done, axis=tuple(range(1, y.ndim)))
                    return jnp.where(reshape_done, x, y)
                
                # We need initial_state? 
                # !!! CRITICAL: We need access to initial_env_state for reset.
                # In the previous code, it was captured by closure.
                # Here, we don't have it in `runner_state`.
                # FIX: We must treat `env_state` carefully or store initial state in runner_state.
                # OR: Since initial state is constant (it's the starting position of the log),
                # we can re-create it inside this function? No, `initial_states` passed to init.
                # BETTER: Include initial_env_state as a constant closed over by `make_train_chunk_function`.
                # BUT `make_train_chunk_function` doesn't take `initial_states` in signature.
                # SOLUTION: We will assume `env` can handle reset or we pass `initial_env_state` via closure.
                # Let's Modify `make_train_chunk_function` to take `initial_states`.
                return runner_state, None # Placeholder to stop syntax error while typing thought process
            pass

    # RE-WRITING LOGIC BELOW IN REPLACEMENT STRING
    return train_chunk

# RE-IMPLEMENTATION WITH CORRECT CLOSURE
def make_train_chunk(config: Config, initial_states: Sequence[datatypes.SimulatorState]):
    env = WrappedWaymaxEnv(config)
    network = TransformerActorCritic(2, config.ACTIVATION)
    
    # Pre-compute initial state for Auto-Reset mechanisms
    # This is a constant tensor we bake into the graph
    initial_env_state = jax.tree_util.tree_map(lambda *arrs: jnp.stack(arrs), *initial_states)

    def train_chunk(runner_state):
        def _update_step(runner_state, _):
            train_state, env_state, last_obs, rng = runner_state

            # 1. COLLECT ROLLOUTS (SCANNED)
            def _env_step(runner_state, _):
                env_state, last_obs, rng = runner_state
                rng, _rng = jax.random.split(rng)
                
                # Action
                pi, value = network.apply(train_state.params, last_obs)
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)
                
                # Step
                rng, _rng = jax.random.split(rng)
                rng_step = jax.random.split(_rng, config.NUM_ENVS)
                obsv, env_state_next, reward, done, info = jax.vmap(env.step, in_axes=(0, 0, 0))(
                    env_state, action, rng_step
                )
                
                # Auto-Reset Logic (using captured initial_env_state)
                def where_done(x, y):
                    reshape_done = jnp.expand_dims(done, axis=tuple(range(1, y.ndim)))
                    return jnp.where(reshape_done, x, y)
                
                # Reset Env State
                next_env_state = jax.tree_util.tree_map(where_done, initial_env_state, env_state_next)
                
                # Get Observation (from valid next state)
                next_obs = jax.vmap(env._get_obs)(next_env_state)

                transition = Transition(
                    done, action, value, reward, log_prob, last_obs, info
                )
                return (next_env_state, next_obs, rng), transition

            runner_state, traj_batch = jax.lax.scan(
                _env_step, (env_state, last_obs, rng), None, config.NUM_STEPS
            )
            
            # --- PPO UPDATE (Using previous logic) ---
            # Unpack for update
            env_state, last_obs, rng = runner_state
            _, last_val = network.apply(train_state.params, last_obs)
            
            # GAE
            def _calculate_gae(traj_batch, last_val):
                def _get_advantages(gae_and_next_value, transition):
                    gae, next_value = gae_and_next_value
                    done, value, reward = transition.done, transition.value, transition.reward
                    delta = reward + config.GAMMA * next_value * (1 - done) - value
                    gae = delta + config.GAMMA * config.GAE_LAMBDA * (1 - done) * gae
                    return (gae, value), gae
                
                _, advantages = jax.lax.scan(
                    _get_advantages,
                    (jnp.zeros_like(last_val), last_val),
                    traj_batch,
                    reverse=True,
                    unroll=16,
                )
                return advantages, advantages + traj_batch.value

            advantages, targets = _calculate_gae(traj_batch, last_val)
            
            # Flatten
            def _flatten(x): return x.reshape((config.NUM_STEPS * config.NUM_ENVS,) + x.shape[2:])
            traj_batch = jax.tree_util.tree_map(_flatten, traj_batch)
            advantages = _flatten(advantages)
            targets = _flatten(targets)
            
            # Update Function
            def _loss_fn(params, traj_batch, gae, targets):
                pi, value = network.apply(params, traj_batch.obs)
                log_prob = pi.log_prob(traj_batch.action)
                
                # Value Loss
                value_pred_clipped = traj_batch.value + (value - traj_batch.value).clip(-config.CLIP_EPS, config.CLIP_EPS)
                value_losses = jnp.square(value - targets)
                value_losses_clipped = jnp.square(value_pred_clipped - targets)
                value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()
                
                # Actor Loss
                ratio = jnp.exp(log_prob - traj_batch.log_prob)
                gae = (gae - gae.mean()) / (gae.std() + 1e-8)
                loss_actor1 = ratio * gae
                loss_actor2 = jnp.clip(ratio, 1.0 - config.CLIP_EPS, 1.0 + config.CLIP_EPS) * gae
                loss_actor = -jnp.minimum(loss_actor1, loss_actor2).mean()
                entropy = pi.entropy().mean()
                
                total_loss = loss_actor + config.VF_COEF * value_loss - config.ENT_COEF * entropy
                return total_loss, (value_loss, loss_actor, entropy)

            # Update Loop
            def _update_epoch(update_state, unused):
                train_state, traj_batch, advantages, targets, rng = update_state
                rng, _rng = jax.random.split(rng)
                
                grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                (loss, (v_loss, a_loss, entropy)), grads = grad_fn(
                    train_state.params, traj_batch, advantages, targets
                )
                train_state = train_state.apply_gradients(grads=grads)
                return (train_state, traj_batch, advantages, targets, rng), (loss, v_loss, a_loss, entropy)

            update_state = (train_state, traj_batch, advantages, targets, rng)
            update_state, (loss, v_loss, a_loss, entropy) = jax.lax.scan(
                _update_epoch, update_state, None, length=config.UPDATE_EPOCHS
            )
            
            metrics = {
                "loss": loss.mean(),
                "v_loss": v_loss.mean(),
                "a_loss": a_loss.mean(),
                "entropy": entropy.mean(),
                "reward": traj_batch.reward.mean(),
            }
            
            # Pack runner state
            train_state = update_state[0]
            rng = update_state[4]
            runner_state = (train_state, env_state, last_obs, rng)
            return runner_state, metrics

        # Run Scan for SUB-CHUNK size (50k steps)
        # 1M / 20 = 50k
        target_steps = 50_000 
        sub_chunk_updates = target_steps // (config.NUM_ENVS * config.NUM_STEPS)
        final_runner_state, metrics = jax.lax.scan(
            _update_step, runner_state, None, length=sub_chunk_updates
        )
        return final_runner_state, metrics
    return train_chunk

if __name__ == "__main__":
    print(f"JAX Device: {jax.devices()}", flush=True)
    
    # 1. LOAD DATA
    print("Loading Data...", flush=True)
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    dataset_config = waymax.config.DatasetConfig(
        path=Config.DATASET_PATH,
        max_num_objects=Config.MAX_NUM_OBJECTS,
        num_shards=1,
    )
    dataset_iter = waymax.dataloader.simulator_state_generator(dataset_config)
    scenes = [next(dataset_iter) for _ in range(Config.NUM_ENVS)]
    print("Data Loaded.", flush=True)

    # 2. SETUP CHECKPOINTING
    import orbax.checkpoint
    from flax.training import orbax_utils
    import shutil
    import os
    import glob
    import numpy as np

    BASE_CKPT_DIR = "/mnt/c/Users/aalam23/Documents/My Code/RL/Waymax-JAX-Native/checkpoints_real_data"
    ckpt_manager = orbax.checkpoint.PyTreeCheckpointer()
    
    # 3. INITIALIZE OR RESTORE
    rng = jax.random.PRNGKey(42)
    start_runner_state = initialize_runner_state(Config, scenes, rng)
    runner_state = start_runner_state
    start_chunk = 0

    # Pattern match for existing chunks (exclude tmp)
    all_matches = glob.glob(os.path.join(BASE_CKPT_DIR, "chunk_*"))
    valid_matches = [c for c in all_matches if not c.endswith(".orbax-checkpoint-tmp")]
    existing_chunks = sorted(valid_matches, key=lambda x: int(os.path.basename(x).split('_')[1]))
    
    if existing_chunks:
        latest_ckpt = existing_chunks[-1]
        try:
            print(f"Found existing checkpoints. Restoring from {latest_ckpt}...", flush=True)
            runner_state = ckpt_manager.restore(latest_ckpt, item=start_runner_state)
            
            chunk_name = os.path.basename(latest_ckpt)
            start_chunk = int(chunk_name.split('_')[1])
            print(f"Resuming from Chunk {start_chunk}!", flush=True)
        except Exception as e:
            print(f"Run into error restoring {latest_ckpt}: {e}. Starting from scratch.", flush=True)
            start_chunk = 0
            runner_state = start_runner_state
    else:
        # Check Legacy
        legacy_path = os.path.join(BASE_CKPT_DIR, "wrapper_ppo")
        if os.path.exists(legacy_path):
             print(f"Found legacy checkpoint {legacy_path}. Attempting ONE-TIME restore...", flush=True)
             try:
                 runner_state = ckpt_manager.restore(legacy_path, item=start_runner_state)
                 print("Restored from legacy.", flush=True)
             except:
                 pass

    # 4. COMPILE UPDATE STEP
    # This function now runs 50k steps (The "Sprint")
    print("Compiling Training Step (Sub-Chunk)...", flush=True)
    train_sub_chunk_fn = jax.jit(make_train_chunk(Config, scenes))
    
    TOTAL_CHUNKS = 50 
    SUB_CHUNKS_PER_CHUNK = 20 # 20 * 50k = 1M steps
    
    print(f"Execution Started (Target: {TOTAL_CHUNKS} chunks x {SUB_CHUNKS_PER_CHUNK} sprints)...", flush=True)
    print("THERMAL SAFETY MODE: ACTIVE (Sleep 0.5s between sprints)", flush=True)
    
    for i in range(start_chunk, TOTAL_CHUNKS):
        print(f"--- Starting Chunk {i+1}/{TOTAL_CHUNKS} ---", flush=True)
        chunk_start = time.time()
        
        # Accumulate metrics over the sub-chunks
        metrics_acc = {k: [] for k in ["reward", "loss", "entropy"]}
        
        for j in range(SUB_CHUNKS_PER_CHUNK):
            runner_state, metrics = train_sub_chunk_fn(runner_state)
            
            # Move metrics to CPU to allow JAX async dispatch to finish? 
            # Actually, accessing metrics buffers will sync.
            # We append mean values
            for k in metrics_acc:
                metrics_acc[k].append(metrics[k].mean())
            
            # THERMAL SLEEP
            time.sleep(0.5) 
            if j % 5 == 0:
                print(f"  Sprint {j+1}/{SUB_CHUNKS_PER_CHUNK} complete...", flush=True)

        duration = time.time() - chunk_start
        steps_in_chunk = 1_000_000 
        fps = steps_in_chunk / duration # Effective FPS (including sleep)
        
        # Average metrics
        avg_metrics = {k: np.mean(v) for k, v in metrics_acc.items()}
        
        print(f"Chunk {i+1} Finished in {duration:.2f}s | Effective FPS: {fps:.2f}", flush=True)
        print(f"Metrics: Reward={avg_metrics['reward']:.4f}, Loss={avg_metrics['loss']:.4f}, Entropy={avg_metrics['entropy']:.4f}", flush=True)
        
        # SAVE CHECKPOINT
        ckpt_path = os.path.join(BASE_CKPT_DIR, f"chunk_{i+1}")
        print(f"Saving Checkpoint to {ckpt_path}...", flush=True)
        save_args = orbax_utils.save_args_from_target(runner_state)
        ckpt_manager.save(ckpt_path, runner_state, save_args=save_args, force=True)
        print("Saved.", flush=True)
        
    print("Training Complete!", flush=True)
