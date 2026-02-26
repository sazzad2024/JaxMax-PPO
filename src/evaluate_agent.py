import jax
import jax.numpy as jnp
import flax.linen as nn
from flax.training.train_state import TrainState as FlaxTrainState
import optax
import orbax.checkpoint
from flax.training import orbax_utils
import numpy as np
import tensorflow as tf
from typing import Sequence, NamedTuple, Any
# from tensorflow_probability.substrates import jax as tfp # Removed unused import
# tfd = tfp.distributions

# Waymax Imports
import waymax
from waymax import config as _config
from waymax import datatypes
from waymax import dynamics
from waymax import env as _env
from waymax import agents
from waymax import rewards

# --- CONFIGURATION (Must match training) ---
class Config:
    # Network
    ACTIVATION = "tanh"
    
    # Env
    MAX_NUM_OBJECTS = 32
    NUM_ENVS = 64 # Evaluation Batch Size
    NUM_STEPS = 90 # Waymo scenes are ~9s (90 steps). Training used 128 (padded).
    
    # Data
    DATASET_PATH = "/mnt/c/Users/aalam23/Documents/My Code/WaymoSim/waymo_sample.tfrecord"
    
    # Checkpoint
    # We test on chunk_42 (Latest valid)
    CHECKPOINT_PATH = "/mnt/c/Users/aalam23/Documents/My Code/RL/Waymax-JAX-Native/checkpoints/chunk_42"



# --- NETWORK (Must match training) ---
# import distrax # Removed due to hang
from flax.linen.initializers import constant, orthogonal
from tensorflow_probability.substrates import jax as tfp
tfd = tfp.distributions

# --- NETWORK (Must match training) ---
class ActorCritic(nn.Module):
    action_dim: int
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        if self.activation == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh

        # Feature Extractor (Shared)
        feature = nn.Dense(64, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(x)
        feature = activation(feature)
        feature = nn.Dense(64, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(feature)
        feature = activation(feature)

        # Actor
        actor_mean = nn.Dense(64, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(feature)
        actor_mean = activation(actor_mean)
        actor_mean = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(actor_mean)
        actor_logtstd = self.param("log_std", nn.initializers.zeros, (self.action_dim,))
        # Use TFP here
        pi = tfd.MultivariateNormalDiag(actor_mean, jnp.exp(actor_logtstd))

        # Critic
        critic = nn.Dense(64, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(feature)
        critic = activation(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(critic)

        return pi, jnp.squeeze(critic, axis=-1)

class TrainState(FlaxTrainState):
    pass

# --- ENV WRAPPER (Must match training logic) ---
class WrappedWaymaxEnv:
    def __init__(self, config):
        self.config = config
        self.dynamics_model = dynamics.InvertibleBicycleModel()
        self.reward_config = waymax.config.LinearCombinationRewardConfig(
            rewards={"overlap": -1.0, "offroad": -1.0, "log_divergence": -0.1},
        )
        self.reward_fn = rewards.LinearCombinationReward(self.reward_config)
        
        # Load Env
        self.env_config = _config.EnvironmentConfig(
            max_num_objects=self.config.MAX_NUM_OBJECTS
        )

    def _get_obs(self, state: datatypes.SimulatorState):
        valid = state.object_metadata.is_valid
        # Slice at current timestep
        t = state.timestep
        xy = state.sim_trajectory.xy[..., t, :]  # (32, 2)
        vel = state.sim_trajectory.vel_xy[..., t, :] # (32, 2)
        yaw = state.sim_trajectory.yaw[..., t]   # (32,)
        yaw = yaw[..., None]                     # (32, 1)
        
        # Simple obs: Concatenate everything 
        flat = jnp.concatenate([xy, vel, yaw], axis=-1) # (32, 5)
        # Handle invalid objects (zero out)
        # Note: In training we just multiplied by mask. 
        # But wait, valid is (32,), flat is (32, 5).
        mask = valid[..., None]
        flat = flat * mask
        
        return jnp.reshape(flat, (-1,))

    def step(self, state: datatypes.SimulatorState, action: jnp.ndarray, rng: jax.random.PRNGKey):
        # Action is (A_dim,) i.e., (2,)
        # Need to create (32, 2)
        # Note: In Waymax, action is (Num_Objects, Action_Dim)
        
        # Identify SDC
        is_sdc = state.object_metadata.is_sdc
        
        # Broadcast action to SDC
        # We assume action is for SDC.
        # Create full action array (32, 2).
        action_expanded = action[None, :] # (1, 2)
        action_data = jnp.tile(action_expanded, (self.config.MAX_NUM_OBJECTS, 1))
        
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
        
        # Calculate Reward using properly initialized function
        step_rewards = self.reward_fn.compute(
            simulator_state=next_state,
            action=action_obj,
            agent_mask=is_sdc
        )
        total_reward = jnp.sum(step_rewards)
            
        obs = self._get_obs(next_state)
        done = next_state.is_done
        return obs, next_state, total_reward, done, {}

# --- EVALUATION LOGIC ---
def evaluate():
    print("--- Starting Evaluation ---", flush=True)
    
    # 1. Setup Env & Data
    # Note: We use the same config as training for batch size etc
    config = _config.EnvironmentConfig(max_num_objects=Config.MAX_NUM_OBJECTS)
    
    # Load separate dataset/shards for eval
    d_config = _config.DatasetConfig(
        path=Config.DATASET_PATH,
        max_num_objects=Config.MAX_NUM_OBJECTS,
        num_shards=1,
    )
    dataset_iter = waymax.dataloader.simulator_state_generator(d_config)
    
    # Get Batch of Scenes (List of SimulatorState)
    scenes = [next(dataset_iter) for _ in range(Config.NUM_ENVS)]
    print(f"Loaded {len(scenes)} scenes.", flush=True)
    
    # Init Env
    env_wrapper = WrappedWaymaxEnv(Config)
    
    # Init Network
    print("Initializing Network...", flush=True)
    network = ActorCritic(2, Config.ACTIVATION)
    
    # 2. Restore Checkpoint
    print(f"Loading Checkpoint from {Config.CHECKPOINT_PATH}...", flush=True)
    orbax_checkpointer = orbax.checkpoint.PyTreeCheckpointer()
    
    # We need a dummy abstract tree to restore structure
    print("Creating dummy state...", flush=True)
    rng = jax.random.PRNGKey(0)
    init_obs = jnp.zeros((32 * 5,)) # Based on _get_obs size
    network_params = network.init(rng, init_obs)
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-4))
    
    dummy_train_state = TrainState.create(
        apply_fn=network.apply,
        params=network_params,
        tx=tx,
    )
    
    # Create Dummy Runner State to match Checkpoint Structure
    # 1. TrainState (as before)
    # 2. EnvState (Batched SimulatorState)
    dummy_env_state = jax.tree_util.tree_map(lambda *arrs: jnp.stack(arrs), *scenes)
    # 3. Obs (Batched)
    dummy_obs = jnp.zeros((Config.NUM_ENVS, 32 * 5))
    # 4. RNG
    dummy_rng = rng
    
    dummy_runner_state = (dummy_train_state, dummy_env_state, dummy_obs, dummy_rng)
    
    # Restore
    restored_runner_state = orbax_checkpointer.restore(Config.CHECKPOINT_PATH, item=dummy_runner_state)
    restored_train_state = restored_runner_state[0]
    params = restored_train_state.params
    print("Checkpoint Loaded.", flush=True)

    # 3. Evaluation Loop
    
    @jax.jit
    def run_eval_batch(rng, initial_states):
        # Init State (Vectorized)
        env_state = jax.tree_util.tree_map(lambda *arrs: jnp.stack(arrs), *initial_states)
        
        # Reset (Functional)
        # We assume initial_states are already valid start states? 
        # Actually waymax env.reset usually processes the state.
        # But our wrapper.reset just calls _get_obs.
        # Let's just assume env_state is good to go, or call reset logic if needed.
        # wrapper.reset is: return self._get_obs(initial_state), initial_state
        obs = jax.vmap(env_wrapper._get_obs)(env_state)
        
        # Scan Loop
        def _step(carrier, _):
            state, last_obs, rng = carrier
            rng, _rng = jax.random.split(rng)
            
            # Action (Deterministic Mode for Eval? PPO usually uses Mean)
            # pi is multivariate normal. mode is mean.
            pi, _ = network.apply(params, last_obs)
            action = pi.mode() # Mean action
            
            # Step Env
            # We need to replicate the step logic (action expansion etc)
            # We can reuse env_wrapper.step, but capture metrics
            
            # env_wrapper.step returns (obs, next_state, reward, done, info)
            # Note: The reward calculation inside step uses weights.
            # We want RAW metrics.
            
            # Let's look at env_wrapper.step implementation again.
            # It calculates action_obj.
            # We need that action_obj to compute metrics.
            # So we might need to inline the step logic or modify wrapper to return aux info.
            # Easiest: Inline logic here or use wrapper and compute metrics separately (wasteful but easy).
            
            # Using wrapper.step
            # rng is needed for wrapper.step? Yes
            rng, step_rng = jax.random.split(rng)
            step_rngs = jax.random.split(step_rng, Config.NUM_ENVS)
            
            next_obs, next_state, reward, done, info = jax.vmap(env_wrapper.step, in_axes=(0, 0, 0))(
                state, action, step_rngs
            )
            
            # Compute Detailed Metrics
            # We construct action_obj again to pass to metric calculator?
            # Or just rely on state?
            # 'overlap' and 'offroad' are state-based (pos).
            # 'log_divergence' needs action?
            # Let's use waymax.metrics.
            
            # Construct Action Obj (Copy from wrapper)
            is_sdc = state.object_metadata.is_sdc
            action_expanded = action[:, None, :] # (Batch, 1, 2)
            action_data = jnp.tile(action_expanded, (1, Config.MAX_NUM_OBJECTS, 1))
            action_obj = datatypes.Action(
                data=action_data,
                valid=is_sdc[..., None].astype(jnp.bool_)
            )
            
            # Metrics Config
            m_config = _config.MetricsConfig(metrics_to_run=('overlap', 'offroad'))
            
            # Run Metrics - Vmapped
            # Overlap:
            overlap = waymax.metrics.OverlapMetric().compute(next_state)
            # Offroad (OffroadMetric):
            offroad = waymax.metrics.OffroadMetric().compute(next_state)
            
            # Returns (N, Num_Objects). We only care about SDC.
            sdc_overlap = (overlap.value * is_sdc).sum(axis=-1) # (Batch,)
            sdc_offroad = (offroad.value * is_sdc).sum(axis=-1) # (Batch,)
            
            metrics = {
                "overlap": sdc_overlap,
                "offroad": sdc_offroad,
                "reward": reward
            }
            
            return (next_state, next_obs, rng), metrics

        final_carrier, metrics_traj = jax.lax.scan(
            _step, (env_state, obs, rng), None, length=Config.NUM_STEPS
        )
        
        return metrics_traj

    # 4. Run
    print("Running Inference...", flush=True)
    rng = jax.random.PRNGKey(42)
    
    metrics = run_eval_batch(rng, scenes)
    
    # 5. Aggregate Results
    # metrics is (Steps, Batch)
    total_reward = metrics['reward'].sum(axis=0).mean()
    
    # Failure = any collision or offroad in the episode
    has_collision = (metrics['overlap'] > 0).any(axis=0) # (Batch,) boolean
    has_offroad = (metrics['offroad'] > 0).any(axis=0) # (Batch,) boolean
    
    collision_rate = has_collision.mean() * 100
    offroad_rate = has_offroad.mean() * 100
    success_rate = (~(has_collision | has_offroad)).mean() * 100
    
    print("\n=== Evaluation Results ===", flush=True)
    print(f"Episodes Evaluated: {Config.NUM_ENVS}")
    print(f"Mean Reward:        {total_reward:.4f}")
    print(f"Collision Rate:     {collision_rate:.2f}%")
    print(f"Off-Road Rate:      {offroad_rate:.2f}%")
    print(f"Success Rate:       {success_rate:.2f}%")
    print("==========================", flush=True)

if __name__ == "__main__":
    evaluate()
