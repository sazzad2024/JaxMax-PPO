import os
os.environ["CHEX_DISABLE_ASSERTIONS"] = "1"
import jax
import jax.numpy as jnp
import flax.linen as nn
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState as FlaxTrainState
import orbax.checkpoint
from flax.training import orbax_utils
import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')

import distrax
import waymax
import waymax.dataloader
import waymax.metrics
import optax
from waymax import config as _config
from waymax import datatypes
from waymax import dynamics
from waymax import rewards
import chex

class Config:
    ACTIVATION = "tanh"
    MAX_GRAD_NORM = 0.5
    MAX_NUM_OBJECTS = 32
    NUM_ENVS = 64
    NUM_STEPS = 128
    DATASET_PATH = "/mnt/c/Users/aalam23/Documents/My Code/WaymoSim/waymo_sample.tfrecord"
    CHECKPOINT_PATH = "/mnt/c/Users/aalam23/Documents/My Code/RL/Waymax-JAX-Native/checkpoints_transformer/chunk_50"

class TransformerActorCritic(nn.Module):
    action_dim: int
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        is_sdc = x[..., 5:6]
        h = nn.Dense(64, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(x)
        h = nn.relu(h)
        h = nn.Dense(64, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(h)
        h = nn.relu(h)

        attn1 = nn.SelfAttention(num_heads=4, qkv_features=64)(h)
        h = h + attn1
        h = nn.LayerNorm()(h)
        
        attn2 = nn.SelfAttention(num_heads=4, qkv_features=64)(h)
        h = h + attn2
        h = nn.LayerNorm()(h)

        sdc_embedding = jnp.sum(h * is_sdc, axis=-2)
        
        activation = nn.tanh
        
        actor_mean = nn.Dense(64, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(sdc_embedding)
        actor_mean = activation(actor_mean)
        actor_mean = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(actor_mean)
        actor_logtstd = self.param("log_std", nn.initializers.zeros, (self.action_dim,))
        pi = distrax.MultivariateNormalDiag(actor_mean, jnp.exp(actor_logtstd))

        critic = nn.Dense(64, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(sdc_embedding)
        critic = activation(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(critic)

        return pi, jnp.squeeze(critic, axis=-1)

class WrappedWaymaxEnv:
    def __init__(self, config):
        self.config = config
        self.dynamics_model = dynamics.InvertibleBicycleModel()

    def _get_obs(self, state: datatypes.SimulatorState):
        valid = state.object_metadata.is_valid
        is_sdc = state.object_metadata.is_sdc
        t = state.timestep
        xy = state.sim_trajectory.xy[..., t, :]
        vel = state.sim_trajectory.vel_xy[..., t, :]
        yaw = state.sim_trajectory.yaw[..., t]
        yaw = yaw[..., None]
        is_sdc_feat = is_sdc[..., None].astype(jnp.float32)
        is_valid_feat = valid[..., None].astype(jnp.float32)
        obs = jnp.concatenate([xy, vel, yaw, is_sdc_feat, is_valid_feat], axis=-1) 
        mask = is_valid_feat
        obs = obs * mask
        return obs

    def step(self, state: datatypes.SimulatorState, action: jnp.ndarray, rng: chex.PRNGKey):
        is_sdc = state.object_metadata.is_sdc
        action_expanded = action[None, :]
        action_data = jnp.tile(action_expanded, (self.config.MAX_NUM_OBJECTS, 1))
        action_obj = datatypes.Action(
            data=action_data, 
            valid=is_sdc[:, None].astype(jnp.bool_)
        )
        
        next_traj = self.dynamics_model.forward(
            action=action_obj,
            trajectory=state.sim_trajectory,
            reference_trajectory=state.log_trajectory,
            is_controlled=state.object_metadata.is_sdc,
            timestep=state.timestep
        )
        
        next_state = state.replace(
            sim_trajectory=next_traj,
            timestep=state.timestep + 1
        )
        
        # We manually compute metrics here like in evaluate_agent.py
        overlap = waymax.metrics.OverlapMetric().compute(next_state)
        offroad = waymax.metrics.OffroadMetric().compute(next_state)
        
        obs = self._get_obs(next_state)
        done = next_state.is_done
        return obs, next_state, overlap.value, offroad.value, done

    def reset(self, rng, initial_state):
        return self._get_obs(initial_state), initial_state

class TrainState(FlaxTrainState):
    pass

def evaluate():
    print(f"JAX Device: {jax.devices()}", flush=True)
    print("Loading Data...", flush=True)
    dataset_config = waymax.config.DatasetConfig(
        path=Config.DATASET_PATH,
        max_num_objects=Config.MAX_NUM_OBJECTS,
        num_shards=1,
    )
    dataset_iter = waymax.dataloader.simulator_state_generator(dataset_config)
    scenes = [next(dataset_iter) for _ in range(Config.NUM_ENVS)]
    print("Data Loaded.", flush=True)

    env = WrappedWaymaxEnv(Config)
    rng = jax.random.PRNGKey(42)
    rng, _rng = jax.random.split(rng)
    
    init_obs = env._get_obs(scenes[0])
    network = TransformerActorCritic(2, Config.ACTIVATION)
    network_params = network.init(_rng, init_obs)
    
    train_state = TrainState.create(
        apply_fn=network.apply,
        params=network_params,
        tx=optax.chain(
            optax.clip_by_global_norm(Config.MAX_GRAD_NORM),
            optax.adam(1e-4, eps=1e-5),
        ),
    )
    
    initial_env_state = jax.tree_util.tree_map(lambda *arrs: jnp.stack(arrs), *scenes)
    obs, _ = jax.vmap(env.reset, in_axes=(0, 0))(jax.random.split(rng, Config.NUM_ENVS), initial_env_state)
    
    runner_state = (train_state, initial_env_state, obs, rng)
    
    ckpt_manager = orbax.checkpoint.PyTreeCheckpointer()
    print(f"Loading checkpoint {Config.CHECKPOINT_PATH}...")
    try:
        runner_state = ckpt_manager.restore(Config.CHECKPOINT_PATH, item=runner_state)
        print("Checkpoint restored successfully.")
    except Exception as e:
        print(f"Failed to restore: {e}")
        return

    train_state, env_state, last_obs, rng = runner_state
    params = train_state.params

    @jax.jit
    def run_eval_batch(rng, initial_states):
        e_state = jax.tree_util.tree_map(lambda *arrs: jnp.stack(arrs), *initial_states)
        _obs = jax.vmap(env._get_obs)(e_state)
        
        def _step(carrier, _):
            state, last_obs, rng = carrier
            rng, _rng = jax.random.split(rng)
            
            pi, _ = network.apply(params, last_obs)
            action = pi.mode()
            
            rng, step_rng = jax.random.split(rng)
            step_rngs = jax.random.split(step_rng, Config.NUM_ENVS)
            
            next_obs, next_state, overlap, offroad, done = jax.vmap(env.step, in_axes=(0, 0, 0))(
                state, action, step_rngs
            )
            
            is_sdc = state.object_metadata.is_sdc
            sdc_overlap = (overlap * is_sdc).sum(axis=-1)
            sdc_offroad = (offroad * is_sdc).sum(axis=-1)
            
            metrics = {
                "overlap": sdc_overlap,
                "offroad": sdc_offroad,
            }
            return (next_state, next_obs, rng), metrics

        _, metrics_traj = jax.lax.scan(
            _step, (e_state, _obs, rng), None, length=Config.NUM_STEPS
        )
        return metrics_traj

    print("Running Inference...", flush=True)
    rng = jax.random.PRNGKey(42)
    metrics = run_eval_batch(rng, scenes)
    
    has_collision = (metrics['overlap'] > 0).any(axis=0)
    has_offroad = (metrics['offroad'] > 0).any(axis=0)
    
    collision_rate = has_collision.mean() * 100
    offroad_rate = has_offroad.mean() * 100
    success_rate = (~(has_collision | has_offroad)).mean() * 100
    
    print("\n=== Evaluation Results ===", flush=True)
    print(f"Episodes Evaluated: {Config.NUM_ENVS}")
    print(f"Collision Rate:     {collision_rate:.2f}%")
    print(f"Off-Road Rate:      {offroad_rate:.2f}%")
    print(f"Clean Run Rate:     {success_rate:.2f}%")
    print("==========================", flush=True)

if __name__ == "__main__":
    evaluate()
