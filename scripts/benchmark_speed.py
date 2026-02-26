import os
import time
import tensorflow as tf

# Disable TF GPU
try:
    tf.config.set_visible_devices([], 'GPU')
    print("Disabled TF GPU usage.", flush=True)
except Exception as e:
    print(f"Failed to disable TF GPU: {e}", flush=True)

import jax
import jax.numpy as jnp
from waymax import config as _config
from waymax import datatypes
from waymax import dynamics
from waymax import env as _env
from waymax import agents

class Config:
    MAX_NUM_OBJECTS = 32
    NUM_ENVS = 64
    DATASET_PATH = "/mnt/c/Users/aalam23/Documents/My Code/WaymoSim/waymo_sample.tfrecord"

def benchmark():
    print("--- BENCHMARK START ---", flush=True)

    # 1. Setup Data
    d_config = _config.DatasetConfig(
        path=Config.DATASET_PATH,
        max_num_objects=Config.MAX_NUM_OBJECTS,
        num_shards=1,
        batch_dims=(Config.NUM_ENVS,),
        repeat=None
    )
    
    import waymax
    # Load batch of states (64, 32, ...)
    dataset_iter = waymax.dataloader.simulator_state_generator(d_config)
    initial_state_batch = next(dataset_iter)
    
    print(f"Initial State Batch Shape: {initial_state_batch.shape}", flush=True)
    
    # Dynamics Model
    dynamics_model = dynamics.InvertibleBicycleModel()
    rng = jax.random.PRNGKey(0)

    # --- DEFINE SINGLE ENV STEP (Unbatched) ---
    def step_env_single(state, key):
        # State shape: (32, ...) - Single Env
        
        # 1. Action Construction
        # Create zero action (32, 2)
        act_data = jnp.zeros((Config.MAX_NUM_OBJECTS, 2))
        is_sdc = state.object_metadata.is_sdc # (32,) bool
        
        # Valid mask: (32, 1)
        valid_mask = is_sdc[:, None].astype(jnp.bool_)
        
        action_obj = datatypes.Action(
             data=act_data,
             valid=valid_mask
        )
        
        # 2. Dynamics Forward
        # Timestep is scalar here
        next_traj = dynamics_model.forward(
            action=action_obj,
            trajectory=state.sim_trajectory,
            reference_trajectory=state.log_trajectory,
            is_controlled=is_sdc,
            timestep=state.timestep
        )
        
        # 3. State Update
        next_state = state.replace(
            sim_trajectory=next_traj,
            timestep=state.timestep + 1
        )
        
        return next_state

    # --- BENCHMARK 1: JAX SCAN (Batched with vmap) ---
    print("\n[1] Benchmarking JAX Native Scan...", flush=True)
    
    # Vmapped step function
    step_batch_fn = jax.vmap(step_env_single, in_axes=(0, 0))
    
    def scan_step_fn(carry, _):
        state, key = carry
        key, subkey = jax.random.split(key)
        # Split subkey for batch (64,)
        subkeys = jax.random.split(subkey, Config.NUM_ENVS)
        
        next_state = step_batch_fn(state, subkeys)
        
        return (next_state, key), None

    # Compile Scan
    # Scan carries (BatchState, Key)
    scan_fn = jax.jit(lambda s, k: jax.lax.scan(scan_step_fn, (s, k), None, length=1000))
    
    # Warmup
    print("Compiling...", flush=True)
    start_compile = time.time()
    _ = scan_fn(initial_state_batch, rng)
    jax.block_until_ready(_)
    print(f"Compilation finished in {time.time() - start_compile:.2f}s", flush=True)
    
    # Run
    print("Running JAX Scan (1000 steps)...", flush=True)
    start_time = time.time()
    (final_state, _), _ = scan_fn(initial_state_batch, rng)
    jax.block_until_ready(final_state)
    end_time = time.time()
    
    total_steps = 1000 * Config.NUM_ENVS
    duration = end_time - start_time
    sps_jax = total_steps / duration
    print(f"JAX Scan Duration: {duration:.4f}s")
    print(f"JAX Throughput: {sps_jax:.2f} SPS (Env Steps/Sec)")
    
    
    # --- BENCHMARK 2: PYTHON LOOP (Baseline) ---
    print("\n[2] Benchmarking Python For-Loop...", flush=True)
    
    # Use the same vmapped function, but called in a python loop
    @jax.jit
    def python_step_jit(state, key):
         key, subkey = jax.random.split(key)
         subkeys = jax.random.split(subkey, Config.NUM_ENVS)
         next_state = step_batch_fn(state, subkeys)
         return next_state, key

    # Warmup
    print("Compiling Single Step...", flush=True)
    curr_state = initial_state_batch
    curr_state, rng = python_step_jit(curr_state, rng)
    jax.block_until_ready(curr_state)
    
    # Run loop
    print("Running Python Loop (1000 steps)...", flush=True)
    start_time = time.time()
    curr_state = initial_state_batch
    
    for _ in range(1000):
        curr_state, rng = python_step_jit(curr_state, rng)
    
    # Block at the end
    jax.block_until_ready(curr_state)
    end_time = time.time()
    
    duration = end_time - start_time
    sps_python = total_steps / duration
    print(f"Python Loop Duration: {duration:.4f}s")
    print(f"Python Throughput: {sps_python:.2f} SPS (Env Steps/Sec)")
    
    
    # --- RESULT ---
    print("\n--- RESULTS ---")
    print(f"JAX Scan: {sps_jax:.2f} SPS")
    print(f"Python Loop: {sps_python:.2f} SPS")
    print(f"Speedup: {sps_jax / sps_python:.2f}x")

if __name__ == "__main__":
    benchmark()
