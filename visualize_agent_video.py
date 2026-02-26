
import os
# Disable TF GPU usage to prevent OOM/Hangs when reusing JAX GPU
import tensorflow as tf
try:
    tf.config.set_visible_devices([], 'GPU')
    print("Disabled TF GPU usage.", flush=True)
except Exception as e:
    print(f"Failed to disable TF GPU: {e}", flush=True)

print("Starting imports...", flush=True)
import jax
print("Imported jax", flush=True)
import jax.numpy as jnp
import numpy as np

# Reordered: Waymax FIRST to avoid conflicts or hangs
from waymax import config as _config
from waymax import datatypes
from waymax import visualization
from waymax.visualization import utils as viz_utils
print("Imported waymax", flush=True)

import matplotlib.pyplot as plt
import matplotlib.animation as animation
print("Imported matplotlib", flush=True)

import orbax.checkpoint
print("Imported orbax", flush=True)

print("Importing evaluate_agent...", flush=True)
from evaluate_agent import ActorCritic, WrappedWaymaxEnv, Config, TrainState
print("Imported evaluate_agent", flush=True)

def visualize():
    print("--- Starting Visualization ---", flush=True)

    # 1. Setup Env & Data (Reduced Batch for Viz)
    # We only need 1 environment to visualize
    VIZ_BATCH_SIZE = 1 
    
    # Init Env Wrapper (Just to get inner dynamics/reward fn if needed)
    # But for stepping we need to replicate the 'step' logic or use wrapper
    env_wrapper = WrappedWaymaxEnv(Config)
    
    # Load 1 Scene
    d_config = _config.DatasetConfig(
        path=Config.DATASET_PATH,
        max_num_objects=Config.MAX_NUM_OBJECTS,
        num_shards=1,
        batch_dims=(VIZ_BATCH_SIZE,), # Load batch of 1
        repeat=None
    )
    # Note: evaluate_agent uses generator.
    # We can use the same generator logic
    import waymax
    # dataset = waymax.dataloader.womd_utils.get_tf_dataset(d_config) # Error
    dataset_iter = waymax.dataloader.simulator_state_generator(d_config)
    
    # Get 1 scene
    scene = next(dataset_iter)
    
    # Slicing Logic: Ensure we have a single (scalar batch) scene
    # Check shape of a known leaf (xy)
    # Expected scalar batch shape: (NumObj, T, 2) -> (32, 91, 2)
    # If batch is present: (Batch, NumObj, T, 2) -> (32, 32, 91, 2)
    sample_leaf = scene.sim_trajectory.xy
    print(f"Original Scene Leaf Shape: {sample_leaf.shape}", flush=True)
    
    if len(sample_leaf.shape) == 4: # Has batch dimension
        print("Slicing [0] from batch...", flush=True)
        scene = jax.tree.map(lambda x: x[0], scene)
    
    print(f"Sliced Scene Leaf Shape: {scene.sim_trajectory.xy.shape}", flush=True)
    # scene is SimulatorState.
    # If batch_dims=(1,), then scene structure is (1, ...)
    
    # Init Network
    print("Initializing Network...", flush=True)
    network = ActorCritic(2, Config.ACTIVATION)
    
    # Restore Checkpoint
    print(f"Loading Checkpoint from {Config.CHECKPOINT_PATH}...", flush=True)
    orbax_checkpointer = orbax.checkpoint.PyTreeCheckpointer()
    
    rng = jax.random.PRNGKey(0)
    init_obs = jnp.zeros((32 * 5,)) 
    network_params = network.init(rng, init_obs)
    
    # Dummy structure
    dummy_runner_state = (
        TrainState.create(apply_fn=network.apply, params=network_params, tx=import_optax_simple()),
        None, # EnvState (None for Waymax usually, or handled by wrapper?) 
              # Wait, restore code in evaluate_agent creates dummy structure.
              # Let's verify evaluate_agent structure.
        jnp.zeros((1,)), # Obs placeholder (shape mismatch doesn't matter for structure usually?)
        rng
    )
    
    # Wait, evaluate_agent.py used:
    # dummy_runner_state = (
    #    TrainState.create(..., params=network_params, tx=optax.chain(...)),
    #    env_wrapper.env_config, # EnvState placeholder? No.
    #    jnp.zeros((Config.NUM_ENVS, 32*5)), # Obs
    #    rng
    # )
    
    # Just grab the restore logic from evaluate_agent if possible or copy it.
    # To avoid shape mismatch, I should stick to Config.NUM_ENVS=64 for restore?
    # Restoration might expect specific array shapes if 'restore' validates shapes.
    # Orbax PyTree restore usually just restores leaves.
    # However, if I want to run VIZ with batch=1, I might need to slice params? 
    # Params are (Features,). They don't have batch dim.
    # So restoration is fine.
    
    # But `dummy_runner_state` structure needs `TrainState`.
    # I need to import optax.
    import optax
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(3e-4))
    
    # Recreate dummy state as in evaluate_agent
    dummy_state = TrainState.create(apply_fn=network.apply, params=network_params, tx=tx)
    # We only care about params.
    
    target = (dummy_state, None, None, None) # Rough target.
    # Orbax might complain if target doesn't match keys.
    # Let's use the EXACT target from evaluate_agent if I can.
    # or just restore directly.
    
    ckpt = orbax_checkpointer.restore(Config.CHECKPOINT_PATH)
    # ckpt is a dict/tuple matching the saved structure (TrainState, EnvState, Obs, RNG)
    
    runner_state = ckpt
    train_state = runner_state[0]
    params = train_state['params'] # Loaded Params
    
    print("Checkpoint Loaded.", flush=True)
    
    # --- RUN SIMULATION ---
    # We run in a python loop to collect states
    
    state = scene
    # State has shape (1, ...) if batch_dims=(1,)
    # If state has batch dim, we must use it.
    
    # JIT the step function?
    # Or just use `env_wrapper.step` which uses `dynamics.forward`.
    # `evaluate_agent` defines `step` which expects `(Batch,)` inputs.
    
    frames = []
    
    rng = jax.random.PRNGKey(42)
    
    print("Running Simulation...", flush=True)
    # Max steps? 80? waymax is usually 80 or 90.
    # Config.MAX_NUM_OBJECTS is 32.
    
    # Initial state
    current_state = state
    # Collecting initial state for video
    # We need to turn state (JAX array) into numpy for matplotlib
    # But `plot_simulator_state_matplotlib` handles JAX array usually?
    # It calls `traj.stack_fields` -> returns numpy.
    
    states_history = [current_state]
    
    # import tqdm # Removed
    for t in range(80): # Run 80 steps
        if t % 10 == 0:
            print(f"Step {t}/80", flush=True)
        # Get Obs
        obs = jax.jit(env_wrapper._get_obs)(current_state) 
        print(f"Step {t} Obs Shape: {obs.shape}", flush=True) # (Batch, ObsDim) = (1, 160)
        
        # Get Action
        rng, action_rng = jax.random.split(rng)
        pi, _ = network.apply(params, obs)
        action = pi.mode() # Deterministic for viz
        
        # Step
        # env_wrapper.step expects (state, action, rng)
        # It handles `jax.vmap` internally?
        # wrapper.step in evaluate_agent is:
        # def step(self, state, action, rng):
        #    ...
        #    next_traj = self.dynamics_model.forward(...)
        
        # The `step` in `evaluate_agent` (which I added) assumes `action` is (Batch, 2)?
        # Or (2,)?
        
        # My implementation validation:
        # evaluate_agent.step line 117: `action_expanded = action[None, :]` -> (1, 2)
        # This implies input action is (2,).
        # Wait, if I have batch size 1...
        # If batch size > 1, this implementation is WRONG in `evaluate_agent`?
        # In evaluate_agent, I used `jax.vmap(env_wrapper.step, ...)`
        # If mapped, `step` receives a SINGLE state and SINGLE action (2,).
        # Then it expands to (1, 2) -> (32, 2).
        # THIS IS CORRECT for vmapped execution.
        
        # So for Visualizer (Batch=1), we can just call `step` directly without vmap?
        # `state` is (1, ...).
        # `step` assumes inputs are SCALAR wrt Batch.
        # So I should squeeze `state` to (param_dim,) before passing?
        # SimulatorState fields are (Batch, NumObj, ...).
        # If I squeeze batch dim, it becomes (NumObj, ...).
        # `evaluate_agent.step` expects (NumObj, ...).
        
        # No squeeze needed as state is scalar batch
        _, next_state, _, _, _ = env_wrapper.step(current_state, action, action_rng)
        
        current_state = next_state
        states_history.append(current_state)
        
        if next_state.is_done: 
            print(f"Episode done at step {t}")
            break

    print(f"Collected {len(states_history)} steps.", flush=True)
    
    # 2. Render Video
    print("Rendering Video...", flush=True)
    
    # Setup Figure
    fig, ax = plt.subplots(figsize=(10, 10))
    
    def update(i):
        ax.clear()
        # Get state at step i
        s = states_history[i]
        # Squeeze batch
        # Squeeze batch
        # s_sq = jax.tree.map(lambda x: jnp.squeeze(x, axis=0), s)
        s_sq = s # Already scalar batch
        
        # Plot
        # viz.plot_simulator_state_matplotlib expects `state`
        visualization.viz.plot_simulator_state_matplotlib(
            ax, 
            s_sq,
            viz_config=visualization.utils.VizConfig(show_agent_id=True),
            use_log_traj=False # Show SIMULATED trajectory
        )
        ax.set_title(f"Step {i}")
    
    ani = animation.FuncAnimation(fig, update, frames=len(states_history), interval=100)
    
    # Save
    video_path = "agent_demo.mp4"
    # Try using ffmpeg writer
    try:
        writer = animation.FFMpegWriter(fps=10)
        ani.save(video_path, writer=writer)
        print(f"Video saved to {video_path}")
    except Exception as e:
        print(f"FFMpeg failed: {e}")
        print("Trying Pillow (GIF)...")
        gif_path = "agent_demo.gif"
        writer = animation.PillowWriter(fps=10)
        ani.save(gif_path, writer=writer)
        print(f"Video saved to {gif_path}")

def import_optax_simple():
    import optax
    return optax.chain(optax.clip_by_global_norm(0.5), optax.adam(3e-4))

if __name__ == "__main__":
    visualize()
