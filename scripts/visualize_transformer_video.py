import os
os.environ["CHEX_DISABLE_ASSERTIONS"] = "1"
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import orbax.checkpoint
import optax
import waymax
from waymax import config as _config
from waymax import visualization

# Import our Transformer setup
from evaluate_transformer import Config, TransformerActorCritic, WrappedWaymaxEnv, TrainState

def render_transformer_video():
    print("Initializing Visualizer for Transformer Agent...")
    
    # 1. Load Data
    d_config = _config.DatasetConfig(
        path=Config.DATASET_PATH,
        max_num_objects=Config.MAX_NUM_OBJECTS,
        num_shards=1,
    )
    dataset_iter = waymax.dataloader.simulator_state_generator(d_config)
    scene = next(dataset_iter) # Grab the very first scene
    
    # Scene has no batch dim if loaded this way
    # Let's verify shape
    print(f"Scene Leaf Shape (expect 32, 91, 2): {scene.sim_trajectory.xy.shape}")
    
    # 2. Init Network
    env = WrappedWaymaxEnv(Config)
    rng = jax.random.PRNGKey(42)
    network = TransformerActorCritic(2, Config.ACTIVATION)
    
    init_obs = env._get_obs(scene)
    rng, _rng = jax.random.split(rng)
    network_params = network.init(_rng, init_obs)
    
    tx = optax.chain(
        optax.clip_by_global_norm(Config.MAX_GRAD_NORM),
        optax.adam(1e-4, eps=1e-5),
    )
    
    dummy_train_state = TrainState.create(
        apply_fn=network.apply,
        params=network_params,
        tx=tx,
    )
    
    # Note: evaluate_transformer uses batched runner state for restore.
    # Let's recreate 64-batch structure to satisfy PyTreeCheckpointer
    dummy_scenes = [scene for _ in range(Config.NUM_ENVS)]
    dummy_env_state = jax.tree_util.tree_map(lambda *arrs: jnp.stack(arrs), *dummy_scenes)
    dummy_obs, _ = jax.vmap(env.reset, in_axes=(0, 0))(jax.random.split(rng, Config.NUM_ENVS), dummy_env_state)
    
    dummy_runner_state = (dummy_train_state, dummy_env_state, dummy_obs, rng)
    
    ckpt_manager = orbax.checkpoint.PyTreeCheckpointer()
    print(f"Loading checkpoint {Config.CHECKPOINT_PATH}...")
    try:
        runner_state = ckpt_manager.restore(Config.CHECKPOINT_PATH, item=dummy_runner_state)
        print("Checkpoint restored successfully.")
    except Exception as e:
        print(f"Failed to restore: {e}")
        return

    train_state = runner_state[0]
    params = train_state.params

    # 3. Simulate One Episode Unbatched
    @jax.jit
    def step_fn(state, obs, rng):
        pi, _ = network.apply(params, obs)
        action = pi.mode() # Deterministic for viz
        
        # Step environment
        # step returns obs, next_state, overlap, offroad, done
        next_obs, next_state, _, _, done = env.step(state, action, rng)
        return next_state, next_obs, done

    print("Running Simulation Loop...")
    current_state = scene
    obs = env._get_obs(current_state)
    states_history = [current_state]
    
    for t in range(90): # Max Waymax steps is usually 90
        rng, step_rng = jax.random.split(rng)
        current_state, obs, done = step_fn(current_state, obs, step_rng)
        states_history.append(current_state)
        if done:
            break
            
    print(f"Collected {len(states_history)} steps. Rendering Video...")

    fig, ax = plt.subplots(figsize=(10, 10))
    def update(i):
        ax.clear()
        s = states_history[i]
        visualization.viz.plot_simulator_state_matplotlib(
            ax, 
            s,
            viz_config=visualization.utils.VizConfig(show_agent_id=True),
            use_log_traj=False # We want to see the simulated driving!
        )
        ax.set_title(f"Transformer PPO - Step {i}")

    ani = animation.FuncAnimation(fig, update, frames=len(states_history), interval=100)
    
    gif_path = "transformer_demo.gif"
    try:
        writer = animation.PillowWriter(fps=10)
        ani.save(gif_path, writer=writer)
        print(f"Video saved to {gif_path}")
    except Exception as e:
        print(f"Failed to save gif: {e}")

if __name__ == "__main__":
    render_transformer_video()
