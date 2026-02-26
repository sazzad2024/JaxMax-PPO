
import os
os.environ["CHEX_DISABLE_ASSERTIONS"] = "0"
import jax
import sys

# Import the module (assuming it's in the same dir)
import train_jax

def test_run():
    print("Testing training loop with minimal steps...")
    
    # 1. Monkeypatch Config to be tiny
    train_jax.Config.TOTAL_TIMESTEPS = 1000 # Enough for a few updates
    train_jax.Config.NUM_ENVS = 4
    train_jax.Config.NUM_STEPS = 10
    
    # 2. Mock Data
    import waymax
    import waymax.dataloader
    
    # We need real scenes or mocks.
    # The script loads from file. Let's try to load just a few scenes if file exists.
    # Or mock them.
    # Waymax scenes are complex SimulatorState objects.
    # Better to just use the code as is but limited.
    
    # Check if we can run the make_train_function
    # We need initial states.
    # Let's try to patch the main execution block or just call make_train_function if we can get data.
    
    try:
        dataset_config = waymax.config.DatasetConfig(
            path=train_jax.Config.DATASET_PATH,
            max_num_objects=train_jax.Config.MAX_NUM_OBJECTS,
            num_shards=1,
        )
        dataset_iter = waymax.dataloader.simulator_state_generator(dataset_config)
        scenes = [next(dataset_iter) for _ in range(train_jax.Config.NUM_ENVS)]
        print("Data loaded for test.")
    except Exception as e:
        print(f"Failed to load data: {e}")
        return

    print("Compiling test function...")
    train_jit = jax.jit(train_jax.make_train_function(train_jax.Config, scenes))
    rng = jax.random.PRNGKey(0)
    
    print("Running test execution...")
    out = train_jit(rng)
    print("Test execution finished successfully!")

if __name__ == "__main__":
    test_run()
