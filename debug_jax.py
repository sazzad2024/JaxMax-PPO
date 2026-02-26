import jax
import jax.numpy as jnp
import chex
from waymax import datatypes
from waymax import dynamics
from waymax.config import DatasetConfig

# Mock classes/data
def run_debug():
    print("Initializing Mock Data...")
    num_objects = 32
    num_timesteps = 91
    
    # Create valid trajectory
    # We construct it manually or better yet, if we can import one.
    # But manual construction is fine for shape mismatch test.
    traj = datatypes.Trajectory(
        x=jnp.zeros((num_objects, num_timesteps)),
        y=jnp.zeros((num_objects, num_timesteps)),
        z=jnp.zeros((num_objects, num_timesteps)),
        vel_x=jnp.zeros((num_objects, num_timesteps)),
        vel_y=jnp.zeros((num_objects, num_timesteps)),
        yaw=jnp.zeros((num_objects, num_timesteps)),
        valid=jnp.ones((num_objects, num_timesteps), dtype=jnp.bool_),
        length=jnp.ones((num_objects, num_timesteps)),
        width=jnp.ones((num_objects, num_timesteps)),
        height=jnp.ones((num_objects, num_timesteps)),
        timestamp_micros=jnp.arange(num_timesteps), # 1D array - Critical for reproduction
        # object_id usually (num_objects,)
        object_id=jnp.arange(num_objects)
    )

    # Let's use a simpler approach: Instantiate the REAL dynamics model
    model = dynamics.InvertibleBicycleModel()
    
    # Mock Action
    action = datatypes.Action(
        data=jnp.zeros((num_objects, 2)),
        valid=jnp.ones((num_objects, 1), dtype=jnp.bool_)
    )

    timestep = 5
    timestep_scalar = jnp.int32(timestep)
    timestep_bcast = jnp.full((num_objects,), timestep, dtype=jnp.int32)
    
    is_controlled = jnp.ones((num_objects,), dtype=jnp.bool_)

    print("--- Test 1: Scalar Timestep (Expected Passing) ---")
    try:
        model.forward(action, traj, traj, is_controlled, timestep_scalar)
        print("Test 1 Passed!")
    except Exception as e:
        print(f"Test 1 Failed: {e}")

    print("\n--- Test 2: Broadcasted Timestep (Expected Failing with ValueError) ---")
    try:
        model.forward(action, traj, traj, is_controlled, timestep_bcast)
        print("Test 2 Passed (Unexpectedly)!")
    except Exception as e:
        print(f"Test 2 Failed as expected: {e}")

if __name__ == "__main__":
    run_debug()
