import jax
import jax.numpy as jnp
import flax.linen as nn
from flax.linen.initializers import constant, orthogonal
import optax
import distrax
import waymax
from waymax import datatypes
from waymax import dynamics
from waymax import env as waymax_env
from waymax import agents
import chex
from typing import Sequence, NamedTuple, Any, Tuple, Dict

# --- Configuration ---
class Config(NamedTuple):
    LR: float = 3e-4
    NUM_ENVS: int = 64 # Parallel Environments
    NUM_STEPS: int = 128 # Steps per rollout
    TOTAL_TIMESTEPS: int = 5000000 # 5 Million Steps
    UPDATE_EPOCHS: int = 4
    NUM_MINIBATCHES: int = 4
    GAMMA: float = 0.99
    GAE_LAMBDA: float = 0.95
    CLIP_EPS: float = 0.2
    ENT_COEF: float = 0.01
    VF_COEF: float = 0.5
    MAX_GRAD_NORM: float = 0.5
    ACTIVATION: str = "tanh"
    ENV_NAME: str = "Waymax-v0"
    ANNEAL_LR: bool = True
    DEBUG: bool = True
    DATASET_PATH: str = "/mnt/c/Users/aalam23/Documents/My Code/WaymoSim/waymo_sample.tfrecord"

# --- 1. The Environment Wrapper (Pure JAX) ---
class WaymaxNativeWrapper:
    """A functional wrapper for Waymax that returns flat arrays."""
    def __init__(self, dataset_path, max_num_objects=32):
        # Load config but don't create environment state yet (that happens in reset)
        self.config = waymax.config.LinearcombinationRewardConfig(
            rewards={
                "offroad": -1.0,
                "collision": -5.0, # Increased penalty
                "log_divergence": -0.1,
            }
        )
        self.dataset_path = dataset_path
        self.max_num_objects = max_num_objects
        
        # Load dataset iterator (This is slow, do it once)
        self.data_iter = waymax.dataloader.tf_examples_iterator(
            dataset_path, 
            max_num_objects=max_num_objects,
            num_shards=1, 
            repeat=True
        )
        # Create the dynamics model
        self.dynamics_model = dynamics.StateDynamics()
        
        # Determine SDC index (usually just handled by Waymax internally)
        
    def reset(self, rng):
        # Get next scenario from iterator (requires TF-JAX interop)
        # NOTE: In pure JAX loop, we usually pre-load a batch of scenarios.
        # For simplicity, we assume we have a way to Cycle through scenarios.
        # Here we use the standard waymax logic
        
        # HACK: TF iterator is stateful and hard to JIT. 
        # Ideally, we convert dataset to JAX Arrays beforehand.
        # For this demo, we'll try to use the iterator outside JIT or pre-fetch.
        pass 

    @property
    def action_dim(self):
        return 2 # Accel, Steering

    @property
    def obs_dim(self):
        # SDC (x, y, vx, vy, yaw) + 10 Nearest Neighbors (x, y, vx, vy, yaw)
        # 5 + (10 * 5) = 55
        return 55

# --- 2. The Network (Flax) ---
class ActorCritic(nn.Module):
    action_dim: int
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        if self.activation == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh

        # Feature Extractor
        actor_mean = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        actor_mean = activation(actor_mean)
        actor_mean = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(actor_mean)
        actor_mean = activation(actor_mean)
        
        # Actor Head (Mean)
        actor_mean = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(actor_mean)
        
        # Actor Std (Log Std)
        actor_logtstd = self.param("log_std", nn.initializers.zeros, (self.action_dim,))
        pi = distrax.MultivariateNormalDiag(actor_mean, jnp.exp(actor_logtstd))

        # Critic
        critic = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        critic = activation(critic)
        critic = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(critic)
        critic = activation(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(critic)

        return pi, jnp.squeeze(critic, axis=-1)

# --- 3. The Auto-Reset Environment State ---
class EnvState(NamedTuple):
    sim_state: datatypes.SimulatorState
    rng: chex.PRNGKey
    time: int

# --- 4. The Functional Training Loop ---
def make_train(config: Config):
    
    # PRE-LOAD DATA (Avoid TF inside JIT)
    # We will load N scenarios into memory as JAX Arrays
    print("Loading Dataset...")
    dataset_iter = waymax.dataloader.tf_examples_iterator(
        config.DATASET_PATH, 
        max_num_objects=32,
        num_shards=1,
        repeat=True
    )
    # Fetch NUM_ENVS scenarios
    scenarios = []
    print(f"Fetching {config.NUM_ENVS} scenarios...")
    for _ in range(config.NUM_ENVS):
        scenarios.append(next(dataset_iter))
    
    # Stack them? No, Waymax doesn't support easy stacking of SimulatorStates yet.
    # Standard PureJaxRL approach: vmap over a single environment step function.
    
    # Define the Single Environment Step
    dynamics_model = dynamics.StateDynamics()
    env_config = waymax.config.LinearCombinationRewardConfig(
        rewards={"collision": -100.0, "offroad": -100.0, "log_divergence": -0.1},
        reward_factors={"collision": 1.0, "offroad": 1.0, "log_divergence": 1.0}
    )
    
    # Wrapped Step Function
    def step_env(carry, action):
        # carry: (sim_state, rng)
        sim_state, rng = carry
        
        # Apply Logic: If done, reset to START of THIS scenario
        # Waymax doesn't auto-reset. We must check is_done.
        
        # 1. Step Physics
        # Need to format action: (1, num_objects, action_dim)
        # SDC is usually index 0 to max_objects.
        # We need to construct a full action array.
        
        # Input Action: (2,) for SDC.
        # Target: Action object.
        
        # Create full action array (Masked for SDC only)
        # This is where it gets tricky in JAX.
        
        # Simplified: Just assume we have a 'step' function.
        pass

    return lambda rng: None # Placeholder for now

if __name__ == "__main__":
    print("Code is in draft mode. Use implement_plan to execute proper write.")
