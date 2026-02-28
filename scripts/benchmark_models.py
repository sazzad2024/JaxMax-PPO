import time
import jax
import jax.numpy as jnp
import flax.linen as nn
from flax.linen.initializers import constant, orthogonal
import optax
import distrax

# --- 1. MLP NETWORK ---
class MLPActorCritic(nn.Module):
    action_dim: int

    @nn.compact
    def __call__(self, x):
        # x shape: (Batch, Agents, 7) -> Flatten to (Batch, Agents * 7)
        batch_size = x.shape[0]
        x_flat = x.reshape((batch_size, -1))
        
        # Shared torso
        h = nn.Dense(256, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(x_flat)
        h = nn.tanh(h)
        h = nn.Dense(256, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(h)
        h = nn.tanh(h)
        
        # Actor
        actor_mean = nn.Dense(256, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(h)
        actor_mean = nn.tanh(actor_mean)
        actor_mean = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(actor_mean)
        actor_logtstd = self.param("log_std", nn.initializers.zeros, (self.action_dim,))
        pi = distrax.MultivariateNormalDiag(actor_mean, jnp.exp(actor_logtstd))
        
        # Critic
        critic = nn.Dense(256, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(h)
        critic = nn.tanh(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(critic)
        
        return pi, jnp.squeeze(critic, axis=-1)

# --- 2. TRANSFORMER NETWORK ---
class TransformerActorCritic(nn.Module):
    action_dim: int

    @nn.compact
    def __call__(self, x):
        is_sdc = x[..., 5:6] 
        
        # Embedding
        h = nn.Dense(64, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(x)
        h = nn.relu(h)
        h = nn.Dense(64, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(h)
        h = nn.relu(h) 

        # Transformer blocks
        attn1 = nn.SelfAttention(num_heads=4, qkv_features=64)(h)
        h = h + attn1 
        h = nn.LayerNorm()(h)
        
        attn2 = nn.SelfAttention(num_heads=4, qkv_features=64)(h)
        h = h + attn2 
        h = nn.LayerNorm()(h) 

        # Readout
        sdc_embedding = jnp.sum(h * is_sdc, axis=-2) 
        
        # Actor
        actor_mean = nn.Dense(64, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(sdc_embedding)
        actor_mean = nn.tanh(actor_mean)
        actor_mean = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(actor_mean)
        actor_logtstd = self.param("log_std", nn.initializers.zeros, (self.action_dim,))
        pi = distrax.MultivariateNormalDiag(actor_mean, jnp.exp(actor_logtstd))

        # Critic
        critic = nn.Dense(64, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(sdc_embedding)
        critic = nn.tanh(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(critic)

        return pi, jnp.squeeze(critic, axis=-1)

def run_benchmark():
    print("--- NEURAL NETWORK ARCHITECTURE BENCHMARK ---", flush=True)
    rng = jax.random.PRNGKey(42)
    
    # Simulate a batch of observations (64 Parallel Environments, 32 Agents, 7 Features)
    BATCH_SIZE = 64
    AGENTS = 32
    FEATURES = 7
    dummy_obs = jax.random.normal(rng, (BATCH_SIZE, AGENTS, FEATURES))
    
    # Initialize Networks
    rng, rng_mlp, rng_tf = jax.random.split(rng, 3)
    mlp_net = MLPActorCritic(action_dim=2)
    tf_net = TransformerActorCritic(action_dim=2)
    
    mlp_params = mlp_net.init(rng_mlp, dummy_obs)
    tf_params = tf_net.init(rng_tf, dummy_obs)
    
    # Create JIT-compiled vmapped steps to simulate 10,000 forward passes
    ITERATIONS = 10000

    @jax.jit
    def run_mlp_bulk(params, obs):
        def _step(_, __):
            pi, val = mlp_net.apply(params, obs)
            return None, val
        _, vals = jax.lax.scan(_step, None, None, length=ITERATIONS)
        return vals

    @jax.jit
    def run_tf_bulk(params, obs):
        def _step(_, __):
            pi, val = tf_net.apply(params, obs)
            return None, val
        _, vals = jax.lax.scan(_step, None, None, length=ITERATIONS)
        return vals

    # Warmup
    print("\nCompiling MLP...", flush=True)
    _ = run_mlp_bulk(mlp_params, dummy_obs)
    jax.block_until_ready(_)
    
    print("Compiling Transformer...", flush=True)
    _ = run_tf_bulk(tf_params, dummy_obs)
    jax.block_until_ready(_)
    
    # Benchmarking
    print(f"\nRunning {ITERATIONS} bulk inferences...", flush=True)
    
    start_mlp = time.time()
    res_mlp = run_mlp_bulk(mlp_params, dummy_obs)
    jax.block_until_ready(res_mlp)
    dur_mlp = time.time() - start_mlp
    
    start_tf = time.time()
    res_tf = run_tf_bulk(tf_params, dummy_obs)
    jax.block_until_ready(res_tf)
    dur_tf = time.time() - start_tf
    
    # Results
    inf_per_sec_mlp = (ITERATIONS * BATCH_SIZE) / dur_mlp
    inf_per_sec_tf = (ITERATIONS * BATCH_SIZE) / dur_tf
    
    print("\n--- RESULTS ---")
    print(f"Classic Flattened MLP:  {inf_per_sec_mlp:,.0f} Inferences/Sec ({dur_mlp:.4f}s)")
    print(f"Wayformer Transformer:  {inf_per_sec_tf:,.0f} Inferences/Sec ({dur_tf:.4f}s)")
    
    if dur_tf < dur_mlp:
        diff = inf_per_sec_tf / inf_per_sec_mlp
        print(f"\nThe Transformer is actually {diff:.2f}x FASTER than the MLP in JAX!")
    else:
        diff = inf_per_sec_mlp / inf_per_sec_tf
        print(f"\nThe Transformer is only {dur_tf-dur_mlp:.4f}s slower. (MLP is {diff:.2f}x faster).")

if __name__ == "__main__":
    run_benchmark()
