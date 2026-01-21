import jax
import jax.numpy as jnp
from typing import Tuple


def binary_operator(a: Tuple[jnp.ndarray, jnp.ndarray],
                    b: Tuple[jnp.ndarray, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray]:
    lambda_a, h_a = a
    lambda_b, h_b = b
    lambda_combined = lambda_a * lambda_b
    h_combined = lambda_b * h_a + h_b
    return (lambda_combined, h_combined)


def parallel_scan(lambdas: jnp.ndarray, inputs: jnp.ndarray) -> jnp.ndarray:
    _, hidden_states = jax.lax.associative_scan(
        binary_operator,
        (lambdas, inputs),
        axis=1
    )
    return hidden_states


def sequential_scan(lambdas: jnp.ndarray, inputs: jnp.ndarray,
                    initial_state: jnp.ndarray = None) -> jnp.ndarray:
    B, T, D = lambdas.shape

    if initial_state is None:
        initial_state = jnp.zeros((B, D), dtype=lambdas.dtype)

    def scan_fn(h_prev, t):
        lambda_t = lambdas[:, t, :]
        input_t = inputs[:, t, :]
        h_t = lambda_t * h_prev + input_t
        return h_t, h_t

    _, hidden_states = jax.lax.scan(
        scan_fn,
        initial_state,
        jnp.arange(T)
    )
    hidden_states = jnp.transpose(hidden_states, (1, 0, 2))
    return hidden_states
