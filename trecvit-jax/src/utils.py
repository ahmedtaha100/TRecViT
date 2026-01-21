import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Callable
import math


def lecun_normal_init(key, shape, dtype=jnp.float32):
    fan_in = shape[0] if len(shape) >= 1 else 1
    std = 1.0 / math.sqrt(fan_in)
    return jax.random.normal(key, shape, dtype) * std


class RMSNorm(nn.Module):
    dim: int
    eps: float = 1e-6

    @nn.compact
    def __call__(self, x):
        rms = jnp.sqrt(jnp.mean(x ** 2, axis=-1, keepdims=True) + self.eps)
        x_normed = x / rms
        scale = self.param('scale', nn.initializers.ones, (self.dim,))
        return x_normed * scale


def create_causal_mask(seq_len: int) -> jnp.ndarray:
    mask = jnp.tril(jnp.ones((seq_len, seq_len)))
    return mask[None, None, :, :]


def init_lambda_param(key, dim: int, lambda_min: float = 0.6, lambda_max: float = 0.999):
    u = jax.random.uniform(key, (dim,), minval=lambda_min, maxval=lambda_max)
    softplus_target = -jnp.log(u)
    lambda_init = jnp.log(jnp.maximum(jnp.expm1(softplus_target), 1e-8))
    return lambda_init
