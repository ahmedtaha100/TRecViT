import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Optional, Tuple
import math

from .utils import RMSNorm, lecun_normal_init
from .scan_utils import parallel_scan


class GatedLRU(nn.Module):
    dim: int
    lambda_min: float = 0.6
    lambda_max: float = 0.999
    C: float = 8.0

    def setup(self):
        self.W_x = self.param(
            'W_x',
            nn.initializers.lecun_normal(),
            (self.dim, self.dim)
        )
        self.b_x = self.param('b_x', nn.initializers.zeros, (self.dim,))

        self.W_r = self.param(
            'W_r',
            nn.initializers.lecun_normal(),
            (self.dim, self.dim)
        )
        self.b_r = self.param('b_r', nn.initializers.zeros, (self.dim,))

        self.lambda_param = self.param(
            'lambda_param',
            self._init_lambda,
            (self.dim,)
        )

    def _init_lambda(self, key, shape, dtype=jnp.float32):
        u = jax.random.uniform(key, shape, minval=self.lambda_min, maxval=self.lambda_max)
        softplus_target = -jnp.log(u)
        lambda_init = jnp.log(jnp.maximum(jnp.expm1(softplus_target), 1e-8))
        return lambda_init.astype(dtype)

    def __call__(self, x: jnp.ndarray, train: bool = True) -> jnp.ndarray:
        B, T, D = x.shape

        i_t = jax.nn.sigmoid(jnp.einsum('btd,de->bte', x, self.W_x) + self.b_x)
        r_t = jax.nn.sigmoid(jnp.einsum('btd,de->bte', x, self.W_r) + self.b_r)

        softplus_lambda = jax.nn.softplus(self.lambda_param)
        log_lambda_t = -self.C * softplus_lambda[None, None, :] * r_t
        lambda_t = jnp.exp(log_lambda_t)

        lambda_t_sq = lambda_t ** 2
        sqrt_term = jnp.sqrt(jnp.maximum(1.0 - lambda_t_sq, 1e-8))
        gated_input = sqrt_term * (i_t * x)

        h = parallel_scan(lambda_t, gated_input)

        return h

    def step(self, x_t: jnp.ndarray, h_prev: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        i_t = jax.nn.sigmoid(jnp.einsum('bd,de->be', x_t, self.W_x) + self.b_x)
        r_t = jax.nn.sigmoid(jnp.einsum('bd,de->be', x_t, self.W_r) + self.b_r)

        softplus_lambda = jax.nn.softplus(self.lambda_param)
        log_lambda_t = -self.C * softplus_lambda[None, :] * r_t
        lambda_t = jnp.exp(log_lambda_t)

        lambda_t_sq = lambda_t ** 2
        sqrt_term = jnp.sqrt(jnp.maximum(1.0 - lambda_t_sq, 1e-8))
        gated_input = sqrt_term * (i_t * x_t)

        h_t = lambda_t * h_prev + gated_input

        return h_t, h_t


class GatedLRUBlock(nn.Module):
    dim: int
    conv_kernel_size: int = 4
    lambda_min: float = 0.6
    lambda_max: float = 0.999
    C: float = 8.0

    def setup(self):
        self.norm = RMSNorm(dim=self.dim)
        self.gate_proj = nn.Dense(
            features=self.dim,
            kernel_init=nn.initializers.lecun_normal(),
            name='gate_proj'
        )
        self.lru_proj = nn.Dense(
            features=self.dim,
            kernel_init=nn.initializers.lecun_normal(),
            name='lru_proj'
        )
        self.temporal_conv = nn.Conv(
            features=self.dim,
            kernel_size=(self.conv_kernel_size,),
            feature_group_count=self.dim,
            padding='VALID',
            kernel_init=nn.initializers.lecun_normal(),
            name='temporal_conv'
        )
        self.lru = GatedLRU(
            dim=self.dim,
            lambda_min=self.lambda_min,
            lambda_max=self.lambda_max,
            C=self.C
        )
        self.out_proj = nn.Dense(
            features=self.dim,
            kernel_init=nn.initializers.lecun_normal(),
            name='out_proj'
        )

    def __call__(self, x: jnp.ndarray, train: bool = True) -> jnp.ndarray:
        residual = x

        x_norm = self.norm(x)

        gate = self.gate_proj(x_norm)
        gate = nn.gelu(gate)

        lru_input = self.lru_proj(x_norm)

        pad_size = self.conv_kernel_size - 1
        lru_input_padded = jnp.pad(
            lru_input,
            ((0, 0), (pad_size, 0), (0, 0)),
            mode='constant',
            constant_values=0
        )

        lru_input = self.temporal_conv(lru_input_padded)

        lru_output = self.lru(lru_input, train=train)

        combined = gate * lru_output

        output = self.out_proj(combined)

        return output + residual

    def init_state(self, batch_size: int) -> dict:
        return {
            'h': jnp.zeros((batch_size, self.dim)),
            'conv_buffer': jnp.zeros((batch_size, self.conv_kernel_size - 1, self.dim))
        }

    def step(self, x_t: jnp.ndarray, state: dict) -> Tuple[jnp.ndarray, dict]:
        residual = x_t

        x_norm = self.norm(x_t)

        gate = self.gate_proj(x_norm)
        gate = nn.gelu(gate)

        lru_input = self.lru_proj(x_norm)

        conv_input = jnp.concatenate([state['conv_buffer'], lru_input[:, None, :]], axis=1)
        new_conv_buffer = conv_input[:, 1:, :]

        conv_out = self.temporal_conv(conv_input)
        conv_out = conv_out[:, 0, :]

        h_new, _ = self.lru.step(conv_out, state['h'])

        combined = gate * h_new
        output = self.out_proj(combined)

        new_state = {
            'h': h_new,
            'conv_buffer': new_conv_buffer
        }

        return output + residual, new_state
