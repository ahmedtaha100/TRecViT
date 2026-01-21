import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Optional

from .utils import RMSNorm


class MultiHeadAttention(nn.Module):
    dim: int
    num_heads: int
    dropout_rate: float = 0.0

    @nn.compact
    def __call__(self, x: jnp.ndarray, train: bool = True) -> jnp.ndarray:
        B, N, D = x.shape
        head_dim = D // self.num_heads

        qkv = nn.Dense(
            features=3 * D,
            kernel_init=nn.initializers.xavier_uniform(),
            name='qkv_proj'
        )(x)

        qkv = qkv.reshape(B, N, 3, self.num_heads, head_dim)
        qkv = jnp.transpose(qkv, (2, 0, 3, 1, 4))
        q, k, v = qkv[0], qkv[1], qkv[2]

        scale = head_dim ** -0.5
        attn_weights = jnp.einsum('bhqd,bhkd->bhqk', q, k) * scale

        attn_weights = jax.nn.softmax(attn_weights, axis=-1)

        if train and self.dropout_rate > 0:
            attn_weights = nn.Dropout(rate=self.dropout_rate)(
                attn_weights, deterministic=not train
            )

        attn_output = jnp.einsum('bhqk,bhkd->bhqd', attn_weights, v)

        attn_output = jnp.transpose(attn_output, (0, 2, 1, 3))
        attn_output = attn_output.reshape(B, N, D)

        output = nn.Dense(
            features=D,
            kernel_init=nn.initializers.xavier_uniform(),
            name='out_proj'
        )(attn_output)

        return output


class MLP(nn.Module):
    dim: int
    mlp_ratio: int = 4
    dropout_rate: float = 0.0

    @nn.compact
    def __call__(self, x: jnp.ndarray, train: bool = True) -> jnp.ndarray:
        hidden_dim = self.dim * self.mlp_ratio

        x = nn.Dense(
            features=hidden_dim,
            kernel_init=nn.initializers.xavier_uniform(),
            name='fc1'
        )(x)

        x = nn.gelu(x)

        if train and self.dropout_rate > 0:
            x = nn.Dropout(rate=self.dropout_rate)(x, deterministic=not train)

        x = nn.Dense(
            features=self.dim,
            kernel_init=nn.initializers.xavier_uniform(),
            name='fc2'
        )(x)

        if train and self.dropout_rate > 0:
            x = nn.Dropout(rate=self.dropout_rate)(x, deterministic=not train)

        return x


class ViTBlock(nn.Module):
    dim: int
    num_heads: int
    mlp_ratio: int = 4
    dropout_rate: float = 0.0
    use_layernorm: bool = False

    @nn.compact
    def __call__(self, x: jnp.ndarray, train: bool = True) -> jnp.ndarray:
        if self.use_layernorm:
            norm1 = nn.LayerNorm(name='norm1')
            norm2 = nn.LayerNorm(name='norm2')
        else:
            norm1 = RMSNorm(dim=self.dim, name='norm1')
            norm2 = RMSNorm(dim=self.dim, name='norm2')

        residual = x
        x = norm1(x)
        x = MultiHeadAttention(
            dim=self.dim,
            num_heads=self.num_heads,
            dropout_rate=self.dropout_rate
        )(x, train=train)
        x = x + residual

        residual = x
        x = norm2(x)
        x = MLP(
            dim=self.dim,
            mlp_ratio=self.mlp_ratio,
            dropout_rate=self.dropout_rate
        )(x, train=train)
        x = x + residual

        return x


def load_pretrained_vit_weights(params, pretrained_params, num_layers=12, strict=False):
    from flax.core import freeze, unfreeze
    from flax.traverse_util import flatten_dict, unflatten_dict

    params_flat = flatten_dict(unfreeze(params))
    pretrained_flat = flatten_dict(unfreeze(pretrained_params))

    loaded_keys = []
    skipped_keys = []

    def try_match_key(pretrained_key, pretrained_value):
        if pretrained_key in params_flat:
            if params_flat[pretrained_key].shape == pretrained_value.shape:
                params_flat[pretrained_key] = pretrained_value
                return True
        return False

    def remap_block_key(pretrained_key):
        if len(pretrained_key) < 2:
            return None

        first = pretrained_key[0]

        for prefix in ['blocks_', 'encoder_block_', 'block_']:
            if first.startswith(prefix):
                try:
                    block_idx = int(first[len(prefix):])
                    if block_idx >= num_layers:
                        return None

                    rest = pretrained_key[1:]

                    target_key = (f'block_{block_idx}', 'vit_block') + rest
                    if target_key in params_flat:
                        return target_key

                    target_key = (f'block_{block_idx}',) + rest
                    if target_key in params_flat:
                        return target_key

                except ValueError:
                    pass

        if first == 'patch_embed' or first.startswith('patch_embed'):
            target_key = ('patch_embed', 'patch_proj') + pretrained_key[1:]
            if target_key in params_flat:
                return target_key
            if pretrained_key in params_flat:
                return pretrained_key

        if first == 'pos_embed':
            if pretrained_key in params_flat:
                return pretrained_key

        return None

    for pretrained_key, pretrained_value in pretrained_flat.items():
        matched = False

        if try_match_key(pretrained_key, pretrained_value):
            loaded_keys.append(pretrained_key)
            matched = True
        else:
            remapped = remap_block_key(pretrained_key)
            if remapped is not None and remapped in params_flat:
                if params_flat[remapped].shape == pretrained_value.shape:
                    params_flat[remapped] = pretrained_value
                    loaded_keys.append(pretrained_key)
                    matched = True

        if not matched:
            skipped_keys.append(pretrained_key)

    if strict and skipped_keys:
        raise ValueError(f"Could not load keys: {skipped_keys}")

    return freeze(unflatten_dict(params_flat))
