import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Optional, Tuple, Dict

from .lru import GatedLRUBlock
from .vit_block import ViTBlock
from .utils import RMSNorm


class PatchEmbed(nn.Module):
    patch_size: int = 16
    dim: int = 768

    def setup(self):
        self.patch_proj = nn.Dense(
            features=self.dim,
            kernel_init=nn.initializers.xavier_uniform(),
            name='patch_proj'
        )

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        B, T, H, W, C = x.shape
        P = self.patch_size

        assert H % P == 0 and W % P == 0, \
            f"Image dimensions ({H}, {W}) must be divisible by patch size ({P})"

        num_patches_h = H // P
        num_patches_w = W // P
        N = num_patches_h * num_patches_w

        x = x.reshape(B, T, num_patches_h, P, num_patches_w, P, C)
        x = jnp.transpose(x, (0, 1, 2, 4, 3, 5, 6))
        x = x.reshape(B, T, N, P * P * C)

        x = self.patch_proj(x)

        return x

    def embed_frame(self, x: jnp.ndarray) -> jnp.ndarray:
        B, H, W, C = x.shape
        P = self.patch_size

        assert H % P == 0 and W % P == 0, \
            f"Frame dimensions ({H}, {W}) must be divisible by patch size ({P})"

        num_patches_h = H // P
        num_patches_w = W // P
        N = num_patches_h * num_patches_w

        x = x.reshape(B, num_patches_h, P, num_patches_w, P, C)
        x = jnp.transpose(x, (0, 1, 3, 2, 4, 5))
        x = x.reshape(B, N, P * P * C)

        x = self.patch_proj(x)

        return x


class TRecViTBlock(nn.Module):
    dim: int
    num_heads: int
    mlp_ratio: int = 4
    conv_kernel_size: int = 4
    lambda_min: float = 0.6
    lambda_max: float = 0.999
    C: float = 8.0
    dropout_rate: float = 0.0
    use_layernorm: bool = False

    def setup(self):
        self.lru_block = GatedLRUBlock(
            dim=self.dim,
            conv_kernel_size=self.conv_kernel_size,
            lambda_min=self.lambda_min,
            lambda_max=self.lambda_max,
            C=self.C
        )
        self.vit_block = ViTBlock(
            dim=self.dim,
            num_heads=self.num_heads,
            mlp_ratio=self.mlp_ratio,
            dropout_rate=self.dropout_rate,
            use_layernorm=self.use_layernorm
        )

    def __call__(self, x: jnp.ndarray, train: bool = True) -> jnp.ndarray:
        B, T, N, D = x.shape

        x_temporal = x.transpose(0, 2, 1, 3)
        x_temporal = x_temporal.reshape(B * N, T, D)

        x_temporal = self.lru_block(x_temporal, train=train)

        x_temporal = x_temporal.reshape(B, N, T, D)
        x = x_temporal.transpose(0, 2, 1, 3)

        x_spatial = x.reshape(B * T, N, D)

        x_spatial = self.vit_block(x_spatial, train=train)

        x = x_spatial.reshape(B, T, N, D)

        return x

    def init_state(self, batch_size: int, num_patches: int) -> Dict:
        return {
            'h': jnp.zeros((batch_size, num_patches, self.dim)),
            'conv_buffer': jnp.zeros((batch_size, num_patches, self.lru_block.conv_kernel_size - 1, self.dim))
        }

    def step(self, x_t: jnp.ndarray, state: Dict, train: bool = False) -> Tuple[jnp.ndarray, Dict]:
        B, N, D = x_t.shape

        x_flat = x_t.reshape(B * N, D)
        h_flat = state['h'].reshape(B * N, D)
        conv_buffer_flat = state['conv_buffer'].reshape(B * N, self.lru_block.conv_kernel_size - 1, D)

        flat_state = {'h': h_flat, 'conv_buffer': conv_buffer_flat}

        lru_out, new_flat_state = self.lru_block.step(x_flat, flat_state)

        x_temporal = lru_out.reshape(B, N, D)
        new_h = new_flat_state['h'].reshape(B, N, D)
        new_conv_buffer = new_flat_state['conv_buffer'].reshape(B, N, self.lru_block.conv_kernel_size - 1, D)

        x_spatial = self.vit_block(x_temporal, train=train)

        new_state = {'h': new_h, 'conv_buffer': new_conv_buffer}

        return x_spatial, new_state


class TRecViT(nn.Module):
    num_layers: int = 12
    dim: int = 768
    num_heads: int = 12
    patch_size: int = 16
    mlp_ratio: int = 4
    conv_kernel_size: int = 4
    lambda_min: float = 0.6
    lambda_max: float = 0.999
    C: float = 8.0
    dropout_rate: float = 0.0
    use_layernorm: bool = False

    def setup(self):
        self.patch_embed = PatchEmbed(
            patch_size=self.patch_size,
            dim=self.dim
        )

        self.blocks = [
            TRecViTBlock(
                dim=self.dim,
                num_heads=self.num_heads,
                mlp_ratio=self.mlp_ratio,
                conv_kernel_size=self.conv_kernel_size,
                lambda_min=self.lambda_min,
                lambda_max=self.lambda_max,
                C=self.C,
                dropout_rate=self.dropout_rate,
                use_layernorm=self.use_layernorm,
                name=f'block_{i}'
            )
            for i in range(self.num_layers)
        ]

        self.final_norm = RMSNorm(dim=self.dim)

    @nn.compact
    def __call__(self, x: jnp.ndarray, train: bool = True) -> jnp.ndarray:
        B, T, H, W, C = x.shape

        x = self.patch_embed(x)
        _, _, N, D = x.shape

        pos_embed = self.param(
            'pos_embed',
            nn.initializers.normal(stddev=0.02),
            (1, 1, N, D)
        )
        x = x + pos_embed

        for block in self.blocks:
            x = block(x, train=train)

        x = self.final_norm(x)

        return x

    def init_streaming_state(self, batch_size: int, image_size: int) -> Dict:
        num_patches = (image_size // self.patch_size) ** 2
        return {
            'block_states': [
                block.init_state(batch_size, num_patches)
                for block in self.blocks
            ]
        }

    def step(self, frame: jnp.ndarray, state: Dict, train: bool = False) -> Tuple[jnp.ndarray, Dict]:
        B, H, W, C = frame.shape
        N = (H // self.patch_size) ** 2

        x = self.patch_embed.embed_frame(frame)

        pos_embed = self.get_variable('params', 'pos_embed')
        x = x + pos_embed[0, 0, :, :]

        new_block_states = []
        for i, block in enumerate(self.blocks):
            x, new_state = block.step(x, state['block_states'][i], train=train)
            new_block_states.append(new_state)

        x = self.final_norm(x)

        new_state = {'block_states': new_block_states}

        return x, new_state


class TRecViTForClassification(nn.Module):
    num_classes: int
    num_layers: int = 12
    dim: int = 768
    num_heads: int = 12
    patch_size: int = 16
    mlp_ratio: int = 4
    dropout_rate: float = 0.0
    use_layernorm: bool = False
    use_last_frame: bool = False

    @nn.compact
    def __call__(self, x: jnp.ndarray, train: bool = True) -> jnp.ndarray:
        features = TRecViT(
            num_layers=self.num_layers,
            dim=self.dim,
            num_heads=self.num_heads,
            patch_size=self.patch_size,
            mlp_ratio=self.mlp_ratio,
            dropout_rate=self.dropout_rate,
            use_layernorm=self.use_layernorm
        )(x, train=train)

        if self.use_last_frame:
            features = features[:, -1, :, :]
            features = jnp.mean(features, axis=1)
        else:
            features = jnp.mean(features, axis=(1, 2))

        logits = nn.Dense(
            features=self.num_classes,
            kernel_init=nn.initializers.zeros,
            name='classifier'
        )(features)

        return logits


class AttentionReadout(nn.Module):
    dim: int
    num_heads: int = 8
    num_queries: int = 1

    @nn.compact
    def __call__(self, x: jnp.ndarray, train: bool = True) -> jnp.ndarray:
        B, N, D = x.shape

        queries = self.param(
            'queries',
            nn.initializers.normal(stddev=0.02),
            (1, self.num_queries, D)
        )
        queries = jnp.broadcast_to(queries, (B, self.num_queries, D))

        head_dim = D // self.num_heads

        q = nn.Dense(D, name='q_proj')(queries)
        k = nn.Dense(D, name='k_proj')(x)
        v = nn.Dense(D, name='v_proj')(x)

        q = q.reshape(B, self.num_queries, self.num_heads, head_dim)
        k = k.reshape(B, N, self.num_heads, head_dim)
        v = v.reshape(B, N, self.num_heads, head_dim)

        q = jnp.transpose(q, (0, 2, 1, 3))
        k = jnp.transpose(k, (0, 2, 1, 3))
        v = jnp.transpose(v, (0, 2, 1, 3))

        scale = head_dim ** -0.5
        attn = jnp.einsum('bhqd,bhkd->bhqk', q, k) * scale
        attn = jax.nn.softmax(attn, axis=-1)

        out = jnp.einsum('bhqk,bhkd->bhqd', attn, v)
        out = jnp.transpose(out, (0, 2, 1, 3))
        out = out.reshape(B, self.num_queries, D)

        out = nn.Dense(D, name='out_proj')(out)

        return out


class MooGReadout(nn.Module):
    dim: int
    num_heads: int = 8
    num_points: int = 256

    def setup(self):
        self.cross_attn = AttentionReadout(
            dim=self.dim,
            num_heads=self.num_heads,
            num_queries=self.num_points
        )
        self.mlp = nn.Dense(self.dim * 2, name='mlp_fc1')
        self.out = nn.Dense(2, name='coord_out')

    def __call__(self, features: jnp.ndarray, query_state: jnp.ndarray,
                 train: bool = True) -> Tuple[jnp.ndarray, jnp.ndarray]:
        B, N, D = features.shape

        attn_out = self.cross_attn(features, train=train)

        combined = attn_out + query_state

        hidden = self.mlp(combined)
        hidden = nn.gelu(hidden)

        coords = self.out(hidden)

        new_state = combined

        return coords, new_state

    def init_state(self, batch_size: int) -> jnp.ndarray:
        return jnp.zeros((batch_size, self.num_points, self.dim))
