import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Optional, Tuple, Dict

from .trecvit import PatchEmbed, TRecViTBlock
from .vit_block import ViTBlock
from .utils import RMSNorm


class TubeMasking:
    def __init__(self, mask_ratio: float = 0.90, tube_size: int = 2):
        self.mask_ratio = mask_ratio
        self.tube_size = tube_size

    def __call__(self, rng: jax.Array, batch_size: int, num_frames: int,
                 num_patches: int) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        num_mask = int(num_patches * self.mask_ratio)
        num_keep = num_patches - num_mask

        noise = jax.random.uniform(rng, (batch_size, num_patches))
        ids_shuffle = jnp.argsort(noise, axis=1)
        ids_restore = jnp.argsort(ids_shuffle, axis=1)

        ids_keep = ids_shuffle[:, :num_keep]

        mask = jnp.ones((batch_size, num_patches))
        mask = mask.at[jnp.arange(batch_size)[:, None], ids_keep].set(0)

        num_tubes = num_frames // self.tube_size
        tube_mask = jnp.repeat(mask[:, None, :], num_tubes, axis=1)
        full_mask = jnp.repeat(tube_mask, self.tube_size, axis=1)

        if full_mask.shape[1] < num_frames:
            extra = num_frames - full_mask.shape[1]
            full_mask = jnp.concatenate([full_mask, full_mask[:, -extra:, :]], axis=1)

        return full_mask, ids_keep, ids_restore


class MAEEncoder(nn.Module):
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
    use_temporal_lru: bool = False

    def setup(self):
        self.patch_embed = PatchEmbed(
            patch_size=self.patch_size,
            dim=self.dim
        )

        if self.use_temporal_lru:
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
                    name=f'block_{i}'
                )
                for i in range(self.num_layers)
            ]
        else:
            self.blocks = [
                ViTBlock(
                    dim=self.dim,
                    num_heads=self.num_heads,
                    mlp_ratio=self.mlp_ratio,
                    dropout_rate=self.dropout_rate,
                    name=f'block_{i}'
                )
                for i in range(self.num_layers)
            ]

        self.norm = RMSNorm(dim=self.dim)

    @nn.compact
    def __call__(self, video: jnp.ndarray, ids_keep: jnp.ndarray,
                 train: bool = True) -> jnp.ndarray:
        B, T, H, W, C = video.shape
        num_patches = (H // self.patch_size) * (W // self.patch_size)

        x = self.patch_embed(video)

        pos_embed = self.param(
            'pos_embed',
            nn.initializers.normal(stddev=0.02),
            (1, 1, num_patches, self.dim)
        )
        x = x + pos_embed

        num_keep = ids_keep.shape[1]
        ids_keep_expanded = ids_keep[:, None, :, None]
        ids_keep_expanded = jnp.broadcast_to(
            ids_keep_expanded,
            (B, T, num_keep, self.dim)
        )

        x_visible = jnp.take_along_axis(x, ids_keep_expanded, axis=2)

        if self.use_temporal_lru:
            for block in self.blocks:
                x_visible = block(x_visible, train=train)
        else:
            B, T, N, D = x_visible.shape
            x_flat = x_visible.reshape(B * T, N, D)
            for block in self.blocks:
                x_flat = block(x_flat, train=train)
            x_visible = x_flat.reshape(B, T, N, D)

        x_visible = self.norm(x_visible)

        return x_visible


class MAEDecoder(nn.Module):
    encoder_dim: int = 768
    decoder_dim: int = 512
    decoder_depth: int = 4
    decoder_num_heads: int = 8
    patch_size: int = 16
    mlp_ratio: int = 4

    @nn.compact
    def __call__(self, x_visible: jnp.ndarray, ids_restore: jnp.ndarray,
                 num_patches: int, train: bool = True) -> jnp.ndarray:
        B, T, N_visible, D = x_visible.shape

        x_visible = x_visible.reshape(B * T, N_visible, D)

        x = nn.Dense(
            features=self.decoder_dim,
            kernel_init=nn.initializers.xavier_uniform(),
            name='decoder_embed'
        )(x_visible)

        mask_token = self.param(
            'mask_token',
            nn.initializers.normal(stddev=0.02),
            (1, 1, self.decoder_dim)
        )

        num_mask = num_patches - N_visible
        mask_tokens = jnp.broadcast_to(
            mask_token,
            (B * T, num_mask, self.decoder_dim)
        )

        x_full = jnp.concatenate([x, mask_tokens], axis=1)

        ids_restore_bt = jnp.broadcast_to(
            ids_restore[:, None, :],
            (B, T, num_patches)
        ).reshape(B * T, num_patches)

        x_full = jnp.take_along_axis(
            x_full,
            ids_restore_bt[:, :, None],
            axis=1
        )

        decoder_pos_embed = self.param(
            'decoder_pos_embed',
            nn.initializers.normal(stddev=0.02),
            (1, num_patches, self.decoder_dim)
        )
        x_full = x_full + decoder_pos_embed

        for i in range(self.decoder_depth):
            x_full = ViTBlock(
                dim=self.decoder_dim,
                num_heads=self.decoder_num_heads,
                mlp_ratio=self.mlp_ratio,
                name=f'decoder_block_{i}'
            )(x_full, train=train)

        x_full = RMSNorm(dim=self.decoder_dim, name='decoder_norm')(x_full)

        patch_dim = self.patch_size * self.patch_size * 3
        pred = nn.Dense(
            features=patch_dim,
            kernel_init=nn.initializers.xavier_uniform(),
            name='decoder_pred'
        )(x_full)

        pred = pred.reshape(B, T, num_patches, patch_dim)

        return pred


class TRecViTMAE(nn.Module):
    num_layers: int = 12
    dim: int = 768
    num_heads: int = 12
    patch_size: int = 16
    mlp_ratio: int = 4
    mask_ratio: float = 0.90
    tube_size: int = 2
    decoder_dim: int = 512
    decoder_depth: int = 4
    decoder_num_heads: int = 8
    conv_kernel_size: int = 4
    lambda_min: float = 0.6
    lambda_max: float = 0.999
    C: float = 8.0
    dropout_rate: float = 0.0
    norm_pix_loss: bool = True
    use_temporal_lru: bool = False

    def setup(self):
        self.encoder = MAEEncoder(
            num_layers=self.num_layers,
            dim=self.dim,
            num_heads=self.num_heads,
            patch_size=self.patch_size,
            mlp_ratio=self.mlp_ratio,
            conv_kernel_size=self.conv_kernel_size,
            lambda_min=self.lambda_min,
            lambda_max=self.lambda_max,
            C=self.C,
            dropout_rate=self.dropout_rate,
            use_temporal_lru=self.use_temporal_lru
        )

        self.decoder = MAEDecoder(
            encoder_dim=self.dim,
            decoder_dim=self.decoder_dim,
            decoder_depth=self.decoder_depth,
            decoder_num_heads=self.decoder_num_heads,
            patch_size=self.patch_size,
            mlp_ratio=self.mlp_ratio
        )

        self.tube_masking = TubeMasking(
            mask_ratio=self.mask_ratio,
            tube_size=self.tube_size
        )

    def patchify(self, video: jnp.ndarray) -> jnp.ndarray:
        B, T, H, W, C = video.shape
        P = self.patch_size
        num_patches_h = H // P
        num_patches_w = W // P

        x = video.reshape(B, T, num_patches_h, P, num_patches_w, P, C)
        x = jnp.transpose(x, (0, 1, 2, 4, 3, 5, 6))
        x = x.reshape(B, T, num_patches_h * num_patches_w, P * P * C)

        return x

    def __call__(self, video: jnp.ndarray, rng: jax.Array,
                 train: bool = True) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        B, T, H, W, C = video.shape
        num_patches = (H // self.patch_size) * (W // self.patch_size)

        mask, ids_keep, ids_restore = self.tube_masking(rng, B, T, num_patches)

        target = self.patchify(video)

        if self.norm_pix_loss:
            mean = jnp.mean(target, axis=-1, keepdims=True)
            var = jnp.var(target, axis=-1, keepdims=True)
            target = (target - mean) / jnp.sqrt(var + 1e-6)

        latent = self.encoder(video, ids_keep, train=train)

        pred = self.decoder(latent, ids_restore, num_patches, train=train)

        loss = (pred - target) ** 2
        loss = jnp.mean(loss, axis=-1)

        mask_spatial = mask[:, 0, :]
        mask_expanded = jnp.broadcast_to(
            mask_spatial[:, None, :],
            (B, T, num_patches)
        )

        loss = (loss * mask_expanded).sum() / (mask_expanded.sum() + 1e-8)

        return loss, pred, mask

    def encode(self, video: jnp.ndarray, train: bool = False) -> jnp.ndarray:
        B, T, H, W, C = video.shape
        num_patches = (H // self.patch_size) * (W // self.patch_size)
        ids_keep = jnp.broadcast_to(
            jnp.arange(num_patches)[None, :],
            (B, num_patches)
        )
        return self.encoder(video, ids_keep, train=train)


class TRecViTMAEForPretraining(nn.Module):
    num_layers: int = 12
    dim: int = 768
    num_heads: int = 12
    patch_size: int = 16
    mlp_ratio: int = 4
    mask_ratio: float = 0.90
    tube_size: int = 2
    decoder_dim: int = 512
    decoder_depth: int = 4
    decoder_num_heads: int = 8
    norm_pix_loss: bool = True
    use_temporal_lru: bool = False

    @nn.compact
    def __call__(self, video: jnp.ndarray, rng: jax.Array,
                 train: bool = True) -> Dict:
        mae = TRecViTMAE(
            num_layers=self.num_layers,
            dim=self.dim,
            num_heads=self.num_heads,
            patch_size=self.patch_size,
            mlp_ratio=self.mlp_ratio,
            mask_ratio=self.mask_ratio,
            tube_size=self.tube_size,
            decoder_dim=self.decoder_dim,
            decoder_depth=self.decoder_depth,
            decoder_num_heads=self.decoder_num_heads,
            norm_pix_loss=self.norm_pix_loss,
            use_temporal_lru=self.use_temporal_lru
        )

        loss, pred, mask = mae(video, rng, train=train)

        return {
            'loss': loss,
            'pred': pred,
            'mask': mask
        }
