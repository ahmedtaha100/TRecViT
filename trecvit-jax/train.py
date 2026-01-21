import jax
import jax.numpy as jnp
import optax
from flax.training import train_state
from functools import partial
import argparse
import os

from src.trecvit import TRecViT, TRecViTForClassification
from src.mae import TRecViTMAE, TRecViTMAEForPretraining
from src.vit_block import load_pretrained_vit_weights
from configs.trecvit_b import get_config


def cross_entropy_with_label_smoothing(logits, labels, num_classes, smoothing=0.1):
    confidence = 1.0 - smoothing
    smooth_labels = jnp.ones_like(logits) * (smoothing / num_classes)
    smooth_labels = smooth_labels.at[jnp.arange(labels.shape[0]), labels].set(confidence)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    loss = -jnp.sum(smooth_labels * log_probs, axis=-1)
    return loss.mean()


def create_train_state(rng, config, num_classes=400, pretrained_path=None):
    model = TRecViTForClassification(
        num_classes=num_classes,
        num_layers=config.model.num_layers,
        dim=config.model.dim,
        num_heads=config.model.num_heads,
        patch_size=config.model.patch_size,
        mlp_ratio=config.model.mlp_ratio,
        dropout_rate=config.model.dropout_rate,
        use_layernorm=config.model.get('use_layernorm', False),
    )

    dummy_video = jnp.zeros((
        1,
        config.data.num_frames,
        config.data.image_size,
        config.data.image_size,
        3
    ))

    params = model.init(rng, dummy_video, train=True)

    if pretrained_path is not None and os.path.exists(pretrained_path):
        import pickle
        with open(pretrained_path, 'rb') as f:
            pretrained_params = pickle.load(f)
        params = load_pretrained_vit_weights(
            params,
            pretrained_params,
            num_layers=config.model.num_layers,
            strict=False
        )
        print(f"Loaded pretrained weights from {pretrained_path}")

    warmup_steps = config.training.warmup_epochs * 1000
    total_steps = config.training.num_epochs * 1000

    lr_schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=config.training.learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
        end_value=1e-6,
    )

    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(
            learning_rate=lr_schedule,
            weight_decay=config.training.weight_decay,
        )
    )

    return train_state.TrainState.create(
        apply_fn=model.apply,
        params=params,
        tx=optimizer,
    )


def create_mae_train_state(rng, config):
    model = TRecViTMAEForPretraining(
        num_layers=config.model.num_layers,
        dim=config.model.dim,
        num_heads=config.model.num_heads,
        patch_size=config.model.patch_size,
        mlp_ratio=config.model.mlp_ratio,
        mask_ratio=config.mae.mask_ratio,
        tube_size=config.mae.tube_size,
        decoder_dim=config.mae.decoder_dim,
        decoder_depth=config.mae.decoder_depth,
        decoder_num_heads=config.mae.decoder_num_heads,
        norm_pix_loss=config.mae.norm_pix_loss,
        use_temporal_lru=config.mae.use_temporal_lru,
    )

    dummy_video = jnp.zeros((
        1,
        config.data.num_frames,
        config.data.image_size,
        config.data.image_size,
        3
    ))
    dummy_rng = jax.random.PRNGKey(0)

    params = model.init(rng, dummy_video, dummy_rng, train=True)

    warmup_steps = config.training.warmup_epochs * 1000
    total_steps = config.training.num_epochs * 1000

    lr_schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=config.training.learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
        end_value=1e-6,
    )

    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(
            learning_rate=lr_schedule,
            weight_decay=config.training.weight_decay,
        )
    )

    return train_state.TrainState.create(
        apply_fn=model.apply,
        params=params,
        tx=optimizer,
    )


@partial(jax.jit, static_argnums=(4, 5))
def train_step(state, videos, labels, rng, num_classes, label_smoothing=0.1):
    def loss_fn(params):
        logits = state.apply_fn(params, videos, train=True, rngs={'dropout': rng})
        if label_smoothing > 0:
            loss = cross_entropy_with_label_smoothing(
                logits, labels, num_classes, label_smoothing
            )
        else:
            one_hot_labels = jax.nn.one_hot(labels, num_classes)
            loss = optax.softmax_cross_entropy(logits, one_hot_labels).mean()
        return loss, logits

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    (loss, logits), grads = grad_fn(state.params)

    state = state.apply_gradients(grads=grads)

    predictions = jnp.argmax(logits, axis=-1)
    accuracy = jnp.mean(predictions == labels)

    metrics = {
        'loss': loss,
        'accuracy': accuracy,
    }

    return state, metrics


@jax.jit
def mae_train_step(state, videos, rng):
    def loss_fn(params):
        output = state.apply_fn(params, videos, rng, train=True)
        return output['loss'], output

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    (loss, output), grads = grad_fn(state.params)

    state = state.apply_gradients(grads=grads)

    metrics = {
        'loss': loss,
    }

    return state, metrics


@partial(jax.jit, static_argnums=(3,))
def eval_step(state, videos, labels, num_classes):
    logits = state.apply_fn(state.params, videos, train=False)
    one_hot_labels = jax.nn.one_hot(labels, num_classes)
    loss = optax.softmax_cross_entropy(logits, one_hot_labels).mean()

    predictions = jnp.argmax(logits, axis=-1)
    accuracy = jnp.mean(predictions == labels)

    return {'loss': loss, 'accuracy': accuracy}


def train_epoch(state, train_data, config, num_classes, rng, label_smoothing=0.1):
    batch_metrics = []

    for batch in train_data:
        videos, labels = batch['video'], batch['label']
        rng, step_rng = jax.random.split(rng)
        state, metrics = train_step(state, videos, labels, step_rng, num_classes, label_smoothing)
        batch_metrics.append(metrics)

    epoch_metrics = {
        k: jnp.mean(jnp.array([m[k] for m in batch_metrics]))
        for k in batch_metrics[0].keys()
    }

    return state, epoch_metrics, rng


def mae_train_epoch(state, train_data, rng):
    batch_metrics = []

    for batch in train_data:
        videos = batch['video']
        rng, step_rng = jax.random.split(rng)
        state, metrics = mae_train_step(state, videos, step_rng)
        batch_metrics.append(metrics)

    epoch_metrics = {
        k: jnp.mean(jnp.array([m[k] for m in batch_metrics]))
        for k in batch_metrics[0].keys()
    }

    return state, epoch_metrics, rng


def evaluate(state, eval_data, num_classes):
    batch_metrics = []

    for batch in eval_data:
        videos, labels = batch['video'], batch['label']
        metrics = eval_step(state, videos, labels, num_classes)
        batch_metrics.append(metrics)

    eval_metrics = {
        k: jnp.mean(jnp.array([m[k] for m in batch_metrics]))
        for k in batch_metrics[0].keys()
    }

    return eval_metrics


def create_dummy_data(config, num_samples=100, num_classes=400):
    rng = jax.random.PRNGKey(0)

    def generate_batch(rng, batch_size):
        video_rng, label_rng = jax.random.split(rng)
        videos = jax.random.uniform(
            video_rng,
            (batch_size, config.data.num_frames, config.data.image_size,
             config.data.image_size, 3)
        )
        labels = jax.random.randint(
            label_rng,
            (batch_size,),
            0,
            num_classes
        )
        return {'video': videos, 'label': labels}

    batches = []
    for i in range(num_samples // config.training.batch_size):
        rng, batch_rng = jax.random.split(rng)
        batches.append(generate_batch(batch_rng, config.training.batch_size))

    return batches


def main(args):
    print("TRecViT Training Script")
    print("=" * 50)

    config = get_config()

    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.num_epochs:
        config.training.num_epochs = args.num_epochs
    if args.learning_rate:
        config.training.learning_rate = args.learning_rate

    label_smoothing = args.label_smoothing if args.label_smoothing else config.training.label_smoothing

    if args.pretrain:
        print("MAE Pretraining Mode")
        print(f"Configuration:")
        print(f"  Model: TRecViT-B ({config.model.num_layers} layers, dim={config.model.dim})")
        print(f"  Mask ratio: {config.mae.mask_ratio}")
        print(f"  Tube size: {config.mae.tube_size}")
        print(f"  Decoder dim: {config.mae.decoder_dim}")
        print(f"  Norm pix loss: {config.mae.norm_pix_loss}")
        print(f"  Use temporal LRU: {config.mae.use_temporal_lru}")
        print(f"  Batch size: {config.training.batch_size}")
        print(f"  Learning rate: {config.training.learning_rate}")
        print(f"  Epochs: {config.training.num_epochs}")
        print()

        rng = jax.random.PRNGKey(config.seed)
        print("Initializing MAE model...")
        rng, init_rng = jax.random.split(rng)
        state = create_mae_train_state(init_rng, config)

        num_params = sum(x.size for x in jax.tree_util.tree_leaves(state.params))
        print(f"Model parameters: {num_params:,} ({num_params/1e6:.1f}M)")
        print()

        if args.dry_run:
            print("Dry run - testing MAE pretraining with dummy data...")
            train_data = create_dummy_data(config, num_samples=16, num_classes=400)

            state, train_metrics, rng = mae_train_epoch(state, train_data, rng)
            print(f"MAE Pretrain - Loss: {train_metrics['loss']:.4f}")
            print("\nDry run completed successfully!")
            return

    else:
        print(f"Classification Training Mode")
        print(f"Configuration:")
        print(f"  Model: TRecViT-B ({config.model.num_layers} layers, dim={config.model.dim})")
        print(f"  Batch size: {config.training.batch_size}")
        print(f"  Learning rate: {config.training.learning_rate}")
        print(f"  Label smoothing: {label_smoothing}")
        print(f"  Epochs: {config.training.num_epochs}")
        if args.pretrained_weights:
            print(f"  Pretrained weights: {args.pretrained_weights}")
        print()

        rng = jax.random.PRNGKey(config.seed)

        print("Initializing model...")
        rng, init_rng = jax.random.split(rng)
        num_classes = args.num_classes
        state = create_train_state(
            init_rng, config, num_classes,
            pretrained_path=args.pretrained_weights
        )

        num_params = sum(x.size for x in jax.tree_util.tree_leaves(state.params))
        print(f"Model parameters: {num_params:,} ({num_params/1e6:.1f}M)")
        print()

        if args.dry_run:
            print("Dry run - testing with dummy data...")
            train_data = create_dummy_data(config, num_samples=16, num_classes=num_classes)
            eval_data = create_dummy_data(config, num_samples=8, num_classes=num_classes)

            state, train_metrics, rng = train_epoch(
                state, train_data, config, num_classes, rng, label_smoothing
            )
            eval_metrics = evaluate(state, eval_data, num_classes)

            print(f"Train - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f}")
            print(f"Eval  - Loss: {eval_metrics['loss']:.4f}, Acc: {eval_metrics['accuracy']:.4f}")
            print("\nDry run completed successfully!")
            return

    print("Note: This script requires a dataset to be loaded.")
    print("For actual training, implement data loading for your dataset")
    print("(e.g., Kinetics-400, SSv2, etc.)")
    print()
    print("Example usage with dummy data:")
    print("  python train.py --dry-run                    # Classification")
    print("  python train.py --dry-run --pretrain         # MAE Pretraining")
    print("  python train.py --dry-run --pretrained-weights path/to/weights.pkl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TRecViT model")
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--num-epochs', type=int, default=None)
    parser.add_argument('--learning-rate', type=float, default=None)
    parser.add_argument('--label-smoothing', type=float, default=None)
    parser.add_argument('--num-classes', type=int, default=400)
    parser.add_argument('--pretrain', action='store_true', help='Run MAE pretraining')
    parser.add_argument('--pretrained-weights', type=str, default=None,
                        help='Path to pretrained ViT weights (pickle file)')
    parser.add_argument('--dry-run', action='store_true')

    args = parser.parse_args()
    main(args)
