import jax
import jax.numpy as jnp
import sys


def test_trecvit_basic():
    from src.trecvit import TRecViT

    print("Testing TRecViT basic forward pass...")

    model = TRecViT(num_layers=12, dim=768, num_heads=12, patch_size=16)
    video = jnp.zeros((2, 16, 224, 224, 3))
    key = jax.random.PRNGKey(0)

    params = model.init(key, video, train=True)
    output = model.apply(params, video, train=True)

    expected_shape = (2, 16, 196, 768)
    assert output.shape == expected_shape, f"Wrong shape: {output.shape}, expected: {expected_shape}"

    print(f"  Input shape: {video.shape}")
    print(f"  Output shape: {output.shape}")
    print("  PASS")

    return True


def test_patch_embedding():
    from src.trecvit import PatchEmbed

    print("Testing PatchEmbed...")

    patch_embed = PatchEmbed(patch_size=16, dim=768)
    video = jnp.zeros((2, 8, 224, 224, 3))
    key = jax.random.PRNGKey(0)

    params = patch_embed.init(key, video)
    output = patch_embed.apply(params, video)

    expected_shape = (2, 8, 196, 768)
    assert output.shape == expected_shape, f"Wrong shape: {output.shape}"

    print(f"  Input shape: {video.shape}")
    print(f"  Output shape: {output.shape}")
    print("  PASS")

    return True


def test_gated_lru():
    from src.lru import GatedLRU, GatedLRUBlock

    print("Testing GatedLRU...")

    lru = GatedLRU(dim=768)
    x = jnp.zeros((4, 16, 768))
    key = jax.random.PRNGKey(0)

    params = lru.init(key, x)
    output = lru.apply(params, x)

    assert output.shape == x.shape, f"Wrong shape: {output.shape}"
    print(f"  GatedLRU: Input {x.shape} -> Output {output.shape} PASS")

    lru_block = GatedLRUBlock(dim=768)
    params = lru_block.init(key, x)
    output = lru_block.apply(params, x)

    assert output.shape == x.shape, f"Wrong shape: {output.shape}"
    print(f"  GatedLRUBlock: Input {x.shape} -> Output {output.shape} PASS")

    return True


def test_vit_block():
    from src.vit_block import ViTBlock, MultiHeadAttention, MLP

    print("Testing ViTBlock...")

    mha = MultiHeadAttention(dim=768, num_heads=12)
    x = jnp.zeros((4, 196, 768))
    key = jax.random.PRNGKey(0)

    params = mha.init(key, x)
    output = mha.apply(params, x)

    assert output.shape == x.shape, f"Wrong shape: {output.shape}"
    print(f"  MultiHeadAttention: Input {x.shape} -> Output {output.shape} PASS")

    mlp = MLP(dim=768, mlp_ratio=4)
    params = mlp.init(key, x)
    output = mlp.apply(params, x)

    assert output.shape == x.shape, f"Wrong shape: {output.shape}"
    print(f"  MLP: Input {x.shape} -> Output {output.shape} PASS")

    vit_block = ViTBlock(dim=768, num_heads=12, mlp_ratio=4)
    params = vit_block.init(key, x)
    output = vit_block.apply(params, x)

    assert output.shape == x.shape, f"Wrong shape: {output.shape}"
    print(f"  ViTBlock: Input {x.shape} -> Output {output.shape} PASS")

    return True


def test_parallel_scan():
    from src.scan_utils import parallel_scan, sequential_scan

    print("Testing parallel scan...")

    key = jax.random.PRNGKey(0)
    B, T, D = 4, 16, 64

    lambdas = jax.random.uniform(key, (B, T, D), minval=0.5, maxval=0.99)
    inputs = jax.random.normal(key, (B, T, D))

    parallel_result = parallel_scan(lambdas, inputs)
    sequential_result = sequential_scan(lambdas, inputs)

    assert parallel_result.shape == (B, T, D), f"Wrong shape: {parallel_result.shape}"

    max_diff = jnp.max(jnp.abs(parallel_result - sequential_result))
    assert max_diff < 1e-5, f"Parallel and sequential results differ by {max_diff}"

    print(f"  Parallel scan matches sequential scan (max diff: {max_diff:.2e})")
    print("  PASS")

    return True


def test_trecvit_classification():
    from src.trecvit import TRecViTForClassification

    print("Testing TRecViTForClassification...")

    model = TRecViTForClassification(
        num_classes=400,
        num_layers=12,
        dim=768,
        num_heads=12,
        patch_size=16
    )

    video = jnp.zeros((2, 16, 224, 224, 3))
    key = jax.random.PRNGKey(0)

    params = model.init(key, video, train=True)
    logits = model.apply(params, video, train=True)

    expected_shape = (2, 400)
    assert logits.shape == expected_shape, f"Wrong shape: {logits.shape}"

    print(f"  Input shape: {video.shape}")
    print(f"  Output shape: {logits.shape}")
    print("  PASS")

    return True


def test_different_video_sizes():
    from src.trecvit import TRecViT

    print("Testing different video sizes...")

    model = TRecViT(num_layers=4, dim=256, num_heads=4, patch_size=16)
    key = jax.random.PRNGKey(0)

    test_cases = [
        (1, 8, 128, 128, 3),
        (2, 32, 224, 224, 3),
        (1, 4, 256, 256, 3),
    ]

    for shape in test_cases:
        video = jnp.zeros(shape)
        params = model.init(key, video, train=True)
        output = model.apply(params, video, train=True)

        B, T, H, W, _ = shape
        N = (H // 16) * (W // 16)
        expected = (B, T, N, 256)

        assert output.shape == expected, f"Wrong shape for input {shape}: {output.shape}"
        print(f"  Input {shape} -> Output {output.shape} PASS")

    return True


def test_parameter_count():
    from src.trecvit import TRecViT

    print("Testing parameter count...")

    model = TRecViT(num_layers=12, dim=768, num_heads=12, patch_size=16)
    video = jnp.zeros((1, 16, 224, 224, 3))
    key = jax.random.PRNGKey(0)

    params = model.init(key, video, train=True)

    def count_params(params):
        return sum(x.size for x in jax.tree_util.tree_leaves(params))

    total_params = count_params(params)
    print(f"  TRecViT-B total parameters: {total_params:,} ({total_params/1e6:.1f}M)")

    assert total_params > 50_000_000, "Parameter count seems too low"
    assert total_params < 200_000_000, "Parameter count seems too high"

    print("  PASS")

    return True


def test_streaming_inference():
    from src.trecvit import TRecViT
    from src.lru import GatedLRU, GatedLRUBlock

    print("Testing streaming inference...")

    lru = GatedLRU(dim=64)
    key = jax.random.PRNGKey(0)
    x = jax.random.normal(key, (2, 8, 64))
    params = lru.init(key, x)

    batch_out = lru.apply(params, x)

    h = jnp.zeros((2, 64))
    streaming_outs = []
    for t in range(8):
        x_t = x[:, t, :]
        h, _ = lru.apply(params, x_t, h, method=lru.step)
        streaming_outs.append(h)
    streaming_out = jnp.stack(streaming_outs, axis=1)

    lru_diff = jnp.max(jnp.abs(batch_out - streaming_out))
    assert lru_diff < 1e-4, f"LRU batch vs streaming diff too large: {lru_diff}"
    print(f"  GatedLRU batch vs streaming max diff: {lru_diff:.2e} PASS")

    lru_block = GatedLRUBlock(dim=256)
    x = jnp.zeros((4, 8, 256))
    params = lru_block.init(key, x)

    state = lru_block.apply(params, batch_size=4, method=lru_block.init_state)
    assert 'h' in state and 'conv_buffer' in state, "State should have h and conv_buffer"
    print(f"  LRU init_state: h {state['h'].shape}, conv_buffer {state['conv_buffer'].shape} PASS")

    x_t = jnp.zeros((4, 256))
    out, new_state = lru_block.apply(params, x_t, state, method=lru_block.step)
    assert out.shape == (4, 256), f"Wrong output shape: {out.shape}"
    print(f"  LRU step: input {x_t.shape} -> output {out.shape} PASS")

    model = TRecViT(num_layers=2, dim=256, num_heads=4, patch_size=16)
    video = jax.random.normal(key, (2, 4, 224, 224, 3))
    params = model.init(key, video, train=False)

    batch_output = model.apply(params, video, train=False)
    print(f"  Batch inference: video {video.shape} -> output {batch_output.shape}")

    state = model.apply(params, batch_size=2, image_size=224, method=model.init_streaming_state)
    assert 'block_states' in state, "State should have block_states"
    for block_state in state['block_states']:
        assert 'h' in block_state and 'conv_buffer' in block_state
    print(f"  Model init_streaming_state: {len(state['block_states'])} block states PASS")

    frame = video[:, 0, :, :, :]
    out, new_state = model.apply(params, frame, state, train=False, method=model.step)
    assert out.shape == (2, 196, 256), f"Wrong output shape: {out.shape}"
    print(f"  Model step: frame {frame.shape} -> output {out.shape} PASS")

    streaming_outputs = []
    current_state = state
    for t in range(4):
        frame = video[:, t, :, :, :]
        out, current_state = model.apply(params, frame, current_state, train=False, method=model.step)
        streaming_outputs.append(out)
    streaming_output = jnp.stack(streaming_outputs, axis=1)

    model_diff = jnp.max(jnp.abs(batch_output - streaming_output))
    print(f"  TRecViT batch vs streaming max diff: {model_diff:.2e}")
    assert model_diff < 1e-3, f"TRecViT batch vs streaming diff too large: {model_diff}"
    print(f"  Numerical equivalence check PASS")

    print("  PASS")

    return True


def test_mae_pretraining():
    from src.mae import TRecViTMAE, TubeMasking

    print("Testing MAE pretraining...")

    masking = TubeMasking(mask_ratio=0.90, tube_size=2)
    key = jax.random.PRNGKey(0)
    mask, ids_keep, ids_restore = masking(key, batch_size=2, num_frames=8, num_patches=196)

    assert mask.shape == (2, 8, 196), f"Wrong mask shape: {mask.shape}"
    assert ids_restore.shape == (2, 196), f"Wrong ids_restore shape: {ids_restore.shape}"
    num_mask = int(196 * 0.90)
    num_keep = 196 - num_mask
    assert ids_keep.shape == (2, num_keep), f"Wrong ids_keep shape: {ids_keep.shape}, expected (2, {num_keep})"
    print(f"  TubeMasking: mask {mask.shape}, ids_keep {ids_keep.shape}, ids_restore {ids_restore.shape} PASS")

    assert mask[:, 0, :].sum() == mask[:, 4, :].sum(), "Tube masking should be consistent across frames"
    print("  Tube masking consistency check PASS")

    mae = TRecViTMAE(
        num_layers=4,
        dim=256,
        num_heads=4,
        patch_size=16,
        decoder_dim=128,
        decoder_depth=2,
        decoder_num_heads=4,
        mask_ratio=0.90
    )

    video = jnp.zeros((2, 8, 224, 224, 3))
    params = mae.init(key, video, key, train=True)

    loss, pred, mask = mae.apply(params, video, key, train=True)

    assert loss.shape == (), f"Wrong loss shape: {loss.shape}"
    assert pred.shape == (2, 8, 196, 768), f"Wrong pred shape: {pred.shape}"
    print(f"  TRecViTMAE: loss {loss.shape}, pred {pred.shape} PASS")

    return True


def test_attention_readout():
    from src.trecvit import AttentionReadout, MooGReadout

    print("Testing attention readout...")

    readout = AttentionReadout(dim=256, num_heads=4, num_queries=1)
    key = jax.random.PRNGKey(0)
    x = jnp.zeros((2, 196, 256))

    params = readout.init(key, x)
    output = readout.apply(params, x)

    assert output.shape == (2, 1, 256), f"Wrong shape: {output.shape}"
    print(f"  AttentionReadout: {x.shape} -> {output.shape} PASS")

    moog = MooGReadout(dim=256, num_heads=4, num_points=64)
    features = jnp.zeros((2, 196, 256))
    query_state = moog.init_state(batch_size=2)

    params = moog.init(key, features, query_state)
    coords, new_state = moog.apply(params, features, query_state)

    assert coords.shape == (2, 64, 2), f"Wrong coords shape: {coords.shape}"
    assert new_state.shape == (2, 64, 256), f"Wrong state shape: {new_state.shape}"
    print(f"  MooGReadout: coords {coords.shape}, state {new_state.shape} PASS")

    return True


def run_all_tests():
    print("=" * 60)
    print("TRecViT JAX Implementation Tests")
    print("=" * 60)
    print()

    tests = [
        test_patch_embedding,
        test_gated_lru,
        test_vit_block,
        test_parallel_scan,
        test_trecvit_basic,
        test_trecvit_classification,
        test_different_video_sizes,
        test_parameter_count,
        test_streaming_inference,
        test_mae_pretraining,
        test_attention_readout,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"  FAILED: {e}")
            failed += 1
        print()

    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)

    if failed == 0:
        print("\n All tests passed!")
        return True
    else:
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
