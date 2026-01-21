import ml_collections


def get_config():
    config = ml_collections.ConfigDict()

    config.model = ml_collections.ConfigDict()
    config.model.num_layers = 12
    config.model.dim = 768
    config.model.num_heads = 12
    config.model.patch_size = 16
    config.model.mlp_ratio = 4

    config.model.conv_kernel_size = 4
    config.model.lambda_min = 0.6
    config.model.lambda_max = 0.999
    config.model.C = 8.0

    config.model.dropout_rate = 0.0

    config.training = ml_collections.ConfigDict()
    config.training.batch_size = 8
    config.training.num_epochs = 100
    config.training.learning_rate = 1e-4
    config.training.weight_decay = 0.05
    config.training.warmup_epochs = 5
    config.training.label_smoothing = 0.1

    config.data = ml_collections.ConfigDict()
    config.data.image_size = 224
    config.data.num_frames = 16
    config.data.frame_rate = 4

    config.mae = ml_collections.ConfigDict()
    config.mae.mask_ratio = 0.90
    config.mae.tube_size = 2
    config.mae.decoder_dim = 512
    config.mae.decoder_depth = 4
    config.mae.decoder_num_heads = 8
    config.mae.norm_pix_loss = True
    config.mae.use_temporal_lru = False

    config.seed = 42

    return config


def get_config_small():
    config = get_config()

    config.model.num_layers = 12
    config.model.dim = 384
    config.model.num_heads = 6

    return config


def get_config_large():
    config = get_config()

    config.model.num_layers = 24
    config.model.dim = 1024
    config.model.num_heads = 16

    return config
