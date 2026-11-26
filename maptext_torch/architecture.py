"""Fixed inference architecture of the published ViTAEv2-S MapText checkpoint.

These values are the shape of the network, read off the weight tensors.
Training settings (solver, crop, datasets, yaml ``_BASE_`` chains) are not part of inference.
"""

INPUT_SIZE = 1024

HIDDEN_DIM = 256
NHEADS = 8
ENC_LAYERS = 6
DEC_LAYERS = 6
DIM_FEEDFORWARD = 1024
DROPOUT = 0.0
NUM_FEATURE_LEVELS = 4
ENC_N_POINTS = 4
DEC_N_POINTS = 4
NUM_QUERIES = 300
NUM_POINTS = 25
VOC_SIZE = 148
TEMPERATURE = 10000
# ImageNet normalization, RGB, pixels in 0-255. This is what the weights were trained with.
PIXEL_MEAN = (123.675, 116.280, 103.530)
PIXEL_STD = (58.395, 57.120, 57.375)
SCORE_THRESHOLD = 0.4

# ViTAEv2-S stage channels at strides 8, 16, 32. A fourth level is a stride-2 projection of the last stage.
BACKBONE_CHANNELS = (128, 256, 512)
BACKBONE_STRIDES = (8, 16, 32)
