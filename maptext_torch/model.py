"""MapTextPipeline spotter.

The module names match the checkpoint
(``detection_transformer.backbone.0.backbone...``) so a ``.pth`` written by
MapTextPipeline loads with ``load_state_dict``.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from maptext_torch.architecture import (
    INPUT_SIZE,
    PIXEL_MEAN,
    PIXEL_STD,
    SCORE_THRESHOLD,
    TEMPERATURE,
    HIDDEN_DIM,
)
from maptext_torch.backbone.vitae_v2 import build_vitaev2_backbone
from maptext_torch.detection_transformer import DETECTION_TRANSFORMER
from maptext_torch.misc import NestedTensor
from maptext_torch.pos_encoding import PositionalEncoding2D
from maptext_torch.structures import ImageList, Instances


class Joiner(nn.Sequential):
    def forward(self, tensor_list):
        features = self[0](tensor_list)
        outputs = []
        positions = []
        for feature in features.values():
            outputs.append(feature)
            positions.append(self[1](feature).to(feature.tensors.dtype))
        return outputs, positions


class MaskedBackbone(nn.Module):
    """ViTAEv2 plus a padding mask."""

    def __init__(self):
        super().__init__()
        self.backbone = build_vitaev2_backbone()
        shape = self.backbone.output_shape()
        self.feature_strides = [shape[name]["stride"] for name in shape]
        self.num_channels = shape[list(shape)[-1]]["channels"]

    def forward(self, images):
        features = self.backbone(images.tensor)
        masks = self.mask_out_padding(
            [level.shape for level in features.values()],
            images.image_sizes,
            images.tensor.device,
        )
        wrapped = {}
        for key, mask in zip(features.keys(), masks):
            wrapped[key] = NestedTensor(features[key], mask)
        return wrapped

    def mask_out_padding(self, feature_shapes, image_sizes, device):
        masks = []
        for index, shape in enumerate(feature_shapes):
            batch, _, height, width = shape
            mask = torch.ones((batch, height, width), dtype=torch.bool, device=device)
            stride = self.feature_strides[index]
            for image_index, (image_h, image_w) in enumerate(image_sizes):
                mask[
                    image_index,
                    : int(np.ceil(float(image_h) / stride)),
                    : int(np.ceil(float(image_w) / stride)),
                ] = False
            masks.append(mask)
        return masks


def _scale_to_original(results, output_height, output_width, min_size, max_size):
    """Undo the short-edge resize. Padding sits on the bottom and right, so content pixels stay put."""
    if min_size and max_size:
        size = float(min_size)
        scale = size / min(output_width, output_height)
        if output_height < output_width:
            new_h, new_w = size, scale * output_width
        else:
            new_h, new_w = scale * output_height, size
        if max(new_h, new_w) > max_size:
            fitted = max_size * 1.0 / max(new_h, new_w)
            new_h *= fitted
            new_w *= fitted
        new_w = int(new_w + 0.5)
        new_h = int(new_h + 0.5)
        scale_x = output_width / new_w
        scale_y = output_height / new_h
    else:
        scale_x = output_width / results.image_size[1]
        scale_y = output_height / results.image_size[0]

    if results.ctrl_points is not None:
        results.ctrl_points[:, 0::2] *= scale_x
        results.ctrl_points[:, 1::2] *= scale_y
    if torch.is_tensor(results.bd):
        results.bd[..., 0::2] *= scale_x
        results.bd[..., 1::2] *= scale_y
    return results


class MapTextSpotter(nn.Module):
    """Inference-only MapTextPipeline detector.

    Training losses are omitted. The submodule layout is the one stored in
    the published checkpoints.
    """

    def __init__(self, score_threshold: float = SCORE_THRESHOLD):
        super().__init__()
        self.input_size = INPUT_SIZE
        self.min_size_test = INPUT_SIZE
        self.max_size_test = INPUT_SIZE

        masked = MaskedBackbone()
        backbone = Joiner(
            masked,
            PositionalEncoding2D(HIDDEN_DIM // 2, TEMPERATURE, normalize=True),
        )
        backbone.num_channels = masked.num_channels
        self.detection_transformer = DETECTION_TRANSFORMER(backbone)
        self.test_score_threshold = score_threshold

        pixel_mean = torch.tensor(PIXEL_MEAN, dtype=torch.float32).view(3, 1, 1)
        pixel_std = torch.tensor(PIXEL_STD, dtype=torch.float32).view(3, 1, 1)
        self.register_buffer("pixel_mean", pixel_mean, persistent=False)
        self.register_buffer("pixel_std", pixel_std, persistent=False)

    def preprocess(self, batched_inputs):
        images = [(x["image"].to(self.pixel_mean.device) - self.pixel_mean) / self.pixel_std for x in batched_inputs]
        return ImageList.from_tensors(images)

    def forward(self, batched_inputs):
        images = self.preprocess(batched_inputs)
        output = self.detection_transformer(images)
        results = self.inference(
            output["pred_logits"],
            output["pred_ctrl_points"],
            output["pred_text_logits"],
            output["pred_bd_points"],
            images.image_sizes,
        )
        processed = []
        for result, inputs in zip(results, batched_inputs):
            height = inputs.get("height", result.image_size[0])
            width = inputs.get("width", result.image_size[1])
            processed.append(
                {
                    "instances": _scale_to_original(
                        result,
                        height,
                        width,
                        self.min_size_test,
                        self.max_size_test,
                    )
                }
            )
        return processed

    def inference(self, ctrl_point_cls, ctrl_point_coord, ctrl_point_text, bd_points, image_sizes):
        ctrl_point_text = torch.softmax(ctrl_point_text, dim=-1)
        prob = ctrl_point_cls.mean(-2).sigmoid()
        scores, labels = prob.max(-1)

        results = []
        boundaries = bd_points if bd_points is not None else [None] * len(image_sizes)
        for scores_i, labels_i, points_i, text_i, boundary, image_size in zip(
            scores, labels, ctrl_point_coord, ctrl_point_text, boundaries, image_sizes
        ):
            keep = scores_i >= self.test_score_threshold
            scores_i = scores_i[keep]
            labels_i = labels_i[keep]
            points_i = points_i[keep]
            text_i = text_i[keep]

            result = Instances(image_size)
            result.scores = scores_i
            result.pred_classes = labels_i
            result.rec_scores = text_i
            points_i = points_i.clone()
            points_i[..., 0] *= image_size[1]
            points_i[..., 1] *= image_size[0]
            result.ctrl_points = points_i.flatten(1)
            result.recs = text_i.topk(1)[1].squeeze(-1)
            if boundary is not None:
                boundary = boundary[keep].clone()
                boundary[..., 0::2] *= image_size[1]
                boundary[..., 1::2] *= image_size[0]
                result.bd = boundary
            else:
                result.bd = [None] * len(scores_i)
            results.append(result)
        return results


def load_checkpoint(model: nn.Module, weights_file: str) -> None:
    """Load a MapTextPipeline ``.pth`` (the ``model`` entry when the file is a dict)."""
    try:
        checkpoint = torch.load(weights_file, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(weights_file, map_location="cpu")
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    cleaned = {}
    for key, value in state.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        cleaned[key] = value
    missing, _unexpected = model.load_state_dict(cleaned, strict=False)
    missing = [key for key in missing if not key.endswith("num_batches_tracked")]
    if missing:
        preview = ", ".join(missing[:12])
        raise RuntimeError(
            f"Checkpoint is missing {len(missing)} parameters needed by the torch model: {preview}"
        )
