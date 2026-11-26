"""Small stand-ins for the timm helpers MapTextPipeline imports."""

import torch
import torch.nn as nn

from maptext_torch.mlp import MLP, gen_point_pos_embed

__all__ = [
    "DropPath",
    "MLP",
    "gen_point_pos_embed",
    "to_2tuple",
    "upcast",
]


def to_2tuple(value):
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return (value, value)


def upcast(tensor):
    """Promote half / integer tensors before Bezier matmuls."""
    if tensor.is_floating_point():
        if tensor.dtype in (torch.float32, torch.float64):
            return tensor
        return tensor.float()
    if tensor.dtype in (torch.int32, torch.int64):
        return tensor
    return tensor.int()


def drop_path(x, drop_prob, training):
    if drop_prob == 0.0 or not training:
        return x
    keep = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = x.new_empty(shape).bernoulli_(keep)
    return x * mask / keep


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)
