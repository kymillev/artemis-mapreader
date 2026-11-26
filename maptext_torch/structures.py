"""Prediction container with the attributes MapReader reads off each instance."""

import torch


class ImageList:
    """Padded batch plus the height and width of each image before padding."""

    def __init__(self, tensor, image_sizes):
        self.tensor = tensor
        self.image_sizes = image_sizes

    @staticmethod
    def from_tensors(tensors, size_divisibility=0):
        sizes = [(int(t.shape[-2]), int(t.shape[-1])) for t in tensors]
        max_h = max(size[0] for size in sizes)
        max_w = max(size[1] for size in sizes)
        if size_divisibility > 1:
            stride = int(size_divisibility)
            max_h = (max_h + stride - 1) // stride * stride
            max_w = (max_w + stride - 1) // stride * stride
        batch = tensors[0].new_zeros(len(tensors), tensors[0].shape[0], max_h, max_w)
        for index, tensor in enumerate(tensors):
            batch[index, :, : tensor.shape[-2], : tensor.shape[-1]].copy_(tensor)
        return ImageList(batch, sizes)


class Instances:
    """One image of spotted text.

    ``ctrl_points``, ``scores`` and ``recs`` are what
    ``DetRecRunner._get_patch_predictions`` reads. ``to`` moves the tensors
    so ``instances.to("cpu")`` from that runner keeps working.
    """

    def __init__(self, image_size):
        self.image_size = tuple(image_size)
        self.scores = None
        self.pred_classes = None
        self.rec_scores = None
        self.ctrl_points = None
        self.recs = None
        self.bd = None

    def to(self, device):
        moved = Instances(self.image_size)
        for name in ("scores", "pred_classes", "rec_scores", "ctrl_points", "recs", "bd"):
            value = getattr(self, name)
            if torch.is_tensor(value):
                value = value.to(device)
            setattr(moved, name, value)
        return moved
