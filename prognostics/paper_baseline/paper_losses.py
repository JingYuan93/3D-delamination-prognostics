"""Differentiable five-term objective for ordinal delamination-state maps.

Labels 0..3 are discrete severity categories, not measured physical depth.
Dice and Jaccard use the union of the three damage classes and the paper's
denominator-only epsilon convention.  Every term is returned before weighting.
"""

import math
from typing import Mapping, Optional

import torch
import torch.nn.functional as F


LOSS_NAMES = ("ce", "dice", "jaccard", "severity", "expand")


def paper_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    last_labels: torch.Tensor,
    weights: Optional[Mapping[str, float]] = None,
):
    """Compute the paper objective with soft, fully differentiable priors.

    Args:
        logits: Raw scores [B,4,H,W].
        target: Future ground-truth ordinal labels [B,H,W], integer 0..3.
        last_labels: Last observed ordinal labels [B,H,W], integer 0..3.
        weights: Optional subset of ce/dice/jaccard/severity/expand weights.
            Omitted terms have weight 1.  Set a term to 0 for an ablation.

    CE uses weight 1.5 for *target* damaged pixels and 1 elsewhere, followed
    by a mean over all pixels (not normalization by the sum of weights).
    Severity penalizes a decrease in the expected class index; expansion
    penalizes missing probability inside a horizontal 1x3 dilation of target
    damage.  All arithmetic is FP32, including when the model uses autocast.
    """
    if logits.ndim != 4 or logits.shape[1] != 4 or logits.shape[0] < 1:
        raise ValueError("logits must have shape [B, 4, H, W] with B > 0")
    expected_shape = (logits.shape[0],) + tuple(logits.shape[2:])
    integer_types = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    for name, labels in (("target", target), ("last_labels", last_labels)):
        if tuple(labels.shape) != expected_shape:
            raise ValueError("{} must have shape [B, H, W]".format(name))
        if labels.dtype not in integer_types:
            raise TypeError("{} must contain integer labels".format(name))
        if labels.device != logits.device:
            raise ValueError("{} and logits must be on the same device".format(name))
        if bool(((labels < 0) | (labels > 3)).any()):
            raise ValueError("{} labels must lie in [0, 3]".format(name))
    coefficients = {name: 1.0 for name in LOSS_NAMES}
    if weights is not None:
        unknown = set(weights) - set(LOSS_NAMES)
        if unknown:
            raise ValueError("unknown loss weights: {}".format(sorted(unknown)))
        for name, value in weights.items():
            value = float(value)
            if not math.isfinite(value) or value < 0:
                raise ValueError("loss weights must be finite and nonnegative")
            coefficients[name] = value

    scores = logits.float()
    target = target.long()
    probabilities = scores.softmax(dim=1)
    damage_probability = probabilities[:, 1:].sum(dim=1)
    target_damage = (target > 0).float()
    ce = (F.cross_entropy(scores, target, reduction="none") * (1.0 + 0.5 * target_damage)).mean()

    p = damage_probability.flatten(start_dim=1)
    y = target_damage.flatten(start_dim=1)
    intersection = (p * y).sum(dim=1)
    predicted_sum, target_sum = p.sum(dim=1), y.sum(dim=1)
    eps = 1e-5
    dice = (1.0 - 2.0 * intersection / (predicted_sum + target_sum + eps)).mean()
    jaccard = (1.0 - intersection / (predicted_sum + target_sum - intersection + eps)).mean()

    class_indices = torch.arange(4, device=scores.device, dtype=scores.dtype).view(1, 4, 1, 1)
    expected_severity = (probabilities * class_indices).sum(dim=1)
    severity = F.relu(last_labels.float() - expected_severity).mean()
    dilated_target = F.max_pool2d(
        target_damage.unsqueeze(1), kernel_size=(1, 3), stride=1, padding=(0, 1),
    ).squeeze(1)
    expand = F.relu(dilated_target - damage_probability).mean()

    components = {"ce": ce, "dice": dice, "jaccard": jaccard, "severity": severity, "expand": expand}
    total = sum(coefficients[name] * components[name] for name in LOSS_NAMES)
    return dict(total=total, **components)
