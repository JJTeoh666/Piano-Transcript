"""Soft within-layer filter diversity; no changes to inference or cross-task links."""

import math

import torch
from torch.nn import functional as F


POLICY = "normalized_offdiag_per_filter_v1"
DEFAULT_WEIGHT = 0.001
V144_DEFAULT_WEIGHT = 0.003
V145_DEFAULT_WEIGHT = 0.006
V146_DEFAULT_WEIGHT = 0.004
V15_DEFAULT_WEIGHT = 0.002


def default_orthogonal_weight(architecture):
    from .model import V144_ARCHITECTURE, V145_ARCHITECTURE, V146_ARCHITECTURE, V15_ARCHITECTURES
    if architecture in V15_ARCHITECTURES:
        return V15_DEFAULT_WEIGHT
    return {V144_ARCHITECTURE: V144_DEFAULT_WEIGHT,
            V145_ARCHITECTURE: V145_DEFAULT_WEIGHT,
            V146_ARCHITECTURE: V146_DEFAULT_WEIGHT}.get(architecture, DEFAULT_WEIGHT)


def filter_penalty(weight):
    """Mean summed squared cosine similarity to other output filters.

    For C filters: sum(i != j, cosine(w_i,w_j)^2) / C. Average
    layers separately so adding task branches does not scale the loss.
    This is a soft kernel penalty, not an orthogonal convolution operator.
    """
    filters = F.normalize(weight.float().flatten(1), dim=1, eps=1e-8)
    gram = filters @ filters.T
    off_diagonal = gram.masked_fill(torch.eye(len(filters), device=weight.device, dtype=torch.bool), 0)
    return off_diagonal.square().sum() / len(filters)


def orthogonal_loss(model):
    layers = model.orthogonal_convolutions()
    return torch.stack([filter_penalty(layer.weight) for layer in layers]).mean()


@torch.no_grad()
def orthogonal_diagnostics(model):
    """End-of-epoch weight snapshot; RMS cosine is comparable across widths."""
    result = {}
    for path, layer in zip(("frame", "pedal", "offset", "onset"), model.orthogonal_convolutions()):
        count = layer.out_channels
        penalty = float(filter_penalty(layer.weight).cpu())
        result[path] = {"output_filters": count, "penalty": penalty,
                        "rms_offdiagonal_cosine": math.sqrt(penalty / (count - 1)) if count > 1 else 0.}
    return result


def resolve_orthogonal(args, prior, architecture, resume=False):
    from .model import V143_ARCHITECTURE, V144_ARCHITECTURE, V145_ARCHITECTURE, V146_ARCHITECTURE, V15_ARCHITECTURES

    from .model import KEY_QUERY_ARCHITECTURES
    requested = getattr(args, "orthogonal_weight", None)
    if architecture in KEY_QUERY_ARCHITECTURES:
        # One shared encoder: there are no per-task kernels to decorrelate.
        if requested not in (None, 0, 0.):
            raise ValueError("--orthogonal-weight does not apply to the V16/V16.1 shared encoder.")
        return {}
    if architecture not in (V143_ARCHITECTURE, V144_ARCHITECTURE, V145_ARCHITECTURE, V146_ARCHITECTURE, *V15_ARCHITECTURES):
        if requested is not None:
            raise ValueError("--orthogonal-weight is specific to V14.3–V14.6, V15, and V15.2.")
        return {}
    saved = prior.get("orthogonal_regularization")
    if resume and (not isinstance(saved, dict) or saved.get("policy") != POLICY):
        raise ValueError("Checkpoint is missing a supported orthogonal regularization policy.")
    weight = requested if requested is not None else saved["weight"] if saved else default_orthogonal_weight(architecture)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("--orthogonal-weight must be finite and nonnegative.")
    if resume and weight != saved["weight"]:
        raise ValueError("Changing orthogonal regularization on resume is not supported; start a separate experiment with --init-from.")
    return {"orthogonal_regularization": {"policy": POLICY, "weight": float(weight),
        "layers": "stage1_conv2_kernel3x3_per_task" if architecture in V15_ARCHITECTURES else "first_kernel3_per_task", "reduction": "sum_offdiagonal_squared_cosines_per_filter_then_mean_layers"}}
