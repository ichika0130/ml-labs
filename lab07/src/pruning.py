"""Magnitude pruning: unstructured (global or per layer) and structured (whole filters by L2 norm)."""
import torch

from models import PRUNABLE, build


# ---- unstructured ----------------------------------------------------------------------------
def magnitude_masks(model, sparsity: float, scope: str) -> dict:
    """Masks (1 = keep, 0 = pruned) for the weights of every PRUNABLE layer (biases are kept).

    scope='global':   rank |w| over all prunable weights together and remove the smallest
                      `sparsity` fraction, so layers end up with different sparsities.
    scope='layerwise': rank |w| inside each layer and remove `sparsity` of every layer."""
    weights = {n: getattr(model, n).weight.detach() for n in PRUNABLE}
    if sparsity <= 0:
        return {n: torch.ones_like(w) for n, w in weights.items()}
    if scope == "global":
        scores = torch.cat([w.abs().flatten() for w in weights.values()])
        k = int(round(sparsity * scores.numel()))
        # exactly k weights are removed: the k smallest |w| (ties broken by position)
        order = torch.argsort(scores, stable=True)
        keep = torch.ones_like(scores)
        keep[order[:k]] = 0
        masks, start = {}, 0
        for n, w in weights.items():
            masks[n] = keep[start:start + w.numel()].view_as(w)
            start += w.numel()
        return masks
    if scope == "layerwise":
        masks = {}
        for n, w in weights.items():
            k = int(round(sparsity * w.numel()))
            order = torch.argsort(w.abs().flatten(), stable=True)
            keep = torch.ones(w.numel())
            keep[order[:k]] = 0
            masks[n] = keep.view_as(w)
        return masks
    raise ValueError(scope)


@torch.no_grad()
def apply_masks(model, masks: dict) -> None:
    for n, m in masks.items():
        getattr(model, n).weight.mul_(m)


def layer_sparsity(model) -> dict:
    out = {}
    for n in PRUNABLE:
        w = getattr(model, n).weight
        out[n] = round(1 - int((w != 0).sum()) / w.numel(), 4)
    return out


def weight_sparsity(model) -> float:
    """Fraction of zeros among all prunable weights (biases excluded)."""
    total = sum(getattr(model, n).weight.numel() for n in PRUNABLE)
    zeros = sum(int((getattr(model, n).weight == 0).sum()) for n in PRUNABLE)
    return zeros / total


# ---- structured ------------------------------------------------------------------------------
def kept_filters(conv, ratio: float):
    """Indices of the filters (output channels) that survive: remove the `ratio` fraction with
    the smallest L2 norm, keep the rest in their original order."""
    norms = conv.weight.detach().flatten(1).norm(dim=1)
    n_keep = conv.out_channels - int(round(ratio * conv.out_channels))
    return torch.sort(torch.argsort(norms, descending=True)[:n_keep]).values


@torch.no_grad()
def structured_prune(model, ratio: float):
    """Remove `ratio` of the filters of every conv layer (ranked by L2 norm of the original
    filter) and return a new, physically smaller dense CNN with the surviving weights copied.
    Removing a filter also removes the matching input channel of the next layer; for conv3 it
    removes the 49 matching input columns of fc1."""
    k1, k2, k3 = (kept_filters(model.conv1, ratio), kept_filters(model.conv2, ratio),
                  kept_filters(model.conv3, ratio))
    new = build({"c1": len(k1), "c2": len(k2), "c3": len(k3), "hidden": model.arch["hidden"]})
    new.conv1.weight.copy_(model.conv1.weight[k1])
    new.conv1.bias.copy_(model.conv1.bias[k1])
    new.conv2.weight.copy_(model.conv2.weight[k2][:, k1])
    new.conv2.bias.copy_(model.conv2.bias[k2])
    new.conv3.weight.copy_(model.conv3.weight[k3][:, k2])
    new.conv3.bias.copy_(model.conv3.bias[k3])
    hidden, c3 = model.fc1.out_features, model.conv3.out_channels
    new.fc1.weight.copy_(model.fc1.weight.view(hidden, c3, 49)[:, k3].reshape(hidden, -1))
    new.fc1.bias.copy_(model.fc1.bias)
    new.fc2.load_state_dict(model.fc2.state_dict())
    return new
