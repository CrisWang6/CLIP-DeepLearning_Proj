"""Shared float32 scoring for Tip-Adapter, Tip-Adapter-F and the confidence gate."""

import torch
import torch.nn.functional as F


def text_logits(query_features, text_features):
    # Compare each image with all class names.
    return 100.0 * (query_features.float() @ text_features.float().T)


def label_values(support_labels, num_classes):
    return F.one_hot(support_labels.long(), num_classes=num_classes).float()


def cache_logits(affinity, values, beta, exclude=None):
    # Add the support weights for each class.
    weights = torch.exp(beta * (affinity - 1.0))
    if exclude is not None:
        weights = weights.masked_fill(exclude, 0.0)
    return weights @ values


def score_branches(query_features, cache_keys, support_labels, text_features, beta,
                   query_image_ids=None, support_image_ids=None, exclude_self=False):
    """Return text and unscaled cache scores, optionally excluding every matching ID."""
    text = text_logits(query_features, text_features)
    affinity = query_features.float() @ cache_keys.float().T
    values = label_values(support_labels, text_features.shape[0])
    exclude = None
    if exclude_self:
        if (query_image_ids is None or support_image_ids is None
                or len(query_image_ids) != len(query_features) or len(support_image_ids) != len(cache_keys)):
            raise ValueError('exclude_self requires one original image ID per query and cache row')
        mask_rows = []
        for query in query_image_ids:
            row = []
            for support in support_image_ids:
                row.append(query == support)
            mask_rows.append(row)
        exclude = torch.tensor(mask_rows, dtype=torch.bool, device=affinity.device).reshape_as(affinity)
    return text, cache_logits(affinity, values, beta, exclude)


def compute_scores(query_features, text_features, cache_keys, support_labels, alpha, beta):
    text, cache = score_branches(query_features, cache_keys, support_labels, text_features, beta)
    return text, cache, text + alpha * cache
