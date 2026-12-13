"""The text score and the vote from the labeled photos."""

import torch
import torch.nn.functional as F


def text_logits(query_features, text_features):
    # Both vectors are already normalized. One row gives 37 breed scores.
    sim = query_features.float() @ text_features.float().T
    return 100 * sim


def label_values(support_labels, num_classes):
    return F.one_hot(support_labels.long(), num_classes=num_classes).float()


def cache_logits(affinity, values, beta, exclude=None):
    # For the fixed cache, a perfect match gets 1. A larger beta cuts down weak matches.
    weights = torch.exp(beta * (affinity - 1.0))
    if exclude is not None:
        # Mask after exp. A zero similarity would still give a vote of exp(-beta).
        weights = weights.masked_fill(exclude, 0.0)
    # Each row in values is one-hot, so this adds up votes by breed.
    return weights @ values


def score_branches(query_features, cache_keys, support_labels, text_features, beta,
                   query_image_ids=None, support_image_ids=None, exclude_self=False):
    text = text_logits(query_features, text_features)
    sim = query_features.float() @ cache_keys.float().T
    values = label_values(support_labels, text_features.shape[0])
    exclude = None
    if exclude_self:
        if (query_image_ids is None or support_image_ids is None
                or len(query_image_ids) != len(query_features) or len(support_image_ids) != len(cache_keys)):
            raise ValueError('exclude_self requires one original image ID per query and cache row')
        # Different crops can come from the same photo, so compare the original IDs.
        mask = []
        for photo in query_image_ids:
            mask.append([photo == other for other in support_image_ids])
        exclude = torch.tensor(mask, dtype=torch.bool, device=sim.device).reshape_as(sim)

    cache = cache_logits(sim, values, beta, exclude)
    return text, cache


def compute_scores(query_features, text_features, cache_keys, support_labels, alpha, beta):
    text, cache = score_branches(query_features, cache_keys, support_labels, text_features, beta)
    return text, cache, text + alpha * cache
