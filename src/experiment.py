"""Fit Tip-Adapter and Tip-Adapter-F on support views and tune on validation."""

import csv
import math

import torch
import torch.nn.functional as F

from src.scoring import cache_logits, label_values, text_logits


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def correct(logits, labels):
    return logits.argmax(1).eq(labels).sum().item()


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def tune(val_features, val_labels, text, keys, values, config):
    # Changing alpha or beta doesn't change the dot products.
    sim = val_features @ keys.T
    text_scores = text_logits(val_features, text)
    results = []
    for beta in sorted(config['beta_grid']):
        cache = cache_logits(sim, values, beta)
        for alpha in sorted(config['alpha_grid']):
            hits = correct(text_scores + alpha * cache, val_labels)
            results.append({'alpha': alpha, 'beta': beta, 'val_correct': hits,
                            'val_accuracy': hits / len(val_labels)})
    # On a tie we take the smaller alpha, then the smaller beta.
    best = min(results, key=lambda row: (-row['val_correct'], row['alpha'], row['beta']))
    return best, results


def train(support, val_features, val_labels, text, device, seed, config):
    keys = support['cache_keys']
    labels = support['labels']
    views = support['train_views']
    # A bias-free layer does x @ keys.T. This lets us train just the keys.
    n, dim = keys.shape
    cache = torch.nn.Linear(dim, n, bias=False, device=device, dtype=torch.float32)
    with torch.no_grad():
        cache.weight.copy_(keys)
    values = label_values(labels, len(text))
    # Before the first update Tip-F should give the same matches as Tip.
    x = val_features[:8]
    torch.testing.assert_close(cache(x), x @ keys.T)
    optimizer = torch.optim.AdamW(cache.parameters(), lr=config['learning_rate'],
                                 weight_decay=config['weight_decay'], eps=config['eps'])
    epochs, batch_size = config['epochs'], config['batch_size']
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * math.ceil(len(keys) / batch_size))
    rng = torch.Generator().manual_seed(seed)
    alpha, beta = config['train_alpha'], config['train_beta']
    val_text = text_logits(val_features, text)
    best_hits, best_epoch, best_weights = -1, None, None
    curve = []

    for epoch in range(1, epochs + 1):
        # Choose one saved view for each original image.
        order = torch.randperm(len(keys), generator=rng)
        crop = torch.randint(views.shape[1], (n,), generator=rng)
        total_loss = 0.0
        for idx in order.split(batch_size):
            x = views[idx, crop[idx]]
            votes = cache_logits(cache(x), values, beta)
            logits = text_logits(x, text) + alpha * votes
            loss = F.cross_entropy(logits, labels[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not (torch.isfinite(loss) and torch.isfinite(cache.weight.grad).all()):
                raise FloatingPointError(f'Non-finite loss or cache gradient in epoch {epoch}')
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * len(idx)
        with torch.no_grad():
            logits = val_text + alpha * cache_logits(cache(val_features), values, beta)
            hits = correct(logits, val_labels)
            if hits > best_hits:
                # Without clone(), later updates would change this saved copy too.
                best_hits, best_epoch = hits, epoch
                best_weights = cache.weight.detach().clone()
        curve.append({'epoch': epoch, 'train_loss': total_loss / len(keys), 'val_accuracy': hits / len(val_labels),
                      'next_lr': scheduler.get_last_lr()[0]})
    return best_weights, best_epoch, curve
