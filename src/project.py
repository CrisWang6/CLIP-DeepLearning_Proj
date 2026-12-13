"""Run the main experiments with frozen CLIP features."""

import argparse
import copy
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data_io import Features, load_pt, read_json
from src.experiment import sync, train, tune, write_csv
from src.pets_split import sha256, write_json
from src.scoring import label_values, score_branches, text_logits


def accuracy(scores, labels):
    predictions = scores.argmax(dim=1)
    return predictions.eq(labels).float().mean().item()


def make_gate(constant=False):
    if constant:
        return torch.nn.Sequential(torch.nn.Linear(7, 1), torch.nn.Sigmoid())

    return torch.nn.Sequential(
        torch.nn.Linear(7, 16), torch.nn.ReLU(),
        torch.nn.Linear(16, 1), torch.nn.Sigmoid()
    )


def confidence_features(text, cache):
    features = []
    # Three numbers from CLIP, three from the cache, then one for agreement.
    for scores in (text, cache):
        p = scores.softmax(dim=1)
        top = p.topk(2, dim=1).values
        gap = top[:, 0] - top[:, 1]
        # A small gap means the top two breeds are almost tied.
        entropy = -(p * p.clamp_min(1e-8).log()).sum(dim=1)
        features.append(top[:, 0])
        features.append(gap)
        # log(37) is the entropy when all 37 breeds are equally likely.
        features.append(entropy / math.log(scores.shape[1]))
    agreement = text.argmax(1).eq(cache.argmax(1)).float()
    features.append(agreement)
    return torch.stack(features, dim=1)


def gate_scores(model, text, cache, constant=False):
    if constant:
        # With all zeros only the bias matters. Every photo gets the same alpha.
        inputs = text.new_zeros((len(text), 7))
    else:
        inputs = confidence_features(text, cache)
    # Keep alpha in the same 0 to 10 range we tried for fixed Tip.
    alpha = 10.0 * model(inputs)
    return text + alpha * cache, alpha


def fit_linear(support, validation, device, seed):
    best_accuracy = -1.0
    best = None
    history = []
    # Reset the seed so both learning rates start with the same weights and crops.
    for learning_rate in (0.001, 0.01):
        torch.manual_seed(seed)
        model = torch.nn.Linear(512, 37).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
        generator = torch.Generator().manual_seed(seed)
        labels = support['labels']
        views = support['train_views']
        for epoch in range(1, 101):
            order = torch.randperm(len(labels), generator=generator)
            chosen = torch.randint(views.shape[1], (len(labels),), generator=generator)
            total_loss = 0.0
            for indices in order.split(256):
                images = views[indices, chosen[indices]]
                loss = F.cross_entropy(model(images), labels[indices])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(indices)
            with torch.no_grad():
                score = accuracy(model(validation['features']), validation['labels'])
            history.append({'lr': learning_rate, 'epoch': epoch,
                            'loss': total_loss / len(labels), 'val_accuracy': score})
            if score > best_accuracy:
                best_accuracy = score
                best = {'state': copy.deepcopy(model.state_dict()), 'epoch': epoch,
                        'learning_rate': learning_rate}
    best['val_accuracy'] = best_accuracy
    return best, history


def fit_gate(support, validation, text, beta, seed, device, constant):
    keys = support['cache_keys']
    labels = support['labels']
    views = support['train_views']
    n, crops, dim = views.shape
    # Here we use all ten crops as queries. Keep their IDs in the same order.
    queries = views.reshape(n * crops, dim)
    query_ids = []
    for image_id in support['image_ids']:
        query_ids.extend([image_id] * crops)
    # The gate shouldn't get credit for matching a photo to itself.
    # Validation photos aren't in the cache, so they can use every key.
    with torch.no_grad():
        train_text, train_cache = score_branches(
            queries, keys, labels, text, beta, query_ids, support['image_ids'], True)
        val_text, val_cache = score_branches(validation['features'], keys, labels, text, beta)
    train_labels = labels.repeat_interleave(crops)
    best_accuracy = -1.0
    best = None
    history = []
    for learning_rate in (0.001, 0.01):
        torch.manual_seed(seed)
        model = make_gate(constant).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
        generator = torch.Generator().manual_seed(seed)
        for epoch in range(1, 61):
            order = torch.randperm(len(queries), generator=generator)
            total_loss = 0.0
            for indices in order.split(256):
                scores, _ = gate_scores(model, train_text[indices], train_cache[indices], constant)
                loss = F.cross_entropy(scores, train_labels[indices])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(indices)
            with torch.no_grad():
                scores, alpha = gate_scores(model, val_text, val_cache, constant)
                score = accuracy(scores, validation['labels'])
            history.append({'lr': learning_rate, 'epoch': epoch, 'loss': total_loss / len(queries),
                            'val_accuracy': score, 'mean_alpha': alpha.mean().item()})
            if score > best_accuracy:
                best_accuracy = score
                best = {'state': copy.deepcopy(model.state_dict()), 'epoch': epoch,
                        'learning_rate': learning_rate, 'beta': beta, 'constant': constant}
    best['val_accuracy'] = best_accuracy
    return best, history


def save_model(folder, checkpoint, history, seconds):
    # Save CPU tensors so another computer can load the result.
    if 'state' in checkpoint:
        for name in checkpoint['state']:
            checkpoint['state'][name] = checkpoint['state'][name].cpu()
    if 'keys' in checkpoint:
        checkpoint['keys'] = checkpoint['keys'].cpu()
    checkpoint['train_seconds'] = seconds
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, folder / 'model.pt')
    if history:
        write_csv(folder / 'training.csv', history)


def train_all(data, out, device):
    config = read_json(Path('configs/pets_vitb32_extended.json'))
    text = data.text.to(device)
    validation = {'features': data.val['features'].to(device), 'labels': data.val['labels'].to(device)}
    for seed in (0, 1, 2):
        for shots in (1, 4, 16):
            support = data.support(seed, shots)
            for name in ('cache_keys', 'train_views', 'labels'):
                support[name] = support[name].to(device)
            folder = out / f'seed_{seed}' / f'shots_{shots}'
            values = label_values(support['labels'], 37)

            sync(device)
            start = time.perf_counter()
            best, grid = tune(validation['features'], validation['labels'], text,
                              support['cache_keys'], values, config)
            sync(device)
            checkpoint = {'keys': support['cache_keys'], 'alpha': best['alpha'], 'beta': best['beta'],
                          'val_accuracy': best['val_accuracy'], 'epoch': None}
            save_model(folder / 'tip', checkpoint, [], time.perf_counter() - start)
            write_csv(folder / 'tip' / 'search.csv', grid)

            sync(device)
            start = time.perf_counter()
            keys, epoch, history = train(support, validation['features'], validation['labels'],
                                          text, device, seed, config)
            # The keys changed, so the old alpha and beta may no longer work well.
            best_f, grid_f = tune(validation['features'], validation['labels'], text, keys, values, config)
            sync(device)
            checkpoint = {'keys': keys, 'alpha': best_f['alpha'], 'beta': best_f['beta'],
                          'val_accuracy': best_f['val_accuracy'], 'epoch': epoch}
            save_model(folder / 'tip_f', checkpoint, history, time.perf_counter() - start)
            write_csv(folder / 'tip_f' / 'search.csv', grid_f)

            sync(device)
            start = time.perf_counter()
            checkpoint, history = fit_linear(support, validation, device, seed)
            sync(device)
            save_model(folder / 'linear', checkpoint, history, time.perf_counter() - start)

            # With one shot, masking the photo leaves no example of its breed.
            if shots >= 4:
                for method in ('gate', 'constant_gate'):
                    sync(device)
                    start = time.perf_counter()
                    checkpoint, history = fit_gate(support, validation, text, best['beta'], seed,
                                                    device, method == 'constant_gate')
                    sync(device)
                    save_model(folder / method, checkpoint, history, time.perf_counter() - start)
            print(f'Finished training seed={seed}, shots={shots}', flush=True)


def predict(checkpoint, method, features, support, text, device):
    alpha = torch.zeros(len(features), 1, device=device)
    parameters = 0
    if method == 'linear':
        model = torch.nn.Linear(512, 37).to(device)
        model.load_state_dict(checkpoint['state'])
        scores = model(features)
        parameters = sum(p.numel() for p in model.parameters())
    else:
        keys = support['cache_keys'].to(device)
        if method in ('tip', 'tip_f'):
            keys = checkpoint['keys'].to(device)
        text_scores, cache_scores = score_branches(features, keys, support['labels'].to(device),
                                                  text, checkpoint['beta'])
        if method in ('tip', 'tip_f'):
            scores = text_scores + checkpoint['alpha'] * cache_scores
            alpha.fill_(checkpoint['alpha'])
            if method == 'tip_f':
                parameters = keys.numel()
        else:
            model = make_gate(checkpoint['constant']).to(device)
            model.load_state_dict(checkpoint['state'])
            scores, alpha = gate_scores(model, text_scores, cache_scores, checkpoint['constant'])
            parameters = sum(p.numel() for p in model.parameters())
    return scores, alpha, parameters


@torch.no_grad()
def evaluate_all(data, out, device):
    # Reload the selected models for the test set.
    test = data.test()
    features = test['features'].to(device)
    labels = test['labels'].to(device)
    text = data.text.to(device)
    zero_scores = text_logits(features, text)
    rows = [{'method': 'zero_shot', 'seed': -1, 'shots': 0,
             'val_accuracy': data.zero_shot_val, 'test_accuracy': accuracy(zero_scores, labels),
             'train_seconds': 0.0, 'parameters': 0, 'best_epoch': None}]
    write_json(out / 'zero_shot.json', rows[0])
    zero_predictions = zero_scores.argmax(1).tolist()
    zero_rows = []
    for i in range(len(labels)):
        zero_rows.append({'image_id': test['image_ids'][i], 'true_class': labels[i].item(),
                          'pred_class': zero_predictions[i]})
    write_csv(out / 'zero_shot_predictions.csv', zero_rows)

    for seed in (0, 1, 2):
        for shots in (1, 4, 16):
            support = data.support(seed, shots)
            methods = ['linear', 'tip', 'tip_f']
            if shots >= 4:
                methods.extend(['constant_gate', 'gate'])
            for method in methods:
                folder = out / f'seed_{seed}' / f'shots_{shots}' / method
                checkpoint = load_pt(folder / 'model.pt')
                validation = data.val['features'].to(device)
                val_scores, _, _ = predict(checkpoint, method, validation, support, text, device)
                recovered = accuracy(val_scores, data.val['labels'].to(device))
                if abs(recovered - checkpoint['val_accuracy']) > 1e-6:
                    raise ValueError(f'Validation reload failed: {folder}')
                scores, alpha, parameters = predict(checkpoint, method, features, support, text, device)
                predictions = scores.argmax(1).tolist()
                prediction_rows = []
                for i in range(len(labels)):
                    prediction_rows.append({'image_id': test['image_ids'][i], 'true_class': labels[i].item(),
                                            'pred_class': predictions[i], 'zero_shot_class': zero_predictions[i],
                                            'alpha': alpha[i].item()})
                write_csv(folder / 'predictions.csv', prediction_rows)
                row = {'method': method, 'seed': seed, 'shots': shots,
                       'val_accuracy': recovered, 'test_accuracy': accuracy(scores, labels),
                       'train_seconds': checkpoint['train_seconds'], 'parameters': parameters,
                       'best_epoch': checkpoint['epoch']}
                write_json(folder / 'metrics.json', row)
                rows.append(row)
    write_csv(out / 'results.csv', rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('features'))
    parser.add_argument('--out', type=Path, default=Path('results/reproduce'))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--evaluate-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(6)
    device = torch.device(args.device)
    data = Features(args.data)
    data.validate()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.evaluate_only:
        if (args.out / 'config.json').exists():
            raise ValueError('Use a new output folder for a new training run.')
        write_json(args.out / 'config.json', {
            'data_hash': data.feature_hash, 'code_hash': sha256(Path(__file__)),
            'gate': '7 confidence inputs, 16 hidden units, sigmoid * 10; fixed K0; leave-one-image-out training',
            'gate_epochs': 60, 'linear_epochs': 100, 'learning_rates': [0.001, 0.01],
            'optimizer': 'AdamW', 'weight_decay': 0.01, 'device': str(device),
            'model_selection': 'best validation accuracy, earlier epoch and first learning rate on ties',
            'torch': str(torch.__version__), 'adapter_config': read_json(Path('configs/pets_vitb32_extended.json')),
        })
        train_all(data, args.out, device)
    config = read_json(args.out / 'config.json')
    if config['data_hash'] != data.feature_hash:
        raise ValueError('The feature data changed.')
    evaluate_all(data, args.out, device)


if __name__ == '__main__':
    main()
