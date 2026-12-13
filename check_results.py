"""Check splits, predictions and reported accuracies without installing PyTorch."""

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path


def rows(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def check_splits(folder):
    manifest = rows(folder / 'manifest.csv')
    labels = {r['image_id']: int(r['class_id']) for r in manifest}
    check(len(manifest) == len(labels) == 7349, 'Missing or repeated image IDs')
    split = json.loads((folder / 'split_ids.json').read_text())
    for name, size in [('train_pool', 2940), ('val', 740), ('test', 3669)]:
        ids = {r['image_id'] for r in manifest if r['split'] == name}
        saved = split[name + '_ids']
        check(len(ids) == len(saved) == size and ids == set(saved), name)
    train = set(split['train_pool_ids'])
    support = json.loads((folder / 'support_ids.json').read_text())
    for seed in range(3):
        previous = set()
        for k in (1, 4, 16):
            key = f'seed_{seed}/shots_{k}'
            ids = support[key]
            check(len(set(ids)) == len(ids) and previous <= set(ids) <= train, key)
            check(Counter(labels[i] for i in ids) == dict.fromkeys(range(37), k), key)
            previous = set(ids)
    return {name: labels[name] for name in split['test_ids']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('reference'))
    parser.add_argument('--data', type=Path, default=Path('reference'))
    parser.add_argument('--details', action='store_true', help='Show all runs grouped by method and shot count')
    args = parser.parse_args()
    test = check_splits(args.data)
    root = args.out
    groups = {}
    predictions = {}
    runs = rows(root / 'results.csv')
    check(len(runs) == 40, 'Expected 39 fitted models and one zero-shot baseline')
    for run in runs:
        method = run['method']
        seed, k = int(run['seed']), int(run['shots'])
        key = (method, seed, k)
        check(key not in predictions, f'Duplicate run {key}')
        if method == 'zero_shot':
            check((seed, k) == (-1, 0), 'Wrong zero-shot row')
            path = root / 'zero_shot_predictions.csv'
        else:
            check(seed in range(3) and k in (1, 4, 16), str(key))
            folder = root / f'seed_{seed}/shots_{k}' / method
            path = folder / 'predictions.csv'
            if method != 'tip':
                history = rows(folder / 'training.csv')
                best = max(history, key=lambda r: float(r['val_accuracy']))
                check(best['epoch'] == run['best_epoch'], f'Wrong epoch for {key}')
            if method in ('tip', 'tip_f'):
                grid = rows(folder / 'search.csv')
                check(len(grid) == 81, f'Incomplete grid for {key}')
                best = max(grid, key=lambda r: float(r['val_accuracy']))
            check(abs(float(best['val_accuracy']) - float(run['val_accuracy'])) < 1e-6,
                  f'Validation score mismatch for {key}')

        records = rows(path)
        truth = {r['image_id']: int(r['true_class']) for r in records}
        check(len(records) == len(test) and truth == test, f'Test ID or label mismatch in {path}')
        pred = {r['image_id']: int(r['pred_class']) for r in records}
        check(all(0 <= c < 37 for c in pred.values()), f'Bad label in {path}')
        predictions[key] = pred
        hits = sum(pred[i] == test[i] for i in test)
        accuracy = hits / len(test)
        check(abs(accuracy - float(run['test_accuracy'])) < 1e-6, f'Accuracy mismatch in {path}')
        if method == 'zero_shot':
            print(f'zero_shot           {accuracy:.2%}')
        else:
            groups.setdefault((method, k), []).append(accuracy)
        if args.details and key == ('gate', 0, 16):
            alpha = [float(r['alpha']) for r in records]
            print(f'Gate weights (16 shots, seed 0) {statistics.mean(alpha):.3f} +/- {statistics.stdev(alpha):.3f}')

    wanted = {(m, k) for m in ('linear', 'tip', 'tip_f') for k in (1, 4, 16)}
    wanted.update((m, k) for m in ('constant_gate', 'gate') for k in (4, 16))
    check(set(groups) == wanted, 'Unexpected experiment groups')
    for row in rows(root / 'summary.csv'):
        method, k = row['method'], int(row['shots'])
        wanted.remove((method, k))
        values = groups[method, k]
        check(len(values) == int(row['seeds']) == 3, 'Missing seed')
        mean, sd = statistics.mean(values), statistics.stdev(values)
        for value, field in [(mean, 'test_mean'), (sd, 'test_std')]:
            check(math.isclose(value, float(row[field]), abs_tol=1e-6), f'{method} {k} {field}')
        if args.details or (k == 16 and method in ('tip', 'tip_f', 'gate')):
            print(f'{method:14} {k:2}-shot {mean:.2%} +/- {sd:.2%}')
    check(not wanted, 'Incomplete summary')
    total = 0
    for seed in range(3):
        dynamic = predictions['gate', seed, 16]
        constant = predictions['constant_gate', seed, 16]
        changed = sum(dynamic[i] != constant[i] for i in test)
        total += changed
        fixed = predictions['tip', seed, 16]
        learned = predictions['tip_f', seed, 16]
        gain = sum(learned[i] == test[i] for i in test) - sum(fixed[i] == test[i] for i in test)
        if args.details:
            print(f'Seed {seed} at 16 shots, gate disagreements {changed}, Tip-F net gain {gain}')
    print(f'Gate disagreement rate {total}/{3 * len(test)} = {total/(3*len(test)):.2%}')
    print('All checks passed.')


if __name__ == '__main__':
    main()
