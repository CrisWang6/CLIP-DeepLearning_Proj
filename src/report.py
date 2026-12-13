"""Make result tables, plots and error counts."""

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

from src.experiment import write_csv

NAMES = {'zero_shot': 'Zero-shot', 'linear': 'Linear probe', 'tip': 'Tip-Adapter',
         'tip_f': 'Tip-Adapter-F', 'gate': 'Dynamic gate', 'constant_gate': 'Constant gate'}


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def summarize(root):
    rows = read_csv(root / 'results.csv')
    summary = []
    for method in ('linear', 'tip', 'tip_f', 'constant_gate', 'gate'):
        for shots in (1, 4, 16):
            group = []
            for row in rows:
                if row['method'] == method and int(row['shots']) == shots:
                    group.append(row)
            if not group:
                continue
            test_values = []
            val_values = []
            times = []
            for row in group:
                test_values.append(float(row['test_accuracy']))
                val_values.append(float(row['val_accuracy']))
                times.append(float(row['train_seconds']))
            summary.append({'method': method, 'shots': shots, 'seeds': len(group),
                            'test_mean': statistics.mean(test_values), 'test_std': statistics.stdev(test_values),
                            'val_mean': statistics.mean(val_values), 'train_seconds_mean': statistics.mean(times)})
    write_csv(root / 'summary.csv', summary)
    return rows, summary


def plot_accuracy(root, summary, zero_accuracy):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for method in ('linear', 'tip', 'tip_f', 'constant_gate', 'gate'):
        group = []
        for row in summary:
            if row['method'] == method:
                group.append(row)
        x = [row['shots'] for row in group]
        y = [row['test_mean'] * 100 for row in group]
        error = [row['test_std'] * 100 for row in group]
        ax.errorbar(x, y, yerr=error, marker='o', capsize=3, label=NAMES[method])
    ax.axhline(zero_accuracy * 100, color='gray', linestyle='--', label='Zero-shot')
    ax.set_xticks([1, 4, 16])
    ax.set_xlabel('Labeled images per class')
    ax.set_ylabel('Test accuracy (%)')
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(root / 'accuracy.png', dpi=180)
    plt.close(fig)


def analyze_errors(root, class_names):
    changes = []
    class_rows = []
    confusion = Counter()
    for seed in (0, 1, 2):
        folder = root / f'seed_{seed}' / 'shots_16'
        baseline = read_csv(folder / 'tip' / 'predictions.csv')
        for method in ('tip_f', 'gate', 'constant_gate'):
            predictions = read_csv(folder / method / 'predictions.csv')
            fixed, broken = 0, 0
            for base, row in zip(baseline, predictions):
                if base['image_id'] != row['image_id']:
                    raise ValueError('Prediction IDs differ.')
                target = int(row['true_class'])
                prediction = int(row['pred_class'])
                base_correct = base['pred_class'] == base['true_class']
                new_correct = prediction == target
                fixed += int(new_correct and not base_correct)
                broken += int(base_correct and not new_correct)
                if method == 'tip_f' and seed == 0 and not new_correct:
                    confusion[class_names[target], class_names[prediction]] += 1
            changes.append({'seed': seed, 'shots': 16, 'method': method,
                            'fixed_vs_tip': fixed, 'broken_vs_tip': broken, 'net': fixed - broken})
        predictions = read_csv(folder / 'tip_f' / 'predictions.csv')
        for class_id, name in enumerate(class_names):
            group = [row for row in predictions if int(row['true_class']) == class_id]
            hits = sum(row['true_class'] == row['pred_class'] for row in group)
            class_rows.append({'seed': seed, 'class_name': name, 'total': len(group), 'correct': hits,
                               'accuracy': hits / len(group)})
    write_csv(root / 'prediction_changes.csv', changes)
    write_csv(root / 'class_accuracy.csv', class_rows)
    mistakes = []
    for (true_name, predicted_name), count in confusion.most_common(10):
        mistakes.append({'true_class': true_name, 'predicted_class': predicted_name, 'count': count})
    write_csv(root / 'top_confusions.csv', mistakes)
    return mistakes


def plot_examples(root, raw, class_names):
    rows = read_csv(root / 'seed_0/shots_16/tip_f/predictions.csv')
    corrected, broken = [], []
    for row in rows:
        if row['pred_class'] == row['true_class'] and row['zero_shot_class'] != row['true_class']:
            corrected.append(row)
        if row['pred_class'] != row['true_class'] and row['zero_shot_class'] == row['true_class']:
            broken.append(row)
    selected = corrected[:3] + broken[:3]
    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    for ax, row in zip(axes.flat, selected):
        with Image.open(raw / row['image_id']) as image:
            ax.imshow(image.convert('RGB'))
        true_name = class_names[int(row['true_class'])].replace('_', ' ')
        predicted = class_names[int(row['pred_class'])].replace('_', ' ')
        zero = class_names[int(row['zero_shot_class'])].replace('_', ' ')
        ax.set_title(f'True: {true_name}\nZero: {zero}\nTip-F: {predicted}', fontsize=9)
        ax.axis('off')
    fig.suptitle('16-shot seed 0: corrected (top) and newly wrong (bottom)', fontsize=12)
    fig.tight_layout()
    fig.savefig(root / 'examples.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/reproduce'))
    parser.add_argument('--data', type=Path, default=Path('features'))
    parser.add_argument('--raw', type=Path, default=Path('data/oxford-iiit-pet'))
    args = parser.parse_args()
    rows, summary = summarize(args.out)
    zero = float(rows[0]['test_accuracy'])
    class_names = json.loads((args.data / 'class_names.json').read_text(encoding='utf-8'))
    plot_accuracy(args.out, summary, zero)
    analyze_errors(args.out, class_names)
    plot_examples(args.out, args.raw, class_names)
    print(f'Zero-shot {zero:.2%}')
    print('16 shots per breed, mean of 3 runs')
    for row in summary:
        if row['shots'] == 16 and row['method'] in ('tip', 'tip_f', 'gate'):
            print(f"{NAMES[row['method']]} {row['test_mean']:.2%}")
    print('Full table:', args.out / 'summary.csv')


if __name__ == '__main__':
    main()
