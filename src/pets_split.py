"""Build the fixed Oxford-IIIT Pets split and nested support sets."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

SEEDS = (0, 1, 2)
SHOTS = (1, 4, 16)
CLASS_COUNT = 37
TEMPLATE = 'a photo of a {breed}, a type of pet.'


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_annotations(root, name):
    entries = {}
    for line in (root / 'annotations' / f'{name}.txt').read_text(encoding='utf-8').splitlines():
        if not line or line.startswith('#'):
            continue
        stem, breed_id, *_ = line.split()
        image_id = f'images/{stem}.jpg'
        if image_id in entries or not (root / image_id).is_file():
            raise ValueError(f'{name}: missing or duplicate image {image_id}')
        # Oxford numbers breeds from 1. The first column in our scores is 0.
        entries[image_id] = int(breed_id) - 1
    return entries


def prepare_split(root, split_seed):
    trainval = read_annotations(root, 'trainval')
    test = read_annotations(root, 'test')
    expected_classes = set(range(CLASS_COUNT))
    if trainval.keys() & test.keys() or set(trainval.values()) != expected_classes or set(test.values()) != expected_classes:
        raise ValueError('The official annotation lists overlap or have invalid classes')
    labels = trainval | test
    names_by_class = [set() for _ in expected_classes]
    for image_id, label in labels.items():
        names_by_class[label].add(Path(image_id).stem.rsplit('_', 1)[0].lower())
    if any(len(names) != 1 for names in names_by_class):
        raise ValueError('Inconsistent annotation class IDs')
    names = [next(iter(names)) for names in names_by_class]
    train_by_class = [[] for _ in names]
    for image_id, label in sorted(trainval.items()):
        train_by_class[label].append(image_id)
    rng = random.Random(split_seed)
    pools, validation = [], []
    for images in train_by_class:
        rng.shuffle(images)
        if len(images) < 20 + max(SHOTS):
            raise ValueError('A class has insufficient images for validation and support')
        # Set these aside before drawing any of the few-shot examples.
        validation.extend(images[:20])
        pools.append(sorted(images[20:]))
    splits = {
        'train_pool_ids': sorted(image for pool in pools for image in pool),
        'val_ids': sorted(validation),
        'test_ids': sorted(test),
        'split_seed': split_seed,
    }
    supports = {}
    for seed in SEEDS:
        rng = random.Random(seed)
        # Draw once. The 4-shot set should include the photo we used for 1-shot.
        picks = [rng.sample(pool, k=max(SHOTS)) for pool in pools]
        for shots in SHOTS:
            ids = []
            for breed in picks:
                ids.extend(breed[:shots])
            supports[seed, shots] = ids
    return names, labels, splits, supports


def export_split(output, names, labels, splits, supports):
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'class_names.json', names)
    write_json(output / 'prompts.json', [TEMPLATE.format(breed=name.replace('_', ' ')) for name in names])
    write_json(output / 'split_ids.json', splits)
    with (output / 'manifest.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('image_id', 'relative_path', 'class_id', 'split'))
        for split in ('train_pool', 'val', 'test'):
            for image in splits[f'{split}_ids']:
                writer.writerow((image, image, labels[image], split))
    write_json(output / 'support_ids.json', {
        f'seed_{seed}/shots_{shots}': ids for (seed, shots), ids in supports.items()
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split-seed', type=int, default=42)
    args = parser.parse_args()
    names, labels, splits, supports = prepare_split(args.raw, args.split_seed)
    if args.out.exists():
        parser.error(f'Output already exists: {args.out}')
    export_split(args.out, names, labels, splits, supports)
    print({name: len(ids) for name, ids in splits.items() if name.endswith('_ids')})
    for key, ids in supports.items():
        print(key, len(ids), 'images;', sorted(set(Counter(labels[image] for image in ids).values())), 'per class')


if __name__ == '__main__':
    main()
