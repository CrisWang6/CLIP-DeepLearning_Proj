"""Verify the feature cache and load tensors in the documented order."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import torch

from src.pets_split import CLASS_COUNT, SEEDS, SHOTS, sha256, write_json


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check(condition, path, message):
    if not condition:
        raise ValueError(f'{path}: {message}')


def verify_checksums(root, required):
    checksum_file = root / 'checksums.sha256'
    entries = {}
    for line in checksum_file.read_text(encoding='ascii').splitlines():
        digest, relative = line.split(maxsplit=1)
        path = (root / relative).resolve()
        check(path.is_relative_to(root.resolve()) and relative not in entries, checksum_file,
              f'invalid or repeated path {relative}')
        check(sha256(path) == digest.lower(), path, 'SHA-256 mismatch')
        entries[relative] = digest.lower()
    check(required <= entries.keys(), checksum_file, f'missing hashes for {sorted(required - entries.keys())}')
    return sha256(checksum_file)


def load_pt(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def check_features(value, shape, path, field):
    check(torch.is_tensor(value), path, f'{field} must be a tensor')
    check(tuple(value.shape) == shape and value.dtype == torch.float32, path,
          f'{field} has shape {tuple(value.shape)} and dtype {value.dtype}; expected {shape} float32')
    check(torch.isfinite(value).all(), path, f'{field} contains NaN or Inf')
    error = (torch.linalg.vector_norm(value, dim=-1) - 1).abs().max().item()
    check(error < 1e-3, path, f'{field} max L2 norm error = {error:.6g}')


class Features:
    def __init__(self, root):
        self.root = Path(root)
        required = {'metadata.json', 'class_names.json', 'prompts.json', 'manifest.csv',
                    'split_ids.json', 'text.pt', 'val.pt'}
        self.combinations = [(seed, shots) for seed in SEEDS for shots in SHOTS]
        required.update(self.support_path(seed, shots) for seed, shots in self.combinations)
        required.add('test.pt')
        self.feature_hash = verify_checksums(self.root, required)
        self.metadata = read_json(self.root / 'metadata.json')
        meta = self.metadata
        self.names = read_json(self.root / 'class_names.json')
        check(len(self.names) == len(set(self.names)) == CLASS_COUNT, self.root / 'class_names.json',
              'expected 37 unique names')
        for key, filename in (('class_names_hash', 'class_names.json'), ('split_hash', 'split_ids.json')):
            check(meta[key].lower() == sha256(self.root / filename), self.root / filename, f'{key} mismatch')
        prompts = read_json(self.root / 'prompts.json')
        check(len(prompts) == CLASS_COUNT, self.root / 'prompts.json', 'expected one prompt per class')
        self.dim, self.views = meta['D'], meta['V']
        check(meta['backbone'] == 'ViT-B/32' and self.dim == 512 and self.views > 0, self.root / 'metadata.json',
              f'expected ViT-B/32 with D=512 and at least one view; got {meta["backbone"]}, D={self.dim}, V={self.views}')
        check(meta.get('text_scale', 100) == 100, self.root / 'metadata.json', 'expected text scale 100')
        self.splits = read_json(self.root / 'split_ids.json')
        self.labels = self._validate_manifest()
        path = self.root / 'text.pt'
        self.text = load_pt(path)['features']
        check_features(self.text, (CLASS_COUNT, self.dim), path, 'features')
        self.val = self._load_eval('val')
        self.zero_shot_val = (100.0 * (self.val['features'] @ self.text.T)).argmax(1).eq(
            self.val['labels']).float().mean().item()
        expected = meta.get('zero_shot_val_accuracy')
        if expected is not None:
            check(abs(self.zero_shot_val - expected) < 1e-6, self.root / 'val.pt',
                  f'zero-shot accuracy {self.zero_shot_val} does not match {expected}')

    @staticmethod
    def support_path(seed, shots):
        return f'support/seed_{seed}/shots_{shots}.pt'

    def _validate_manifest(self):
        path = self.root / 'manifest.csv'
        labels, groups = {}, {split: set() for split in ('train_pool', 'val', 'test')}
        seen_rows = set()
        with path.open(newline='', encoding='utf-8-sig') as stream:
            for row in csv.DictReader(stream):
                image, split, label = row['image_id'], row['split'], int(row['class_id'])
                view = row.get('view_id')
                check(split in groups and 0 <= label < CLASS_COUNT and (image, view) not in seen_rows,
                      path, f'invalid or repeated row {row}')
                if image in labels:
                    check(view and image in groups[split] and labels[image] == label, path,
                          f'inconsistent view row {row}')
                seen_rows.add((image, view))
                labels[image] = label
                groups[split].add(image)
        for split, images in groups.items():
            ids = self.splits[f'{split}_ids']
            check(len(ids) == len(images) and set(ids) == images, path,
                  f'{split} IDs differ from split_ids.json')
        self.train_pool = groups['train_pool']
        return labels

    def _check_rows(self, batch, path):
        ids, labels = batch['image_ids'], batch['labels']
        check(len(ids) > 0 and len(set(ids)) == len(ids), path, 'expected unique image_ids')
        check(torch.is_tensor(labels) and labels.shape == (len(ids),) and labels.dtype == torch.int64,
              path, f'invalid labels shape/dtype: {getattr(labels, "shape", None)}, {getattr(labels, "dtype", None)}')
        check(labels.tolist() == [self.labels.get(image) for image in ids], path,
              'image IDs and labels do not match manifest.csv')
        return ids

    def _load_eval(self, split):
        path = self.root / f'{split}.pt'
        batch = load_pt(path)
        ids = self._check_rows(batch, path)
        check(set(ids) == set(self.splits[f'{split}_ids']), path, f'features differ from the {split} split')
        check_features(batch['features'], (len(ids), self.dim), path, 'features')
        return batch

    def test(self):
        return self._load_eval('test')

    def support(self, seed, shots):
        path = self.root / self.support_path(seed, shots)
        batch = load_pt(path)
        ids = self._check_rows(batch, path)
        count = CLASS_COUNT * shots
        check(batch['shots'] == shots and batch['support_seed'] == seed and isinstance(batch['view_seed'], int),
              path, 'invalid shots, support_seed or view_seed')
        check(len(ids) == count and Counter(batch['labels'].tolist()) == dict.fromkeys(range(CLASS_COUNT), shots),
              path, f'expected {shots} images per class, {count} total')
        check(set(ids) <= self.train_pool, path, 'support includes an ID outside the training pool')
        check_features(batch['cache_keys'], (count, self.dim), path, 'cache_keys')
        check_features(batch['train_views'], (count, self.views, self.dim), path, 'train_views')
        return batch

    def validate(self):
        previous = {}
        counts = {}
        for seed, shots in self.combinations:
            ids = set(self.support(seed, shots)['image_ids'])
            check(previous.get(seed, set()) <= ids, self.root / self.support_path(seed, shots),
                  'support sets for a seed must be nested')
            previous[seed] = ids
            counts[f'seed_{seed}/shots_{shots}'] = len(ids)
        return {'source': str(self.root.resolve()), 'schema_version': self.metadata['schema_version'],
                'feature_hash': self.feature_hash, 'D': self.dim, 'V': self.views,
                'counts': {key: len(self.splits[key]) for key in ('train_pool_ids', 'val_ids', 'test_ids')},
                'support_counts': counts, 'zero_shot_val_accuracy': self.zero_shot_val,
                'declared_zero_shot_checked': 'zero_shot_val_accuracy' in self.metadata}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    report = Features(args.data).validate()
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.report, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
