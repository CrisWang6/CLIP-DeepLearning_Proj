"""Extract frozen OpenAI CLIP features and save the feature cache."""

import argparse
import hashlib
import platform
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import clip
import PIL
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.pets_split import TEMPLATE, export_split, prepare_split, sha256, write_json

BACKBONE = 'ViT-B/32'
WEIGHT_SHA256 = '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
WEIGHT_URL = f'https://openaipublic.azureedge.net/clip/models/{WEIGHT_SHA256}/ViT-B-32.pt'
CLIP_REVISION = 'd05afc436d78f1c48dc0dbf8e5980a9d471f35f6'
VIEW_COUNT = 10
VIEW_SEED = 2026


class ImageViews(Dataset):
    def __init__(self, root, ids, preprocess, augmented):
        self.root = root
        self.ids = ids
        self.preprocess = preprocess
        self.augmented = augmented
        self.views = VIEW_COUNT if augmented else 1

    def __len__(self):
        return len(self.ids) * self.views

    def __getitem__(self, index):
        row, view = divmod(index, self.views)
        image_id = self.ids[row]
        try:
            with Image.open(self.root / image_id) as image:
                if not self.augmented:
                    return self.preprocess(image)
                # If a photo shows up in two runs, give it the same ten crops.
                seed = f'{VIEW_SEED}|{image_id}|{view}'.encode('utf-8')
                seed = int.from_bytes(hashlib.sha256(seed).digest()[:8], 'big')
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(seed)
                    return self.preprocess(image.convert('RGB'))
        except OSError as error:
            raise RuntimeError(f'Cannot decode {image_id}: {error}') from error


@torch.inference_mode()
def encode_images(model, dataset, args, label):
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                        pin_memory=args.device.type == 'cuda')
    result = []
    for index, images in enumerate(loader, 1):
        result.append(model.encode_image(images.to(args.device, non_blocking=True)).float().cpu())
        if index % 20 == 0 or index == len(loader):
            print(f'{label}: {min(index * args.batch_size, len(dataset))}/{len(dataset)}', flush=True)
    return torch.cat(result)


def pack(features, ids, labels):
    return {'features': features, 'labels': torch.tensor([labels[image] for image in ids]),
            'image_ids': ids}


def extract(args, output):
    start = time.perf_counter()
    names, labels, splits, supports = prepare_split(args.raw, args.split_seed)
    export_split(output, names, labels, splits, supports)
    model, preprocess = clip.load(str(args.weights), device=args.device, jit=False)
    model.eval().requires_grad_(False)
    size = model.visual.input_resolution
    augment = transforms.Compose([
        transforms.RandomResizedCrop(size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        preprocess.transforms[-1],
    ])
    # Turn names like "egyptian_mau" into words before passing them to CLIP.
    prompts = []
    for name in names:
        breed = name.replace('_', ' ')
        prompts.append(TEMPLATE.format(breed=breed))
    with torch.inference_mode():
        text = F.normalize(model.encode_text(clip.tokenize(prompts).to(args.device)).float()).cpu()
    torch.save({'features': text}, output / 'text.pt')

    val_ids, test_ids = splits['val_ids'], splits['test_ids']
    eval_views = ImageViews(args.raw, val_ids + test_ids, preprocess, augmented=False)
    eval_features = F.normalize(encode_images(model, eval_views, args, 'val/test'))
    val = pack(eval_features[:len(val_ids)].clone(), val_ids, labels)
    torch.save(val, output / 'val.pt')
    torch.save(pack(eval_features[len(val_ids):].clone(), test_ids, labels), output / 'test.pt')

    support_ids = sorted(set().union(*supports.values()))
    training_views = ImageViews(args.raw, support_ids, augment, augmented=True)
    raw = encode_images(model, training_views, args, 'support views').view(len(support_ids), VIEW_COUNT, -1)
    # One photo gets one key. Average the raw features first, then normalize.
    keys = F.normalize(raw.mean(dim=1))
    # Keep the individual crops too. Tip-F picks one per photo each epoch.
    views = F.normalize(raw, dim=-1)
    rows = {image_id: row for row, image_id in enumerate(support_ids)}
    for (seed, shots), ids in supports.items():
        indices = [rows[image] for image in ids]
        folder = output / 'support' / f'seed_{seed}'
        folder.mkdir(parents=True, exist_ok=True)
        torch.save({'cache_keys': keys[indices], 'train_views': views[indices],
                    'labels': torch.tensor([labels[image] for image in ids]), 'image_ids': ids,
                    'shots': shots, 'support_seed': seed, 'view_seed': VIEW_SEED},
                   folder / f'shots_{shots}.pt')

    write_json(output / 'metadata.json', {
        'schema_version': 1, 'dataset': 'Oxford-IIIT Pets', 'backbone': BACKBONE,
        'raw_source': args.raw_source, 'raw_sha256': args.raw_sha256,
        'official_annotation_sha256': {
            name: sha256(args.raw / 'annotations' / f'{name}.txt') for name in ('trainval', 'test')
        },
        'weights_source': WEIGHT_URL, 'weights_sha256': WEIGHT_SHA256,
        'D': text.shape[1], 'V': VIEW_COUNT, 'view_seed': VIEW_SEED,
        'class_names_hash': sha256(output / 'class_names.json'),
        'split_hash': sha256(output / 'split_ids.json'),
        'prompt_template': TEMPLATE, 'text_scale': 100,
        'preprocessing': repr(preprocess), 'augmentation': repr(augment),
        'cache_keys': 'mean raw encodings over views, then L2 normalize',
        'views': 'image-ID- and view-index-seeded; reused if an image occurs in multiple support sets',
        'split_algorithm': 'official IDs, sorted per class, Python random shuffle (val) / sample (support)',
        'encoder_dtype': str(model.dtype), 'device': str(args.device),
        'gpu': torch.cuda.get_device_name(args.device) if args.device.type == 'cuda' else None,
        'versions': {'python': platform.python_version(), 'torch': torch.__version__,
                     'torchvision': torchvision.__version__, 'pillow': PIL.__version__,
                     'clip': version('clip'), 'clip_revision': CLIP_REVISION, 'cuda': torch.version.cuda},
        'zero_shot_val_accuracy': (100.0 * (val['features'] @ text.T)).argmax(1).eq(val['labels']).float().mean().item(),
        'unique_support_images': len(support_ids), 'extraction_seconds': time.perf_counter() - start,
    })
    files = sorted(path for path in output.rglob('*') if path.is_file())
    (output / 'checksums.sha256').write_text(''.join(
        f'{sha256(path)}  {path.relative_to(output).as_posix()}\n' for path in files
    ), encoding='ascii')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--raw-source', required=True)
    parser.add_argument('--raw-sha256', required=True)
    parser.add_argument('--split-seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--device', type=torch.device, default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.out.exists():
        parser.error(f'Output already exists: {args.out}')
    if sha256(args.weights) != WEIGHT_SHA256:
        parser.error(f'CLIP weights failed SHA-256 verification: {args.weights}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=f'.{args.out.name}-') as temporary:
        staged = Path(temporary) / 'ready'
        extract(args, staged)
        staged.rename(args.out)
    print(f'Feature cache saved at {args.out.resolve()}', flush=True)


if __name__ == '__main__':
    main()
