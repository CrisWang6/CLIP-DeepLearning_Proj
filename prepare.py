"""Download verified inputs and extract frozen CLIP features."""

import argparse
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from src.extract import WEIGHT_URL, WEIGHT_SHA256
from src.pets_split import sha256

PETS_URL = 'https://s3.amazonaws.com/fast-ai-imageclas/oxford-iiit-pet.tgz'
PETS_SHA = '3f1b76957366427dd5c12e3d48488be28dabd99a403bdb2b5100a83b9fd162d4'


def download(path, url, digest):
    if path.exists():
        if sha256(path) != digest:
            raise ValueError(f'Wrong SHA-256 for {path}')
        return
    print('Downloading', path, flush=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / path.name
        with urlopen(url, timeout=120) as response, temp.open('wb') as output:
            shutil.copyfileobj(response, output)
        if sha256(temp) != digest:
            raise ValueError(f'Incomplete or incorrect download from {url}')
        temp.rename(path)


def unpack(archive, raw):
    # Only read the image files and the two split lists.
    with TemporaryDirectory(dir=raw.parent) as temp:
        root = Path(temp) / raw.name
        (root / 'images').mkdir(parents=True)
        (root / 'annotations').mkdir()
        with tarfile.open(archive) as source:
            for item in source:
                path = Path(item.name)
                if not item.isfile() or len(path.parts) != 3 or path.parts[0] != raw.name:
                    continue
                if path.parts[1] == 'images' and path.suffix == '.jpg':
                    target = root / 'images' / path.name
                elif path.parts[1] == 'annotations' and path.name in ('trainval.txt', 'test.txt'):
                    target = root / 'annotations' / path.name
                else:
                    continue
                with source.extractfile(item) as src, target.open('xb') as dst:
                    shutil.copyfileobj(src, dst)
        root.rename(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--workers', default=2, type=int)
    parser.add_argument('--batch-size', default=128, type=int)
    args = parser.parse_args()
    if Path('features').exists():
        parser.error('Features already exist. Use run_project.py or start in a clean folder.')
    data = Path('data')
    data.mkdir(exist_ok=True)
    archive = data / 'oxford-iiit-pet.tgz'
    weights = data / 'ViT-B-32.pt'
    download(archive, PETS_URL, PETS_SHA)
    download(weights, WEIGHT_URL, WEIGHT_SHA256)
    raw = data / 'oxford-iiit-pet'
    if not raw.exists():
        print('Unpacking the dataset', flush=True)
        unpack(archive, raw)
    subprocess.run([sys.executable, '-m', 'src.extract', '--raw', str(raw),
                    '--out', 'features', '--weights', str(weights),
                    '--raw-source', PETS_URL, '--raw-sha256', PETS_SHA,
                    '--device', args.device, '--workers', str(args.workers),
                    '--batch-size', str(args.batch_size)], check=True)


if __name__ == '__main__':
    main()
