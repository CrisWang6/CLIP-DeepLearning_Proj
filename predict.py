"""Predict the breed of one image using a saved model."""

import argparse
import json
from pathlib import Path

import clip
import torch
from PIL import Image

from src.data_io import Features, load_pt
from src.project import predict
from src.pets_split import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--method', choices=['linear', 'tip', 'tip_f', 'gate', 'constant_gate'], default='tip_f')
    parser.add_argument('--seed', type=int, choices=[0, 1, 2], default=0)
    parser.add_argument('--shots', type=int, choices=[1, 4, 16], default=16)
    parser.add_argument('--out', type=Path, default=Path('results/reproduce'))
    parser.add_argument('--data', type=Path, default=Path('features'))
    parser.add_argument('--weights', type=Path,
                        default=Path('data/ViT-B-32.pt'))
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.shots == 1 and args.method in ('gate', 'constant_gate'):
        parser.error('The gates need at least four shots.')
    torch.set_num_threads(6)
    data = Features(args.data)
    if sha256(args.weights) != data.metadata['weights_sha256']:
        raise ValueError('The CLIP weights do not match the saved features.')
    device = torch.device(args.device)
    config = json.loads((args.out / 'config.json').read_text(encoding='utf-8'))
    if config['data_hash'] != data.feature_hash:
        raise ValueError('These features do not match the training run.')
    checkpoint_file = args.out / f'seed_{args.seed}' / f'shots_{args.shots}' / args.method / 'model.pt'
    checkpoint = load_pt(checkpoint_file)
    model, preprocess = clip.load(str(args.weights), device=device)
    model.eval()
    # Use the same image processing as the feature extraction step.
    with Image.open(args.image) as image:
        pixels = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        features = model.encode_image(pixels).float()
        features = torch.nn.functional.normalize(features, dim=1)
        scores, _, _ = predict(checkpoint, args.method, features, data.support(args.seed, args.shots),
                                data.text.to(device), device)
    top_classes = scores[0].topk(3).indices.tolist()
    for index, class_id in enumerate(top_classes):
        print(f'{index + 1}. {data.names[class_id].replace("_", " ")}')


if __name__ == '__main__':
    main()
