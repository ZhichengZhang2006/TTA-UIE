import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from .data import Pairs
from .model import sample_eta, water_degrade


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default='manifests/v2/manifest.csv')
    parser.add_argument('--output', default='results/v2/synthetic_preview.png')
    args = parser.parse_args()
    torch.manual_seed(2026)
    dataset = Pairs(args.manifest, 'train', 160)
    indices = {}
    for index, row in enumerate(dataset.rows):
        indices.setdefault(row['dataset'], index)
    canvas = Image.new('RGB', (640, 180 * len(indices)), 'white')
    draw = ImageDraw.Draw(canvas)
    for line, (domain, index) in enumerate(sorted(indices.items())):
        image, target, *_ = dataset[index]
        first = water_degrade(target[None], sample_eta(1, 'cpu', target.dtype))[0]
        second = water_degrade(target[None], sample_eta(1, 'cpu', target.dtype))[0]
        for column, value in enumerate([image, target, first, second]):
            pixels = value.permute(1, 2, 0).mul(255).round().byte().numpy()
            canvas.paste(Image.fromarray(pixels), (160 * column, 180 * line + 20))
        draw.text((0, 180 * line), domain + ': input | reference | synthetic A | synthetic B', fill='black')
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)


if __name__ == '__main__':
    main()
