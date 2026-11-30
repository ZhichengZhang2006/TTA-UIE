import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from .data import Pairs
from .model import PRUIEV2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='results/v2/pilot_B300')
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = Path(args.run)
    state = torch.load(root / 'best.pt', map_location='cpu', weights_only=False)
    config = state['config']
    model = PRUIEV2(config['base'], config['water_dim'], config['rank']).eval()
    model.load_state_dict(state['model'])
    data = Pairs(config['manifest'], 'test', 256)
    selected = []
    for name in sorted({row['dataset'] for row in data.rows}):
        indices = [index for index, row in enumerate(data.rows) if row['dataset'] == name]
        selected.extend((name, indices[index]) for index in [0, len(indices) // 2])
    canvas = Image.new('RGB', (768, 276 * len(selected)), 'white')
    draw = ImageDraw.Draw(canvas)
    for line, (name, index) in enumerate(selected):
        image, reference, image_id, *_ = data[index]
        with torch.inference_mode():
            output = model(image[None])['output'][0].clamp(0, 1)
        for column, value in enumerate([image, reference, output]):
            pixels = value.permute(1, 2, 0).mul(255).round().byte().numpy()
            canvas.paste(Image.fromarray(pixels), (256 * column, 276 * line + 20))
        draw.text((0, 276 * line), f'{name} {image_id}: input | reference | pilot EMA', fill='black')
    canvas.save(root / 'gallery.png')


if __name__ == '__main__':
    main()
