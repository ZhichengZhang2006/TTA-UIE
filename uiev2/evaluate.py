import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from .data import Pairs
from .model import PRUIEV2
from .train import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--manifest')
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--output', required=True)
    parser.add_argument('--input')
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--lpips', action='store_true')
    parser.add_argument('--lpips-network', choices=['alex', 'vgg'], default='alex')
    parser.add_argument('--weights', choices=['auto', 'model', 'ema'], default='auto')
    args = parser.parse_args()
    device = torch.device(args.device)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = state['config']
    model = PRUIEV2(config['base'], config['water_dim'], config['rank']).to(device).eval()
    weights = state.get('ema', state['model']) if args.weights == 'auto' else state[args.weights]
    model.load_state_dict(weights)
    if args.input:
        with Image.open(args.input) as handle:
            image = handle.convert('RGB')
        value = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
        with torch.inference_mode():
            prediction = model(value)['output'].clamp(0, 1)
        pixels = prediction[0].permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels).save(args.output)
    else:
        dataset = Pairs(args.manifest or config['manifest'], args.split, args.size)
        loader = DataLoader(dataset, batch_size=1, num_workers=4)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        metrics = {}
        if args.lpips:
            import os
            os.environ.setdefault('TORCH_HOME', '/home/user/.cache/torch')
            import pyiqa
            variant = 'lpips-vgg' if args.lpips_network == 'vgg' else 'lpips'
            metrics['lpips'] = pyiqa.create_metric(variant, device=device)
            with torch.inference_mode():
                probe = torch.zeros(1, 3, 64, 64, device=device)
                if abs(float(metrics['lpips'](probe, probe).mean())) > 1e-6:
                    raise AssertionError('LPIPS identity check failed')
        scores = evaluate(model, loader, device, args.output, metrics)
        if args.lpips:
            scores['lpips_variant'] = variant
            scores['metric_device'] = str(device)
        Path(args.output).with_suffix('.json').write_text(json.dumps(scores, indent=2), encoding='utf-8')
        print(json.dumps(scores, indent=2))


if __name__ == '__main__':
    main()
