import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from prtta.model import build_model
from .data import Pairs
from .train import evaluate


class Identity(nn.Module):
    def forward(self, image):
        return {'output': image}


class Legacy(nn.Module):
    def __init__(self, checkpoint, device):
        super().__init__()
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        self.model = build_model(state['config'], device)
        self.model.load_state_dict(state['model'])

    def forward(self, image):
        return {'output': self.model(image)}


def main():
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default='manifests/v2/manifest.csv')
    parser.add_argument('--split', default='test', choices=['test', 'val'])
    parser.add_argument('--legacy-checkpoint')
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    model = Legacy(args.legacy_checkpoint, device) if args.legacy_checkpoint else Identity()
    loader = DataLoader(Pairs(args.manifest, args.split, 256), batch_size=4, num_workers=2)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result = evaluate(model.eval(), loader, device, args.output)
    Path(args.output).with_suffix('.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
