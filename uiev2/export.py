import argparse
import json
from pathlib import Path

import torch
from torch import nn
from .model import PRUIEV2


class Inference(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network.eval()

    def forward(self, image):
        return self.network(image)['output'].clamp(0, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = state['config']
    model = PRUIEV2(config['base'], config['water_dim'], config['rank']).eval()
    model.load_state_dict(state.get('ema', state['model']))
    train_parameters = sum(value.numel() for value in model.parameters())
    del model.condition
    del model.content
    wrapper = Inference(model).eval()
    with torch.inference_mode():
        example = torch.rand(1, 3, 64, 80)
        exported = torch.jit.freeze(torch.jit.trace(wrapper, example))
        for shape in [(1, 3, 64, 80), (1, 3, 71, 99)]:
            image = torch.rand(shape)
            if not torch.allclose(wrapper(image), exported(image), atol=1e-5, rtol=1e-5):
                raise AssertionError('Export parity failed')
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    exported.save(args.output)
    Path(args.output).with_suffix('.json').write_text(json.dumps(dict(
        training_parameters=train_parameters, deployment_parameters=sum(value.numel() for value in model.parameters()),
        config=config, input='float32 sRGB NCHW [0,1]', output='clipped RGB',
        parity='two shapes, atol/rtol 1e-5')), encoding='utf-8')


if __name__ == '__main__':
    main()
