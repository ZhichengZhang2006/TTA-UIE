import json
import os
from pathlib import Path

os.environ.setdefault('TORCH_HOME', '/home/user/.cache/torch')

import torch
import pyiqa


def main():
    torch.set_num_threads(2)
    metric = pyiqa.create_metric('lpips-vgg', device='cpu')
    image = torch.rand(1, 3, 64, 64)
    with torch.inference_mode():
        score = float(metric(image, image).mean())
    if abs(score) > 1e-6:
        raise AssertionError(score)
    result = dict(pyiqa=pyiqa.__version__, variant='lpips-vgg', identical_score=score,
                  range='RGB float [0,1], pyiqa internal normalization', device='CPU')
    Path('results/v2/lpips_probe.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
