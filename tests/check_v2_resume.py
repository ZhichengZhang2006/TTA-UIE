import json
import subprocess
import sys
from pathlib import Path

import torch


def main():
    root = Path('results/v2/checks_deterministic')
    base = [sys.executable, '-m', 'uiev2.train', '--config', 'configs/pr_uie_v2_sanity.json', '--eval-limit', '10']
    subprocess.run(base + ['--run-dir', str(root / 'split'), '--stop-after', '3'], check=True)
    subprocess.run(base + ['--run-dir', str(root / 'split'), '--resume'], check=True)
    subprocess.run(base + ['--run-dir', str(root / 'continuous')], check=True)
    split = torch.load(root / 'split/latest.pt', map_location='cpu', weights_only=False)
    continuous = torch.load(root / 'continuous/latest.pt', map_location='cpu', weights_only=False)
    errors = {name: max(float((value - continuous[name][key]).abs().max())
                       for key, value in split[name].items()) for name in ['model', 'ema']}
    if max(errors.values()) > 1e-5:
        raise AssertionError(errors)
    (root / 'resume_check.json').write_text(json.dumps(dict(step=split['step'], max_errors=errors)), encoding='utf-8')
    print(json.dumps(errors))


if __name__ == '__main__':
    main()
