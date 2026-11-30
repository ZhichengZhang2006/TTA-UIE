import argparse
import json
import time
from pathlib import Path

import torch

from .model import PRUIEV2, rec_loss, water_degrade, sample_eta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='results/v2/resource_probe.json')
    args = parser.parse_args()
    torch.set_num_threads(4)
    records = []
    for base in [32, 40]:
        for crop, micro in [(256, 4), (384, 2), (512, 1)]:
            model = PRUIEV2(base).cuda().train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
            image = torch.rand(micro, 3, crop, crop, device='cuda')
            target = torch.rand_like(image)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.time()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                result = model(image)
                real_loss = rec_loss(result['output'].float(), target)
            real_loss.backward()
            del result
            with torch.autocast('cuda', dtype=torch.bfloat16):
                first = model(water_degrade(target, sample_eta(micro, 'cuda', target.dtype)))
                second = model(water_degrade(target, sample_eta(micro, 'cuda', target.dtype)))
                loss = .5 * (rec_loss(first['output'].float(), target) + rec_loss(second['output'].float(), target))
                loss = loss + .05 * (first['content'] - second['content']).abs().mean()
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
            elapsed = time.time() - started
            record = dict(base=base, crop=crop, micro=micro, micro_seconds=elapsed,
                          projected_update_seconds=elapsed * 32 / micro,
                          peak_vram=torch.cuda.max_memory_allocated())
            print(json.dumps(record), flush=True)
            records.append(record)
            del model, optimizer, image, target, first, second, loss, real_loss
            torch.cuda.empty_cache()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(records, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
