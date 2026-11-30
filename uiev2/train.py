import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from prtta.metrics import SSIM, psnr
from .data import DomainSampler, Pairs
from .model import PRUIEV2, chroma_tv, norm_feat, rec_loss, sample_eta, water_degrade
from torch.nn import functional as F


def atomic_save(path, state):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])


@torch.no_grad()
def evaluate(model, loader, device, csv_path=None, extra_metrics=None):
    model.eval()
    metric = SSIM().to(device)
    records = []
    for image, reference, ids, groups, domains in loader:
        image, reference = image.to(device), reference.to(device)
        output = model(image)['output'].clamp(0, 1)
        scores, similarities = psnr(output, reference).tolist(), metric(output, reference).tolist()
        for index, image_id in enumerate(ids):
            record = dict(image_id=image_id, group_id=groups[index], dataset=domains[index],
                          psnr=scores[index], ssim=similarities[index])
            for name, measure in (extra_metrics or {}).items():
                record[name] = float(measure(output[index:index+1], reference[index:index+1]).mean())
            records.append(record)
    if csv_path:
        with open(csv_path, 'w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    domain_scores = {}
    for domain in sorted({row['dataset'] for row in records}):
        values = [row for row in records if row['dataset'] == domain]
        domain_scores[domain] = dict(psnr=float(np.mean([row['psnr'] for row in values])),
                                    ssim=float(np.mean([row['ssim'] for row in values])), n=len(values),
                                    groups=len({row['group_id'] for row in values}))
        for name in extra_metrics or {}:
            domain_scores[domain][name] = float(np.mean([row[name] for row in values]))
    return dict(domains=domain_scores,
                macro_psnr=float(np.mean([row['psnr'] for row in domain_scores.values()])),
                macro_ssim=float(np.mean([row['ssim'] for row in domain_scores.values()])))


def fit(config, directory, resume=False, stop_after=None, eval_limit=None):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(4)
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    torch.cuda.manual_seed_all(config['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    device = torch.device('cuda')
    if config['precision'] == 'bf16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('Requested BF16 is unavailable')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest_sha = hashlib.sha256(Path(config['manifest']).read_bytes()).hexdigest()
    model = PRUIEV2(config['base'], config['water_dim'], config['rank']).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], betas=config['betas'],
                                 weight_decay=config['weight_decay'])
    start, best = 0, -math.inf
    latest = directory / 'latest.pt'
    if resume:
        state = torch.load(latest, map_location='cpu', weights_only=False)
        if (state['config'] != config or state['manifest_sha256'] != manifest_sha
                or state.get('eval_limit') != eval_limit):
            raise ValueError('Resume config or manifest changed')
        model.load_state_dict(state['model'])
        ema.load_state_dict(state['ema'])
        optimizer.load_state_dict(state['optimizer'])
        start, best = state['step'], state['best']
        restore_rng(state['rng'])
    elif latest.exists():
        raise FileExistsError('Run exists; use --resume')
    elif config.get('init_checkpoint'):
        state = torch.load(config['init_checkpoint'], map_location='cpu', weights_only=False)
        model.load_state_dict(state.get('ema', state['model']))
        ema.load_state_dict(model.state_dict())
    val_data = Pairs(config['manifest'], 'val', config['eval_size'])
    if eval_limit:
        val_data.rows = val_data.rows[:eval_limit]
    val_loader = DataLoader(val_data, batch_size=config['eval_batch'], num_workers=config['workers'],
                            pin_memory=True, generator=torch.Generator().manual_seed(config['seed']))
    metadata = dict(config=config, manifest_sha256=manifest_sha,
                    parameters=sum(parameter.numel() for parameter in model.parameters()),
                    device=torch.cuda.get_device_name(), torch=torch.__version__,
                    pid=os.getpid(), start_step=start, eval_limit=eval_limit,
                    metrics='FP32 RGB clipped, fixed bilinear eval_size; val selects checkpoint')
    (directory / 'run.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    end = min(config['updates'], start + stop_after) if stop_after else config['updates']
    segment = None
    loader = None
    started = time.time()

    def save(step):
        atomic_save(latest, dict(model=model.state_dict(), ema=ema.state_dict(),
                    optimizer=optimizer.state_dict(), step=step, best=best, rng=rng_state(),
                    config=config, manifest_sha256=manifest_sha, eval_limit=eval_limit))

    for step in range(start, end):
        stage_end, crop, micro = next(stage for stage in config['crop_schedule'] if step < stage[0])
        if segment != crop:
            data = Pairs(config['manifest'], 'train', crop, augment=True)
            sampler = DomainSampler(data.rows, config['seed'], step * config['effective_batch'],
                                    (stage_end - step) * config['effective_batch'])
            loader = iter(DataLoader(data, batch_size=micro, sampler=sampler,
                                    num_workers=config['workers'], pin_memory=True,
                                    generator=torch.Generator().manual_seed(config['seed'] + crop)))
            segment = crop
        if config['effective_batch'] % micro:
            raise ValueError('Effective batch must be divisible by micro batch')
        accum = config['effective_batch'] // micro
        warm = config['warmup']
        if step < warm:
            lr = config['lr'] * (step + 1) / warm
        else:
            progress = (step - warm) / max(1, config['updates'] - warm - 1)
            lr = config['min_lr'] + .5 * (config['lr'] - config['min_lr']) * (1 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group['lr'] = lr
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.
        cf_ramp = config['cf_weight'] * min(1., (step + 1) / max(1, warm))
        for _ in range(accum):
            image, reference, *_ = next(loader)
            image, reference = image.to(device, non_blocking=True), reference.to(device, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=config['precision'] == 'bf16'):
                real = model(image)
                if config.get('fidelity', False):
                    loss_real = F.mse_loss(real['output'].float(), reference)
                else:
                    loss_real = rec_loss(real['output'].float(), reference) + .001 * chroma_tv(real['chroma_coeff'].float())
            if not torch.isfinite(loss_real):
                raise FloatingPointError(f'Non-finite real loss at update {step}')
            (loss_real / accum).backward()
            del real
            if cf_ramp == 0:
                total_loss += float(loss_real.detach()) / accum
                continue
            eta_a = sample_eta(reference.shape[0], device, reference.dtype)
            eta_b = sample_eta(reference.shape[0], device, reference.dtype)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=config['precision'] == 'bf16'):
                output_a = model(water_degrade(reference, eta_a))
                output_b = model(water_degrade(reference, eta_b))
                reconstruction = rec_loss(output_a['output'].float(), reference) + rec_loss(output_b['output'].float(), reference)
                condition = F.l1_loss(output_a['condition'].float(), eta_a) + F.l1_loss(output_b['condition'].float(), eta_b)
                invariance = F.l1_loss(output_a['content'].float(), output_b['content'].float())
                cf_loss = cf_ramp * (.5 * reconstruction + .05 * condition + .05 * invariance)
            if not torch.isfinite(cf_loss):
                raise FloatingPointError(f'Non-finite synthetic loss at update {step}')
            (cf_loss / accum).backward()
            total_loss += float((loss_real + cf_loss).detach()) / accum
            del output_a, output_b
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'], error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for average, parameter in zip(ema.parameters(), model.parameters()):
                average.lerp_(parameter, 1 - config['ema'])
            for average, buffer in zip(ema.buffers(), model.buffers()):
                average.copy_(buffer)
        if step == start or (step + 1) % config.get('log_interval', 10) == 0:
            record = dict(step=step + 1, loss=total_loss, lr=lr, crop=crop,
                          grad_norm=float(grad), seconds=time.time() - started,
                          peak_vram=torch.cuda.max_memory_allocated())
            with (directory / 'train.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(record) + '\n')
            print(json.dumps(record), flush=True)
        if (step + 1) % config['eval_interval'] == 0 or step + 1 == end:
            scores = evaluate(ema, val_loader, device)
            scores['step'] = step + 1
            with (directory / 'validation.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(scores) + '\n')
            if scores['macro_psnr'] > best:
                best = scores['macro_psnr']
                atomic_save(directory / 'best.pt', dict(model=ema.state_dict(), step=step + 1,
                            config=config, manifest_sha256=manifest_sha, validation=scores))
        if step + 1 == 1 or (step + 1) % config['save_interval'] == 0 or step + 1 == end:
            save(step + 1)
    (directory / ('completed.json' if end == config['updates'] else 'partial.json')).write_text(
        json.dumps(dict(step=end, planned=config['updates'], best_val=best, seconds=time.time() - started)),
        encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/pr_uie_v2.json')
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--base', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--eval-limit', type=int)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if args.base:
        config['base'] = args.base
    fit(config, args.run_dir, args.resume, args.stop_after, args.eval_limit)


if __name__ == '__main__':
    main()
