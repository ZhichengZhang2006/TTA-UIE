import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(path):
    with open(path, encoding='utf-8', newline='') as handle:
        return {row['image_id']: row for row in csv.DictReader(handle)}


def compare(candidate, baseline):
    if candidate.keys() != baseline.keys():
        raise ValueError('Baseline and candidate image sets differ')
    output = {}
    for domain in sorted({row['dataset'] for row in candidate.values()}):
        ids = sorted(key for key, row in candidate.items() if row['dataset'] == domain)
        groups = sorted({candidate[key]['group_id'] for key in ids})
        buckets = {group: [key for key in ids if candidate[key]['group_id'] == group] for group in groups}
        differences = {key: float(candidate[key]['psnr']) - float(baseline[key]['psnr']) for key in ids}
        rng = np.random.default_rng(2026)
        means = []
        for _ in range(5000):
            sampled = rng.choice(groups, len(groups), replace=True)
            values = [differences[key] for group in sampled for key in buckets[group]]
            means.append(np.mean(values))
        values = np.array([differences[key] for key in ids])
        output[domain] = dict(n=len(ids), groups=len(groups), mean_delta_psnr=float(values.mean()),
                              ci95=np.quantile(means, [.025, .975]).tolist(),
                              harmful_percent=float(100 * (values < -.2).mean()))
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='results/v2/pilot_B300')
    parser.add_argument('--baseline-root', default='results/v2')
    parser.add_argument('--output', default='reports/PR_UIE_V2_pilot_2026-11-30.md')
    args = parser.parse_args()
    root = Path(args.run)
    run = json.loads((root / 'run.json').read_text())
    completed = json.loads((root / 'completed.json').read_text())
    scores = json.loads((root / 'test.json').read_text())
    identity = json.loads((Path(args.baseline_root) / 'input_test.json').read_text())
    legacy = json.loads((Path(args.baseline_root) / 'legacy_test.json').read_text())
    candidate = read(root / 'test.csv')
    comparisons = {
        name: compare(candidate, read(Path(args.baseline_root) / (name + '_test.csv')))
        for name in ['input', 'legacy']
    }
    summary = dict(run=run, completed=completed, test=scores, comparisons=comparisons,
                   protocol='pilot only; legacy uses LSUI-only training, V2 joint-domain training')
    root.joinpath('analysis.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    lines = ['# PR-UIE-V2 完整模型短实验', '',
             '状态：短实验完成；不等于 240k 正式实验或 SOTA 验证。', '',
             f"配置：base{run['config']['base']}，seed{run['config']['seed']}，"
             f"{completed['step']} updates，有效 batch{run['config']['effective_batch']}，256×256，三个创新模块全部启用。", '',
             '验证集五域宏平均 PSNR 选择 EMA checkpoint；test 不参与选模。', '',
             '| 数据域 | 对数/组数 | 原图 PSNR | 旧 U-Net PSNR | V2 PSNR | V2 SSIM |',
             '|---|---:|---:|---:|---:|---:|']
    for domain, value in scores['domains'].items():
        lines.append(f"| {domain} | {value['n']}/{value['groups']} | {identity['domains'][domain]['psnr']:.4f} | "
                     f"{legacy['domains'][domain]['psnr']:.4f} | {value['psnr']:.4f} | {value['ssim']:.6f} |")
    lines.extend(['', f"V2 五域宏平均：PSNR {scores['macro_psnr']:.4f} dB，SSIM {scores['macro_ssim']:.6f}。", '',
                  '## 配对差及组级区间', '', '| 对照 | 数据域 | ΔPSNR | 95%组bootstrap区间 | 下降超过0.2dB |',
                  '|---|---|---:|---|---:|'])
    for name, values in comparisons.items():
        for domain, value in values.items():
            lines.append(f"| {name} | {domain} | {value['mean_delta_psnr']:+.4f} | "
                         f"[{value['ci95'][0]:+.4f}, {value['ci95'][1]:+.4f}] | {value['harmful_percent']:.2f}% |")
    lines.extend(['', '## 解释边界', '',
                  '- 这是300步短实验，不应据此判断最终能力；EMA0.999在短预算下仍强烈混入初始化。',
                  '- 旧 U-Net 仅在LSUI训练，新模型五域联合训练，比较衡量系统差异，不能归因为单个创新点。',
                  '- 新清单已自动去重，但尚未证明全面场景独立；UFO仅保留12对，LSUI旧utility是复用留出集。',
                  '- 本表为固定256×256浮点RGB PSNR/SSIM；LPIPS/无参考质量/DUO未完成时不得补造。',
                  '- 组件作用、随机种子稳健性、完整预算和新颖性均须后续独立实验。', '',
                  '原始结果：服务器同目录 test.csv/test.json/validation.jsonl/analysis.json；配置与清单摘要见 run.json。'])
    if (root / 'test_raw.json').exists():
        raw = json.loads((root / 'test_raw.json').read_text())
        lines.extend(['', '## 末步非EMA权重诊断', '',
                      f"固定第300步原始权重宏平均PSNR {raw['macro_psnr']:.4f} dB，SSIM {raw['macro_ssim']:.6f}。", '',
                      '此结果没有参与原先EMA checkpoint选择，只用于观察短预算中的EMA滞后，不按test在两者间选优。'])
        lines.extend(['', '| 数据域 | 末步原始权重PSNR | SSIM |', '|---|---:|---:|'])
        for domain, value in raw['domains'].items():
            lines.append(f"| {domain} | {value['psnr']:.4f} | {value['ssim']:.6f} |")
        summary['terminal_raw_diagnostic'] = raw
    if (root / 'test_lpips.json').exists():
        perceptual = json.loads((root / 'test_lpips.json').read_text())
        lines.extend(['', '## 感知距离补充', '',
                      f"LPIPS版本：{perceptual['lpips_variant']}；设备{perceptual.get('metric_device','unspecified')}，RGB[0,1]输入，越小越好。", '',
                      '| 数据域 | LPIPS |', '|---|---:|'])
        for domain, value in perceptual['domains'].items():
            lines.append(f"| {domain} | {value['lpips']:.6f} |")
        summary['perceptual'] = perceptual
    root.joinpath('analysis.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(scores, indent=2))


if __name__ == '__main__':
    main()
