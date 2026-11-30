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
    lines = ['# PR-UIE-V2 ����ģ�Ͷ�ʵ��', '',
             '״̬����ʵ����ɣ������� 240k ��ʽʵ��� SOTA ��֤��', '',
             f"���ã�base{run['config']['base']}��seed{run['config']['seed']}��"
             f"{completed['step']} updates����Ч batch{run['config']['effective_batch']}��256��256����������ģ��ȫ�����á�", '',
             '��֤�������ƽ�� PSNR ѡ�� EMA checkpoint��test ������ѡģ��', '',
             '| ������ | ����/���� | ԭͼ PSNR | �� U-Net PSNR | V2 PSNR | V2 SSIM |',
             '|---|---:|---:|---:|---:|---:|']
    for domain, value in scores['domains'].items():
        lines.append(f"| {domain} | {value['n']}/{value['groups']} | {identity['domains'][domain]['psnr']:.4f} | "
                     f"{legacy['domains'][domain]['psnr']:.4f} | {value['psnr']:.4f} | {value['ssim']:.6f} |")
    lines.extend(['', f"V2 �����ƽ����PSNR {scores['macro_psnr']:.4f} dB��SSIM {scores['macro_ssim']:.6f}��", '',
                  '## ��Բ�鼶����', '', '| ���� | ������ | ��PSNR | 95%��bootstrap���� | �½�����0.2dB |',
                  '|---|---|---:|---|---:|'])
    for name, values in comparisons.items():
        for domain, value in values.items():
            lines.append(f"| {name} | {domain} | {value['mean_delta_psnr']:+.4f} | "
                         f"[{value['ci95'][0]:+.4f}, {value['ci95'][1]:+.4f}] | {value['harmful_percent']:.2f}% |")
    lines.extend(['', '## ���ͱ߽�', '',
                  '- ����300����ʵ�飬��Ӧ�ݴ��ж�����������EMA0.999�ڶ�Ԥ������ǿ�һ����ʼ����',
                  '- �� U-Net ����LSUIѵ������ģ����������ѵ�����ȽϺ���ϵͳ���죬���ܹ���Ϊ�������µ㡣',
                  '- ���嵥���Զ�ȥ�أ�����δ֤��ȫ�泡��������UFO������12�ԣ�LSUI��utility�Ǹ�����������',
                  '- ����Ϊ�̶�256��256����RGB PSNR/SSIM��LPIPS/�޲ο�����/DUOδ���ʱ���ò��졣',
                  '- ������á���������Ƚ��ԡ�����Ԥ�����ӱ�Ծ����������ʵ�顣', '',
                  'ԭʼ�����������ͬĿ¼ test.csv/test.json/validation.jsonl/analysis.json���������嵥ժҪ�� run.json��'])
    if (root / 'test_raw.json').exists():
        raw = json.loads((root / 'test_raw.json').read_text())
        lines.extend(['', '## ĩ����EMAȨ�����', '',
                      f"�̶���300��ԭʼȨ�غ�ƽ��PSNR {raw['macro_psnr']:.4f} dB��SSIM {raw['macro_ssim']:.6f}��", '',
                      '�˽��û�в���ԭ��EMA checkpointѡ��ֻ���ڹ۲��Ԥ���е�EMA�ͺ󣬲���test�����߼�ѡ�š�'])
        lines.extend(['', '| ������ | ĩ��ԭʼȨ��PSNR | SSIM |', '|---|---:|---:|'])
        for domain, value in raw['domains'].items():
            lines.append(f"| {domain} | {value['psnr']:.4f} | {value['ssim']:.6f} |")
        summary['terminal_raw_diagnostic'] = raw
    if (root / 'test_lpips.json').exists():
        perceptual = json.loads((root / 'test_lpips.json').read_text())
        lines.extend(['', '## ��֪���벹��', '',
                      f"LPIPS�汾��{perceptual['lpips_variant']}���豸{perceptual.get('metric_device','unspecified')}��RGB[0,1]���룬ԽСԽ�á�", '',
                      '| ������ | LPIPS |', '|---|---:|'])
        for domain, value in perceptual['domains'].items():
            lines.append(f"| {domain} | {value['lpips']:.6f} |")
        summary['perceptual'] = perceptual
    root.joinpath('analysis.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(scores, indent=2))


if __name__ == '__main__':
    main()
