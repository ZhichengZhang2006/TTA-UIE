import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='results/v2/pilot_B300')
    parser.add_argument('--wait-for-pid', type=int)
    args = parser.parse_args()
    directory = Path(args.run)
    if args.wait_for_pid:
        process = Path(f'/proc/{args.wait_for_pid}/cmdline')
        while True:
            try:
                if b'uiev2.pilot' not in process.read_bytes():
                    break
            except FileNotFoundError:
                break
            time.sleep(10)
    if not (directory / 'completed.json').exists():
        raise RuntimeError('Pilot training did not complete; inspect pilot logs')
    time.sleep(10)
    command = [sys.executable, '-m', 'uiev2.evaluate', '--checkpoint', str(directory / 'best.pt'),
               '--output', str(directory / 'test.csv')]
    if not (directory / 'test.json').exists():
        subprocess.run(command, check=True)
    if not (directory / 'inference.ts').exists():
        subprocess.run([sys.executable, '-m', 'uiev2.export', '--checkpoint', str(directory / 'best.pt'),
                        '--output', str(directory / 'inference.ts')], check=True)
    time.sleep(10)
    subprocess.run([sys.executable, '-m', 'uiev2.evaluate', '--checkpoint', str(directory / 'latest.pt'),
                    '--weights', 'model', '--output', str(directory / 'test_raw.csv')], check=True)
    subprocess.run([sys.executable, '-m', 'uiev2.evaluate', '--checkpoint', str(directory / 'best.pt'),
                    '--output', str(directory / 'test_lpips.csv'), '--device', 'cuda',
                    '--lpips', '--lpips-network', 'vgg'], check=True)
    subprocess.run([sys.executable, '-m', 'uiev2.gallery', '--run', str(directory)], check=True)
    subprocess.run([sys.executable, '-m', 'uiev2.report', '--run', str(directory)], check=True)
    (directory / 'analysis_completed.json').write_text(json.dumps({'status': 'pilot_evaluation_complete'}), encoding='utf-8')


if __name__ == '__main__':
    main()
