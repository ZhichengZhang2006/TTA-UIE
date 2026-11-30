import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='results/v2/pilot_B300')
    args = parser.parse_args()
    directory = Path(args.run)
    while not (directory / 'completed.json').exists():
        time.sleep(30)
    time.sleep(20)
    command = [sys.executable, '-m', 'uiev2.evaluate', '--checkpoint', str(directory / 'best.pt'),
               '--output', str(directory / 'test.csv')]
    if not (directory / 'test.json').exists():
        subprocess.run(command, check=True)
    if not (directory / 'inference.ts').exists():
        subprocess.run([sys.executable, '-m', 'uiev2.export', '--checkpoint', str(directory / 'best.pt'),
                        '--output', str(directory / 'inference.ts')], check=True)
    subprocess.run([sys.executable, '-m', 'uiev2.report', '--run', str(directory)], check=True)


if __name__ == '__main__':
    main()
