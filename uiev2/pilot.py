import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def main():
    root = Path('results/v2')
    state_path = root / 'queue_state.json'
    state = json.loads(state_path.read_text())
    pid = state['pid']
    command = Path(f'/proc/{pid}/cmdline')
    if command.exists():
        if b'uiev2.queue' not in command.read_bytes():
            raise ValueError('Original queue identity changed')
        children = subprocess.run(['pgrep', '-P', str(pid)], capture_output=True, text=True).stdout.split()
        for child in children:
            if b'uiev2.train' not in Path(f'/proc/{child}/cmdline').read_bytes():
                raise ValueError('Unexpected child process')
            os.kill(int(child), signal.SIGTERM)
        os.kill(pid, signal.SIGTERM)
        time.sleep(2)
    state.update(state='superseded_by_user_short_pilot', reason='user chose short complete-model experiment')
    state_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
    directory = root / 'pilot_B300'
    command = [sys.executable, '-u', '-m', 'uiev2.train', '--config', 'configs/pr_uie_v2_pilot.json',
               '--run-dir', str(directory)]
    if (directory / 'latest.pt').exists():
        command.append('--resume')
    with (root / 'pilot_B300.log').open('a') as output:
        subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=True)
    time.sleep(10)
    subprocess.run([sys.executable, '-m', 'uiev2.evaluate', '--checkpoint', str(directory / 'best.pt'),
                    '--output', str(directory / 'test.csv')], check=True)
    subprocess.run([sys.executable, '-m', 'uiev2.export', '--checkpoint', str(directory / 'best.pt'),
                    '--output', str(directory / 'inference.ts')], check=True)


if __name__ == '__main__':
    main()
