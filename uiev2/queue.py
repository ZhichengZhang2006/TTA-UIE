import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='results/v2')
    args = parser.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = dict(pid=os.getpid(), started=time.time(), jobs={},
                  unpaired='R5 omitted: user confirmed EUVP only supplies unreferenced test')

    def record():
        temporary = root / 'queue_state.tmp'
        temporary.write_text(json.dumps(status, indent=2), encoding='utf-8')
        temporary.replace(root / 'queue_state.json')

    def run(name, config, base):
        directory = root / name
        if (directory / 'completed.json').exists():
            status['jobs'][name] = {'state': 'completed', 'reused': True}
            record()
            return
        command = [sys.executable, '-u', '-m', 'uiev2.train', '--config', str(config),
                   '--run-dir', str(directory), '--base', str(base)]
        if (directory / 'latest.pt').exists():
            command.append('--resume')
        status['jobs'][name] = {'state': 'running', 'command': command, 'started': time.time()}
        record()
        with (root / (name + '.log')).open('a') as output:
            result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT)
        if result.returncode:
            status['jobs'][name]['state'] = 'failed'
            status['jobs'][name]['returncode'] = result.returncode
            record()
            raise RuntimeError(f'{name} failed; inspect {root / (name + ".log")}')
        status['jobs'][name].update(state='completed', ended=time.time())
        record()
        time.sleep(10)

    record()
    for name, base in [('R1_B', 32), ('R2_L', 40), ('R3_S', 24)]:
        run(name, 'configs/pr_uie_v2.json', base)
    candidates = []
    for name in ['R1_B', 'R2_L']:
        values = [json.loads(line) for line in (root / name / 'validation.jsonl').read_text().splitlines()]
        candidates.append((max(value['macro_psnr'] for value in values), name))
    winner = max(candidates)[1]
    config = json.loads(Path('configs/pr_uie_v2.json').read_text())
    config.update(updates=40000, warmup=1000, lr=2e-5, cf_weight=0, fidelity=True,
                  init_checkpoint=str(root / winner / 'best.pt'))
    config['crop_schedule'] = [[40000, 512, 1]]
    fidelity_path = root / 'R4_config.json'
    fidelity_path.write_text(json.dumps(config, indent=2), encoding='utf-8')
    run('R4_fidelity', fidelity_path, 32 if winner == 'R1_B' else 40)
    for name in ['R1_B', 'R2_L', 'R3_S', 'R4_fidelity']:
        command = [sys.executable, '-m', 'uiev2.evaluate', '--checkpoint', str(root / name / 'best.pt'),
                   '--output', str(root / name / 'test.csv')]
        subprocess.run(command, check=True)
        time.sleep(10)
        subprocess.run([sys.executable, '-m', 'uiev2.export', '--checkpoint', str(root / name / 'best.pt'),
                        '--output', str(root / name / 'inference.ts')], check=True)
    status['state'] = 'paired_training_and_psnr_ssim_complete'
    status['remaining'] = ['LPIPS/NR evaluation', 'DUO', 'mechanism ablations', 'extra seeds']
    record()


if __name__ == '__main__':
    main()
