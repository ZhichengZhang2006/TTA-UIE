# PR-UIE-V2

End-to-end water-conditioned color transport, structure/noise-controlled detail reconstruction, and training-only counterfactual water-view consistency. Source design: [user proposal](../docs/PR_UIE_V2_user_plan_2026-11-29.md). Execution details and justified corrections: [execution record](../docs/PR_UIE_V2_execution.md).

**Status (2026-11-30): the300-update complete-model pilot, paired tests, LPIPS-VGG, gallery and deployment export are complete. Original240k run stopped at the user's request. No completed240k model or SOTA claim.**

Pilot five-domain macro PSNR/SSIM: selected EMA19.83094/0.809641; terminal raw-weight diagnostic20.91136/0.832817. Input18.42255/0.794733; legacy LSUI U-Net24.69945/0.880597. EMA macro LPIPS-VGG0.280754. This pilot does not outperform the legacy system, and their training data/budgets differ. Full report: [300-step pilot](../reports/PR_UIE_V2_pilot_2026-11-30.md). Parameters: training2,650,413; deployment2,595,687.

User subsequently selected a short complete-model trial: `configs/pr_uie_v2_pilot.json`, B model with all three components,300 updates,effective batch8,warmup30,fixed256,EMA0.999. The old240k queue and its checkpoint are preserved and stopped. The short pilot is a separate experiment; no full-budget model is claimed. `uiev2.pilot` switches the known queue to this short trial; `uiev2.report` summarizes it after completion. Do not restart the full queue unless continuing the original long-budget plan is intended.

## Model

- `model.py`: GLCTF + CSE-DR, synthetic generator and loss primitives. Full model trains end to end. No old RMS trust-region or frozen-backbone restriction.
- `data.py`: aligned paired crops, conservative cross-domain duplicate clustering, preservation of legacy sealed LSUI clusters, square-root domain/group sampling.
- `train.py`: effective batch32, BF16, 5k warmup, cosine schedule, EMA0.999, full state resume, macro-domain validation checkpoint selection.
- `queue.py`: Linux single-job queue with process lock, stop-on-error, persistent state; B �� L �� S �� validation-selected 40k fidelity fine-tune �� PSNR/SSIM evaluation and export. It never chooses a model using test scores. R5 omitted after user confirmed unreferenced EUVP only has test data.
- `evaluate.py`: fixed-resize paired PSNR/SSIM, optional LPIPS through installed `pyiqa`, or native-size file inference.
- `export.py`: removes training heads, traces/freeze single-forward TorchScript, checks two input shapes.
- `check_environment.py`, `preview.py`: resource and synthetic-data checks; synthetic checks are never reported as restoration results.

## Requirements

Verified environment: Python3.8.20, PyTorch2.1.0+cu118, Pillow, NumPy, pytest, PyYAML; CUDA A100, effective visible memory20GiB. Basic dependencies are in the repository requirements. Optional LPIPS requires a working `pyiqa` environment and its pretrained metric weights. A missing perceptual metric is reported as missing, not replaced by a fabricated score.

Run from repository root:

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m uiev2.data --root /home/user/UnderWaterDataset --legacy /home/user/PR-TTA/manifests/manifest.csv
python -m pytest tests/test_uiev2.py -q
python -u tests/check_v2_resume.py
python -m uiev2.check_environment
python -m uiev2.preview
python -m uiev2.train --run-dir results/v2/R1_B --base 32
python -m uiev2.train --run-dir results/v2/R1_B --base 32 --resume
python -m uiev2.evaluate --checkpoint results/v2/R1_B/best.pt --output results/v2/R1_B/test.csv --lpips
python -m uiev2.export --checkpoint results/v2/R1_B/best.pt --output results/v2/R1_B/inference.ts
```

For sequential full-budget jobs instead of the individual train command:

```bash
nohup python -u -m uiev2.queue > logs/queue.log 2>&1 < /dev/null &
cat results/v2/queue_state.json
tail results/v2/R1_B/train.jsonl
```

Create `logs/` first. The queue resumes existing checkpoints and does not launch concurrent duplicate queues. A crash stops subsequent phases, preserving its error log. Resolve the primary error before restarting; no automatic changes to scientific settings. Training saves a checkpoint after update1 and every1k thereafter. Only same-config, same-manifest, same-validation-subset checkpoints can resume.

## Results and boundaries

Dynamic checks on school-gpu: 3 unit tests passed. With deterministic CUDA enabled, resumed3+3 updates and continuous6 updates yield bitwise identical model/EMA states (max difference0). The initial non-deterministic comparison failed and is retained in the server logs.

Actual training parameter counts: S1,519,517; B2,650,413; L4,094,525. Deployment removes condition/content heads; deployment counts come from export metadata rather than estimated subtraction.

Five-domain paired data are present. Automatic duplicate grouping excludes entire conflicting train/val/test clusters and all sealed LSUI clusters. This is not a proof that all crop variants and scenes have been identified. The local UFO test subset retains only12 pairs, not an independent official120-image benchmark. LSUI legacy utility is reused heldout, not a previously unseen confirmation set. Joint-domain results are not zero-shot generalization results.

The 240k schedule is large: short shared-GPU probes suggest multiple weeks per model, subject to actual sustained logs. No budget was silently reduced to turn an initial check into a completed run.

Still to execute after paired training: full perceptual/underwater-quality metrics, SQUID metadata-specific evaluation, DUO D0/D1/D2 downstream detection, model/learning ablations, extra seeds. No claim of those results is made. They require separate validated metric/detector pipelines, not substitution of proxy scores. See the execution record for their status.
