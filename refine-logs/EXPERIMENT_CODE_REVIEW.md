# PR-UIE-V2 deployment code review, 2026-11-30

Route resolved by ARIS reviewer_route.py: codex/native, host default, regular tier, gpt-6-astra xhigh. Fresh reviewer v2_code_review. Same-family provisional review, not independent external validation.

Reviewer found no confirmed model/data/GT blocker for an independent full training run. Confirmed complete architecture, synthetic-view losses, effective batch/EMA/crop schedule, reference-based metrics, grouped sampling and conservative exclusions.

Three concrete findings fixed: preserve eval_limit in resume checkpoint validation; use EMA when independently evaluating latest; preserve disk original_split before mapping legacy LSUI split.

Limitations retained: automated duplicate audit does not prove all scene independence; final LPIPS and group counts still needed; full-size and resize256 metrics must be separate. Dynamic tests run on school-gpu; see logs and subsequent execution summary.

Follow-up review localized resume mismatch to CUDA backward nondeterminism: first-step losses matched while gradient norms differed before any resume. RNG, sample tensors and optimizer steps matched. Enabling strict deterministic algorithms yielded exact model/EMA equality for3+3 vs6 updates. Original numerical threshold retained. No custom interpolation replacement was necessary on PyTorch2.1.

Final pilot-path review: actual step50 EMA checkpoint traced/frozen/reloaded on CPU, training heads removed. Non-square and batch2 input shapes gave exact output equality (maximum difference0). No blocker found in pilot/evaluate/export/report. Review is still same-family provisional. Original queue stage waits have also been added in source.
