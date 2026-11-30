# Research contract: PR-UIE-V2

Selected idea: user-provided 2026-11-29 full end-to-end GLCTF+CSE-DR+MCWDC model.

Claims under test: global-conditioned low-rank chroma fields improve color restoration; scale structure/noise evidence improves detail/noise tradeoff; paired synthetic-view reconstruction plus condition/content training improves multi-domain restoration. These are hypotheses, not established results.

Scope: five-domain paired joint training, seed2026 first, 240k updates and subsequent planned experiments. Fixed ground-truth references for full-reference metrics. No target-label pseudo-physical supervision. Test images cannot select checkpoints. Historical risk calibration clusters remain excluded.

Evidence required: heldout PSNR/SSIM/LPIPS, complete run metadata, resource cost and failures, mechanism controls after main models, new seeds after recipe selection, separate downstream DUO protocol. Publication novelty is unproven.

Status: complete three-component B model implemented; user selected a short300-update trial. Training, five-domain heldout PSNR/SSIM/LPIPS-VGG and export completed. This pilot did not exceed the legacy system macroPSNR. Full240k training, extra sizes/seeds, NR/SQUID/DUO and ablations remain unexecuted. See docs/PR_UIE_V2_execution.md for scope, limitations and original long-run stop history.
