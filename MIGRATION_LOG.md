# MIGRATION_LOG: adamss (AdaMSS, NeurIPS 2025) to TPU v5e-1 / TorchTPU 0.3.0

Repo: https://github.com/Sunhui26yeah/adamss-torchTPU-run · Experiment: RoBERTa-Large, GLUE RTE, AdaMSS with ASA, seed 0 (see SELECTION.md)

## Machines (checked 2026-12-27 05:11 UTC with `describe`, before first use)

| Role | Name | Zone | Accelerator | Runtime image |
|---|---|---|---|---|
| TPU_VM | issta-v5e1 | us-south1-a | v5litepod-1 (TPU v5e-1, 16 GB HBM) | v2-alpha-tpuv5-lite (Ubuntu 22.04, Python 3.10.12 system; venv Python 3.12) |
| GPU_VM | issta-g2 | us-east4-a | g2-standard-8, 1x nvidia-l4 (24 GB) | c2d-dl-platform-dlvm (Deep Learning VM, driver 580; venv Python 3.12.2 via uv) |

Both match the required hardware.

## Environments
- GPU: original `requirements.txt` (torch 2.7.1+cu126, transformers 4.46.2, datasets 2.21.0, evaluate 0.4.2), Python 3.12.2.
- TPU: torch 2.15.0+cpu, torch_tpu 0.3.0 (libtpu 0.0.55), plus the original requirements without the CUDA/triton/torch/torchvision pins, Python 3.12.

## Attempts

| # | Type | Code SHA | PR | Issue | Outcome |
|---|---|---|---|---|---|
| 0 | smoke | 190b214 (original code) | #1 (closed, not merged) | #2 | Silent failure: trained on the host CPU (~22 s/step), TPU unused; killed after 2 steps (exit 143) |
| 1 | smoke | 3e8187a | #6 (merged) | #8; errors [E4] #7, [E2] #4 | TPU device + CPU kthvalue + 'highest' matmul; init and step 0 on TPU, then OOM at step 1 (exit 1) |
| 2 | smoke | a1054da | #9 (merged) | — | Micro-batch accumulation; completed (exit 0), smoke check S1–S4 PASS |
| 3 | full | 72de484 | #15 (merged) | errors [E10] #16, [E2] #4 (warnings only) | Completed 100 epochs (exit 0, 2.05 h, 05:49:43–07:52:29 UTC); full check F1–F3 PASS → CONSISTENT |

GPU reference runs (original code, L4): smoke 05:17:41–05:20:27 UTC (exit 0); full 05:23:03–07:33:56 UTC (exit 0, 7800 steps, 100 evals).

## Excluded intervals for agent operation time (UTC)

Training runs (from launch to end; overlapping runs are merged in `trace/agent_usage.json`): gpu_smoke 05:17:41–05:20:27, gpu_full 05:23:03–07:33:56, attempt-0 05:24:13–05:25:33, attempt-1 05:28:59–05:30:01, attempt-2 05:33:56–05:46:43, attempt-3 05:49:43–07:52:29. Waits for the user's reply: none (no decision email was needed). The raw entries are in `trace_local/vm_time.log`.

## Final state

- **Final commit:** `main` of https://github.com/Sunhui26yeah/adamss-torchTPU-run (code last changed at a1054da; attempt 3 ran code SHA 72de484, which has the same code as a1054da plus trace commits; trace merged with PR #15).
- **Part A holds: yes.**
  - **A.1 (runs to completion on the TPU, on the TPU device):** attempt 3 ran 7,800 optimizer steps and 100 evaluations on `tpu:0` (the loss tensors print `device='tpu:0'`), exit code 0, no non-finite loss (`trace/attempt-3/results/metrics.json`).
  - **A.2 (minimal changes, same experiment):** 3 original files changed, 31 lines added and 6 deleted (device selection, no cuda-or-cpu override in the adapter, `kthvalue` on the CPU, 'highest' float32 matmul precision, TPU-only micro-batch accumulation that keeps the global batch of 32). The hyperparameters, data, model, schedule and seed are unchanged; see `final_vs_original.diff`.
  - **A.3 (consistent with the GPU reference, criteria fixed in SELECTION.md before the first TPU run):** F1 best-epoch val accuracy TPU 88.45 vs GPU 88.09 (|diff| 0.36 pp ≤ 4.2): PASS. F2 epoch-averaged trainable params 46,975 vs 46,387 (+1.27 % ≤ 10 %): PASS. F3 7,800 steps, 100 evals, 0 non-finite on both: PASS (`trace/attempt-3/results/consistency_full.json`).
- **First completed on the TPU:** attempt 2 (smoke, exit 0); first full completion: attempt 3.
- **First met the consistency criteria:** attempt 2 for the smoke check (S1–S4); attempt 3 for the full criteria (F1–F3).
- Both VMs stopped: issta-g2 at 07:40:53 UTC, issta-v5e1 at 08:01:28 UTC.
