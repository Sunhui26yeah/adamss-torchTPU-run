# REPORT: AdaMSS (NeurIPS 2025) on TPU v5e-1 with TorchTPU 0.3.0

Repo: https://github.com/Sunhui26yeah/adamss-torchTPU-run

## Result

**The experiment completes on the TPU and is consistent with the GPU reference.** Attempt 3 (code SHA 72de484, PR #15) ran the full run on issta-v5e1 (v5litepod-1) with TorchTPU 0.3.0: 7,800 steps, 100 evaluations, exit 0, 2.05 h. All three full criteria pass.

**Experiment** (SELECTION.md): AdaMSS with adaptive subspace allocation (ASA), RoBERTa-Large, GLUE RTE, seed 0, the repository's `run-glue-adamss.bash rte roberta-large 0.005 0.005 0.5 1 0` (lr 0.005, head lr 0.005, wd 0.5, bs 32, 100 epochs). The paper reports 87.1 ± 2.1 accuracy (Table 2) with 0.045M trainable parameters. RTE carries most of the gap behind the headline claim ("outperforms PiSSA by 7 % on average across six tasks").

## Consistency criteria (fixed in SELECTION.md before the first TPU run) and final comparison

The TPU and GPU runs use different RNG streams (dropout, the random sketch in `svd_lowrank`), so they behave like two seeds of the same experiment. The thresholds therefore come from the seed spread the paper reports.

| ID | Metric | TPU (attempt 3) | GPU (L4, original code) | Diff | Threshold and justification | Result |
|---|---|---|---|---|---|---|
| F1 | Best-epoch val accuracy (the paper's protocol) | 88.45 % (epoch 78) | 88.09 % (epoch 18) | 0.36 pp | ≤ 4.2 pp = 2σ of the paper's 87.1 ± 2.1 over 5 seeds | PASS |
| F2 | Epoch-averaged trainable adapter params | 46,975 | 46,387 | +1.27 % | ≤ 10 %: the paper gives 0.045M to two significant figures | PASS |
| F3 | Health: steps, evals, non-finite losses | 7800, 100, 0 | 7800, 100, 0 | | full run complete on both, no NaN/Inf | PASS |
| info | Final-epoch val accuracy | 87.00 % | 85.20 % | | | |
| info | Mean training loss, last 10 epochs | 0.0411 | 0.0330 | | | |
| info | Step-0 loss | 0.7326 | 0.7380 | | | |
| info | Median step time after compile warm-up | 0.67 s | 0.94 s | | | |

The smoke check (2 epochs, S1–S4) passed at attempt 2. Both best accuracies lie within one paper σ of 87.1.

![curves](curves.pdf)

`curves.pdf`: training loss per optimizer step (78-step moving average) and validation accuracy per epoch, TPU vs GPU full runs.

## Attempt chain

| # | Type | Outcome | Issue | PR |
|---|---|---|---|---|
| 0 | smoke | Silent failure: the original code fell back to the host CPU (the CUDA-or-CPU device test), TPU unused; killed after 2 steps | #2 (attempt) | #1 (closed) |
| 1 | smoke | Ran on the TPU through init and step 0, then the TPU ran out of HBM at step 1 (float32[32,223,4096]) | #8 (attempt), [E4] #7 | #6 (merged) |
| 2 | smoke | Completed, smoke check S1–S4 PASS | — | #9 (merged) |
| 3 | full | Completed 100 epochs, full check F1–F3 PASS | — | #15 (merged) |

## Code changes (3 original files, +31/−6 lines; `final_vs_original.diff`)

| Commit | Change | Trigger |
|---|---|---|
| 77f8f06 Fix #2 | `NLU_GLUE_adamss.py`: use TorchTPU's `tpu` device when CUDA is absent (was cuda-or-cpu) | Attempt 0 silently trained on the CPU (#2) |
| 822f432 Fix #2 | `adamss_pkg/Replacing_orth.py`: remove the hard-wired cuda-or-cpu override so the adapter honors the passed device | Same (#2) |
| dd25712 Fix #3 | `adamss_pkg/asa.py`: compute the ASA masking threshold `torch.kthvalue` on the CPU (one score per subspace, read back with `.item()`) | [E1] `aten::kthvalue.values` not implemented for TPU (op probe before attempt 1) |
| 3e8187a Fix #5 | `torch.set_float32_matmul_precision("highest")` on the TPU, matching true fp32 matmuls on CUDA | [E3] TorchTPU default 'medium' runs fp32 matmuls in single-pass bf16 |
| 87ad996 Fix #7 | TPU-only micro-batch gradient accumulation (32/16/8 by sequence length), loss weighted by micro-batch share so the gradient equals the full-batch one; global batch stays 32 | [E4] TPU OOM in attempt 1 (#8) |
| a1054da Fix #7 | `harness/steplog.py`: log one loss per optimizer step (sum over micro-batches) | Measurement had to stay comparable after the micro-batch change |

**`final_vs_original.diff` summary** (final `main` against commit 1 91e7e29, excluding `trace/`): 7 files changed, 288 lines added, 6 deleted. 3 original files were modified: `NLU_GLUE_adamss.py` +27/−4, `adamss_pkg/asa.py` +3/−1, `adamss_pkg/Replacing_orth.py` +1/−1. 4 files are new: `SELECTION.md` +77, `harness/steplog.py` +52, `harness/parse_log.py` +64, `harness/compare.py` +64. `trace/` adds 59 log/result files (+90,074 lines) and no code.

New files: `SELECTION.md` and the measurement-only harness (`harness/steplog.py`, `parse_log.py`, `compare.py`). It wraps `backward`/`AdamW.step` to log losses and changes no computation.

## Errors and warnings (`trace/errors.jsonl`, issues labeled `error`/`warning`)

10 distinct errors, 13 occurrences. By kind: 6 errors and 4 warnings. By host: TPU 5 distinct (8 occurrences), local 5 distinct (5 occurrences), GPU 0. All occurred in the migration phase. E1–E3 occurred during the op probe before attempt 1, outside any attempt.

| ID | Issue | Kind | Category | Host | Occ. | Attempt(s) | Resolution |
|---|---|---|---|---|---|---|---|
| E1 | #3 | error | cause-unsupported-op | tpu | 1 | outside any attempt (probe) | dd25712: kthvalue on the CPU |
| E2 | #4 | warning | cause-numerics | tpu | 4 | probe, 1, 2, 3 | Ignored: expected advisory for the intended HIGHEST precision (closed, not planned) |
| E3 | #5 | warning | cause-numerics | tpu | 1 | outside any attempt (probe) | 3e8187a: 'highest' matmul precision |
| E4 | #7 | error | cause-device | tpu | 1 | 1 | 87ad996 + a1054da: micro-batch accumulation |
| E5 | #10 | error | cause-tooling | local | 1 | 2 | Workaround: `python3 -m venv` instead of `uv` |
| E6 | #11 | warning | cause-tooling | local | 1 | 2 | Fixed in my helper (timezone-aware datetime) |
| E7 | #12 | error | cause-tooling | local | 1 | 2 | Workaround: quoted the zsh glob |
| E8 | #13 | error | cause-infra | local | 1 | 2 | Retried the `gh pr merge` after polling mergeability |
| E9 | #14 | error | cause-infra | local | 1 | 2 | Same |
| E10 | #16 | warning | cause-env | tpu | 1 | 3 | Ignored: benign libtpu/absl startup notice (closed, not planned). It also printed in attempts 1–2 but was only noticed and recorded at attempt 3 |

No error remains open. The silent failure of attempt 0 has an attempt issue only (#2).

## Agent cost and time (`trace/agent_usage.json`)

Opus 5.5 list prices ($4 input, $8 one-hour cache write, $0.20 cache read, $20 output per million tokens). Usage is de-duplicated by message id.

| Phase | API calls | Input | Cache write | Cache read | Output | Est. cost |
|---|---|---|---|---|---|---|
| 1. Selection and setup | 38 | 76 | 124,343 | 4,105,244 | 37,429 | $2.56 |
| 2. Migration | 95 | 216 | 131,275 | 17,530,642 | 75,045 | $6.06 |
| 3. Reporting | 25 | 52 | 37,528 | 2,048,189 | 19,263 | $1.10 |
| **Total** | 158 | 344 | 293,146 | 23,684,075 | 131,737 | $9.72 |

Agent operation time, excluding training runs (merged run intervals: 05:17:41–05:20:27, 05:23:03–07:52:29 UTC) and waits for the user (none): **0.37 h** total; selection and setup 0.15 h, migration 0.00 h, reporting 0.21 h. Under this strict rule the migration phase counts 0 h, because the GPU full reference run (05:23:03–07:33:56) ran in the background during all TPU debugging. If the GPU full run is not excluded (all other runs still are), operation time is 0.56 h total: selection and setup 0.17 h, migration 0.17 h, reporting 0.21 h. Either way it is far below the 3 h fail-fast limit. Wall clock, agent start to end: 2.90 h.

## Machine hours and cost (VM running time, START to STOP in `trace_local/vm_time.log`)

| VM | Running | Hours | Rate | Cost |
|---|---|---|---|---|
| issta-v5e1 (TPU v5e-1) | 05:19:40–08:01:28 UTC | 2.70 | $1.20 per chip-hour | $3.24 |
| issta-g2 (g2-standard-8, L4) | 05:13:41–07:40:53 UTC | 2.45 | $0.8536 per hour | $2.09 |
| **Total** | | 5.15 | | **$5.33** |

Both VMs are STOPPED.
