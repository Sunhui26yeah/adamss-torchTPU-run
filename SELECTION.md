SLUG: `adamss`

# Sub-experiment selection: AdaMSS (NeurIPS 2025) to TPU v5e-1 with TorchTPU

- Paper: Zheng et al., "AdaMSS: Adaptive Multi-Subspace Approach for Parameter-Efficient Fine-Tuning", NeurIPS 2025.
- Code: https://github.com/jzheng20/NeurIPS2025-AdaMSS @ `70d3c56927e728a69f5c2369f2b6ced4c4701ec1` (commit 1 of this repo).
- Decided 2026-12-27 (UTC), before any TPU run.

## Candidates

The repository ships two launchers: `run-glue-adamss.bash` (NLU, `NLU_GLUE_adamss.py`, RoBERTa) and `run-vit-adamss.bash` (image classification, `exec_adamss.py`, ViT). NLG (Table 3, LLaMA 2-7B / Mistral-7B / Gemma-7B) has no script in the repo.

| # | Model | Dataset | Paper number (AdaMSS) | Steps (bs, epochs) | Est. run time (one chip) | Fits on v5e-1 (16 GB) | Script in repo |
|---|---|---|---|---|---|---|---|
| 1 | RoBERTa-Large | GLUE RTE | 87.1 ± 2.1 Acc (Table 2) | 78 × 100 = 7,800 (bs 32, 100 ep) | ~1–2 h | yes (frozen backbone, 0.045M trainable; activations for bs 32, ≤ ~300 tokens) | yes (`run-glue-adamss.bash rte roberta-large ...`) |
| 2 | RoBERTa-Large | GLUE STS-B | 91.9 ± 0.0 PCC (Table 2) | 180 × 100 = 18,000 | ~1.4 h on V100 (Table 9: 4,972 s), ~2–4 h on v5e-1 | yes | yes |
| 3 | RoBERTa-Large | GLUE MRPC | 90.3 ± 0.5 Acc | 115 × 100 = 11,500 | ~1.5–3 h | yes | yes |
| 4 | RoBERTa-Large | GLUE CoLA | 67.2 ± 1.2 MCC | 268 × 100 = 26,800 | ~3–5 h | yes | yes |
| 5 | RoBERTa-Large | GLUE SST-2 / QNLI | 96.1 / 94.5 | 210k / 327k steps | days | yes | yes |
| 6 | ViT-Large | StanfordCars | 85.24 ± 0.3 Acc (Table 1) | ~815 × 10 = 8,150 (bs 10) | ~2–3 h | probably (ViT-L 224, bs 10) | yes (`run-vit-adamss.bash cars ...`), data from a third-party HF mirror |
| 7 | RoBERTa-Base | GLUE RTE | 77.3 ± 0.7 Acc | 7,800 | < 1 h | yes | yes (`roberta-base`) |

## Choice: candidate 1, AdaMSS (with adaptive subspace allocation, ASA) on RoBERTa-Large, GLUE RTE, seed 0

The abstract's NLU headline claim is "On RoBERTa-Large, AdaMSS outperforms PiSSA by 7% in average accuracy across six tasks while reducing the number of trainable parameters by approximately 94.4%". RTE is the task that carries most of that gap (Table 2: AdaMSS 87.1 vs PiSSA (r = 8) 56.8, LoRA-PRO 60.5, LoRETTA 53.0, LoRA 85.2), so it supports the headline claim directly and has a reported number (criterion 1). The repository ships the exact launcher for it, and the launcher's default model is `roberta-large` with `--MODE_SA True`, i.e. full AdaMSS rather than AdaMSS_base (criterion 2). RTE is the smallest RoBERTa-Large task (2,490 training examples, 277 validation), so 100 epochs are 7,800 steps. That fits the ~4 h budget, whereas STS-B (18k steps), CoLA (26.8k) and SST-2/QNLI do not, or only barely. The backbone is frozen and only ~45k adapter parameters train, so bs 32 fits in 16 GB HBM (criterion 3). GLUE and `FacebookAI/roberta-large` are public, and the GLUE metric script ships in the repo (criterion 4). The ViT candidate supports the other headline number but depends on third-party HF mirrors and ten-times-larger image pipelines; RoBERTa-Base RTE is cheaper but backs only the "comparable" claim, not the headline one.

Hyperparameters for RoBERTa-Large RTE come from the paper's Table 19: learning rate 0.005, head learning rate 0.005, weight decay 0.5, batch size 32, 100 epochs, r_k = 1. The fixed AdaMSS settings come from `run-glue-adamss.bash`: R = 100, K = 10, ρ (`--tt`) = 3, K_target = 40, init/final warmup 5/95 epochs, mask interval 10 epochs, max length 512. Seed 0 is the first seed in the script's list and in Table 19.

## Exact command (from the repository)

Original launcher invocation (positional args: data, model, head_lr, fft_lr, weight_decay, r_i, seed):

```
bash run-glue-adamss.bash rte roberta-large 0.005 0.005 0.5 1 0
```

which runs

```
CUDA_VISIBLE_DEVICES=0 python NLU_GLUE_adamss.py --model_name_or_path FacebookAI/roberta-large --task rte \
  --max_length 512 --head_lr 0.005 --fft_lr 0.005 --weight_decay 0.5 --num_epoch 100 --bs 32 --scale 49.0 \
  --seed 0 --adamss_R 100 --adamss_K 10 --tt 3 --adamss_ri 1 --target_KK 40 --init_warmup 5 \
  --final_warmup 95 --mask_interval 10 --MODE_SA True
```

(`--num_epoch` is an argparse prefix of `--num_epochs`. The launcher's `2>&1 | tee log/...` line lacks a line continuation, so it has no effect; we capture stdout and stderr ourselves.) Every run, GPU and TPU, uses the same Python command, launched through the measurement-only wrapper `harness/steplog.py`. The wrapper prints the loss of every training step and changes no computation:

```
PYTHONUNBUFFERED=1 python harness/steplog.py NLU_GLUE_adamss.py <the arguments above>
```

The script reports the validation accuracy after every epoch. The paper's protocol (Sec. 6.2) is "select the best epoch for each run", so the run's result is the best validation accuracy over the 100 epochs (`current_best_acc` in the log). The full run saves no checkpoint (the script has no save call).

### Smoke caps (identical on GPU and TPU)

`--num_epoch 2 --init_warmup 0 --final_warmup 1 --mask_interval 1`, all other arguments unchanged. That gives 2 × 78 = 156 steps (≥ 50) and two evaluations. The ASA schedule has to shrink with the epoch cap because `SubspacesAllocator.set_total_step` asserts `num_epochs > final_warmup > init_warmup`. With these values, epoch 0 runs the importance-score update and epoch 1 runs the actual masking down to K_target = 40 (`mask_to_target`, `kthvalue`), so every code path of the full run is exercised.

## Consistency criteria (Part A.3), fixed before the first TPU run

Reference: one GPU full run of the original code (L4, seed 0) against the TPU full run (seed 0). The two devices use different RNG streams (dropout masks, the random sketch in `torch.svd_lowrank` at initialization), so the two runs behave like two random draws of the same experiment. The thresholds are therefore based on the seed-to-seed spread the paper reports.

| ID | Metric | Threshold | Justification |
|---|---|---|---|
| F1 (primary) | Best-epoch validation accuracy over the 100 epochs (the paper's reported number) | \|TPU − GPU\| ≤ 4.2 percentage points | Table 2 reports AdaMSS RoBERTa-Large RTE as 87.1 ± 2.1 over 5 seeds. Two runs that differ only in the hardware's numerics and RNG streams should differ by no more than about 2σ = 4.2 pp. A difference that large would change the paper's ranking against LoRA (85.2), which is the claim at stake. |
| F2 | Epoch-averaged number of trainable adapter parameters (as printed by the script's `print_trainable_parameters`, which excludes the classifier) | \|TPU − GPU\| / GPU ≤ 10 % | Table 2 reports this quantity ("average number of trainable parameters per epoch", Sec. 6) as 0.045M, i.e. to two significant figures (0.0405M–0.0495M ≈ ±10 %). The ASA must shrink the budget to K_target = 40 subspaces on both devices. |
| F3 | Run health | Both runs complete 7,800 steps and 100 evaluations, with no non-finite training loss | Needed for F1/F2 to mean anything (Part A.1). |

Informational only (reported, no pass/fail): final-epoch accuracy, mean training loss over the last 10 epochs, distance of each run from the paper's 87.1, and wall time.

### Smoke check (looser, for every smoke attempt vs the GPU smoke run)

| ID | Metric | Threshold | Reason |
|---|---|---|---|
| S1 | Both complete 156 steps and 2 evaluations, with no non-finite loss | must hold | completeness |
| S2 | Step-0 training loss (before any update, same first batch on both devices, since the CPU shuffle RNG is seeded identically; the adapter's B blocks start at zero, so the forward pass is the pretrained model plus the identically seeded CPU-initialized head) | \|diff\| ≤ 0.05 | the only differences are dropout masks and float rounding |
| S3 | Mean training loss over the 156 steps | \|diff\| ≤ 0.10 | loose trajectory check (dropout differs) |
| S4 | Epoch-1 validation accuracy | \|diff\| ≤ 10 pp | 2.4 × the full-run tolerance: after 2 epochs the model is still far from converged |
