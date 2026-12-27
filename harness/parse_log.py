"""Parse a run log of NLU_GLUE_adamss.py (launched through harness/steplog.py) into results JSON.

Usage: python harness/parse_log.py <run.log> <out_dir>
Writes <out_dir>/metrics.json, <out_dir>/train_loss.csv (step,loss,unix_time) and <out_dir>/eval.csv
(epoch,accuracy,last_batch_loss,trainable_params).
"""
import json
import os
import re
import sys

log_path, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
steps, evals, trainable = [], [], []
first_trainable = None
lines = []
for raw in open(log_path, errors="replace"):
    lines.extend(raw.rstrip("\n").split("\r"))  # tqdm writes progress bars with carriage returns
for line in lines:
    m = re.search(r"STEPLOSS (\d+) (\S+) (\S+)", line)
    if m:
        steps.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
        continue
    m = re.search(r"trainable params: (\d+) \|\| all params: (\d+)", line)
    if m:
        trainable.append(int(m.group(1)))
        if first_trainable is None:
            first_trainable = int(m.group(1))
        continue
    m = re.search(r"epoch (\d+): \{'accuracy': ([0-9.eE+-]+)\}.*train_loss: tensor\(([0-9.eE+-]+|nan)", line)
    if m:
        # trainable params active during this epoch = the last count printed before this eval line
        evals.append((int(m.group(1)), float(m.group(2)), float(m.group(3)), trainable[-1] if trainable else None))

with open(os.path.join(out_dir, "train_loss.csv"), "w") as f:
    f.write("step,loss,unix_time\n")
    for s in steps:
        f.write(f"{s[0]},{s[1]},{s[2]}\n")
with open(os.path.join(out_dir, "eval.csv"), "w") as f:
    f.write("epoch,accuracy,last_batch_loss,trainable_params\n")
    for e in evals:
        f.write(f"{e[0]},{e[1]},{e[2]},{e[3]}\n")

acc = [e[1] for e in evals]
tp = [e[3] for e in evals if e[3] is not None]
losses = [s[1] for s in steps]
metrics = {
    "num_steps": len(steps),
    "num_epochs_evaluated": len(evals),
    "step0_loss": losses[0] if losses else None,
    "mean_train_loss": sum(losses) / len(losses) if losses else None,
    "nonfinite_losses": sum(1 for x in losses if x != x or x in (float("inf"), float("-inf"))),
    "best_val_acc": max(acc) if acc else None,
    "best_epoch": acc.index(max(acc)) if acc else None,
    "final_val_acc": acc[-1] if acc else None,
    "initial_trainable_params": first_trainable,
    "epoch_avg_trainable_params": sum(tp) / len(tp) if tp else None,
    "final_trainable_params": tp[-1] if tp else None,
}
if len(steps) > 20:
    dt = [steps[i + 1][2] - steps[i][2] for i in range(10, len(steps) - 1)]
    metrics["median_step_seconds_after_10"] = sorted(dt)[len(dt) // 2]
json.dump(metrics, open(os.path.join(out_dir, "metrics.json"), "w"), indent=1)
print(json.dumps(metrics, indent=1))
