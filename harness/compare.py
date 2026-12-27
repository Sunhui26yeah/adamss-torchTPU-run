"""Compare a TPU run with the GPU reference using the criteria in SELECTION.md.

Usage: python harness/compare.py smoke|full <tpu results dir> <gpu results dir> <out consistency.json>
Prints a markdown table and writes {metric: {tpu, gpu, diff, threshold, pass}} plus "consistent".
"""
import csv
import json
import sys

mode, tdir, gdir, out = sys.argv[1:5]
t = json.load(open(f"{tdir}/metrics.json"))
g = json.load(open(f"{gdir}/metrics.json"))
exp_steps, exp_evals = (156, 2) if mode == "smoke" else (7800, 100)


def health(m):
    return m["num_steps"] == exp_steps and m["num_epochs_evaluated"] == exp_evals and m["nonfinite_losses"] == 0


rows = {}


def add(name, tv, gv, thr, ok, diff=None):
    rows[name] = {"tpu": tv, "gpu": gv, "diff": diff if diff is not None else (None if tv is None or gv is None else tv - gv),
                  "threshold": thr, "pass": bool(ok)}


if mode == "smoke":
    add("S1_health(steps,evals,nonfinite)", [t["num_steps"], t["num_epochs_evaluated"], t["nonfinite_losses"]],
        [g["num_steps"], g["num_epochs_evaluated"], g["nonfinite_losses"]], "156 steps, 2 evals, 0 non-finite on both",
        health(t) and health(g), diff="n/a")
    d = t["step0_loss"] - g["step0_loss"]; add("S2_step0_loss", t["step0_loss"], g["step0_loss"], "|diff| <= 0.05", abs(d) <= 0.05)
    d = t["mean_train_loss"] - g["mean_train_loss"]; add("S3_mean_train_loss", t["mean_train_loss"], g["mean_train_loss"], "|diff| <= 0.10", abs(d) <= 0.10)
    d = 100 * (t["final_val_acc"] - g["final_val_acc"]); add("S4_epoch1_val_acc_pp", 100 * t["final_val_acc"], 100 * g["final_val_acc"], "|diff| <= 10 pp", abs(d) <= 10, diff=d)
else:
    d = 100 * (t["best_val_acc"] - g["best_val_acc"]); add("F1_best_epoch_val_acc_pp", 100 * t["best_val_acc"], 100 * g["best_val_acc"], "|diff| <= 4.2 pp", abs(d) <= 4.2, diff=d)
    r = (t["epoch_avg_trainable_params"] - g["epoch_avg_trainable_params"]) / g["epoch_avg_trainable_params"]
    add("F2_epoch_avg_trainable_params", t["epoch_avg_trainable_params"], g["epoch_avg_trainable_params"], "|rel diff| <= 10 %", abs(r) <= 0.10, diff=f"{100*r:+.2f} %")
    add("F3_health(steps,evals,nonfinite)", [t["num_steps"], t["num_epochs_evaluated"], t["nonfinite_losses"]],
        [g["num_steps"], g["num_epochs_evaluated"], g["nonfinite_losses"]], "7800 steps, 100 evals, 0 non-finite on both",
        health(t) and health(g), diff="n/a")

    def last10(d):
        L = [float(r["loss"]) for r in csv.DictReader(open(f"{d}/train_loss.csv"))]
        return sum(L[-780:]) / len(L[-780:])
    info = {"final_epoch_val_acc_pp": [100 * t["final_val_acc"], 100 * g["final_val_acc"]],
            "best_epoch": [t["best_epoch"], g["best_epoch"]],
            "mean_train_loss_last10_epochs": [last10(tdir), last10(gdir)],
            "best_acc_minus_paper_87.1_pp": [100 * t["best_val_acc"] - 87.1, 100 * g["best_val_acc"] - 87.1]}
    rows["informational"] = info

ok = all(v["pass"] for k, v in rows.items() if k != "informational")
res = {"mode": mode, "checks": rows, "consistent": ok}
json.dump(res, open(out, "w"), indent=1, default=str)
print("| metric | TPU | GPU | diff | threshold | pass |\n|---|---|---|---|---|---|")
fmt = lambda x: f"{x:.4f}" if isinstance(x, float) else str(x)
for k, v in rows.items():
    if k == "informational":
        continue
    print(f"| {k} | {fmt(v['tpu'])} | {fmt(v['gpu'])} | {fmt(v['diff'])} | {v['threshold']} | {'PASS' if v['pass'] else 'FAIL'} |")
if "informational" in rows:
    for k, v in rows["informational"].items():
        print(f"| (info) {k} | {fmt(v[0])} | {fmt(v[1])} | | | |")
print("CONSISTENT" if ok else "NOT CONSISTENT")
