"""Measurement-only launcher for the unchanged AdaMSS scripts.

Usage: python harness/steplog.py NLU_GLUE_adamss.py <original arguments...>   (run from the repo root)

The original NLU_GLUE_adamss.py prints only the last batch's loss of each epoch. To record the training
loss at every step (needed for the TPU-vs-GPU comparison), this launcher wraps torch.Tensor.backward so that,
for every scalar loss, it prints `STEPLOSS <step> <loss> <unix_time>` and then calls the original backward.
It reads the loss value only; it does not change any computation. The script itself runs via runpy with the
same argv, exactly as `python NLU_GLUE_adamss.py <args>` would.
"""
import os
import runpy
import sys
import time

import torch

_orig_backward = torch.Tensor.backward
_step = [0]


def _backward(self, *args, **kwargs):
    if self.dim() == 0:
        print(f"STEPLOSS {_step[0]} {self.detach().float().item():.6f} {time.time():.3f}", flush=True)
        _step[0] += 1
    return _orig_backward(self, *args, **kwargs)


torch.Tensor.backward = _backward

if __name__ == "__main__":
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.getcwd())
    t0 = time.time()
    runpy.run_path(script, run_name="__main__")
    print(f"HARNESS_TOTAL_SECONDS {time.time() - t0:.2f}", flush=True)
