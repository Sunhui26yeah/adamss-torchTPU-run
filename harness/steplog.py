"""Measurement-only launcher for the unchanged AdaMSS scripts.

Usage: python harness/steplog.py NLU_GLUE_adamss.py <original arguments...>   (run from the repo root)

The original NLU_GLUE_adamss.py prints only the last batch's loss of each epoch. To record the training
loss at every step (needed for the TPU-vs-GPU comparison), this launcher wraps torch.Tensor.backward to collect
every scalar loss and torch.optim.AdamW.step to print `STEPLOSS <step> <sum of the losses since the last step>
<unix_time>` after each optimizer step (one backward per step on the GPU; several micro-batches on the TPU).
It reads the loss value only; it does not change any computation. The script itself runs via runpy with the
same argv, exactly as `python NLU_GLUE_adamss.py <args>` would.
"""
import os
import runpy
import sys
import time

import torch

_orig_backward = torch.Tensor.backward
_orig_step = torch.optim.AdamW.step
_step = [0]
_pending = []


def _backward(self, *args, **kwargs):
    # with gradient accumulation (micro-batches) there are several backward calls per optimizer step:
    # collect the scalar losses and print their sum once per optimizer step
    if self.dim() == 0:
        _pending.append(self.detach().float())
    return _orig_backward(self, *args, **kwargs)


def _step_fn(self, *args, **kwargs):
    out = _orig_step(self, *args, **kwargs)
    if _pending:
        total = torch.stack([x.reshape(()) for x in _pending]).sum().item()
        print(f"STEPLOSS {_step[0]} {total:.6f} {time.time():.3f}", flush=True)
        _pending.clear()
        _step[0] += 1
    return out


torch.Tensor.backward = _backward
torch.optim.AdamW.step = _step_fn

if __name__ == "__main__":
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.getcwd())
    t0 = time.time()
    runpy.run_path(script, run_name="__main__")
    print(f"HARNESS_TOTAL_SECONDS {time.time() - t0:.2f}", flush=True)
