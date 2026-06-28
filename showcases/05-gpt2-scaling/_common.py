"""Shared scaffold for the gpt2_scaling drivers.

The size-parameterized loader, the float64 numpy cast, the cross-entropy helper, and the
SIZES/ORDER size lists are re-rolled verbatim in nearly every script in this directory; they
are factored here so each driver imports them instead of redefining them. Torch/numpy only —
no project imports (the drivers keep their own native_compiler/exact_atlas imports).
"""
import numpy as np
import torch

SIZES = ["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"]
ORDER = ["gpt2", "gpt2-medium", "gpt2-xl"]  # calibration-first; gpt2-large not cached


def load(name, dtype=torch.float64):
    """Load HF GPT-2 `name` in `dtype` (default float64), eval mode, plus its tokenizer."""
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    return GPT2LMHeadModel.from_pretrained(name).to(dtype).eval(), GPT2TokenizerFast.from_pretrained(name)


def npd(t):
    """Detach a torch tensor to a float64 numpy array."""
    return t.detach().double().numpy()


def ce_np(z, t):
    """Mean cross-entropy of logits z[:-1] vs targets t (numpy, log-sum-exp stable)."""
    zz = z[:-1]; mx = zz.max(1, keepdims=True)
    return float((mx[:, 0] + np.log(np.exp(zz - mx).sum(1)) - zz[np.arange(len(t)), t]).mean())
