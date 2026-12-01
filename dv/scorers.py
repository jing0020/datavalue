"""Training-free (or train-once) batch value estimators.

Every scorer returns one number per pool sample, higher = more valuable for the
target distribution represented by the probe set. Batch value = mean over the
batch's samples (plus one true group-level variant, `batch_grad_cos`).
"""
from __future__ import annotations

import numpy as np
import torch

from .model import collate, encode, eval_losses, lora_params, per_sample_loss


# ---------- gradient features (TracIn / LESS / LoGra family) -----------------

class CountSketch:
    """Sparse random projection R^D -> R^d; O(D) time, no D x d matrix."""

    def __init__(self, D: int, d: int = 8192, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.idx = torch.randint(0, d, (D,), generator=g)
        self.sign = torch.randint(0, 2, (D,), generator=g).float() * 2 - 1
        self.d = d

    def __call__(self, v: torch.Tensor) -> torch.Tensor:
        return torch.zeros(self.d).index_add_(0, self.idx, v.cpu() * self.sign)


def grad_features(model, tok, samples, device, d: int = 8192, max_len: int = 256) -> np.ndarray:
    """Projected per-sample gradient of the action loss w.r.t. LoRA params.

    At LoRA init B=0, so the gradient w.r.t. B equals the base-weight gradient
    right-multiplied by the random A: a free random projection of the full
    gradient. After a warm-up fine-tune both A and B carry signal (LESS-style).
    """
    params = lora_params(model)
    sketch = CountSketch(sum(p.numel() for p in params), d)
    model.eval()
    feats = []
    for s in samples:
        loss = per_sample_loss(model, *collate(tok, [encode(tok, s, max_len)], device)).mean()
        grads = torch.autograd.grad(loss, params)
        feats.append(sketch(torch.cat([g.reshape(-1) for g in grads])).numpy())
    return np.stack(feats)


def _unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def grad_cos(train_f, probe_f):
    """LESS-style: cosine between each train gradient and the mean probe gradient."""
    return _unit(train_f) @ _unit(probe_f.mean(0))


def grad_dot(train_f, probe_f):
    """TracIn-style first-order estimate of probe-loss reduction per SGD step."""
    return train_f @ probe_f.mean(0)


def batch_grad_cos(train_f, probe_f, batch_index: dict[str, list[int]]):
    """Group-level: cosine of the *batch-mean* gradient with the probe-mean gradient.
    Averaging before normalising lets within-batch noise cancel, which a mean of
    per-sample cosines cannot do."""
    pv = _unit(probe_f.mean(0))
    return {b: float(_unit(train_f[ix].mean(0)) @ pv) for b, ix in batch_index.items()}


# ---------- representation similarity (RDS / embedding family) ---------------

@torch.no_grad()
def reprs(model, tok, samples, device, max_len: int = 256, bs: int = 8) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(samples), bs):
        ids, att, _ = collate(tok, [encode(tok, s, max_len) for s in samples[i:i + bs]], device)
        h = model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states[-1]
        m = att.unsqueeze(-1).float()
        out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
    return np.concatenate(out)


def repr_sim(train_r, probe_r):
    return _unit(train_r) @ _unit(probe_r.mean(0))


# ---------- in-context gain (ICON / Data Whisperer family) -------------------

def icl_gain(model, tok, pool, probe, device, n_probe: int = 4, demo_len: int = 200,
             max_len: int = 256, base_losses=None) -> np.ndarray:
    """Probe-loss reduction when a pool sample is shown as an in-context demo.
    Gradient-free: forward passes only, so it also works on API-only / quantised models."""
    probe = probe[:n_probe]
    base = np.array(base_losses[:n_probe]) if base_losses is not None else \
        np.array(eval_losses(model, tok, probe, device, max_len=max_len))
    gains = []
    for s in pool:
        ctx = tok.decode(tok(s.context, add_special_tokens=False)["input_ids"][-(demo_len - 64):])
        tgt = tok.decode(tok(s.target, add_special_tokens=False)["input_ids"][:64])
        demo = f"### Example\n{ctx}{tgt}\n### Task\n"
        with_demo = eval_losses(model, tok, probe, device, bs=n_probe, max_len=max_len,
                                prefixes=[demo] * len(probe))
        gains.append(float((base - np.array(with_demo)).mean()))
    return np.array(gains)


# ---------- aggregation ------------------------------------------------------

def to_batch(sample_scores, batch_index: dict[str, list[int]]) -> dict[str, float]:
    return {b: float(np.mean(sample_scores[ix])) for b, ix in batch_index.items()}


def rank_ensemble(score_dicts: list[dict[str, float]]) -> dict[str, float]:
    from scipy.stats import rankdata
    keys = list(score_dicts[0])
    r = np.mean([rankdata([d[k] for k in keys]) for d in score_dicts], axis=0)
    return dict(zip(keys, (r / len(keys)).tolist()))
