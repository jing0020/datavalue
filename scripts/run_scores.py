"""Compute every batch-value estimator. No ground-truth training happens here;
the only training is one tiny warm-up fine-tune for the LESS-style scorer."""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dv import scorers as S  # noqa: E402
from dv.model import (DEFAULT_MODEL, add_lora, eval_losses, finetune, load_base,  # noqa: E402
                      load_samples)

p = argparse.ArgumentParser()
p.add_argument("--exp", default="data/exp")
p.add_argument("--out", default="results/scores.json")
p.add_argument("--model", default=DEFAULT_MODEL)
p.add_argument("--max-len", type=int, default=256)
p.add_argument("--warmup-samples", type=int, default=48)
p.add_argument("--skip-icl", action="store_true")
a = p.parse_args()

exp = Path(a.exp)
pool, probe = load_samples(exp / "pool.jsonl"), load_samples(exp / "probe.jsonl")
batches = json.loads((exp / "batches.json").read_text())
bix: dict[str, list[int]] = {}
for i, s in enumerate(pool):
    bix.setdefault(s.batch_id, []).append(i)

model, tok, dev = load_base(a.model)
model = add_lora(model)
scores, cost = {}, {}


def timed(name, fn):
    t = time.time()
    r = fn()
    cost[name] = round(time.time() - t, 1)
    print(f"{name}: {cost[name]}s", flush=True)
    return r


rng = np.random.default_rng(0)
scores["random"] = S.to_batch(rng.normal(size=len(pool)), bix)
scores["meta_resolved"] = {b["batch_id"]: b["resolved_frac"] for b in batches}
scores["neg_target_len"] = S.to_batch(-np.array([len(s.target) for s in pool], float), bix)

pool_loss = np.array(timed("loss", lambda: eval_losses(model, tok, pool, dev, max_len=a.max_len)))
scores["neg_loss"] = S.to_batch(-pool_loss, bix)

pr, qr = timed("repr", lambda: (S.reprs(model, tok, pool, dev, a.max_len),
                                S.reprs(model, tok, probe, dev, a.max_len)))
scores["repr_sim"] = S.to_batch(S.repr_sim(pr, qr), bix)

pf, qf = timed("grad_base", lambda: (S.grad_features(model, tok, pool, dev, max_len=a.max_len),
                                     S.grad_features(model, tok, probe, dev, max_len=a.max_len)))
scores["grad_cos_base"] = S.to_batch(S.grad_cos(pf, qf), bix)
scores["grad_dot_base"] = S.to_batch(S.grad_dot(pf, qf), bix)
scores["batch_grad_cos_base"] = S.batch_grad_cos(pf, qf, bix)

if not a.skip_icl:
    g = timed("icl", lambda: S.icl_gain(model, tok, pool, probe, dev, max_len=a.max_len))
    scores["icl_gain"] = S.to_batch(g, bix)

# LESS-style: one short warm-up on a random slice of the pool, then gradients.
warm = random.Random(0).sample(pool, a.warmup_samples)
timed("warmup_train", lambda: finetune(model, tok, warm, dev, max_len=a.max_len))
pw, qw = timed("grad_warm", lambda: (S.grad_features(model, tok, pool, dev, max_len=a.max_len),
                                     S.grad_features(model, tok, probe, dev, max_len=a.max_len)))
scores["grad_cos_warm"] = S.to_batch(S.grad_cos(pw, qw), bix)
scores["grad_dot_warm"] = S.to_batch(S.grad_dot(pw, qw), bix)
scores["batch_grad_cos_warm"] = S.batch_grad_cos(pw, qw, bix)

members = ["batch_grad_cos_warm", "repr_sim"] + ([] if a.skip_icl else ["icl_gain"])
scores["ensemble"] = S.rank_ensemble([scores[m] for m in members])

Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps({"model": a.model, "scores": scores, "cost_sec": cost,
                                   "ensemble_members": members}, indent=1))
np.savez(Path(a.out).with_suffix(".npz"), pool_grad_warm=pw, probe_grad_warm=qw)
print("wrote", a.out)
