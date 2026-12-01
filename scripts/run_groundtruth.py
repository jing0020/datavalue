"""Ground truth by actually training: the expensive step done ONCE to validate
the cheap estimators, never per measurement.

  subsets : random half-subsets of batches -> LoRA fine-tune -> test loss (for LDS)
  repeats : re-train some subsets with another seed (noise ceiling)
  select  : train on top-k / bottom-k batches of chosen scorers (selection utility)

Appends to a JSONL so it can be interrupted and resumed.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dv.model import (DEFAULT_MODEL, add_lora, eval_losses, finetune, load_base,  # noqa: E402
                      load_samples, lora_state, reset_lora)

p = argparse.ArgumentParser()
p.add_argument("--exp", default="data/exp")
p.add_argument("--out", default="results/groundtruth.jsonl")
p.add_argument("--scores", default="results/scores.json")
p.add_argument("--model", default=DEFAULT_MODEL)
p.add_argument("--n-subsets", type=int, default=28)
p.add_argument("--n-repeats", type=int, default=4)
p.add_argument("--select", nargs="*", default=["ensemble", "batch_grad_cos_warm", "meta_resolved"])
p.add_argument("--max-len", type=int, default=256)
a = p.parse_args()

exp = Path(a.exp)
pool, test = load_samples(exp / "pool.jsonl"), load_samples(exp / "test.jsonl")
bids = [b["batch_id"] for b in json.loads((exp / "batches.json").read_text())]
k = len(bids) // 2

jobs = [{"kind": "base", "name": "base", "batches": [], "seed": 0}]
rng = np.random.default_rng(1)
subsets = [sorted(rng.choice(bids, size=k, replace=False).tolist()) for _ in range(a.n_subsets)]
jobs += [{"kind": "subset", "name": f"subset-{i}", "batches": s, "seed": 0} for i, s in enumerate(subsets)]
jobs += [{"kind": "repeat", "name": f"repeat-{i}", "batches": subsets[i], "seed": 1}
         for i in range(a.n_repeats)]
if Path(a.scores).exists():
    sc = json.loads(Path(a.scores).read_text())["scores"]
    for name in a.select:
        ranked = sorted(bids, key=lambda b: sc[name][b])
        jobs.append({"kind": "select", "name": f"top/{name}", "batches": sorted(ranked[-k:]), "seed": 0})
        jobs.append({"kind": "select", "name": f"bottom/{name}", "batches": sorted(ranked[:k]), "seed": 0})

out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
done = {json.loads(l)["name"] for l in out.read_text().splitlines()} if out.exists() else set()

model, tok, dev = load_base(a.model)
model = add_lora(model)
init = lora_state(model)

for j in jobs:
    if j["name"] in done:
        continue
    t = time.time()
    reset_lora(model, init)
    chosen = set(j["batches"])
    train = [s for s in pool if s.batch_id in chosen]
    if train:
        finetune(model, tok, train, dev, seed=j["seed"], max_len=a.max_len)
    losses = eval_losses(model, tok, test, dev, max_len=a.max_len)
    j.update(test_loss=float(np.mean(losses)), per_sample=losses, n_train=len(train),
             sec=round(time.time() - t, 1))
    with out.open("a") as f:
        f.write(json.dumps(j) + "\n")
    print(f"{j['name']}: loss {j['test_loss']:.4f} ({j['sec']}s)", flush=True)
