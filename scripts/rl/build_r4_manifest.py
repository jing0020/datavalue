"""Phase 4 (R4) manifest: does selecting tasks with a cheap learnability signal
keep the training value of selecting with true learnability? (docs/rl/q2_prediction.md)

Arms (128 tasks, 8 draws, from the warm-2 target; references are R2's `random`
and `mixed` arms, which used the target's 8 rollouts):
  k2            the target's own learnability from 2 of its 8 rollouts: tasks
                with 1 pass in 2 (the only k = 2 outcome with p(1-p) > 0)
  hybrid        a ridge probe on the target's prompt hidden state, fitted on 300
                labelled tasks, keeps the 50% of the rest whose predicted p is
                closest to 0.5; then the k2 rule on those
  old_ckpt_cal  the untrained 0.5B's 8 rollouts (an older checkpoint), mapped to
                expected target p(1-p) with 100 labelled tasks; top 400
  probe         the probe alone (no rollouts): top 400 by predicted p(1-p)
Labelled tasks are excluded from selection (a real pipeline pays rollouts for
them). Draw d takes a window of a fixed random order of each arm's candidate set,
as in R2.

  python scripts/rl/build_r4_manifest.py  -> data/rl/r4_manifest.json
"""
import gzip
import json
import random
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parents[2]
BATCH, DRAWS = 128, 8
pool = json.loads((ROOT / "data/rl/r2_pool.json").read_text())["tasks"]
held = json.loads((ROOT / "data/rl/r0_split.json").read_text())["heldout"]
R = {}
for f in sorted((ROOT / "data/rl/r2_pool").glob("rollouts_part*.jsonl.gz")):
    for line in gzip.open(f, "rt"):
        x = json.loads(line)
        R[x["id"]] = np.array(x["rewards"], float)
ids = sorted(set(pool) & set(R))
P = np.array([R[i].mean() for i in ids])
rng = np.random.default_rng(4)
perm = rng.permutation(len(ids))
lab300, lab100 = set(perm[:300]), set(perm[:100])          # labelled tasks (the 100 are among the 300)
free = np.array([j for j in range(len(ids)) if j not in lab300])

# k2: first 2 of the 8 rollouts (rollout order is the sampling order: no selection on the outcome)
k2 = np.array([R[i][:2].mean() for i in ids])
k2_set = [j for j in free if k2[j] == 0.5]

# hybrid: probe pre-filter, then k2
z = np.load(ROOT / "data/rl/q2/hidden_warm2.npz")
pos = {i: j for j, i in enumerate(z["ids"])}
Hm = z["mean"][[pos[i] for i in ids]].astype(float)
tr = np.array(sorted(lab300))
ph = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(Hm[tr], P[tr]).predict(Hm)
keep = free[np.argsort(np.abs(ph[free] - 0.5))[:len(free) // 2]]
hybrid_set = [j for j in keep if k2[j] == 0.5]

# old checkpoint (untrained 0.5B) rollouts, calibrated on 100 labelled tasks
p05 = {}
for line in gzip.open(ROOT / "data/rl/q2/rollouts_base05.jsonl.gz", "rt"):
    x = json.loads(line)
    p05[x["id"]] = float(np.mean(x["rewards"]))
x05 = np.array([p05[i] for i in ids])
t100 = np.array(sorted(lab100))
L = P * (1 - P)
cal = {v: L[t100][x05[t100] == v].mean() for v in np.unique(x05[t100])}
old_score = np.array([cal.get(v, L[t100].mean()) for v in x05])
old_set = list(free[np.argsort(-old_score[free], kind="stable")[:400]])

# probe alone
probe_score = np.clip(ph, 0, 1) * (1 - np.clip(ph, 0, 1))
probe_set = list(free[np.argsort(-probe_score[free])[:400]])

cands = {"k2": k2_set, "hybrid": hybrid_set, "old_ckpt_cal": old_set, "probe": probe_set}
arms, info = {}, {}
for name, js in cands.items():
    order = [ids[j] for j in js]
    random.Random(f"r4-{name}").shuffle(order)
    n = len(order)
    arms[name] = [[order[(int(d * n / DRAWS) + t) % n] for t in range(BATCH)] for d in range(DRAWS)]
    sel = np.array([j for j in js])
    info[name] = {"candidates": n, "true_mean_learnability": round(float(L[sel].mean()), 4),
                  "true_mixed_share": round(float(((P[sel] > 0) & (P[sel] < 1)).mean()), 3),
                  "rollouts_per_pool_task": {"k2": 2, "hybrid": 1, "old_ckpt_cal": "8 (older model)", "probe": 0}[name]}
info["pool"] = {"tasks": len(ids), "true_mean_learnability": round(float(L.mean()), 4),
                "true_mixed_share": round(float(((P > 0) & (P < 1)).mean()), 3)}
Path(ROOT / "data/rl/r4_manifest.json").write_text(json.dumps(
    {"name": "r4_cheap_signals", "heldout": held, "batch": BATCH, "epochs": 2, "lr": 2e-5, "arms": arms, "info": info}))
print(json.dumps(info, indent=1))
