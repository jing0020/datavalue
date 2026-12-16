"""Phase 6b: reliability gate and manifest for the gradient re-test (docs/rl/next_steps.md).

Input: data/rl/r6/grads.npz from scripts/rl/r6_grads.py.
Alignment score of a candidate = mean over target tasks of the cosine between the
candidate's direction and that target task's raw gradient, averaged over the warm
checkpoints (as in LESS). Candidate directions: `less` (Adam with momentum),
`pre` (g / sqrt(v'), no momentum) and `raw`. Targets: `heldout` (oracle) and `probe` (production).
Gate: split-half agreement (Spearman between the scores from two random halves of
the target tasks, mean of 20 splits) >= --gate. For each target the most reliable
passing direction is used; a target with none passing gets no arm.
Arms (matched learnability as in R3: strata by p = 1/8 ... 7/8, same quotas):
  matched                 random within strata (reference)
  oracle_hi / oracle_lo   top / bottom third by alignment with the held-out tasks
  probe_hi                top third by alignment with the production probe
  gnorm_hi / gnorm_lo     top / bottom third by gradient size (raw, mean over checkpoints)
  gnormres_hi / _lo       same, by gradient size beyond what completion length explains

  python scripts/rl/build_r6_manifest.py [--grads data/rl/r6/grads.npz] -> data/rl/r6_manifest.json
"""
import argparse
import gzip
import json
import random
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--grads", default=str(ROOT / "data/rl/r6/grads.npz"))
ap.add_argument("--gate", type=float, default=0.7)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--draws", type=int, default=8)
ap.add_argument("--out", default=str(ROOT / "data/rl/r6_manifest.json"))
a = ap.parse_args()

pool = json.loads((ROOT / "data/rl/r2_pool.json").read_text())["tasks"]
held = json.loads((ROOT / "data/rl/r0_split.json").read_text())["heldout"]
R = {}
for f in sorted((ROOT / "data/rl/r2_pool").glob("rollouts_part*.jsonl.gz")):
    for line in gzip.open(f, "rt"):
        x = json.loads(line)
        R[x["id"]] = float(np.mean(x["rewards"]))
z = np.load(a.grads)
cand = [str(i) for i in z["cand_ids"]]
ckpts = [int(c) for c in z["ckpts"]]


def unit(X):
    X = X.astype(np.float64)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return np.divide(X, n, out=np.zeros_like(X), where=n > 0)


def scores(direction, target, rows=None):
    """Mean cosine with each target task's gradient, averaged over checkpoints."""
    s = 0
    for c in ckpts:
        T = unit(z[f"{target}_raw_{c}"])
        if rows is not None:
            T = T[rows]
        s = s + unit(z[f"cand_{direction}_{c}"]) @ T.mean(0)
    return s / len(ckpts)


gate = {}
chosen = {}
for target in ("heldout", "probe"):
    n_t = len(z[f"{target}_ids"])
    rng = np.random.default_rng(0)
    for direction in ("less", "pre", "raw"):
        if n_t < 4:
            gate[f"{target}/{direction}"] = None
            continue
        r = []
        for _ in range(20):
            perm = rng.permutation(n_t)
            r.append(spearmanr(scores(direction, target, perm[: n_t // 2]),
                               scores(direction, target, perm[n_t // 2:]))[0])
        gate[f"{target}/{direction}"] = round(float(np.mean(r)), 3)
    passing = {d: gate[f"{target}/{d}"] for d in ("less", "pre", "raw")
               if gate[f"{target}/{d}"] is not None and gate[f"{target}/{d}"] >= a.gate}
    chosen[target] = max(passing, key=passing.get) if passing else None
print("split-half agreement:", json.dumps(gate), "\nchosen:", chosen)

align = {t: dict(zip(cand, scores(d, t).tolist())) for t, d in chosen.items() if d}
gnorm = dict(zip(cand, np.mean([z[f"cand_norm_{c}"] for c in ckpts], 0).tolist()))
has_grad = {i for i, v in gnorm.items() if v > 0}
cand = [i for i in cand if i in has_grad and i in R and 0 < R[i] < 1]

strata = {}
for i in cand:
    strata.setdefault(round(R[i] * 8), []).append(i)
counts = {s: len(v) for s, v in strata.items()}
quota = {s: int(round(a.batch * n / len(cand))) for s, n in counts.items()}
while sum(quota.values()) != a.batch:                 # fix rounding
    s = max(counts, key=lambda k: counts[k] / len(cand) * a.batch - quota[k]) if sum(quota.values()) < a.batch \
        else max(quota, key=lambda k: quota[k] - counts[k] / len(cand) * a.batch)
    quota[s] += 1 if sum(quota.values()) < a.batch else -1


def windowed(sets, name):
    """Per stratum, a fixed shuffle of the allowed tasks; draw d takes a window
    starting at d * n / draws (balanced overlap across draws)."""
    draws = []
    for d in range(a.draws):
        batch = []
        for s, q in quota.items():
            order = sorted(sets[s])
            random.Random(f"{name}-{s}").shuffle(order)
            n = len(order)
            batch += [order[(int(d * n / a.draws) + t) % n] for t in range(q)]
        draws.append(batch)
    return draws


def thirds(score, top):
    out = {}
    for s, v in strata.items():
        v = sorted(v, key=lambda i: score[i], reverse=top)
        out[s] = v[:max(quota[s], len(v) // 3)]
    return out


arms = {"matched": windowed(strata, "r6-matched")}
if "heldout" in align:
    arms["oracle_hi"] = windowed(thirds(align["heldout"], True), "r6-oracle_hi")
    arms["oracle_lo"] = windowed(thirds(align["heldout"], False), "r6-oracle_lo")
if "probe" in align:
    arms["probe_hi"] = windowed(thirds(align["probe"], True), "r6-probe_hi")
arms["gnorm_hi"] = windowed(thirds(gnorm, True), "r6-gnorm_hi")
arms["gnorm_lo"] = windowed(thirds(gnorm, False), "r6-gnorm_lo")
# Gradient size falls with completion length (the loss is divided by the number of
# completion tokens), so gnorm partly selects short answers. gnormres: the residual of
# log size after a linear fit on log tokens, i.e. size beyond what length explains.
tok_all = dict(zip([str(i) for i in z["cand_ids"]], z["cand_tokens"].tolist()))
lx = np.log([tok_all[i] for i in cand])
ly = np.log([gnorm[i] for i in cand])
slope, icept = np.polyfit(lx, ly, 1)
gres = {i: float(y - (icept + slope * x)) for i, x, y in zip(cand, lx, ly)}
arms["gnormres_hi"] = windowed(thirds(gres, True), "r6-gnormres_hi")
arms["gnormres_lo"] = windowed(thirds(gres, False), "r6-gnormres_lo")

info = {"candidates": len(cand), "log_gnorm_vs_log_tokens_slope": round(float(slope), 3), "targets": {t: len(z[f"{t}_ids"]) for t in ("heldout", "probe")},
        "split_half": gate, "gate": a.gate, "chosen_direction": chosen, "quota": quota}
tok = dict(zip([str(i) for i in z["cand_ids"]], z["cand_tokens"].tolist()))
for k, v in arms.items():
    flat = [i for b in v for i in b]
    info[k] = {"mean_p": round(float(np.mean([R[i] for i in flat])), 4),
               "mean_learnability": round(float(np.mean([R[i] * (1 - R[i]) for i in flat])), 4),
               "mean_gnorm": round(float(np.mean([gnorm[i] for i in flat])), 4),
               "mean_gnorm_residual": round(float(np.mean([gres[i] for i in flat])), 4),
               "mean_tokens": round(float(np.mean([tok[i] for i in flat])), 1),
               "distinct_tasks": len(set(flat))}
    for t in align:
        info[k][f"mean_align_{t}"] = round(float(np.mean([align[t][i] for i in flat])), 4)
Path(a.out).write_text(json.dumps({"name": "r6_gradients", "heldout": held, "batch": a.batch, "epochs": 2,
                                   "lr": 2e-5, "arms": arms, "info": info}))
print(json.dumps(info, indent=1))
