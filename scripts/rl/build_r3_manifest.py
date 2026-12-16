"""Phase 3 (R3) manifest: does anything beyond learnability matter once it is matched?

Candidates: the pool's mixed tasks (0 < p < 1 under the warm-2 target, 8 rollouts),
minus the gradient probe set. Every batch takes the same number of tasks from
each pass-rate stratum (p = 1/8 ... 7/8, proportional to the candidates), so all
arms have the same learnability mix; a signal only decides which tasks are taken
within each stratum.
  matched     random within strata (the reference)
  align_hi /  top / bottom third (within each stratum) by cosine of the task's
  align_lo    policy gradient with the mean probe gradient (GradAlign-style;
              data/rl/r3/grads.npz from scripts/rl/r3_grads.py)
  tests_hi /  top / bottom third by number of unit tests (verifier strength)
  tests_lo
  div_hi /    greedy within strata: each next task the least (div_hi) or most
  div_lo      (div_lo) similar to those already chosen (MiniLM embeddings)
128 tasks, 8 draws.

  python scripts/rl/build_r3_manifest.py [--grads data/rl/r3/grads.npz] -> data/rl/r3_manifest.json
"""
import argparse
import gzip
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--grads", default=str(ROOT / "data/rl/r3/grads.npz"))
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--draws", type=int, default=8)
ap.add_argument("--out", default=str(ROOT / "data/rl/r3_manifest.json"))
a = ap.parse_args()

pool = json.loads((ROOT / "data/rl/r2_pool.json").read_text())["tasks"]
held = json.loads((ROOT / "data/rl/r0_split.json").read_text())["heldout"]
R = {}
for f in sorted((ROOT / "data/rl/r2_pool").glob("rollouts_part*.jsonl.gz")):
    for line in gzip.open(f, "rt"):
        x = json.loads(line)
        R[x["id"]] = float(np.mean(x["rewards"]))
ids = sorted(set(pool) & set(R))                     # row order of data/rl/q2/embed_minilm.npy
E = np.load(ROOT / "data/rl/q2/embed_minilm.npy")
emb = {i: E[j] for j, i in enumerate(ids)}

z = np.load(a.grads)
gid, probe, S = list(z["ids"]), z["probe"].astype(bool), z["sketch"].astype(np.float32)
G = {i: S[j] for j, i in enumerate(gid)}
pv = S[probe]
pv = pv[np.linalg.norm(pv, axis=1) > 0]
target = pv.mean(0)
target /= np.linalg.norm(target)
probe_ids = {i for i, f in zip(gid, probe) if f}
cand = [i for i in ids if 0 < R[i] < 1 and i not in probe_ids and i in G and np.linalg.norm(G[i]) > 0]
align = {i: float(G[i] @ target / np.linalg.norm(G[i])) for i in cand}
ntests = {i: pool[i]["n_tests"] + random.Random(i).random() * 1e-3 for i in cand}   # random tie-break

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


def greedy(d, spread):
    rng = random.Random(f"div-{spread}-{d}")
    chosen, left = [], {s: list(v) for s, v in strata.items()}
    need = dict(quota)
    first_s = max(need, key=need.get)
    first = rng.choice(left[first_s])
    chosen.append(first)
    left[first_s].remove(first)
    need[first_s] -= 1
    C = np.array([emb[first]])
    while sum(need.values()) > 0:
        best, best_s, best_v = None, None, None
        for s, v in left.items():
            if need[s] == 0 or not v:
                continue
            M = np.array([emb[i] for i in v]) @ C.T            # similarity to chosen
            score = M.max(1) if spread else M.mean(1)
            j = int(np.argmin(score) if spread else np.argmax(score))
            val = score[j]
            if best is None or (val < best_v if spread else val > best_v):
                best, best_s, best_v = v[j], s, val
        chosen.append(best)
        left[best_s].remove(best)
        need[best_s] -= 1
        C = np.vstack([C, emb[best]])
    return chosen


arms = {"matched": windowed(strata, "matched"),
        "align_hi": windowed(thirds(align, True), "align_hi"), "align_lo": windowed(thirds(align, False), "align_lo"),
        "tests_hi": windowed(thirds(ntests, True), "tests_hi"), "tests_lo": windowed(thirds(ntests, False), "tests_lo"),
        "div_hi": [greedy(d, True) for d in range(a.draws)], "div_lo": [greedy(d, False) for d in range(a.draws)]}


def sim(batch):
    X = np.array([emb[i] for i in batch])
    M = X @ X.T
    n = len(batch)
    return (M.sum() - n) / (n * (n - 1))


info = {"candidates": len(cand), "probe_tasks_with_signal": int(len(pv)), "quota": quota}
for k, v in arms.items():
    flat = [i for b in v for i in b]
    info[k] = {"mean_p": round(float(np.mean([R[i] for i in flat])), 4),
               "mean_learnability": round(float(np.mean([R[i] * (1 - R[i]) for i in flat])), 4),
               "mean_align": round(float(np.mean([align[i] for i in flat])), 4),
               "mean_tests": round(float(np.mean([pool[i]["n_tests"] for i in flat])), 2),
               "mean_similarity": round(float(np.mean([sim(b) for b in v])), 4),
               "distinct_tasks": len(set(flat))}
Path(a.out).write_text(json.dumps({"name": "r3_beyond_learnability", "heldout": held, "batch": a.batch,
                                   "epochs": 2, "lr": 2e-5, "arms": arms, "info": info}))
print(json.dumps(info, indent=1))
