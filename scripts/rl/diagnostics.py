"""Offline checks (no GPU) on saved Phase 1-3 data; see docs/rl/diagnostics.md.

1. Reliability of the R3 gradient-alignment score (data/rl/r3/grads.npz): split-half
   agreement of the score between two halves of the informative probe tasks, how
   similar task gradients are to one another, and whether any shared direction dominates.
2. Gradient size and completion tokens by the target's pass rate (easy vs hard).
3. Cheaper model as proxy for a bigger target: bands of the untrained 0.5B's pass rate
   against the untrained 1.5B's (data/rl/q2/rollouts_base05/base15.jsonl.gz).
Writes results/rl/diagnostics/report.md.
"""
import collections
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
out = []
P = {i: r["p"] for i, r in json.loads((ROOT / "data/rl/r2_pool.json").read_text())["tasks"].items()}

# 1. alignment-score reliability
z = np.load(ROOT / "data/rl/r3/grads.npz")
ids, probe, G = z["ids"], z["probe"].astype(bool), z["sketch"].astype(np.float64)
norm, tokens = z["norm"], z["tokens"]
nz = np.linalg.norm(G, axis=1) > 0
U = np.zeros_like(G)
U[nz] = G[nz] / np.linalg.norm(G[nz], axis=1, keepdims=True)
inf, cand = probe & nz, ~probe & nz
t = G[inf].mean(0)
t /= np.linalg.norm(t)
score = U[cand] @ t
rng = np.random.default_rng(0)
pi = np.where(inf)[0]
half = []
for _ in range(20):
    rng.shuffle(pi)
    a, b = pi[: len(pi) // 2], pi[len(pi) // 2:]
    half.append(spearmanr(U[cand] @ G[a].mean(0), U[cand] @ G[b].mean(0))[0])
sub = rng.choice(np.where(cand)[0], 400, replace=False)
M = (U[sub] @ U[sub].T)[np.triu_indices(400, 1)]
s = np.linalg.svd(U[cand] - U[cand].mean(0), compute_uv=False)
d = G.shape[1]
out += ["# Offline diagnostics", "", "## 1. R3 gradient-alignment score", "",
        "| quantity | value |", "|---|---|",
        f"| probe tasks / with a gradient (mixed) | {probe.sum()} / {inf.sum()} |",
        f"| candidate tasks | {cand.sum()} |",
        f"| alignment score (cosine to mean probe gradient): mean, sd | {score.mean():+.3f}, {score.std():.3f} |",
        f"| split-half agreement of the score (Spearman, 20 random halves) | {np.mean(half):.2f} |",
        f"| mean abs. cosine between two task gradients | {np.abs(M).mean():.3f} |",
        f"| same for random vectors of this dimension ({d}) | {np.sqrt(2 / (np.pi * d)):.3f} |",
        f"| share of variance on the largest direction / top 10 | {s[0]**2 / (s**2).sum():.3f} / {(s[:10]**2).sum() / (s**2).sum():.3f} |",
        f"| Spearman of score with completion tokens / gradient size | {spearmanr(score, tokens[cand])[0]:+.2f} / {spearmanr(score, norm[cand])[0]:+.2f} |",
        ""]

# 2. gradient size by pass rate
p = np.array([P[i] for i in ids])
out += ["## 2. Gradient size by the target's pass rate (8 rollouts)", "",
        "| p | tasks | median gradient size | median completion tokens (8 rollouts) |", "|---|---|---|---|"]
for v in sorted(set(p)):
    m = (p == v) & nz
    if m.sum():
        out.append(f"| {round(v * 8)}/8 | {m.sum()} | {np.median(norm[m]):.2f} | {np.median(tokens[m]):.0f} |")
out.append("")


# 3. cheaper model for a bigger target
def load(f):
    R = {}
    for line in gzip.open(f, "rt"):
        x = json.loads(line)
        R[x["id"]] = float(np.mean(x["rewards"]))
    return R


sm, bg = load(ROOT / "data/rl/q2/rollouts_base05.jsonl.gz"), load(ROOT / "data/rl/q2/rollouts_base15.jsonl.gz")
common = sorted(set(sm) & set(bg))


def band(v):
    return "never" if v == 0 else "always" if v == 1 else "hard" if v <= .25 else "middle" if v < .75 else "easy"


order = ["never", "hard", "middle", "easy", "always"]
T = collections.Counter((band(sm[i]), band(bg[i])) for i in common)
lp = lambda ii: np.mean([bg[i] * (1 - bg[i]) for i in ii])  # noqa: E731
out += ["## 3. Cheaper model (untrained 0.5B) screening for a bigger target (untrained 1.5B)", "",
        f"{len(common)} pool tasks, 8 rollouts each. Rows: band by the 0.5B's pass rate. Columns: share of the "
        f"row in each band of the 1.5B's pass rate. Spearman of the two pass rates: "
        f"{spearmanr([sm[i] for i in common], [bg[i] for i in common])[0]:.2f}.", "",
        "| 0.5B band | share of pool | " + " | ".join(f"1.5B {c}" for c in order) + " | 1.5B mean p(1-p) |",
        "|---" * (len(order) + 3) + "|"]
for r in order:
    rows = [i for i in common if band(sm[i]) == r]
    out.append(f"| {r} | {len(rows) / len(common):.0%} | " +
               " | ".join(f"{T[(r, c)] / len(rows):.0%}" for c in order) + f" | {lp(rows):.3f} |")
out.append(f"| all | 100% | " + " | ".join("" for _ in order) + f" | {lp(common):.3f} |")
(ROOT / "results/rl/diagnostics").mkdir(parents=True, exist_ok=True)
(ROOT / "results/rl/diagnostics/report.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
