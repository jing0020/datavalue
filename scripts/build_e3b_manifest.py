"""E3b: selection test with matched free signals. For each estimator, the best
and the worst 32 trajectories by that estimator (one per task), with the free
signals held level, plus random matched batches. Values are then measured by
fine-tuning exactly as in E2 (scripts/e2_contested.py with this manifest).

  python scripts/build_e3b_manifest.py  -> data/e3b/manifest.json, arms.csv

Pool: the 981 E2 trajectories, already scored by E3a at K = 4 windows each
(results/kaggle/e3a/log.txt; data/e3a/e3_sketches.npz). They come from pool
repositories only, so the E2 test set stays unseen.

Matching.
  - one trajectory per task; 6-15 windows per trajectory (the middle 80%)
  - per-trajectory scores are residualised on the free signals (log windows,
    resolved, hit the turn limit, teacher pass rate p, p(1-p), turns,
    tool-error rate) before ranking, so "best" cannot mean "longer" or "resolved"
  - every arm, random included, fills the same quota per stratum (window bin
    x resolved), set from the sub-pool's own proportions, so the arms match each
    other and the pool on length and outcome
  - draws: tasks are split at random into 3 disjoint sub-pools; each draw
    selects within its sub-pool, so draws are independent and top/bottom of
    one draw share no task

Arms (comparison -> top / bottom, 3 draws each):
  less_probe    cos(Adam-preconditioned gradient, probe-set gradient)       LESS
  less_test     the same against the test-set gradient (oracle upper bound)
  tracin_probe  <gradient, probe-set gradient>                               TracIn
  warm_loss     the student's own loss on the trajectory (no gradient)
  coherence     batch-level, greedy: the 32 whose gradients cancel most
                ("diverse", top) or least ("coherent", bottom); not residualised
  random        matched random batches (baseline)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=32)
p.add_argument("--draws", type=int, default=3)
p.add_argument("--min-windows", type=int, default=6)
p.add_argument("--max-windows", type=int, default=15)
p.add_argument("--e3a-log", default=str(ROOT / "results/kaggle/e3a/log.txt"), help="E3a log (RESULT lines)")
p.add_argument("--sketches", default=str(ROOT / "data/e3a/e3_sketches.npz"), help="E3a output e3_sketches.npz")
p.add_argument("--out", default=str(ROOT / "data/e3b/manifest.json"))
a = p.parse_args()

E2 = json.loads((ROOT / "data/e2/manifest.json").read_text())
pool_rows = sorted({r for c in E2["arms"].values() for arm in c.values() for d in arm for r in d})

# ---- free signals ----------------------------------------------------------------------------
meta = pd.read_parquet(ROOT / "data/meta_all.parquet")
g = meta.groupby("instance_id").resolved.agg(["size", "sum"])
meta = meta.join(g, on="instance_id")
meta["p"] = ((meta["sum"] - meta.resolved) / (meta["size"] - 1)).where(meta["size"] > 1)
st = pd.read_parquet(ROOT / "data/traj_stats.parquet").set_index("row")
df = meta.loc[pool_rows, ["instance_id", "repo", "resolved", "exit", "p"]].join(
    st[["windows_16384", "turns", "tool_err_rate"]]).rename(columns={"windows_16384": "windows"})
df["p"] = df.p.fillna(df.p.mean())
df["learnability"] = df.p * (1 - df.p)
df["turn_limit"] = (df.exit == "max_iter").astype(float)
FREE = ["log_windows", "resolved", "turn_limit", "p", "learnability", "turns", "tool_err_rate"]
df["log_windows"] = np.log(df.windows)

# ---- E3a scores (K = 4) ----------------------------------------------------------------------
traj = {}
for line in Path(a.e3a_log).read_text().splitlines():
    if line.startswith("RESULT ") and '"kind":"traj"' in line:
        r = json.loads(line[7:])
        if r["K"] == 4:
            traj[r["row"]] = r
assert set(traj) == set(pool_rows)
# f[x] = [dot_test, cos_test, dot_probe, cos_probe, norm, pool alignment]
df["less_probe"] = [traj[r]["f"]["u"][3] for r in df.index]
df["less_test"] = [traj[r]["f"]["u"][1] for r in df.index]
df["tracin_probe"] = [traj[r]["f"]["g"][2] for r in df.index]
df["warm_loss"] = [traj[r]["loss"] for r in df.index]
SCORES = ["less_probe", "less_test", "tracin_probe", "warm_loss"]

X = np.column_stack([np.ones(len(df))] + [df[c].values for c in FREE])
for s in SCORES:
    beta = np.linalg.lstsq(X, df[s].values, rcond=None)[0]
    df[s + "_res"] = df[s].values - X @ beta

# Trajectory gradient (mean over its 4 scored windows) for the batch-level coherence arm.
z = np.load(a.sketches)
idx = {k: i for i, k in enumerate(z["keys"])}
G = z["g"].astype(np.float32)
VEC = {r: G[[idx[f"train|{r}|{j}"] for j in range(4) if f"train|{r}|{j}" in idx]].mean(0) for r in df.index}

# ---- draws: disjoint task sub-pools -----------------------------------------------------------
rng = np.random.default_rng(0)
tasks = np.array(sorted(df.instance_id.unique()), dtype=object)
rng.shuffle(tasks)
sub_of = {t: i % a.draws for i, t in enumerate(tasks)}
df["sub"] = df.instance_id.map(sub_of)
elig = df[(df.windows >= a.min_windows) & (df.windows <= a.max_windows)]


BINS = [(6, 7), (8, 9), (10, 11), (12, 15)]


def stratum(d):
    b = sum(d.windows > hi for _, hi in BINS[:-1])
    return b * 2 + d.resolved.astype(int)


def quotas(d):
    """Largest-remainder quotas per stratum, proportional to the sub-pool."""
    frac = stratum(d).value_counts(normalize=True).sort_index() * a.n
    q = np.floor(frac).astype(int)
    q[(frac - q).sort_values(ascending=False).index[:a.n - q.sum()]] += 1
    return q.to_dict()


def fill(d, order):
    """Take trajectories in `order`, one per task, until every stratum quota is met."""
    q, out, seen = quotas(d), [], set()
    s = stratum(d)
    for r in order:
        if d.loc[r, "instance_id"] not in seen and q.get(s[r], 0) > 0:
            out.append(int(r))
            seen.add(d.loc[r, "instance_id"])
            q[s[r]] -= 1
    assert len(out) == a.n, (len(out), q)
    return out


def pick_ranked(d, col, top):
    return fill(d, d.sort_values(col, ascending=not top).index)


def pick_random(d, seed):
    return fill(d, d.sample(frac=1, random_state=seed).index)


def pick_coherence(d, diverse, seed):
    """Greedy within the stratum quotas: start from a random trajectory, then add
    the one that keeps the window-weighted coherence |sum n g| / sum n |g|
    lowest (diverse) or highest (coherent)."""
    q, s = quotas(d), stratum(d)
    r0 = int(np.random.default_rng(seed).choice(d.index))
    out, seen = [r0], {d.loc[r0, "instance_id"]}
    q[s[r0]] -= 1
    S = d.loc[r0, "windows"] * VEC[r0]
    spread = d.loc[r0, "windows"] * np.linalg.norm(VEC[r0])
    while len(out) < a.n:
        cand = [r for r in d.index if d.loc[r, "instance_id"] not in seen and q.get(s[r], 0) > 0]
        n = d.loc[cand, "windows"].values[:, None]
        V = np.stack([VEC[r] for r in cand])
        coh = np.linalg.norm(S + n * V, axis=1) / (spread + n[:, 0] * np.linalg.norm(V, axis=1))
        r = int(cand[int(np.argmin(coh) if diverse else np.argmax(coh))])
        out.append(r)
        seen.add(d.loc[r, "instance_id"])
        q[s[r]] -= 1
        S = S + d.loc[r, "windows"] * VEC[r]
        spread += d.loc[r, "windows"] * np.linalg.norm(VEC[r])
    return out


arms = {s: {"top": [], "bottom": []} for s in SCORES}
arms["coherence"] = {"diverse": [], "coherent": []}
arms["random"] = {"matched": []}
for d in range(a.draws):
    sub = elig[elig["sub"] == d]
    for s in SCORES:
        arms[s]["top"].append(pick_ranked(sub, s + "_res", True))
        arms[s]["bottom"].append(pick_ranked(sub, s + "_res", False))
    arms["coherence"]["diverse"].append(pick_coherence(sub, True, 100 + d))
    arms["coherence"]["coherent"].append(pick_coherence(sub, False, 100 + d))
    arms["random"]["matched"].append(pick_random(sub, 200 + d))


# ---- balance report ---------------------------------------------------------------------------
def coherence(rows):
    S = sum(df.loc[r, "windows"] * VEC[r] for r in rows)
    return np.linalg.norm(S) / sum(df.loc[r, "windows"] * np.linalg.norm(VEC[r]) for r in rows)


recs = []
for c, aa in arms.items():
    for arm, draws in aa.items():
        for d, rows in enumerate(draws):
            b = df.loc[rows]
            assert b.instance_id.nunique() == len(rows) == a.n and (b["sub"] == d).all()
            recs.append({"comparison": c, "arm": arm, "draw": d, "windows": int(b.windows.sum()),
                         "resolved": b.resolved.mean(), "turn_limit": b.turn_limit.mean(), "p": b.p.mean(),
                         "learnability": b.learnability.mean(), "turns": b.turns.mean(),
                         "tool_err_rate": b.tool_err_rate.mean(), "repos": b.repo.nunique(),
                         **{s: b[s].mean() for s in SCORES}, "coherence": coherence(rows)})
tab = pd.DataFrame(recs)
summary = tab.groupby(["comparison", "arm"]).mean(numeric_only=True).drop(columns="draw")
pd.set_option("display.width", 250)
print(summary.round(3).to_string())
for c in ("less_probe", "less_test", "tracin_probe", "warm_loss"):
    for c2 in ("less_probe", "less_test", "tracin_probe", "warm_loss"):
        if c < c2:
            ov = np.mean([len(set(arms[c]["top"][d]) & set(arms[c2]["top"][d])) / a.n for d in range(a.draws)])
            print(f"top-set overlap {c} / {c2}: {ov:.0%}")

out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"budget": E2["budget"], "test": E2["test"], "probe": E2["probe"], "warm": E2["warm"],
                           "arms": arms, "summary": {}}, indent=0))
tab.to_csv(out.parent / "arms.csv", index=False)
n_runs = sum(len(dr) for aa in arms.values() for dr in aa.values())
print(f"{n_runs} runs, {tab.windows.sum()} windows; written {out}")
