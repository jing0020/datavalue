"""Analyse RL arm runs (scripts/rl/run_arms.py logs).

  python scripts/rl/analyze_arms.py results/rl/r2/log_*.txt [--ref random] [--out results/rl/r2/report.md]

Value of a run = its held-out pass rate minus the baseline (mean of the
starting model's evaluations). For every arm: mean gain with a t-interval over
draws; and paired against the reference arm (same draw): mean difference,
t-interval and per-draw values. Also greedy pass rate and completion length.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("logs", nargs="+")
ap.add_argument("--ref", default="random")
ap.add_argument("--out", default=None)
a = ap.parse_args()

rs = [json.loads(l[7:]) for f in a.logs for l in Path(f).read_text().splitlines() if l.startswith("RESULT ")]
base = [r["pass_rate"] for r in rs if r["kind"] == "baseline"]
runs = {}
for r in rs:
    if r["kind"] == "run":
        runs[(r["arm"], r["draw"])] = r          # a later copy of the same run wins
fails = [r for r in rs if r["kind"] == "failed"]
if not base or not runs:
    raise SystemExit(f"need a baseline and runs: {len(base)} baseline, {len(runs)} runs")
b0 = float(np.mean(base))


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), float("nan"), float("nan")
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


by = defaultdict(dict)
for (arm, d), r in runs.items():
    by[arm][d] = r
L = [f"# Arm results ({', '.join(Path(f).name for f in a.logs)})", "",
     f"Baseline: {', '.join(f'{x:.4f}' for x in base)} (mean {b0:.4f}). {len(runs)} runs, {len(fails)} failed.", "",
     "| arm | draws | gain [95% CI] | greedy gain | tokens | groups without signal |", "|---|---|---|---|---|---|"]
g0 = float(np.mean([r["greedy_pass"] for r in rs if r["kind"] == "baseline" and "greedy_pass" in r] or [np.nan]))
for arm in sorted(by):
    v = list(by[arm].values())
    m, lo, hi = ci([r["pass_rate"] - b0 for r in v])
    L.append(f"| {arm} | {len(v)} | {m:+.4f} [{lo:+.4f}, {hi:+.4f}] | "
             f"{np.mean([r['greedy_pass'] for r in v]) - g0:+.3f} | {np.mean([r['comp_tokens'] for r in v]):.0f} | "
             f"{np.mean([np.mean(r['zero_std']) for r in v]):.2f} |")
if a.ref in by:
    L += ["", f"Paired against `{a.ref}` (same draw):", "",
          "| arm | pairs | difference [95% CI] | per draw |", "|---|---|---|---|"]
    for arm in sorted(by):
        if arm == a.ref:
            continue
        ds = sorted(set(by[arm]) & set(by[a.ref]))
        d = [by[arm][i]["pass_rate"] - by[a.ref][i]["pass_rate"] for i in ds]
        if d:
            m, lo, hi = ci(d)
            L.append(f"| {arm} | {len(d)} | {m:+.4f} [{lo:+.4f}, {hi:+.4f}] | {', '.join(f'{x:+.3f}' for x in d)} |")
text = "\n".join(L)
print(text)
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n")
