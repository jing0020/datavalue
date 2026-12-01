"""E3b: does selecting by an estimator give more valuable data?

  python scripts/e3b_analyze.py results/kaggle/e3b-1/log.txt results/kaggle/e3b-2/log.txt
      -> results/e3b/report.md

Value of a run = improvement over the warm student on the E2 test set (loss and
action loss: drop; next tool / next action: gain). For each estimator, paired
by draw (each draw selects from its own disjoint task sub-pool, and the random
batch of that draw comes from the same sub-pool):
  top - bottom     does the estimator separate good from bad data?
  top - random     does selecting by it beat not selecting?
95% intervals use t with n - 1 degrees of freedom over draws.
Also: which tool the student predicts at the 48 decision points, warm vs after
training, to diagnose the drop in next-tool agreement seen in E2.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78}
METRICS = [("loss", 1), ("action_loss", 1), ("next_tool", -1), ("next_action", -1)]
HI = {"coherence": "diverse"}
LO = {"coherence": "coherent"}


def load(paths):
    out = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.startswith("RESULT "):
                try:
                    out.append(json.loads(line[7:]))
                except ValueError:
                    pass
    return out


def ci(d):
    d = np.asarray(d, float)
    if len(d) < 2:
        return f"{d.mean():+.4f}", "n/a"
    h = T95.get(len(d) - 1, 2.0) * d.std(ddof=1) / np.sqrt(len(d))
    return f"{d.mean():+.4f}", f"[{d.mean() - h:+.4f}, {d.mean() + h:+.4f}]"


def main(paths, out="results/e3b/report.md"):
    rs = load(paths)
    warm = [r for r in rs if r["kind"] == "warm"]
    runs = {r["id"]: r for r in rs if r["kind"] == "run"}
    w = {k: float(np.mean([x[k] for x in warm])) for k, _ in METRICS}
    by = defaultdict(lambda: defaultdict(dict))
    for r in runs.values():
        by[r["comparison"]][r["arm"]][r["draw"]] = r

    def val(r, k, s):
        return s * (w[k] - r[k])

    L = ["# E3b: selection test with matched free signals", "",
         f"Warm student: loss {w['loss']:.4f}, action loss {w['action_loss']:.4f}, next tool "
         f"{w['next_tool']:.3f}, next action {w['next_action']:.3f} (greedy, no repetition penalty; "
         f"{len(warm)} evaluations). {len(runs)} runs.", "",
         "Value = improvement over the warm student (positive = helped).", "",
         "## Values by arm (mean ± sd over draws)", "",
         "| estimator | arm | draws | windows | loss | action loss | next tool | next action |",
         "|---|---|---|---|---|---|---|---|"]
    for c in sorted(by):
        for arm in sorted(by[c]):
            v = list(by[c][arm].values())
            cells = [f"{np.mean([val(r, k, s) for r in v]):+.4f} ± "
                     f"{np.std([val(r, k, s) for r in v], ddof=1) if len(v) > 1 else 0:.4f}" for k, s in METRICS]
            L.append(f"| {c} | {arm} | {len(v)} | {np.mean([r['windows'] for r in v]):.0f} | " + " | ".join(cells) + " |")
    L += ["", "## Paired contrasts (mean and 95% interval over draws)", "",
          "| estimator | contrast | metric | difference | 95% interval | n |", "|---|---|---|---|---|---|"]
    rnd = by.get("random", {}).get("matched", {})
    for c in sorted(by):
        if c == "random":
            continue
        hi, lo = HI.get(c, "top"), LO.get(c, "bottom")
        pairs = [(f"{hi} − {lo}", by[c].get(hi, {}), by[c].get(lo, {})),
                 (f"{hi} − random", by[c].get(hi, {}), rnd),
                 (f"{lo} − random", by[c].get(lo, {}), rnd)]
        for name, A, B in pairs:
            ds = sorted(set(A) & set(B))
            if not ds:
                continue
            for k, s in METRICS[:2] + METRICS[3:]:
                m, h = ci([val(A[d], k, s) - val(B[d], k, s) for d in ds])
                L.append(f"| {c} | {name} | {k} | {m} | {h} | {len(ds)} |")
    # Next-tool diagnosis: which tool is predicted, warm vs trained.
    def tools(r):
        return Counter((e["got"][0] if e.get("got") else "none") for e in r.get("examples", []))
    if warm and len(warm[0].get("examples", [])) > 3:
        ref = Counter(e["ref"][0] for e in warm[0]["examples"])
        wt = sum((tools(x) for x in warm), Counter())
        rt = sum((tools(r) for r in runs.values()), Counter())
        names = sorted(set(ref) | set(wt) | set(rt))
        L += ["", "## Predicted tool at the decision points", "",
              "| tool | reference | warm (per evaluation) | after training (mean per run) |", "|---|---|---|---|"]
        for t in names:
            L.append(f"| {t} | {ref.get(t, 0)} | {wt.get(t, 0) / len(warm):.1f} | {rt.get(t, 0) / max(len(runs), 1):.1f} |")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--out" in args:
        i = args.index("--out")
        main(args[:i] + args[i + 2:], args[i + 1])
    else:
        main(args)
