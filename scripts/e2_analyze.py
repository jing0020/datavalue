"""Summarise E2 from Kaggle logs (RESULT lines) or e2_results.jsonl files.

  python scripts/e2_analyze.py results/kaggle/e2-*/log.txt  -> results/e2/report.md

Value of a run = improvement over the warmed-up student on the test set:
  loss          warm loss - loss after training (all assistant tokens)
  action_loss   the same on environment tool-call tokens
  next_action   agreement after - agreement before (same tool and target)
Arms are compared draw by draw. Draws are independent samples of data (and for
comparison a, the same tasks in both arms), so the spread across draws includes
which trajectories were drawn. With 3 draws the 95% interval uses t = 4.30.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57}
METRICS = [("loss", 1), ("action_loss", 1), ("next_tool", -1), ("next_action", -1)]


def load(paths):
    out = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            line = line.strip()
            if line.startswith("RESULT "):
                line = line[7:]
            if line.startswith("{"):
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def main(paths, out="results/e2/report.md"):
    rs = load(paths)
    warm = [r for r in rs if r["kind"] == "warm"]
    runs = {r["id"]: r for r in rs if r["kind"] == "run"}   # last copy wins
    if not warm or not runs:
        sys.exit(f"need a warm baseline and runs; got {len(warm)} warm, {len(runs)} runs")
    w = {k: float(np.mean([x[k] for x in warm])) for k, _ in METRICS}
    lines = ["# E2 results", "",
             f"Warm student on the test set: loss {w['loss']:.4f}, action loss {w['action_loss']:.4f}, "
             f"next tool {w['next_tool']:.3f}, next action {w['next_action']:.3f} "
             f"({len(warm)} warm evaluation(s); spread {np.ptp([x['loss'] for x in warm]):.4f}).", "",
             "Value = improvement over the warm student (positive = the data helped).", ""]
    by = defaultdict(lambda: defaultdict(dict))
    for r in runs.values():
        by[r["comparison"]][r["arm"]][r["draw"]] = r

    def val(r, k, sign):
        return sign * (w[k] - r[k])

    for comp in sorted(by):
        arms = list(by[comp])
        lines += [f"## {comp}", "",
                  "| arm | draws | windows | loss | action loss | next tool | next action | loss per 100 windows |",
                  "|---|---|---|---|---|---|---|---|"]
        for arm in arms:
            v = list(by[comp][arm].values())
            cells = []
            for k, s in METRICS:
                x = [val(r, k, s) for r in v]
                cells.append(f"{np.mean(x):+.4f} ± {np.std(x, ddof=1) if len(x) > 1 else 0:.4f}")
            per = np.mean([val(r, "loss", 1) / r["windows"] * 100 for r in v])
            lines.append(f"| {arm} | {len(v)} | {np.mean([r['windows'] for r in v]):.0f} | "
                         + " | ".join(cells) + f" | {per:+.4f} |")
        lines += ["", "Paired differences (first arm minus other), mean and 95% interval over draws:", ""]
        lines += ["| contrast | metric | difference | 95% interval | n |", "|---|---|---|---|---|"]
        ref = arms[0]
        for other in arms[1:]:
            draws = sorted(set(by[comp][ref]) & set(by[comp][other]))
            for k, s in METRICS:
                d = [val(by[comp][ref][i], k, s) - val(by[comp][other][i], k, s) for i in draws]
                if len(d) > 1:
                    h = T95.get(len(d) - 1, 2.0) * np.std(d, ddof=1) / np.sqrt(len(d))
                    ci = f"[{np.mean(d) - h:+.4f}, {np.mean(d) + h:+.4f}]"
                else:
                    ci = "n/a"
                lines.append(f"| {ref} − {other} | {k} | {np.mean(d):+.4f} | {ci} | {len(d)} |")
        lines.append("")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
