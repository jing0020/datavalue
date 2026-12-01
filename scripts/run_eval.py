"""Score the scorers against ground truth. Writes results/report.json + report.md.

Metrics
  LDS            Spearman, over random subsets, of sum(batch scores in subset) vs -test loss
                 (linear datamodeling score; the standard counterfactual metric)
  datamodel rho  Spearman of batch scores vs ridge-datamodel batch values
  corrupt AUROC  can the score separate real batches from corrupted ones? (no training needed)
  selection      test loss after training on the scorer's top half vs bottom half
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

p = argparse.ArgumentParser()
p.add_argument("--exp", default="data/exp")
p.add_argument("--scores", default="results/scores.json")
p.add_argument("--gt", default="results/groundtruth.jsonl")
p.add_argument("--out", default="results/report")
p.add_argument("--boot", type=int, default=2000)
a = p.parse_args()

batches = json.loads((Path(a.exp) / "batches.json").read_text())
bids = [b["batch_id"] for b in batches]
btype = {b["batch_id"]: b["type"] for b in batches}
sc_file = json.loads(Path(a.scores).read_text())
scores = sc_file["scores"]
runs = [json.loads(l) for l in Path(a.gt).read_text().splitlines()]
base = next(r for r in runs if r["kind"] == "base")["test_loss"]
subs = [r for r in runs if r["kind"] == "subset"]
reps = {r["name"].split("-")[1]: r for r in runs if r["kind"] == "repeat"}
sel = {r["name"]: r["test_loss"] for r in runs if r["kind"] == "select"}

X = np.array([[b in set(r["batches"]) for b in bids] for r in subs], float)
y = -np.array([r["test_loss"] for r in subs])          # higher = better model
rng = np.random.default_rng(0)


def lds(vec):
    pred = X @ vec
    rho = spearmanr(pred, y).statistic
    bs = []
    for _ in range(a.boot):
        ix = rng.integers(0, len(y), len(y))
        bs.append(spearmanr(pred[ix], y[ix]).statistic)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return float(rho), float(lo), float(hi)


# ground-truth batch values from a ridge datamodel on the subset runs
dm = Ridge(alpha=1.0).fit(X, y)
gt_val = dict(zip(bids, dm.coef_.tolist()))
is_real = np.array([btype[b] not in ("mismatch", "garbled") for b in bids])

# noise ceiling: same subset, different training seed
pairs = [(subs[int(i)]["test_loss"], r["test_loss"]) for i, r in reps.items() if int(i) < len(subs)]
seed_sd = float(np.std([x - z for x, z in pairs]) / np.sqrt(2)) if pairs else None

# Hard setting: remove the easy signal. Regress the outcome on the number of
# garbled batches in the subset and ask whether scores of the remaining batches
# explain what is left.
easy = np.array([btype[b] == "garbled" for b in bids])
n_easy = X[:, easy].sum(1)
resid = y - np.polyval(np.polyfit(n_easy, y, 1), n_easy)
hard_sd = float(resid.std())


def lds_hard(vec):
    pred = X[:, ~easy] @ vec[~easy]
    rho = spearmanr(pred, resid).statistic
    bs = []
    for _ in range(a.boot):
        ix = rng.integers(0, len(y), len(y))
        bs.append(spearmanr(pred[ix], resid[ix]).statistic)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return float(rho), float(lo), float(hi)


rows = []
for name, d in scores.items():
    v = np.array([d[b] for b in bids])
    rho, lo, hi = lds(v)
    h, hlo, hhi = lds_hard(v)
    row = {"scorer": name, "LDS": rho, "LDS_lo": lo, "LDS_hi": hi,
           "LDS_hard": h, "LDS_hard_lo": hlo, "LDS_hard_hi": hhi,
           "datamodel_rho": float(spearmanr(v, dm.coef_).statistic),
           "corrupt_AUROC": float(roc_auc_score(is_real, v)),
           "top_loss": sel.get(f"top/{name}"), "bottom_loss": sel.get(f"bottom/{name}")}
    rows.append(row)
rows.sort(key=lambda r: -r["LDS"])

by_type = {}
for t in dict.fromkeys(btype.values()):
    by_type[t] = float(np.mean([gt_val[b] for b in bids if btype[b] == t]))

rep = {"model": sc_file["model"], "n_subsets": len(subs), "base_loss": base,
       "subset_loss_mean": float(-y.mean()), "subset_loss_sd": float(y.std()),
       "seed_noise_sd": seed_sd, "hard_residual_sd": hard_sd, "scorers": rows, "gt_value_by_type": by_type,
       "gt_value": gt_val, "cost_sec": sc_file.get("cost_sec"),
       "gt_train_sec_per_run": float(np.mean([r["sec"] for r in subs]))}
Path(a.out + ".json").write_text(json.dumps(rep, indent=1))

f = lambda x: "—" if x is None else f"{x:.3f}"
md = [f"# Results ({rep['model']})", "",
      f"- base test loss **{base:.3f}**; after training on a random half of the pool: "
      f"**{rep['subset_loss_mean']:.3f} ± {rep['subset_loss_sd']:.3f}** (sd across {len(subs)} subsets)",
      f"- seed-to-seed noise on the same subset: sd {f(seed_sd)}",
      f"- LDS-hard: garbled batches' effect regressed out; remaining outcome sd {hard_sd:.3f}", "",
      "| scorer | LDS (95% CI) | LDS-hard (95% CI) | datamodel ρ | corrupt AUROC | loss: top half | loss: bottom half |",
      "|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| `{r['scorer']}` | {r['LDS']:.2f} ({r['LDS_lo']:.2f}, {r['LDS_hi']:.2f}) | "
              f"{r['LDS_hard']:.2f} ({r['LDS_hard_lo']:.2f}, {r['LDS_hard_hi']:.2f}) | {r['datamodel_rho']:.2f} | {r['corrupt_AUROC']:.2f} | {f(r['top_loss'])} | {f(r['bottom_loss'])} |")
md += ["", "Ground-truth batch value by type (datamodel coefficient = test-loss reduction from including one batch):", "",
       "| type | mean value |", "|---|---|"]
md += [f"| {t} | {v:+.4f} |" for t, v in by_type.items()]
md += ["", "Scorer cost (seconds, whole pool): " + ", ".join(f"{k} {v}" for k, v in (rep["cost_sec"] or {}).items()),
       f"Ground-truth cost: {rep['gt_train_sec_per_run']:.0f}s per training run."]
Path(a.out + ".md").write_text("\n".join(md) + "\n")
print("\n".join(md))
