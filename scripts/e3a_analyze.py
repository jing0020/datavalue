"""E3a: do training-free estimators predict the measured value of the 33 E2 batches?

  python scripts/e3a_analyze.py results/kaggle/e3a/log.txt  -> results/e3a/report.md
  python scripts/e3a_analyze.py runs/e3a/log.txt --e2-logs runs/e2/log.txt --out runs/e3a/report.md

Measured value (from the E2 logs): warm test loss minus test loss after
training on the batch, for all assistant tokens and for action tokens.

Estimators per batch:
  free        training steps (windows), trajectories, distinct tasks and repos,
              resolved share, teacher pass rate p (leave-one-out over the task's
              other rollouts), learnability p(1-p), turns, tool-error rate
  loss        warm loss of the batch's trajectories (sampled windows)
  gradient    per variant (g all tokens, ga action tokens, u/ua Adam-preconditioned):
              mean_cos_T    mean over trajectories of cos(g_traj, g_T)      LESS
              mean_dot_T    mean of <g_traj, g_T>                          TracIn
              batch_dot_T   <sum over steps of g, g_T>   first-order loss drop of the batch
              batch_cos_T   cos(sum over steps of g, g_T)
              unit_dot_T    <sum over steps of unit(g), unit(g_T)>  steps normalised
              coherence     |sum of steps| / sum of |steps|  (low = diverse batch)
              learnalign    mean of p(1-p) * cos(g_traj, pool mean)   (as in the paper)
              learnalign_T  mean of p(1-p) * cos(g_traj, g_T)
            T = test (the windows value is measured on: an upper bound) or probe
            (held-out repos: what production would have).
Checks: Spearman correlation over the 33 batches; agreement with the two paired
contrasts E2 resolved (b: 4x8 < 1x32; a: turn-limit < resolved), per draw;
leave-one-out R^2 of a linear fit, alone and on top of the free signals.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
E2_LOGS = [ROOT / "results/kaggle/e2-ab/log.txt", ROOT / "results/kaggle/e2-cde/log.txt"]
CONTRASTS = [("b_rollouts", "1x32_tasks", "4x8_tasks"), ("a_outcome", "resolved", "turn_limit")]


def results(path):
    for line in Path(path).read_text().splitlines():
        if line.startswith("RESULT "):
            try:
                yield json.loads(line[7:])
            except ValueError:
                pass


def measured(e2_logs=E2_LOGS):
    rs = [r for p in e2_logs for r in results(p)]
    w = next(r for r in rs if r["kind"] == "warm")
    return {r["id"]: {"v_loss": w["loss"] - r["loss"], "v_action": w["action_loss"] - r["action_loss"]}
            for r in rs if r["kind"] == "run"}


def free_features(manifest):
    meta = pd.read_parquet(ROOT / "data/meta_all.parquet")
    g = meta.groupby("instance_id").resolved.agg(["size", "sum"])
    meta = meta.join(g, on="instance_id")
    meta["p"] = ((meta["sum"] - meta.resolved) / (meta["size"] - 1)).where(meta["size"] > 1)
    stats = pd.read_parquet(ROOT / "data/traj_stats.parquet").set_index("row")
    out = {}
    for c, arms in manifest["arms"].items():
        for arm, draws in arms.items():
            for d, rows in enumerate(draws):
                m, s = meta.loc[rows], stats.reindex(rows)
                p = m.p.fillna(m.p.mean())
                out[f"{c}|{arm}|{d}"] = {
                    "trajectories": len(rows), "tasks": m.instance_id.nunique(), "repos": m.repo.nunique(),
                    "resolved": m.resolved.mean(), "p": p.mean(), "p(1-p)": (p * (1 - p)).mean(),
                    "turns": s.turns.mean(), "tool_err_rate": s.tool_err_rate.mean(),
                    "tokens": s.tokens.sum(), "_p": dict(zip(rows, p))}
    return out


def gradient_features(e3, free, K):
    traj = {r["row"]: r for r in e3 if r["kind"] == "traj" and r["K"] == K}
    out = {}
    for b in (r for r in e3 if r["kind"] == "batch" and r["K"] == K):
        rows = [int(x) for x in free[b["id"]]["_p"]]
        p = free[b["id"]]["_p"]
        ts = [traj[r] for r in rows if r in traj]
        f = {"windows": b["windows"],
             "warm_loss": np.mean([t["loss"] for t in ts]),
             "warm_loss_steps": sum(t["loss"] * t["nw"] for t in ts),
             "warm_action_loss": np.nanmean([t["action_loss"] if t["action_loss"] is not None else np.nan
                                             for t in ts])}
        for x, v in b["f"].items():
            for T, i_dot, i_cos, i_unit in (("test", 0, 1, 4), ("probe", 2, 3, 5)):
                f[f"{x}.batch_dot_{T}"] = v[i_dot]
                f[f"{x}.batch_cos_{T}"] = v[i_cos]
                f[f"{x}.unit_dot_{T}"] = v[i_unit]
            f[f"{x}.coherence"] = v[6]
            tf = [(t["f"][x], p[t["row"]]) for t in ts if x in t["f"]]
            for T, i_dot, i_cos in (("test", 0, 1), ("probe", 2, 3)):
                f[f"{x}.mean_dot_{T}"] = np.mean([z[i_dot] for z, _ in tf])
                f[f"{x}.mean_cos_{T}"] = np.mean([z[i_cos] for z, _ in tf])
                f[f"{x}.learnalign_{T}"] = np.mean([q * (1 - q) * z[i_cos] for z, q in tf])
            f[f"{x}.learnalign"] = np.mean([q * (1 - q) * z[5] for z, q in tf])
        out[b["id"]] = f
    return out


def loo_r2(X, y):
    X = np.column_stack([np.ones(len(y)), X])
    pred = np.empty(len(y))
    for i in range(len(y)):
        k = np.arange(len(y)) != i
        beta = np.linalg.lstsq(X[k], y[k], rcond=None)[0]
        pred[i] = X[i] @ beta
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def contrast_agreement(df, col, target):
    """Per draw: does the estimator order the arms of each resolved contrast as measured?"""
    hits = n = 0
    for c, hi, lo in CONTRASTS:
        for d in range(3):
            a_, b_ = f"{c}|{hi}|{d}", f"{c}|{lo}|{d}"
            if a_ in df.index and b_ in df.index:
                n += 1
                hits += np.sign(df.loc[a_, col] - df.loc[b_, col]) == np.sign(df.loc[a_, target] - df.loc[b_, target])
    return f"{hits}/{n}"


def main(paths, out=ROOT / "results/e3a/report.md", e2_logs=E2_LOGS):
    manifest = json.loads((ROOT / "data/e2/manifest.json").read_text())
    e3 = [r for p in paths for r in results(p)]
    val, free = measured(e2_logs), free_features(manifest)
    FREE = ["windows", "trajectories", "tasks", "repos", "resolved", "p", "p(1-p)", "turns", "tool_err_rate", "tokens"]
    lines = ["# E3a: estimators against the measured value of the 33 E2 batches", ""]
    tgt = next((r for r in e3 if r["kind"] == "targets"), None)
    if tgt:
        lines += [f"Target windows: {tgt['windows']}.", ""]
    for K in sorted({r["K"] for r in e3 if r["kind"] == "batch"}):
        gf = gradient_features(e3, free, K)
        df = pd.DataFrame({i: {**val[i], **{k: v for k, v in free[i].items() if not k.startswith("_")}, **gf[i]}
                           for i in gf if i in val}).T.astype(float)
        base = ["windows", "p", "p(1-p)"]
        lines += [f"## K = {K} sampled windows per trajectory ({len(df)} batches)", "",
                  "Spearman ρ with measured value; contrast agreement per draw on the two "
                  "contrasts E2 resolved (b: 1x32 > 4x8; a: resolved > turn-limit); leave-one-out R² "
                  "alone, and on top of windows + p + p(1−p) "
                  f"(those alone: {loo_r2(df[base].values, df.v_loss.values):+.2f}).", "",
                  "| estimator | ρ (loss value) | ρ (action value) | contrasts | LOO R² alone | LOO R² with free |",
                  "|---|---|---|---|---|---|"]
        cols = FREE + ["warm_loss", "warm_loss_steps", "warm_action_loss"] + \
            [c for c in df.columns if "." in c]
        rows = []
        for c in cols:
            if df[c].std() == 0 or df[c].isna().any():
                continue
            rho = spearmanr(df[c], df.v_loss)[0]
            rho_a = spearmanr(df[c], df.v_action)[0]
            r2 = loo_r2(df[[c]].values, df.v_loss.values)
            r2b = loo_r2(df[base + [c]].values, df.v_loss.values) if c not in base else np.nan
            rows.append((abs(rho), f"| {c} | {rho:+.2f} | {rho_a:+.2f} | {contrast_agreement(df, c, 'v_loss')} "
                         f"| {r2:+.2f} | {r2b:+.2f} |"))
        lines += [r for _, r in sorted(rows, reverse=True)] + [""]
        df.to_csv(Path(out).parent / f"batches_K{K}.csv") if Path(out).parent.exists() else None
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+", help="E3a logs (RESULT lines)")
    ap.add_argument("--e2-logs", nargs="+", default=E2_LOGS, help="E2 logs with the measured values")
    ap.add_argument("--out", default=str(ROOT / "results/e3a/report.md"))
    x = ap.parse_args()
    main(x.logs, x.out, x.e2_logs)
