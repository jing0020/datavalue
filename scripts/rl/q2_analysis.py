"""Phase 1 (Q2): how well do cheap signals predict the target's learnability?

Target: the warm-2 0.5B. Truth: its pass rate p over 8 rollouts on the
3,000-task pool (data/rl/r2_pool.json), learnability p(1-p), "mixed" = 0 < p < 1.

Signals (each turned into a learnability score, higher = more learnable):
  rollouts_k        the target's own p from k = 1, 2, 4 of its 8 rollouts
                    (scored against the other 8 - k, so not graded on itself)
  proxy_*           another model's rollouts (data/rl/q2/rollouts_base05/base15):
                    raw p(1-p), and calibrated: proxy p -> expected target p(1-p),
                    fitted on a small labelled sample of target rollouts
  features          task text features (lengths, tests, solution structure, source),
                    a regressor fitted on n labelled tasks
  embed_knn         nearest neighbours in sentence-embedding space (n labelled tasks)
  lik_* / ent_*     target forward-pass signals (data/rl/q2/features_warm2.json):
                    reference-solution likelihood, answer-start entropy, as a
                    regressor on n labelled tasks
  probe             ridge regression on the target's prompt hidden state (n labelled)
Metrics on held-out tasks: Spearman of predicted p with true p; Spearman of the
score with p(1-p); AUC for "mixed"; mean true p(1-p) of the top 10% and of the
top 128 by score (vs the mean of all); cost per task. Learned signals: n = 100,
300, 1000 labels, 5 repeats. A second table treats the untrained 1.5B as the
target and the untrained 0.5B as the cheaper proxy.

  OMP_NUM_THREADS=2 python scripts/rl/q2_analysis.py   -> docs/rl/q2_prediction_table.md
"""
import argparse
import ast
import gzip
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--q2-dir", default=str(ROOT / "data/rl/q2"))
ap.add_argument("--data", default=None, help="local KodCode parquet")
ap.add_argument("--out", default=str(ROOT / "docs/rl/q2_prediction_table.md"))
ap.add_argument("--repeats", type=int, default=5)
a = ap.parse_args()
Q2 = Path(a.q2_dir)

pool = json.loads((ROOT / "data/rl/r2_pool.json").read_text())["tasks"]
ROLL = {}
for f in sorted((ROOT / "data/rl/r2_pool").glob("rollouts_part*.jsonl.gz")):
    for line in gzip.open(f, "rt"):
        x = json.loads(line)
        ROLL[x["id"]] = np.array(x["rewards"], float)
ids = sorted(set(pool) & set(ROLL))
P = np.array([ROLL[i].mean() for i in ids])
LEARN = P * (1 - P)
MIXED = (P > 0) & (P < 1)
rng = np.random.default_rng(0)
rows = []


def metrics(score, test_idx, p=P, learn=LEARN, mixed=MIXED, phat=None):
    """score: learnability score (higher = more learnable); phat: predicted p, if the signal has one."""
    s = np.asarray(score, float)[test_idx]
    ph = None if phat is None else np.asarray(phat, float)[test_idx]
    pt, lt, mt = p[test_idx], learn[test_idx], mixed[test_idx]
    order = np.argsort(-s)
    top10 = order[:max(1, len(s) // 10)]
    top128 = order[:128]
    return {"rho_p": spearmanr(ph, pt)[0] if ph is not None and np.std(ph) > 0 else np.nan,
            "rho_learn": spearmanr(s, lt)[0] if np.std(s) > 0 else np.nan,
            "auc_mixed": roc_auc_score(mt, s) if 0 < mt.mean() < 1 and np.std(s) > 0 else np.nan,
            "top10_learn": lt[top10].mean(), "top128_learn": lt[top128].mean(), "all_learn": lt.mean()}


def add(name, cost, labels, ms):
    m = {k: float(np.nanmean([x[k] for x in ms])) for k in ms[0]}
    rows.append({"signal": name, "cost": cost, "labels": labels, **m})
    print(f"  done: {name} (labels {labels})", flush=True)


def GBR():
    # single-threaded; scikit-learn's histogram version grew memory across many fits on this machine
    return GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
                                     min_samples_leaf=10, random_state=0)


def learnability_from_p(phat):
    phat = np.clip(phat, 0, 1)
    return phat * (1 - phat)


# ---- 1. fewer target rollouts ---------------------------------------------------------------------
for k in (1, 2, 4):
    ms = []
    for r in range(a.repeats):
        est, rest = [], []
        for i in ids:
            perm = rng.permutation(ROLL[i])
            est.append(perm[:k].mean())
            rest.append(perm[k:].mean())
        est, rest = np.array(est), np.array(rest)
        # score: k-rollout learnability, ties broken by closeness of p to 0.5
        score = est * (1 - est) + 1e-3 * (0.5 - np.abs(est - 0.5))
        ms.append(metrics(score, np.arange(len(ids)), p=rest, learn=rest * (1 - rest), mixed=(rest > 0) & (rest < 1),
                          phat=est))
    add(f"target rollouts, k={k}", f"{k} generations + tests", 0, ms)


# ---- helpers for learned predictors -------------------------------------------------------------
def learned(name, X, cost, model="gbr", ns=(100, 300, 1000)):
    X = np.asarray(X, float)
    for n in ns:
        ms = []
        for r in range(a.repeats):
            perm = rng.permutation(len(ids))
            tr, te = perm[:n], perm[n:]
            if model == "ridge":
                reg = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(X[tr], P[tr])
            else:
                reg = GBR().fit(X[tr], P[tr])
            phat = reg.predict(X)
            ms.append(metrics(learnability_from_p(phat), te, phat=phat))
        add(name, cost, n, ms)


# ---- 2. task features (no model) ------------------------------------------------------------------
def task_features():
    import sys
    sys.path.insert(0, str(ROOT))
    from dv.codeenv import load_tasks
    tasks = {t["id"]: t for t in load_tasks(a.data)}
    subsets = sorted({tasks[i]["subset"] for i in ids})
    X = []
    for i in ids:
        t, sol = tasks[i], tasks[i]["solution"]
        try:
            tree = ast.parse(sol)
            nodes = list(ast.walk(tree))
            n_loop = sum(isinstance(n, (ast.For, ast.While, ast.comprehension)) for n in nodes)
            n_if = sum(isinstance(n, ast.If) for n in nodes)
            n_fn = sum(isinstance(n, (ast.FunctionDef, ast.ClassDef)) for n in nodes)
            n_imp = sum(isinstance(n, (ast.Import, ast.ImportFrom)) for n in nodes)
            n_node = len(nodes)
        except SyntaxError:
            n_loop = n_if = n_fn = n_imp = n_node = 0
        q = t["question"]
        X.append([len(q), len(q.split()), q.count("\n"), len(re.findall(r"\d+", q)),
                  len(sol), sol.count("\n"), n_loop, n_if, n_fn, n_imp, n_node,
                  t["n_tests"], len(t["tests"]), len(t["signatures"])] +
                 [float(t["subset"] == s) for s in subsets])
    return np.array(X, float), tasks


FX, TASKS = task_features()
learned("task features", FX, "none")


# ---- 3. embedding nearest neighbours --------------------------------------------------------------
def embed(texts, name="sentence-transformers/all-MiniLM-L6-v2", bs=64):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModel.from_pretrained(name).eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(texts), bs):
            enc = tok(texts[b:b + bs], padding=True, truncation=True, max_length=256, return_tensors="pt")
            h = m(**enc).last_hidden_state
            v = (h * enc["attention_mask"][..., None]).sum(1) / enc["attention_mask"].sum(1, keepdim=True)
            out.append(torch.nn.functional.normalize(v, dim=-1).numpy())
    return np.concatenate(out)


cache = Q2 / "embed_minilm.npy"
if cache.exists():
    E = np.load(cache)
else:
    E = embed([TASKS[i]["question"] for i in ids])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, E)
for n in (100, 300, 1000):
    ms = []
    for r in range(a.repeats):
        perm = rng.permutation(len(ids))
        tr, te = perm[:n], perm[n:]
        sim = E @ E[tr].T
        k = min(15, n)
        nn = np.argsort(-sim, axis=1)[:, :k]
        w = np.take_along_axis(sim, nn, 1).clip(min=0) + 1e-6
        phat = (P[tr][nn] * w).sum(1) / w.sum(1)
        ms.append(metrics(learnability_from_p(phat), te, phat=phat))
    add("embedding kNN (MiniLM, 22M params)", "small encoder", n, ms)
learned("embedding + task features", np.hstack([E, FX]), "small encoder", model="gbr")


# ---- 4. other models' rollouts (when the GPU job's outputs are present) ----------------------------
def load_rollout_p(path):
    d = {}
    for line in gzip.open(path, "rt"):
        x = json.loads(line)
        d[x["id"]] = float(np.mean(x["rewards"]))
    return d


for name, label in (("base05", "untrained 0.5B (older checkpoint of the target)"),
                    ("base15", "untrained 1.5B (larger model)")):
    f = Q2 / f"rollouts_{name}.jsonl.gz"
    if not f.exists():
        continue
    pp = load_rollout_p(f)
    x = np.array([pp.get(i, np.nan) for i in ids])
    ok = ~np.isnan(x)
    rows.append({"signal": f"proxy {label}, raw p(1-p)", "cost": "8 proxy generations + tests", "labels": 0,
                 **metrics(np.where(ok, x * (1 - x), 0), np.where(ok)[0], phat=np.nan_to_num(x))})
    for n in (100, 300):
        ms = []
        for r in range(a.repeats):
            perm = rng.permutation(np.where(ok)[0])
            tr, te = perm[:n], perm[n:]
            lv = {v: LEARN[tr][x[tr] == v].mean() for v in np.unique(x[tr])}
            glob = LEARN[tr].mean()
            score = np.array([lv.get(v, glob) if not np.isnan(v) else glob for v in x])
            ms.append(metrics(score, te, phat=np.nan_to_num(x)))
        add(f"proxy {label}, calibrated", "8 proxy generations + tests", n, ms)

# ---- 5. target forward-pass signals ---------------------------------------------------------------
FW = Q2 / "features_warm2.json"
if FW.exists():
    fw = json.loads(FW.read_text())
    keys = ["lp_mean", "lp_sum", "lp_min", "lp_p10", "lp_low_share", "lp_first16", "ans_tokens", "prompt_tokens",
            "ent_first", "ent_mean16"]
    XF = np.array([[fw[i][k] for k in keys] for i in ids])
    for j, k in enumerate(keys[:6]):
        rows.append({"signal": f"target likelihood: {k} (unsupervised, middle = learnable)", "cost": "1 forward pass",
                     "labels": 0, **metrics(-np.abs(XF[:, j] - np.median(XF[:, j])), np.arange(len(ids)))})
    learned("target likelihood + entropy features", XF, "1 forward pass")
    learned("target likelihood + entropy + task features", np.hstack([XF, FX]), "1 forward pass")
    for other in ("base05", "base15"):
        fo = Q2 / f"features_{other}.json"
        if fo.exists():
            d = json.loads(fo.read_text())
            learned(f"{other} likelihood + entropy features (cheaper model, no rollouts)",
                    np.array([[d[i][k] for k in keys] for i in ids]), "1 forward pass of the cheap model")
HW = Q2 / "hidden_warm2.npz"
if HW.exists():
    z = np.load(HW)
    hid, hlast, hmean = z["ids"], z["last"], z["mean"]      # read each array once (z[...] re-reads the file)
    pos = {i: j for j, i in enumerate(hid)}
    sel = [pos[i] for i in ids]
    H, Hm = hlast[sel].astype(float), hmean[sel].astype(float)
    learned("target hidden-state probe (last prompt token)", H, "1 forward pass", model="ridge")
    learned("target hidden-state probe (prompt mean)", Hm, "1 forward pass", model="ridge")

# ---- report -------------------------------------------------------------------------------------
lines = [f"Truth: warm-2 0.5B pass rate over 8 rollouts on {len(ids)} pool tasks "
         f"(mixed {MIXED.mean():.0%}; mean p(1-p) {LEARN.mean():.3f}). Learned signals: held-out tasks, "
         f"{a.repeats} repeats.", "",
         "| signal | cost per task | labelled tasks | Spearman, predicted p vs true p | Spearman vs p(1-p) | AUC mixed | "
         "p(1-p) of top 10% | p(1-p) of top 128 | p(1-p) of all |",
         "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append(f"| {r['signal']} | {r['cost']} | {r['labels'] or '–'} | {r['rho_p']:+.2f} | {r['rho_learn']:+.2f} | "
                 f"{r['auc_mixed']:.2f} | {r['top10_learn']:.3f} | {r['top128_learn']:.3f} | {r['all_learn']:.3f} |")
text = "\n".join(lines)
print(text)
Path(a.out).write_text(text + "\n")


# ---- 6. cheaper model with a stronger target: untrained 1.5B (target) vs untrained 0.5B (proxy) ----
def cheaper_model_table():
    f15, f05 = Q2 / "rollouts_base15.jsonl.gz", Q2 / "rollouts_base05.jsonl.gz"
    if not (f15.exists() and f05.exists()):
        return ""
    R15 = {}
    for line in gzip.open(f15, "rt"):
        x = json.loads(line)
        R15[x["id"]] = np.array(x["rewards"], float)
    p05 = load_rollout_p(f05)
    tid = [i for i in ids if i in R15 and i in p05]
    T = np.array([R15[i].mean() for i in tid])
    TL, TM = T * (1 - T), (T > 0) & (T < 1)
    x = np.array([p05[i] for i in tid])
    allidx = np.arange(len(tid))
    out = []

    def m(score, te, phat=None, p=T, learn=TL, mixed=TM):
        return metrics(score, te, p=p, learn=learn, mixed=mixed, phat=phat)

    def rec(name, cost, labels, ms):
        out.append({"signal": name, "cost": cost, "labels": labels,
                    **{k: float(np.nanmean([q[k] for q in ms])) for k in ms[0]}})

    for k in (2, 4):                                         # the target's own cheap estimate, for reference
        ms = []
        for r in range(a.repeats):
            est, rest = [], []
            for i in tid:
                perm = rng.permutation(R15[i])
                est.append(perm[:k].mean())
                rest.append(perm[k:].mean())
            est, rest = np.array(est), np.array(rest)
            ms.append(m(est * (1 - est) + 1e-3 * (0.5 - np.abs(est - 0.5)), allidx, phat=est, p=rest,
                        learn=rest * (1 - rest), mixed=(rest > 0) & (rest < 1)))
        rec(f"target (1.5B) rollouts, k={k}", f"{k} target generations", 0, ms)
    rec("proxy 0.5B rollouts (k=8), raw p(1-p)", "8 proxy generations", 0, [m(x * (1 - x), allidx, phat=x)])
    for n in (100, 300):
        ms = []
        for r in range(a.repeats):
            perm = rng.permutation(len(tid))
            tr, te = perm[:n], perm[n:]
            lv = {v: TL[tr][x[tr] == v].mean() for v in np.unique(x[tr])}
            pv = {v: T[tr][x[tr] == v].mean() for v in np.unique(x[tr])}
            score = np.array([lv.get(v, TL[tr].mean()) for v in x])
            ms.append(m(score, te, phat=np.array([pv.get(v, T[tr].mean()) for v in x])))
        rec("proxy 0.5B rollouts, calibrated to the target", "8 proxy generations", n, ms)
    keys = ["lp_mean", "lp_sum", "lp_min", "lp_p10", "lp_low_share", "lp_first16", "ans_tokens", "prompt_tokens",
            "ent_first", "ent_mean16"]
    for who, label, cost in (("base05", "proxy 0.5B forward-pass features", "1 proxy forward pass"),
                             ("base15", "target 1.5B forward-pass features", "1 target forward pass")):
        fp = Q2 / f"features_{who}.json"
        if not fp.exists():
            continue
        d = json.loads(fp.read_text())
        X = np.array([[d[i][k] for k in keys] for i in tid])
        for n in (100, 300, 1000):
            ms = []
            for r in range(a.repeats):
                perm = rng.permutation(len(tid))
                tr, te = perm[:n], perm[n:]
                reg = GBR().fit(X[tr], T[tr])
                ph = reg.predict(X)
                ms.append(m(learnability_from_p(ph), te, phat=ph))
            rec(label, cost, n, ms)
    L = ["", f"## Cheaper model: target = untrained 1.5B, proxy = untrained 0.5B ({len(tid)} tasks; target mixed "
         f"{TM.mean():.0%}, mean p(1-p) {TL.mean():.3f})", "",
         "| signal | cost per task | labelled tasks | Spearman, predicted p vs true p | Spearman vs p(1-p) | AUC mixed | "
         "p(1-p) of top 10% | p(1-p) of top 128 | p(1-p) of all |", "|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        L.append(f"| {r['signal']} | {r['cost']} | {r['labels'] or '–'} | {r['rho_p']:+.2f} | {r['rho_learn']:+.2f} | "
                 f"{r['auc_mixed']:.2f} | {r['top10_learn']:.3f} | {r['top128_learn']:.3f} | {r['all_learn']:.3f} |")
    return "\n".join(L)


extra = cheaper_model_table()
if extra:
    print(extra)
    with open(a.out, "a") as fh:
        fh.write(extra + "\n")
