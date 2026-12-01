"""Choose the trajectories for E1 (warm-up) and E2 (contested rules) and write
data/e2/manifest.json, which the Kaggle jobs embed.

  python scripts/build_e2_manifest.py

Splits (by repository, so test behaviour is never seen in training):
  test   40 resolved trajectories, one per repo         outcome metrics
  probe  48 resolved trajectories, one per repo         reserved for E3 estimators
  pool   everything else in the local slice             E2 arms
  warm   800 resolved trajectories from the next part of the dataset, from
         pool repos and from tasks no arm uses           E1 warm-up

E2 comparisons; each arm has 3 independent draws ("seeds") of 32 trajectories,
so seed-to-seed spread includes which trajectories were drawn, not only order:
  a  outcome     resolved | near-miss (submitted a patch that fails the tests,
                 not known to fail the generated tests) on the same tasks |
                 turn-limit failures (unresolved)
  b  rollouts    8 tasks x 4 resolved rollouts | 32 tasks x 1
  c  task mix    resolved, from always-solved tasks | from mixed-outcome tasks
  d  tool errors resolved, lowest third of tool-error rate | highest third
  e  repos       resolved, 4 repos x 8 | 32 repos x 1
Where the contrast allows it, the second arm is matched to the first on token
length, so arms differ in kind rather than in amount of training.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=32, help="trajectories per arm draw")
p.add_argument("--draws", type=int, default=3)
p.add_argument("--budget", type=int, default=16384)
p.add_argument("--n-test", type=int, default=40)
p.add_argument("--n-probe", type=int, default=48)
p.add_argument("--n-warm", type=int, default=800)
p.add_argument("--sec-per-window", type=float, default=8.5, help="E0: 0.5B on a T4 at 16k")
p.add_argument("--out", default="data/e2/manifest.json")
a = p.parse_args()
rng = np.random.default_rng(0)

meta = pd.read_parquet("data/meta_all.parquet")
meta["row"] = np.arange(len(meta))
g = meta.groupby("instance_id").resolved.agg(["size", "sum"])
meta["task_class"] = np.where(g["sum"].reindex(meta.instance_id).values == 0, "never",
                              np.where(g["sum"].reindex(meta.instance_id).values
                                       == g["size"].reindex(meta.instance_id).values, "always", "mixed"))
st = pd.read_parquet("data/traj_stats.parquet")
W = f"windows_{a.budget}"
df = meta.merge(st, on="row")
# Drop trajectories whose prefix (system + tools + issue) leaves little room: their
# windows would be mostly prefix and their count explodes.
df = df[(df[W] > 0) & (df.prefix <= a.budget // 2 + 1000)].copy()
# Near miss: submitted a non-empty patch that fails the real tests, and is not known
# to fail the dataset's generated tests (half the rows have no generated-test result).
df["near_miss"] = ((df.exit == "submit") & (df.resolved == 0) & (df.patch_lines > 0)
                   & (df.pred_passes_gen_tests != 0))
df["turn_limit"] = df.exit == "max_iter"

# ---- repo splits ------------------------------------------------------------------
repos = np.array(sorted(df[df.resolved == 1].repo.unique()), dtype=object)
rng.shuffle(repos)
test_repos, probe_repos = set(repos[:a.n_test]), set(repos[a.n_test:a.n_test + a.n_probe])


def one_per_repo(rs):
    d = df[(df.resolved == 1) & df.repo.isin(rs)]
    return d.groupby("repo").sample(1, random_state=0).row.tolist()


test, probe = one_per_repo(test_repos), one_per_repo(probe_repos)
pool = df[~df.repo.isin(test_repos | probe_repos)]
res = pool[pool.resolved == 1]


def take(d, k, used):
    d = d[~d.row.isin(used)]
    pick = d.sample(min(k, len(d)), random_state=int(rng.integers(1 << 30)))
    used.update(pick.row)
    return pick


def matched(cand, ref_tokens, used):
    """For each reference length pick the unused candidate nearest in log tokens."""
    c = cand[~cand.row.isin(used)].copy()
    out = []
    for t in ref_tokens:
        i = (np.log(c.tokens) - np.log(t)).abs().idxmin()
        out.append(c.loc[i])
        c = c.drop(i)
    pick = pd.DataFrame(out)
    used.update(pick.row)
    return pick


arms = {}   # comparison -> arm -> [draw rows]


def add(comp, arm, rows):
    arms.setdefault(comp, {}).setdefault(arm, []).append([int(r) for r in rows])


# Draws are disjoint within a comparison: no trajectory, and for the task-based
# contrasts no task, appears in two draws, so draw-to-draw spread includes
# sampling of data.
U = {c: {"rows": set(), "tasks": set(), "repos": set()} for c in "abcde"}


def fresh(d, c):
    u = U[c]
    return d[~d.row.isin(u["rows"]) & ~d.instance_id.isin(u["tasks"])]


def mark(c, *picks):
    for x in picks:
        U[c]["rows"].update(x.row)
        U[c]["tasks"].update(x.instance_id)


def one_per_task(d, seed):
    return d.groupby("instance_id").sample(1, random_state=seed)


for d in range(a.draws):
    # a: outcome. Resolved vs near-miss on the same tasks; turn-limit failures (unresolved).
    both = sorted(set(fresh(res, "a").instance_id) & set(fresh(pool[pool.near_miss], "a").instance_id))
    tasks = rng.choice(np.array(both, dtype=object), a.n, replace=False)
    r = one_per_task(pool[pool.instance_id.isin(tasks) & (pool.resolved == 1)], d)
    nm = one_per_task(pool[pool.instance_id.isin(tasks) & pool.near_miss], d)
    tl = take(one_per_task(fresh(pool[pool.turn_limit & (pool.resolved == 0)], "a"), d), a.n, set())
    mark("a", r, nm, tl)
    add("a_outcome", "resolved", r.row)
    add("a_outcome", "near_miss", nm.row)
    add("a_outcome", "turn_limit", tl.row)

    # b: 4 rollouts of 8 tasks vs 1 rollout of 32 tasks (length-matched)
    f = fresh(res, "b")
    k = f.groupby("instance_id").size()
    multi = rng.choice(np.array(sorted(k[k >= 4].index), dtype=object), a.n // 4, replace=False)
    A = f[f.instance_id.isin(multi)].groupby("instance_id").sample(4, random_state=d)
    mark("b", A)
    B = matched(one_per_task(fresh(res, "b"), d), A.tokens, set())
    mark("b", B)
    add("b_rollouts", "4x8_tasks", A.row)
    add("b_rollouts", "1x32_tasks", B.row)

    # c: always-solved vs mixed-outcome tasks (length-matched)
    A = take(one_per_task(fresh(res[res.task_class == "always"], "c"), d), a.n, set())
    mark("c", A)
    B = matched(one_per_task(fresh(res[res.task_class == "mixed"], "c"), d), A.tokens, set())
    mark("c", B)
    add("c_task_mix", "always_solved", A.row)
    add("c_task_mix", "mixed_outcome", B.row)

    # d: tool-error rate, lowest vs highest third (length-matched)
    lo, hi = res.tool_err_rate.quantile([1 / 3, 2 / 3])
    A = take(one_per_task(fresh(res[res.tool_err_rate <= lo], "d"), d), a.n, set())
    mark("d", A)
    B = matched(one_per_task(fresh(res[res.tool_err_rate >= hi], "d"), d), A.tokens, set())
    mark("d", B)
    add("d_tool_errors", "low_err", A.row)
    add("d_tool_errors", "high_err", B.row)

    # e: 4 repos x 8 tasks vs 32 repos x 1 (length-matched); repos not reused across draws
    f = one_per_task(fresh(res[~res.repo.isin(U["e"]["repos"])], "e"), d)
    k = f.groupby("repo").size()
    few = rng.choice(np.array(sorted(k[k >= 8].index), dtype=object), 4, replace=False)
    A = f[f.repo.isin(few)].groupby("repo").sample(8, random_state=d)
    U["e"]["repos"].update(few)
    mark("e", A)
    B = matched(one_per_task(fresh(res[~res.repo.isin(U["e"]["repos"])], "e"), d)
                .groupby("repo").sample(1, random_state=d), A.tokens, set())
    U["e"]["repos"].update(B.repo)
    mark("e", B)
    add("e_repos", "4_repos", A.row)
    add("e_repos", "32_repos", B.row)

# ---- warm-up: next row group, pool repos, tasks no arm uses ------------------------------
arm_tasks = set(meta.instance_id.iloc[[r for c in arms.values() for v in c.values() for dr in v for r in dr]])
nxt = meta.iloc[8192:12288]
warm = nxt[(nxt.resolved == 1) & ~nxt.repo.isin(test_repos | probe_repos) & ~nxt.instance_id.isin(arm_tasks)]
warm = warm.sample(min(a.n_warm, len(warm)), random_state=0).row.tolist()

# ---- report -------------------------------------------------------------------------
by_row = df.set_index("row")
lines, total = [], 0.0
for comp, v in arms.items():
    for arm, draws in v.items():
        rows = [r for dr in draws for r in dr]
        s = by_row.loc[rows]
        w = s[W].sum() / len(draws)
        total += w * len(draws)
        lines.append({"comparison": comp, "arm": arm, "traj/draw": len(draws[0]),
                      "tasks": s.instance_id.nunique(), "repos": s.repo.nunique(),
                      "tokens_med": int(s.tokens.median()), "windows/draw": round(w),
                      "turns": round(s.turns.mean(), 1), "tool_err": round(s.tool_err_rate.mean(), 3),
                      "resolved": round(s.resolved.mean(), 2),
                      "same_task_overlap": int(len(rows) - s.instance_id.nunique())})
tab = pd.DataFrame(lines)
print(tab.to_string(index=False))
n_runs = sum(len(dr) for v in arms.values() for dr in v.values())
print(f"\n{n_runs} runs, {total:.0f} training windows, about {total * a.sec_per_window / 3600:.1f} GPU-hours "
      f"of training at {a.sec_per_window}s/window")
print(f"test {len(test)}, probe {len(probe)}, warm {len(warm)}")
assert not set(test) & set(probe)
assert not (set(meta.repo.iloc[test]) & set(meta.repo.iloc[[r for c in arms.values() for v in c.values()
                                                             for dr in v for r in dr] + warm]))

Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps({"budget": a.budget, "test": test, "probe": probe, "warm": warm,
                                   "arms": arms, "summary": lines}))
tab.to_csv(Path(a.out).with_name("arms.csv"), index=False)
print("wrote", a.out)
