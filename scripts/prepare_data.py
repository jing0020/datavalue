"""Build the batch pool, probe set and test set from a raw trajectory slice.

Train batches, probe and test are repo-disjoint: probe/test come from repos the
pool never sees, so "value" means generalisation to unseen repos.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dv.data import Sample, sample_steps, garble, BATCH_TYPES  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--raw", default="data/raw_slice.parquet")
p.add_argument("--out", default="data/exp")
p.add_argument("--rows", type=int, default=1500, help="raw rows to load (memory)")
p.add_argument("--trajs-per-batch", type=int, default=4)
p.add_argument("--steps-per-traj", type=int, default=3)
p.add_argument("--n-resolved", type=int, default=8)
p.add_argument("--n-other", type=int, default=4, help="batches per non-resolved type")
p.add_argument("--n-probe", type=int, default=32)
p.add_argument("--n-test", type=int, default=48)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

rng = random.Random(a.seed)
pf = pq.ParquetFile(a.raw)
rows = next(pf.iter_batches(batch_size=a.rows)).to_pylist()
rows = [r for r in rows if len(r["trajectory"]) >= 12]

repos = sorted({r["repo"] for r in rows})
rng.shuffle(repos)
held = set(repos[: len(repos) // 4])             # 25% of repos -> probe/test only
pool_rows = [r for r in rows if r["repo"] not in held]
held_rows = [r for r in rows if r["repo"] in held and r["resolved"] == 1]
rng.shuffle(pool_rows)
rng.shuffle(held_rows)

by = {
    "resolved": [r for r in pool_rows if r["resolved"] == 1],
    "unresolved": [r for r in pool_rows if r["resolved"] == 0 and r["exit_status"] == "submit"],
    "failed": [r for r in pool_rows if r["exit_status"] != "submit"],
}
cursor = {k: 0 for k in by}


def take(kind: str, n: int):
    out = by[kind][cursor[kind]: cursor[kind] + n]
    assert len(out) == n, f"not enough {kind} trajectories"
    cursor[kind] += n
    return out


samples, batches = [], []
plan = [("resolved", a.n_resolved)] + [(t, a.n_other) for t in BATCH_TYPES if t != "resolved"]
for btype, n in plan:
    for b in range(n):
        bid = f"{btype}-{b:02d}"
        src = "resolved" if btype in ("mismatch", "garbled") else btype
        trajs = take(src, a.trajs_per_batch)
        for r in trajs:
            where = "late" if btype == "failed" else "any"
            for i, ctx, tgt in sample_steps(r, a.steps_per_traj, rng, where):
                if btype == "mismatch":
                    donor = rng.choice(by["resolved"])
                    d = sample_steps(donor, 1, rng)
                    tgt = d[0][2] if d else tgt
                elif btype == "garbled":
                    tgt = garble(tgt, rng)
                samples.append(Sample(f"{bid}/{r['trajectory_id']}/{i}", bid, r["trajectory_id"],
                                      r["repo"], ctx, tgt,
                                      {"type": btype, "resolved": r["resolved"], "step": i,
                                       "n_msgs": len(r["trajectory"])}))
        batches.append({"batch_id": bid, "type": btype,
                        "resolved_frac": sum(r["resolved"] for r in trajs) / len(trajs)})

held_samples = []
for r in held_rows:
    for i, ctx, tgt in sample_steps(r, 1, rng):
        held_samples.append(Sample(f"held/{r['trajectory_id']}/{i}", "", r["trajectory_id"],
                                   r["repo"], ctx, tgt, {"type": "held", "step": i}))
    if len(held_samples) >= a.n_probe + a.n_test:
        break
assert len(held_samples) >= a.n_probe + a.n_test
# probe and test are also repo-disjoint from each other where possible
held_samples.sort(key=lambda s: s.repo)
probe, test = held_samples[: a.n_probe], held_samples[a.n_probe: a.n_probe + a.n_test]

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
for name, ss in [("pool", samples), ("probe", probe), ("test", test)]:
    (out / f"{name}.jsonl").write_text("\n".join(s.to_json() for s in ss) + "\n")
(out / "batches.json").write_text(json.dumps(batches, indent=1))
print(f"pool: {len(samples)} samples in {len(batches)} batches | probe {len(probe)} | test {len(test)}")
print("overlap repos probe/test:", len({s.repo for s in probe} & {s.repo for s in test}))
