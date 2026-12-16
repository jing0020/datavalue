"""Phase 2 (R2) manifest: is the shape of learnability right?

Arms of `--batch` tasks from the 3,000-task pool, using the warm-2 target's own
pass rate p (8 rollouts, data/rl/r2_pool.json):
  random   any pool task (the reference arm)
  mixed    0 < p < 1
  hard     0 < p <= 0.25
  middle   0.25 < p < 0.75
  easy     0.75 <= p < 1
Each band is small (about 345 tasks), so `--draws` draws of 128 overlap. Draw d
takes a window of a fixed random order of the band, starting at d * len/draws,
so every task appears in about the same number of draws. Same held-out set as
R0-R1c.

  python scripts/rl/build_r2_manifest.py  -> data/rl/r2_manifest.json
"""
import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser()
p.add_argument("--batch", type=int, default=128)
p.add_argument("--draws", type=int, default=8)
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--out", default=str(ROOT / "data/rl/r2_manifest.json"))
a = p.parse_args()

pool = json.loads((ROOT / "data/rl/r2_pool.json").read_text())["tasks"]
held = json.loads((ROOT / "data/rl/r0_split.json").read_text())["heldout"]
P = {i: r["p"] for i, r in pool.items()}
bands = {"random": list(P), "mixed": [i for i, v in P.items() if 0 < v < 1],
         "hard": [i for i, v in P.items() if 0 < v <= 0.25], "middle": [i for i, v in P.items() if 0.25 < v < 0.75],
         "easy": [i for i, v in P.items() if 0.75 <= v < 1]}
arms, info = {}, {}
for name, ids in bands.items():
    order = sorted(ids)
    random.Random(f"r2-{name}").shuffle(order)
    n = len(order)
    step = n / a.draws
    arms[name] = [[order[(int(d * step) + j) % n] for j in range(a.batch)] for d in range(a.draws)]
    mean_p = sum(P[i] for i in arms[name][0]) / a.batch
    info[name] = {"tasks": n, "mean_p_draw0": round(mean_p, 3),
                  "appearances_per_task": round(a.draws * a.batch / n, 2)}
Path(a.out).write_text(json.dumps({"name": "r2_shape", "heldout": held, "batch": a.batch, "epochs": a.epochs,
                                   "lr": 2e-5, "arms": arms, "info": info}))
print(json.dumps(info, indent=1))
