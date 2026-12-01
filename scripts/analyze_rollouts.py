"""Rollout statistics for the full Nebius trajectory set, using only the light
metadata columns (a few MB), and the effect of each published selection rule."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dv.selection import RULES  # noqa: E402

META = Path("data/meta_all.parquet")
if not META.exists():
    f = HfFileSystem().open(
        "datasets/nebius/SWE-rebench-openhands-trajectories/trajectories.parquet", "rb",
        block_size=8 * 2**20)
    df = pq.ParquetFile(f).read(columns=["trajectory_id", "instance_id", "repo", "exit_status",
                                         "resolved"]).to_pandas()
    df["exit"] = np.where(df.exit_status == "submit", "submit",
                          np.where(df.exit_status.str.contains("maximum iteration"), "max_iter", "error"))
    META.parent.mkdir(exist_ok=True)
    df.to_parquet(META)
df = pd.read_parquet(META)

g = df.groupby("instance_id").resolved.agg(["size", "sum"])
print(f"{len(df)} trajectories, {len(g)} tasks, {df.repo.nunique()} repos")
print(f"rollouts per task: median {g['size'].median():.0f}, mean {g['size'].mean():.1f}, max {g['size'].max()}")
print(f"tasks never solved {int((g['sum'] == 0).sum())}, always solved {int((g['sum'] == g['size']).sum())}, "
      f"mixed {int(((g['sum'] > 0) & (g['sum'] < g['size'])).sum())}")
print(f"share of resolved trajectories from always-solved tasks: "
      f"{g[g['sum'] == g['size']]['sum'].sum() / g['sum'].sum():.2f}")
print()
print(f"{'rule':52s} {'trajectories':>12s} {'tasks':>7s} {'resolved %':>10s}")
for name, rule in RULES.items():
    m = rule(df)
    print(f"{name:52s} {int(m.sum()):12d} {df[m].instance_id.nunique():7d} {100 * df[m].resolved.mean():10.0f}")
