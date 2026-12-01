"""Download the first N row groups (4096 trajectories each, ~130 MB) of the
Nebius SWE-rebench OpenHands trajectory set without pulling the full 2 GB file."""
import argparse
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

p = argparse.ArgumentParser()
p.add_argument("--row-groups", type=int, default=2)
p.add_argument("--out", default="data/raw_slice.parquet")
a = p.parse_args()

COLS = ["trajectory_id", "instance_id", "repo", "trajectory", "exit_status", "resolved",
        "gen_tests_correct", "pred_passes_gen_tests"]
f = HfFileSystem().open(
    "datasets/nebius/SWE-rebench-openhands-trajectories/trajectories.parquet", "rb",
    block_size=8 * 2**20)
pf = pq.ParquetFile(f)
tb = pf.read_row_groups(list(range(a.row_groups)), columns=COLS)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
pq.write_table(tb, a.out)
print(f"wrote {tb.num_rows} trajectories to {a.out}")
