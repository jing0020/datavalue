"""Per-trajectory statistics for the local slice, used to build E2 arms and to
size runs before they go to a GPU.

  python scripts/trajectory_stats.py            -> data/traj_stats.parquet

Columns: row (position in the full dataset), tokens, loss_tokens, action_tokens,
prefix, turns (assistant messages), tool_calls, tool_errors, tool_err_rate,
windows_<budget> (training windows at that budget, 0 = prefix does not fit).
A tool error is an observation that reports a non-zero exit code or starts
with "ERROR" (the editor tool's failure prefix).
"""
import argparse
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dv.windows import encode_trajectory, window_bounds  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--raw", default="data/raw_slice.parquet")
p.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
p.add_argument("--budgets", type=int, nargs="+", default=[12288, 16384, 24576])
p.add_argument("--out", default="data/traj_stats.parquet")
p.add_argument("--procs", type=int, default=4)
a = p.parse_args()

EXIT = re.compile(r"exit code (-?\d+)")
TOK = TOOLS = None


def init():
    global TOK, TOOLS
    from transformers import AutoTokenizer
    from transformers.utils import logging
    logging.set_verbosity_error()
    TOK = AutoTokenizer.from_pretrained(a.model)
    TOOLS = json.load(open("data/tools.json"))


def stats(item):
    row, traj = item
    ids, mask, pre, tm = encode_trajectory(TOK, traj, TOOLS, tool_mask=True)
    calls = sum(len(m.get("tool_calls") or []) for m in traj if m["role"] == "assistant")
    errs = 0
    for m in traj:
        if m["role"] == "tool":
            c = m.get("content") or ""
            x = EXIT.search(c[-300:])
            errs += c.startswith("ERROR") or (x is not None and x.group(1) != "0")
    d = {"row": row, "tokens": len(ids), "loss_tokens": sum(mask), "action_tokens": sum(tm),
         "prefix": pre, "turns": sum(m["role"] == "assistant" for m in traj),
         "tool_calls": calls, "tool_errors": errs, "tool_err_rate": errs / max(calls, 1)}
    for B in a.budgets:
        w = window_bounds(len(ids), pre, B)
        d[f"windows_{B}"] = 1 if w is None else len(w)
    return d


def items():
    row = 0
    for b in pq.ParquetFile(a.raw).iter_batches(batch_size=64, columns=["trajectory"]):
        for t in b.column("trajectory").to_pylist():
            yield row, t
            row += 1


if __name__ == "__main__":
    out = []
    with Pool(a.procs, initializer=init) as pool:
        for i, d in enumerate(pool.imap(stats, items(), chunksize=8)):
            out.append(d)
            if i % 1000 == 0:
                print(i, flush=True)
    df = pd.DataFrame(out)
    df.to_parquet(a.out)
    print(df.describe().T.round(2).to_string())
