"""Coordinator/worker plumbing for multi-GPU experiment scripts.

The coordinator writes each worker's job list to a JSON file and starts one
process per GPU (CUDA_VISIBLE_DEVICES=i) running the same script with
`--worker <file>`. Workers print "RESULT {json}" lines; the coordinator streams
them (prefixing other output with the GPU) and returns the parsed results.
One process per GPU is what libraries such as TRL assume.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

NOISE = ("Warning", "warn", "Loading weights", "it/s]", "s/it]")


def result(kind: str, t0: float, **kw):
    print("RESULT " + json.dumps({"kind": kind, "min": round((time.time() - t0) / 60, 1), **kw},
                                 separators=(",", ":")), flush=True)


def run_workers(script: str, argv: list[str], job_lists: list[list[dict]], spec: dict, out: Path,
                n_gpu: int) -> list[dict]:
    """Run each non-empty job list in its own process (GPU i for list i) and
    return every RESULT they print."""
    procs = []
    for i, jobs in enumerate(job_lists):
        if not jobs:
            continue
        f = out / f"worker{i}_{len(list(out.glob('worker*.json')))}.json"
        f.write_text(json.dumps({**spec, "jobs": jobs}))
        # Each worker gets its own torch.distributed port: vLLM's colocated engine
        # (and TRL) set up a single-process group on MASTER_PORT, and two workers
        # on the default 29500 collide.
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i) if n_gpu else "", MASTER_PORT=str(29500 + 17 * (i + 1)))
        procs.append((i, subprocess.Popen([sys.executable, "-u", script, "--worker", str(f)] + argv, env=env,
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))
    lines, lock = [], threading.Lock()

    def pump(i, pr):
        for line in pr.stdout:
            if line.startswith("RESULT "):
                with lock:
                    lines.append(json.loads(line[7:]))
                print(line, end="", flush=True)
            elif line.strip() and not any(x in line for x in NOISE):
                print(f"[gpu{i}] {line}", end="", flush=True)
    th = [threading.Thread(target=pump, args=(i, pr)) for i, pr in procs]
    for t in th:
        t.start()
    for t in th:
        t.join()
    for _, pr in procs:
        pr.wait()
    return lines


def spread(jobs: list[dict], n: int) -> list[list[dict]]:
    """Round-robin jobs over n lists."""
    out = [[] for _ in range(max(1, n))]
    for i, j in enumerate(jobs):
        out[i % len(out)].append(j)
    return out
