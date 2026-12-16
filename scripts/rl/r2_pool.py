"""R2 prep: profile a large pool of new KodCode tasks at the warm-2 checkpoint
(docs/rl/next_steps.md, "After R1c").

R2 needs many draws of p-band and diversity arms, and R0's pool has only 173
mixed tasks at warm-2. This job:
  - takes `--n` new tasks, excluding R0's 768, every candidate R1's warm-up drew
    and every candidate warm-2 drew (same seeds and order as those scripts),
    and keeps those whose reference solution passes;
  - samples `--k` completions per task from the warm-2 model (vLLM,
    temperature 1), one half of the tasks per GPU, in chunks;
  - prints each chunk's per-task pass rates and mean completion length as a
    RESULT line, and writes all rollouts (completion text and reward) to
    <out>/rollouts_part<i>.jsonl.gz for later gradient estimators (R3).
"""
import argparse
import glob
import gzip
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dv.jobs import result as _result, run_workers  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--split", default=str(ROOT / "data/rl/r0_split.json"))
p.add_argument("--input", default="/kaggle/input", help="where the R1c output (warm2_s0/) is mounted")
p.add_argument("--n", type=int, default=3000)
p.add_argument("--k", type=int, default=8)
p.add_argument("--chunk", type=int, default=500)
p.add_argument("--max-new", type=int, default=512)
p.add_argument("--data", default=None, help="local KodCode parquet; downloaded if absent")
p.add_argument("--out-dir", default="/kaggle/working" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else "out_r2pool")
p.add_argument("--smoke", action="store_true", help="tiny CPU run with Hugging Face generation")
p.add_argument("--worker", default=None, help=argparse.SUPPRESS)
a = p.parse_args()
if a.smoke:
    a.n, a.k, a.chunk, a.max_new = 6, 2, 3, 64
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def result(kind, **kw):
    _result(kind, T0, **kw)


if a.worker:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import numpy as np
    from transformers import AutoTokenizer
    from dv.rl import score
    spec = json.loads(Path(a.worker).read_text())
    T0 = spec["t0"]
    job = spec["jobs"][0]
    by_id = {t["id"]: t for t in spec["tasks"]}
    tasks = [by_id[i] for i in job["ids"]]
    d = spec["model_dir"]
    if spec["smoke"]:
        from dv.rl import load_model, sample
        model, tok = load_model(d, "cpu")
        gen = lambda ts: sample(model, tok, ts, a.k, max_new=a.max_new)  # noqa: E731
    else:
        from dv.rlfast import make_llm, sample
        tok = AutoTokenizer.from_pretrained(d)
        llm = make_llm(d)
        gen = lambda ts: sample(llm, tok, ts, a.k, max_new=a.max_new, seed=job["part"])  # noqa: E731
    with gzip.open(out / f"rollouts_part{job['part']}.jsonl.gz", "at") as fo:
        for c in range(0, len(tasks), a.chunk):
            ts = tasks[c:c + a.chunk]
            t = time.time()
            texts, lens = gen(ts)
            g = time.time() - t
            rew = score(ts, texts)
            for task, cs, rs, ls in zip(ts, texts, rew, lens):
                fo.write(json.dumps({"id": task["id"], "completions": cs, "rewards": rs, "tokens": ls}) + "\n")
            result("chunk", part=job["part"], start=c, tasks=len(ts), gen_sec=round(g),
                   test_sec=round(time.time() - t - g),
                   p={x["id"]: float(np.mean(r)) for x, r in zip(ts, rew)},
                   tokens={x["id"]: round(float(np.mean(l)), 1) for x, l in zip(ts, lens)})
    sys.exit(0)

subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])  # Kaggle's is too old
import numpy as np  # noqa: E402
from dv.codeenv import load_tasks, run_many  # noqa: E402

try:
    import torch
    n_gpu = torch.cuda.device_count()
except ImportError:
    n_gpu = 0
models = glob.glob(f"{a.input}/**/warm2_s0/config.json", recursive=True)
if not models:
    sys.exit(f"no warm2_s0 model under {a.input}; attach the R1c job's output")
model_dir = str(Path(models[0]).parent)
split = json.loads(Path(a.split).read_text())
all_tasks = load_tasks(a.data)
# Exclusions, reproducing the earlier scripts' draws exactly.
used = set(split["base_p"])
fresh = [t for t in all_tasks if t["id"] not in used]
r1 = {t["id"] for t in random.Random(10).sample(fresh, int(256 * 1.1) + 8)}            # r1_warmup.py
fresh2 = [t for t in fresh if t["id"] not in r1]
r1c = {t["id"] for t in random.Random(20).sample(fresh2, int(512 * 1.1) + 8)}         # r1c_warmup2.py
fresh3 = [t for t in fresh2 if t["id"] not in r1c]
cand = random.Random(30).sample(fresh3, min(len(fresh3), int(a.n * 1.08) + 8))
ok = run_many([(t["solution"], t["tests"]) for t in cand])
pool = [t for t, o in zip(cand, ok) if o][:a.n]
result("plan", model=model_dir, available=len(fresh3), candidates=len(cand), reference_pass=float(np.mean(ok)),
       pool=len(pool), excluded={"r0": len(used), "r1": len(r1), "r1c": len(r1c)}, gpus=n_gpu,
       ids=[t["id"] for t in pool])
slim = [{k: t[k] for k in ("id", "question", "tests", "solution", "signatures")} for t in pool]
parts = max(1, n_gpu)
me = str(Path(__file__).resolve())
argv = [x for x in sys.argv[1:] if x != "--smoke"]
if a.smoke:
    argv += ["--n", "6", "--k", "2", "--chunk", "3", "--max-new", "64"]
jobs = [[{"kind": "profile", "part": i, "ids": [t["id"] for t in pool[i::parts]]}] for i in range(parts)]
spec = {"t0": T0, "model_dir": model_dir, "smoke": a.smoke, "tasks": slim}
rs = run_workers(me, argv, jobs, spec, out, n_gpu)
ps = {}
toks = {}
for r in rs:
    if r["kind"] == "chunk":
        ps.update(r["p"])
        toks.update(r["tokens"])
v = np.array(list(ps.values())) if ps else np.array([0.0])
result("summary", profiled=len(ps), mean_p=float(v.mean()), always=int((v == 1).sum()), never=int((v == 0).sum()),
       mixed=int(((v > 0) & (v < 1)).sum()),
       bands={"(0,0.25]": int(((v > 0) & (v <= 0.25)).sum()), "(0.25,0.75)": int(((v > 0.25) & (v < 0.75)).sum()),
              "[0.75,1)": int(((v >= 0.75) & (v < 1)).sum())},
       mean_tokens=float(np.mean(list(toks.values()))) if toks else None)
print(f"done, {(time.time() - T0) / 3600:.2f} h", flush=True)
