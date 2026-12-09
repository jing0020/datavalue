"""R1b: does the RL value measurement have power once the student is warmed up?
(docs/rl/next_steps.md; R1 showed a 32-task batch gains too little to measure.)

From the R1 warm checkpoint (warm_s0, mounted from the R1 job's output):
  baseline  the warm student evaluated twice (different sampling seeds)
  runs      GRPO for `--epochs` epochs on 128-task batches from R0's pool, one
            draw per seed (seeds 0, 1, 2):
              mixed    tasks with 0 < p < 1 under the warm policy (R1 profile)
              control  half always-, half never-solved under the warm policy
              random   any pool tasks
Every run is evaluated on R0's 256 held-out tasks with 16 samples each.
Pass criterion: the control gains about 0, the mixed batch clearly more.

vLLM generates the training rollouts (TRL colocate mode) and the evaluation
samples; evaluation reuses the trainer's vLLM engine after a final weight sync.
`--no-vllm` uses Hugging Face generation instead (slow; for CPU checks).
Each job runs in its own process, two at a time (one per GPU), so GPU memory is
released between runs.
"""
import argparse
import glob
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
p.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
p.add_argument("--split", default=str(ROOT / "data/rl/r0_split.json"))
p.add_argument("--warm-p", default=str(ROOT / "data/rl/r1_warm_p.json"))
p.add_argument("--input", default="/kaggle/input", help="where the R1 output (warm_s0/) is mounted")
p.add_argument("--batch", type=int, default=128)
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--batches", nargs="+", default=["mixed", "control", "random"])
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--k", type=int, default=8)
p.add_argument("--eval-n", type=int, default=16)
p.add_argument("--max-new", type=int, default=512)
p.add_argument("--hours", type=float, default=9.0, help="start no job after this")
p.add_argument("--only", nargs="*", default=None, help="run only these job ids (e.g. random|s0 baseline)")
p.add_argument("--no-vllm", action="store_true")
p.add_argument("--data", default=None, help="local KodCode parquet; downloaded if absent")
p.add_argument("--out-dir", default="/kaggle/working" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else "out_r1b")
p.add_argument("--smoke", action="store_true", help="tiny CPU run (implies --no-vllm)")
p.add_argument("--worker", default=None, help=argparse.SUPPRESS)
a = p.parse_args()
if a.smoke:
    a.no_vllm, a.batch, a.epochs, a.seeds, a.k, a.eval_n, a.max_new = True, 2, 1, [0], 2, 1, 64
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def result(kind, **kw):
    _result(kind, T0, **kw)


# ---- worker: one job per process ---------------------------------------------------------------
if a.worker:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"   # keep vLLM's engine in this process
    import torch
    spec = json.loads(Path(a.worker).read_text())
    T0 = spec["t0"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tasks = {t["id"]: t for t in spec["tasks"]}
    held = [tasks[i] for i in spec["heldout"]]
    for job in spec["jobs"]:
        try:
            from dv.rl import load_model, train_grpo
            if job["kind"] == "baseline":
                model, tok = load_model(a.model, dev, adapter=spec["adapter"])
                if a.no_vllm:
                    from dv.rl import evaluate
                    evs = [evaluate(model, tok, held, n=a.eval_n, seed=s, max_new=a.max_new) for s in (1, 2)]
                else:
                    from dv.rlfast import evaluate, make_llm
                    d = out / "merged_warm"
                    model.save_pretrained(str(d))
                    tok.save_pretrained(str(d))
                    del model
                    torch.cuda.empty_cache()
                    llm = make_llm(str(d))
                    evs = [evaluate(llm, tok, held, n=a.eval_n, seed=s, max_new=a.max_new) for s in (1, 2)]
                for s, e in zip((1, 2), evs):
                    result("baseline", seed=s, **e)
            elif job["kind"] == "train":
                model, tok = load_model(a.model, dev, adapter=spec["adapter"])
                ts = [tasks[i] for i in job["tasks"]]

                def post(trainer):
                    if a.no_vllm:
                        from dv.rl import evaluate
                        return evaluate(trainer.model, tok, held, n=a.eval_n, seed=1, max_new=a.max_new)
                    from dv.rlfast import evaluate
                    trainer.vllm_generation.sync_weights()          # vLLM gets the final weights
                    return evaluate(trainer.vllm_generation.llm, tok, held, n=a.eval_n, seed=1, max_new=a.max_new)

                pm, log, sec, e = train_grpo(model, tok, ts, epochs=a.epochs, lr=a.lr, seed=job["seed"],
                                             out_dir=str(out / "trl" / job["id"]), k=a.k, max_new=a.max_new,
                                             tasks_per_step=min(8, len(ts)), use_vllm=not a.no_vllm,
                                             vllm_memory=0.35, post=post)
                steps = [r for r in log if "reward" in r]
                result("run", id=job["id"], batch=job["batch"], seed=job["seed"], train_sec=round(sec),
                       steps=len(steps), reward=[round(float(r["reward"]), 3) for r in steps],
                       zero_std=[round(float(r.get("frac_reward_zero_std", 0)), 2) for r in steps],
                       length=[round(float(r.get("completions/mean_length", 0))) for r in steps], **e)
        except BaseException as ex:  # report; the coordinator goes on with the next job
            import traceback
            traceback.print_exc()
            result("failed", job={k: v for k, v in job.items() if k != "tasks"}, error=repr(ex)[:500])
    sys.exit(0)

# ---- coordinator ---------------------------------------------------------------------------------
subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])  # Kaggle's is too old
import numpy as np  # noqa: E402
from dv.codeenv import load_tasks  # noqa: E402

try:
    import torch
    n_gpu = torch.cuda.device_count()
except ImportError:
    n_gpu = 0
split = json.loads(Path(a.split).read_text())
wp = json.loads(Path(a.warm_p).read_text())["warm_p"]
held_ids, pool = split["heldout"], split["pool"]
if a.smoke:
    held_ids = held_ids[:2]
adapters = glob.glob(f"{a.input}/**/warm_s0/adapter_config.json", recursive=True)
if not adapters:
    sys.exit(f"no warm_s0 adapter under {a.input}; attach the R1 job's output")
adapter = str(Path(adapters[0]).parent)

mixed = [i for i in pool if 0 < wp[i] < 1]
always = [i for i in pool if wp[i] == 1.0]
never = [i for i in pool if wp[i] == 0.0]
jobs = [{"kind": "baseline", "id": "baseline"}]
for s in a.seeds:
    r = random.Random(1000 + s)
    h = a.batch // 2
    draws = {"mixed": r.sample(mixed, min(a.batch, len(mixed))),
             "control": r.sample(always, min(h, len(always))) + r.sample(never, min(a.batch - min(h, len(always)),
                                                                                       len(never))),
             "random": r.sample(pool, min(a.batch, len(pool)))}
    jobs += [{"kind": "train", "id": f"{b}|s{s}", "batch": b, "seed": s, "tasks": draws[b],
              "warm_p_mean": float(np.mean([wp[i] for i in draws[b]])),
              "mixed_share": float(np.mean([0 < wp[i] < 1 for i in draws[b]]))} for b in a.batches]
if a.only is not None:
    jobs = [j for j in jobs if j["id"] in set(a.only)]
need = set(held_ids) | {i for j in jobs for i in j.get("tasks", [])}
by_id = {t["id"]: t for t in load_tasks(a.data)}
spec = {"t0": T0, "adapter": adapter, "heldout": held_ids,
        "tasks": [{k: by_id[i][k] for k in ("id", "question", "tests", "solution", "signatures")} for i in need]}
result("plan", adapter=adapter, vllm=not a.no_vllm, gpus=n_gpu, heldout=len(held_ids), pool_mixed=len(mixed),
       pool_always=len(always), pool_never=len(never),
       jobs=[{k: v for k, v in j.items() if k != "tasks"} for j in jobs])
me = str(Path(__file__).resolve())
argv = [x for x in sys.argv[1:] if x != "--smoke"]
if a.smoke:
    argv += ["--no-vllm", "--batch", "2", "--epochs", "1", "--seeds", "0", "--k", "2", "--eval-n", "1",
             "--max-new", "64"]
rs, slots = [], max(1, n_gpu)
for w in range(0, len(jobs), slots):
    if (time.time() - T0) / 3600 > a.hours:
        result("stopped", remaining=[j["id"] for j in jobs[w:]])
        break
    rs += run_workers(me, argv, [[j] for j in jobs[w:w + slots]], spec, out, n_gpu)

# ---- summary -------------------------------------------------------------------------------------
base = [r["pass_rate"] for r in rs if r["kind"] == "baseline"]
if base:
    b0 = float(np.mean(base))
    runs = [r for r in rs if r["kind"] == "run"]
    gains = {b: [round(r["pass_rate"] - b0, 4) for r in runs if r["batch"] == b] for b in a.batches}
    paired = {}
    for x, y in (("mixed", "control"), ("mixed", "random"), ("random", "control")):
        d = [rx["pass_rate"] - ry["pass_rate"] for rx in runs for ry in runs
             if rx["batch"] == x and ry["batch"] == y and rx["seed"] == ry["seed"]]
        if d:
            paired[f"{x}-{y}"] = {"mean": round(float(np.mean(d)), 4), "per_seed": [round(v, 4) for v in d]}
    result("summary", baseline=base, baseline_mean=b0, gains=gains, paired=paired,
           greedy={r["id"]: r.get("greedy_pass") for r in runs})
print(f"done, {(time.time() - T0) / 3600:.2f} h", flush=True)
