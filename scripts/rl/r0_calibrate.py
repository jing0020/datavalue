"""R0: calibrate the RL value measurement (see docs/rl_plan.md).

Phase A, one model per GPU: profile Qwen2.5-Coder 0.5B and 1.5B on the same
tasks (k samples each): pass-rate distribution, completion length, truncation,
throughput. The student is the smaller model if enough tasks are mixed
(0 < p < 1), else the larger one.
Phase B, jobs spread over GPUs, with the chosen student:
  eval_noise  the untrained student evaluated twice (different sampling seeds)
              on the held-out tasks: noise of the outcome metric
  mid         GRPO on 32 mixed-outcome pool tasks; 2 learning rates x 2 seeds:
              size of the effect, training-seed noise, learning rate
  edge        GRPO on 32 tasks the student always or never solves: a control
              that should barely move (no learning signal under GRPO)
Every run is evaluated on the held-out tasks after each `--eval-every` epochs.

Runs as a coordinator that starts one worker process per GPU
(CUDA_VISIBLE_DEVICES); every result is a "RESULT {json}" line on stdout.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-Coder-0.5B-Instruct", "Qwen/Qwen2.5-Coder-1.5B-Instruct"])
p.add_argument("--profile-tasks", type=int, default=768)
p.add_argument("--k", type=int, default=8)
p.add_argument("--heldout", type=int, default=256)
p.add_argument("--eval-n", type=int, default=4)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--epochs", type=int, default=4)
p.add_argument("--eval-every", type=int, default=2)
p.add_argument("--lrs", type=float, nargs="+", default=[2e-5, 1e-4])
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
p.add_argument("--max-new", type=int, default=512)
p.add_argument("--gen-batch", type=int, default=64)
p.add_argument("--min-mixed", type=float, default=0.25, help="choose the smaller model if this share of tasks is mixed")
p.add_argument("--data", default=None, help="local KodCode parquet; downloaded if absent")
p.add_argument("--out-dir", default="/kaggle/working" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else "out_r0")
p.add_argument("--smoke", action="store_true", help="tiny CPU run")
p.add_argument("--worker", default=None, help=argparse.SUPPRESS)
a = p.parse_args()
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def result(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, "min": round((time.time() - T0) / 60, 1), **kw},
                                 separators=(",", ":")), flush=True)


# ---- worker: run a list of jobs on one GPU ------------------------------------------------------
if a.worker:
    import numpy as np
    import torch
    from transformers import TrainerCallback
    from dv.rl import evaluate, load_model, reference_loss, sample, score, train_grpo
    spec = json.loads(Path(a.worker).read_text())
    T0 = spec["t0"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tasks = {t["id"]: t for t in spec["tasks"]}
    held = [tasks[i] for i in spec.get("heldout", [])]
    gk = dict(max_new=a.max_new, gen_batch=a.gen_batch)
    def run_job(job):
        t0 = time.time()
        if job["kind"] == "profile":
            model, tok = load_model(job["model"], dev)
            ts = [tasks[i] for i in job["tasks"]]
            texts, lens = sample(model, tok, ts, a.k, **gk)
            t1 = time.time()
            rew = score(ts, texts)
            ps = [float(np.mean(r)) for r in rew]
            flat = [x for l in lens for x in l]
            result("profile", model=job["model"], tasks=len(ts), k=a.k, mean_p=float(np.mean(ps)),
                   mixed=float(np.mean([0 < x < 1 for x in ps])), never=float(np.mean([x == 0 for x in ps])),
                   always=float(np.mean([x == 1 for x in ps])),
                   comp_tokens_mean=float(np.mean(flat)), comp_tokens_p90=float(np.percentile(flat, 90)),
                   truncated=float(np.mean([x >= a.max_new for x in flat])),
                   gen_sec=round(t1 - t0), test_sec=round(time.time() - t1),
                   sec_per_64=round((t1 - t0) / len(flat) * 64, 1),
                   ref_loss=reference_loss(model, tok, ts[:128]),
                   p={i: round(x, 3) for i, x in zip(job["tasks"], ps)},
                   example=texts[0][0][:400])
            del model
        elif job["kind"] == "eval_noise":
            model, tok = load_model(job["model"], dev)
            for s in job["seeds"]:
                e = evaluate(model, tok, held, n=a.eval_n, greedy=(s == job["seeds"][0]), seed=s, **gk)
                result("eval_noise", model=job["model"], seed=s, sec=round(time.time() - t0), **e)
            result("ref_loss", model=job["model"], ref_loss=reference_loss(model, tok, held))
            del model
        elif job["kind"] == "train":
            model, tok = load_model(job["model"], dev)
            evals = []

            class EvalEvery(TrainerCallback):
                def on_epoch_end(self, args, state, control, model=None, **kw):
                    ep = round(state.epoch)
                    if ep % a.eval_every == 0:
                        e = evaluate(model, tok, held, n=a.eval_n, seed=100 + ep, **gk)
                        e["ref_loss"] = reference_loss(model, tok, held)
                        evals.append({"epoch": ep, **e})
                        result("eval", id=job["id"], epoch=ep, pass_rate=e["pass_rate"],
                               greedy_pass=e["greedy_pass"], ref_loss=e["ref_loss"])

            pm, log, sec = train_grpo(model, tok, [tasks[i] for i in job["tasks"]], epochs=a.epochs,
                                      lr=job["lr"], seed=job["seed"], out_dir=str(out / "trl" / job["id"]),
                                      k=a.k, max_new=a.max_new, callbacks=[EvalEvery()],
                                      tasks_per_step=min(8, len(job["tasks"])))
            steps = [r for r in log if "reward" in r]
            result("run", id=job["id"], model=job["model"], batch=job["batch"], lr=job["lr"], seed=job["seed"],
                   train_sec=round(sec), steps=len(steps),
                   reward=[round(float(r["reward"]), 3) for r in steps],
                   zero_std=[round(float(r.get("frac_reward_zero_std", 0)), 2) for r in steps],
                   step_sec=float(np.mean([float(r.get("step_time", 0)) for r in steps])) if steps else None,
                   evals=evals)
            del model, pm

    for job in spec["jobs"]:
        try:
            run_job(job)
        except Exception as e:  # report and go on with the next job
            import traceback
            traceback.print_exc()
            result("failed", job={k: v for k, v in job.items() if k != "tasks"}, error=repr(e))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    sys.exit(0)

# ---- coordinator --------------------------------------------------------------------------------
subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
import numpy as np  # noqa: E402
from dv.codeenv import load_tasks, run_many  # noqa: E402

try:
    import torch
    n_gpu = torch.cuda.device_count()
except ImportError:
    n_gpu = 0
if a.smoke:
    a.profile_tasks, a.heldout, a.batch, a.k, a.eval_n = 12, 4, 4, 2, 1
    a.epochs, a.eval_every, a.max_new, a.lrs, a.seeds = 1, 1, 96, [1e-4], [0]
    a.models = a.models[:1]
all_tasks = load_tasks(a.data)
rng = random.Random(0)
cand = rng.sample(all_tasks, min(len(all_tasks), int(a.profile_tasks * 1.1) + 20))
ok = run_many([(t["solution"], t["tests"]) for t in cand])
tasks = [t for t, o in zip(cand, ok) if o][:a.profile_tasks]
result("tasks", candidates=len(cand), reference_pass=float(np.mean(ok)), profiled=len(tasks))
slim = [{k: t[k] for k in ("id", "question", "tests", "solution", "signatures", "difficulty", "gpt_p", "r1_p",
                           "n_tests", "subset")} for t in tasks]


def run_workers(job_lists, extra):
    """One process per job list, GPU i for list i; stream their output."""
    procs = []
    for i, jobs in enumerate(job_lists):
        if not jobs:
            continue
        f = out / f"worker{i}_{len(list(out.glob('worker*')))}.json"
        f.write_text(json.dumps({"t0": T0, "tasks": slim, "jobs": jobs, **extra}))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i) if n_gpu else "")
        argv = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", str(f)] + \
            [x for x in sys.argv[1:] if x != "--smoke"]
        procs.append(subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))

    lines = []

    def pump(i, pr):
        for line in pr.stdout:
            if line.startswith("RESULT "):
                lines.append(json.loads(line[7:]))
                print(line, end="", flush=True)
            elif not any(x in line for x in ("Warning", "warn", "Loading weights", "it/s]")):
                print(f"[gpu{i}] {line}", end="", flush=True)
    th = [threading.Thread(target=pump, args=(i, pr)) for i, pr in enumerate(procs)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    for pr in procs:
        pr.wait()
    return lines


# The worker re-parses the same command line; pass smoke settings explicitly.
if a.smoke:
    sys.argv += ["--profile-tasks", "12", "--heldout", "4", "--batch", "4", "--k", "2", "--eval-n", "1",
                 "--epochs", "1", "--eval-every", "1", "--max-new", "96", "--lrs", "1e-4", "--seeds", "0",
                 "--models", a.models[0]]
ids = [t["id"] for t in tasks]
n_lists = max(1, n_gpu)
A = [[] for _ in range(n_lists)]
for i, m in enumerate(a.models):
    A[i % n_lists].append({"kind": "profile", "model": m, "tasks": ids})
prof = {r["model"]: r for r in run_workers(A, {}) if r["kind"] == "profile"}
chosen = next((m for m in a.models if m in prof and prof[m]["mixed"] >= a.min_mixed),
              max(prof, key=lambda m: prof[m]["mixed"]))
pvals = prof[chosen]["p"]
order = ids[:]
random.Random(1).shuffle(order)
held, pool = order[:a.heldout], order[a.heldout:]
mixed = [i for i in pool if 0 < pvals[i] < 1]
edge = [i for i in pool if pvals[i] in (0.0, 1.0)]
r2 = random.Random(2)
mid_b = r2.sample(mixed, min(a.batch, len(mixed)))
n0 = [i for i in edge if pvals[i] == 0.0]
n1 = [i for i in edge if pvals[i] == 1.0]
h = a.batch // 2
edge_b = r2.sample(n0, min(h, len(n0))) + r2.sample(n1, min(a.batch - min(h, len(n0)), len(n1)))
result("split", model=chosen, heldout=held, mid=mid_b, edge=edge_b, pool_mixed=len(mixed),
       heldout_mean_p=float(np.mean([pvals[i] for i in held])),
       mid_mean_p=float(np.mean([pvals[i] for i in mid_b])), edge_mean_p=float(np.mean([pvals[i] for i in edge_b])))
B = [{"kind": "eval_noise", "model": chosen, "seeds": [1, 2]}]
B += [{"kind": "train", "id": f"mid|lr{lr:g}|s{s}", "model": chosen, "batch": "mid", "tasks": mid_b, "lr": lr, "seed": s}
      for lr in a.lrs for s in a.seeds]
B += [{"kind": "train", "id": f"edge|lr{lr:g}|s0", "model": chosen, "batch": "edge", "tasks": edge_b, "lr": lr, "seed": 0}
      for lr in a.lrs]
B = [j for j in B if j["kind"] != "train" or j["tasks"]]
lists = [[] for _ in range(n_lists)]
for i, j in enumerate(B):
    lists[i % n_lists].append(j)
rs = run_workers(lists, {"heldout": held})
noise = [r for r in rs if r["kind"] == "eval_noise"]
runs = [r for r in rs if r["kind"] == "run"]
summary = {"chosen": chosen, "profiles": {m: {k: v for k, v in r.items() if k not in ("p", "example")}
                                          for m, r in prof.items()}}
if noise:
    summary["base_pass_rate"] = [r["pass_rate"] for r in noise]
    summary["base_greedy"] = next((r["greedy_pass"] for r in noise if "greedy_pass" in r), None)
for r in runs:
    summary[r["id"]] = [(e["epoch"], round(e["pass_rate"], 4), round(e["greedy_pass"], 4)) for e in r["evals"]]
result("summary", **summary)
print(f"done, {(time.time() - T0) / 3600:.2f} h", flush=True)
