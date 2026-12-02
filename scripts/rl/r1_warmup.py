"""R1: warm up the RL student, then check that batch value now reflects task
content (see docs/rl/next_steps.md).

R0 found that, from the untouched student, most of GRPO's early gain is generic
format learning, which any batch teaches. R1:
  A  warm-up: GRPO on `--warm-tasks` new KodCode tasks for `--warm-epochs`
     epochs, one seed per GPU, held-out evaluation after every epoch; adapters
     saved to <out>/warm_s<seed>/
  B  from warm seed 0: re-profile R0's pool tasks (k samples each) to get the
     warm policy's p, and evaluate the warm student twice (baseline and noise)
  C  validation from warm seed 0, `--epochs` epochs, `--seeds` seeds:
       mixed    32 pool tasks with 0 < p < 1 under the warm policy
       control  32 pool tasks the warm policy never or always solves
     Pass criterion: the control gains about 0, the mixed batch clearly more.

Uses R0's split (data/rl/r0_split.json): the same 256 held-out tasks.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dv.jobs import result as _result, run_workers, spread  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
p.add_argument("--split", default=str(ROOT / "data/rl/r0_split.json"))
p.add_argument("--warm-tasks", type=int, default=256)
p.add_argument("--warm-epochs", type=int, default=2)
p.add_argument("--warm-seeds", type=int, nargs="+", default=[0, 1])
p.add_argument("--k", type=int, default=8)
p.add_argument("--eval-n", type=int, default=4)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--epochs", type=int, default=4)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--max-new", type=int, default=512)
p.add_argument("--gen-batch", type=int, default=64)
p.add_argument("--hours", type=float, default=5.0, help="skip validation runs that would end after this")
p.add_argument("--data", default=None, help="local KodCode parquet; downloaded if absent")
p.add_argument("--out-dir", default="/kaggle/working" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else "out_r1")
p.add_argument("--smoke", action="store_true", help="tiny CPU run")
p.add_argument("--worker", default=None, help=argparse.SUPPRESS)
a = p.parse_args()
if a.smoke:
    a.warm_tasks, a.warm_epochs, a.warm_seeds, a.k, a.eval_n = 4, 1, [0], 2, 1
    a.batch, a.epochs, a.seeds, a.max_new = 2, 1, [0], 64
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def result(kind, **kw):
    _result(kind, T0, **kw)


# ---- worker ----------------------------------------------------------------------------------
if a.worker:
    import numpy as np
    import torch
    from transformers import TrainerCallback
    from dv.rl import evaluate, load_model, reference_loss, sample, score, train_grpo
    spec = json.loads(Path(a.worker).read_text())
    T0 = spec["t0"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tasks = {t["id"]: t for t in spec["tasks"]}
    held = [tasks[i] for i in spec["heldout"]]
    gk = dict(max_new=a.max_new, gen_batch=a.gen_batch)

    def eval_callback(job_id, every):
        class EvalEvery(TrainerCallback):
            def on_epoch_end(self, args, state, control, model=None, **kw):
                ep = round(state.epoch)
                if ep % every == 0:
                    e = evaluate(model, tok, held, n=a.eval_n, seed=100 + ep, **gk)
                    result("eval", id=job_id, epoch=ep, pass_rate=e["pass_rate"], greedy_pass=e["greedy_pass"],
                           comp_tokens=e["comp_tokens"], ref_loss=reference_loss(model, tok, held),
                           per_task=e["per_task"])
        return EvalEvery()

    def summarise(job, log, sec):
        steps = [r for r in log if "reward" in r]
        result("run", id=job["id"], train_sec=round(sec), steps=len(steps),
               reward=[round(float(r["reward"]), 3) for r in steps],
               zero_std=[round(float(r.get("frac_reward_zero_std", 0)), 2) for r in steps],
               length=[round(float(r.get("completions/mean_length", 0))) for r in steps],
               **{k: job[k] for k in job if k not in ("tasks", "kind", "id")})

    for job in spec["jobs"]:
        try:
            if job["kind"] == "warmup":
                model, tok = load_model(a.model, dev)
                pm, log, sec = train_grpo(model, tok, [tasks[i] for i in job["tasks"]], epochs=a.warm_epochs,
                                          lr=a.lr, seed=job["seed"], out_dir=str(out / "trl" / job["id"]), k=a.k,
                                          max_new=a.max_new, callbacks=[eval_callback(job["id"], 1)],
                                          tasks_per_step=min(8, len(job["tasks"])))
                pm.save_pretrained(str(out / f"warm_s{job['seed']}"))
                summarise(job, log, sec)
            elif job["kind"] == "profile":
                model, tok = load_model(a.model, dev, adapter=spec["adapter"])
                ts = [tasks[i] for i in job["tasks"]]
                texts, lens = sample(model, tok, ts, a.k, **gk)
                ps = [float(np.mean(r)) for r in score(ts, texts)]
                result("profile", part=job["part"], tasks=len(ts), mean_p=float(np.mean(ps)),
                       comp_tokens=float(np.mean([x for l in lens for x in l])),
                       p={i: round(x, 3) for i, x in zip(job["tasks"], ps)})
                for s in job.get("eval_seeds", []):
                    e = evaluate(model, tok, held, n=a.eval_n, seed=s, **gk)
                    result("warm_eval", seed=s, pass_rate=e["pass_rate"], greedy_pass=e["greedy_pass"],
                           comp_tokens=e["comp_tokens"], ref_loss=reference_loss(model, tok, held),
                           per_task=e["per_task"])
            elif job["kind"] == "train":
                if (time.time() - T0) / 3600 + job["est_h"] > a.hours:
                    result("skipped", id=job["id"])
                    continue
                model, tok = load_model(a.model, dev, adapter=spec["adapter"])
                pm, log, sec = train_grpo(model, tok, [tasks[i] for i in job["tasks"]], epochs=a.epochs, lr=a.lr,
                                          seed=job["seed"], out_dir=str(out / "trl" / job["id"]), k=a.k,
                                          max_new=a.max_new, callbacks=[eval_callback(job["id"], a.epochs)],
                                          tasks_per_step=min(8, len(job["tasks"])))
                summarise(job, log, sec)
        except Exception as e:  # report and go on with the next job
            import traceback
            traceback.print_exc()
            result("failed", job={k: v for k, v in job.items() if k != "tasks"}, error=repr(e))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    sys.exit(0)

# ---- coordinator ---------------------------------------------------------------------------------
subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
import numpy as np  # noqa: E402
from dv.codeenv import load_tasks, run_many  # noqa: E402

try:
    import torch
    n_gpu = torch.cuda.device_count()
except ImportError:
    n_gpu = 0
split = json.loads(Path(a.split).read_text())
held_ids, pool_ids = split["heldout"], split["pool"]
if a.smoke:
    held_ids, pool_ids = held_ids[:2], pool_ids[:8]
all_tasks = load_tasks(a.data)
by_id = {t["id"]: t for t in all_tasks}
used = set(split["base_p"])
fresh = [t for t in all_tasks if t["id"] not in used]
cand = random.Random(10).sample(fresh, int(a.warm_tasks * 1.1) + 8)
ok = run_many([(t["solution"], t["tests"]) for t in cand])
warm = [t["id"] for t, o in zip(cand, ok) if o][:a.warm_tasks]
need = set(held_ids) | set(pool_ids) | set(warm)
slim = [{k: by_id[i][k] for k in ("id", "question", "tests", "solution", "signatures")} for i in need]
result("tasks", warm=len(warm), heldout=len(held_ids), pool=len(pool_ids), warm_reference_pass=float(np.mean(ok)))
spec = {"t0": T0, "tasks": slim, "heldout": held_ids}
me = str(Path(__file__).resolve())
argv = [x for x in sys.argv[1:] if x != "--smoke"]
if a.smoke:
    argv += ["--warm-tasks", "4", "--warm-epochs", "1", "--warm-seeds", "0", "--k", "2", "--eval-n", "1",
             "--batch", "2", "--epochs", "1", "--seeds", "0", "--max-new", "64"]

# A: warm-up, one seed per GPU
A = [{"kind": "warmup", "id": f"warm|s{s}", "seed": s, "tasks": warm} for s in a.warm_seeds]
rs = run_workers(me, argv, spread(A, n_gpu), spec, out, n_gpu)
adapter = out / f"warm_s{a.warm_seeds[0]}"
if not (adapter / "adapter_config.json").exists():
    sys.exit(f"warm-up failed: no adapter at {adapter}")
spec["adapter"] = str(adapter)

# B: re-profile the pool at the warm checkpoint, plus two baseline evaluations
halves = [pool_ids[i::max(1, n_gpu)] for i in range(max(1, n_gpu))]
B = [{"kind": "profile", "part": i, "tasks": h, "eval_seeds": [1 + i] if n_gpu > 1 else [1, 2]}
     for i, h in enumerate(halves)]
rs += run_workers(me, argv, [[j] for j in B], spec, out, n_gpu)
wp = {}
for r in rs:
    if r["kind"] == "profile":
        wp.update(r["p"])
mixed = [i for i in pool_ids if 0 < wp.get(i, -1) < 1]
never = [i for i in pool_ids if wp.get(i) == 0.0]
always = [i for i in pool_ids if wp.get(i) == 1.0]
r2 = random.Random(3)
mix_b = r2.sample(mixed, min(a.batch, len(mixed)))
h = min(a.batch // 2, len(always))
ctl_b = r2.sample(always, h) + r2.sample(never, min(a.batch - h, len(never)))
result("split", mixed_available=len(mixed), never=len(never), always=len(always),
       mixed_batch=mix_b, control_batch=ctl_b, control_always=h,
       base_p_mixed=float(np.mean([split["base_p"][i] for i in mix_b])),
       base_p_control=float(np.mean([split["base_p"][i] for i in ctl_b])))

# C: validation runs from the warm checkpoint
done_a = [r for r in rs if r["kind"] == "run" and r["id"].startswith("warm")]
# hours per validation run: its steps at the warm-up's seconds per step (an
# overestimate, since that includes the warm-up's evaluations) plus one evaluation
steps_c = a.epochs * -(-a.batch // 8)
est_h = 0.7 if not done_a or not done_a[0]["steps"] else \
    steps_c * done_a[0]["train_sec"] / done_a[0]["steps"] / 3600 + 0.3
C = [{"kind": "train", "id": f"{b}|s{s}", "batch": b, "seed": s, "tasks": t, "est_h": est_h}
     for s in a.seeds for b, t in (("mixed", mix_b), ("control", ctl_b)) if t]
rs += run_workers(me, argv, spread(C, n_gpu), spec, out, n_gpu)
summary = {"warm_curve": [(r["id"], r["epoch"], round(r["pass_rate"], 4), round(r["greedy_pass"], 4),
                           round(r["comp_tokens"])) for r in rs if r["kind"] == "eval" and r["id"].startswith("warm")],
           "warm_baseline": [round(r["pass_rate"], 4) for r in rs if r["kind"] == "warm_eval"],
           "validation": {r["id"]: (round(r["pass_rate"], 4), round(r["greedy_pass"], 4))
                          for r in rs if r["kind"] == "eval" and not r["id"].startswith("warm")}}
result("summary", **summary)
print(f"done, {(time.time() - T0) / 3600:.2f} h", flush=True)
