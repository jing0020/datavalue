"""R1c (warm-up 2): continue the RL warm-up until the generic gain is gone,
then check that a no-signal control batch gains about 0 (docs/rl/next_steps.md).

R1b found the control batch (tasks the R1 warm student always or never solves)
still gained +0.015, and larger gains went with shorter answers: the R1
warm-up had not plateaued. R1c:
  A  warm-up 2: GRPO from the R1 warm checkpoint (warm_s0) on `--warm-tasks`
     new KodCode tasks (not in R0's 768, not among R1's warm-up candidates),
     up to `--max-epochs` epochs, one seed per GPU. Held-out evaluation after
     each epoch on the trainer's vLLM engine; training stops when pass rate
     gains less than `--plateau-gain` and completion length changes less than
     `--plateau-len` (relative) from the previous epoch. The fully merged
     weights are saved to <out>/warm2_s<seed>/.
  B  from warm2_s0: re-profile R0's pool (k samples, vLLM) and evaluate twice
     (baseline and noise)
  C  control (half always-, half never-solved under warm-2) and random batches,
     128 tasks, `--seeds` seeds, 2 epochs, as in R1b
Pass criterion: control gain about 0; random − control > 0.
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
p.add_argument("--input", default="/kaggle/input", help="where the R1 output (warm_s0/) is mounted")
p.add_argument("--warm-tasks", type=int, default=512)
p.add_argument("--max-epochs", type=int, default=4)
p.add_argument("--warm-seeds", type=int, nargs="+", default=[0, 1])
p.add_argument("--plateau-gain", type=float, default=0.01)
p.add_argument("--plateau-len", type=float, default=0.10)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--k", type=int, default=8)
p.add_argument("--eval-n", type=int, default=16)
p.add_argument("--max-new", type=int, default=512)
p.add_argument("--hours", type=float, default=9.0, help="start no job after this")
p.add_argument("--no-vllm", action="store_true")
p.add_argument("--data", default=None, help="local KodCode parquet; downloaded if absent")
p.add_argument("--out-dir", default="/kaggle/working" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else "out_r1c")
p.add_argument("--smoke", action="store_true", help="tiny CPU run (implies --no-vllm)")
p.add_argument("--worker", default=None, help=argparse.SUPPRESS)
a = p.parse_args()
if a.smoke:
    a.no_vllm, a.warm_tasks, a.max_epochs, a.warm_seeds = True, 2, 2, [0]
    a.batch, a.epochs, a.seeds, a.k, a.eval_n, a.max_new = 2, 1, [0], 2, 1, 64
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def result(kind, **kw):
    _result(kind, T0, **kw)


# ---- worker: one job per process ---------------------------------------------------------------
if a.worker:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"   # keep vLLM's engine in this process
    import numpy as np
    import torch
    from transformers import TrainerCallback
    from dv.rl import load_model, train_grpo
    spec = json.loads(Path(a.worker).read_text())
    T0 = spec["t0"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tasks = {t["id"]: t for t in spec["tasks"]}
    held = [tasks[i] for i in spec["heldout"]]

    def eval_trainer(trainer, tok, seed):
        """Held-out evaluation of the trainer's current weights."""
        if a.no_vllm:
            from dv.rl import evaluate
            return evaluate(trainer.model, tok, held, n=a.eval_n, seed=seed, max_new=a.max_new)
        from dv.rlfast import evaluate
        trainer.vllm_generation.sync_weights()
        return evaluate(trainer.vllm_generation.llm, tok, held, n=a.eval_n, seed=seed, max_new=a.max_new)

    def save_merged(pm, tok, d):
        merged = pm.merge_and_unload()
        merged.save_pretrained(str(d))
        tok.save_pretrained(str(d))

    for job in spec["jobs"]:
        try:
            if job["kind"] == "warmup":
                model, tok = load_model(a.model, dev, adapter=spec["adapter"])
                curve = []

                class EpochEval(TrainerCallback):
                    """Evaluate after each epoch; stop when pass rate and length level off."""
                    def on_epoch_end(self, args, state, control, **kw):
                        e = eval_trainer(self.trainer, tok, seed=1)
                        ep = round(state.epoch)
                        curve.append((ep, e["pass_rate"], e["comp_tokens"]))
                        result("warm_eval", id=job["id"], epoch=ep, pass_rate=e["pass_rate"],
                               greedy_pass=e["greedy_pass"], comp_tokens=e["comp_tokens"],
                               truncated=e.get("truncated"), per_task=e["per_task"])
                        if len(curve) >= 2:
                            (_, p0, l0), (_, p1, l1) = curve[-2], curve[-1]
                            if p1 - p0 < a.plateau_gain and abs(l1 - l0) / max(l0, 1) < a.plateau_len:
                                result("plateau", id=job["id"], epoch=ep)
                                control.should_training_stop = True
                        return control

                pm, log, sec = train_grpo(model, tok, [tasks[i] for i in job["tasks"]], epochs=a.max_epochs,
                                          lr=a.lr, seed=job["seed"], out_dir=str(out / "trl" / job["id"]), k=a.k,
                                          max_new=a.max_new, tasks_per_step=min(8, len(job["tasks"])),
                                          use_vllm=not a.no_vllm, vllm_memory=0.35, callbacks=[EpochEval()])
                save_merged(pm, tok, out / f"warm2_s{job['seed']}")
                steps = [r for r in log if "reward" in r]
                result("warmup", id=job["id"], seed=job["seed"], train_sec=round(sec), steps=len(steps),
                       curve=curve, length=[round(float(r.get("completions/mean_length", 0))) for r in steps])
            elif job["kind"] == "profile":
                from transformers import AutoTokenizer
                d = spec["warm2"]
                tok = AutoTokenizer.from_pretrained(d)
                ts = [tasks[i] for i in job["tasks"]]
                if a.no_vllm:
                    from dv.rl import evaluate, sample, score
                    model, tok = load_model(d, dev)
                    texts, _ = sample(model, tok, ts, a.k, max_new=a.max_new)
                    evs = [evaluate(model, tok, held, n=a.eval_n, seed=s, max_new=a.max_new) for s in job["eval_seeds"]]
                else:
                    from dv.rl import score
                    from dv.rlfast import evaluate, make_llm, sample
                    llm = make_llm(d)
                    texts, _ = sample(llm, tok, ts, a.k, max_new=a.max_new)
                    evs = [evaluate(llm, tok, held, n=a.eval_n, seed=s, max_new=a.max_new) for s in job["eval_seeds"]]
                ps = [float(np.mean(r)) for r in score(ts, texts)]
                result("profile", part=job["part"], mean_p=float(np.mean(ps)), p=dict(zip(job["tasks"], ps)))
                for s, e in zip(job["eval_seeds"], evs):
                    result("baseline", seed=s, **e)
            elif job["kind"] == "train":
                model, tok = load_model(spec["warm2"], dev)
                ts = [tasks[i] for i in job["tasks"]]
                pm, log, sec, e = train_grpo(model, tok, ts, epochs=a.epochs, lr=a.lr, seed=job["seed"],
                                             out_dir=str(out / "trl" / job["id"]), k=a.k, max_new=a.max_new,
                                             tasks_per_step=min(8, len(ts)), use_vllm=not a.no_vllm,
                                             vllm_memory=0.35, post=lambda tr: eval_trainer(tr, tok, seed=1))
                steps = [r for r in log if "reward" in r]
                result("run", id=job["id"], batch=job["batch"], seed=job["seed"], train_sec=round(sec),
                       steps=len(steps), zero_std=[round(float(r.get("frac_reward_zero_std", 0)), 2) for r in steps],
                       length=[round(float(r.get("completions/mean_length", 0))) for r in steps], **e)
        except BaseException as ex:  # report; the coordinator goes on
            import traceback
            traceback.print_exc()
            result("failed", job={k: v for k, v in job.items() if k != "tasks"}, error=repr(ex)[:500])
    sys.exit(0)

# ---- coordinator ---------------------------------------------------------------------------------
subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])  # Kaggle's is too old
import numpy as np  # noqa: E402
from dv.codeenv import load_tasks, run_many  # noqa: E402

try:
    import torch
    n_gpu = torch.cuda.device_count()
except ImportError:
    n_gpu = 0
split = json.loads(Path(a.split).read_text())
held_ids, pool = split["heldout"], split["pool"]
if a.smoke:
    held_ids, pool = held_ids[:2], pool[:8]
adapters = glob.glob(f"{a.input}/**/warm_s0/adapter_config.json", recursive=True)
if not adapters:
    sys.exit(f"no warm_s0 adapter under {a.input}; attach the R1 job's output")
all_tasks = load_tasks(a.data)
by_id = {t["id"]: t for t in all_tasks}
# Exclude R0's tasks and every candidate R1 drew for its warm-up (same seed and order as r1_warmup.py).
used = set(split["base_p"])
fresh = [t for t in all_tasks if t["id"] not in used]
r1_cand = {t["id"] for t in random.Random(10).sample(fresh, int(256 * 1.1) + 8)}
fresh2 = [t for t in fresh if t["id"] not in r1_cand]
cand = random.Random(20).sample(fresh2, int(a.warm_tasks * 1.1) + 8)
ok = run_many([(t["solution"], t["tests"]) for t in cand])
warm2 = [t["id"] for t, o in zip(cand, ok) if o][:a.warm_tasks]
spec = {"t0": T0, "adapter": str(Path(adapters[0]).parent), "heldout": held_ids}


def with_tasks(ids):
    spec["tasks"] = [{k: by_id[i][k] for k in ("id", "question", "tests", "solution", "signatures")}
                     for i in set(held_ids) | set(pool) | set(ids)]


with_tasks(warm2)
result("plan", warm2_tasks=len(warm2), warm2_reference_pass=float(np.mean(ok)), heldout=len(held_ids),
       pool=len(pool), excluded_r1_candidates=len(r1_cand), vllm=not a.no_vllm, gpus=n_gpu)
me = str(Path(__file__).resolve())
argv = [x for x in sys.argv[1:] if x != "--smoke"]
if a.smoke:
    argv += ["--no-vllm", "--warm-tasks", "2", "--max-epochs", "2", "--warm-seeds", "0", "--batch", "2",
             "--epochs", "1", "--seeds", "0", "--k", "2", "--eval-n", "1", "--max-new", "64"]

# A: warm-up 2, one seed per GPU
rs = run_workers(me, argv, [[{"kind": "warmup", "id": f"warm2|s{s}", "seed": s, "tasks": warm2}]
                            for s in a.warm_seeds], spec, out, n_gpu)
warm2_dir = out / f"warm2_s{a.warm_seeds[0]}"
if not (warm2_dir / "config.json").exists():
    sys.exit(f"warm-up 2 failed: no model at {warm2_dir}")
spec["warm2"] = str(warm2_dir)

# B: re-profile the pool at warm-2 (two halves) and two baseline evaluations
halves = [pool[i::max(1, n_gpu)] for i in range(max(1, n_gpu))]
B = [[{"kind": "profile", "part": i, "tasks": h, "eval_seeds": [1 + i] if n_gpu > 1 else [1, 2]}]
     for i, h in enumerate(halves)]
rs += run_workers(me, argv, B, spec, out, n_gpu)
wp = {}
for r in rs:
    if r["kind"] == "profile":
        wp.update(r["p"])
always = [i for i in pool if wp.get(i) == 1.0]
never = [i for i in pool if wp.get(i) == 0.0]
mixed = [i for i in pool if 0 < wp.get(i, -1) < 1]
result("warm2_pool", always=len(always), never=len(never), mixed=len(mixed), mean_p=float(np.mean(list(wp.values()))))

# C: control vs random from warm-2
jobs = []
for s in a.seeds:
    r = random.Random(2000 + s)
    h = min(a.batch // 2, len(always))
    jobs += [{"kind": "train", "id": f"control|s{s}", "batch": "control", "seed": s,
              "tasks": r.sample(always, h) + r.sample(never, min(a.batch - h, len(never)))},
             {"kind": "train", "id": f"random|s{s}", "batch": "random", "seed": s,
              "tasks": r.sample(pool, min(a.batch, len(pool)))}]
slots = max(1, n_gpu)
for w in range(0, len(jobs), slots):
    if (time.time() - T0) / 3600 > a.hours:
        result("stopped", remaining=[j["id"] for j in jobs[w:]])
        break
    rs += run_workers(me, argv, [[j] for j in jobs[w:w + slots]], spec, out, n_gpu)

base = [r["pass_rate"] for r in rs if r["kind"] == "baseline"]
runs = [r for r in rs if r["kind"] == "run"]
if base and runs:
    b0 = float(np.mean(base))
    result("summary", baseline=base, curves={r["id"]: r["curve"] for r in rs if r["kind"] == "warmup"},
           gains={r["id"]: round(r["pass_rate"] - b0, 4) for r in runs},
           random_minus_control=[round(x["pass_rate"] - y["pass_rate"], 4) for x in runs for y in runs
                                 if x["batch"] == "random" and y["batch"] == "control" and x["seed"] == y["seed"]])
print(f"done, {(time.time() - T0) / 3600:.2f} h", flush=True)
