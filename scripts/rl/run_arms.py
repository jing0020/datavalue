"""Run RL value-measurement arms from a manifest (phases 2-4 of docs/rl/next_steps.md).

Manifest (JSON, see scripts/rl/build_r2_manifest.py):
  {"name": ..., "heldout": [task ids], "batch": 128, "epochs": 2, "lr": 2e-5,
   "arms": {"random": [[ids of draw 0], [ids of draw 1], ...], "mixed": [...], ...}}
From the warm-2 checkpoint (warm2_s0/, mounted from the R1c job's output), each
(arm, draw) is one GRPO run with seed = draw, evaluated on the held-out tasks
(16 samples each, on the trainer's vLLM engine after a final weight sync).
`--draws` selects which draws this job runs (split long phases across jobs);
`--baseline` also evaluates the starting model twice. Each job runs in its own
process, one per GPU at a time; a time guard stops starting new runs after
`--hours`. Every result is a RESULT line; analysis: scripts/rl/analyze_arms.py.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dv.jobs import result as _result, run_workers  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--manifest", required=True)
p.add_argument("--draws", type=int, nargs="*", default=None, help="draw indices to run (default all)")
p.add_argument("--arms", nargs="*", default=None, help="arms to run (default all)")
p.add_argument("--baseline", action="store_true")
p.add_argument("--input", default="/kaggle/input", help="where warm2_s0/ is mounted")
p.add_argument("--k", type=int, default=8)
p.add_argument("--eval-n", type=int, default=16)
p.add_argument("--max-new", type=int, default=512)
p.add_argument("--hours", type=float, default=11.0, help="start no run after this")
p.add_argument("--no-vllm", action="store_true")
p.add_argument("--data", default=None, help="local KodCode parquet; downloaded if absent")
p.add_argument("--out-dir", default="/kaggle/working" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else "out_arms")
p.add_argument("--smoke", action="store_true", help="tiny CPU run (implies --no-vllm)")
p.add_argument("--worker", default=None, help=argparse.SUPPRESS)
a = p.parse_args()
if a.smoke:
    a.no_vllm, a.k, a.eval_n, a.max_new = True, 2, 1, 64
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()
M = json.loads(Path(a.manifest).read_text())


def result(kind, **kw):
    _result(kind, T0, **kw)


if a.worker:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    from dv.rl import load_model, train_grpo
    spec = json.loads(Path(a.worker).read_text())
    T0 = spec["t0"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tasks = {t["id"]: t for t in spec["tasks"]}
    held = [tasks[i] for i in spec["heldout"]]
    for job in spec["jobs"]:
        try:
            if job["kind"] == "baseline":
                if a.no_vllm:
                    from dv.rl import evaluate
                    model, tok = load_model(spec["model"], dev)
                    evs = [evaluate(model, tok, held, n=a.eval_n, seed=s, max_new=a.max_new) for s in (1, 2)]
                else:
                    from transformers import AutoTokenizer
                    from dv.rlfast import evaluate, make_llm
                    tok = AutoTokenizer.from_pretrained(spec["model"])
                    llm = make_llm(spec["model"])
                    evs = [evaluate(llm, tok, held, n=a.eval_n, seed=s, max_new=a.max_new) for s in (1, 2)]
                for s, e in zip((1, 2), evs):
                    result("baseline", seed=s, **e)
            else:
                model, tok = load_model(spec["model"], dev)
                ts = [tasks[i] for i in job["tasks"]]

                def post(trainer):
                    if a.no_vllm:
                        from dv.rl import evaluate
                        return evaluate(trainer.model, tok, held, n=a.eval_n, seed=1, max_new=a.max_new)
                    from dv.rlfast import evaluate
                    trainer.vllm_generation.sync_weights()
                    return evaluate(trainer.vllm_generation.llm, tok, held, n=a.eval_n, seed=1, max_new=a.max_new)

                pm, log, sec, e = train_grpo(model, tok, ts, epochs=M.get("epochs", 2), lr=M.get("lr", 2e-5),
                                             seed=job["draw"], out_dir=str(out / "trl" / job["id"]), k=a.k,
                                             max_new=a.max_new, tasks_per_step=min(8, len(ts)),
                                             use_vllm=not a.no_vllm, vllm_memory=0.35, post=post)
                steps = [r for r in log if "reward" in r]
                result("run", id=job["id"], arm=job["arm"], draw=job["draw"], train_sec=round(sec), steps=len(steps),
                       zero_std=[round(float(r.get("frac_reward_zero_std", 0)), 2) for r in steps],
                       reward=[round(float(r["reward"]), 3) for r in steps],
                       length=[round(float(r.get("completions/mean_length", 0))) for r in steps], **e)
        except BaseException as ex:
            import traceback
            traceback.print_exc()
            result("failed", job={k: v for k, v in job.items() if k != "tasks"}, error=repr(ex)[:500])
    sys.exit(0)

subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])  # Kaggle's is too old
from dv.codeenv import load_tasks  # noqa: E402

try:
    import torch
    n_gpu = torch.cuda.device_count()
except ImportError:
    n_gpu = 0
models = glob.glob(f"{a.input}/**/warm2_s0/config.json", recursive=True)
if not models:
    sys.exit(f"no warm2_s0 model under {a.input}; attach the R1c job's output")
arms = [x for x in M["arms"] if a.arms is None or x in a.arms]
n_draws = max(len(v) for v in M["arms"].values())
draws = a.draws if a.draws is not None else list(range(n_draws))
jobs = [{"kind": "baseline", "id": "baseline"}] if a.baseline else []
for d in draws:                                           # draw-major: an early stop leaves whole draws
    for arm in arms:
        if d < len(M["arms"][arm]):
            jobs.append({"kind": "train", "id": f"{arm}|d{d}", "arm": arm, "draw": d, "tasks": M["arms"][arm][d]})
need = set(M["heldout"]) | {i for j in jobs for i in j.get("tasks", [])}
by_id = {t["id"]: t for t in load_tasks(a.data)}
spec = {"t0": T0, "model": str(Path(models[0]).parent), "heldout": M["heldout"],
        "tasks": [{k: by_id[i][k] for k in ("id", "question", "tests", "solution", "signatures")} for i in need]}
result("plan", manifest=M.get("name"), model=spec["model"], arms=arms, draws=draws, jobs=len(jobs), gpus=n_gpu,
       vllm=not a.no_vllm)
me = str(Path(__file__).resolve())
argv = [x for x in sys.argv[1:] if x != "--smoke"] + (["--no-vllm", "--k", "2", "--eval-n", "1", "--max-new", "64"]
                                                     if a.smoke else [])
slots = max(1, n_gpu)
for w in range(0, len(jobs), slots):
    if (time.time() - T0) / 3600 > a.hours:
        result("stopped", remaining=[j["id"] for j in jobs[w:]])
        break
    run_workers(me, argv, [[j] for j in jobs[w:w + slots]], spec, out, n_gpu)
print(f"done, {(time.time() - T0) / 3600:.2f} h", flush=True)
