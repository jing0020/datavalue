"""Can vLLM replace Hugging Face generation on Kaggle's T4? (docs/rl/next_steps.md)

  1 install: is a TRL-compatible vLLM (0.23-0.34) importable on this machine?
  2 evaluation, one model per GPU: 256 held-out tasks x 16 samples + greedy
      GPU 0: untouched 0.5B student   (HF evaluator, R0: 0.196 / 0.213, greedy 0.289)
      GPU 1: R1 warm checkpoint      (HF evaluator, R1: 0.326 / 0.326, greedy 0.391)
    Pass if pass rates agree within noise and generation is much faster than
    HF's ~47 s per 64 completions.
  3 TRL with vLLM rollouts (colocate mode): 2 GRPO steps on 16 tasks; step time
    against HF's ~80 s.
Each worker has a time limit, so a hang cannot use up the quota.
"""
import argparse
import glob
import json
import os
import signal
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
p.add_argument("--n", type=int, default=16)
p.add_argument("--max-new", type=int, default=512)
p.add_argument("--worker-minutes", type=int, default=30)
p.add_argument("--out-dir", default="/kaggle/working" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else "out_vllm")
p.add_argument("--worker", default=None, help=argparse.SUPPRESS)
a = p.parse_args()
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def result(kind, **kw):
    _result(kind, T0, **kw)


if a.worker:
    # vLLM would otherwise start its engine in a new process that re-runs this
    # script; keep the engine in this process instead.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    spec = json.loads(Path(a.worker).read_text())
    T0 = spec["t0"]
    signal.alarm(a.worker_minutes * 60)          # hard stop for this worker
    tasks = {t["id"]: t for t in spec["tasks"]}
    held = [tasks[i] for i in spec["heldout"]]
    for job in spec["jobs"]:
        try:
            if job["kind"] == "eval":
                from transformers import AutoTokenizer
                from dv.rl import load_model
                from dv.rlfast import evaluate, make_llm
                model_dir = a.model
                if job.get("adapter"):       # merge the LoRA adapter and save a plain model for vLLM
                    model, tok = load_model(a.model, "cuda", adapter=job["adapter"])
                    model_dir = str(out / f"merged_{job['name']}")
                    model.save_pretrained(model_dir)
                    tok.save_pretrained(model_dir)
                    del model
                    import torch
                    torch.cuda.empty_cache()
                tok = AutoTokenizer.from_pretrained(model_dir)
                t = time.time()
                llm = make_llm(model_dir)
                load_s = time.time() - t
                t = time.time()
                e = evaluate(llm, tok, held, n=a.n, greedy=False, seed=1, max_new=a.max_new)
                gen_s = time.time() - t
                t2 = time.time()
                g = evaluate(llm, tok, held, n=0, greedy=True, max_new=a.max_new)
                n_comp = len(held) * a.n
                result("vllm_eval", name=job["name"], n=a.n, pass_rate=e["pass_rate"], greedy_pass=g["greedy_pass"],
                       comp_tokens=e["comp_tokens"], truncated=e["truncated"], load_sec=round(load_s),
                       sample_and_test_sec=round(gen_s), greedy_sec=round(time.time() - t2),
                       completions=n_comp, per_task=e["per_task"])
            elif job["kind"] == "trl":
                from dv.rl import load_model, train_grpo
                model, tok = load_model(a.model, "cuda")
                ts = [tasks[i] for i in job["tasks"]]
                pm, log, sec = train_grpo(model, tok, ts, epochs=1, lr=2e-5, seed=0, out_dir=str(out / "trl_vllm"),
                                          k=8, max_new=a.max_new, use_vllm=True, vllm_memory=0.35)
                steps = [r for r in log if "reward" in r]
                result("trl_vllm", steps=len(steps), train_sec=round(sec),
                       step_time=[round(float(r.get("step_time", 0)), 1) for r in steps],
                       reward=[round(float(r["reward"]), 3) for r in steps],
                       length=[round(float(r.get("completions/mean_length", 0))) for r in steps])
        except BaseException as e:  # report and go on (includes the time-limit alarm)
            import traceback
            traceback.print_exc()
            result("failed", job=job["kind"], name=job.get("name"), error=repr(e)[:500])
    sys.exit(0)

# ---- coordinator ---------------------------------------------------------------------------------


def vllm_version():
    r = subprocess.run([sys.executable, "-c", "import vllm, torch; print(vllm.__version__, torch.__version__, "
                        "torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"],
                       capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None, r.stderr[-800:]


# Kaggle ships torchao 0.10, which current PEFT/vLLM reject on import.
subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
ver, err = vllm_version()
if ver is None:
    print("vLLM not importable after the TRL install; trying a direct install", flush=True)
    subprocess.call([sys.executable, "-m", "pip", "install", "-q", "vllm>=0.23.0,<0.35.0"])
    ver, err = vllm_version()
result("install", vllm=ver, error=None if ver else err)
if ver is None:
    sys.exit("vLLM could not be installed or imported")

from dv.codeenv import load_tasks  # noqa: E402
import torch  # noqa: E402

n_gpu = torch.cuda.device_count()
split = json.loads(Path(a.split).read_text())
by_id = {t["id"]: t for t in load_tasks()}
ids = split["heldout"] + split["pool"][:16]
spec = {"t0": T0, "heldout": split["heldout"],
        "tasks": [{k: by_id[i][k] for k in ("id", "question", "tests", "solution", "signatures")} for i in ids]}
adapters = glob.glob(f"{a.input}/**/warm_s0/adapter_config.json", recursive=True)
warm = str(Path(adapters[0]).parent) if adapters else None
result("setup", gpus=n_gpu, warm_adapter=warm)
me = str(Path(__file__).resolve())
jobs = [[{"kind": "eval", "name": "base"}]]
if warm:
    jobs.append([{"kind": "eval", "name": "warm", "adapter": warm}])
run_workers(me, sys.argv[1:], jobs if n_gpu > 1 else [sum(jobs, [])], spec, out, n_gpu)
run_workers(me, sys.argv[1:], [[{"kind": "trl", "tasks": split["pool"][:16]}]], spec, out, n_gpu)
print(f"done, {(time.time() - T0) / 3600:.2f} h", flush=True)
