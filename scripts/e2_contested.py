"""E2 contested rules: paired fine-tunes from the warmed-up student, one run per
(comparison, arm, draw), full trajectories cut into 16k windows. Kaggle job.

One worker thread per GPU (2 on Kaggle's 2xT4; Kaggle runs scripts as
notebooks, so threads rather than processes). The GPU kernels release the
interpreter lock, so two threads keep both cards busy. Workers claim runs from a
shared ordered list (draw-major, so an interrupted session still leaves complete
draws), restore the warm adapter, train on the arm's trajectories, and
evaluate. Every run prints a "RESULT " line and appends to e2_results.jsonl; a
summary is printed at the end.

Inputs: the E1 job's output mounted with kernel_sources (warm_adapter/,
selected.parquet); falls back to downloading rows if selected.parquet is absent.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
p.add_argument("--manifest", default="data/e2/manifest.json")
p.add_argument("--comparisons", nargs="+", default=["a_outcome", "b_rollouts", "c_task_mix",
                                                    "d_tool_errors", "e_repos"])
p.add_argument("--draws", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--budget", type=int, default=16384)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--test-windows", type=int, default=96)
p.add_argument("--test-points", type=int, default=48)
p.add_argument("--input", default="/kaggle/input", help="where the E1 output is mounted")
p.add_argument("--out-dir", default="/kaggle/working" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else "out_e2")
p.add_argument("--hours", type=float, default=11.3, help="stop claiming runs that would end after this")
p.add_argument("--n-workers", type=int, default=0, help="0 = one per GPU")
p.add_argument("--smoke", action="store_true")
a = p.parse_args()

subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
try:
    import peft  # noqa: F401
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "peft"])
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch loads
import numpy as np  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dv.hfdata import DS, read_rows  # noqa: E402
from dv.train import Student, eval_set  # noqa: E402
from dv.windows import encode_trajectory, make_windows  # noqa: E402

EMBEDDED = None
M = EMBEDDED or json.loads(Path(a.manifest).read_text())
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()
LOCK = threading.Lock()
RUNS = [{"id": f"{c}|{arm}|{d}", "comparison": c, "arm": arm, "draw": d, "rows": M["arms"][c][arm][d]}
        for d in a.draws for c in a.comparisons for arm in M["arms"][c]]


def result(kind, worker, **kw):
    line = json.dumps({"kind": kind, "worker": worker, "min": round((time.time() - T0) / 60, 1), **kw})
    with LOCK:
        print("RESULT " + line, flush=True)
        with open(out / "e2_results.jsonl", "a") as f:
            f.write(line + "\n")


# ---- shared data (main thread) ---------------------------------------------------------
n_gpu = torch.cuda.device_count()
n_workers = a.n_workers or max(1, n_gpu)
runs = RUNS[:2] if a.smoke else RUNS
print(f"{len(runs)} runs on {n_workers} workers ({n_gpu} GPUs)", flush=True)
adapters = glob.glob(f"{a.input}/**/warm_adapter/adapter_config.json", recursive=True)
if not adapters:
    sys.exit(f"no warm_adapter under {a.input}; attach the E1 kernel output")
adapter = str(Path(adapters[0]).parent)
local = (glob.glob(f"{a.input}/**/selected.parquet", recursive=True) or [None])[0]
recs = read_rows(M["test"] + [r for run in runs for r in run["rows"]], local=local)
tok = AutoTokenizer.from_pretrained(a.model)
tools = json.load(open(hf_hub_download(DS, "tools.json", repo_type="dataset")))
test_w, test_p = eval_set(tok, [recs[r]["trajectory"] for r in M["test"]], tools, a.budget,
                          a.test_windows, a.test_points)
# Encode every trajectory once, compactly; windows are cut per run.
enc = {}
for r in sorted({r for run in runs for r in run["rows"]}):
    ids, mask, pre, tm = encode_trajectory(tok, recs[r]["trajectory"], tools, tool_mask=True)
    enc[r] = (np.asarray(ids, np.int32), np.asarray(mask, bool), pre, np.asarray(tm, bool))
del recs
print(f"adapter {adapter}; data {'mounted' if local else 'downloaded'}; {len(test_w)} test windows, "
      f"{len(test_p)} decision points, {len(enc)} trajectories encoded; {(time.time() - T0) / 60:.1f} min",
      flush=True)


def windows(rows):
    ws = []
    for r in rows:
        ids, mask, pre, tm = enc[r]
        ws += make_windows(ids.tolist(), mask.tolist(), pre, a.budget, tool_mask=tm.tolist())
    return ws


queue = list(runs)


# Load the students one after another: the model loader is not thread-safe.
students = [Student(a.model, adapter=adapter, device=f"cuda:{i % n_gpu}" if n_gpu else "cpu")
            for i in range(n_workers)]


def worker(i):
    st = students[i]
    try:
        if n_gpu:
            torch.cuda.set_device(i % n_gpu)
        print(f"worker {i}: {st.dev}", flush=True)
        if i == 0:
            t = time.time()
            result("warm", i, **st.evaluate(test_w), **st.next_action(tok, test_p),
                   eval_sec=round(time.time() - t))
        sec_per_window, eval_min = 9.0, 15.0
        while True:
            with LOCK:
                if not queue:
                    break
                run = queue.pop(0)
            ws = windows(run["rows"])
            if a.smoke:
                ws = ws[:2]
            est_h = (len(ws) * sec_per_window / 60 + eval_min) / 60
            if (time.time() - T0) / 3600 + est_h > a.hours:
                print(f"worker {i}: skipping {run['id']} (would end after {a.hours} h)", flush=True)
                continue
            st.restore()
            t = time.time()
            tl = st.train(ws, lr=a.lr, seed=1000 + run["draw"])
            train_sec = time.time() - t
            sec_per_window = 0.5 * sec_per_window + 0.5 * train_sec / max(len(ws), 1)
            t = time.time()
            ev, na = st.evaluate(test_w), st.next_action(tok, test_p)
            eval_min = 0.5 * eval_min + 0.5 * (time.time() - t) / 60
            result("run", i, **{k: run[k] for k in ("id", "comparison", "arm", "draw")}, **ev, **na,
                   trajectories=len(run["rows"]), windows=len(ws), train_loss=tl,
                   train_sec=round(train_sec), eval_sec=round(time.time() - t))
        print(f"worker {i}: done", flush=True)
    except Exception as e:  # keep the other worker going; report and stop this one
        import traceback
        traceback.print_exc()
        print(f"worker {i}: failed: {e!r}", flush=True)


threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_workers)]
for th in threads:
    th.start()
for th in threads:
    th.join()

# ---- summary --------------------------------------------------------------------------------
rs = [json.loads(x) for x in open(out / "e2_results.jsonl")] if (out / "e2_results.jsonl").exists() else []
warm = next((r for r in rs if r["kind"] == "warm"), None)
done = [r for r in rs if r["kind"] == "run"]
if warm and done:
    print("\nSUMMARY  value = improvement over the warm student (loss drop; agreement gain)")
    for c in a.comparisons:
        for arm in M["arms"][c]:
            v = [r for r in done if r["comparison"] == c and r["arm"] == arm]
            if not v:
                continue
            for k in ("loss", "action_loss", "next_action"):
                x = [(r[k] - warm[k]) if k == "next_action" else (warm[k] - r[k]) for r in v]
                sd = np.std(x, ddof=1) if len(x) > 1 else 0.0
                print(f"  {c:14s} {arm:14s} {k:12s} {np.mean(x):+.4f} sd {sd:.4f} n={len(x)}")
print(f"done, {(time.time() - T0) / 3600:.2f} h")
