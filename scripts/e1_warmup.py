"""E1 warm-up: teach the student the agent format once, so E2/E3 measure the
value of data beyond format learning. Kaggle job (one T4).

  1. download the rows named in the embedded manifest; save them as
     selected.parquet so E2 jobs can mount this job's output instead
  2. outcome metrics of the untouched student on the test set
  3. one random 16k window from each of ~800 resolved trajectories, with a
     learning curve on 24 test windows every 100 steps
  4. outcome metrics after warm-up; adapter saved to warm_adapter/
Results are printed as lines starting with "RESULT " (the log is what we can
retrieve from Kaggle).
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
p.add_argument("--manifest", default="data/e2/manifest.json")
p.add_argument("--budget", type=int, default=16384)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--n-warm", type=int, default=800)
p.add_argument("--test-windows", type=int, default=96)
p.add_argument("--test-points", type=int, default=48)
p.add_argument("--curve-every", type=int, default=100)
p.add_argument("--out-dir", default="/kaggle/working" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else "out_e1")
p.add_argument("--smoke", action="store_true", help="tiny CPU run: few rows, short budget")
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
from dv.hfdata import DS, read_rows, save_rows  # noqa: E402
from dv.train import Student, eval_set, fmt_time  # noqa: E402
from dv.windows import encode_trajectory, make_windows  # noqa: E402

EMBEDDED = None
M = EMBEDDED or json.loads(Path(a.manifest).read_text())
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def result(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, "min": round((time.time() - T0) / 60, 1), **kw}), flush=True)


dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
print("device:", dev, "x", torch.cuda.device_count(), flush=True)
if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") and not torch.cuda.is_available():
    sys.exit("No GPU assigned to this Kaggle session.")

# ---- data ---------------------------------------------------------------------------
arm_rows = [r for c in M["arms"].values() for v in c.values() for d in v for r in d]
test_rows, warm_rows = M["test"], M["warm"][: a.n_warm]
if a.smoke:   # local slice rows only
    test_rows, warm_rows, arm_rows = test_rows[:3], M["probe"][:4], []
recs = read_rows(test_rows + M["probe"] + warm_rows + arm_rows if not a.smoke else test_rows + warm_rows,
                 local=str(out / "selected.parquet") if (out / "selected.parquet").exists() else None)
save_rows(recs, str(out / "selected.parquet"))
print(f"data: {len(recs)} rows, {fmt_time(T0)}", flush=True)

tok = AutoTokenizer.from_pretrained(a.model)
tools = json.load(open(hf_hub_download(DS, "tools.json", repo_type="dataset")))
test_w, test_p = eval_set(tok, [recs[r]["trajectory"] for r in test_rows], tools, a.budget,
                          a.test_windows, a.test_points)
rng = random.Random(0)
warm_w = []
for r in warm_rows:
    ids, mask, pre, tm = encode_trajectory(tok, recs[r]["trajectory"], tools, tool_mask=True)
    ws = make_windows(ids, mask, pre, a.budget, tool_mask=tm)
    if ws:
        warm_w.append(rng.choice(ws))
print(f"test windows {len(test_w)}, decision points {len(test_p)}, warm-up windows {len(warm_w)}; "
      f"{fmt_time(T0)}", flush=True)

# ---- base student -----------------------------------------------------------------------
st = Student(a.model)
t = time.time()
ev = st.evaluate(test_w)
ev_sec = time.time() - t
t = time.time()
na = st.next_action(tok, test_p)
result("base", **ev, **na, eval_sec=round(ev_sec), next_action_sec=round(time.time() - t))

# ---- warm-up --------------------------------------------------------------------------
curve_w = test_w[:24]


def curve(step, train_loss):
    e = st.evaluate(curve_w)
    result("curve", step=step, train_loss=round(train_loss, 4), test_loss=round(e["loss"], 4),
           test_action_loss=round(e["action_loss"], 4))


t = time.time()
st.train(warm_w, lr=a.lr, seed=0, log_every=a.curve_every, callback=curve)
train_sec = time.time() - t
st.save(str(out / "warm_adapter"))
ev = st.evaluate(test_w)
na = st.next_action(tok, test_p)
result("warm", **ev, **na, train_windows=len(warm_w), train_sec=round(train_sec),
       sec_per_window=round(train_sec / max(len(warm_w), 1), 2),
       peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None)
print("done", fmt_time(T0))
