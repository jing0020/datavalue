"""E3a: score the 33 E2 batches with gradient estimators at the warm checkpoint,
without training. Kaggle job; the measured values come from E2.

For each window: one forward pass, and the gradient (w.r.t. the LoRA parameters)
of the mean loss over all assistant tokens and over action tokens. Each gradient
is count-sketched to d numbers, plainly (g) and Adam-preconditioned
(u = g / (sqrt(v) + eps), LESS). E1 kept no optimizer state, so v is re-estimated
as the mean squared gradient over windows of the warm-up data.

Windows scored, in priority order (a time limit cuts from the end):
  v       --v-windows windows of the E1 warm-up trajectories (one each)
  test    the E2 test windows (the set E2's loss value is measured on)
  probe   up to K windows of each probe trajectory (held-out repos; the
          production stand-in for the test set)
  train   up to K windows of each E2 trajectory, rank-major: every trajectory's
          first sampled window, then every second, ... so K = 1, 2, 4 are each
          complete when reached

Output: "RESULT" lines (per trajectory and per batch, for K = 1, 2, 4; see
`report`) and e3_sketches.npz with every window's sketches, for later jobs.
"""
import argparse
import glob
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
p.add_argument("--manifest", default="data/e2/manifest.json")
p.add_argument("--budget", type=int, default=16384)
p.add_argument("--k", type=int, default=4, help="windows per trajectory")
p.add_argument("--d", type=int, default=8192, help="sketch dimension")
p.add_argument("--v-windows", type=int, default=64)
p.add_argument("--test-windows", type=int, default=96)
p.add_argument("--input", default="/kaggle/input", help="where the E1 output is mounted")
p.add_argument("--out-dir", default="/kaggle/working" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else "out_e3")
p.add_argument("--hours", type=float, default=11.0, help="stop claiming windows that would end after this")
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
from transformers import AutoTokenizer  # noqa: E402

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
VARIANTS = ("g", "ga", "u", "ua")      # gradient all/action tokens; Adam-preconditioned all/action
KS = [k for k in (1, 2, 4) if k <= a.k]


def log(*x):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *x, flush=True)


def result(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}, separators=(",", ":")), flush=True)


# ---- batches and rows ------------------------------------------------------------------------
BATCHES = [{"id": f"{c}|{arm}|{d}", "rows": rows}
           for c in M["arms"] for arm in M["arms"][c] for d, rows in enumerate(M["arms"][c][arm])]
test_rows, probe_rows, v_rows = M["test"], M["probe"], M["warm"][:a.v_windows]
if a.smoke:
    a.budget, a.k, KS = 8192, 2, [1, 2]
    BATCHES = [dict(b, rows=b["rows"][:2]) for b in BATCHES[:2]]
    test_rows, probe_rows, v_rows, a.test_windows = test_rows[:2], probe_rows[:1], v_rows[:2], 2
train_rows = sorted({r for b in BATCHES for r in b["rows"]})

n_gpu = torch.cuda.device_count()
n_workers = a.n_workers or max(1, n_gpu)
adapters = glob.glob(f"{a.input}/**/warm_adapter/adapter_config.json", recursive=True)
if not adapters:
    sys.exit(f"no warm_adapter under {a.input}; attach the E1 kernel output")
adapter = str(Path(adapters[0]).parent)
local = (glob.glob(f"{a.input}/**/selected.parquet", recursive=True) or [None])[0]
recs = read_rows(test_rows + probe_rows + v_rows + train_rows, local=local)
tok = AutoTokenizer.from_pretrained(a.model)
tools = json.load(open(hf_hub_download(DS, "tools.json", repo_type="dataset")))

# Same test windows as E2 (same function, seed and count).
test_w, _ = eval_set(tok, [recs[r]["trajectory"] for r in test_rows], tools, a.budget, a.test_windows, 0)


def sampled_windows(r, k):
    """-> (all windows of trajectory r, up to k of them in a fixed random order)."""
    ids, mask, pre, tm = encode_trajectory(tok, recs[r]["trajectory"], tools, tool_mask=True)
    ws = make_windows(ids, mask, pre, a.budget, tool_mask=tm)
    order = list(range(len(ws)))
    random.Random(r).shuffle(order)
    return ws, [ws[i] for i in order[:k]]


WIN, N_WIN = {}, {}           # (kind, row, rank) -> window; row -> windows in the trajectory
for i, w in enumerate(test_w):
    WIN[("test", i, 0)] = w
for r in v_rows:
    WIN[("v", r, 0)] = sampled_windows(r, 1)[1][0]
for kind, rows in (("probe", probe_rows), ("train", train_rows)):
    for r in rows:
        ws, pick = sampled_windows(r, a.k)
        N_WIN[r] = len(ws)
        for j, w in enumerate(pick):
            WIN[(kind, r, j)] = w
del recs
if a.smoke:   # CPU check of every code path: keep only each window's last tokens
    WIN = {k: tuple(x[-1536:] for x in w) for k, w in WIN.items()}
jobs_v = [key for key in WIN if key[0] == "v"]
jobs = ([key for key in WIN if key[0] == "test"]
        + sorted([key for key in WIN if key[0] == "probe"], key=lambda x: (x[2], x[1]))
        + sorted([key for key in WIN if key[0] == "train"], key=lambda x: (x[2], x[1])))
log(f"adapter {adapter}; data {'mounted' if local else 'downloaded'}; {len(BATCHES)} batches, "
    f"{len(train_rows)} trajectories; windows: {len(jobs_v)} v, {len(jobs)} scored; {n_workers} workers")

# ---- workers ---------------------------------------------------------------------------------
students = [Student(a.model, adapter=adapter, device=f"cuda:{i % n_gpu}" if n_gpu else "cpu")
            for i in range(n_workers)]
D = sum(q.numel() for q in students[0].params)
gen = torch.Generator().manual_seed(0)
SK_IDX = torch.randint(0, a.d, (D,), generator=gen)
SK_SIGN = torch.randint(0, 2, (D,), generator=gen).float() * 2 - 1
SK = [(SK_IDX.to(st.dev), SK_SIGN.to(st.dev)) for st in students]
for st in students:
    st.use_non_reentrant_checkpointing()
V_SUM = [torch.zeros(D, device=st.dev) for st in students]
V = [None] * n_workers
RES = {}                       # key -> dict(loss, action_loss, n, na, norms, sk)
state = {"sec": 12.0, "done": 0, "skipped": 0}


def sketch(i, v):
    idx, sign = SK[i]
    return torch.zeros(a.d, device=v.device).index_add_(0, idx, v * sign).cpu().numpy()


def run(i, queue, phase):
    st = students[i]
    try:
        if n_gpu:
            torch.cuda.set_device(i % n_gpu)
        while True:
            with LOCK:
                if not queue:
                    break
                if (time.time() - T0) / 3600 + state["sec"] / 3600 > a.hours:
                    state["skipped"] += len(queue)
                    queue.clear()
                    break
                key = queue.pop(0)
            t = time.time()
            L, La, n, na, g, ga = st.window_grads(WIN[key])
            if phase == "v":
                V_SUM[i] += g * g
                with LOCK:
                    state["done"] += 1
                continue
            vecs = {"g": g, "ga": ga}
            vecs["u"] = g / (V[i].sqrt() + 1e-8)
            vecs["ua"] = ga / (V[i].sqrt() + 1e-8) if ga is not None else None
            r = {"loss": L, "action_loss": La, "n": n, "na": na,
                 "norm": {k: float(x.norm()) if x is not None else 0.0 for k, x in vecs.items()},
                 "sk": {k: sketch(i, x) if x is not None else None for k, x in vecs.items()}}
            with LOCK:
                RES[key] = r
                state["done"] += 1
                state["sec"] = 0.9 * state["sec"] + 0.1 * (time.time() - t)   # one window on one worker
                if state["done"] % 100 == 0:
                    log(f"{state['done']} windows; {state['sec'] / n_workers:.1f} s per window overall; "
                        f"last {key}")
    except Exception as e:  # keep the other worker going
        import traceback
        traceback.print_exc()
        log(f"worker {i}: failed: {e!r}")


def phase(queue, name):
    threads = [threading.Thread(target=run, args=(i, queue, name)) for i in range(n_workers)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()


phase(list(jobs_v), "v")
v = sum(x.cpu() for x in V_SUM) / max(state["done"], 1)
V = [v.to(st.dev) for st in students]
log(f"v from {state['done']} windows; median sqrt(v) {float(v.sqrt().median()):.2e}")
state["done"] = 0
phase(list(jobs), "score")
log(f"scored {len(RES)} windows, skipped {state['skipped']}")

# ---- save ------------------------------------------------------------------------------------
keys = sorted(RES)
np.savez_compressed(out / "e3_sketches.npz",
                    keys=np.array(["|".join(map(str, k)) for k in keys]),
                    meta=np.array([[RES[k]["loss"], RES[k]["action_loss"], RES[k]["n"], RES[k]["na"]]
                                   + [RES[k]["norm"][x] for x in VARIANTS] for k in keys], np.float32),
                    **{x: np.stack([RES[k]["sk"][x] if RES[k]["sk"][x] is not None else np.zeros(a.d, np.float32)
                                    for k in keys]).astype(np.float16) for x in VARIANTS},
                    n_windows=np.array([[r, n] for r, n in N_WIN.items()]))


# ---- scores ----------------------------------------------------------------------------------
def unit(x):
    n = np.linalg.norm(x)
    return x / n if n > 0 else x


def target(kind, x):
    """Token-weighted mean gradient (sketch) over the target windows, matching
    how the test loss averages over tokens. The Adam variants are scored
    against the plain gradient of the target, as in LESS."""
    base = {"u": "g", "ua": "ga"}.get(x, x)
    wkey = "na" if base == "ga" else "n"
    ks = [k for k in RES if k[0] == kind and RES[k]["sk"][base] is not None]
    if not ks:
        return None
    w = np.array([RES[k][wkey] for k in ks], float)
    return (np.stack([RES[k]["sk"][base] for k in ks]) * w[:, None]).sum(0) / w.sum()


TARGETS = {(t, x): target(t, x) for t in ("test", "probe") for x in VARIANTS}
result("targets", windows={t: sum(1 for k in RES if k[0] == t) for t in ("test", "probe")},
       norm={f"{t}_{x}": round(float(np.linalg.norm(T)), 6) for (t, x), T in TARGETS.items() if T is not None})


def traj_vec(r, K, x):
    """Mean sketch over the trajectory's first K sampled windows (one training
    step per window), or None if none of them were scored."""
    vs = [RES[("train", r, j)]["sk"][x] for j in range(K)
          if ("train", r, j) in RES and RES[("train", r, j)]["sk"][x] is not None]
    return np.mean(vs, 0) if vs else None


def complete(K):
    return all(("train", r, j) in RES for r in train_rows for j in range(min(K, a.k)) if j < N_WIN[r])


for K in KS:
    if not complete(K):
        log(f"K={K} incomplete; not reported")
        continue
    TV = {(r, x): traj_vec(r, K, x) for r in train_rows for x in VARIANTS}
    pool = {x: np.mean([unit(TV[(r, x)]) for r in train_rows if TV[(r, x)] is not None], 0) for x in VARIANTS}
    for r in train_rows:
        ws = [RES[("train", r, j)] for j in range(K) if ("train", r, j) in RES]
        f = {}
        for x in VARIANTS:
            gv = TV[(r, x)]
            if gv is None:
                continue
            f[x] = [round(float(z), 6) for z in
                    [gv @ TARGETS[("test", x)], unit(gv) @ unit(TARGETS[("test", x)]),
                     gv @ TARGETS[("probe", x)], unit(gv) @ unit(TARGETS[("probe", x)]),
                     np.linalg.norm(gv), unit(gv) @ unit(pool[x])]]
        la = [w["action_loss"] for w in ws if w["na"]]
        result("traj", K=K, row=r, nw=N_WIN[r], scored=len(ws),
               loss=round(float(np.mean([w["loss"] for w in ws])), 5),
               action_loss=round(float(np.mean(la)), 5) if la else None, f=f)
    for b in BATCHES:
        f = {}
        for x in VARIANTS:
            vs = [(N_WIN[r], TV[(r, x)]) for r in b["rows"] if TV[(r, x)] is not None]
            S = sum(n * gv for n, gv in vs)                          # all training steps, first order
            S_unit = sum(n * unit(gv) for n, gv in vs)               # same, steps normalised (clipping/Adam)
            spread = sum(n * np.linalg.norm(gv) for n, gv in vs)
            f[x] = [round(float(z), 6) for z in
                    [S @ TARGETS[("test", x)], unit(S) @ unit(TARGETS[("test", x)]),
                     S @ TARGETS[("probe", x)], unit(S) @ unit(TARGETS[("probe", x)]),
                     S_unit @ unit(TARGETS[("test", x)]), S_unit @ unit(TARGETS[("probe", x)]),
                     np.linalg.norm(S) / spread if spread else 0.0]]
        result("batch", K=K, id=b["id"], trajectories=len(b["rows"]),
               windows=sum(N_WIN[r] for r in b["rows"]), f=f)
log(f"done, {(time.time() - T0) / 3600:.2f} h")
