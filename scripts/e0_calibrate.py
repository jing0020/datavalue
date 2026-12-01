"""E0 calibration: what fits on the available hardware, how fast, how noisy.

Self-contained so it can run as a Kaggle / Colab script:
  1. timing + peak memory for one training step at each window budget
  2. seed noise: the same small fine-tune repeated with different seeds,
     evaluated on held-out windows (repo-disjoint)
Writes e0_report.json. Nothing downstream should be sized before this has run
on the target hardware.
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
p.add_argument("--budgets", type=int, nargs="+", default=[12288, 16384, 24576, 32768])
p.add_argument("--n-traj", type=int, default=64, help="trajectories to download and encode")
p.add_argument("--train-windows", type=int, default=64)
p.add_argument("--test-windows", type=int, default=32)
p.add_argument("--noise-budget", type=int, default=16384, help="window budget for the seed-noise runs")
p.add_argument("--seeds", type=int, default=5)
p.add_argument("--lora-r", type=int, default=16)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--out", default="e0_report.json")
p.add_argument("--raw", default="", help="local parquet slice; downloaded if empty")
p.add_argument("--skip-noise", action="store_true")
p.add_argument("--max-prefix", type=int, default=None,
               help="smoke tests only: truncate the fixed prefix (breaks the reference format)")
a = p.parse_args()

# Kaggle images ship an old torchao that current peft refuses to import alongside.
subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
try:
    import peft  # noqa: F401
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "peft"])

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch loads
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.utils.checkpoint  # noqa: E402
from huggingface_hub import HfFileSystem, hf_hub_download  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dv.windows import encode_trajectory, make_windows  # noqa: E402

DS = "nebius/SWE-rebench-openhands-trajectories"
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
gpu = torch.cuda.get_device_name(0) if dev == "cuda" else dev
# bf16 is native from Ampere on (capability 8+). Older cards such as the T4 only
# emulate it, so there: fp32 weights, fp16 autocast and a gradient scaler.
native_bf16 = dev == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
dtype = torch.bfloat16 if native_bf16 else torch.float32          # weight dtype
amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
amp = dev == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=amp and not native_bf16)
report = {"model": a.model, "device": gpu, "n_gpus": torch.cuda.device_count() if dev == "cuda" else 0,
          "weights": str(dtype), "autocast": str(amp_dtype) if amp else None, "timing": [], "noise": None}
print("device:", gpu, "x", report["n_gpus"], "weights", dtype, "autocast", report["autocast"], flush=True)
if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") and dev != "cuda":
    sys.exit("No GPU was assigned to this Kaggle session. GPU and internet access both require a "
             "phone-verified account (Kaggle Settings > Phone Verification).")

# ---- data -------------------------------------------------------------------
if a.raw:
    pf = pq.ParquetFile(a.raw)
else:
    pf = pq.ParquetFile(HfFileSystem().open(f"datasets/{DS}/trajectories.parquet", "rb",
                                            block_size=8 * 2**20))
rows = next(pf.iter_batches(batch_size=a.n_traj * 3,
                            columns=["repo", "trajectory", "resolved"])).to_pylist()
rows = [r for r in rows if r["resolved"] == 1][: a.n_traj]
tools = json.load(open(hf_hub_download(DS, "tools.json", repo_type="dataset")))
tok = AutoTokenizer.from_pretrained(a.model)
t0 = time.time()
enc = [(r["repo"], *encode_trajectory(tok, r["trajectory"], tools)) for r in rows]
lens = [len(e[1]) for e in enc]
report["data"] = {"trajectories": len(enc), "median_tokens": int(np.median(lens)),
                  "max_tokens": int(max(lens)), "median_prefix": int(np.median([e[3] for e in enc])),
                  "loss_token_share": float(np.mean([np.mean(e[2]) for e in enc])),
                  "encode_sec": round(time.time() - t0, 1)}
print(report["data"], flush=True)

# ---- model ------------------------------------------------------------------
import transformers  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402

print("torch", torch.__version__, "transformers", transformers.__version__, flush=True)
if dev == "cuda" and not native_bf16:
    # Pre-Ampere GPUs (T4) have no flash-attention kernel, and the memory-efficient
    # kernel rejects grouped-query attention (fewer key/value heads than query
    # heads, as in Qwen). Expanding the key/value heads first lets it run; without
    # this the library falls back to materialising heads x window x window.
    from transformers.integrations import sdpa_attention
    sdpa_attention.use_gqa_in_sdpa = lambda *args, **kwargs: False
base = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, attn_implementation="sdpa").to(dev)
base.gradient_checkpointing_enable()
base.config.use_cache = False
model = get_peft_model(base, LoraConfig(
    r=a.lora_r, lora_alpha=2 * a.lora_r, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
backbone, lm_head = base.model, base.lm_head      # LoRA layers are injected in place
params = [q for q in model.parameters() if q.requires_grad]
init = {n: q.detach().clone() for n, q in model.named_parameters() if q.requires_grad}


def loss_of(w):
    """Mean cross-entropy over the loss-bearing tokens of one window.

    Two memory rules that decide whether long windows fit at all:
      - logits are computed only at positions that carry loss (about a quarter
        of the window); full logits are window x 152k vocabulary entries
      - attention must use a kernel that does not materialise the
        heads x window x window matrix; the plain-math fallback is disallowed on GPU
    """
    ids = torch.tensor([w[0]], device=dev)
    lab = torch.tensor(w[1][1:], device=dev)
    sel = lab != -100
    with torch.autocast("cuda", dtype=amp_dtype, enabled=amp):
        if dev == "cuda":
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                hidden = backbone(input_ids=ids).last_hidden_state[0, :-1]
        else:
            hidden = backbone(input_ids=ids).last_hidden_state[0, :-1]
    h, y = hidden[sel], lab[sel]
    # Vocabulary projection in chunks, recomputed in backward: only one chunk of
    # (positions x 152k) logits is alive at a time.
    total = 0.0
    for i in range(0, len(y), CE_CHUNK):
        total = total + torch.utils.checkpoint.checkpoint(
            _chunk_ce, h[i:i + CE_CHUNK], y[i:i + CE_CHUNK], use_reentrant=False)
    return total / len(y)


CE_CHUNK = 1024


def _chunk_ce(h, y):
    with torch.autocast("cuda", dtype=amp_dtype, enabled=amp):
        logits = lm_head(h)
    return torch.nn.functional.cross_entropy(logits.float(), y, reduction="sum")


def windows_for(encs, budget):
    out, skipped = [], 0
    for _, ids, mask, pre in encs:
        w = make_windows(ids, mask, pre, budget, a.max_prefix)
        skipped += not w
        out += w
    if skipped:
        print(f"budget {budget}: {skipped}/{len(encs)} trajectories skipped (prefix too long)", flush=True)
    return out


# ---- 1. timing ----------------------------------------------------------------
for B in a.budgets:
    ws = sorted(windows_for(enc[:8], B), key=lambda w: -len(w[0]))[:3]
    row = {"budget": B, "window_tokens": [len(w[0]) for w in ws]}
    try:
        if not ws:
            raise RuntimeError("no window fits this budget")
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        times = []
        model.train()
        for w in ws:
            t = time.time()
            scaler.scale(loss_of(w)).backward()
            model.zero_grad(set_to_none=True)
            if dev == "cuda":
                torch.cuda.synchronize()
            times.append(time.time() - t)
        row.update(ok=True, step_sec=round(float(np.median(times)), 2),
                   peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else None)
    except (torch.OutOfMemoryError, RuntimeError) as e:
        row.update(ok=False, error=str(e)[:200])
        model.zero_grad(set_to_none=True)
        if dev == "cuda":
            torch.cuda.empty_cache()
    report["timing"].append(row)
    print(row, flush=True)
    Path(a.out).write_text(json.dumps(report, indent=1))

# ---- 2. seed noise --------------------------------------------------------------
if not a.skip_noise and any(r["ok"] and r["budget"] == a.noise_budget for r in report["timing"]):
    repos = sorted({e[0] for e in enc})
    random.Random(0).shuffle(repos)
    held = set(repos[: max(1, len(repos) // 4)])
    train_w = windows_for([e for e in enc if e[0] not in held], a.noise_budget)
    test_w = windows_for([e for e in enc if e[0] in held], a.noise_budget)
    random.Random(0).shuffle(train_w)
    random.Random(0).shuffle(test_w)
    train_w, test_w = train_w[: a.train_windows], test_w[: a.test_windows]

    @torch.no_grad()
    def evaluate():
        model.eval()
        return float(np.mean([loss_of(w).item() for w in test_w]))

    base_loss = evaluate()
    finals, t0 = [], time.time()
    for seed in range(a.seeds):
        with torch.no_grad():
            for n, q in model.named_parameters():
                if n in init:
                    q.copy_(init[n])
        opt = torch.optim.AdamW(params, lr=a.lr)
        order = list(train_w)
        random.Random(seed).shuffle(order)
        model.train()
        for i, w in enumerate(order):
            for g in opt.param_groups:
                g["lr"] = a.lr * (1 - i / len(order))
            scaler.scale(loss_of(w)).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        finals.append(evaluate())
        print(f"seed {seed}: {finals[-1]:.4f}", flush=True)
    report["noise"] = {"budget": a.noise_budget, "train_windows": len(train_w),
                       "test_windows": len(test_w), "base_loss": base_loss, "final_losses": finals,
                       "gain": base_loss - float(np.mean(finals)), "seed_sd": float(np.std(finals, ddof=1)),
                       "sec_per_run": round((time.time() - t0) / a.seeds, 1)}
    print(report["noise"], flush=True)

Path(a.out).write_text(json.dumps(report, indent=1))
print("wrote", a.out)
