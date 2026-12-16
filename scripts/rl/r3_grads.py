"""Phase 3 prep: per-task policy gradients at the warm-2 target, for gradient-alignment
selection (GradAlign / LearnAlign style; docs/rl/next_steps.md).

For each task, from its 8 saved rollouts (data/rl/r2_pool/rollouts_*.jsonl.gz):
advantages as TRL computes them (r - group mean) / (group sample std + 1e-4), and
the gradient of TRL's token-normalised GRPO loss on that task alone,
    L = - sum_i A_i * sum_t log pi(o_i,t) / (number of completion tokens),
with respect to a fresh LoRA adapter (r = 16) on the warm-2 weights. At LoRA's
start B = 0, so only B has a gradient: s * dL/dW * A^T, a fixed random projection
of the full weight gradient. Each gradient is count-sketched to d numbers.
Tasks: every mixed task of the pool (the selection candidates) and a probe set
of random pool tasks (the alignment target; excluded from selection).
Output: <out>/grads.npz (ids, probe flag, sketches, norms, token counts).
"""
import argparse
import glob
import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dv.jobs import result as _result  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--input", default="/kaggle/input", help="where warm2_s0/ is mounted")
p.add_argument("--probe", type=int, default=300)
p.add_argument("--d", type=int, default=8192)
p.add_argument("--limit", type=int, default=0)
p.add_argument("--data", default=None)
p.add_argument("--out-dir", default="/kaggle/working" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else "out_r3grads")
a = p.parse_args()
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def result(kind, **kw):
    _result(kind, T0, **kw)


subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from dv.codeenv import load_tasks, prompt_messages  # noqa: E402
from dv.rl import load_model  # noqa: E402

models = glob.glob(f"{a.input}/**/warm2_s0/config.json", recursive=True)
if not models:
    sys.exit(f"no warm2_s0 model under {a.input}")
pool = json.loads((ROOT / "data/rl/r2_pool.json").read_text())["tasks"]
R = {}
# rollouts: the r2-pool job's output when mounted on Kaggle, else the repository copy
roll = sorted(glob.glob(f"{a.input}/**/rollouts_part*.jsonl.gz", recursive=True)) or \
    sorted(str(f) for f in (ROOT / "data/rl/r2_pool").glob("rollouts_part*.jsonl.gz"))
for f in roll:
    for line in gzip.open(f, "rt"):
        x = json.loads(line)
        R[x["id"]] = x
ids = sorted(set(pool) & set(R))
rng = np.random.default_rng(3)
probe = set(rng.permutation(ids)[:a.probe].tolist())
mixed = [i for i in ids if 0 < np.mean(R[i]["rewards"]) < 1 and i not in probe]
todo = sorted(probe) + mixed
if a.limit:
    todo = todo[:a.limit]
by_id = {t["id"]: t for t in load_tasks(a.data)}
dev = "cuda" if torch.cuda.is_available() else "cpu"
model, tok = load_model(str(Path(models[0]).parent), dev)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                                         "up_proj", "down_proj"]))
model.eval()
params = [q for n, q in model.named_parameters() if q.requires_grad and "lora_B" in n]
for n, q in model.named_parameters():          # lora_A gets no gradient at B = 0; skip it
    if "lora_A" in n:
        q.requires_grad_(False)
D = sum(q.numel() for q in params)
g = torch.Generator().manual_seed(0)
idx = torch.randint(0, a.d, (D,), generator=g).to(dev)
sign = (torch.randint(0, 2, (D,), generator=g).float() * 2 - 1).to(dev)
eos = tok.convert_tokens_to_ids("<|im_end|>")
amp = dict(device_type="cuda", dtype=next(model.parameters()).dtype) if dev == "cuda" else None
result("plan", tasks=len(todo), probe=len(probe & set(todo)), mixed=len([i for i in todo if i not in probe]),
       lora_B_params=D, d=a.d)
S, norms, ntok, done = [], [], [], []
t0 = time.time()
for n_done, i in enumerate(todo):
    r = np.array(R[i]["rewards"], float)
    std = r.std(ddof=1) if len(r) > 1 else 0.0
    A = (r - r.mean()) / (std + 1e-4)
    if np.allclose(A, 0):                      # probe tasks may have no signal: zero gradient
        S.append(np.zeros(a.d, np.float32))
        norms.append(0.0)
        ntok.append(0)
        done.append(i)
        continue
    pr = tok.encode(tok.apply_chat_template(prompt_messages(by_id[i]), add_generation_prompt=True, tokenize=False),
                    add_special_tokens=False)
    comps = [tok.encode(c, add_special_tokens=False)[:512] + [eos] for c in R[i]["completions"]]
    total = sum(len(c) for c in comps)
    for q in params:
        q.grad = None
    for c, adv in zip(comps, A):
        if adv == 0:
            continue
        x = torch.tensor([pr + c], device=dev)
        ctx = torch.autocast(**amp) if amp else torch.autocast("cpu", enabled=False)
        with ctx:
            logits = model(input_ids=x).logits[0, len(pr) - 1:-1].float()
        ce = torch.nn.functional.cross_entropy(logits, x[0, len(pr):], reduction="sum")
        (float(adv) * ce / total).backward()     # = -A * sum log pi / total, accumulated over completions
    v = torch.cat([q.grad.reshape(-1).float() for q in params])
    S.append(torch.zeros(a.d, device=dev).index_add_(0, idx, v * sign).cpu().numpy())
    norms.append(float(v.norm()))
    ntok.append(total)
    done.append(i)
    if (n_done + 1) % 100 == 0:
        result("progress", done=n_done + 1, sec=round(time.time() - t0))
np.savez_compressed(out / "grads.npz", ids=np.array(done), probe=np.array([i in probe for i in done]),
                    sketch=np.stack(S).astype(np.float16), norm=np.array(norms, np.float32),
                    tokens=np.array(ntok, np.int32))
result("done", tasks=len(done), sec=round(time.time() - t0))
print(f"done, {(time.time() - T0) / 3600:.2f} h", flush=True)
