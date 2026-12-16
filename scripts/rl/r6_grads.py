"""Phase 6a: per-task policy gradients for a properly built gradient-alignment test
(docs/rl/next_steps.md, Phase 6; why: docs/rl/diagnostics.md).

Differences from R3 (scripts/rl/r3_grads.py):
  - a warmed LoRA, as in LESS: `--warm-steps` Adam steps of the GRPO loss on saved
    rollouts of `--warm-tasks` mixed pool tasks (8 tasks per step, the training LoRA
    config and lr), with gradients taken at the checkpoints `--ckpts`;
  - the full LoRA gradient (A and B), count-sketched to `--d` numbers, plus its exact size;
  - for selection candidates also the Adam-preconditioned direction, both as in LESS
    (with momentum: m'/(sqrt(v')+eps), bias-corrected) and without momentum g/(sqrt(v')+eps),
    where v' includes the task's own g^2 (keeps the ratio bounded);
  - two alignment targets: a production probe (`--probe` mixed pool tasks, excluded
    from selection) and an oracle, the held-out evaluation tasks, whose 8 warm-2
    rollouts this job samples itself (vLLM, on the second GPU while the first warms up).
Loss per task, as TRL computes it (loss_type dapo, scale_rewards group):
    L = - sum_i A_i * sum_t log pi(o_i,t) / (number of completion tokens),
    A_i = (r_i - mean r) / (std r + 1e-4).
Output: <out>/grads.npz and heldout_rollouts.jsonl.gz.

  Kaggle: mount the R1c output (warm2_s0/) and the r2-pool output (rollouts).
  Smoke (CPU): python scripts/rl/r6_grads.py --smoke --model Qwen/Qwen2.5-Coder-0.5B-Instruct
"""
import argparse
import glob
import gzip
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dv.jobs import result as _result  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--input", default="/kaggle/input", help="where warm2_s0/ and the r2-pool output are mounted")
p.add_argument("--model", default=None, help="model directory or name (default: warm2_s0 under --input)")
p.add_argument("--probe", type=int, default=300, help="mixed pool tasks used as the production target")
p.add_argument("--warm-tasks", type=int, default=192)
p.add_argument("--warm-steps", type=int, default=24)
p.add_argument("--ckpts", type=int, nargs="+", default=[8, 16, 24])
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--d", type=int, default=16384)
p.add_argument("--k", type=int, default=8)
p.add_argument("--max-new", type=int, default=512)
p.add_argument("--limit", type=int, default=0, help="at most this many candidates (testing)")
p.add_argument("--data", default=None, help="local KodCode parquet; downloaded if absent")
p.add_argument("--out-dir", default="/kaggle/working" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else "out_r6grads")
p.add_argument("--smoke", action="store_true", help="tiny CPU run")
p.add_argument("--gen-heldout", default=None, help=argparse.SUPPRESS)
a = p.parse_args()
if a.smoke:
    a.probe, a.warm_tasks, a.warm_steps, a.ckpts, a.d, a.limit, a.k, a.max_new = 4, 4, 2, [1, 2], 256, 4, 4, 64
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def result(kind, **kw):
    _result(kind, T0, **kw)


if not a.smoke:
    subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])  # Kaggle's is too old

import numpy as np  # noqa: E402
from dv.codeenv import load_tasks, prompt_messages  # noqa: E402

if a.model:
    model_dir = a.model
else:
    models = glob.glob(f"{a.input}/**/warm2_s0/config.json", recursive=True)
    if not models:
        sys.exit(f"no warm2_s0 model under {a.input}")
    model_dir = str(Path(models[0]).parent)
split = json.loads((ROOT / "data/rl/r0_split.json").read_text())
held_ids = split["heldout"]

# ---- held-out rollouts (subprocess: own GPU, own vLLM engine) -------------------------------
if a.gen_heldout:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from dv.rl import score
    by_id = {t["id"]: t for t in load_tasks(a.data)}
    tasks = [by_id[i] for i in held_ids][: (12 if a.smoke else None)]
    if a.smoke:
        from dv.rl import load_model as _lm, sample as _hf_sample
        m, tk = _lm(model_dir, "cpu")
        texts, lens = _hf_sample(m, tk, tasks, a.k, max_new=a.max_new)
    else:
        from transformers import AutoTokenizer
        from dv.rlfast import make_llm, sample
        tk = AutoTokenizer.from_pretrained(model_dir)
        texts, lens = sample(make_llm(model_dir), tk, tasks, a.k, max_new=a.max_new, seed=6)
    rew = score(tasks, texts)
    with gzip.open(a.gen_heldout, "wt") as fo:
        for t, cs, rs, ls in zip(tasks, texts, rew, lens):
            fo.write(json.dumps({"id": t["id"], "completions": cs, "rewards": rs, "tokens": ls}) + "\n")
    result("heldout_rollouts", tasks=len(tasks), mean_p=float(np.mean([np.mean(r) for r in rew])),
           mixed=int(sum(0 < np.mean(r) < 1 for r in rew)))
    sys.exit(0)

import torch  # noqa: E402

n_gpu = torch.cuda.device_count()
held_file = out / "heldout_rollouts.jsonl.gz"
env = dict(os.environ, CUDA_VISIBLE_DEVICES="1" if n_gpu > 1 else ("0" if n_gpu else ""), MASTER_PORT="29617")
gen = subprocess.Popen([sys.executable, "-u", __file__, "--gen-heldout", str(held_file)] + sys.argv[1:], env=env)
if n_gpu == 1:          # one GPU: let generation finish before loading the training model
    gen.wait()

from peft import LoraConfig, get_peft_model  # noqa: E402
from dv.rl import load_model  # noqa: E402

pool = json.loads((ROOT / "data/rl/r2_pool.json").read_text())["tasks"]
R = {}
roll = sorted(glob.glob(f"{a.input}/**/rollouts_part*.jsonl.gz", recursive=True)) or \
    sorted(str(f) for f in (ROOT / "data/rl/r2_pool").glob("rollouts_part*.jsonl.gz"))
for f in roll:
    for line in gzip.open(f, "rt"):
        x = json.loads(line)
        R[x["id"]] = x
mixed = sorted(i for i in set(pool) & set(R) if 0 < np.mean(R[i]["rewards"]) < 1)
rng = random.Random(6)
probe = sorted(rng.sample(mixed, a.probe))
cand = sorted(set(mixed) - set(probe))
warm = rng.sample(cand, a.warm_tasks)          # warm-up tasks may also be candidates (as in LESS)
if a.limit:
    cand = cand[:a.limit]
by_id = {t["id"]: t for t in load_tasks(a.data)}
dev = "cuda" if n_gpu else "cpu"
model, tok = load_model(model_dir, dev)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                                         "up_proj", "down_proj"]))
model.eval()                                   # no dropout; gradients still flow
params = [q for _, q in model.named_parameters() if q.requires_grad]
for q in params:
    q.data = q.data.float()                    # LoRA weights and their gradients in fp32
D = sum(q.numel() for q in params)
g = torch.Generator().manual_seed(0)
idx = torch.randint(0, a.d, (D,), generator=g).to(dev)
sign = (torch.randint(0, 2, (D,), generator=g).float() * 2 - 1).to(dev)
eos = tok.convert_tokens_to_ids("<|im_end|>")
amp = dict(device_type="cuda", dtype=next(model.base_model.parameters()).dtype) if dev == "cuda" else None
result("plan", model=model_dir, mixed=len(mixed), probe=len(probe), candidates=len(cand), warm=len(warm),
       lora_params=D, d=a.d, ckpts=a.ckpts, gpus=n_gpu)


def task_loss_backward(x):
    """Accumulate the task's GRPO-loss gradient into .grad; return completion tokens (0 = no signal)."""
    r = np.array(x["rewards"], float)
    A = (r - r.mean()) / ((r.std(ddof=1) if len(r) > 1 else 0.0) + 1e-4)
    if np.allclose(A, 0):
        return 0
    pr = tok.encode(tok.apply_chat_template(prompt_messages(by_id[x["id"]]), add_generation_prompt=True,
                                            tokenize=False), add_special_tokens=False)
    comps = [tok.encode(c, add_special_tokens=False)[:a.max_new] + [eos] for c in x["completions"]]
    total = sum(len(c) for c in comps)
    for c, adv in zip(comps, A):
        if adv == 0:
            continue
        ids = torch.tensor([pr + c], device=dev)
        ctx = torch.autocast(**amp) if amp else torch.autocast("cpu", enabled=False)
        with ctx:
            logits = model(input_ids=ids).logits[0, len(pr) - 1:-1].float()
        ce = torch.nn.functional.cross_entropy(logits, ids[0, len(pr):], reduction="sum")
        (float(adv) * ce / total).backward()
    return total


def flat_grad():
    return torch.cat([(q.grad if q.grad is not None else torch.zeros_like(q)).reshape(-1) for q in params])


def sketch(v):
    """Count sketch, scaled to unit length (only directions are compared; exact sizes are kept apart)."""
    s = torch.zeros(a.d, device=dev).index_add_(0, idx, v.float() * sign)
    return (s / s.norm().clamp_min(1e-30)).cpu().numpy().astype(np.float16)


# ---- warm-up: Adam on the GRPO loss of saved rollouts, checkpoints kept in memory -------------
opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
ckpt = {}
per_step = max(1, len(warm) // a.warm_steps)
for step in range(1, a.warm_steps + 1):
    opt.zero_grad(set_to_none=True)
    for i in warm[(step - 1) * per_step: step * per_step]:
        task_loss_backward(R[i])
    for q in params:                            # average over the step's tasks, as a batch would
        if q.grad is not None:
            q.grad /= per_step
    opt.step()
    if step in a.ckpts:
        st = [opt.state[q] for q in params]
        ckpt[step] = {"w": [q.detach().clone() for q in params],
                      "m": torch.cat([s["exp_avg"].reshape(-1) for s in st]).clone(),
                      "v": torch.cat([s["exp_avg_sq"].reshape(-1) for s in st]).clone(),
                      "t": int(st[0]["step"])}
        result("warm_ckpt", step=step, sec=round(time.time() - T0))
del opt

# ---- held-out rollouts must be ready before their gradients ---------------------------------
gen.wait()
H = {}
if held_file.exists():
    for line in gzip.open(held_file, "rt"):
        x = json.loads(line)
        H[x["id"]] = x
held_mixed = sorted(i for i, x in H.items() if 0 < np.mean(x["rewards"]) < 1)
result("targets", probe=len(probe), heldout_mixed=len(held_mixed))

groups = [("cand", cand, R), ("probe", probe, R), ("heldout", held_mixed, H)]
out_arrays = {}
b1, b2, eps = 0.9, 0.999, 1e-8
for s, c in ckpt.items():
    with torch.no_grad():
        for q, w in zip(params, c["w"]):
            q.copy_(w)
    t = c["t"] + 1
    for name, ids, src in groups:
        raw, norms, toks, less, pre = [], [], [], [], []
        t0 = time.time()
        for n, i in enumerate(ids):
            for q in params:
                q.grad = None
            ntok = task_loss_backward(src[i])
            v = flat_grad()
            raw.append(sketch(v))
            norms.append(float(v.norm()))
            toks.append(ntok)
            if name == "cand":
                m2 = b1 * c["m"] + (1 - b1) * v
                v2 = b2 * c["v"] + (1 - b2) * v * v
                less.append(sketch((m2 / (1 - b1 ** t)) / ((v2 / (1 - b2 ** t)).sqrt() + eps)))
                pre.append(sketch(v / ((v2 / (1 - b2 ** t)).sqrt() + eps)))     # no momentum
            if (n + 1) % 200 == 0:
                result("progress", ckpt=s, group=name, done=n + 1, sec=round(time.time() - t0))
        out_arrays[f"{name}_raw_{s}"] = np.stack(raw) if raw else np.zeros((0, a.d), np.float16)
        out_arrays[f"{name}_norm_{s}"] = np.array(norms, np.float32)
        out_arrays[f"{name}_tokens"] = np.array(toks, np.int32)
        if name == "cand":
            out_arrays[f"cand_less_{s}"] = np.stack(less) if less else np.zeros((0, a.d), np.float16)
            out_arrays[f"cand_pre_{s}"] = np.stack(pre) if pre else np.zeros((0, a.d), np.float16)
        result("group_done", ckpt=s, group=name, tasks=len(ids), sec=round(time.time() - t0))
np.savez_compressed(out / "grads.npz", cand_ids=np.array(cand), probe_ids=np.array(probe),
                    heldout_ids=np.array(held_mixed), ckpts=np.array(list(ckpt)), **out_arrays)
result("done", sec=round(time.time() - T0))
print(f"done, {(time.time() - T0) / 3600:.2f} h", flush=True)
