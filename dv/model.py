"""Model loading, tokenisation with action-only loss masks, LoRA, train/eval loops."""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import Sample

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_samples(path: str | Path) -> list[Sample]:
    return [Sample(**json.loads(l)) for l in Path(path).read_text().splitlines() if l.strip()]


def load_base(name: str = DEFAULT_MODEL, device: str | None = None):
    device = device or pick_device()
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(device)
    return model, tok, device


def add_lora(model, r: int = 8, seed: int = 0):
    torch.manual_seed(seed)
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    return get_peft_model(model, cfg)


def lora_params(model) -> list[torch.nn.Parameter]:
    return [p for n, p in model.named_parameters() if "lora_" in n]


def reset_lora(model, init_state: dict):
    model.load_state_dict(init_state, strict=False)


def lora_state(model) -> dict:
    return {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}


def encode(tok, s: Sample, max_len: int = 256, max_tgt: int = 96, prefix: str = ""):
    """ids + labels (-100 on context). Context is left-truncated to keep recency."""
    tgt = tok(s.target, add_special_tokens=False)["input_ids"][:max_tgt] + [tok.eos_token_id]
    ctx = tok(s.context, add_special_tokens=False)["input_ids"]
    room = max_len - len(tgt)
    pre = tok(prefix, add_special_tokens=False)["input_ids"] if prefix else []
    ctx = pre + ctx[-room:] if pre else ctx[-room:]
    ids = ctx + tgt
    labels = [-100] * len(ctx) + tgt
    return ids, labels


def collate(tok, encs, device):
    L = max(len(i) for i, _ in encs)
    ids = torch.full((len(encs), L), tok.pad_token_id)
    lab = torch.full((len(encs), L), -100)
    att = torch.zeros((len(encs), L), dtype=torch.long)
    for j, (i, l) in enumerate(encs):          # left-pad so targets align at the end
        ids[j, L - len(i):] = torch.tensor(i)
        lab[j, L - len(l):] = torch.tensor(l)
        att[j, L - len(i):] = 1
    return ids.to(device), att.to(device), lab.to(device)


def per_sample_loss(model, ids, att, lab) -> torch.Tensor:
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1]
    tgt = lab[:, 1:]
    ce = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                                           ignore_index=-100, reduction="none").view(tgt.shape)
    n = (tgt != -100).sum(1).clamp(min=1)
    return ce.sum(1) / n


@torch.no_grad()
def eval_losses(model, tok, samples, device, bs: int = 8, max_len: int = 256, prefixes=None):
    model.eval()
    out = []
    for i in range(0, len(samples), bs):
        chunk = samples[i:i + bs]
        pf = prefixes[i:i + bs] if prefixes else [""] * len(chunk)
        encs = [encode(tok, s, max_len, prefix=p) for s, p in zip(chunk, pf)]
        out += per_sample_loss(model, *collate(tok, encs, device)).tolist()
    return out


def finetune(model, tok, samples, device, lr: float = 5e-4, bs: int = 4, epochs: int = 1,
             seed: int = 0, max_len: int = 256):
    """Short LoRA fine-tune. Deterministic given (samples, seed)."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model.train()
    params = lora_params(model)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    order = list(samples)
    total = epochs * ((len(order) + bs - 1) // bs)
    step = 0
    for _ in range(epochs):
        rng.shuffle(order)
        for i in range(0, len(order), bs):
            for g in opt.param_groups:                      # linear decay
                g["lr"] = lr * (1 - step / total)
            encs = [encode(tok, s, max_len) for s in order[i:i + bs]]
            loss = per_sample_loss(model, *collate(tok, encs, device)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
    model.eval()
