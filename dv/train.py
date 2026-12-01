"""Shared GPU code for the warm-up (E1) and contested-rule (E2) jobs: load the
student with LoRA, train on windows, and measure the three outcome metrics.

  loss         mean cross-entropy on all assistant tokens of the test windows
  action_loss  the same, restricted to tool calls that act on the environment
               (not the `think` tool): which command, which file, which edit
  next-action  at held-out decision points, does the student's own greedy next
               tool call match the reference (same tool; same tool and target)

The caller must set PYTORCH_CUDA_ALLOC_CONF before importing torch (see
`prepare_runtime`), and import this module after that.
"""
from __future__ import annotations

import json
import random
import re
import time

import numpy as np
import torch
import torch.utils.checkpoint
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM

from dv.windows import NARRATION_TOOLS, encode_trajectory, make_windows, to_messages

CE_CHUNK = 1024
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class Student:
    def __init__(self, model_name: str, lora_r: int = 16, adapter: str | None = None,
                 device: str | None = None):
        self.dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        cuda = self.dev.startswith("cuda")
        if cuda:
            torch.cuda.set_device(torch.device(self.dev))   # per thread
            # Never fall back to plain-math attention (heads x window x window).
            # Set globally rather than with a context manager: the flags are
            # process-wide, and two threads entering and leaving a context race.
            torch.backends.cuda.enable_math_sdp(False)
        # bf16 is native from Ampere on. On a T4: fp32 weights, fp16 autocast, grad scaler.
        self.native_bf16 = cuda and torch.cuda.get_device_capability(torch.device(self.dev))[0] >= 8
        dtype = torch.bfloat16 if self.native_bf16 else torch.float32
        self.amp_dtype = torch.bfloat16 if self.native_bf16 else torch.float16
        self.amp = cuda
        if cuda and not self.native_bf16:
            # The T4's memory-efficient attention kernel rejects grouped-query
            # attention; expand key/value heads so it can run instead of the
            # plain-math fallback that materialises heads x window x window.
            from transformers.integrations import sdpa_attention
            sdpa_attention.use_gqa_in_sdpa = lambda *args, **kwargs: False
        base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype,
                                                    attn_implementation="sdpa").to(self.dev)
        base.gradient_checkpointing_enable()
        base.config.use_cache = False
        if adapter:
            self.model = PeftModel.from_pretrained(base, adapter, is_trainable=True)
        else:
            self.model = get_peft_model(base, LoraConfig(
                r=lora_r, lora_alpha=2 * lora_r, task_type="CAUSAL_LM", target_modules=LORA_TARGETS))
        self.base = base
        self.backbone, self.lm_head = base.model, base.lm_head
        self.params = [q for q in self.model.parameters() if q.requires_grad]
        self.snapshot()

    # ---- state -------------------------------------------------------------
    def snapshot(self):
        """Remember the current adapter weights; `restore` returns to them."""
        self._saved = {n: q.detach().to("cpu", copy=True)
                       for n, q in self.model.named_parameters() if q.requires_grad}

    @torch.no_grad()
    def restore(self):
        for n, q in self.model.named_parameters():
            if n in self._saved:
                q.copy_(self._saved[n].to(q.device))

    def save(self, path: str):
        self.model.save_pretrained(path)

    # ---- forward -------------------------------------------------------------
    def _hidden(self, ids):
        x = torch.tensor([ids], device=self.dev)
        with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp):
            return self.backbone(input_ids=x).last_hidden_state[0, :-1]

    def _chunk_ce(self, h, y):
        with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp):
            logits = self.lm_head(h)
        return torch.nn.functional.cross_entropy(logits.float(), y, reduction="none")

    def train_loss(self, w):
        """Mean CE over the window's loss tokens. Logits only at loss positions,
        in chunks recomputed during backward, so long windows fit in 16 GB."""
        lab = torch.tensor(w[1][1:], device=self.dev)
        sel = lab != -100
        h, y = self._hidden(w[0])[sel], lab[sel]
        total = 0.0
        for i in range(0, len(y), CE_CHUNK):
            total = total + torch.utils.checkpoint.checkpoint(
                lambda a, b: self._chunk_ce(a, b).sum(), h[i:i + CE_CHUNK], y[i:i + CE_CHUNK],
                use_reentrant=False)
        return total / len(y)

    def window_grads(self, w, scale: float = 1024.0):
        """Gradients of a window's mean loss w.r.t. the LoRA parameters, for all
        loss tokens and for action tokens, from one forward pass.
        -> (loss, action_loss, n_tokens, n_action, flat grad_all, flat grad_action or None).
        A fixed loss scale keeps fp16 gradients from underflowing; on overflow the
        window is redone without scaling. Needs non-reentrant checkpointing
        (`use_non_reentrant_checkpointing`) so the graph can be walked twice.
        Runs in train mode, where the backbone checkpoints its layers (the student
        has no dropout, so this is deterministic)."""
        self.model.train()
        lab = torch.tensor(w[1][1:], device=self.dev)
        act = torch.tensor(w[2][1:], device=self.dev)
        sel = lab != -100
        h, y, a = self._hidden(w[0])[sel], lab[sel], act[sel]
        ce = torch.cat([torch.utils.checkpoint.checkpoint(self._chunk_ce, h[i:i + CE_CHUNK], y[i:i + CE_CHUNK],
                                                          use_reentrant=False)
                        for i in range(0, len(y), CE_CHUNK)])
        n, na = len(ce), int(a.sum())
        losses = [ce.mean()] + ([ce[a].mean()] if na else [])
        out = []
        for j, L in enumerate(losses):
            for q in self.params:
                q.grad = None
            (L * scale).backward(retain_graph=j + 1 < len(losses))
            g = torch.cat([q.grad.reshape(-1).float() for q in self.params]) / scale
            out.append(g)
        for q in self.params:
            q.grad = None
        if not all(bool(torch.isfinite(g).all()) for g in out):
            if scale > 1:
                return self.window_grads(w, scale=1.0)
            raise FloatingPointError("non-finite gradient without loss scaling")
        return (float(losses[0].detach()), float(losses[1].detach()) if na else float("nan"), n, na,
                out[0], out[1] if na else None)

    def use_non_reentrant_checkpointing(self):
        self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    @torch.no_grad()
    def token_losses(self, w):
        """-> (sum CE over loss tokens, count, sum CE over action tokens, count)."""
        lab = torch.tensor(w[1][1:], device=self.dev)
        act = torch.tensor(w[2][1:], device=self.dev) if len(w) > 2 else torch.zeros_like(lab, dtype=torch.bool)
        sel = lab != -100
        h, y, a = self._hidden(w[0])[sel], lab[sel], act[sel]
        ce = torch.cat([self._chunk_ce(h[i:i + CE_CHUNK], y[i:i + CE_CHUNK])
                        for i in range(0, len(y), CE_CHUNK)])
        return float(ce.sum()), int(len(ce)), float(ce[a].sum()), int(a.sum())

    # ---- train ---------------------------------------------------------------
    def train(self, windows, lr: float, seed: int, warmup_frac: float = 0.05, log_every: int = 0,
              callback=None):
        """One pass over `windows` (shuffled by `seed`), one window per step,
        AdamW with linear warm-up and linear decay. Returns mean training loss."""
        torch.manual_seed(seed)
        order = list(windows)
        random.Random(seed).shuffle(order)
        opt = torch.optim.AdamW(self.params, lr=lr, weight_decay=0.0)
        scaler = torch.amp.GradScaler("cuda", enabled=self.amp and not self.native_bf16)
        if self.amp:
            torch.cuda.set_device(torch.device(self.dev))
        n, warm = len(order), max(1, int(warmup_frac * len(order)))
        self.model.train()
        losses = []
        for i, w in enumerate(order):
            f = (i + 1) / warm if i < warm else (n - i) / max(1, n - warm)
            for g in opt.param_groups:
                g["lr"] = lr * f
            loss = self.train_loss(w)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(self.params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
            if callback and log_every and (i + 1) % log_every == 0:
                callback(i + 1, float(np.mean(losses[-log_every:])))
                self.model.train()   # the callback may have evaluated
        return float(np.mean(losses)) if losses else float("nan")

    # ---- evaluate --------------------------------------------------------------
    def evaluate(self, windows):
        self.model.eval()
        s = [self.token_losses(w) for w in windows]
        L, n, La, na = (sum(x[i] for x in s) for i in range(4))
        return {"loss": L / n, "action_loss": La / max(na, 1), "loss_tokens": n, "action_tokens": na}

    @torch.no_grad()
    def next_action(self, tok, points, max_new: int = 256):
        """points: list of (prompt_ids, reference_call). Greedy decode; compare
        the first tool call with the reference."""
        self.model.eval()
        self.base.config.use_cache = True
        stop = [tok.convert_tokens_to_ids("<|im_end|>")]
        out = {"n": 0, "parsed": 0, "tagged": 0, "tool": 0, "action": 0}
        examples = []
        try:
            for ids, ref in points:
                x = torch.tensor([ids], device=self.dev)
                with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp):
                    g = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                            max_new_tokens=max_new, do_sample=False,
                                            # pure greedy: the model's default generation config
                                            # adds repetition_penalty=1.05, which suppresses
                                            # tokens seen in context (paths, commands, tags)
                                            repetition_penalty=1.0, temperature=None, top_p=None,
                                            top_k=None,
                                            eos_token_id=stop, pad_token_id=stop[0],
                                            stop_strings=["</tool_call>"], tokenizer=tok)
                text = tok.decode(g[0, len(ids):], skip_special_tokens=False)
                call = parse_tool_call(text)
                out["n"] += 1
                out["parsed"] += call is not None
                out["tagged"] += bool(call and call["tagged"])
                if call is not None:
                    out["tool"] += call["name"] == ref["name"]
                    out["action"] += action_key(call) == action_key(ref)
                # Every point, so shifts in tool choice can be diagnosed; the
                # first 3 carry the start of the raw generation.
                examples.append({"ref": action_key(ref), "got": action_key(call) if call else None,
                                 **({"text": text[:160]} if len(examples) < 3 else {})})
        finally:
            self.base.config.use_cache = False
        n = max(out["n"], 1)
        return {"next_tool": out["tool"] / n, "next_action": out["action"] / n,
                "parse_rate": out["parsed"] / n, "tag_rate": out["tagged"] / n, "points": out["n"], "examples": examples}


# ---- decision points ---------------------------------------------------------------
TC = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_tool_call(text: str):
    """First tool call in generated text: inside <tool_call> tags, or failing that
    a bare JSON object with a "name" (small students often drop the tags).
    Returns {"name", "arguments", "tagged"} or None."""
    m = TC.search(text)
    d, tagged = None, m is not None
    if m:
        try:
            d = json.loads(m.group(1))
        except ValueError:
            d = None
    if d is None:
        i = text.find("{")
        if i < 0:
            return None
        try:
            d, _ = json.JSONDecoder().raw_decode(text[i:])
        except ValueError:
            return None
        tagged = False
    if not isinstance(d, dict) or "name" not in d:
        return None
    args = d.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {}
    return {"name": d["name"], "arguments": args if isinstance(args, dict) else {}, "tagged": tagged}


def action_key(call):
    """What the action is about, coarse enough that equivalent choices match:
    editor -> (command, path); bash -> the program run after any leading `cd ... &&`."""
    if call is None:
        return None
    a, n = call["arguments"], call["name"]
    if n == "str_replace_editor":
        return (n, a.get("command"), a.get("path"))
    if n == "execute_bash":
        cmd = str(a.get("command", ""))
        parts = [p.strip() for p in re.split(r"&&|;", cmd) if p.strip()]
        parts = [p for p in parts if not p.startswith("cd ")] or parts or [""]
        words = parts[0].split()
        return (n, words[0] if words else "")
    return (n,)


def decision_points(tok, traj, tools, budget: int, k: int, rng: random.Random, max_new: int = 256):
    """Up to k (prompt_ids, reference_call) pairs from one trajectory: the prompt
    is the conversation up to an assistant turn that calls an environment tool,
    cut to the window budget (system + issue kept, oldest history dropped)."""
    msgs = to_messages(traj)
    cand = [j for j, m in enumerate(msgs) if m["role"] == "assistant" and m.get("tool_calls")
            and m["tool_calls"][0]["function"]["name"] not in NARRATION_TOOLS and j >= 2]
    out = []
    for j in sorted(rng.sample(cand, min(k, len(cand)))):
        ids = tok.apply_chat_template(msgs[:j], tools=tools, add_generation_prompt=True, tokenize=True)
        if not isinstance(ids, list):
            ids = ids["input_ids"]
        pre = tok.apply_chat_template(msgs[:2], tools=tools, tokenize=True)
        if not isinstance(pre, list):
            pre = pre["input_ids"]
        room = budget - max_new
        if len(ids) > room:
            ids = ids[:len(pre)] + ids[len(ids) - (room - len(pre)):]
        f = msgs[j]["tool_calls"][0]["function"]
        out.append((ids, {"name": f["name"], "arguments": f["arguments"]}))
    return out


def eval_set(tok, trajs, tools, budget: int, n_windows: int, n_points: int, seed: int = 0):
    """Deterministic test windows (spread over all windows of the test
    trajectories) and next-action decision points (at most 2 per trajectory)."""
    rng = random.Random(seed)
    wins = []
    for t in trajs:
        ids, mask, pre, tm = encode_trajectory(tok, t, tools, tool_mask=True)
        wins += make_windows(ids, mask, pre, budget, tool_mask=tm)
    rng.shuffle(wins)
    pts = []
    for t in trajs:
        pts += decision_points(tok, t, tools, budget, 2, rng)
    rng.shuffle(pts)
    return wins[:n_windows], pts[:n_points]


def fmt_time(t0):
    return f"{(time.time() - t0) / 60:.1f} min"
