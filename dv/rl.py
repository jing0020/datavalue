"""RL on single-turn code tasks: GRPO training with TRL, plus our own sampling,
held-out evaluation and reference-solution loss.

Training is TRL's `GRPOTrainer` (a maintained, widely used implementation), not
our own loop. Our code supplies the tasks, the reward function (the unit-test
runner in `dv.codeenv`) and the evaluation. TRL 1.19 defaults used here:
  loss_type "dapo"      token-level normalisation over the batch
  scale_rewards "group" A_i = (r_i - group mean) / group std   (standard GRPO)
                        "none" gives Dr. GRPO (no std normalisation)
  beta 0                no KL term, no reference model
  temperature 1, top_p 1, top_k 0, repetition_penalty 1   (pure policy sampling)
One optimizer step uses `tasks_per_step` tasks x `k` completions.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from dv.codeenv import extract_code, prompt_messages, run_many


# ---- model loading -----------------------------------------------------------------------------

def load_model(model_name: str, device: str = "cuda", adapter: str | None = None):
    """Base model in half precision (fp16 on pre-Ampere, bf16 otherwise; fp32 on
    CPU) and its tokenizer. LoRA adapters added by TRL stay fp32. With
    `adapter`, a saved LoRA adapter (e.g. a warm-up checkpoint) is merged into the
    weights, so later training adds a fresh adapter on top of that policy."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cuda = device.startswith("cuda") and torch.cuda.is_available()
    bf16 = cuda and torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else (torch.float16 if cuda else torch.float32)
    if cuda and not bf16:
        # T4: the memory-efficient attention kernel rejects grouped-query attention.
        from transformers.integrations import sdpa_attention
        sdpa_attention.use_gqa_in_sdpa = lambda *args, **kwargs: False
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, attn_implementation="sdpa")
    model.to(device if cuda else "cpu")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def prompt_ids(tok, task):
    text = tok.apply_chat_template(prompt_messages(task), add_generation_prompt=True, tokenize=False)
    return tok.encode(text, add_special_tokens=False)


# ---- sampling, rewards, evaluation ---------------------------------------------------------------

@torch.no_grad()
def sample(model, tok, tasks, k: int, temperature: float = 1.0, greedy: bool = False,
           max_new: int = 512, gen_batch: int = 64):
    """-> list (per task) of k completion texts, and their token counts."""
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    was_training = model.training
    model.eval()
    jobs = [(i, prompt_ids(tok, t)) for i, t in enumerate(tasks) for _ in range(1 if greedy else k)]
    texts, lens = [[] for _ in tasks], [[] for _ in tasks]
    kw = (dict(do_sample=False, temperature=None, top_p=None, top_k=None) if greedy
          else dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0))
    dev = next(model.parameters()).device
    for b in range(0, len(jobs), gen_batch):
        chunk = jobs[b:b + gen_batch]
        L = max(len(p) for _, p in chunk)
        x = torch.tensor([[tok.pad_token_id] * (L - len(p)) + p for _, p in chunk], device=dev)
        m = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for _, p in chunk], device=dev)
        g = model.generate(input_ids=x, attention_mask=m, max_new_tokens=max_new, eos_token_id=eos,
                           pad_token_id=tok.pad_token_id, repetition_penalty=1.0, use_cache=True, **kw)
        for (i, _), row in zip(chunk, g[:, L:].tolist()):
            n = row.index(eos) + 1 if eos in row else len([t for t in row if t != tok.pad_token_id])
            texts[i].append(tok.decode(row[:n], skip_special_tokens=True))
            lens[i].append(n)
    model.train(was_training)
    return texts, lens


def score(tasks, texts, workers: int = 8):
    """-> list (per task) of rewards in {0, 1}, one per completion text."""
    pairs = [(extract_code(c), t["tests"]) for t, cs in zip(tasks, texts) for c in cs]
    ok = iter(run_many(pairs, workers=workers))
    return [[float(next(ok)) for _ in cs] for cs in texts]


def evaluate(model, tok, tasks, n: int = 4, greedy: bool = True, seed: int = 0, **kw):
    """Held-out pass rate: mean over tasks of the share of n samples that pass
    (a pass@1 estimate), and the greedy pass rate. Per-task values included."""
    torch.manual_seed(seed)
    out = {}
    if n:
        texts, lens = sample(model, tok, tasks, n, **kw)
        per = [float(np.mean(r)) for r in score(tasks, texts)]
        out.update(pass_rate=float(np.mean(per)), per_task=[round(x, 3) for x in per],
                   comp_tokens=float(np.mean([x for l in lens for x in l])))
    if greedy:
        texts, _ = sample(model, tok, tasks, 1, greedy=True, **kw)
        g = [r[0] for r in score(tasks, texts)]
        out.update(greedy_pass=float(np.mean(g)), greedy_per_task=[int(x) for x in g])
    return out


@torch.no_grad()
def reference_loss(model, tok, tasks, micro: int = 4):
    """Mean -log p per token of each task's reference solution written as the
    answer: a secondary metric, comparable with the SFT experiments."""
    was_training = model.training
    model.eval()
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    dev = next(model.parameters()).device
    tot, n = 0.0, 0
    for b in range(0, len(tasks), micro):
        for t in tasks[b:b + micro]:
            p = prompt_ids(tok, t)
            a = tok.encode("```python\n" + t["solution"].strip() + "\n```", add_special_tokens=False) + [eos]
            x = torch.tensor([p + a], device=dev)
            logits = model(input_ids=x).logits[0, len(p) - 1:-1].float()
            ce = torch.nn.functional.cross_entropy(logits, x[0, len(p):], reduction="sum")
            tot += float(ce)
            n += len(a)
    model.train(was_training)
    return tot / max(n, 1)


# ---- GRPO training with TRL ----------------------------------------------------------------------

def reward_fn(workers: int = 8):
    def unit_tests(prompts, completions, tests, **kw):
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        return [float(x) for x in run_many([(extract_code(t), s) for t, s in zip(texts, tests)], workers=workers)]
    unit_tests.__name__ = "unit_tests"
    return unit_tests


def train_grpo(model, tok, tasks, epochs: int, lr: float, seed: int, out_dir: str, k: int = 8,
               tasks_per_step: int = 8, algo: str = "grpo", lora_r: int = 16, max_new: int = 512,
               micro_batch: int = 8, workers: int = 8, callbacks=None, use_vllm: bool = False,
               vllm_memory: float = 0.3, post=None):
    """GRPO with LoRA on `tasks` for `epochs` passes, starting from `model`
    (a plain base model). -> (trained PEFT model, per-step log, seconds), plus
    `post(trainer)`'s result when `post` is given (e.g. an evaluation that reuses
    the trainer's vLLM engine)."""
    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    ds = Dataset.from_list([{"prompt": prompt_messages(t), "tests": t["tests"]} for t in tasks])
    import math
    completions_per_step = tasks_per_step * k
    micro_batch = math.gcd(micro_batch, completions_per_step)
    cuda = next(model.parameters()).device.type == "cuda"
    half = next(model.parameters()).dtype
    cfg = GRPOConfig(
        output_dir=out_dir, seed=seed, learning_rate=lr, num_train_epochs=epochs,
        lr_scheduler_type="constant", warmup_steps=0, weight_decay=0.0, max_grad_norm=1.0,
        num_generations=k, per_device_train_batch_size=micro_batch,
        gradient_accumulation_steps=completions_per_step // micro_batch,
        max_completion_length=max_new, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
        loss_type="dapo", scale_rewards="group" if algo == "grpo" else "none", beta=0.0,
        num_iterations=1, gradient_checkpointing=True,
        fp16=cuda and half == torch.float16, bf16=cuda and half == torch.bfloat16,
        logging_steps=1, save_strategy="no", report_to=[], disable_tqdm=True,
        use_cpu=not cuda, dataloader_num_workers=0,
        # vLLM generates the rollouts inside this process ("colocate"), sharing the GPU
        use_vllm=use_vllm, vllm_mode="colocate", vllm_gpu_memory_utilization=vllm_memory,
        vllm_max_model_length=2048 if use_vllm else None)
    lora = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    trainer = GRPOTrainer(model=model, reward_funcs=[reward_fn(workers)], args=cfg, train_dataset=ds,
                          processing_class=tok, peft_config=lora, callbacks=callbacks)
    for c in callbacks or []:     # callbacks that need the trainer (e.g. its vLLM engine) get a handle
        c.trainer = trainer
    t = time.time()
    trainer.train()
    sec = time.time() - t
    if post is not None:
        return trainer.model, trainer.state.log_history, sec, post(trainer)
    return trainer.model, trainer.state.log_history, sec
