"""vLLM-based sampling and held-out evaluation (drop-in for dv.rl.sample /
dv.rl.evaluate when vLLM is installed and the GPU supports it).

Sampling must follow the policy's own distribution, as in dv.rl: temperature
1, no top-p / top-k / repetition penalty. vLLM would otherwise apply the model's
generation config (Qwen sets temperature 0.7, top_p 0.8, top_k 20,
repetition_penalty 1.05), so the engine is created with
generation_config="vllm" and every parameter is set explicitly.
"""
from __future__ import annotations

import numpy as np

from dv.codeenv import prompt_messages
from dv.rl import score


def make_llm(model_dir: str, gpu_memory_utilization: float = 0.85, max_model_len: int = 2048, seed: int = 0):
    import torch
    from vllm import LLM
    dtype = "bfloat16" if torch.cuda.get_device_capability()[0] >= 8 else "float16"
    return LLM(model=model_dir, dtype=dtype, gpu_memory_utilization=gpu_memory_utilization,
               max_model_len=max_model_len, seed=seed, generation_config="vllm", enable_prefix_caching=True)


def sample(llm, tok, tasks, k: int, temperature: float = 1.0, greedy: bool = False, max_new: int = 512,
           seed: int = 0):
    """-> list (per task) of k completion texts, and their token counts."""
    from vllm import SamplingParams
    prompts = [tok.apply_chat_template(prompt_messages(t), add_generation_prompt=True, tokenize=False) for t in tasks]
    sp = SamplingParams(n=1 if greedy else k, temperature=0.0 if greedy else temperature, top_p=1.0, top_k=-1,
                        min_p=0.0, repetition_penalty=1.0, max_tokens=max_new, seed=seed)
    outs = llm.generate(prompts, sp, use_tqdm=False)
    texts = [[c.text for c in o.outputs] for o in outs]
    lens = [[len(c.token_ids) for c in o.outputs] for o in outs]
    return texts, lens


def evaluate(llm, tok, tasks, n: int = 16, greedy: bool = True, seed: int = 0, max_new: int = 512):
    """Same outputs as dv.rl.evaluate: mean pass@1 estimate over tasks from n
    samples each, the greedy pass rate, and per-task values."""
    out = {}
    if n:
        texts, lens = sample(llm, tok, tasks, n, seed=seed, max_new=max_new)
        per = [float(np.mean(r)) for r in score(tasks, texts)]
        out.update(pass_rate=float(np.mean(per)), per_task=[round(x, 4) for x in per],
                   comp_tokens=float(np.mean([x for l in lens for x in l])),
                   truncated=float(np.mean([x >= max_new for l in lens for x in l])))
    if greedy:
        texts, _ = sample(llm, tok, tasks, 1, greedy=True, max_new=max_new)
        g = [r[0] for r in score(tasks, texts)]
        out.update(greedy_pass=float(np.mean(g)), greedy_per_task=[int(x) for x in g])
    return out
