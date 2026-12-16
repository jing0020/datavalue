"""Phase 1 (Q2): cheap learnability signals for the 3,000-task pool (docs/rl/next_steps.md).

GPU 0, no rollouts (one forward pass per task, plus 16 greedy tokens):
  for the warm-2 target and for the untrained 0.5B and 1.5B models
    - likelihood of the reference solution written as the answer: mean, sum,
      min and 10th-percentile token log-probability, share of tokens below
      log(0.1), mean over the first 16 tokens, number of tokens
    - uncertainty at the start of the answer: entropy of the next-token
      distribution at the first greedy step and averaged over 16 greedy steps
  for the warm-2 target only: last-layer hidden state at the last prompt token
  and averaged over the prompt (inputs for a learned probe)
GPU 1, rollouts (cheaper-model and older-checkpoint proxies):
  untrained 0.5B and untrained 1.5B, k samples per task (vLLM), rewards from
  the unit tests; the warm-2 target's own rollouts already exist (r2_pool)

Outputs in <out>: features_<model>.json, hidden_warm2.npz, rollouts_<model>.jsonl.gz.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dv.jobs import result as _result, run_workers  # noqa: E402

BASE = {"base05": "Qwen/Qwen2.5-Coder-0.5B-Instruct", "base15": "Qwen/Qwen2.5-Coder-1.5B-Instruct"}
p = argparse.ArgumentParser()
p.add_argument("--pool", default=str(ROOT / "data/rl/r2_pool.json"))
p.add_argument("--input", default="/kaggle/input", help="where the R1c output (warm2_s0/) is mounted")
p.add_argument("--k", type=int, default=8)
p.add_argument("--max-new", type=int, default=512)
p.add_argument("--micro", type=int, default=8)
p.add_argument("--data", default=None, help="local KodCode parquet; downloaded if absent")
p.add_argument("--out-dir", default="/kaggle/working" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else "out_q2")
p.add_argument("--limit", type=int, default=0, help="only the first N pool tasks (tests)")
p.add_argument("--smoke", action="store_true", help="tiny CPU run: no vLLM, 0.5B only")
p.add_argument("--worker", default=None, help=argparse.SUPPRESS)
a = p.parse_args()
if a.smoke:
    a.limit, a.k, a.max_new, a.micro = 4, 2, 64, 2
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def result(kind, **kw):
    _result(kind, T0, **kw)


if a.worker:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import numpy as np
    import torch
    spec = json.loads(Path(a.worker).read_text())
    T0 = spec["t0"]
    tasks = spec["tasks"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    @torch.no_grad()
    def features(name, model_dir, hidden):
        from dv.codeenv import prompt_messages
        from dv.rl import load_model
        model, tok = load_model(model_dir, dev)
        model.eval()
        eos = tok.convert_tokens_to_ids("<|im_end|>")
        feats, H_last, H_mean = {}, [], []
        t = time.time()
        for b in range(0, len(tasks), a.micro):
            mb = tasks[b:b + a.micro]
            seqs, plens, alens = [], [], []
            for x in mb:
                pr = tok.encode(tok.apply_chat_template(prompt_messages(x), add_generation_prompt=True, tokenize=False),
                                add_special_tokens=False)
                ans = tok.encode("```python\n" + x["solution"].strip() + "\n```", add_special_tokens=False) + [eos]
                seqs.append(pr + ans)
                plens.append(len(pr))
                alens.append(len(ans))
            L = max(map(len, seqs))
            ids = torch.tensor([s + [tok.pad_token_id] * (L - len(s)) for s in seqs], device=dev)
            att = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device=dev)
            o = model(input_ids=ids, attention_mask=att, output_hidden_states=hidden)
            for j, x in enumerate(mb):
                pl, al = plens[j], alens[j]
                lg = o.logits[j, pl - 1:pl - 1 + al].float().log_softmax(-1)
                lp = lg.gather(1, ids[j, pl:pl + al, None])[:, 0].cpu().numpy()
                feats[x["id"]] = {"lp_mean": float(lp.mean()), "lp_sum": float(lp.sum()), "lp_min": float(lp.min()),
                                  "lp_p10": float(np.percentile(lp, 10)), "lp_low_share": float((lp < np.log(0.1)).mean()),
                                  "lp_first16": float(lp[:16].mean()), "ans_tokens": int(al), "prompt_tokens": int(pl)}
                if hidden:
                    h = o.hidden_states[-1][j]
                    H_last.append(h[pl - 1].float().cpu().numpy())
                    H_mean.append(h[:pl].float().mean(0).cpu().numpy())
            del o
        lik_sec = time.time() - t
        # uncertainty at the start of the answer: 16 greedy steps, left-padded batches
        t = time.time()
        tok.padding_side = "left"
        for b in range(0, len(tasks), a.micro * 4):
            mb = tasks[b:b + a.micro * 4]
            prs = [tok.encode(tok.apply_chat_template(prompt_messages(x), add_generation_prompt=True, tokenize=False),
                              add_special_tokens=False) for x in mb]
            L = max(map(len, prs))
            ids = torch.tensor([[tok.pad_token_id] * (L - len(s)) + s for s in prs], device=dev)
            att = torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in prs], device=dev)
            g = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=16, do_sample=False, temperature=None,
                               top_p=None, top_k=None, repetition_penalty=1.0, output_scores=True,
                               return_dict_in_generate=True, pad_token_id=tok.pad_token_id, eos_token_id=eos)
            ent = torch.stack([(-(s.float().log_softmax(-1).exp() * s.float().log_softmax(-1)).nansum(-1))
                               for s in g.scores], 1).cpu().numpy()            # batch x steps
            for j, x in enumerate(mb):
                feats[x["id"]].update(ent_first=float(ent[j, 0]), ent_mean16=float(ent[j].mean()))
        (out / f"features_{name}.json").write_text(json.dumps(feats))
        if hidden:
            np.savez_compressed(out / f"hidden_{name}.npz", ids=np.array([x["id"] for x in tasks]),
                                last=np.stack(H_last).astype(np.float16), mean=np.stack(H_mean).astype(np.float16))
        result("features", model=name, tasks=len(feats), likelihood_sec=round(lik_sec), entropy_sec=round(time.time() - t),
               lp_mean_avg=float(np.mean([f["lp_mean"] for f in feats.values()])))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def profile(name, model_dir):
        from dv.rl import score
        if spec["smoke"]:
            from dv.rl import load_model, sample
            model, tok = load_model(model_dir, dev)
            gen = lambda ts: sample(model, tok, ts, a.k, max_new=a.max_new)  # noqa: E731
        else:
            from transformers import AutoTokenizer
            from dv.rlfast import make_llm, sample
            tok = AutoTokenizer.from_pretrained(model_dir)
            llm = make_llm(model_dir, gpu_memory_utilization=0.8)
            gen = lambda ts: sample(llm, tok, ts, a.k, max_new=a.max_new, seed=7)  # noqa: E731
        ps = {}
        with gzip.open(out / f"rollouts_{name}.jsonl.gz", "wt") as fo:
            for c in range(0, len(tasks), 500):
                ts = tasks[c:c + 500]
                t = time.time()
                texts, lens = gen(ts)
                g = time.time() - t
                rew = score(ts, texts)
                for x, cs, rs, ls in zip(ts, texts, rew, lens):
                    fo.write(json.dumps({"id": x["id"], "completions": cs, "rewards": rs, "tokens": ls}) + "\n")
                    ps[x["id"]] = float(np.mean(rs))
                result("profile_chunk", model=name, start=c, gen_sec=round(g), test_sec=round(time.time() - t - g))
        v = np.array(list(ps.values()))
        result("profile", model=name, tasks=len(ps), mean_p=float(v.mean()), mixed=float(((v > 0) & (v < 1)).mean()),
               never=float((v == 0).mean()), always=float((v == 1).mean()), p=ps)

    for job in spec["jobs"]:
        try:
            if job["kind"] == "features":
                features(job["name"], job["model_dir"], job["hidden"])
            elif job["kind"] == "profile":
                profile(job["name"], job["model_dir"])
        except BaseException as ex:
            import traceback
            traceback.print_exc()
            result("failed", job=job, error=repr(ex)[:500])
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    sys.exit(0)

subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])  # Kaggle's is too old
from dv.codeenv import load_tasks  # noqa: E402

try:
    import torch
    n_gpu = torch.cuda.device_count()
except ImportError:
    n_gpu = 0
warm = glob.glob(f"{a.input}/**/warm2_s0/config.json", recursive=True)
if not warm:
    sys.exit(f"no warm2_s0 model under {a.input}; attach the R1c job's output")
warm2 = str(Path(warm[0]).parent)
ids = list(json.loads(Path(a.pool).read_text())["tasks"])
if a.limit:
    ids = ids[:a.limit]
by_id = {t["id"]: t for t in load_tasks(a.data)}
tasks = [{k: by_id[i][k] for k in ("id", "question", "tests", "solution", "signatures")} for i in ids]
result("plan", tasks=len(tasks), warm2=warm2, gpus=n_gpu)
feat_jobs = [{"kind": "features", "name": "warm2", "model_dir": warm2, "hidden": True},
             {"kind": "features", "name": "base05", "model_dir": BASE["base05"], "hidden": False},
             {"kind": "features", "name": "base15", "model_dir": BASE["base15"], "hidden": False}]
prof_jobs = [{"kind": "profile", "name": "base05", "model_dir": BASE["base05"]},
             {"kind": "profile", "name": "base15", "model_dir": BASE["base15"]}]
if a.smoke:
    feat_jobs, prof_jobs = feat_jobs[:2], prof_jobs[:1]
argv = [x for x in sys.argv[1:] if x != "--smoke"]
if a.smoke:
    argv += ["--limit", "4", "--k", "2", "--max-new", "64", "--micro", "2"]
spec = {"t0": T0, "tasks": tasks, "smoke": a.smoke}
lists = [feat_jobs, prof_jobs] if n_gpu > 1 else [feat_jobs + prof_jobs]
run_workers(str(Path(__file__).resolve()), argv, lists, spec, out, n_gpu)
print(f"done, {(time.time() - T0) / 3600:.2f} h", flush=True)
