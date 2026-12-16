"""Single-turn Python coding tasks with unit-test rewards (KodCode RL set).

A task = prompt + hidden pytest-style tests. Reward = 1 if every test passes
when run against the code the model wrote, else 0.

Generated code runs in a separate Python process with a wall-clock timeout,
CPU and memory limits, an empty temporary working directory, and no stdin. That
contains crashes, infinite loops and memory blow-ups. It is not a security
boundary: run only in a disposable container (Kaggle, a cloud VM).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

DATASET = "KodCode/KodCode-Light-RL-10K"
FILE = "data/train-00000-of-00001.parquet"

# Runs inside the child process: load the solution as module `solution` and into
# the test namespace (tests either import from it or call its functions
# directly), then call every test_* function. Tests that take arguments
# (pytest fixtures) are handed to pytest instead.
RUNNER = r'''
import inspect, json, sys, types
sol_src, test_src = open("solution.py").read(), open("test_solution.py").read()
mod = types.ModuleType("solution"); mod.__file__ = "solution.py"
sys.modules["solution"] = mod
exec(compile(sol_src, "solution.py", "exec"), mod.__dict__)
ns = dict(mod.__dict__); ns["__name__"] = "test_solution"
exec(compile(test_src, "test_solution.py", "exec"), ns)
tests = [(n, f) for n, f in ns.items() if n.startswith("test") and callable(f) and inspect.isfunction(f)]
if not tests:
    sys.exit(3)
if any(inspect.signature(f).parameters for _, f in tests):
    import pytest
    sys.exit(0 if pytest.main(["-q", "-x", "-p", "no:cacheprovider", "test_solution.py"]) == 0 else 1)
for n, f in tests:
    f()
'''


def _limits(mem_mb: int, cpu_s: int):
    def fn():
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb * 2**20, mem_mb * 2**20))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
        os.setsid()
    return fn


def run_tests(code: str, tests: str, timeout: float = 10.0, mem_mb: int = 1024) -> bool:
    """True if all tests pass against `code`."""
    with tempfile.TemporaryDirectory() as d:
        for name, src in (("solution.py", code), ("test_solution.py", tests), ("runner.py", RUNNER)):
            with open(os.path.join(d, name), "w") as f:
                f.write(src)
        try:
            r = subprocess.run([sys.executable, "-I", "runner.py"], cwd=d, stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout,
                               preexec_fn=_limits(mem_mb, int(timeout) + 1),
                               env={"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0",
                                    "PYTHONDONTWRITEBYTECODE": "1", "HOME": d})
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


# ---- fork server: the same checks, without starting an interpreter per test --------------------
# A long-lived Python process (one per worker thread) pre-imports pytest and common modules once,
# then for every test forks a child that sets the same limits, writes the files into a fresh
# temporary directory and runs RUNNER. The server never executes generated code itself.
SERVER = r'''
import json, os, resource, select, signal, sys, tempfile, time
import inspect, types, collections, itertools, functools, math, re, heapq, bisect, string, typing
import datetime, random, copy, operator, statistics, decimal, fractions
try:
    import pytest  # noqa: F401
except Exception:
    pass
RUNNER = sys.argv[1]
MEM = int(sys.argv[2])
out = sys.stdout
for line in sys.stdin:
    job = json.loads(line)
    d = tempfile.mkdtemp()
    for name, src in (("solution.py", job["code"]), ("test_solution.py", job["tests"])):
        with open(os.path.join(d, name), "w") as f:
            f.write(src)
    pid = os.fork()
    if pid == 0:                                   # child: isolate, limit, run
        try:
            os.setsid()
            os.chdir(d)
            resource.setrlimit(resource.RLIMIT_AS, (MEM * 2**20, MEM * 2**20))
            cpu = int(job["timeout"]) + 1
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
            fd = os.open(os.devnull, os.O_RDWR)
            for k in (0, 1, 2):
                os.dup2(fd, k)
            sys.path.insert(0, d)
            exec(compile(RUNNER, "runner.py", "exec"), {"__name__": "__main__"})
            os._exit(0)
        except SystemExit as e:
            os._exit(e.code if isinstance(e.code, int) else 1)
        except BaseException:
            os._exit(1)
    deadline = time.time() + job["timeout"]
    ok = False
    while True:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            ok = os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
            break
        if time.time() > deadline:
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(pid, 0)
            break
        time.sleep(0.001)
    try:
        import shutil
        shutil.rmtree(d, ignore_errors=True)
    except Exception:
        pass
    out.write("1\n" if ok else "0\n")
    out.flush()
'''


class _Server:
    def __init__(self, mem_mb: int = 1024):
        self.mem_mb = mem_mb
        self.p = None

    def _start(self):
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"}
        self.p = subprocess.Popen([sys.executable, "-I", "-c", SERVER, RUNNER, str(self.mem_mb)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, env=env)

    def run(self, code: str, tests: str, timeout: float) -> bool:
        for attempt in range(2):
            if self.p is None or self.p.poll() is not None:
                self._start()
            try:
                self.p.stdin.write(json.dumps({"code": code, "tests": tests, "timeout": timeout}) + "\n")
                self.p.stdin.flush()
                line = self.p.stdout.readline()
                if line:
                    return line.strip() == "1"
            except (BrokenPipeError, OSError):
                pass
            self.p = None                                  # server died: restart once, then count as fail
        return False

    def close(self):
        if self.p is not None and self.p.poll() is None:
            self.p.stdin.close()
            self.p.wait(timeout=5)


def run_many(pairs, workers: int = 8, timeout: float = 10.0, fork: bool = True) -> list[bool]:
    """[(code, tests)] -> [passed], in parallel. With fork=True (default) each worker thread
    keeps a fork server; fork=False starts a fresh interpreter per test (run_tests)."""
    if not fork:
        with ThreadPoolExecutor(workers) as ex:
            return list(ex.map(lambda p: run_tests(p[0], p[1], timeout), pairs))
    import queue
    import threading
    q = queue.Queue()
    for i, pr in enumerate(pairs):
        q.put((i, pr))
    res = [False] * len(pairs)

    def work():
        srv = _Server()
        try:
            while True:
                try:
                    i, (code, tests) = q.get_nowait()
                except queue.Empty:
                    return
                res[i] = srv.run(code, tests, timeout)
        finally:
            srv.close()
    th = [threading.Thread(target=work) for _ in range(max(1, min(workers, len(pairs))))]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return res


# ---- tasks and prompts -----------------------------------------------------------------------

def load_tasks(path: str | None = None):
    """-> list of task dicts from the KodCode RL parquet (downloaded if no path)."""
    import pandas as pd
    if path is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(DATASET, FILE, repo_type="dataset")
    d = pd.read_parquet(path)
    out = []
    for i, r in enumerate(d.itertuples()):
        info = list(r.test_info) if r.test_info is not None else []
        out.append({"idx": i, "id": r.question_id, "subset": r.subset, "question": r.question,
                    "tests": r.test, "solution": r.solution,
                    "signatures": [x["function_declaration"].strip() for x in info if x.get("function_declaration")],
                    "difficulty": r.gpt_difficulty, "gpt_p": float(r.gpt_pass_percentage),
                    "gpt_trials": int(r.gpt_pass_trial_num),
                    "r1_p": float(sum(r.r1_pass_sequence) / max(len(r.r1_pass_sequence), 1)),
                    "n_tests": len(re.findall(r"^\s*def test", r.test, re.M))})
    return out


SYSTEM = "You are a helpful programming assistant."


def prompt_messages(task) -> list[dict]:
    sig = task["signatures"]
    need = ("\n\nYour code must define " + ", ".join(f"`{s.rstrip(':')}`" for s in sig) + ".") if sig else ""
    user = (task["question"].strip() + need +
            "\nWrite the complete Python solution in a single ```python code block.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


CODE_BLOCK = re.compile(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", re.S)


def extract_code(text: str) -> str:
    """The last fenced code block that defines something; else the whole text."""
    blocks = CODE_BLOCK.findall(text)
    if not blocks and "```" in text:               # unterminated final block
        blocks = [text.split("```", 1)[1].split("\n", 1)[-1]]
    for b in reversed(blocks):
        if re.search(r"^\s*(def|class) ", b, re.M):
            return b
    return blocks[-1] if blocks else text


if __name__ == "__main__":   # sanity check: reference solutions must pass, empty code must fail
    import random
    import time
    tasks = load_tasks(sys.argv[1] if len(sys.argv) > 1 else None)
    sample = random.Random(0).sample(tasks, int(sys.argv[2]) if len(sys.argv) > 2 else 200)
    t = time.time()
    ok = run_many([(x["solution"], x["tests"]) for x in sample])
    stub = run_many([("pass\n", x["tests"]) for x in sample])
    print(json.dumps({"tasks": len(sample), "reference_pass": sum(ok) / len(ok), "stub_pass": sum(stub) / len(stub),
                      "sec_per_run": round((time.time() - t) / (2 * len(sample)) * 8, 3)}))
