"""Bundle a script and the dv/ modules it imports into one file plus
kernel-metadata.json, ready for `kaggle kernels push -p kaggle/build/<name>`.

  python kaggle/build_kernel.py scripts/e0_calibrate.py --user <kaggle-username>

Two modes:
  default   inline the dv modules into the script (one Python process; Kaggle
            runs it as a notebook, so the script cannot start copies of itself)
  --bundle  ship dv/ and the script as real files: the kernel writes them to
            /kaggle/working/src, installs --pip packages, and runs the script as
            a normal process, so it can start one worker process per GPU
            (needed for libraries that assume one process per GPU, e.g. TRL)

The accelerator setting has not been tested from this project yet: confirm the
GPU with the "device:" line at the top of the kernel log.
"""
import argparse
import json
import re
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("script")
p.add_argument("--user", required=True)
p.add_argument("--args", default="", help="command-line arguments baked into the kernel")
p.add_argument("--name", default="", help="kernel name suffix; defaults to the script name")
p.add_argument("--embed", default="", help="JSON file whose contents replace the EMBEDDED = None line")
p.add_argument("--kernel-sources", nargs="*", default=[], help="kernels whose output is mounted under /kaggle/input")
p.add_argument("--bundle", action="store_true", help="ship files and run the script as a subprocess")
p.add_argument("--pip", nargs="*", default=[], help="packages to install first (--bundle)")
p.add_argument("--files", nargs="*", default=[], help="extra repository files to ship (--bundle)")
a = p.parse_args()

root = Path(__file__).resolve().parents[1]
src = (root / a.script).read_text()
name = a.name or Path(a.script).stem.replace("_", "-")

if a.bundle:
    files = {str(f.relative_to(root)): f.read_text() for f in sorted((root / "dv").glob("*.py"))}
    files[a.script] = src
    import base64
    for extra in a.files:
        raw = (root / extra).read_bytes()
        try:
            files[extra] = raw.decode("utf-8")
        except UnicodeDecodeError:                       # binary (e.g. .gz): shipped as base64
            files[extra] = {"b64": base64.b64encode(raw).decode("ascii")}
    stub = f'''"""Kaggle kernel built by kaggle/build_kernel.py --bundle from {a.script}."""
import os, subprocess, sys
FILES = {files!r}
ROOT = "/kaggle/working/src"
import base64
for path, text in FILES.items():
    os.makedirs(os.path.dirname(os.path.join(ROOT, path)), exist_ok=True)
    if isinstance(text, dict):
        with open(os.path.join(ROOT, path), "wb") as f:
            f.write(base64.b64decode(text["b64"]))
    else:
        with open(os.path.join(ROOT, path), "w") as f:
            f.write(text)
PIP = {a.pip!r}
if PIP:
    subprocess.call([sys.executable, "-m", "pip", "install", "-q", *PIP])
proc = subprocess.Popen([sys.executable, "-u", os.path.join(ROOT, {a.script!r}), *{a.args.split()!r}],
                        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in proc.stdout:
    print(line, end="", flush=True)
sys.exit(proc.wait())
'''
    out = root / "kaggle" / "build" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.py").write_text(stub)
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{a.user}/datavalue-{name}", "title": f"datavalue-{name}",
        "code_file": f"{name}.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [], "competition_sources": [], "kernel_sources": a.kernel_sources}, indent=1))
    print("built", out, "(bundle)")
    raise SystemExit
DV_IMPORT = r"^from dv\.(\w+) import .*$"
inlined, seen = [], set()


def inline(mod):
    """Inline dv/<mod>.py after the dv modules it imports (depth first)."""
    if mod in seen:
        return
    seen.add(mod)
    body = (root / "dv" / f"{mod}.py").read_text().replace("from __future__ import annotations\n", "")
    for dep in re.findall(DV_IMPORT, body, flags=re.M):
        inline(dep)
    body = re.sub(DV_IMPORT + "\n", "", body, flags=re.M)
    inlined.append(f"# ---- inlined dv/{mod}.py ----\n{body}")


for mod in re.findall(DV_IMPORT, src, flags=re.M):
    inline(mod)
src = re.sub(r"^sys\.path\.insert\(0, .*\n", "", src, flags=re.M)
src = re.sub(r"^from dv\.\w+ import .*\n", "", src, flags=re.M)
m = re.search(r"^from transformers import .*\n", src, flags=re.M)   # inline after the last heavy import
assert m, "script must import from transformers"
src = src[:m.end()] + "\n" + "\n".join(inlined) + "\n" + src[m.end():]
if a.embed:
    assert "EMBEDDED = None\n" in src
    src = src.replace("EMBEDDED = None\n", f"EMBEDDED = {json.loads((root / a.embed).read_text())!r}\n", 1)
if a.args:
    src = src.replace("a = p.parse_args()", f"a = p.parse_args({a.args.split()!r})", 1)

out = root / "kaggle" / "build" / name
out.mkdir(parents=True, exist_ok=True)
(out / f"{name}.py").write_text(src)
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{a.user}/datavalue-{name}", "title": f"datavalue-{name}",
    "code_file": f"{name}.py", "language": "python", "kernel_type": "script",
    "is_private": True, "enable_gpu": True, "enable_internet": True,
    "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": [], "competition_sources": [], "kernel_sources": a.kernel_sources}, indent=1))
print("built", out)
