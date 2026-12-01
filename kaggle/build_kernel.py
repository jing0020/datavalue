"""Bundle a script and the dv/ modules it imports into one file plus
kernel-metadata.json, ready for `kaggle kernels push -p kaggle/build/<name>`.

  python kaggle/build_kernel.py scripts/e0_calibrate.py --user <kaggle-username>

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
a = p.parse_args()

root = Path(__file__).resolve().parents[1]
src = (root / a.script).read_text()
name = a.name or Path(a.script).stem.replace("_", "-")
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
