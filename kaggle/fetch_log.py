"""Fetch a kernel's log through the Kaggle API (works where the file-download
host is unreachable). Prints the log text; the scripts print all results to it.

  python kaggle/fetch_log.py <user> <kernel-slug> [out.txt]
"""
import json
import subprocess
import sys

user, slug = sys.argv[1], sys.argv[2]
r = subprocess.run(["curl", "-sS", "--max-time", "120", "-X", "POST", "-H", "Content-Type: application/json",
                    "-d", json.dumps({"userName": user, "kernelSlug": slug}),
                    "https://www.kaggle.com/api/v1/kernels.KernelsApiService/ListKernelSessionOutput"],
                   capture_output=True, text=True)
log = json.loads(r.stdout).get("log", "")
try:
    text = "".join(e.get("data", "") for e in json.loads(log))
except ValueError:
    text = log
if len(sys.argv) > 3:
    open(sys.argv[3], "w").write(text)
noise = ("Warning", "warn", "Loading weights", "NbConvert", "re.sub", "Token indices")
print("\n".join(l[:700] for l in text.split("\n") if l.strip() and not any(x in l for x in noise)))
