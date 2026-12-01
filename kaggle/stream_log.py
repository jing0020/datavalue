"""Read a running Kaggle kernel's log so far (the live log stream replays from
the start), for up to --seconds, and print it; --results keeps only RESULT lines.

  python kaggle/stream_log.py <kaggle-user> datavalue-e2-ab --seconds 30 --results
"""
import argparse
import json
import subprocess

p = argparse.ArgumentParser()
p.add_argument("user")
p.add_argument("slug")
p.add_argument("--seconds", type=int, default=30)
p.add_argument("--results", action="store_true")
p.add_argument("--full", action="store_true", help="do not shorten lines")
a = p.parse_args()
r = subprocess.run(["curl", "-sS", "-N", "--max-time", str(a.seconds), "-H", "Accept: text/event-stream, */*",
                    f"https://www.kaggle.com/api/v1/kernels/logs/stream/{a.user}/{a.slug}"],
                   capture_output=True, text=True)
text = []
for line in r.stdout.splitlines():
    if line.startswith("data:"):
        try:
            text.append(json.loads(line[5:].strip()).get("data", ""))
        except ValueError:
            pass
noise = ("Warning", "warn", "Loading weights", "Token indices")
for l in "".join(text).split("\n"):
    if l.strip() and not any(x in l for x in noise) and (not a.results or l.startswith("RESULT")):
        print(l if a.full else l[:600])
