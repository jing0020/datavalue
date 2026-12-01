"""Turn raw agent trajectories into step-level SFT samples grouped into batches.

Unit of valuation is a *batch* (a group of trajectories). Each trajectory
contributes a few (context -> assistant action) step samples; loss is taken on
the assistant action tokens only, as in standard agent SFT.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, asdict

OBS_CHARS = 600      # cap on each tool observation rendered into the context
MSG_CHARS = 1500     # cap on any other context message


@dataclass
class Sample:
    sample_id: str
    batch_id: str          # "" for probe/test samples
    traj_id: str
    repo: str
    context: str
    target: str
    meta: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self))


def render_message(m: dict, cap: int | None = None) -> str:
    role = m["role"]
    body = m.get("content") or ""
    if role == "tool":
        body = body[: cap or OBS_CHARS]
    elif cap:
        body = body[:cap]
    calls = m.get("tool_calls")
    if role == "assistant" and calls is not None:
        for c in calls:
            fn = c.get("function", {})
            body += f"\n<tool_call>{fn.get('name')} {fn.get('arguments')}</tool_call>"
    return f"[{role}]\n{body}\n"


def assistant_steps(traj: list[dict]) -> list[int]:
    return [i for i, m in enumerate(traj) if m["role"] == "assistant" and i >= 2]


def make_step(traj: list[dict], i: int, ctx_msgs: int = 6) -> tuple[str, str]:
    """Context = issue statement head + the last few messages; target = action i."""
    issue = render_message(traj[1], cap=MSG_CHARS) if len(traj) > 1 else ""
    recent = traj[max(2, i - ctx_msgs): i]
    context = issue + "".join(render_message(m, cap=MSG_CHARS) for m in recent) + "[assistant]\n"
    target = render_message(traj[i])[len("[assistant]\n"):]
    return context, target


def sample_steps(row: dict, k: int, rng: random.Random, where: str = "any") -> list[tuple[int, str, str]]:
    traj = row["trajectory"]
    steps = assistant_steps(traj)
    if where == "late":            # tail of a failed run: where loops / flailing live
        steps = steps[len(steps) * 2 // 3:]
    rng.shuffle(steps)
    out = []
    for i in steps[:k]:
        c, t = make_step(traj, i)
        out.append((i, c, t))
    return out


def garble(text: str, rng: random.Random) -> str:
    toks = text.split(" ")
    rng.shuffle(toks)
    return " ".join(toks)


BATCH_TYPES = {
    # type: (count key, description)
    "resolved": "steps from trajectories that solved the task",
    "unresolved": "submitted, but tests failed",
    "failed": "late steps of runs that hit max-iterations / got stuck in a loop",
    "mismatch": "resolved context paired with an action from an unrelated trajectory",
    "garbled": "resolved context, action text shuffled",
}
CORRUPT = {"mismatch", "garbled"}
