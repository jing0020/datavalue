"""Reference-format training samples: one trajectory rendered with the student's
chat template and tool schemas, loss on assistant tokens only, cut into windows
that fit a token budget.

A window is  [prefix | context | target]:
  prefix   system prompt + tool schemas + the task (issue) message   no loss
  context  the history immediately before the target span             no loss
  target   the next span of the trajectory                            loss on assistant tokens
Published recipes train on the whole trajectory (32k-131k tokens) in one
sequence; windows are the deviation that makes this fit a small GPU. With a
budget larger than the trajectory, a single window equals the published format.
"""
from __future__ import annotations

import json

A_START = "<|im_start|>assistant\n"
A_END = "<|im_end|>"


def to_messages(traj: list[dict]) -> list[dict]:
    """Dataset rows -> chat-template messages (tool-call arguments deserialised,
    as the dataset card instructs)."""
    out = []
    for m in traj:
        d = {"role": m["role"], "content": m.get("content") or ""}
        if m["role"] == "assistant" and m.get("tool_calls"):
            d["tool_calls"] = [{"type": "function", "function": {
                "name": c["function"]["name"],
                "arguments": json.loads(c["function"]["arguments"])}} for c in m["tool_calls"]]
        out.append(d)
    return out


TC_START = "<tool_call>"
TC_END = "</tool_call>"


def _spans(text: str, start: str, end: str, lo: int = 0, hi: int | None = None):
    hi = len(text) if hi is None else hi
    out, pos = [], lo
    while True:
        s = text.find(start, pos, hi)
        if s < 0:
            return out
        e = text.find(end, s + len(start), hi)
        e = hi if e < 0 else e + len(end)
        out.append((s, e))
        pos = e


def _in_spans(offsets, spans):
    flags, k = [], 0
    for a, b in offsets:
        while k < len(spans) and spans[k][1] <= a:
            k += 1
        flags.append(k < len(spans) and a >= spans[k][0] and b <= spans[k][1])
    return flags


def encode_trajectory(tok, traj: list[dict], tools: list[dict], tool_mask: bool = False):
    """-> (input_ids, loss_mask, prefix_len[, tool_mask]). loss_mask[i] is True for
    tokens the assistant produced (its text, tool calls and the end-of-turn token).
    tool_mask[i] is True for the subset inside <tool_call>...</tool_call> of
    tools that act on the environment (not `think`): the action itself, without
    the narration around it."""
    msgs = to_messages(traj)
    text = tok.apply_chat_template(msgs, tools=tools, tokenize=False)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    spans = [(s + len(A_START), e) for s, e in _spans(text, A_START, A_END)]
    mask = _in_spans(enc["offset_mapping"], spans)
    prefix_text = tok.apply_chat_template(msgs[:2], tools=tools, tokenize=False)
    prefix_len = len(tok(prefix_text, add_special_tokens=False)["input_ids"])
    if not tool_mask:
        return enc["input_ids"], mask, prefix_len
    tc = [t for s, e in spans for t in _spans(text, TC_START, TC_END, s, e)
          if not any(f'"name": "{n}"' in text[t[0]:t[0] + 64] for n in NARRATION_TOOLS)]
    return enc["input_ids"], mask, prefix_len, _in_spans(enc["offset_mapping"], tc)


# Tools whose arguments are free-text reasoning rather than an action on the
# environment. Their calls are excluded from the action-token mask.
NARRATION_TOOLS = ("think",)


def window_bounds(n: int, prefix_len: int, budget: int):
    """[(ctx0, start, end)] for each window of a sequence of n tokens: the window is
    ids[:prefix_len] + ids[ctx0:end] and carries loss on ids[start:end].
    None when the whole sequence fits; [] when the prefix leaves < 512 tokens."""
    if n <= budget:
        return None
    room = budget - prefix_len
    if room < 512:
        return []
    span, out, start = room // 2, [], prefix_len
    while start < n:
        end = min(start + span, n)
        out.append((max(prefix_len, start - (room - (end - start))), start, end))
        start = end
    return out


def make_windows(ids, mask, prefix_len: int, budget: int, max_prefix: int | None = None,
                 tool_mask=None):
    """Cut one encoded trajectory into [prefix|context|target] windows of at most
    `budget` tokens. Returns a list of (input_ids, labels) with -100 where no loss,
    or (input_ids, labels, is_tool) when `tool_mask` is given (is_tool aligned
    with labels: True where the label is a tool-call token).

    Returns [] when the prefix leaves under 512 tokens of room (the caller should
    count these). `max_prefix` keeps only the tail of the prefix; it breaks the
    reference format and exists for smoke tests on machines without a GPU."""
    tm = tool_mask if tool_mask is not None else [False] * len(ids)

    def pack(w_ids, lab, flags):
        return (w_ids, lab, flags) if tool_mask is not None else (w_ids, lab)

    if len(ids) <= budget:
        return [pack(ids, [t if m else -100 for t, m in zip(ids, mask)], list(tm))]
    if max_prefix is not None and prefix_len > max_prefix:
        cut = prefix_len - max_prefix
        ids, mask, tm, prefix_len = ids[cut:], mask[cut:], tm[cut:], max_prefix
    out = []
    for ctx0, start, end in window_bounds(len(ids), prefix_len, budget):
        w_ids = ids[:prefix_len] + ids[ctx0:end]
        pad = [-100] * (prefix_len + start - ctx0)
        w_lab = pad + [t if m else -100 for t, m in zip(ids[start:end], mask[start:end])]
        if any(l != -100 for l in w_lab):
            out.append(pack(w_ids, w_lab, [False] * len(pad) + list(tm[start:end])))
    return out
