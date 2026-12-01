"""Rollout-selection rules used by published SFT recipes, as functions over a
metadata table with one row per trajectory:
    instance_id, resolved (0/1), exit ('submit'|'max_iter'|...), turns (optional)
Each returns a boolean mask of trajectories to train on.
"""
from __future__ import annotations

import pandas as pd


def all_resolved(df: pd.DataFrame) -> pd.Series:
    """Nebius RFT, CoderForge: every trajectory whose patch passes the tests."""
    return df.resolved == 1


def capped(df: pd.DataFrame, cap: int, prefer: str | None = "turns") -> pd.Series:
    """SWE-Gym (cap=2, fewest rounds first), SWE-smith (cap=3): at most `cap`
    resolved trajectories per task, so repeatedly-solved easy tasks do not dominate."""
    res = df[df.resolved == 1]
    if prefer and prefer in res:
        res = res.sort_values(prefer)
    keep = res.groupby("instance_id").head(cap).index
    return df.index.isin(keep)


def no_filter(df: pd.DataFrame) -> pd.Series:
    """Nemotron-Terminal (synthetic tasks), Open-SWE-Traces: keep failures too."""
    return pd.Series(True, index=df.index)


def complete_only(df: pd.DataFrame) -> pd.Series:
    """Drop runs that hit the turn limit or crashed; keep submitted ones."""
    return df.exit == "submit"


def mixed_tasks_only(df: pd.DataFrame) -> pd.Series:
    """SWE-Master style: resolved trajectories from tasks that are neither
    always solved nor never solved."""
    g = df.groupby("instance_id").resolved.agg(["size", "sum"])
    mixed = g.index[(g["sum"] > 0) & (g["sum"] < g["size"])]
    return (df.resolved == 1) & df.instance_id.isin(mixed)


RULES = {
    "all_resolved (Nebius, CoderForge)": all_resolved,
    "cap 2 per task (SWE-Gym)": lambda d: capped(d, 2),
    "cap 3 per task (SWE-smith)": lambda d: capped(d, 3),
    "mixed-outcome tasks only (SWE-Master style)": mixed_tasks_only,
    "complete only": complete_only,
    "no filter (Nemotron-Terminal, Open-SWE-Traces)": no_filter,
}
