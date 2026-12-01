"""Read selected rows of the Nebius trajectory file straight from the Hub,
downloading only the row groups that contain them."""
from __future__ import annotations

DS = "nebius/SWE-rebench-openhands-trajectories"
COLUMNS = ["trajectory_id", "instance_id", "repo", "trajectory", "resolved", "exit_status"]


def read_rows(rows, columns=COLUMNS, local: str | None = None):
    """-> {global row index: record}. `local` is a parquet file with the same
    rows already selected (written by `save_rows`); used when present."""
    import pyarrow.parquet as pq
    want = sorted(set(int(r) for r in rows))
    if local:
        t = pq.read_table(local).to_pylist()
        got = {r["row"]: r for r in t}
        if all(r in got for r in want):
            return {r: got[r] for r in want}
    from huggingface_hub import HfFileSystem
    pf = pq.ParquetFile(HfFileSystem().open(f"datasets/{DS}/trajectories.parquet", "rb",
                                            block_size=16 * 2**20))
    starts, s = [], 0
    for i in range(pf.metadata.num_row_groups):
        starts.append(s)
        s += pf.metadata.row_group(i).num_rows
    out = {}
    for i, s0 in enumerate(starts):
        n = pf.metadata.row_group(i).num_rows
        need = [r for r in want if s0 <= r < s0 + n]
        if not need:
            continue
        recs = pf.read_row_group(i, columns=columns).take([r - s0 for r in need]).to_pylist()
        for r, rec in zip(need, recs):
            out[r] = dict(rec, row=r)
        print(f"row group {i}: {len(need)} rows", flush=True)
    return out


def save_rows(recs: dict, path: str):
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pylist(list(recs.values())), path)
