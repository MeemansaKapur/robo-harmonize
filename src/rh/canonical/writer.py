"""Deterministic Parquet writing: fixed writer settings, no index, no wall-clock metadata."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

WRITE_OPTS = {"compression": "zstd", "compression_level": 3, "row_group_size": 131072,
              "use_dictionary": True, "write_statistics": True}


def _listify(v: object) -> object:
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    return np.asarray(v).tolist()


def to_table(df: pd.DataFrame, schema: pa.Schema) -> pa.Table:
    cols = {}
    for f in schema:
        s = df[f.name] if f.name in df else pd.Series([None] * len(df))
        if pa.types.is_list(f.type):
            cols[f.name] = pa.array([_listify(v) for v in s], type=f.type)
        else:
            vals = [None if (v is None or (isinstance(v, float) and np.isnan(v))) else v for v in s.tolist()]
            cols[f.name] = pa.array(vals, type=f.type)
    return pa.table(cols, schema=schema)


def write(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = table.replace_schema_metadata(None)
    pq.write_table(table, path, **WRITE_OPTS)  # type: ignore[arg-type]
