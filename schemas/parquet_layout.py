"""Parquet layout helpers.

Partition scheme:  by scale (ℓ) and/or sector.
NO temporal partitions.

Example directory structure:
    data/
      dependence_D_tilde/
        scale=0/
          sector=water/     part-00000.parquet
          sector=food/      part-00000.parquet
          ...
        scale=1/
          ...
      matrix_M/
        scale=0/            part-00000.parquet
        scale=2/            part-00000.parquet
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover
    pa = None  # type: ignore[assignment]
    pq = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Write a tensor table to partitioned Parquet
# ---------------------------------------------------------------------------

def write_tensor_parquet(
    df: pd.DataFrame,
    base_path: str,
    partition_cols: Optional[List[str]] = None,
) -> None:
    """Write a DataFrame to Parquet with partitioning.

    Parameters
    ----------
    df : DataFrame
        Must include the partition columns.
    base_path : str
        Root directory for the partitioned dataset.
    partition_cols : list[str], optional
        Columns to partition by.  Default: ["scale"].
    """
    if pq is None:
        raise ImportError("pyarrow is required for Parquet I/O")
    if partition_cols is None:
        partition_cols = ["scale"]
    table = pa.Table.from_pandas(df)
    pq.write_to_dataset(
        table,
        root_path=base_path,
        partition_cols=partition_cols,
    )


def read_tensor_parquet(
    base_path: str,
    filters: Optional[List] = None,
) -> pd.DataFrame:
    """Read a partitioned Parquet dataset back into a DataFrame.

    Parameters
    ----------
    base_path : str
    filters : list, optional
        PyArrow-style filters, e.g. [("scale", "=", 2)].
    """
    if pq is None:
        raise ImportError("pyarrow is required for Parquet I/O")
    dataset = pq.ParquetDataset(base_path, filters=filters)
    return dataset.read().to_pandas()


# ---------------------------------------------------------------------------
# Helper: ndarray tensor → long-format DataFrame
# ---------------------------------------------------------------------------

def tensor_to_long_df(
    tensor: np.ndarray,
    unit_codes: List[str],
    sectors: Optional[List[str]] = None,
    scale: int = 0,
    value_col: str = "value",
) -> pd.DataFrame:
    """Convert a 2-D (n, n) or 3-D (n, n, S) tensor to a long DataFrame.

    Parameters
    ----------
    tensor : ndarray
        Shape (n, n) or (n, n, S).
    unit_codes : list[str]
    sectors : list[str], optional
        Required if tensor is 3-D.
    scale : int
    value_col : str
    """
    n = tensor.shape[0]
    rows = []
    if tensor.ndim == 2:
        for i in range(n):
            for j in range(n):
                rows.append({
                    "scale": scale,
                    "unit_a": unit_codes[i],
                    "unit_b": unit_codes[j],
                    value_col: float(tensor[i, j]),
                })
    elif tensor.ndim == 3:
        S = tensor.shape[2]
        if sectors is None:
            raise ValueError("sectors must be provided for 3-D tensor")
        for i in range(n):
            for j in range(n):
                for s in range(S):
                    rows.append({
                        "scale": scale,
                        "unit_a": unit_codes[i],
                        "unit_b": unit_codes[j],
                        "sector": sectors[s],
                        value_col: float(tensor[i, j, s]),
                    })
    return pd.DataFrame(rows)
