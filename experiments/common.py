"""Shared helpers for the X1-X6 experiments: statistics (mean and 95 % t-CI) and table output.

Every table is written as JSON and CSV next to each other; figures are written as PNG by the
experiment scripts themselves (matplotlib, Agg backend).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def mean_ci(values: Iterable[float], level: float = 0.95) -> dict[str, float]:
    """Mean, sample std, n and the two-sided t-distribution confidence interval of the mean.

    Returns NaN half-width for n < 2. Non-finite values are dropped.
    """
    from scipy import stats

    x = np.asarray([float(v) for v in values], dtype=np.float64)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n == 0:
        nan = math.nan
        return {"mean": nan, "std": nan, "n": 0, "ci_low": nan, "ci_high": nan, "half_width": nan}
    m = float(x.mean())
    if n < 2:
        return {"mean": m, "std": math.nan, "n": n, "ci_low": math.nan, "ci_high": math.nan,
                "half_width": math.nan}
    s = float(x.std(ddof=1))
    h = float(stats.t.ppf(0.5 + level / 2.0, n - 1) * s / math.sqrt(n))
    return {"mean": m, "std": s, "n": n, "ci_low": m - h, "ci_high": m + h, "half_width": h}


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating | float):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    return obj


def write_json(path: str | Path, obj: Any) -> Path:
    """Write ``obj`` as indented JSON (NaN/inf -> null)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_jsonable(obj), indent=2, sort_keys=False) + "\n")
    return p


def write_table(rows: Sequence[dict[str, Any]], out_dir: str | Path, name: str) -> pd.DataFrame:
    """Write ``rows`` as ``<out_dir>/<name>.json`` and ``<out_dir>/<name>.csv``."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(list(rows))
    write_json(d / f"{name}.json", list(rows))
    df.to_csv(d / f"{name}.csv", index=False)
    return df
