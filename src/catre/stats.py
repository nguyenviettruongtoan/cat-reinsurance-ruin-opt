"""Statistical helpers: Student-t 95% confidence intervals and summary formatting."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy.stats import t as student_t


def mean_ci95(values: np.ndarray | list[float]) -> Tuple[float, float, float]:
    """Return (mean, half_width_95, std) using Student-t across i.i.d. seeds."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.mean(arr))
    if n == 1:
        return mean, 0.0, 0.0
    std = float(np.std(arr, ddof=1))
    crit = float(student_t.ppf(0.975, df=n - 1))
    hw = crit * std / math.sqrt(n)
    return mean, hw, std


def relative_error(est: float, truth: float) -> float:
    if truth == 0.0:
        return 0.0
    return (est - truth) / truth
