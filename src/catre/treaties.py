"""Reinsurance treaty specifications and payoff decompositions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class Treaty:
    name: str
    q_share: float = 0.0
    layer_d: Tuple[float, ...] = field(default_factory=tuple)
    layer_l: Tuple[float, ...] = field(default_factory=tuple)
    sl_d: float = float("inf")
    sl_l: float = float("inf")
    # Optional metadata for reporting
    n_active_layers: int = 0

    def active_layer_count(self) -> int:
        cnt = 0
        for lim in self.layer_l:
            if lim > 1e-9:
                cnt += 1
        if np.isfinite(self.sl_d) and self.sl_l > 1e-9:
            cnt += 1
        return cnt

    def layer_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray(self.layer_d, dtype=np.float64),
            np.asarray(self.layer_l, dtype=np.float64),
        )


UNINSURED = Treaty(name="Uninsured")


def apply_stop_loss_to_array(
    gross: np.ndarray, sl_d: float, sl_l: float = float("inf")
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply aggregate Stop-Loss treaty directly to annual aggregate loss samples."""
    excess = np.maximum(gross - sl_d, 0.0)
    if np.isfinite(sl_l) and sl_l >= 0.0:
        ceded = np.minimum(excess, sl_l)
    else:
        ceded = excess
    return ceded, gross - ceded


def apply_quota_share_to_array(gross: np.ndarray, q: float) -> Tuple[np.ndarray, np.ndarray]:
    ceded = q * gross
    return ceded, gross - ceded


def decompose_layer_ceded(xs: np.ndarray, q_share: float, layer_d: Tuple[float, ...], layer_l: Tuple[float, ...]) -> list[np.ndarray]:
    """Per-layer ceded payoffs on individual claim array (used for layer-wise pricing)."""
    rem = (1.0 - q_share) * xs
    out = []
    for d, lim in zip(layer_d, layer_l):
        ex = np.maximum(rem - d, 0.0)
        pay = np.minimum(ex, lim) if np.isfinite(lim) else ex
        out.append(pay)
    return out
