"""Synthetic daily sales data with an optional injected incident."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DIMENSIONS = ["region", "channel", "product"]

_REGION = {"NA": 1.0, "EU": 0.8, "APAC": 0.6, "LATAM": 0.3}
_CHANNEL = {"web": 1.0, "app": 0.9, "partner": 0.4}
_PRODUCT = {"core": 1.0, "premium": 0.35, "addon": 0.6}
_AOV = {"core": 48.0, "premium": 160.0, "addon": 12.0}


@dataclass
class Incident:
    start: str
    filters: dict[str, str] = field(default_factory=dict)  # empty = whole business
    volume_mult: float = 1.0
    price_mult: float = 1.0


def generate_sales(
    start: str = "2026-10-01", days: int = 28, incident: Incident | None = None, seed: int = 0
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=days, freq="D")
    rows = []
    for d in dates:
        weekly = 1.15 if d.dayofweek >= 5 else 1.0
        for r, rw in _REGION.items():
            for c, cw in _CHANNEL.items():
                for p, pw in _PRODUCT.items():
                    lam = 400 * rw * cw * pw * weekly
                    aov = _AOV[p] * rng.normal(1.0, 0.02)
                    if incident and d >= pd.Timestamp(incident.start):
                        seg = {"region": r, "channel": c, "product": p}
                        if all(seg[k] == v for k, v in incident.filters.items()):
                            lam *= incident.volume_mult
                            aov *= incident.price_mult
                    orders = rng.poisson(lam)
                    rows.append((d, r, c, p, orders, round(orders * aov, 2)))
    return pd.DataFrame(rows, columns=["date", "region", "channel", "product", "orders", "revenue"])
