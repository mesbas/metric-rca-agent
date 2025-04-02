"""Deterministic analysis tools the agent calls. All math happens here, in code."""

from __future__ import annotations

import numpy as np
import pandas as pd

Period = tuple[str, str]  # inclusive start, inclusive end


class MetricStore:
    """Wraps a fact table of additive metrics. Period values are daily averages,
    so baseline and current windows of different lengths compare fairly."""

    def __init__(self, df: pd.DataFrame, date_col: str = "date"):
        self.df = df.copy()
        self.df[date_col] = pd.to_datetime(self.df[date_col])
        self.date_col = date_col

    def _slice(self, period: Period, filters: dict[str, str] | None) -> pd.DataFrame:
        d = self.df
        mask = (d[self.date_col] >= pd.Timestamp(period[0])) & (d[self.date_col] <= pd.Timestamp(period[1]))
        for k, v in (filters or {}).items():
            mask &= d[k] == v
        return d[mask]

    @staticmethod
    def _days(period: Period) -> int:
        return (pd.Timestamp(period[1]) - pd.Timestamp(period[0])).days + 1

    def total(self, metric: str, period: Period, filters: dict[str, str] | None = None) -> float:
        return float(self._slice(period, filters)[metric].sum()) / self._days(period)

    def breakdown(
        self, metric: str, dim: str, baseline: Period, current: Period, filters: dict[str, str] | None = None
    ) -> pd.DataFrame:
        b = self._slice(baseline, filters).groupby(dim)[metric].sum() / self._days(baseline)
        c = self._slice(current, filters).groupby(dim)[metric].sum() / self._days(current)
        out = pd.DataFrame({"baseline": b, "current": c}).fillna(0.0)
        out["delta"] = out["current"] - out["baseline"]
        out["pct_change"] = np.where(out["baseline"] > 0, out["delta"] / out["baseline"], np.nan)
        total_delta = out["delta"].sum()
        out["share_of_delta"] = out["delta"] / total_delta if total_delta else 0.0
        out["share_of_baseline"] = out["baseline"] / out["baseline"].sum()
        # How much more of the change this segment owns than its size would suggest.
        out["surprise"] = out["share_of_delta"] - out["share_of_baseline"]
        return out.reset_index().rename(columns={dim: "segment"})

    def volume_price(self, baseline: Period, current: Period, filters: dict[str, str] | None = None,
                     volume: str = "orders", value: str = "revenue") -> dict[str, float]:
        o0, o1 = self.total(volume, baseline, filters), self.total(volume, current, filters)
        r0, r1 = self.total(value, baseline, filters), self.total(value, current, filters)
        aov0 = r0 / o0 if o0 else 0.0
        aov1 = r1 / o1 if o1 else 0.0
        return {
            "orders_pct_change": (o1 - o0) / o0 if o0 else float("nan"),
            "aov_pct_change": (aov1 - aov0) / aov0 if aov0 else float("nan"),
            "volume_effect": (o1 - o0) * aov0,
            "price_effect": (aov1 - aov0) * o1,
        }

    def daily(self, metric: str, period: Period, filters: dict[str, str] | None = None) -> pd.Series:
        s = self._slice(period, filters).groupby(self.date_col)[metric].sum()
        return s.reindex(pd.date_range(period[0], period[1], freq="D"), fill_value=0.0)

    @staticmethod
    def change_point(series: pd.Series, min_segment: int = 3) -> pd.Timestamp | None:
        """Single change point that best splits the series into two means."""
        values = series.to_numpy(dtype=float)
        best, best_i = 0.0, None
        for i in range(min_segment, len(values) - min_segment + 1):
            left, right = values[:i], values[i:]
            gain = len(left) * len(right) * (left.mean() - right.mean()) ** 2
            if gain > best:
                best, best_i = gain, i
        return series.index[best_i] if best_i is not None else None
