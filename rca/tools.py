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


def _validate_period(period: Period) -> None:
    """Validate an inclusive date window before it is used in calculations."""
    if len(period) != 2:
        raise ValueError("period must contain an inclusive start and end date")
    start, end = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    if pd.isna(start) or pd.isna(end):
        raise ValueError("period boundaries must be valid dates")
    if start > end:
        raise ValueError("period start must be on or before period end")


def _validate_filters(df: pd.DataFrame, filters: dict[str, str] | None) -> None:
    """Reject unknown filter columns rather than silently hiding a typo."""
    missing = set(filters or {}) - set(df.columns)
    if missing:
        raise KeyError(f"unknown filter column(s): {', '.join(sorted(missing))}")


def _validate_metric(df: pd.DataFrame, metric: str) -> None:
    if metric not in df.columns:
        raise KeyError(f"unknown metric column: {metric}")
    if not pd.api.types.is_numeric_dtype(df[metric]):
        raise TypeError(f"metric column must be numeric: {metric}")


def _store_init_with_validation(self, df: pd.DataFrame, date_col: str = "date") -> None:
    if date_col not in df.columns:
        raise KeyError(f"missing date column: {date_col}")
    copied = df.copy()
    copied[date_col] = pd.to_datetime(copied[date_col], errors="raise")
    if copied[date_col].isna().any():
        raise ValueError("date column cannot contain null values")
    self.df = copied
    self.date_col = date_col


# Replace the original initializer with the validated equivalent while keeping
# the public MetricStore interface unchanged.
MetricStore.__init__ = _store_init_with_validation  # type: ignore[method-assign]


def _slice_with_validation(self, period: Period, filters: dict[str, str] | None) -> pd.DataFrame:
    _validate_period(period)
    _validate_filters(self.df, filters)
    return self.df[
        (self.df[self.date_col] >= pd.Timestamp(period[0]))
        & (self.df[self.date_col] <= pd.Timestamp(period[1]))
        & __import__("functools").reduce(
            lambda mask, item: mask & (self.df[item[0]] == item[1]),
            (filters or {}).items(),
            pd.Series(True, index=self.df.index),
        )
    ]


MetricStore._slice = _slice_with_validation  # type: ignore[method-assign]


def _total_with_validation(self, metric: str, period: Period, filters: dict[str, str] | None = None) -> float:
    _validate_metric(self.df, metric)
    return float(self._slice(period, filters)[metric].sum()) / self._days(period)


MetricStore.total = _total_with_validation  # type: ignore[method-assign]


def _breakdown_with_validation(
    self, metric: str, dim: str, baseline: Period, current: Period,
    filters: dict[str, str] | None = None,
) -> pd.DataFrame:
    _validate_metric(self.df, metric)
    if dim not in self.df.columns:
        raise KeyError(f"unknown breakdown dimension: {dim}")
    if dim == self.date_col:
        raise ValueError("date column cannot be used as a categorical breakdown dimension")
    b = self._slice(baseline, filters).groupby(dim, dropna=False)[metric].sum() / self._days(baseline)
    c = self._slice(current, filters).groupby(dim, dropna=False)[metric].sum() / self._days(current)
    out = pd.DataFrame({"baseline": b, "current": c}).fillna(0.0)
    out["delta"] = out["current"] - out["baseline"]
    out["pct_change"] = np.where(out["baseline"] > 0, out["delta"] / out["baseline"], np.nan)
    total_delta = out["delta"].sum()
    out["share_of_delta"] = out["delta"] / total_delta if total_delta else 0.0
    baseline_total = out["baseline"].sum()
    out["share_of_baseline"] = out["baseline"] / baseline_total if baseline_total else 0.0
    out["surprise"] = out["share_of_delta"] - out["share_of_baseline"]
    return out.reset_index().rename(columns={dim: "segment"})


MetricStore.breakdown = _breakdown_with_validation  # type: ignore[method-assign]


def _volume_price_with_validation(
    self, baseline: Period, current: Period, filters: dict[str, str] | None = None,
    volume: str = "orders", value: str = "revenue",
) -> dict[str, float]:
    for metric in (volume, value):
        _validate_metric(self.df, metric)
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


MetricStore.volume_price = _volume_price_with_validation  # type: ignore[method-assign]


def _daily_with_validation(
    self, metric: str, period: Period, filters: dict[str, str] | None = None,
) -> pd.Series:
    _validate_metric(self.df, metric)
    _validate_period(period)
    s = self._slice(period, filters).groupby(self.date_col)[metric].sum()
    return s.reindex(pd.date_range(period[0], period[1], freq="D"), fill_value=0.0)


MetricStore.daily = _daily_with_validation  # type: ignore[method-assign]


def _change_point_with_validation(series: pd.Series, min_segment: int = 3) -> pd.Timestamp | None:
    if min_segment < 1:
        raise ValueError("min_segment must be at least 1")
    if series.empty or len(series) < 2 * min_segment:
        return None
    values = series.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("change-point series must contain only finite values")
    best_gain, best_index = 0.0, None
    for index in range(min_segment, len(values) - min_segment + 1):
        left, right = values[:index], values[index:]
        gain = len(left) * len(right) * (left.mean() - right.mean()) ** 2
        if gain > best_gain:
            best_gain, best_index = gain, index
    return series.index[best_index] if best_index is not None else None


MetricStore.change_point = staticmethod(_change_point_with_validation)
