"""The root-cause agent loop.

1. Measure the change. Stop if it's within noise.
2. Drill down: at each step, break the current scope down by every remaining
   dimension and pick the segment that owns far more of the change than its
   size would suggest. Stop when no segment stands out (the change is diffuse).
3. Decompose the isolated segment into volume vs. price effects.
4. Find when it started (change-point on the daily series).
5. Self-check: how much of the total change does the finding explain, and is
   the rest of the business flat?
Every tool call is recorded in the trace, so the conclusion can be audited.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .tools import MetricStore, Period


@dataclass
class Step:
    tool: str
    args: dict
    observation: str


@dataclass
class Finding:
    dimension: str
    segment: str
    pct_change: float
    share_of_scope_delta: float
    share_of_total_delta: float
    surprise: float


@dataclass
class RCAReport:
    metric: str
    baseline: Period
    current: Period
    baseline_value: float
    current_value: float
    findings: list[Finding] = field(default_factory=list)
    decomposition: dict | None = None
    onset: str | None = None
    checks: dict = field(default_factory=dict)
    conclusion: str = ""
    trace: list[Step] = field(default_factory=list)

    @property
    def pct_change(self) -> float:
        return (self.current_value - self.baseline_value) / self.baseline_value

    @property
    def scope(self) -> dict[str, str]:
        return {f.dimension: f.segment for f in self.findings}

    def to_markdown(self) -> str:
        lines = [
            f"# Why did `{self.metric}` move?",
            "",
            f"**{self.metric}** went from {self.baseline_value:,.0f}/day ({self.baseline[0]} to {self.baseline[1]}) "
            f"to {self.current_value:,.0f}/day ({self.current[0]} to {self.current[1]}), **{self.pct_change:+.1%}**.",
            "",
            f"**Conclusion:** {self.conclusion}",
        ]
        if self.findings:
            lines += ["", "## Drill-down", "", "| Step | Dimension | Segment | Segment change | Share of total change |", "|---|---|---|---|---|"]
            for i, f in enumerate(self.findings, 1):
                lines.append(f"| {i} | {f.dimension} | {f.segment} | {f.pct_change:+.1%} | {f.share_of_total_delta:.0%} |")
        if self.decomposition:
            d = self.decomposition
            lines += [
                "",
                "## Volume vs. price",
                "",
                f"- Orders: {d['orders_pct_change']:+.1%}, average order value: {d['aov_pct_change']:+.1%}",
                f"- Volume effect: {d['volume_effect']:+,.0f}/day, price effect: {d['price_effect']:+,.0f}/day",
            ]
        if self.onset:
            lines += ["", f"**Onset:** around {self.onset}"]
        if self.checks:
            lines += ["", "## Self-checks", ""]
            for k, v in self.checks.items():
                fmt = f"{v:.0%}" if "share" in k else f"{v:+.1%}"
                lines.append(f"- {k.replace('_', ' ')}: {fmt}")
        lines += ["", "## Agent trace", ""]
        lines += [f"{i}. `{s.tool}({', '.join(f'{k}={v}' for k, v in s.args.items())})`: {s.observation}" for i, s in enumerate(self.trace, 1)]
        return "\n".join(lines) + "\n"


class RCAAgent:
    def __init__(
        self,
        store: MetricStore,
        dimensions: list[str],
        min_change: float = 0.03,
        min_surprise: float = 0.15,
        max_depth: int = 3,
    ):
        self.store = store
        self.dimensions = list(dimensions)
        self.min_change = min_change
        self.min_surprise = min_surprise
        self.max_depth = max_depth

    def run(self, metric: str, baseline: Period, current: Period) -> RCAReport:
        s = self.store
        b, c = s.total(metric, baseline), s.total(metric, current)
        report = RCAReport(metric, baseline, current, b, c)
        report.trace.append(Step("total", {"metric": metric}, f"{b:,.0f}/day -> {c:,.0f}/day ({report.pct_change:+.1%})"))

        if abs(report.pct_change) < self.min_change:
            report.conclusion = f"No significant change: {report.pct_change:+.1%} is within the ±{self.min_change:.0%} noise band."
            return report

        total_delta = c - b
        filters: dict[str, str] = {}
        remaining = list(self.dimensions)

        while remaining and len(report.findings) < self.max_depth:
            candidates = []
            for dim in remaining:
                bd = s.breakdown(metric, dim, baseline, current, filters)
                top = bd.sort_values("surprise", ascending=False).iloc[0]
                candidates.append((float(top["surprise"]), dim, top))
                report.trace.append(
                    Step(
                        "breakdown",
                        {"dim": dim, "filters": dict(filters) or "{}"},
                        f"top segment {top['segment']} owns {top['share_of_delta']:.0%} of the change "
                        f"vs {top['share_of_baseline']:.0%} of volume ({top['pct_change']:+.1%})",
                    )
                )
            surprise, dim, top = max(candidates, key=lambda t: t[0])
            if surprise < self.min_surprise:
                report.trace.append(
                    Step("decide", {"best_surprise": round(surprise, 3)}, "no segment stands out; change is spread across this scope")
                )
                break
            filters[dim] = str(top["segment"])
            remaining.remove(dim)
            report.findings.append(
                Finding(
                    dimension=dim,
                    segment=str(top["segment"]),
                    pct_change=float(top["pct_change"]),
                    share_of_scope_delta=float(top["share_of_delta"]),
                    share_of_total_delta=float(top["delta"] / total_delta),
                    surprise=surprise,
                )
            )
            report.trace.append(Step("decide", {"drill_into": f"{dim}={top['segment']}"}, f"surprise {surprise:.2f} >= {self.min_surprise}"))

        if metric == "revenue":
            report.decomposition = s.volume_price(baseline, current, filters or None)
            report.trace.append(
                Step(
                    "volume_price",
                    {"filters": dict(filters) or "{}"},
                    f"orders {report.decomposition['orders_pct_change']:+.1%}, AOV {report.decomposition['aov_pct_change']:+.1%}",
                )
            )

        series = pd.concat([s.daily(metric, baseline, filters or None), s.daily(metric, current, filters or None)])
        series = series[~series.index.duplicated()]
        cp = s.change_point(series)
        report.onset = cp.date().isoformat() if cp is not None else None
        report.trace.append(Step("change_point", {"filters": dict(filters) or "{}"}, f"onset {report.onset}"))

        self._self_check(report, metric, filters, total_delta)
        report.conclusion = self._conclude(report)
        return report

    def _self_check(self, report: RCAReport, metric: str, filters: dict[str, str], total_delta: float) -> None:
        if not filters:
            report.checks["explained_share_of_change"] = 1.0
            return
        s = self.store
        b_scope, c_scope = s.total(metric, report.baseline, filters), s.total(metric, report.current, filters)
        rest_b, rest_c = report.baseline_value - b_scope, report.current_value - c_scope
        report.checks["explained_share_of_change"] = (c_scope - b_scope) / total_delta
        report.checks["rest_of_business_change"] = (rest_c - rest_b) / rest_b if rest_b else 0.0
        report.trace.append(
            Step(
                "self_check",
                {"scope": dict(filters)},
                f"scope explains {report.checks['explained_share_of_change']:.0%}; "
                f"rest of business {report.checks['rest_of_business_change']:+.1%}",
            )
        )

    def _conclude(self, r: RCAReport) -> str:
        direction = "drop" if r.pct_change < 0 else "increase"
        if not r.findings:
            driver = ""
            if r.decomposition:
                d = r.decomposition
                driver = " driven mainly by " + ("order volume" if abs(d["volume_effect"]) >= abs(d["price_effect"]) else "average order value")
            return f"The {abs(r.pct_change):.1%} {direction} is broad-based across segments{driver}, starting around {r.onset}."
        scope = " / ".join(f"{f.dimension}={f.segment}" for f in r.findings)
        explained = r.checks.get("explained_share_of_change", 0)
        driver = ""
        if r.decomposition:
            d = r.decomposition
            driver = (
                f", driven by order volume ({d['orders_pct_change']:+.1%})"
                if abs(d["volume_effect"]) >= abs(d["price_effect"])
                else f", driven by average order value ({d['aov_pct_change']:+.1%})"
            )
        rest = r.checks.get("rest_of_business_change")
        rest_txt = f" (the rest of the business moved {rest:+.1%})" if rest is not None else ""
        return (
            f"{scope} accounts for {explained:.0%} of the {abs(r.pct_change):.1%} {direction}{rest_txt}{driver}, "
            f"starting around {r.onset}."
        )
