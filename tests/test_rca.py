import pandas as pd
import pytest

from rca import MetricStore, RCAAgent
from rca.data import DIMENSIONS, Incident, generate_sales

BASE = ("2026-10-01", "2026-10-14")
CUR = ("2026-10-15", "2026-10-28")


def run(incident=None, metric="revenue", seed=0):
    df = generate_sales(incident=incident, seed=seed)
    return RCAAgent(MetricStore(df), DIMENSIONS).run(metric, BASE, CUR)


def test_no_incident_reports_no_significant_change():
    r = run()
    assert not r.findings
    assert "No significant change" in r.conclusion


def test_localized_volume_drop_is_isolated():
    r = run(Incident("2026-10-18", {"region": "APAC", "channel": "app"}, volume_mult=0.4))
    assert r.scope == {"region": "APAC", "channel": "app"}
    assert r.checks["explained_share_of_change"] > 0.8
    assert abs(r.checks["rest_of_business_change"]) < 0.03
    assert abs(r.decomposition["volume_effect"]) > abs(r.decomposition["price_effect"])


def test_onset_detected_near_true_start():
    r = run(Incident("2026-10-18", {"region": "APAC", "channel": "app"}, volume_mult=0.4))
    assert abs((pd.Timestamp(r.onset) - pd.Timestamp("2026-10-18")).days) <= 1


def test_price_drop_attributed_to_aov():
    r = run(Incident("2026-10-15", {"product": "premium"}, price_mult=0.7))
    assert r.scope.get("product") == "premium"
    assert abs(r.decomposition["price_effect"]) > abs(r.decomposition["volume_effect"])
    assert "average order value" in r.conclusion


def test_broad_based_drop_is_not_pinned_on_one_segment():
    r = run(Incident("2026-10-15", {}, volume_mult=0.85))
    assert not r.findings
    assert "broad-based" in r.conclusion


def test_increase_is_handled():
    r = run(Incident("2026-10-15", {"region": "LATAM", "channel": "web"}, volume_mult=2.5))
    assert r.pct_change > 0
    assert r.scope.get("region") == "LATAM" and r.scope.get("channel") == "web"


def test_breakdown_shares_sum_to_one():
    df = generate_sales(incident=Incident("2026-10-15", {"region": "NA"}, volume_mult=0.7))
    bd = MetricStore(df).breakdown("revenue", "region", BASE, CUR)
    assert bd["share_of_delta"].sum() == pytest.approx(1.0)
    assert bd["share_of_baseline"].sum() == pytest.approx(1.0)


def test_report_markdown_contains_trace():
    md = run(Incident("2026-10-18", {"region": "APAC", "channel": "app"}, volume_mult=0.4)).to_markdown()
    assert "## Agent trace" in md and "breakdown(" in md and "self_check(" in md
