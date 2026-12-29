"""Integrity tests verifying committed experimental CSVs, figures, and dashboard budget."""

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


@pytest.mark.skipif(not (REPORTS / "summary.json").exists(), reason="Full report artifacts not yet generated")
def test_reports_csvs_and_json_consistent():
    meta = json.loads((REPORTS / "summary.json").read_text(encoding="utf-8"))
    assert meta["mode"] == "full"
    expected_csvs = [
        "ruin_ground_truth.csv",
        "rare_event_is.csv",
        "treaty_benchmark.csv",
        "stackelberg_curve.csv",
        "estimation_censoring.csv",
        "stress_climate.csv",
        "stress_overdisp.csv",
        "stress_counterparty.csv",
        "layer_fragmentation.csv",
        "cpp_benchmark.csv",
    ]
    for name in expected_csvs:
        path = REPORTS / name
        assert path.exists(), f"Missing {path}"
        df = pd.read_csv(path)
        assert len(df) > 0, f"Empty {path}"

    # Verify at least 3 high-res PNG figures exist and are non-trivial
    figs = sorted((REPORTS / "figures").glob("*.png"))
    assert len(figs) >= 6
    for fig in figs:
        assert fig.stat().st_size > 20_000, f"Suspiciously small figure: {fig}"

    # Verify dashboard budget (< 300 KB) and Plotly CDN usage
    dash = ROOT / "dashboard" / "index.html"
    assert dash.exists()
    size = dash.stat().st_size
    assert size < 300_000, f"Dashboard too large: {size} bytes"
    html = dash.read_text(encoding="utf-8")
    assert "cdn.plot.ly" in html
