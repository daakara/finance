"""Tests for NVDA-only retained 10-Q -> MarketDatabaseEngine snapshot bridge."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from analyst_dashboard.data.market_db import MarketDatabaseEngine
from analyst_dashboard.provenance.evidence_contract import evaluate_factor_provenance
from analyst_dashboard.research.sourced_fundamentals.offline_reader import HOLDING_CODE_DEFAULT
from analyst_dashboard.research.sourced_fundamentals.snapshot_bridge import (
    build_nvda_offline_factor_snapshot,
    publish_nvda_offline_snapshot,
)
from api.routes import analytics as analytics_route


def _synthetic_ohlcv() -> pd.DataFrame:
    dates = pd.date_range("2025-12-01", periods=252, freq="B")
    rng = np.random.default_rng(7)
    closes = 135.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.015, size=len(dates)))
    return pd.DataFrame(
        {
            "Open": closes * 0.995,
            "High": closes * 1.01,
            "Low": closes * 0.99,
            "Close": closes,
            "Volume": np.full(len(dates), 45_000_000.0),
        },
        index=dates,
    )


class _StubTicker:
    def __init__(self, symbol: str):
        self.symbol = symbol
        self.info = {"shortName": symbol, "sector": "Technology", "industry": "Semiconductors"}

    def history(self, period="1y", interval="1d"):
        return _synthetic_ohlcv()


class _StubHistoryDB:
    def log_trade_recommendation(self, symbol, plan):
        return None

    def get_setup_accuracy_summary(self, symbol):
        return {}


class _StubFredFetcher:
    def get_macro_indicators(self):
        return {}


def _get_fundamentals_pillar(payload: dict) -> dict:
    for p in payload["confluence"]["pillars"]:
        if p.get("pillar") == "FUNDAMENTAL_SOLVENCY":
            return p
    raise AssertionError(f"FUNDAMENTAL_SOLVENCY pillar not found in {payload['confluence']['pillars']}")


def _invoke_real_analytics_route(disposable_db: MarketDatabaseEngine) -> dict:
    app = FastAPI()
    app.include_router(analytics_route.router, prefix="/api/v1/analytics")
    client = TestClient(app)

    held_sec = {
        "symbol": "NVDA",
        "cik": "0001045810",
        "is_pipeline_held": True,
        "availability_status": "CONFIGURATION_BLOCKED",
        "availability_reason": "SOURCE_NOT_INGESTED",
        "filings": [],
        "total_filings": 0,
    }

    with (
        patch.object(analytics_route, "market_db", disposable_db),
        patch.object(analytics_route, "history_db", _StubHistoryDB()),
        patch.object(analytics_route, "fred_fetcher", _StubFredFetcher()),
        patch.object(analytics_route.yf, "Ticker", side_effect=_StubTicker),
        patch.object(analytics_route.sec_fetcher, "get_recent_filings_envelope", return_value=held_sec),
    ):
        resp = client.get("/api/v1/analytics/NVDA")
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_retained_10q_supports_pillar_and_preserves_hold(tmp_path, monkeypatch):
    monkeypatch.delenv("ARX_NVDA_SEC_FUNDAMENTALS_PUBLISH", raising=False)
    db = MarketDatabaseEngine(db_path=str(tmp_path / "market.db"))

    # Hold is preserved by default
    held = publish_nvda_offline_snapshot(db, symbol="NVDA")
    assert held["published"] is False
    assert held["holdingCode"] == HOLDING_CODE_DEFAULT
    assert db.get_factor_snapshot("NVDA") is None

    # Non-NVDA rejected
    with pytest.raises(ValueError, match="NVDA-only"):
        publish_nvda_offline_snapshot(db, symbol="AAPL", allow_held_publish=True)

    # Retained 10-Q snapshot carries all required lineage and pillar metrics
    snap = build_nvda_offline_factor_snapshot(current_price=150.57)
    assert snap["source"] == "sec_10q"
    assert snap["accession_number"] == "0001045810-26-000075"
    assert snap["period_end"] == "2026-07-26"
    assert snap["filing_date"] == "2026-08-26"
    assert snap["acceptance_datetime"] == "2026-08-26T20:36:00.000Z"
    assert snap["available_from"] == "2026-08-26T20:36:00.000Z"
    assert snap["scoringHeld"] is True
    assert snap["holdingCode"] == HOLDING_CODE_DEFAULT
    assert snap["qualityScore"] >= 80
    assert snap["pillarSupportedMetrics"]["roic_pct"] > 0


def test_real_route_prefers_filing_backed_over_newer_live_runtime(tmp_path):
    db = MarketDatabaseEngine(db_path=str(tmp_path / "market.db"))
    pub = publish_nvda_offline_snapshot(db, symbol="NVDA", current_price=150.57, allow_held_publish=True)
    assert pub["published"] is True

    # Write a newer LIVE_RUNTIME row after the filing-backed row
    db.save_factor_snapshot(
        "NVDA",
        {
            "source": "LIVE_RUNTIME",
            "currentPrice": 151.00,
            "growthScore": 99,
            "qualityScore": 99,
            "valuationScore": 90,
            "compositeFactorScore": 82,
        },
    )

    payload = _invoke_real_analytics_route(db)

    # Route itself also calls save_factor_snapshot (LIVE_RUNTIME); filing-backed row must still win
    selected = db.get_factor_snapshot("NVDA")
    assert selected is not None
    assert selected["source"] == "sec_10q"
    assert selected["accession_number"] == "0001045810-26-000075"
    assert selected["period_end"] == "2026-07-26"
    assert selected["filing_date"] == "2026-08-26"
    assert selected["acceptance_datetime"] == "2026-08-26T20:36:00.000Z"
    assert selected["available_from"] == "2026-08-26T20:36:00.000Z"

    fund_prov = payload["confluence"]["fundamentalProvenance"]
    assert fund_prov["isVerified"] is True
    assert fund_prov["disqualificationReason"] is None
    assert fund_prov["missingEvidenceFields"] == []

    fund_pillar = _get_fundamentals_pillar(payload)
    assert fund_pillar["status"] != "unverified"
    assert fund_pillar["score"] > 0

    # Fundamentals disqualification cleared; remaining gates are non-fundamental (e.g. Smart Money / setup)
    verdict_reason = payload.get("decisionTrace", {}).get("disqualificationReason") or ""
    assert "Unverified fundamental disclosures" not in verdict_reason
    assert "Financial evidence not integrated" not in verdict_reason


def test_missing_lineage_and_ineligible_dates_stay_unverified(tmp_path):
    # 1. Missing lineage (source without dates)
    db_missing = MarketDatabaseEngine(db_path=str(tmp_path / "missing.db"))
    db_missing.save_factor_snapshot(
        "NVDA",
        {
            "source": "sec_10q",
            "point_in_time_status": "POINT_IN_TIME",
            "qualityScore": 95,
        },
    )
    payload_missing = _invoke_real_analytics_route(db_missing)
    assert payload_missing["confluence"]["fundamentalProvenance"]["isVerified"] is False
    assert payload_missing["confluence"]["fundamentalProvenance"]["disqualificationReason"] is not None
    assert _get_fundamentals_pillar(payload_missing)["status"] == "unverified"

    # 2. Ineligible future date
    db_future = MarketDatabaseEngine(db_path=str(tmp_path / "future.db"))
    future_date = (datetime.now(timezone.utc) + timedelta(days=30)).strftime("%Y-%m-%d")
    db_future.save_factor_snapshot(
        "NVDA",
        {
            "source": "sec_10q",
            "accession_number": "0001045810-99-000001",
            "period_end": future_date,
            "filing_date": future_date,
            "acceptance_datetime": f"{future_date}T20:00:00Z",
            "available_from": f"{future_date}T20:00:00Z",
            "point_in_time_status": "POINT_IN_TIME",
            "qualityScore": 95,
        },
    )
    payload_future = _invoke_real_analytics_route(db_future)
    assert payload_future["confluence"]["fundamentalProvenance"]["isVerified"] is False
    assert payload_future["confluence"]["fundamentalProvenance"]["freshnessStatus"] == "INVALID_FUTURE_DATE"
    assert _get_fundamentals_pillar(payload_future)["status"] == "unverified"

    # 3. Stale date (> 450 days)
    stale_prov = evaluate_factor_provenance(
        {
            "source": "sec_10q",
            "filing_date": "2020-01-01",
            "period_end": "2019-12-31",
            "acceptance_datetime": "2020-01-01T20:00:00Z",
            "available_from": "2020-01-01T20:00:00Z",
        },
        "NVDA",
        asset_class="EQUITY",
    )
    assert stale_prov["isVerified"] is False
    assert stale_prov["isStale"] is True


def test_selector_preserves_other_tickers_and_historical_reads(tmp_path):
    db = MarketDatabaseEngine(db_path=str(tmp_path / "selector.db"))

    # 1. Other ticker with CURRENT_ONLY only -> live returns latest, historical returns None
    db.save_factor_snapshot(
        "MSFT",
        {
            "source": "LIVE_RUNTIME",
            "point_in_time_status": "CURRENT_ONLY",
            "qualityScore": 88,
        },
    )
    msft_live = db.get_factor_snapshot("MSFT")
    assert msft_live is not None
    assert msft_live["source"] == "LIVE_RUNTIME"
    assert db.get_factor_snapshot("MSFT", evaluation_timestamp="2026-09-01T00:00:00Z") is None

    # 2. Other ticker with POINT_IN_TIME sec_10k + newer LIVE_RUNTIME -> historical & live PIT intact
    db.save_factor_snapshot(
        "AAPL",
        {
            "source": "sec_10k",
            "accession_number": "0000320193-26-000010",
            "as_of_date": "2026-01-31",
            "period_end": "2026-01-31",
            "filing_date": "2026-02-18",
            "acceptance_datetime": "2026-02-18T16:05:22Z",
            "available_from": "2026-02-18T16:05:22Z",
            "point_in_time_status": "POINT_IN_TIME",
            "qualityScore": 92,
        },
    )
    db.save_factor_snapshot(
        "AAPL",
        {
            "source": "LIVE_RUNTIME",
            "qualityScore": 50,
        },
    )
    assert db.get_factor_snapshot("AAPL")["source"] == "sec_10k"
    assert db.get_factor_snapshot("AAPL", evaluation_timestamp="2026-02-18T16:05:21Z") is None
    assert db.get_factor_snapshot("AAPL", evaluation_timestamp="2026-02-18T16:05:22Z")["source"] == "sec_10k"

    # 3. NVDA historical read respects acceptance_datetime cutoff
    publish_nvda_offline_snapshot(db, symbol="NVDA", current_price=150.57, allow_held_publish=True)
    assert db.get_factor_snapshot("NVDA", evaluation_timestamp="2026-08-26T20:35:59Z") is None
    nvda_pit = db.get_factor_snapshot("NVDA", evaluation_timestamp="2026-08-26T20:36:00Z")
    assert nvda_pit is not None
    assert nvda_pit["accession_number"] == "0001045810-26-000075"


def test_stale_filing_backed_row_alongside_valid_evidence(tmp_path):
    # Case A: Stale filing-backed row alongside newer LIVE_RUNTIME -> stays STALE / unverified
    db_stale = MarketDatabaseEngine(db_path=str(tmp_path / "stale_plus_live.db"))
    db_stale.save_factor_snapshot(
        "NVDA",
        {
            "source": "sec_10k",
            "accession_number": "0001045810-20-000010",
            "as_of_date": "2019-12-31",
            "period_end": "2019-12-31",
            "filing_date": "2020-01-01",
            "acceptance_datetime": "2020-01-01T20:00:00Z",
            "available_from": "2020-01-01T20:00:00Z",
            "point_in_time_status": "POINT_IN_TIME",
            "qualityScore": 90,
        },
    )
    db_stale.save_factor_snapshot(
        "NVDA",
        {
            "source": "LIVE_RUNTIME",
            "currentPrice": 150.0,
            "qualityScore": 99,
            "compositeFactorScore": 85,
        },
    )
    payload_stale = _invoke_real_analytics_route(db_stale)
    assert db_stale.get_factor_snapshot("NVDA")["accession_number"] == "0001045810-20-000010"
    assert payload_stale["confluence"]["fundamentalProvenance"]["isVerified"] is False
    assert payload_stale["confluence"]["fundamentalProvenance"]["isStale"] is True
    assert _get_fundamentals_pillar(payload_stale)["status"] == "unverified"

    # Case B: Stale filing-backed row followed by valid retained 10-Q -> selects valid 10-Q and verifies
    publish_nvda_offline_snapshot(db_stale, symbol="NVDA", current_price=150.57, allow_held_publish=True)
    payload_valid = _invoke_real_analytics_route(db_stale)
    assert db_stale.get_factor_snapshot("NVDA")["accession_number"] == "0001045810-26-000075"
    assert payload_valid["confluence"]["fundamentalProvenance"]["isVerified"] is True
    assert payload_valid["confluence"]["fundamentalProvenance"]["isStale"] is False
    assert payload_valid["confluence"]["fundamentalProvenance"]["disqualificationReason"] is None
    assert _get_fundamentals_pillar(payload_valid)["status"] != "unverified"
