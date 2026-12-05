"""Tests for backward-compatible setup validity and stop-out context."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient

from analyst_dashboard.analyzers.decision_hierarchy import DecisionHierarchyEngine
from analyst_dashboard.analyzers.decision_trace import DecisionTraceEngine
from analyst_dashboard.data.market_db import MarketDatabaseEngine
from analyst_dashboard.data.market_price_state import MarketPriceState
from analyst_dashboard.research.sourced_fundamentals.snapshot_bridge import publish_nvda_offline_snapshot
from api.routes import analytics as analytics_route


def _recent_nvda_ohlcv() -> pd.DataFrame:
    end = datetime.now(timezone.utc).date()
    dates = pd.bdate_range(end=end, periods=252)
    closes = np.linspace(195.0, 150.57, len(dates))
    return pd.DataFrame(
        {
            "Open": closes * 1.005,
            "High": closes * 1.015,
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
        return _recent_nvda_ohlcv()


class _StubHistoryDB:
    def log_trade_recommendation(self, symbol, plan):
        return None

    def get_setup_accuracy_summary(self, symbol):
        return {}


class _StubFredFetcher:
    def get_macro_indicators(self):
        return {}


def test_live_nvda_delayed_quote_breach_not_shown_as_position_stop_out(tmp_path):
    db = MarketDatabaseEngine(db_path=str(tmp_path / "market.db"))
    publish_nvda_offline_snapshot(db, symbol="NVDA", current_price=150.57, allow_held_publish=True)

    delayed_price_state = MarketPriceState(
        symbol="NVDA",
        live_spot_price=136.52,
        live_observed_at=1796421363713,
        live_source="ALPACA_IEX",
        live_freshness="DELAYED",
        analysis_reference_price=150.57,
        analysis_reference_date="2026-12-03",
        analysis_reference_source="COMPLETED_SESSION",
        market_session="CLOSED",
    )
    held_sec = {
        "symbol": "NVDA",
        "cik": "0001045810",
        "is_pipeline_held": True,
        "availability_status": "CONFIGURATION_BLOCKED",
        "availability_reason": "SOURCE_NOT_INGESTED",
        "filings": [],
        "total_filings": 0,
    }

    app = FastAPI()
    app.include_router(analytics_route.router, prefix="/api/v1/analytics")
    client = TestClient(app)

    with (
        patch.object(analytics_route, "market_db", db),
        patch.object(analytics_route, "history_db", _StubHistoryDB()),
        patch.object(analytics_route, "fred_fetcher", _StubFredFetcher()),
        patch.object(analytics_route.yf, "Ticker", side_effect=_StubTicker),
        patch.object(analytics_route.sec_fetcher, "get_recent_filings_envelope", return_value=held_sec),
        patch.object(analytics_route, "resolve_dual_price_state", return_value=delayed_price_state),
    ):
        resp = client.get("/api/v1/analytics/NVDA")

    assert resp.status_code == 200, resp.text
    payload = resp.json()
    dt = payload["decisionTrace"]

    assert payload["optimalExecution"]["execution_status"] == "STOPPED_OUT"
    assert dt["decisionState"] == "VALID_SETUP"
    assert dt["isActionable"] is False
    assert dt["canSizeTrade"] is False
    assert dt["setupValid"] is False
    assert dt["setupValidity"] == "DEFERRED_DELAYED_QUOTE"
    assert dt["stopOutScope"] == "DELAYED_QUOTE"
    assert "Stopped Out" not in dt["decisionStateLabel"]
    assert "Valid Setup" not in dt["decisionStateLabel"]
    assert dt["decisionStateLabel"] == "Below Invalidation — Delayed Quote"


def test_confirmed_setup_breach_and_tracked_position_stop_out():
    def _run_trace(*, stage_phase: str, has_active_position: bool):
        return DecisionTraceEngine.build_decision_trace(
            symbol="NVDA",
            current_price=145.0,
            candles=[{"time": "2026-12-03", "close": 145.0}] * 252,
            freshness={"status": "FRESH", "providerSource": "alpaca"},
            technicals={"stage_phase": stage_phase, "rsi_14": 48.0},
            confluence={"confluenceScore": 80.0, "verifiedPillarCount": 3, "pillars": []},
            factor_scores={"qualityScore": 95},
            optimal_execution={
                "execution_status": "STOPPED_OUT",
                "stage_phase": stage_phase,
                "risk_reward_ratio": 2.5,
                "live_freshness": "REALTIME",
                "market_session": "REGULAR",
                "has_active_position": has_active_position,
            },
            fundamental_provenance={"isVerified": True, "evidenceStatus": "VERIFIED"},
        )

    # 1. Confirmed setup breach (REALTIME quote on Stage 2 candidate, no active position)
    setup_breach = _run_trace(stage_phase="Stage 2", has_active_position=False)
    assert setup_breach["decisionState"] == "VALID_SETUP"
    assert setup_breach["isActionable"] is False
    assert setup_breach["canSizeTrade"] is False
    assert setup_breach["setupValid"] is False
    assert setup_breach["setupValidity"] == "SETUP_BREACHED"
    assert setup_breach["stopOutScope"] == "CONFIRMED_SETUP_BREACH"
    assert setup_breach["decisionStateLabel"] == "Setup Invalidated — Below Invalidation"

    # 2. Tracked position stop-out (explicit active position + REALTIME quote)
    pos_stop = _run_trace(stage_phase="Stage 2", has_active_position=True)
    assert pos_stop["decisionState"] == "VALID_SETUP"
    assert pos_stop["isActionable"] is False
    assert pos_stop["canSizeTrade"] is False
    assert pos_stop["setupValid"] is False
    assert pos_stop["setupValidity"] == "POSITION_STOPPED_OUT"
    assert pos_stop["stopOutScope"] == "TRACKED_POSITION"
    assert pos_stop["decisionStateLabel"] == "Setup Invalidated — Stopped Out"

    # 3. Hypothetical Stage 4 breach (REALTIME quote, no active position)
    hyp_breach = _run_trace(stage_phase="Stage 4 Markdown", has_active_position=False)
    assert hyp_breach["decisionState"] == "VALID_SETUP"
    assert hyp_breach["isActionable"] is False
    assert hyp_breach["setupValid"] is False
    assert hyp_breach["stopOutScope"] == "HYPOTHETICAL_SETUP"
    assert "Stopped Out" not in hyp_breach["decisionStateLabel"]


def test_non_breach_actionable_setup_exposes_setup_valid():
    trace = DecisionTraceEngine.build_decision_trace(
        symbol="NVDA",
        current_price=160.0,
        candles=[{"time": "2026-12-03", "close": 160.0}] * 60,
        freshness={"status": "FRESH", "providerSource": "alpaca"},
        technicals={"stage_phase": "Stage 2", "rsi_14": 55.0},
        confluence={"confluenceScore": 82.0, "verifiedPillarCount": 3, "pillars": []},
        factor_scores={"qualityScore": 95},
        optimal_execution={
            "execution_status": "IN_BUY_ZONE",
            "stage_phase": "Stage 2",
            "risk_reward_ratio": 2.5,
            "live_freshness": "REALTIME",
            "market_session": "REGULAR",
            "has_active_position": False,
        },
        fundamental_provenance={"isVerified": True, "evidenceStatus": "VERIFIED"},
    )
    assert trace["decisionState"] == "ACTIONABLE_SETUP"
    assert trace["isActionable"] is True
    assert trace["setupValid"] is True
    assert trace["setupValidity"] == "VALID"
    assert trace["stopOutScope"] == "NONE"
