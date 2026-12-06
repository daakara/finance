"""Tests for NVDA evidence display fixes and matched-input Radar/Analytics parity."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient

from analyst_dashboard.analyzers.smart_money import SmartMoneyEngine
from analyst_dashboard.data.market_db import MarketDatabaseEngine
from analyst_dashboard.data.market_price_state import MarketPriceState
from analyst_dashboard.research.sourced_fundamentals.snapshot_bridge import publish_nvda_offline_snapshot
from analyst_dashboard.smart_money.radar_adapter import RadarSmartMoneyAdapter
from api.routes import analytics as analytics_route
from api.routes import screener as screener_route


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


def _seed_disposable_nvda_db(tmp_path) -> tuple[MarketDatabaseEngine, pd.DataFrame, str]:
    db = MarketDatabaseEngine(db_path=str(tmp_path / "market.db"))
    ohlcv = _recent_nvda_ohlcv()
    db.save_daily_candles("NVDA", ohlcv)
    last_date = str(ohlcv.index[-1])[:10]
    publish_nvda_offline_snapshot(db, symbol="NVDA", current_price=150.57, allow_held_publish=True)
    db.save_catalyst(
        "NVDA",
        {
            "company_name": "NVIDIA Corporation",
            "sector": "Semiconductors",
            "primary_drug_trial": "Blackwell GB200",
            "trial_phase": "Ramp",
            "trial_readout_timeline": "Q4 2026",
            "efficacy_summary": "Verified",
            "competitive_edge": "CUDA",
            "upcoming_milestones": [],
        },
    )
    return db, ohlcv, last_date


def _build_verified_nvda_form4_fixture(cutoff_date: str):
    """Build 17 certified filings (16 envelope items, 47 parsed txs, 37 sales = -$972,142,094.95)."""
    per_sale = 972_142_094.95 / 37.0
    txs = []
    for i in range(37):
        txs.append(
            {
                "transaction_id": f"0001696841-26-000016:0001696841:S:{i}",
                "transaction_date": cutoff_date,
                "transaction_code": "S",
                "transaction_type": "Sale (Code S)",
                "total_value_usd": round(per_sale, 2),
                "reporting_owner_name": "Insider Seller",
                "is_derivative": False,
                "is_effective": True,
                "is_open_market_purchase_evidence": False,
                "is_positive_buying_conviction": False,
            }
        )
    for i in range(10):
        txs.append(
            {
                "transaction_id": f"0001696841-26-000016:0001696841:M:{i}",
                "transaction_date": cutoff_date,
                "transaction_code": "M",
                "transaction_type": "Exercise / Conversion (Code M)",
                "total_value_usd": 0.0,
                "reporting_owner_name": "Insider Seller",
                "is_derivative": False,
                "is_effective": True,
                "is_open_market_purchase_evidence": False,
                "is_positive_buying_conviction": False,
            }
        )
    # Fix rounding remainder on first sale so sum == exact -972,142,094.95
    sale_sum = sum(t["total_value_usd"] for t in txs[:37])
    txs[0]["total_value_usd"] = round(txs[0]["total_value_usd"] + (972_142_094.95 - sale_sum), 2)

    items = [
        {
            "accession_number": "0001696841-26-000016",
            "form": "4",
            "filing_date": cutoff_date,
            "acceptance_datetime": f"{cutoff_date}T21:54:28Z",
            "public_availability_at": f"{cutoff_date}T21:54:28Z",
            "has_ledger_public_availability": True,
            "transactions": txs,
            "has_parsed_transaction": True,
        }
    ]
    for idx in range(15):
        items.append(
            {
                "accession_number": f"0001045810-26-{idx:06d}",
                "form": "4",
                "filing_date": cutoff_date,
                "acceptance_datetime": f"{cutoff_date}T21:00:00Z",
                "public_availability_at": f"{cutoff_date}T21:00:00Z",
                "has_ledger_public_availability": True,
                "transactions": [],
                "has_parsed_transaction": True,
            }
        )

    envelope = {
        "symbol": "NVDA",
        "cik": "0001045810",
        "status": "AVAILABLE_WITH_RESULTS",
        "coverage_status": "COMPLETE",
        "certified_watermark": f"{cutoff_date}T23:59:59Z",
        "receipt_inventory_count": 17,
        "is_pipeline_held": False,
        "items": items,
    }
    return envelope, txs


class _StubTicker:
    def __init__(self, symbol: str, df: pd.DataFrame):
        self.symbol = symbol
        self._df = df
        self.info = {"shortName": symbol, "sector": "Technology", "industry": "Semiconductors", "trailingPE": 50.0}

    def history(self, period="1y", interval="1d"):
        return self._df


class _StubHistoryDB:
    def log_trade_recommendation(self, symbol, plan):
        return None

    def get_setup_accuracy_summary(self, symbol):
        return {}


class _StubFredFetcher:
    def get_macro_indicators(self):
        return {
            "yield_curve_10y2y": 0.22,
            "credit_spread": 3.48,
            "vix": 16.5,
        }


def _invoke_analytics(
    db: MarketDatabaseEngine,
    ohlcv: pd.DataFrame,
    sec_envelope: dict,
    *,
    price_state: MarketPriceState,
) -> dict:
    app = FastAPI()
    app.include_router(analytics_route.router, prefix="/api/v1/analytics")
    client = TestClient(app)

    with (
        patch.object(analytics_route, "market_db", db),
        patch.object(analytics_route, "history_db", _StubHistoryDB()),
        patch.object(analytics_route, "fred_fetcher", _StubFredFetcher()),
        patch.object(analytics_route.yf, "Ticker", side_effect=lambda s: _StubTicker(s, ohlcv)),
        patch.object(analytics_route.sec_fetcher, "get_recent_filings_envelope", return_value=sec_envelope),
        patch.object(analytics_route, "resolve_dual_price_state", return_value=price_state),
    ):
        resp = client.get("/api/v1/analytics/NVDA")
    assert resp.status_code == 200, resp.text
    return resp.json()


def _invoke_radar(
    db: MarketDatabaseEngine,
    sec_txs: list,
    monkeypatch,
    *,
    roic_pct: float = 48.5,
    peg_ratio: float = 0.82,
    stage_class: str = "STAGE_4",
) -> dict:
    monkeypatch.setenv("ARX_CONFLUENCE_INTEGRITY_HOLD", "0")
    sm_res = {"status": "VERIFIED", "evidence_state": "VERIFIED", "trades": sec_txs}

    class _StubScannerRunner:
        def get_active_or_latest_snapshot(self):
            return {"status": "UNAVAILABLE", "results": []}

    with (
        patch.object(screener_route, "market_db", db),
        patch.object(
            screener_route,
            "get_shared_macro_snapshot",
            return_value={"yield_curve_10y2y": 0.22, "credit_spread": 3.48, "macroContextId": "macro-test"},
        ),
        patch.object(
            screener_route,
            "compute_canonical_stage_classification",
            return_value=(stage_class, [], False),
        ),
        patch.object(
            screener_route.screener,
            "evaluate_candidates",
            return_value=[
                {
                    "ticker": "NVDA",
                    "company_name": "NVIDIA Corporation",
                    "roic_pct": roic_pct,
                    "peg_ratio": peg_ratio,
                    "gross_margin_pct": 75.0,
                    "expert_model": "Disruptive Rule Breaker",
                }
            ],
        ),
        patch.object(screener_route.vcp_scanner_runner, "get_active_or_latest_snapshot", return_value={"status": "UNAVAILABLE", "results": []}),
        patch.object(screener_route, "get_smart_money_scanner_runner", return_value=_StubScannerRunner()),
        patch.object(screener_route.smart_money_engine, "get_congressional_trades", return_value=[]),
        patch.object(RadarSmartMoneyAdapter, "get_radar_insider_trades", return_value=sm_res),
    ):
        return screener_route.run_screener_get(custom_tickers="NVDA", user_role="LONG_TERM")


def test_nvda_form4_insider_net_flow_and_separate_filing_tx_counts(tmp_path):
    db, ohlcv, last_date = _seed_disposable_nvda_db(tmp_path)
    envelope, _ = _build_verified_nvda_form4_fixture(last_date)

    sm = SmartMoneyEngine.assess_symbol("NVDA", include_curated=False, live_sec=envelope)
    assert sm["filings_count"] == 17
    assert sm["certified_filings_count"] == 17
    assert sm["parsed_transactions_count"] == 47

    close_state = MarketPriceState(
        symbol="NVDA",
        live_spot_price=None,
        live_observed_at=None,
        live_source="NONE",
        live_freshness="UNAVAILABLE",
        analysis_reference_price=150.57,
        analysis_reference_date=last_date,
        analysis_reference_source="COMPLETED_SESSION",
        market_session="CLOSED",
    )
    payload = _invoke_analytics(db, ohlcv, envelope, price_state=close_state)

    sm_pillar = next(p for p in payload["confluence"]["pillars"] if p["pillar"] == "SMART_MONEY_FLOW")
    assert sm_pillar["score"] == 35.0
    assert sm_pillar["status"] == "warning"
    assert "-$972.1M insider net flow" in sm_pillar["detail"]
    assert "-$0.0M" not in sm_pillar["detail"]
    assert "17 certified filings" in sm_pillar["detail"]
    assert "47 parsed transactions" in sm_pillar["detail"]
    assert sm_pillar["insiderNetFlowUsd"] == -972142094.95
    assert sm_pillar["certifiedFilingsCount"] == 17
    assert sm_pillar["parsedTransactionsCount"] == 47

    assert payload["smartMoney"]["filingsCount"] == 17
    assert payload["smartMoney"]["certifiedFilingsCount"] == 17
    assert payload["smartMoney"]["parsedTransactionsCount"] == 47
    assert payload["decisionTrace"]["trace"]["smartMoney"]["certifiedFilingsCount"] == 17
    assert payload["decisionTrace"]["trace"]["smartMoney"]["parsedTransactionsCount"] == 47


def test_verified_10q_fundamentals_only_in_scoring_and_trace(tmp_path, monkeypatch):
    db, ohlcv, last_date = _seed_disposable_nvda_db(tmp_path)
    # Write a newer LIVE_RUNTIME row with different numbers (99/99/90/9)
    db.save_factor_snapshot(
        "NVDA",
        {
            "source": "LIVE_RUNTIME",
            "currentPrice": 150.57,
            "qualityScore": 99,
            "growthScore": 99,
            "valuationScore": 90,
            "piotroskiFScore": 9,
            "compositeFactorScore": 96,
        },
    )

    envelope, txs = _build_verified_nvda_form4_fixture(last_date)
    close_state = MarketPriceState(
        symbol="NVDA",
        live_spot_price=None,
        live_observed_at=None,
        live_source="NONE",
        live_freshness="UNAVAILABLE",
        analysis_reference_price=150.57,
        analysis_reference_date=last_date,
        analysis_reference_source="COMPLETED_SESSION",
        market_session="CLOSED",
    )
    analytics_payload = _invoke_analytics(db, ohlcv, envelope, price_state=close_state)

    trace_fund = analytics_payload["decisionTrace"]["trace"]["fundamentals"]
    assert trace_fund["qualityScore"] == 95
    assert trace_fund["growthScore"] is None
    assert trace_fund["valuationScore"] is None
    assert trace_fund["piotroski"] is None
    assert trace_fund["score"] == 95.0

    # Radar has static catalog roic=48.5 / peg=0.82 but must use verified 10-Q only
    radar_payload = _invoke_radar(db, txs, monkeypatch, roic_pct=48.5, peg_ratio=0.82)
    cand = radar_payload["candidates"][0]
    radar_fund = next(p for p in cand["pillarBreakdown"] if p["pillar"] == "FUNDAMENTAL_SOLVENCY")
    assert radar_fund["score"] == 95.0
    assert radar_fund["status"] == "positive"


def test_matched_input_radar_and_analytics_parity(tmp_path, monkeypatch):
    db, ohlcv, last_date = _seed_disposable_nvda_db(tmp_path)
    envelope, txs = _build_verified_nvda_form4_fixture(last_date)

    close_state = MarketPriceState(
        symbol="NVDA",
        live_spot_price=None,
        live_observed_at=None,
        live_source="NONE",
        live_freshness="UNAVAILABLE",
        analysis_reference_price=150.57,
        analysis_reference_date=last_date,
        analysis_reference_source="COMPLETED_SESSION",
        market_session="CLOSED",
    )
    a_payload = _invoke_analytics(db, ohlcv, envelope, price_state=close_state)
    r_payload = _invoke_radar(db, txs, monkeypatch)
    cand = r_payload["candidates"][0]

    assert cand["verifiedPillarCount"] == a_payload["confluence"]["verifiedPillarCount"] == 4
    assert cand["confluenceScore"] == a_payload["confluence"]["confluenceScore"]

    a_pillars = [(p["pillar"], p["score"], p["status"]) for p in a_payload["confluence"]["pillars"]]
    r_pillars = [(p["pillar"], p["score"], p["status"]) for p in cand["pillarBreakdown"]]
    assert r_pillars == a_pillars

    a_dt = a_payload["decisionTrace"]
    assert cand["decisionState"] == a_dt["decisionState"]
    assert cand["isActionable"] == a_dt["isActionable"] is False
    assert cand["canSizeTrade"] == a_dt["canSizeTrade"] is False
    assert cand["disqualificationReason"] == a_dt["disqualificationReason"]


def test_live_and_daily_close_views_expose_price_basis_and_stop_denominator(tmp_path, monkeypatch):
    db, ohlcv, last_date = _seed_disposable_nvda_db(tmp_path)
    envelope, txs = _build_verified_nvda_form4_fixture(last_date)

    # 1. Live spot Analytics view
    live_state = MarketPriceState(
        symbol="NVDA",
        live_spot_price=155.00,
        live_observed_at=1796421363713,
        live_source="ALPACA_IEX",
        live_freshness="REALTIME",
        analysis_reference_price=150.57,
        analysis_reference_date=last_date,
        analysis_reference_source="COMPLETED_SESSION",
        market_session="REGULAR",
    )
    live_analytics = _invoke_analytics(db, ohlcv, envelope, price_state=live_state)
    assert live_analytics["priceBasis"] == "LIVE_SPOT"
    assert live_analytics["stopDistanceDenominator"] == "PLANNED_ENTRY"
    oe = live_analytics["optimalExecution"]
    assert oe["stop_loss_pct"] == round(((oe["stop_loss"] - oe["planned_entry"]) / oe["planned_entry"]) * 100, 2)

    # 2. Completed-session Analytics view
    close_state = MarketPriceState(
        symbol="NVDA",
        live_spot_price=None,
        live_observed_at=None,
        live_source="NONE",
        live_freshness="UNAVAILABLE",
        analysis_reference_price=150.57,
        analysis_reference_date=last_date,
        analysis_reference_source="COMPLETED_SESSION",
        market_session="CLOSED",
    )
    close_analytics = _invoke_analytics(db, ohlcv, envelope, price_state=close_state)
    assert close_analytics["priceBasis"] == "COMPLETED_SESSION_CLOSE"
    assert close_analytics["stopDistanceDenominator"] == "PLANNED_ENTRY"

    # 3. Radar daily-close view
    radar = _invoke_radar(db, txs, monkeypatch)
    cand = radar["candidates"][0]
    assert cand["priceBasis"] == "DAILY_CLOSE"
    assert cand["stopDistanceDenominator"] == "DAILY_CLOSE"
    assert cand["stopLossPct"] == round(((cand["stopLoss"] - cand["currentPrice"]) / cand["currentPrice"]) * 100, 1)
