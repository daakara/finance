"""Tests for NVDA evidence display fixes and matched-input Radar/Analytics parity."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient

from analyst_dashboard.analyzers.smart_money import SmartMoneyEngine
from analyst_dashboard.data.market_db import MarketDatabase, MarketDatabaseEngine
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
    """Build NVDA fixture distinguishing 16 receipt-certified filings, 17 cached filings, and 47 parsed txs."""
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

    # Distribute the 47 transactions across the 16 receipt-certified filings (each filing >= 1 parsed tx)
    tx_groups = [txs[:32]] + [[txs[32 + idx]] for idx in range(15)]
    receipt_accs = ["0001696841-26-000016"] + [f"0001045810-26-{idx:06d}" for idx in range(15)]
    certified_items = []
    for acc, grp in zip(receipt_accs, tx_groups):
        certified_items.append(
            {
                "accession_number": acc,
                "form": "4",
                "filing_date": cutoff_date,
                "acceptance_datetime": f"{cutoff_date}T21:54:28Z",
                "public_availability_at": f"{cutoff_date}T21:54:28Z",
                "has_ledger_public_availability": True,
                "transactions": grp,
                "has_parsed_transaction": True,
            }
        )

    # Cached envelope contains 17 filings (the 16 receipt-certified filings + 1 uncertified cached filing)
    uncertified_extra = {
        "accession_number": "0001045810-26-999999",
        "form": "4",
        "filing_date": cutoff_date,
        "acceptance_datetime": f"{cutoff_date}T22:10:00Z",
        "public_availability_at": f"{cutoff_date}T22:10:00Z",
        "has_ledger_public_availability": True,
        "transactions": [
            {
                "transaction_id": "0001045810-26-999999:0001045810:S:0",
                "transaction_date": cutoff_date,
                "transaction_code": "S",
                "transaction_type": "Sale (Code S)",
                "total_value_usd": 123_456.0,
                "reporting_owner_name": "Out Of Window Seller",
                "is_derivative": False,
                "is_effective": True,
                "is_open_market_purchase_evidence": False,
                "is_positive_buying_conviction": False,
            }
        ],
        "has_parsed_transaction": True,
    }

    cached_envelope = {
        "symbol": "NVDA",
        "cik": "0001045810",
        "status": "AVAILABLE_WITH_RESULTS",
        "coverage_status": "COMPLETE",
        "certified_watermark": f"{cutoff_date}T23:59:59Z",
        "filings_count": 17,
        "receipt_inventory_count": 16,
        "receipt_accession_inventory": receipt_accs,
        "is_pipeline_held": True,
        "items": certified_items + [uncertified_extra],
    }
    shadow_envelope = {
        "symbol": "NVDA",
        "cik": "0001045810",
        "status": "AVAILABLE_WITH_RESULTS",
        "coverage_status": "COMPLETE",
        "certified_watermark": f"{cutoff_date}T23:59:59Z",
        "filings_count": 16,
        "receipt_inventory_count": 16,
        "receipt_accession_inventory": receipt_accs,
        "is_pipeline_held": False,
        "items": certified_items,
    }
    return cached_envelope, shadow_envelope, txs


class _StubTicker:
    def __init__(self, symbol: str, df: pd.DataFrame):
        self.symbol = symbol
        self._df = df
        self.info = {"shortName": symbol, "sector": "Technology", "industry": "Semiconductors", "trailingPE": 50.0}

    def history(self, period="1y", interval="1d", timeout=None):
        return self._df


class _StubHistoryDB:
    def log_trade_recommendation(self, symbol, plan):
        return None

    def get_setup_accuracy_summary(self, symbol):
        return {}


class _StubFredFetcher:
    def __init__(self, as_of_date: str = "2026-12-05"):
        self.as_of_date = as_of_date

    def get_macro_indicators(self):
        return {
            "yield_curve_10y2y": 0.22,
            "credit_spread": 3.48,
            "vix": 16.5,
            "as_of_date": self.as_of_date,
            "yield_observation_timestamp": self.as_of_date,
            "credit_observation_timestamp": self.as_of_date,
            "macro_observation_available_at": self.as_of_date,
        }


def _invoke_analytics(
    db: MarketDatabaseEngine,
    ohlcv: pd.DataFrame,
    sec_envelope: dict,
    *,
    price_state: MarketPriceState,
    symbol: str = "NVDA",
    shadow_envelope: dict | None = None,
    macro_date: str = "2026-12-05",
) -> dict:
    app = FastAPI()
    app.include_router(analytics_route.router, prefix="/api/v1/analytics")
    client = TestClient(app)

    with (
        patch.object(analytics_route, "market_db", db),
        patch.object(analytics_route, "history_db", _StubHistoryDB()),
        patch.object(analytics_route, "fred_fetcher", _StubFredFetcher(macro_date)),
        patch.object(analytics_route.yf, "Ticker", side_effect=lambda s: _StubTicker(s, ohlcv)),
        patch.object(analytics_route.sec_fetcher, "get_recent_filings_envelope", return_value=sec_envelope),
        patch.object(analytics_route.sec_fetcher, "get_shadow_form4_envelope", return_value=shadow_envelope),
        patch.object(analytics_route, "resolve_dual_price_state", return_value=price_state),
    ):
        resp = client.get(f"/api/v1/analytics/{symbol}")
    assert resp.status_code == 200, resp.text
    return resp.json()


def _invoke_radar(
    db: MarketDatabaseEngine,
    sec_txs: list,
    monkeypatch,
    *,
    symbol: str = "NVDA",
    roic_pct: float = 48.5,
    peg_ratio: float = 0.82,
    stage_class: str = "STAGE_4",
    sec_envelope: dict | None = None,
    shadow_envelope: dict | None = None,
    snapshot_as_of: str = "2026-12-05",
    macro_date: str = "2026-12-05",
    integrity_hold: str = "0",
) -> dict:
    monkeypatch.setenv("ARX_CONFLUENCE_INTEGRITY_HOLD", integrity_hold)
    sm_res = {"status": "VERIFIED", "evidence_state": "VERIFIED", "trades": sec_txs}

    vcp_snap = {"status": "AVAILABLE", "dataAsOf": snapshot_as_of, "results": []}

    class _StubScannerRunner:
        def get_active_or_latest_snapshot(self):
            return {"status": "UNAVAILABLE", "results": []}

    patches = [
        patch.object(screener_route, "market_db", db),
        patch.object(
            screener_route,
            "get_shared_macro_snapshot",
            return_value={
                "yield_curve_10y2y": 0.22,
                "credit_spread": 3.48,
                "as_of_date": macro_date,
                "yield_observation_timestamp": macro_date,
                "credit_observation_timestamp": macro_date,
                "macro_observation_available_at": macro_date,
                "macroContextId": "macro-test",
            },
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
                    "ticker": symbol,
                    "company_name": f"{symbol} Corporation",
                    "roic_pct": roic_pct,
                    "peg_ratio": peg_ratio,
                    "gross_margin_pct": 75.0,
                    "expert_model": "Disruptive Rule Breaker",
                }
            ],
        ),
        patch.object(screener_route.vcp_scanner_runner, "get_active_or_latest_snapshot", return_value=vcp_snap),
        patch.object(screener_route, "get_smart_money_scanner_runner", return_value=_StubScannerRunner()),
        patch.object(screener_route.smart_money_engine, "get_congressional_trades", return_value=[]),
        patch.object(RadarSmartMoneyAdapter, "get_radar_insider_trades", return_value=sm_res),
    ]
    if sec_envelope is not None:
        patches.append(patch.object(analytics_route.sec_fetcher, "get_recent_filings_envelope", return_value=sec_envelope))
    if shadow_envelope is not None or sec_envelope is not None:
        patches.append(patch.object(analytics_route.sec_fetcher, "get_shadow_form4_envelope", return_value=shadow_envelope))

    from contextlib import ExitStack
    with ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        return screener_route.run_screener_get(custom_tickers=symbol, user_role="LONG_TERM")


def test_nvda_form4_insider_net_flow_and_separate_filing_tx_counts(tmp_path, monkeypatch):
    db, ohlcv, last_date = _seed_disposable_nvda_db(tmp_path)
    cached_envelope, shadow_envelope, _ = _build_verified_nvda_form4_fixture(last_date)

    # Certified filing count (16) comes strictly from receipt inventory even when cached count/items is 17
    sm_cached_17_receipt_16 = SmartMoneyEngine.assess_symbol("NVDA", include_curated=False, live_sec=cached_envelope)
    assert sm_cached_17_receipt_16["filings_count"] == 17
    assert sm_cached_17_receipt_16["cached_filings_count"] == 17
    assert sm_cached_17_receipt_16["certified_filings_count"] == 16
    assert sm_cached_17_receipt_16["parsed_transactions_count"] == 48  # all 17 items in unfiltered cached_envelope

    sm_shadow_16 = SmartMoneyEngine.assess_symbol("NVDA", include_curated=False, live_sec=shadow_envelope)
    assert sm_shadow_16["certified_filings_count"] == 16
    assert sm_shadow_16["parsed_transactions_count"] == 47

    monkeypatch.setenv("ARX_CONFLUENCE_INTEGRITY_HOLD", "1")
    monkeypatch.setenv("ARX_NVDA_FORM4_PUBLIC_SCORING", "true")
    monkeypatch.setenv("ARX_FORM4_PUBLIC_SCORING_ALLOWLIST", "")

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
    payload = _invoke_analytics(
        db,
        ohlcv,
        cached_envelope,
        shadow_envelope=shadow_envelope,
        price_state=close_state,
        macro_date=last_date,
    )

    sm_pillar = next(p for p in payload["confluence"]["pillars"] if p["pillar"] == "SMART_MONEY_FLOW")
    assert sm_pillar["score"] == 35.0
    assert sm_pillar["status"] == "warning"
    assert "Insider distribution (-$972.1M insider net flow" in sm_pillar["detail"]
    assert "Aggregate insider net flow" not in sm_pillar["detail"]
    assert "-$0.0M" not in sm_pillar["detail"]
    assert "16 certified filings" in sm_pillar["detail"]
    assert "47 parsed transactions" in sm_pillar["detail"]
    assert sm_pillar["scoreDriver"]
    assert sm_pillar["insiderNetFlowUsd"] == -972142094.95
    assert sm_pillar["aggregateInsiderNetFlowUsd"] == -972142094.95
    assert sm_pillar["certifiedFilingsCount"] == 16
    assert sm_pillar["cachedFilingsCount"] == 17
    assert sm_pillar["filingsCount"] == 17
    assert sm_pillar["parsedTransactionsCount"] == 47

    assert payload["smartMoney"]["filingsCount"] == 17
    assert payload["smartMoney"]["cachedFilingsCount"] == 17
    assert payload["smartMoney"]["certifiedFilingsCount"] == 16
    assert payload["smartMoney"]["certifiedInWindowFilingsCount"] == 16
    assert payload["smartMoney"]["parsedTransactionsCount"] == 47
    assert payload["decisionTrace"]["trace"]["smartMoney"]["certifiedFilingsCount"] == 16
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

    cached_envelope, shadow_envelope, txs = _build_verified_nvda_form4_fixture(last_date)
    monkeypatch.setenv("ARX_NVDA_FORM4_PUBLIC_SCORING", "true")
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
    analytics_payload = _invoke_analytics(
        db, ohlcv, cached_envelope, shadow_envelope=shadow_envelope, price_state=close_state, macro_date=last_date
    )

    trace_fund = analytics_payload["decisionTrace"]["trace"]["fundamentals"]
    assert trace_fund["qualityScore"] == 95
    assert trace_fund["growthScore"] is None
    assert trace_fund["valuationScore"] is None
    assert trace_fund["piotroski"] is None
    assert trace_fund["score"] == 95.0

    # Radar has static catalog roic=48.5 / peg=0.82 but must use verified 10-Q only
    radar_payload = _invoke_radar(
        db,
        txs,
        monkeypatch,
        roic_pct=48.5,
        peg_ratio=0.82,
        sec_envelope=cached_envelope,
        shadow_envelope=shadow_envelope,
        snapshot_as_of=last_date,
        macro_date=last_date,
        integrity_hold="1",
    )
    cand = radar_payload["candidates"][0]
    radar_fund = next(p for p in cand["pillarBreakdown"] if p["pillar"] == "FUNDAMENTAL_SOLVENCY")
    assert radar_fund["score"] == 95.0
    assert radar_fund["status"] == "positive"


def test_matched_input_radar_and_analytics_parity(tmp_path, monkeypatch):
    db, ohlcv, last_date = _seed_disposable_nvda_db(tmp_path)
    cached_envelope, shadow_envelope, txs = _build_verified_nvda_form4_fixture(last_date)

    monkeypatch.setenv("ARX_NVDA_FORM4_PUBLIC_SCORING", "true")
    monkeypatch.setenv("ARX_FORM4_PUBLIC_SCORING_ALLOWLIST", "")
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
    a_payload = _invoke_analytics(
        db, ohlcv, cached_envelope, shadow_envelope=shadow_envelope, price_state=close_state, macro_date=last_date
    )
    r_payload = _invoke_radar(
        db,
        txs,
        monkeypatch,
        sec_envelope=cached_envelope,
        shadow_envelope=shadow_envelope,
        snapshot_as_of=last_date,
        macro_date=last_date,
        integrity_hold="1",
    )
    assert r_payload["snapshotAsOfDate"] == last_date
    assert r_payload["population"]["snapshotAsOfDate"] == last_date
    cand = r_payload["candidates"][0]

    assert cand["verifiedPillarCount"] == a_payload["confluence"]["verifiedPillarCount"] == 4
    assert cand["confluenceScore"] == a_payload["confluence"]["confluenceScore"]

    a_pillars = [(p["pillar"], p["score"], p["status"]) for p in a_payload["confluence"]["pillars"]]
    r_pillars = [(p["pillar"], p["score"], p["status"]) for p in cand["pillarBreakdown"]]
    assert r_pillars == a_pillars
    assert cand["confluencePillars"] == cand["pillars"] == cand["pillarBreakdown"]

    a_map = {p["pillar"]: p for p in a_payload["confluence"]["pillars"]}
    r_map = {p["pillar"]: p for p in cand["confluencePillars"]}
    for key in ("TECHNICAL_STRUCTURE", "FUNDAMENTAL_SOLVENCY", "SMART_MONEY_FLOW", "MACRO_SAFETY_FLOOR"):
        assert r_map[key]["verified"] is a_map[key]["verified"] is True
        assert r_map[key]["verificationStatus"] == a_map[key]["verificationStatus"] == "VERIFIED"
        assert r_map[key]["evidenceCutoff"] == a_map[key]["evidenceCutoff"]
        assert r_map[key]["verificationReason"] == a_map[key]["verificationReason"]

    a_dt = a_payload["decisionTrace"]
    assert cand["decisionState"] == a_dt["decisionState"]
    assert cand["isActionable"] == a_dt["isActionable"] is False
    assert cand["canSizeTrade"] == a_dt["canSizeTrade"] is False
    assert cand["disqualificationReason"] == a_dt["disqualificationReason"]


def test_nvda_held_and_fox_nws_aapl_spy_verification_metadata_parity(tmp_path, monkeypatch):
    db, ohlcv, last_date = _seed_disposable_nvda_db(tmp_path)
    ohlcv_idx = ohlcv
    for sym in ("FOX", "NWS", "AAPL", "SPY"):
        db.save_daily_candles(sym, ohlcv_idx)

    # NVDA held (3/4): Smart Money HELD with certified_watermark
    cached_envelope, shadow_envelope, _ = _build_verified_nvda_form4_fixture(last_date)
    monkeypatch.setenv("ARX_NVDA_FORM4_PUBLIC_SCORING", "false")
    monkeypatch.setenv("ARX_FORM4_PUBLIC_SCORING_ALLOWLIST", "")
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
    nvda_a = _invoke_analytics(db, ohlcv, cached_envelope, price_state=close_state, macro_date=last_date)
    nvda_r = _invoke_radar(
        db, [], monkeypatch, sec_envelope=cached_envelope, snapshot_as_of=last_date, macro_date=last_date, integrity_hold="1"
    )
    nvda_rp = {p["pillar"]: p for p in nvda_r["candidates"][0]["confluencePillars"]}
    nvda_dp = {p["pillar"]: p for p in nvda_a["confluence"]["pillars"]}
    assert nvda_r["candidates"][0]["verifiedPillarCount"] == nvda_a["confluence"]["verifiedPillarCount"] == 3
    assert nvda_rp["SMART_MONEY_FLOW"]["verificationStatus"] == nvda_dp["SMART_MONEY_FLOW"]["verificationStatus"] == "HELD"
    assert nvda_rp["SMART_MONEY_FLOW"]["verified"] is nvda_dp["SMART_MONEY_FLOW"]["verified"] is False
    assert nvda_rp["SMART_MONEY_FLOW"]["evidenceCutoff"] == nvda_dp["SMART_MONEY_FLOW"]["evidenceCutoff"] == f"{last_date}T23:59:59Z"

    # FOX & NWS HELD; AAPL UNVERIFIED fundamentals; SPY NOT_APPLICABLE ETF fundamentals
    for sym, expected_wm, expected_fund_status in (
        ("FOX", "2026-12-05T00:12:38.979404+00:00", "UNVERIFIED"),
        ("NWS", "2026-12-05T00:12:41.828237+00:00", "UNVERIFIED"),
        ("SPY", None, "NOT_APPLICABLE"),
    ):
        env = (
            {
                "status": "AVAILABLE_WITH_RESULTS",
                "coverage_status": "COMPLETE",
                "certified_watermark": expected_wm,
                "is_pipeline_held": True,
                "items": [],
            }
            if expected_wm
            else {"status": "UNAVAILABLE", "coverage_status": "NOT_APPLICABLE", "is_pipeline_held": True, "items": []}
        )
        sym_state = MarketPriceState(
            symbol=sym,
            live_spot_price=None,
            live_observed_at=None,
            live_source="NONE",
            live_freshness="UNAVAILABLE",
            analysis_reference_price=150.57,
            analysis_reference_date=last_date,
            analysis_reference_source="COMPLETED_SESSION",
            market_session="CLOSED",
        )
        a_out = _invoke_analytics(db, ohlcv, env, symbol=sym, price_state=sym_state, macro_date=last_date)
        r_out = _invoke_radar(
            db, [], monkeypatch, symbol=sym, sec_envelope=env, snapshot_as_of=last_date, macro_date=last_date, integrity_hold="1"
        )
        ap = {p["pillar"]: p for p in a_out["confluence"]["pillars"]}
        rp = {p["pillar"]: p for p in r_out["candidates"][0]["confluencePillars"]}
        assert ap["FUNDAMENTAL_SOLVENCY"]["verificationStatus"] == rp["FUNDAMENTAL_SOLVENCY"]["verificationStatus"] == expected_fund_status
        assert ap["FUNDAMENTAL_SOLVENCY"]["verified"] is rp["FUNDAMENTAL_SOLVENCY"]["verified"] is False
        if expected_wm:
            assert ap["SMART_MONEY_FLOW"]["verificationStatus"] == rp["SMART_MONEY_FLOW"]["verificationStatus"] == "HELD"
            assert ap["SMART_MONEY_FLOW"]["evidenceCutoff"] == rp["SMART_MONEY_FLOW"]["evidenceCutoff"] == expected_wm


def test_fox_26_filing_case_avoids_preview_limit_and_matches_3_of_4(tmp_path, monkeypatch):
    db, ohlcv, last_date = _seed_disposable_nvda_db(tmp_path)
    db.save_daily_candles("FOX", ohlcv)
    fox_accs = [f"0001754301-26-{i:06d}" for i in range(1, 27)]
    fox_items_26 = [
        {
            "accession_number": acc,
            "form": "4",
            "filing_date": "2026-11-18",
            "acceptance_datetime": "2026-11-18T16:30:00+00:00",
            "public_availability_at": "2026-11-18T16:30:00+00:00",
            "has_ledger_public_availability": True,
            "has_parsed_transaction": True,
            "transactions": [
                {
                    "transaction_id": f"{acc}:P:0",
                    "transaction_date": "2026-11-18",
                    "transaction_code": "P",
                    "transaction_type": "Purchase (Code P)",
                    "total_value_usd": 1_500_000.0,
                    "reporting_owner_name": "Lachlan Murdoch",
                    "is_derivative": False,
                    "is_effective": True,
                }
            ],
        }
        for acc in fox_accs
    ]
    preview_env = {
        "status": "AVAILABLE_WITH_RESULTS",
        "coverage_status": "COMPLETE",
        "certified_watermark": "2026-12-05T00:12:38.979404+00:00",
        "is_pipeline_held": True,
        "filings_count": 26,
        "receipt_inventory_count": 26,
        "receipt_accession_inventory": fox_accs,
        "items": fox_items_26[:25],
    }
    shadow_env_26 = {
        "status": "AVAILABLE_WITH_RESULTS",
        "coverage_status": "COMPLETE",
        "certified_watermark": "2026-12-05T00:12:38.979404+00:00",
        "is_pipeline_held": False,
        "filings_count": 26,
        "receipt_inventory_count": 26,
        "receipt_accession_inventory": fox_accs,
        "items": fox_items_26,
    }

    monkeypatch.setenv("ARX_CONFLUENCE_INTEGRITY_HOLD", "1")
    monkeypatch.setenv("ARX_NVDA_FORM4_PUBLIC_SCORING", "false")
    monkeypatch.setenv("ARX_FORM4_PUBLIC_SCORING_ALLOWLIST", "FOX")

    # Preview truncated to 25 items must fail closed against 26-item receipt inventory
    with patch.object(analytics_route.sec_fetcher, "get_shadow_form4_envelope", return_value=None):
        env_fail, err_fail = analytics_route._validate_and_prepare_nvda_form4_envelope("FOX", preview_env)
        assert env_fail is None
        assert err_fail is not None
        assert (
            "MISSING_REQUIRED_INVENTORY_ACCESSIONS" in err_fail["reason"]
            or "INVENTORY_EXCEEDS_PREVIEW_LIMIT" in err_fail["reason"]
        )

    close_state = MarketPriceState(
        symbol="FOX",
        live_spot_price=None,
        live_observed_at=None,
        live_source="NONE",
        live_freshness="UNAVAILABLE",
        analysis_reference_price=150.57,
        analysis_reference_date=last_date,
        analysis_reference_source="COMPLETED_SESSION",
        market_session="CLOSED",
    )
    a_fox = _invoke_analytics(
        db, ohlcv, preview_env, symbol="FOX", shadow_envelope=shadow_env_26, price_state=close_state, macro_date=last_date
    )
    r_fox = _invoke_radar(
        db,
        [it["transactions"][0] for it in fox_items_26],
        monkeypatch,
        symbol="FOX",
        sec_envelope=preview_env,
        shadow_envelope=shadow_env_26,
        snapshot_as_of=last_date,
        macro_date=last_date,
        integrity_hold="1",
    )
    cand = r_fox["candidates"][0]
    assert cand["verifiedPillarCount"] == a_fox["confluence"]["verifiedPillarCount"] == 3
    rp = {p["pillar"]: p for p in cand["confluencePillars"]}
    dp = {p["pillar"]: p for p in a_fox["confluence"]["pillars"]}
    for key in ("TECHNICAL_STRUCTURE", "SMART_MONEY_FLOW", "MACRO_SAFETY_FLOOR"):
        assert rp[key]["verificationStatus"] == dp[key]["verificationStatus"] == "VERIFIED"
        assert rp[key]["verified"] is dp[key]["verified"] is True
        assert rp[key]["evidenceCutoff"] == dp[key]["evidenceCutoff"]
    assert rp["FUNDAMENTAL_SOLVENCY"]["verificationStatus"] == dp["FUNDAMENTAL_SOLVENCY"]["verificationStatus"] == "UNVERIFIED"
    assert rp["FUNDAMENTAL_SOLVENCY"]["verified"] is dp["FUNDAMENTAL_SOLVENCY"]["verified"] is False
    assert dp["SMART_MONEY_FLOW"]["certifiedFilingsCount"] == 26
    assert dp["SMART_MONEY_FLOW"]["filingsCount"] == 26


def test_fox_positive_purchase_driver_with_negative_aggregate_net_flow(tmp_path, monkeypatch):
    """FOX regression: $10.3M open-market purchase drives score=90 positive while separating -$0.4M aggregate net flow."""
    db, ohlcv, last_date = _seed_disposable_nvda_db(tmp_path)
    db.save_daily_candles("FOX", ohlcv)
    fox_accs = [f"0001754301-26-{i:06d}" for i in range(1, 27)]

    # 1 Code P ($10.3M), 2 Code S ($10,650,609.44 total -> net -$350,609.44 = -$0.4M), 43 Code M = 46 parsed txs across 26 filings
    extra_txs_first = [
        {
            "transaction_id": f"{fox_accs[0]}:P:0",
            "transaction_date": "2026-11-18",
            "transaction_code": "P",
            "transaction_type": "Purchase (Code P)",
            "total_value_usd": 10_300_000.0,
            "reporting_owner_name": "Lachlan Murdoch",
            "is_derivative": False,
            "is_effective": True,
        },
        {
            "transaction_id": f"{fox_accs[0]}:S:1",
            "transaction_date": "2026-11-19",
            "transaction_code": "S",
            "transaction_type": "Sale (Code S)",
            "total_value_usd": 5_650_609.44,
            "reporting_owner_name": "Insider Seller",
            "is_derivative": False,
            "is_effective": True,
        },
        {
            "transaction_id": f"{fox_accs[0]}:S:2",
            "transaction_date": "2026-11-19",
            "transaction_code": "S",
            "transaction_type": "Sale (Code S)",
            "total_value_usd": 5_000_000.0,
            "reporting_owner_name": "Insider Seller",
            "is_derivative": False,
            "is_effective": True,
        },
    ] + [
        {
            "transaction_id": f"{fox_accs[0]}:M:{k}",
            "transaction_date": "2026-11-20",
            "transaction_code": "M",
            "transaction_type": "Exercise / Conversion (Code M)",
            "total_value_usd": 0.0,
            "reporting_owner_name": "Lachlan Murdoch",
            "is_derivative": False,
            "is_effective": True,
        }
        for k in range(18)
    ]

    fox_items_26 = [
        {
            "accession_number": fox_accs[0],
            "form": "4",
            "filing_date": "2026-11-20",
            "acceptance_datetime": "2026-11-20T16:30:00+00:00",
            "public_availability_at": "2026-11-20T16:30:00+00:00",
            "has_ledger_public_availability": True,
            "has_parsed_transaction": True,
            "transactions": extra_txs_first,
        }
    ] + [
        {
            "accession_number": acc,
            "form": "4",
            "filing_date": "2026-11-18",
            "acceptance_datetime": "2026-11-18T16:30:00+00:00",
            "public_availability_at": "2026-11-18T16:30:00+00:00",
            "has_ledger_public_availability": True,
            "has_parsed_transaction": True,
            "transactions": [
                {
                    "transaction_id": f"{acc}:M:0",
                    "transaction_date": "2026-11-18",
                    "transaction_code": "M",
                    "transaction_type": "Exercise / Conversion (Code M)",
                    "total_value_usd": 0.0,
                    "reporting_owner_name": "Lachlan Murdoch",
                    "is_derivative": False,
                    "is_effective": True,
                }
            ],
        }
        for acc in fox_accs[1:]
    ]

    cached_preview_25 = {
        "status": "AVAILABLE_WITH_RESULTS",
        "coverage_status": "COMPLETE",
        "certified_watermark": "2026-12-05T00:12:38Z",
        "is_pipeline_held": True,
        "filings_count": 25,
        "receipt_inventory_count": 26,
        "receipt_accession_inventory": fox_accs,
        "items": fox_items_26[:25],
    }
    shadow_env_26 = {
        "status": "AVAILABLE_WITH_RESULTS",
        "coverage_status": "COMPLETE",
        "certified_watermark": "2026-12-05T00:12:38Z",
        "is_pipeline_held": False,
        "filings_count": 26,
        "receipt_inventory_count": 26,
        "receipt_accession_inventory": fox_accs,
        "items": fox_items_26,
    }

    monkeypatch.setenv("ARX_CONFLUENCE_INTEGRITY_HOLD", "1")
    monkeypatch.setenv("ARX_NVDA_FORM4_PUBLIC_SCORING", "false")
    monkeypatch.setenv("ARX_FORM4_PUBLIC_SCORING_ALLOWLIST", "FOX")

    close_state = MarketPriceState(
        symbol="FOX",
        live_spot_price=None,
        live_observed_at=None,
        live_source="NONE",
        live_freshness="UNAVAILABLE",
        analysis_reference_price=61.31,
        analysis_reference_date=last_date,
        analysis_reference_source="COMPLETED_SESSION",
        market_session="CLOSED",
    )
    a_fox = _invoke_analytics(
        db, ohlcv, cached_preview_25, symbol="FOX", shadow_envelope=shadow_env_26, price_state=close_state, macro_date=last_date
    )
    sm_pillar = next(p for p in a_fox["confluence"]["pillars"] if p["pillar"] == "SMART_MONEY_FLOW")
    assert sm_pillar["score"] == 90.0
    assert sm_pillar["status"] == "positive"
    assert "$10.3M" in sm_pillar["scoreDriver"]
    assert sm_pillar["aggregateInsiderNetFlowUsd"] == -350609.44
    assert sm_pillar["certifiedFilingsCount"] == 26
    assert sm_pillar["cachedFilingsCount"] == 25
    assert sm_pillar["parsedTransactionsCount"] == 46
    assert "$10.3M" in sm_pillar["detail"]
    assert "Aggregate insider net flow: -$0.4M" in sm_pillar["detail"]
    assert "26 certified filings / 46 parsed transactions" in sm_pillar["detail"]
    assert "Insider distribution" not in sm_pillar["detail"]
    assert "Heavy insider selling" not in sm_pillar["plainDetail"]
    assert "$10.3M" in sm_pillar["plainDetail"]
    assert "Aggregate insider net flow is -$0.4M" in sm_pillar["plainDetail"]


def test_live_and_daily_close_views_expose_price_basis_and_stop_denominator(tmp_path, monkeypatch):
    db, ohlcv, last_date = _seed_disposable_nvda_db(tmp_path)
    cached_envelope, shadow_envelope, txs = _build_verified_nvda_form4_fixture(last_date)
    monkeypatch.setenv("ARX_NVDA_FORM4_PUBLIC_SCORING", "true")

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
    live_analytics = _invoke_analytics(
        db, ohlcv, cached_envelope, shadow_envelope=shadow_envelope, price_state=live_state, macro_date=last_date
    )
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
    close_analytics = _invoke_analytics(
        db, ohlcv, cached_envelope, shadow_envelope=shadow_envelope, price_state=close_state, macro_date=last_date
    )
    assert close_analytics["priceBasis"] == "COMPLETED_SESSION_CLOSE"
    assert close_analytics["stopDistanceDenominator"] == "PLANNED_ENTRY"

    # 3. Radar daily-close view
    radar = _invoke_radar(
        db,
        txs,
        monkeypatch,
        sec_envelope=cached_envelope,
        shadow_envelope=shadow_envelope,
        snapshot_as_of=last_date,
        macro_date=last_date,
        integrity_hold="1",
    )
    cand = radar["candidates"][0]
    assert cand["priceBasis"] == "DAILY_CLOSE"
    assert cand["stopDistanceDenominator"] == "DAILY_CLOSE"
    assert cand["stopLossPct"] == round(((cand["stopLoss"] - cand["currentPrice"]) / cand["currentPrice"]) * 100, 1)


def test_save_daily_candles_skips_nan_open_rows_without_integrity_error(tmp_path):
    db = MarketDatabase(db_path=str(tmp_path / "candles.db"))
    dates = pd.bdate_range("2026-10-01", periods=3)
    df = pd.DataFrame(
        {
            "Open": [100.0, 101.0, float("nan")],
            "High": [102.0, 103.0, float("nan")],
            "Low": [99.0, 100.0, float("nan")],
            "Close": [101.0, 102.0, float("nan")],
            "Volume": [1_000_000, 1_100_000, 0],
        },
        index=dates,
    )
    db.save_daily_candles("NVDA", df)
    saved_df = db.get_daily_candles("NVDA", limit=10)
    assert len(saved_df) == 2

    db.save_daily_candles(
        "FOX",
        [
            {"time": "2026-10-01", "open": 60.0, "high": 61.5, "low": 59.5, "close": 61.0, "volume": 500_000},
            {"time": "2026-10-02", "open": None, "high": 62.0, "low": 60.0, "close": 61.5, "volume": 0},
        ],
    )
    saved_fox = db.get_daily_candles("FOX", limit=10)
    assert len(saved_fox) == 1
    assert saved_fox[0]["open"] == 60.0


def test_tactical_setup_nvda_handles_trailing_nan_and_exposes_stop_metadata(tmp_path, monkeypatch):
    # Seed stale candles (>5 days old) so GET /api/v1/analytics/setups/NVDA triggers on-demand refresh
    db = MarketDatabaseEngine(db_path=str(tmp_path / "setups.db"))
    stale_dates = pd.bdate_range("2026-09-01", periods=30)
    stale_closes = np.linspace(145.0, 150.57, len(stale_dates))
    stale_df = pd.DataFrame(
        {
            "Open": stale_closes * 0.995,
            "High": stale_closes * 1.015,
            "Low": stale_closes * 0.985,
            "Close": stale_closes,
            "Volume": np.full(len(stale_dates), 40_000_000.0),
        },
        index=stale_dates,
    )
    db.save_daily_candles("NVDA", stale_df)

    valid_recent = _recent_nvda_ohlcv().iloc[-40:]
    nan_idx = valid_recent.index[-1] + pd.offsets.BDay(1)
    nan_row = pd.DataFrame(
        {"Open": [float("nan")], "High": [float("nan")], "Low": [float("nan")], "Close": [float("nan")], "Volume": [0.0]},
        index=[nan_idx],
    )
    df_with_trailing_nan = pd.concat([valid_recent, nan_row])
    last_date = str(valid_recent.index[-1])[:10]
    cached_envelope, shadow_envelope, _ = _build_verified_nvda_form4_fixture(last_date)
    price_state = MarketPriceState(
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
    monkeypatch.setenv("ARX_NVDA_FORM4_PUBLIC_SCORING", "true")

    app = FastAPI()
    app.include_router(analytics_route.router, prefix="/api/v1/analytics")
    client = TestClient(app)

    # Case 1: yfinance returns trailing NaN-Open bar -> pruned & saved cleanly, returns 200
    with (
        patch.object(analytics_route, "market_db", db),
        patch.object(analytics_route, "fred_fetcher", _StubFredFetcher(last_date)),
        patch.object(analytics_route.yf, "Ticker", side_effect=lambda s: _StubTicker(s, df_with_trailing_nan)),
        patch.object(analytics_route.sec_fetcher, "get_recent_filings_envelope", return_value=cached_envelope),
        patch.object(analytics_route.sec_fetcher, "get_shadow_form4_envelope", return_value=shadow_envelope),
        patch.object(analytics_route, "resolve_dual_price_state", return_value=price_state),
    ):
        resp = client.get("/api/v1/analytics/setups/NVDA?user_role=LONG_TERM")
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["symbol"] == "NVDA"
    assert payload["stopLoss"] is not None and payload["stopLoss"] > 0
    assert payload["stopLossPct"] is not None
    assert payload["stopDistanceDenominator"] == "PLANNED_ENTRY"

    # Case 2: yfinance returns interior NaN corruption -> stale cached candles still serve 200 cleanly
    stale_only_db = MarketDatabaseEngine(db_path=str(tmp_path / "setups_corrupt.db"))
    stale_only_db.save_daily_candles("NVDA", stale_df)
    corrupt_df = valid_recent.copy()
    corrupt_df.iloc[10, corrupt_df.columns.get_loc("Open")] = float("nan")
    with (
        patch.object(analytics_route, "market_db", stale_only_db),
        patch.object(analytics_route, "fred_fetcher", _StubFredFetcher(last_date)),
        patch.object(analytics_route.yf, "Ticker", side_effect=lambda s: _StubTicker(s, corrupt_df)),
        patch.object(analytics_route.sec_fetcher, "get_recent_filings_envelope", return_value=cached_envelope),
        patch.object(analytics_route.sec_fetcher, "get_shadow_form4_envelope", return_value=shadow_envelope),
        patch.object(analytics_route, "resolve_dual_price_state", return_value=price_state),
    ):
        resp_corrupt = client.get("/api/v1/analytics/setups/NVDA?user_role=LONG_TERM")
    assert resp_corrupt.status_code == 200, resp_corrupt.text
    corrupt_payload = resp_corrupt.json()
    assert corrupt_payload["executionStatus"] == "STALE_MARKET_DATA"
    assert corrupt_payload["decisionState"] == "STALE_DATA"
