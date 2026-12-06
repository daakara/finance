"""Tests for XNYS completed-session cutoff, VCP SIP tape hydration, and natural-scan alignment."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import os
import sqlite3
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient
import pytest

from analyst_dashboard.analyzers.scanner_contract import CANONICAL_VCP_UNIVERSE
from analyst_dashboard.data.market_db import MarketDatabaseEngine
from analyst_dashboard.data.market_evidence import (
    AdjustmentState,
    IngestionSource,
    MarketProvenance,
    ObservationPrecision,
    ObservationSource,
    Provider,
    StructuralQuality,
)
from analyst_dashboard.universe.contracts import compute_sha256
from analyst_dashboard.vcp import session_guard
from analyst_dashboard.vcp.session_guard import resolve_latest_completed_session
from analyst_dashboard.vcp.tape_hydration import hydrate_vcp_universe_tape
from api.main import app

US_EASTERN = ZoneInfo("America/New_York")


def _make_daily_bars(start_d: date, count: int, close_base: float = 100.0):
    bars = []
    cur = start_d
    while len(bars) < count:
        if cur.weekday() < 5 and session_guard.is_us_equity_trading_session(cur.isoformat(), allow_rulebook_fallback=True):
            bars.append(
                {
                    "t": f"{cur.isoformat()}T05:00:00Z",
                    "o": round(close_base, 2),
                    "h": round(close_base + 2.0, 2),
                    "l": round(close_base - 1.5, 2),
                    "c": round(close_base + 1.0, 2),
                    "v": 1_200_000,
                }
            )
            close_base += 0.1
        cur += timedelta(days=1)
    return bars


def _seed_symbol(
    db: MarketDatabaseEngine,
    symbol: str,
    bars,
    adj_state: Optional[str] = AdjustmentState.SPLIT_ADJUSTED_ONLY,
):
    rows = [
        {
            "time": b["t"][:10],
            "open": b["o"],
            "high": b["h"],
            "low": b["l"],
            "close": b["c"],
            "volume": b["v"],
        }
        for b in bars
    ]
    if adj_state is None:
        db.save_daily_candles(symbol, rows)
        return
    prov = MarketProvenance(
        provider=Provider.ALPACA,
        ingestion_source=IngestionSource.DIRECT_PROVIDER,
        observed_at="2026-12-04T21:50:00Z",
        observed_date=rows[-1]["time"],
        observation_precision=ObservationPrecision.DATE,
        observation_source=ObservationSource.PROVIDER_BAR_TIMESTAMP,
        ingested_at="2026-12-04T21:50:00Z",
        adjustment_state=adj_state,
        structural_quality=StructuralQuality.COMPLETE,
        fallback_status=False,
    )
    db.save_daily_candles_with_evidence(symbol, rows, prov)


def test_resolve_latest_completed_session_calendar_and_buffer():
    # Sunday 2026-12-06 -> Friday 2026-12-04
    sunday_utc = datetime(2026, 12, 6, 17, 0, tzinfo=timezone.utc)
    assert resolve_latest_completed_session(now_utc=sunday_utc) == date(2026, 12, 4)

    # Friday 2026-12-04 16:30 ET (within 45m settlement buffer) -> Thursday 2026-12-03
    fri_pre_buffer = datetime(2026, 12, 4, 16, 30, tzinfo=US_EASTERN).astimezone(timezone.utc)
    assert resolve_latest_completed_session(now_utc=fri_pre_buffer) == date(2026, 12, 3)

    # Friday 2026-12-04 16:46 ET (after 45m settlement buffer) -> Friday 2026-12-04
    fri_post_buffer = datetime(2026, 12, 4, 16, 46, tzinfo=US_EASTERN).astimezone(timezone.utc)
    assert resolve_latest_completed_session(now_utc=fri_post_buffer) == date(2026, 12, 4)

    # Black Friday 2026-11-27 early close (13:00 ET): 13:30 ET is before buffer -> 2026-11-25 (Thanksgiving was 26th)
    bf_pre = datetime(2026, 11, 27, 13, 30, tzinfo=US_EASTERN).astimezone(timezone.utc)
    assert resolve_latest_completed_session(now_utc=bf_pre) == date(2026, 11, 25)

    # Black Friday 2026-11-27 13:50 ET (past 13:45 ET buffer) -> 2026-11-27
    bf_post = datetime(2026, 11, 27, 13, 50, tzinfo=US_EASTERN).astimezone(timezone.utc)
    assert resolve_latest_completed_session(now_utc=bf_post) == date(2026, 11, 27)


def test_hydrate_vcp_universe_tape_rebuilds_nvda_and_preserves_explicit_exceptions(tmp_path):
    db_path = str(tmp_path / "market.db")
    db = MarketDatabaseEngine(db_path=db_path)

    full_through_dec4 = _make_daily_bars(date(2025, 1, 2), 490)
    # Force end date up to 2026-12-04 cleanly by generating 2025-01-02..2026-12-04
    hist_to_dec4 = []
    cur = date(2025, 1, 2)
    px = 100.0
    while cur <= date(2026, 12, 4):
        if cur.weekday() < 5 and session_guard.is_us_equity_trading_session(cur.isoformat(), allow_rulebook_fallback=True):
            hist_to_dec4.append(
                {
                    "t": f"{cur.isoformat()}T05:00:00Z",
                    "o": round(px, 2),
                    "h": round(px + 2.0, 2),
                    "l": round(px - 1.0, 2),
                    "c": round(px + 0.5, 2),
                    "v": 1_000_000,
                }
            )
            px += 0.1
        cur += timedelta(days=1)

    hist_to_dec3 = [b for b in hist_to_dec4 if b["t"][:10] <= "2026-12-03"]
    hist_to_nov6 = [b for b in hist_to_dec4 if b["t"][:10] <= "2026-11-06"]
    hist_to_dec2 = [b for b in hist_to_dec4 if b["t"][:10] <= "2026-12-02"]

    # NVDA: stale at 2026-12-03 with NO_PROVENANCE -> rebuilt with 2026-12-04 SIP bar
    _seed_symbol(db, "NVDA", hist_to_dec3, adj_state=None)
    # AAPL: already SPLIT_ADJUSTED_ONLY through 2026-11-06 -> incrementally appended to 2026-12-04
    _seed_symbol(db, "AAPL", hist_to_nov6, adj_state=AdjustmentState.SPLIT_ADJUSTED_ONLY)
    # MSFT: mostly SPLIT_ADJUSTED_ONLY through 2026-12-04, except 1 unprovenanced row inside window -> rebuilt cleanly
    _seed_symbol(db, "MSFT", hist_to_dec4[1:], adj_state=AdjustmentState.SPLIT_ADJUSTED_ONLY)
    _seed_symbol(db, "MSFT", [hist_to_dec4[0]], adj_state=None)
    # ROKU & TECH: remain behind in SIP
    _seed_symbol(db, "ROKU", hist_to_nov6, adj_state=AdjustmentState.SPLIT_ADJUSTED_ONLY)
    _seed_symbol(db, "TECH", hist_to_dec2, adj_state=AdjustmentState.SPLIT_ADJUSTED_ONLY)
    # UNKN: unknown adjustment where SIP fails -> must stay explicitly UNKNOWN (never silently relabeled)
    _seed_symbol(db, "UNKN", hist_to_nov6, adj_state=None)

    def fake_fetch_sip(batch_syms, start_d, end_d):
        out = {}
        for s in batch_syms:
            if s in ("NVDA", "AAPL", "MSFT"):
                out[s] = [b for b in hist_to_dec4 if start_d <= b["t"][:10] <= end_d]
            elif s in ("ROKU", "TECH", "UNKN"):
                out[s] = []
        return out

    sunday_utc = datetime(2026, 12, 6, 17, 0, tzinfo=timezone.utc)
    report = hydrate_vcp_universe_tape(
        market_db=db,
        symbols_override=["NVDA", "AAPL", "MSFT", "ROKU", "TECH", "UNKN"],
        now_utc=sunday_utc,
        pacing_sec=0.0,
        fetch_bars_fn=fake_fetch_sip,
    )

    assert report.target_session_date == "2026-12-04"
    assert report.nvda_status is not None
    assert report.nvda_status["has_target_session_bar"] is True
    assert report.nvda_status["max_trade_date"] == "2026-12-04"
    assert report.nvda_status["adjustment_state"] == AdjustmentState.SPLIT_ADJUSTED_ONLY
    assert report.fresh_through_target_count == 3
    assert report.rebuilt_count == 2  # NVDA, MSFT
    assert report.appended_count == 1  # AAPL
    assert "UNKN" in report.unknown_adjustment_symbols

    exc_map = {e["symbol"]: e for e in report.stale_exceptions}
    assert set(exc_map.keys()) == {"ROKU", "TECH", "UNKN"}
    assert exc_map["ROKU"]["max_trade_date"] == "2026-11-06"
    assert exc_map["TECH"]["max_trade_date"] == "2026-12-02"
    assert exc_map["UNKN"]["adjustment_state"] == AdjustmentState.UNKNOWN

    # Confirm NVDA 2026-12-04 persisted in SQLite
    conn = sqlite3.connect(db_path)
    nvda_max = conn.execute("SELECT MAX(trade_date) FROM asset_ohlcv_daily WHERE symbol='NVDA'").fetchone()[0]
    conn.close()
    assert nvda_max == "2026-12-04"


def test_natural_scan_shares_completed_session_cutoff_between_hydration_and_scan():
    client = TestClient(app)
    session_date = "2026-12-04"
    eligible_time = datetime(2026, 12, 4, 21, 50, tzinfo=timezone.utc)

    fake_build = {
        "universe_build_id": "UB-ARX-EXPANSION-500-20261108",
        "universe_id": "ARX_US_EQUITIES",
        "publication_decision": "PUBLISH",
        "construction_status": "COMPLETE",
        "source_population_as_of": session_date,
        "scannable_membership_hash": compute_sha256(CANONICAL_VCP_UNIVERSE),
        "reconciliation_summary_json": '{"candidate_generation_id": "CANDIDATE_GENERATION_004"}',
    }
    mock_ustore = MagicMock()
    mock_ustore.get_universe_build.return_value = fake_build
    mock_ustore.get_published_universe_for_session.return_value = fake_build
    mock_ustore.get_latest_published_universe.return_value = fake_build
    mock_ustore.get_scannable_membership.return_value = list(CANONICAL_VCP_UNIVERSE)

    orig_eval = session_guard.evaluate_natural_session_eligibility
    is_hydrated = {"done": False}

    def fake_hydrate(**kwargs):
        assert kwargs["target_session_date"] == session_date
        is_hydrated["done"] = True
        from analyst_dashboard.vcp.tape_hydration import VcpTapeHydrationReport

        return VcpTapeHydrationReport(
            target_session_date=session_date,
            latest_completed_session=session_date,
            universe_build_id=kwargs.get("universe_build_id"),
            universe_size=len(CANONICAL_VCP_UNIVERSE),
            rebuilt_count=1,
            appended_count=34,
            skipped_count=0,
            failed_validation_count=0,
            fresh_through_target_count=len(CANONICAL_VCP_UNIVERSE),
            split_adjusted_only_count=len(CANONICAL_VCP_UNIVERSE),
        )

    def mock_eval_fn(*args, **kwargs):
        kwargs["now_utc"] = eligible_time
        return orig_eval(*args, **kwargs)

    with patch.dict(
        os.environ,
        {
            "VCP_NATURAL_SCHEDULER_ENABLED": "1",
            "VCP_SCHEDULER_SECRET": "test-secret-123",
            "VCP_BYPASS_SESSION_GUARD_FOR_TESTING": "0",
            "VCP_ENFORCE_SESSION_GUARD_IN_TESTS": "1",
            "ALPACA_API_KEY_ID": "test-key",
            "ALPACA_API_SECRET_KEY": "test-secret",
        },
    ):
        with patch("analyst_dashboard.vcp.session_guard.resolve_latest_completed_session", return_value=date(2026, 12, 4)), \
             patch("analyst_dashboard.vcp.session_guard.evaluate_natural_session_eligibility", side_effect=mock_eval_fn), \
             patch("analyst_dashboard.vcp.tape_hydration.hydrate_vcp_universe_tape", side_effect=fake_hydrate) as mock_hyd, \
             patch("api.routes.screener.vcp_scanner_runner.universe_store", mock_ustore), \
             patch("api.routes.screener.vcp_scanner_runner.market_db") as mock_mdb, \
             patch("analyst_dashboard.vcp.natural_trigger.NaturalVCPTriggerService.trigger_natural_scan") as mock_trigger:
            mock_mdb.get_latest_price.side_effect = lambda _sym: {
                "currentPrice": 150.0,
                "date": session_date if is_hydrated["done"] else "2026-11-06",
            }
            mock_mdb.get_daily_candles.return_value = [
                {"open": 100.0, "high": 105.0, "low": 98.0, "close": 102.0, "volume": 1000000, "time": session_date}
            ] * 55
            mock_trigger.return_value = {
                "status": "SUCCESS",
                "snapshot_id": "vcp-snap-test-hydrated",
                "candidate_generation_id": "CANDIDATE_GENERATION_004",
                "snapshot_publication_status": "PUBLISH",
                "execution_outcome": "NEW_SUCCESS",
                "matched_count": 0,
                "universe_size": len(CANONICAL_VCP_UNIVERSE),
            }

            res = client.post(
                "/api/v1/screener/vcp/natural-scan",
                headers={"X-Scheduler-Token": "test-secret-123"},
                json={},
            )

            assert res.status_code == 200
            body = res.json()
            assert body["status"] == "SUCCESS"
            assert body["tape_hydration"]["target_session_date"] == session_date
            assert mock_hyd.call_count == 1
            assert mock_trigger.call_args.kwargs["scheduled_date"] == session_date
