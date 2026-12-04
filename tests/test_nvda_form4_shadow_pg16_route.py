"""Hosted Linux PG16 real-route verification for NVDA Form 4 shadow prototype.

Uses an isolated ephemeral PostgreSQL 16 instance and synthetic fixtures only.
Freezes time, stubs unrelated market feeds, disables SEC egress, and exercises
the real FastAPI `/api/v1/analytics/{symbol}` route.
"""
import ast
import hashlib
import json
import logging
import os
import re
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from freezegun import freeze_time

import numpy as np
import pandas as pd
import pytest

psycopg2 = pytest.importorskip("psycopg2")
from fastapi import FastAPI
from fastapi.testclient import TestClient

from analyst_dashboard.smart_money.storage.postgres_repository import (
    compute_canonical_receipt_hash,
)
from analyst_dashboard.smart_money.storage.postgres_schema import initialize_postgres_schema
from api.routes import analytics as analytics_route

pytestmark = pytest.mark.skipif(
    not os.environ.get("NVDA_SHADOW_PG16_TEST_DSN"),
    reason="Requires isolated hosted PG16 instance (NVDA_SHADOW_PG16_TEST_DSN)",
)

FROZEN_NOW = datetime(2026, 12, 4, 0, 0, 0, tzinfo=timezone.utc)
WINDOW_START_DT = datetime(2026, 9, 5, 0, 0, 0, tzinfo=timezone.utc)
WINDOW_END_DT = datetime(2026, 12, 4, 0, 0, 0, tzinfo=timezone.utc)
WINDOW_START = "2026-09-05T00:00:00Z"
WINDOW_END = "2026-12-04T00:00:00Z"
NVDA_CIK = "0001045810"


def _synthetic_ohlcv() -> pd.DataFrame:
    dates = pd.date_range("2025-12-01", periods=252, freq="B")
    rng = np.random.default_rng(42)
    closes = 120.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.015, size=len(dates)))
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
        self.info = {"shortName": symbol, "sector": "Technology"}

    def history(self, period="1y", interval="1d"):
        return _synthetic_ohlcv()


class _StubMarketDB:
    def get_candles_with_freshness(self, symbol, limit=252):
        return {"candles": [], "status": "FRESH"}

    def save_daily_candles(self, symbol, hist):
        return None

    def save_factor_snapshot(self, symbol, snap):
        return None

    def get_factor_snapshot(self, symbol):
        return None

    def save_catalyst(self, symbol, report):
        return None


class _StubHistoryDB:
    def log_trade_recommendation(self, symbol, plan):
        return None

    def get_setup_accuracy_summary(self, symbol):
        return {}


class _FrozenDateTime(datetime):
    @classmethod
    def now(cls, tz=None):
        if tz is None:
            return FROZEN_NOW.replace(tzinfo=None)
        return FROZEN_NOW.astimezone(tz)


def _reset_and_seed_pg16(dsn: str, *, mode: str) -> None:
    """Initialize canonical PG16 schema and seed synthetic NVDA/AAPL fixtures."""
    conn = psycopg2.connect(dsn)
    try:
        with conn.cursor() as cur:
            cur.execute("DROP SCHEMA IF EXISTS public CASCADE; CREATE SCHEMA public;")
        conn.commit()
        initialize_postgres_schema(conn)

        with conn.cursor() as cur:
            # Governed issuers for NVDA and AAPL
            cur.execute(
                """
                INSERT INTO governed_issuers (cik, ticker, ticker_aliases, company_name, scannable, universe_build_id, manifest_hash)
                VALUES
                    ('0001045810', 'NVDA', '[]'::jsonb, 'NVIDIA CORP', TRUE, 'UB-TEST-PG16', 'hash_nvda'),
                    ('0000320193', 'AAPL', '[]'::jsonb, 'APPLE INC', TRUE, 'UB-TEST-PG16', 'hash_aapl')
                ON CONFLICT (cik) DO NOTHING;
                """
            )

            if mode == "valid_buy":
                acc = "0001045810-26-000999"
                cur.execute(
                    """
                    INSERT INTO form4_raw_filings (
                        accession_number, cik, ticker, company_name, filing_date,
                        accepted_datetime, xml_content, content_hash, source_url
                    )
                    VALUES (%s, %s, 'NVDA', 'NVIDIA CORP', '2026-12-02', '2026-12-02T00:00:00Z', '<ownershipDocument/>', %s, 'https://www.sec.gov/Archives/edgar/data/1045810/synthetic.xml');
                    """,
                    (acc, NVDA_CIK, hashlib.sha256(b"<ownershipDocument/>").hexdigest()),
                )
                cur.execute(
                    """
                    INSERT INTO form4_parsed_transactions (
                        transaction_id, accession_number, reporting_owner_name, reporting_owner_role, officer_title,
                        is_director, is_officer, is_ten_percent, transaction_date, transaction_code,
                        shares, price_per_share, total_value_usd, ownership_type, is_derivative,
                        signal_type, acquired_disposed, is_positive_buying_conviction,
                        is_open_market_purchase_evidence
                    ) VALUES (
                        'tx-nvda-shadow-1', %s, 'Synthetic Insider', 'Director', 'Director',
                        TRUE, FALSE, FALSE, '2026-12-01', 'P',
                        10000, 150.0, 1500000.0, 'D', FALSE,
                        'OPEN_MARKET_BUY', 'A', TRUE, TRUE
                    );
                    """,
                    (acc,),
                )
                cur.execute(
                    """
                    INSERT INTO sm_source_availability_ledger (accession_number, public_availability_at, source, recorded_at)
                    VALUES (%s, '2026-12-02T00:00:00Z', 'SEC_EDGAR', '2026-12-02T00:00:01Z');
                    """,
                    (acc,),
                )
                inventory = [acc]
                source_hashes = {acc: hashlib.sha256(b"<ownershipDocument/>").hexdigest()}
                cov_status = "COMPLETE"
                receipt_cik = NVDA_CIK
                receipt_ticker = "NVDA"
                watermark = WINDOW_END
                zero_proof = None
            elif mode == "certified_zero":
                # Governed NVDA issuer with ZERO raw Form 4 rows and valid catalog proof
                inventory = []
                source_hashes = {}
                cov_status = "COMPLETE"
                receipt_cik = NVDA_CIK
                receipt_ticker = "NVDA"
                watermark = WINDOW_END
                catalog_obj = {
                    "cik": NVDA_CIK,
                    "tickers": ["NVDA"],
                    "filings": {
                        "recent": {
                            "accessionNumber": ["0001045810-25-000001"],
                            "filingDate": ["2025-01-01"],
                            "acceptanceDateTime": ["2025-01-01T00:00:00Z"],
                            "form": ["10-K"],
                        },
                        "files": [],
                    },
                }
                catalog_bytes = json.dumps(catalog_obj)
                catalog_sha256 = hashlib.sha256(catalog_bytes.encode("utf-8")).hexdigest()
                zero_proof = {
                    "schema_version": 2,
                    "proof_type": "CATALOG_EMPTY_VERIFIED",
                    "issuer_cik": NVDA_CIK,
                    "interval_start": WINDOW_START,
                    "interval_end": WINDOW_END,
                    "catalog_bytes": catalog_bytes,
                    "catalog_sha256": catalog_sha256,
                    "matched_form4_count": 0,
                }
            elif mode == "partial_receipt":
                inventory = []
                source_hashes = {}
                cov_status = "PARTIAL"
                receipt_cik = NVDA_CIK
                receipt_ticker = "NVDA"
                watermark = WINDOW_END
                zero_proof = None
            elif mode == "wrong_cik_receipt":
                inventory = []
                source_hashes = {}
                cov_status = "COMPLETE"
                receipt_cik = "0000320193"
                receipt_ticker = "NVDA"
                watermark = WINDOW_END
                zero_proof = None
            else:
                raise ValueError(f"Unknown mode: {mode}")

            failure_reasons = {
                "schema_version": 2,
                "ticker": receipt_ticker,
                "issuer_cik": receipt_cik,
                "covered_tickers": [receipt_ticker],
                "covered_ciks": [receipt_cik],
                "accession_inventory": inventory,
                "source_hashes": source_hashes,
                "material_gaps": [],
                "public_availability_cutoff": watermark,
            }
            if zero_proof is not None:
                failure_reasons["zero_activity_proof"] = zero_proof

            rec_hash = compute_canonical_receipt_hash(
                schema_version=2,
                ticker=receipt_ticker,
                issuer_cik=receipt_cik,
                interval_start=WINDOW_START_DT,
                interval_end=WINDOW_END_DT,
                certified_watermark=WINDOW_END_DT,
                receipt_version=1,
                supersedes_receipt_id=None,
                accession_inventory=inventory,
                source_hashes=source_hashes,
                material_gaps=[],
                zero_activity_proof=zero_proof,
            )

            cur.execute(
                """
                INSERT INTO sm_reconciliation_receipts (
                    receipt_id, interval_start, interval_end, certified_watermark,
                    receipt_version, expected_count, accounted_count, missing_count,
                    material_gap_count, coverage_status, failure_reasons, reconciliation_hash,
                    release_sha
                ) VALUES (
                    %s, %s, %s, %s,
                    1, %s, %s, 0,
                    0, %s, %s::jsonb, %s,
                    '44020e76'
                );
                """,
                (
                    str(uuid.uuid4()),
                    WINDOW_START,
                    WINDOW_END,
                    watermark,
                    len(inventory),
                    len(inventory),
                    cov_status,
                    json.dumps(failure_reasons),
                    rec_hash,
                ),
            )
        conn.commit()
    finally:
        conn.close()


@contextmanager
def _analytics_test_client(dsn: str, shadow_enabled: bool):
    app = FastAPI()
    app.include_router(analytics_route.router, prefix="/api/v1/analytics")

    env_patch = {
        "DATABASE_URL": dsn,
        "SMART_MONEY_DATABASE_URL": dsn,
        "ARX_STORAGE_BACKEND": "postgres",
        "ARX_SEC_EGRESS_ROLE": "DISABLED",
        "ARX_SMART_MONEY_POSTGRES_READ_ENABLED": "true",
        "ARX_CONTINUOUS_INGESTION_AUTHORIZED": "true",
        "ARX_NVDA_FORM4_SHADOW_SCORING": "true" if shadow_enabled else "false",
    }

    with (
        freeze_time("2026-12-04T00:00:00Z"),
        patch.dict(os.environ, env_patch, clear=False),
        patch.object(analytics_route.yf, "Ticker", _StubTicker),
        patch.object(analytics_route, "market_db", _StubMarketDB()),
        patch.object(analytics_route, "history_db", _StubHistoryDB()),
        patch.object(analytics_route.fred_fetcher, "get_macro_indicators", return_value={}),
        patch.object(analytics_route.catalyst_engine, "get_asset_catalyst_report", return_value={}),
        patch.object(analytics_route, "alpaca_fetcher", None),
    ):
        yield TestClient(app)


def _shadow_evals(caplog) -> list[dict]:
    evals = []
    prefix = "NVDA_FORM4_SHADOW_EVAL: "
    for rec in caplog.records:
        msg = rec.getMessage()
        if msg.startswith(prefix):
            evals.append(ast.literal_eval(msg[len(prefix):]))
    return evals


def test_pg16_real_route_parity_and_shadow_score(caplog):
    dsn = os.environ["NVDA_SHADOW_PG16_TEST_DSN"]
    _reset_and_seed_pg16(dsn, mode="valid_buy")

    caplog.set_level(logging.INFO, logger=analytics_route.logger.name)

    with _analytics_test_client(dsn, shadow_enabled=False) as client:
        resp_off = client.get("/api/v1/analytics/NVDA")
    assert resp_off.status_code == 200, resp_off.text
    assert _shadow_evals(caplog) == []

    caplog.clear()
    with _analytics_test_client(dsn, shadow_enabled=True) as client:
        resp_on = client.get("/api/v1/analytics/NVDA")
    assert resp_on.status_code == 200, resp_on.text
    evals_on = _shadow_evals(caplog)

    # Full public JSON response must be identical with flag off vs on
    assert resp_on.json() == resp_off.json()

    # Flag-on must record a separate non-zero shadow score
    assert len(evals_on) == 1
    ev = evals_on[0]
    assert ev["shadow_scored"] is True
    assert ev["coverage_status"] == "COMPLETE"
    assert ev["smart_money_pillar"]["score"] > 0.0
    assert ev["smart_money_pillar"]["pointContribution"] > 0.0


def test_pg16_real_route_invalid_receipts_and_other_tickers_produce_no_shadow(caplog):
    dsn = os.environ["NVDA_SHADOW_PG16_TEST_DSN"]
    caplog.set_level(logging.INFO, logger=analytics_route.logger.name)

    for mode in ("partial_receipt", "wrong_cik_receipt"):
        _reset_and_seed_pg16(dsn, mode=mode)
        caplog.clear()
        with _analytics_test_client(dsn, shadow_enabled=True) as client:
            resp = client.get("/api/v1/analytics/NVDA")
        assert resp.status_code == 200, resp.text
        evals = _shadow_evals(caplog)
        assert len(evals) == 1
        assert evals[0]["shadow_scored"] is False, f"Expected shadow_scored=False for {mode}: {evals[0]}"

    # Other ticker (AAPL) must not trigger NVDA shadow scoring even with valid NVDA receipt
    _reset_and_seed_pg16(dsn, mode="valid_buy")
    caplog.clear()
    with _analytics_test_client(dsn, shadow_enabled=True) as client:
        resp_aapl = client.get("/api/v1/analytics/AAPL")
    assert resp_aapl.status_code == 200, resp_aapl.text
    assert _shadow_evals(caplog) == []


def test_pg16_real_route_certified_zero_activity_adds_zero_points_and_leaves_composite_unchanged(caplog):
    dsn = os.environ["NVDA_SHADOW_PG16_TEST_DSN"]
    _reset_and_seed_pg16(dsn, mode="certified_zero")
    # Confirm zero raw Form 4 rows exist for NVDA in PG16
    conn = psycopg2.connect(dsn)
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM form4_raw_filings")
        assert cur.fetchone()[0] == 0
    conn.close()

    caplog.set_level(logging.INFO, logger=analytics_route.logger.name)

    with _analytics_test_client(dsn, shadow_enabled=False) as client:
        resp_off = client.get("/api/v1/analytics/NVDA")
    assert resp_off.status_code == 200, resp_off.text

    caplog.clear()
    with _analytics_test_client(dsn, shadow_enabled=True) as client:
        resp_on = client.get("/api/v1/analytics/NVDA")
    assert resp_on.status_code == 200, resp_on.text

    body_off = resp_off.json()
    body_on = resp_on.json()
    assert body_on == body_off

    evals_on = _shadow_evals(caplog)
    assert len(evals_on) == 1
    ev = evals_on[0]
    assert ev["shadow_scored"] is False
    assert ev["coverage_status"] == "COMPLETE"
    assert ev["certified_zero_activity"] is True
    assert ev["sec_form4_status"] == "VERIFIED_NO_ACTIVITY"
    assert ev["smart_money_pillar"]["pointContribution"] == 0.0
    assert ev["confluenceScore"] == body_on["confluence"]["confluenceScore"]
