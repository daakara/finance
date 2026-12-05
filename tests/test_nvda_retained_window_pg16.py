"""Hosted Linux PG16 synthetic fixture tests for NVDA Form 4 shadow inventory scoping,
pre-window holding-only exclusion, missing in-window accession, and preview truncation.
"""
import ast
import hashlib
import json
import logging
import os
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

psycopg2 = pytest.importorskip("psycopg2")
from fastapi import FastAPI
from fastapi.testclient import TestClient
from freezegun import freeze_time

from analyst_dashboard.data.sec_edgar_fetcher import SecEdgarFetcher
from analyst_dashboard.smart_money.storage.postgres_repository import compute_canonical_receipt_hash
from analyst_dashboard.smart_money.storage.postgres_schema import initialize_postgres_schema
from api.routes import analytics as analytics_route

pytestmark = pytest.mark.skipif(
    not os.environ.get("NVDA_SHADOW_PG16_TEST_DSN"),
    reason="Requires isolated hosted PG16 instance (NVDA_SHADOW_PG16_TEST_DSN)",
)

WINDOW_START = "2026-09-01T00:00:00Z"
WINDOW_END = "2026-11-30T21:30:07.108187Z"
WINDOW_START_DT = datetime(2026, 9, 1, 0, 0, 0, tzinfo=timezone.utc)
WINDOW_END_DT = datetime(2026, 11, 30, 21, 30, 7, 108187, tzinfo=timezone.utc)
NVDA_CIK = "0001045810"
AUG24_ACC = "0001045810-26-000824"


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


def _synthetic_filings() -> list[dict]:
    """Build minimal synthetic NVDA filings: 1 pre-window holding-only (Aug 24) + 3 in-window."""
    return [
        {
            "accession_number": AUG24_ACC,
            "filing_date": "2026-08-24",
            "accepted_datetime": "2026-08-24T21:32:04Z",
            "ledger_source": "SEC_EDGAR_BOUNDED_BACKFILL",
            "tx": None,
        },
        {
            "accession_number": "0001045810-26-000902",
            "filing_date": "2026-09-02",
            "accepted_datetime": "2026-09-02T22:07:18Z",
            "ledger_source": "SEC_EDGAR_BOUNDED_BACKFILL",
            "tx": {
                "transaction_id": "syn-tx-1",
                "transaction_date": "2026-09-01",
                "transaction_code": "S",
                "shares": 1000.0,
                "price_per_share": 140.0,
                "total_value_usd": 140000.0,
                "signal_type": "OPEN_MARKET_SALE",
                "acquired_disposed": "D",
                "is_buy": False,
            },
        },
        {
            "accession_number": "0001045810-26-000918",
            "filing_date": "2026-09-18",
            "accepted_datetime": "2026-09-18T21:13:29Z",
            "ledger_source": "SEC_EDGAR_LIVE_PROD",
            "tx": {
                "transaction_id": "syn-tx-2",
                "transaction_date": "2026-09-16",
                "transaction_code": "P",
                "shares": 5000.0,
                "price_per_share": 140.0,
                "total_value_usd": 700000.0,
                "signal_type": "OPEN_MARKET_BUY",
                "acquired_disposed": "A",
                "is_buy": True,
            },
        },
        {
            "accession_number": "0001045810-26-001123",
            "filing_date": "2026-11-23",
            "accepted_datetime": "2026-11-23T21:54:28Z",
            "ledger_source": "SEC_INDEX",
            "tx": {
                "transaction_id": "syn-tx-3",
                "transaction_date": "2026-11-19",
                "transaction_code": "S",
                "shares": 2000.0,
                "price_per_share": 145.0,
                "total_value_usd": 290000.0,
                "signal_type": "OPEN_MARKET_SALE",
                "acquired_disposed": "D",
                "is_buy": False,
            },
        },
    ]


def _seed_synthetic_nvda_and_receipt(dsn: str, *, skip_raw_accession: str | None = None) -> tuple[str, list[str]]:
    filings = _synthetic_filings()
    conn = psycopg2.connect(dsn)
    try:
        with conn.cursor() as cur:
            cur.execute("DROP SCHEMA IF EXISTS public CASCADE; CREATE SCHEMA public;")
        conn.commit()
        initialize_postgres_schema(conn)

        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO governed_issuers (
                    cik, ticker, ticker_aliases, company_name, scannable, universe_build_id, manifest_hash
                ) VALUES (%s, 'NVDA', '[]'::jsonb, 'NVIDIA CORP', TRUE, 'UB-SYNTHETIC-PG16', 'hash_nvda');
                """,
                (NVDA_CIK,),
            )

            source_hashes: dict[str, str] = {}
            for f in filings:
                acc = f["accession_number"]
                xml = "<ownershipDocument/>"
                c_hash = hashlib.sha256(f"{acc}:{xml}".encode()).hexdigest()
                if f["filing_date"] >= "2026-09-01":
                    source_hashes[acc] = c_hash
                if skip_raw_accession and acc == skip_raw_accession:
                    continue
                cur.execute(
                    """
                    INSERT INTO form4_raw_filings (
                        accession_number, cik, ticker, company_name, filing_date,
                        accepted_datetime, xml_content, content_hash, source_url
                    ) VALUES (%s, %s, 'NVDA', 'NVIDIA CORP', %s, %s, %s, %s, %s);
                    """,
                    (
                        acc, NVDA_CIK, f["filing_date"], f["accepted_datetime"],
                        xml, c_hash, f"https://example.invalid/{acc}.xml",
                    ),
                )
                cur.execute(
                    """
                    INSERT INTO sm_source_availability_ledger (
                        accession_number, public_availability_at, source, source_reference
                    ) VALUES (%s, %s, %s, %s);
                    """,
                    (acc, f["accepted_datetime"], f["ledger_source"], f"SYNTHETIC:{acc}"),
                )
                if f["tx"] is not None:
                    tx = f["tx"]
                    cur.execute(
                        """
                        INSERT INTO form4_parsed_transactions (
                            transaction_id, accession_number, transaction_date, transaction_code,
                            shares, price_per_share, total_value_usd, reporting_owner_name,
                            officer_title, is_director, is_officer, is_ten_percent,
                            reporting_owner_role, ownership_type, is_derivative, signal_type,
                            acquired_disposed, is_positive_buying_conviction,
                            is_open_market_purchase_evidence
                        ) VALUES (
                            %s, %s, %s, %s, %s, %s, %s, 'Synthetic Insider',
                            'Director', TRUE, FALSE, FALSE,
                            'Director', 'D', FALSE, %s,
                            %s, %s, %s
                        );
                        """,
                        (
                            tx["transaction_id"], acc, tx["transaction_date"], tx["transaction_code"],
                            tx["shares"], tx["price_per_share"], tx["total_value_usd"],
                            tx["signal_type"], tx["acquired_disposed"], tx["is_buy"], tx["is_buy"],
                        ),
                    )

            inventory = sorted(source_hashes.keys())
            assert len(inventory) == 3

            receipt_id = str(uuid.uuid4())
            failure_reasons = {
                "schema_version": 2,
                "ticker": "NVDA",
                "issuer_cik": NVDA_CIK,
                "covered_tickers": ["NVDA"],
                "covered_ciks": [NVDA_CIK],
                "accession_inventory": inventory,
                "source_hashes": source_hashes,
                "material_gaps": [],
                "public_availability_cutoff": WINDOW_END,
            }
            rec_hash = compute_canonical_receipt_hash(
                schema_version=2,
                ticker="NVDA",
                issuer_cik=NVDA_CIK,
                interval_start=WINDOW_START_DT,
                interval_end=WINDOW_END_DT,
                certified_watermark=WINDOW_END_DT,
                receipt_version=1,
                supersedes_receipt_id=None,
                accession_inventory=inventory,
                source_hashes=source_hashes,
                material_gaps=[],
                zero_activity_proof=None,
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
                    0, 'COMPLETE', %s::jsonb, %s,
                    'synthetic-ci-test'
                );
                """,
                (
                    receipt_id,
                    WINDOW_START,
                    WINDOW_END,
                    WINDOW_END,
                    len(inventory),
                    len(inventory),
                    json.dumps(failure_reasons),
                    rec_hash,
                ),
            )
        conn.commit()
        return receipt_id, inventory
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


def test_pg16_synthetic_window_inventory_scoping_and_parity(caplog):
    dsn = os.environ["NVDA_SHADOW_PG16_TEST_DSN"]
    _, inventory = _seed_synthetic_nvda_and_receipt(dsn)

    env_patch = {
        "DATABASE_URL": dsn,
        "SMART_MONEY_DATABASE_URL": dsn,
        "ARX_STORAGE_BACKEND": "postgres",
        "ARX_SEC_EGRESS_ROLE": "DISABLED",
        "ARX_SMART_MONEY_POSTGRES_READ_ENABLED": "true",
        "ARX_CONTINUOUS_INGESTION_AUTHORIZED": "true",
        "ARX_NVDA_FORM4_SHADOW_SCORING": "true",
    }
    with patch.dict(os.environ, env_patch, clear=False):
        fetcher = SecEdgarFetcher()
        public_env = fetcher.get_recent_filings_envelope("NVDA")
        shadow_env = fetcher.get_shadow_form4_envelope("NVDA")

    # Public envelope remains unchanged (4 rows including pre-window holding-only Aug 24)
    assert len(public_env["items"]) == 4
    assert any(it["accession_number"] == AUG24_ACC for it in public_env["items"])

    # Shadow envelope selects strictly the 3 validated receipt accessions (Aug 24 ignored)
    assert shadow_env is not None
    assert shadow_env["status"] == "AVAILABLE_WITH_RESULTS"
    assert len(shadow_env["items"]) == 3
    assert all(it["accession_number"] != AUG24_ACC for it in shadow_env["items"])
    assert sorted(it["accession_number"] for it in shadow_env["items"]) == inventory

    caplog.set_level(logging.INFO, logger=analytics_route.logger.name)
    with _analytics_test_client(dsn, shadow_enabled=False) as client:
        resp_off = client.get("/api/v1/analytics/NVDA")
    assert resp_off.status_code == 200, resp_off.text

    caplog.clear()
    with _analytics_test_client(dsn, shadow_enabled=True) as client:
        resp_on = client.get("/api/v1/analytics/NVDA")
    assert resp_on.status_code == 200, resp_on.text
    assert resp_on.json() == resp_off.json()

    prefix = "NVDA_FORM4_SHADOW_EVAL: "
    evals = [
        ast.literal_eval(rec.getMessage()[len(prefix):])
        for rec in caplog.records
        if rec.getMessage().startswith(prefix)
    ]
    assert len(evals) == 1
    assert evals[0]["shadow_scored"] is True
    assert evals[0]["coverage_status"] == "COMPLETE"


def test_pg16_missing_in_window_accession_and_truncation_fail_closed(caplog):
    dsn = os.environ["NVDA_SHADOW_PG16_TEST_DSN"]
    _, full_inv = _seed_synthetic_nvda_and_receipt(dsn)
    missing_target = full_inv[-1]
    _seed_synthetic_nvda_and_receipt(dsn, skip_raw_accession=missing_target)

    caplog.set_level(logging.INFO, logger=analytics_route.logger.name)
    with _analytics_test_client(dsn, shadow_enabled=True) as client:
        resp = client.get("/api/v1/analytics/NVDA")
    assert resp.status_code == 200
    prefix = "NVDA_FORM4_SHADOW_EVAL: "
    evals = [
        ast.literal_eval(rec.getMessage()[len(prefix):])
        for rec in caplog.records
        if rec.getMessage().startswith(prefix)
    ]
    assert len(evals) == 1
    assert evals[0]["shadow_scored"] is False

    # Seed >25 filings post-cutoff so public LIMIT 25 truncates an in-window filing
    _, inventory = _seed_synthetic_nvda_and_receipt(dsn)
    conn = psycopg2.connect(dsn)
    try:
        with conn.cursor() as cur:
            for idx in range(25):
                extra_acc = f"0001045810-26-9900{idx:02d}"
                cur.execute(
                    """
                    INSERT INTO form4_raw_filings (
                        accession_number, cik, ticker, company_name, filing_date,
                        accepted_datetime, xml_content, content_hash, source_url
                    ) VALUES (%s, %s, 'NVDA', 'NVIDIA CORP', '2026-12-02', '2026-12-02T00:00:00Z', '<ownershipDocument/>', %s, 'https://example.invalid/x.xml');
                    """,
                    (extra_acc, NVDA_CIK, hashlib.sha256(extra_acc.encode()).hexdigest()),
                )
        conn.commit()
    finally:
        conn.close()

    env_patch = {
        "DATABASE_URL": dsn,
        "SMART_MONEY_DATABASE_URL": dsn,
        "ARX_STORAGE_BACKEND": "postgres",
        "ARX_SEC_EGRESS_ROLE": "DISABLED",
        "ARX_SMART_MONEY_POSTGRES_READ_ENABLED": "true",
        "ARX_CONTINUOUS_INGESTION_AUTHORIZED": "true",
        "ARX_NVDA_FORM4_SHADOW_SCORING": "true",
    }
    with patch.dict(os.environ, env_patch, clear=False):
        fetcher = SecEdgarFetcher()
        public_env_trunc = fetcher.get_recent_filings_envelope("NVDA")
        shadow_env_full = fetcher.get_shadow_form4_envelope("NVDA")

    assert len(public_env_trunc["items"]) == 25
    assert len(shadow_env_full["items"]) == 3

    public_env_trunc["receipt_accession_inventory"] = inventory
    with patch.dict(os.environ, env_patch, clear=False), patch.object(
        SecEdgarFetcher, "get_shadow_form4_envelope", return_value=None
    ):
        res_trunc = analytics_route.evaluate_nvda_form4_shadow_score(
            "NVDA", public_env_trunc, {"current_price": 140.0}, None, None, None, None
        )
    assert res_trunc["shadow_scored"] is False
    assert res_trunc["reason"].startswith("MISSING_REQUIRED_INVENTORY_ACCESSIONS:")
