"""Hosted Linux PG16 replay of the retained NVDA window (2026-09-01 .. 2026-11-30T21:30:07.108187Z)
verifying inventory-scoped shadow selection, August 24 exclusion, and fail-closed missing accessions.
"""
import ast
import hashlib
import json
import logging
import os
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

psycopg2 = pytest.importorskip("psycopg2")
from fastapi import FastAPI
from fastapi.testclient import TestClient
from freezegun import freeze_time

from analyst_dashboard.data.sec_edgar_fetcher import SecEdgarFetcher
from analyst_dashboard.smart_money.storage.postgres_repository import (
    PostgresSmartMoneyRepository,
    compute_canonical_receipt_hash,
)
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
AUG24_ACC = "0001347842-26-000015"
DUMP_PATH = Path(__file__).parent / "nvda_retained_dump.json"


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


def _seed_retained_nvda_and_receipt(dsn: str, *, skip_raw_accession: str | None = None) -> tuple[str, list[str]]:
    dump = json.loads(DUMP_PATH.read_text())
    conn = psycopg2.connect(dsn)
    try:
        with conn.cursor() as cur:
            cur.execute("DROP SCHEMA IF EXISTS public CASCADE; CREATE SCHEMA public;")
        conn.commit()
        initialize_postgres_schema(conn)

        with conn.cursor() as cur:
            for g in dump["governed_issuers"]:
                cur.execute(
                    """
                    INSERT INTO governed_issuers (
                        cik, ticker, ticker_aliases, company_name, sic, fiscal_year_end,
                        scannable, universe_build_id, manifest_hash, updated_at
                    ) VALUES (%s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    (
                        g["cik"], g["ticker"], json.dumps(g.get("ticker_aliases") or []),
                        g["company_name"], g.get("sic"), g.get("fiscal_year_end"),
                        g["scannable"], g["universe_build_id"], g["manifest_hash"], g["updated_at"],
                    ),
                )

            for r in dump["form4_raw_filings"]:
                if skip_raw_accession and r["accession_number"] == skip_raw_accession:
                    continue
                cur.execute(
                    """
                    INSERT INTO form4_raw_filings (
                        accession_number, cik, ticker, company_name, filing_date,
                        accepted_datetime, xml_content, content_hash, source_url, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    (
                        r["accession_number"], r["cik"], r["ticker"], r["company_name"],
                        r["filing_date"], r["accepted_datetime"], r["xml_content"],
                        r["content_hash"], r["source_url"], r["created_at"],
                    ),
                )

            for t in dump["form4_parsed_transactions"]:
                if skip_raw_accession and t["accession_number"] == skip_raw_accession:
                    continue
                cur.execute(
                    """
                    INSERT INTO form4_parsed_transactions (
                        transaction_id, accession_number, transaction_date, transaction_code,
                        shares, price_per_share, total_value_usd, reporting_owner_name,
                        officer_title, is_director, is_officer, is_ten_percent,
                        reporting_owner_role, ownership_type, is_derivative, signal_type,
                        acquired_disposed, is_positive_buying_conviction,
                        is_open_market_purchase_evidence, created_at
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                    );
                    """,
                    (
                        t["transaction_id"], t["accession_number"], t["transaction_date"],
                        t["transaction_code"], t["shares"], t["price_per_share"],
                        t["total_value_usd"], t["reporting_owner_name"], t.get("officer_title"),
                        t["is_director"], t["is_officer"], t["is_ten_percent"],
                        t["reporting_owner_role"], t["ownership_type"], t["is_derivative"],
                        t["signal_type"], t["acquired_disposed"],
                        t["is_positive_buying_conviction"], t["is_open_market_purchase_evidence"],
                        t["created_at"],
                    ),
                )

            for l in dump["sm_source_availability_ledger"]:
                if skip_raw_accession and l["accession_number"] == skip_raw_accession:
                    continue
                cur.execute(
                    """
                    INSERT INTO sm_source_availability_ledger (
                        accession_number, public_availability_at, source, source_reference, recorded_at
                    ) VALUES (%s, %s, %s, %s, %s);
                    """,
                    (
                        l["accession_number"], l["public_availability_at"],
                        l["source"], l["source_reference"], l["recorded_at"],
                    ),
                )

            for a in dump["sm_amendments"]:
                cur.execute(
                    """
                    INSERT INTO sm_amendments (
                        amendment_accession, base_accession, amendment_number, resolution_status, resolved_at
                    ) VALUES (%s, %s, %s, %s, %s);
                    """,
                    (
                        a["amendment_accession"], a["base_accession"],
                        a["amendment_number"], a["resolution_status"], a["resolved_at"],
                    ),
                )

            window_filings = [
                r for r in dump["form4_raw_filings"]
                if str(r["filing_date"]) >= "2026-09-01" and str(r["filing_date"]) <= "2026-11-30"
            ]
            inventory = sorted(r["accession_number"] for r in window_filings)
            source_hashes = {r["accession_number"]: r["content_hash"] for r in window_filings}
            assert len(inventory) == 16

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
                    'fb14b807457044a23703a8947eaad41ea9285c05'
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


def test_pg16_retained_window_inventory_scoping_and_parity(caplog):
    dsn = os.environ["NVDA_SHADOW_PG16_TEST_DSN"]
    receipt_id, inventory = _seed_retained_nvda_and_receipt(dsn)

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

    # Public envelope remains unchanged (17 rows including Aug 24)
    assert len(public_env["items"]) == 17
    assert any(it["accession_number"] == AUG24_ACC for it in public_env["items"])

    # Shadow envelope selects strictly the 16 validated receipt accessions (Aug 24 ignored)
    assert shadow_env is not None
    assert shadow_env["status"] == "AVAILABLE_WITH_RESULTS"
    assert len(shadow_env["items"]) == 16
    assert all(it["accession_number"] != AUG24_ACC for it in shadow_env["items"])
    assert sorted(it["accession_number"] for it in shadow_env["items"]) == inventory

    backfill_accs = sorted(
        it["accession_number"]
        for it in shadow_env["items"]
        if it.get("ledger_source") == "SEC_EDGAR_BOUNDED_BACKFILL"
    )
    assert len(backfill_accs) == 7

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
    ev = evals[0]
    assert ev["shadow_scored"] is True
    assert ev["coverage_status"] == "COMPLETE"
    assert ev["eligible_tx_count"] > 0

    print("RETAINED_SHADOW_REPORT:", json.dumps({
        "receipt_id": receipt_id,
        "public_items_len": len(public_env["items"]),
        "shadow_items_len": len(shadow_env["items"]),
        "aug24_ignored_in_shadow": all(it["accession_number"] != AUG24_ACC for it in shadow_env["items"]),
        "backfill_accessions_count": len(backfill_accs),
        "backfill_accessions": backfill_accs,
        "public_confluence_score": resp_on.json()["confluence"]["confluenceScore"],
        "shadow_eval": ev,
    }, sort_keys=True, default=str))


def test_pg16_missing_in_window_accession_and_truncation_fail_closed(caplog):
    dsn = os.environ["NVDA_SHADOW_PG16_TEST_DSN"]
    # 1. Seed receipt requiring all 16 accessions while omitting one in-window accession from raw/ledger/tx
    _, full_inv = _seed_retained_nvda_and_receipt(dsn)
    missing_target = full_inv[-1]
    _seed_retained_nvda_and_receipt(dsn, skip_raw_accession=missing_target)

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

    # 2. Seed >25 filings so public LIMIT 25 truncates an in-window filing:
    #    - public preview remains capped at 25
    #    - shadow reader selects all 16 inventory accessions without truncation
    #    - direct evaluation of a truncated preview fails closed
    _, inventory = _seed_retained_nvda_and_receipt(dsn)
    conn = psycopg2.connect(dsn)
    try:
        with conn.cursor() as cur:
            for idx in range(12):
                extra_acc = f"0001045810-26-9900{idx:02d}"
                cur.execute(
                    """
                    INSERT INTO form4_raw_filings (
                        accession_number, cik, ticker, company_name, filing_date,
                        accepted_datetime, xml_content, content_hash, source_url
                    ) VALUES (%s, %s, 'NVDA', 'NVIDIA CORP', '2026-11-29', '2026-11-29T00:00:00Z', '<ownershipDocument/>', %s, 'https://example.invalid/x.xml');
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
    assert len(shadow_env_full["items"]) == 16

    # If a truncated envelope reaches evaluate_nvda_form4_shadow_score without shadow override, fail closed
    public_env_trunc["receipt_accession_inventory"] = inventory
    with patch.dict(os.environ, env_patch, clear=False), patch.object(
        SecEdgarFetcher, "get_shadow_form4_envelope", return_value=None
    ):
        res_trunc = analytics_route.evaluate_nvda_form4_shadow_score(
            "NVDA", public_env_trunc, {"current_price": 140.0}, None, None, None, None
        )
    assert res_trunc["shadow_scored"] is False
    assert res_trunc["reason"].startswith("MISSING_REQUIRED_INVENTORY_ACCESSIONS:")
