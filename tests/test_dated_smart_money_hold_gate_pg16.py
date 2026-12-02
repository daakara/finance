"""PostgreSQL 16 regression tests for dated Smart Money analytics HOLD_SEC_001 gate."""

from __future__ import annotations

from datetime import date, datetime, timezone
import hashlib
import json
import os
import tempfile
from urllib.parse import urlsplit, urlunsplit
import uuid

import pytest

pytestmark = pytest.mark.tier2c

psycopg2 = pytest.importorskip("psycopg2")

from analyst_dashboard.analyzers.smart_money import SmartMoneyEngine  # noqa: E402
from analyst_dashboard.smart_money.storage import get_smart_money_scanner_runner  # noqa: E402
from analyst_dashboard.smart_money.storage.postgres_schema import initialize_postgres_schema  # noqa: E402
from api.routes.analytics import _build_smart_money_confluence_inputs  # noqa: E402


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture()
def pg16_can_dsn():
    admin_dsn = os.environ.get("PG16_TEST_DATABASE_URL")
    server = None
    tmpdir = None
    if not admin_dsn:
        pgserver = pytest.importorskip("pgserver")
        tmpdir = tempfile.mkdtemp(prefix="pg16_web_hold_")
        server = pgserver.get_server(tmpdir)
        admin_dsn = server.get_uri()

    suffix = uuid.uuid4().hex[:8]
    can_db = f"sim_web_{suffix}"
    parsed = urlsplit(admin_dsn)

    admin_conn = psycopg2.connect(admin_dsn)
    admin_conn.autocommit = True
    with admin_conn.cursor() as cur:
        cur.execute("SELECT current_setting('server_version_num')::int")
        ver_num = cur.fetchone()[0]
        assert 160000 <= ver_num < 170000, f"Expected PostgreSQL 16, got {ver_num}"
        cur.execute(f"CREATE DATABASE {can_db}")
    admin_conn.close()

    can_dsn = urlunsplit((parsed.scheme, parsed.netloc, f"/{can_db}", parsed.query, parsed.fragment))
    with psycopg2.connect(can_dsn) as conn:
        initialize_postgres_schema(conn)

    try:
        yield can_dsn
    finally:
        if server is not None:
            server.cleanup()
        else:
            drop_conn = psycopg2.connect(admin_dsn)
            drop_conn.autocommit = True
            with drop_conn.cursor() as cur:
                cur.execute(f"DROP DATABASE IF EXISTS {can_db} WITH (FORCE)")
            drop_conn.close()


def test_dated_analytics_hold_gate_and_frozen_snapshot_pg16(pg16_can_dsn, monkeypatch):
    acc = "0001140361-26-045775"
    xml = "<ownershipDocument><issuer><issuerCik>0000320193</issuerCik><issuerTradingSymbol>AAPL</issuerTradingSymbol></issuer></ownershipDocument>"
    ts = datetime(2026, 11, 25, 21, 0, 0, tzinfo=timezone.utc)
    snap_id = "SNAP_SM_1792939989_48f30db6"

    with psycopg2.connect(pg16_can_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO form4_raw_filings (
                    accession_number, cik, ticker, company_name, filing_date,
                    accepted_datetime, xml_content, content_hash, source_url
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (acc, "0000320193", "AAPL", "Apple Inc.", date(2026, 11, 25), ts, xml, _sha256(xml), f"https://www.sec.gov/Archives/{acc}.xml"),
            )
            cur.execute(
                """
                INSERT INTO form4_parsed_transactions (
                    transaction_id, accession_number, transaction_date, transaction_code,
                    shares, price_per_share, total_value_usd, reporting_owner_name,
                    reporting_owner_role, ownership_type, is_derivative, signal_type,
                    acquired_disposed, is_positive_buying_conviction, is_open_market_purchase_evidence
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (f"{acc}:NON_DERIVATIVE:0", acc, date(2026, 11, 24), "P", 100, 225, 22500, "Tim Cook", "CEO", "D", False, "OPEN_MARKET_PURCHASE", "A", True, True),
            )
            cur.execute(
                """
                INSERT INTO sm_source_availability_ledger (
                    accession_number, public_availability_at, source, source_reference
                )
                VALUES (%s, %s, %s, %s)
                """,
                (acc, ts, "SEC_EDGAR_HISTORICAL_BACKFILL", f"https://www.sec.gov/Archives/{acc}.xml"),
            )
            cur.execute(
                """
                INSERT INTO scanner_snapshots (
                    snapshot_id, scanner_type, generated_at, as_of_watermark,
                    universe_build_id, status, candidate_count, payload, snapshot_hash
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                """,
                (
                    snap_id,
                    "SMART_MONEY",
                    datetime(2026, 10, 25, 14, 53, 8, tzinfo=timezone.utc),
                    datetime(2026, 10, 25, 14, 53, 8, tzinfo=timezone.utc),
                    "UB-US-EQUITIES-20261025-001",
                    "ACTIVE",
                    0,
                    json.dumps({"snapshot_id": snap_id, "results": []}),
                    _sha256(snap_id),
                ),
            )
            cur.execute(
                """
                INSERT INTO scanner_active_snapshots (scanner_type, snapshot_id, activated_at, run_id)
                VALUES (%s, %s, %s, %s)
                """,
                ("SMART_MONEY", snap_id, datetime(2026, 10, 25, 14, 53, 8, tzinfo=timezone.utc), "RUN_SM_1792939989_bb71ef"),
            )

    monkeypatch.setenv("SMART_MONEY_DATABASE_URL", pg16_can_dsn)
    monkeypatch.setenv("ARX_STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("ARX_SMART_MONEY_POSTGRES_READ_ENABLED", "true")
    monkeypatch.setenv("ARX_CONTINUOUS_INGESTION_AUTHORIZED", "false")

    # 1. Dated analytics under HOLD_SEC_001 must expose neither the newly transferred filing nor score inputs.
    eval_res = SmartMoneyEngine.evaluate_smart_money_feeds(
        symbol="AAPL",
        window_days=90,
        evaluation_date="2026-11-30",
    )
    assert eval_res["feeds"]["sec_form4"]["status"] == "PIPELINE_PENDING"
    assert eval_res["feeds"]["sec_form4"]["observations"] == []
    assert eval_res["secForm4Trades"] == []
    assert eval_res["confluence_inputs"] is None

    conf_inputs = _build_smart_money_confluence_inputs("AAPL", evaluation_date="2026-11-30")
    assert conf_inputs is None

    # 2. Frozen snapshot reader remains intact while HOLD_SEC_001 is active.
    snap_env = get_smart_money_scanner_runner().get_active_or_latest_snapshot()
    assert snap_env.get("snapshot_id") == snap_id

    # 3. Postgres read disablement flag blocks dated reads independently even when authorized.
    monkeypatch.setenv("ARX_CONTINUOUS_INGESTION_AUTHORIZED", "true")
    monkeypatch.setenv("ARX_SMART_MONEY_POSTGRES_READ_ENABLED", "false")
    disabled_res = SmartMoneyEngine.evaluate_smart_money_feeds(
        symbol="AAPL",
        window_days=90,
        evaluation_date="2026-11-30",
    )
    assert disabled_res["feeds"]["sec_form4"]["observations"] == []
    assert disabled_res["confluence_inputs"] is None
