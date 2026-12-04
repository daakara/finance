"""Tests for governed ticker alias (shared CIK) resolution and certified VERIFIED_ZERO accounting (#165)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from unittest.mock import patch

import pgserver
import psycopg2
import pytest

from analyst_dashboard.analyzers.scanner_runner import SmartMoneyScannerRunner
from analyst_dashboard.analyzers.smart_money import SmartMoneyEngine
from analyst_dashboard.smart_money.radar_adapter import RadarSmartMoneyAdapter
from analyst_dashboard.smart_money.storage.postgres_repository import PostgresSmartMoneyRepository
from analyst_dashboard.smart_money.storage.postgres_schema import initialize_postgres_schema

RELEASE_SHA = "35972de300000000000000000000000000000000"
START = "2026-09-05T00:00:00Z"
END = "2026-12-04T23:59:59Z"


@pytest.fixture
def pg16_repo():
    pgdata = tempfile.mkdtemp(prefix="pg16_shared_cik_")
    server = pgserver.get_server(pgdata)
    db_name = "sm_shared_cik_test"
    try:
        base_dsn = server.get_uri()
        base_part, _, q_part = base_dsn.partition("?")
        admin_conn = psycopg2.connect(base_dsn)
        admin_conn.autocommit = True
        with admin_conn.cursor() as cur:
            cur.execute(f"CREATE DATABASE {db_name};")
        admin_conn.close()
        dsn = base_part.rsplit("/", 1)[0] + f"/{db_name}" + (f"?{q_part}" if q_part else "")
        with psycopg2.connect(dsn) as conn:
            initialize_postgres_schema(conn)
        yield PostgresSmartMoneyRepository(dsn=dsn), dsn
    finally:
        try:
            server.cleanup()
        except Exception:
            pass
        shutil.rmtree(pgdata, ignore_errors=True)


def test_shared_cik_alias_and_verified_zero_pg16(pg16_repo):
    repo, dsn = pg16_repo

    # 1. Governed issuer mapping: GOOG primary + GOOGL alias on 0001652044; ACLS zero-activity on 0001113232
    repo.save_governed_issuers([
        {
            "cik": "0001652044",
            "ticker": "GOOG",
            "ticker_aliases": ["GOOGL"],
            "company_name": "ALPHABET INC",
            "scannable": True,
            "universe_build_id": "UB-TEST",
            "manifest_hash": "a" * 64,
        },
        {
            "cik": "0001113232",
            "ticker": "ACLS",
            "company_name": "AXCELIS TECHNOLOGIES",
            "scannable": True,
            "universe_build_id": "UB-TEST",
            "manifest_hash": "b" * 64,
        },
    ])

    assert repo.get_governed_issuer("GOOG")["cik"] == "0001652044"
    assert repo.get_governed_issuer("GOOGL")["cik"] == "0001652044"
    assert repo.get_governed_issuer("UNMAPPED") is None

    # 2. Seed one open-market purchase under f.ticker = 'GOOG' (0001652044)
    goog_acc = "0001652044-26-000022"
    xml_body = "<ownershipDocument><issuer><issuerCik>0001652044</issuerCik></issuer></ownershipDocument>"
    xml_sha = hashlib.sha256(xml_body.encode("utf-8")).hexdigest()
    with psycopg2.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO form4_raw_filings (
                accession_number, cik, ticker, company_name, filing_date,
                accepted_datetime, xml_content, content_hash, source_url
            ) VALUES (%s, '0001652044', 'GOOG', 'ALPHABET INC', '2026-10-15', '2026-10-15T21:00:00Z', %s, %s, 'https://sec.gov/goog.xml')
            """,
            (goog_acc, xml_body, xml_sha),
        )
        cur.execute(
            """
            INSERT INTO sm_source_availability_ledger (
                accession_number, public_availability_at, source, source_reference
            ) VALUES (%s, '2026-10-15T21:00:00Z', 'SEC_EDGAR_LIVE_PROD', 'https://sec.gov/goog.xml')
            """,
            (goog_acc,),
        )
        cur.execute(
            """
            INSERT INTO form4_parsed_transactions (
                transaction_id, accession_number, transaction_date, transaction_code,
                shares, price_per_share, total_value_usd, reporting_owner_name,
                reporting_owner_role, ownership_type, is_positive_buying_conviction,
                is_open_market_purchase_evidence
            ) VALUES (%s, %s, '2026-10-14', 'P', 100, 150.0, 15000.0, 'INSIDER', 'Officer', 'D', TRUE, TRUE)
            """,
            (f"{goog_acc}:NON_DERIVATIVE:0", goog_acc),
        )
        conn.commit()

    repo.record_issuer_coverage_receipt(
        ticker="GOOG",
        issuer_cik="0001652044",
        interval_start=START,
        interval_end=END,
        certified_watermark=END,
        accession_inventory=[goog_acc],
        source_hashes={goog_acc: xml_sha},
        material_gaps=[],
        coverage_status="COMPLETE",
        release_sha=RELEASE_SHA,
    )

    # 3. Seed valid zero-activity catalog receipt for ACLS
    acls_cat = json.dumps({
        "cik": "0001113232",
        "tickers": ["ACLS"],
        "filings": {
            "recent": {
                "accessionNumber": ["0001113232-26-000001", "0001113232-26-000000"],
                "form": ["10-Q", "10-K"],
                "filingDate": ["2026-11-01", "2026-08-15"],
                "acceptanceDateTime": ["2026-11-01T20:00:00Z", "2026-08-15T20:00:00Z"],
            },
            "files": [],
        },
    }).encode("utf-8")
    acls_cat_sha = hashlib.sha256(acls_cat).hexdigest()
    repo.record_issuer_coverage_receipt(
        ticker="ACLS",
        issuer_cik="0001113232",
        interval_start=START,
        interval_end=END,
        certified_watermark=END,
        accession_inventory=[],
        source_hashes={},
        material_gaps=[],
        coverage_status="COMPLETE",
        release_sha=RELEASE_SHA,
        zero_activity_proof={
            "catalog_type": "SEC_SUBMISSIONS_INDEX",
            "catalog_sha256": acls_cat_sha,
            "source_catalog_hash": acls_cat_sha,
            "catalog_bytes": acls_cat.decode("utf-8"),
        },
    )

    # Verify get_bulk_transactions_as_of returns 0001652044 trades for both GOOG and GOOGL
    bulk = repo.get_bulk_transactions_as_of(END, ["GOOG", "GOOGL", "ACLS"], "2026-09-05")
    assert len(bulk["GOOG"]) == 1
    assert len(bulk["GOOGL"]) == 1
    assert len(bulk["ACLS"]) == 0

    env = {
        "ARX_STORAGE_BACKEND": "postgres",
        "SMART_MONEY_DATABASE_URL": dsn,
        "DATABASE_URL": dsn,
        "ARX_CONTINUOUS_INGESTION_AUTHORIZED": "true",
        "ARX_ALLOW_READ_ONLY_SM": "1",
        "ARX_SEC_EGRESS_ROLE": "DISABLED",
    }
    with patch.dict(os.environ, env):
        # RadarSmartMoneyAdapter resolves both share classes and ACLS zero activity
        r_goog = RadarSmartMoneyAdapter.get_radar_insider_trades("GOOG", as_of=END, postgres_repo=repo)
        r_googl = RadarSmartMoneyAdapter.get_radar_insider_trades("GOOGL", as_of=END, postgres_repo=repo)
        r_acls = RadarSmartMoneyAdapter.get_radar_insider_trades("ACLS", as_of=END, postgres_repo=repo)
        assert r_goog["status"] == "VERIFIED" and r_goog["issuer_cik"] == "0001652044"
        assert r_googl["status"] == "VERIFIED" and r_googl["issuer_cik"] == "0001652044"
        assert r_acls["status"] == "VERIFIED_ZERO" and r_acls["issuer_cik"] == "0001113232"

        # SmartMoneyEngine keeps VERIFIED_ZERO distinct from directional signals
        ev_acls = SmartMoneyEngine.evaluate_smart_money_feeds("ACLS", window_days=90, as_of=END)
        assert ev_acls["overall_status"] == "VERIFIED_ZERO"
        assert ev_acls["overall_direction"] == "NONE"
        assert ev_acls["feeds"]["sec_form4"]["status"] == "VERIFIED_ZERO"

        # Preview snapshot retains separate rows, counts VERIFIED_ZERO in data_complete_count,
        # excludes VERIFIED_ZERO from matched_count, and leaves uncertified tickers pending.
        preview = SmartMoneyScannerRunner().build_canonical_preview_snapshot(
            as_of_watermark=END,
            universe_symbols=["GOOG", "GOOGL", "ACLS", "UNCERT"],
            persist=False,
        )
        cov = preview["provenance"]["coverage_metadata"]
        by_sym = {r["symbol"]: r for r in preview["results"]}
        assert len(preview["results"]) == 4
        assert by_sym["GOOG"]["scanner_evidence"]["observation_status"] == "VERIFIED"
        assert by_sym["GOOGL"]["scanner_evidence"]["observation_status"] == "VERIFIED"
        assert by_sym["ACLS"]["scanner_evidence"]["observation_status"] == "VERIFIED_ZERO"
        assert by_sym["ACLS"]["scanner_evidence"]["direction"] == "NONE"
        assert by_sym["ACLS"]["score"] == 0.0
        assert by_sym["UNCERT"]["scanner_evidence"]["observation_status"] == "PIPELINE_PENDING"
        assert cov["data_complete_count"] == 3
        assert cov["matched_count"] == 2
        assert cov["verified_zero_count"] == 1
        assert cov["unavailable_symbol_count"] == 1


def test_schema_upgrade_twice_preserves_rows_and_blocks_ambiguous_or_invalid_zero(pg16_repo):
    repo, dsn = pg16_repo

    # Simulate pre-PR schema without ticker_aliases column and seed existing rows
    with psycopg2.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("ALTER TABLE governed_issuers DROP COLUMN IF EXISTS ticker_aliases;")
        cur.execute(
            """
            INSERT INTO governed_issuers (cik, ticker, company_name, scannable, universe_build_id, manifest_hash)
            VALUES ('0001045810', 'NVDA', 'NVIDIA CORP', TRUE, 'UB-LEGACY', %s)
            ON CONFLICT (cik) DO NOTHING;
            """,
            ("c" * 64,),
        )
        conn.commit()

    # Run initialize_postgres_schema twice -> idempotent, existing rows survive
    with psycopg2.connect(dsn) as conn:
        initialize_postgres_schema(conn)
        initialize_postgres_schema(conn)

    nvda = repo.get_governed_issuer("NVDA")
    assert nvda is not None and nvda["cik"] == "0001045810"
    assert nvda["ticker_aliases"] == []

    # Supported population path: separate rows for same CIK merge into primary + trusted alias,
    # while an ambiguous alias claimed by two distinct CIKs is excluded.
    repo.save_governed_issuers([
        {
            "cik": "0001652044",
            "ticker": "GOOG",
            "ticker_aliases": ["AMBIG"],
            "company_name": "ALPHABET INC",
            "scannable": True,
            "universe_build_id": "UB-TEST",
            "manifest_hash": "a" * 64,
        },
        {
            "cik": "0001652044",
            "ticker": "GOOGL",
            "company_name": "ALPHABET INC",
            "scannable": True,
            "universe_build_id": "UB-TEST",
            "manifest_hash": "a" * 64,
        },
        {
            "cik": "0001113232",
            "ticker": "ACLS",
            "ticker_aliases": ["AMBIG"],
            "company_name": "AXCELIS TECHNOLOGIES",
            "scannable": True,
            "universe_build_id": "UB-TEST",
            "manifest_hash": "b" * 64,
        },
        {
            "cik": "0001999999",
            "ticker": "NOPROOF",
            "company_name": "NO PROOF CORP",
            "scannable": True,
            "universe_build_id": "UB-TEST",
            "manifest_hash": "d" * 64,
        },
    ])

    goog = repo.get_governed_issuer("GOOG")
    googl = repo.get_governed_issuer("GOOGL")
    assert goog["cik"] == "0001652044" and googl["cik"] == "0001652044"
    assert "AMBIG" not in goog["ticker_aliases"]
    assert repo.get_governed_issuer("AMBIG") is None

    # Idempotent second save_governed_issuers call with existing rows + FOX/FOXA, NWS/NWSA
    # must preserve sic/fiscal_year_end and reject primary-ticker collisions (NVDA)
    with psycopg2.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("UPDATE governed_issuers SET sic = '7370', fiscal_year_end = '1231' WHERE cik = '0001652044';")
        conn.commit()
    idemp_batch = [
        {"cik": "0001652044", "ticker": "GOOG", "ticker_aliases": ["GOOGL", "NVDA"], "company_name": "ALPHABET INC", "scannable": True, "universe_build_id": "UB-TEST", "manifest_hash": "a" * 64},
        {"cik": "0001754301", "ticker": "FOX", "ticker_aliases": ["FOXA"], "company_name": "FOX CORP", "scannable": True, "universe_build_id": "UB-TEST", "manifest_hash": "e" * 64},
        {"cik": "0001564708", "ticker": "NWS", "ticker_aliases": ["NWSA"], "company_name": "NEWS CORP", "scannable": True, "universe_build_id": "UB-TEST", "manifest_hash": "f" * 64},
    ]
    repo.save_governed_issuers(idemp_batch)
    repo.save_governed_issuers(idemp_batch)
    goog2 = repo.get_governed_issuer("GOOG")
    assert goog2["sic"] == "7370" and goog2["fiscal_year_end"] == "1231"
    assert "NVDA" not in goog2["ticker_aliases"]
    assert repo.get_governed_issuer("FOXA")["cik"] == "0001754301"
    assert repo.get_governed_issuer("NWSA")["cik"] == "0001564708"
    assert repo.get_governed_issuer("NVDA")["cik"] == "0001045810"

    # Even if two DB rows somehow both hold the same alias, get_governed_issuer & bulk fail closed
    with psycopg2.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("UPDATE governed_issuers SET ticker_aliases = '[\"GOOGL\", \"COLLIDE\"]'::jsonb WHERE cik = '0001652044';")
        cur.execute("UPDATE governed_issuers SET ticker_aliases = '[\"COLLIDE\"]'::jsonb WHERE cik = '0001113232';")
        conn.commit()
    assert repo.get_governed_issuer("COLLIDE") is None
    bulk = repo.get_bulk_transactions_as_of(END, ["COLLIDE"], "2026-09-05")
    assert bulk["COLLIDE"] == []

    # Missing or invalid zero-activity evidence leaves NOPROOF pending
    env = {
        "ARX_STORAGE_BACKEND": "postgres",
        "SMART_MONEY_DATABASE_URL": dsn,
        "DATABASE_URL": dsn,
        "ARX_CONTINUOUS_INGESTION_AUTHORIZED": "true",
        "ARX_ALLOW_READ_ONLY_SM": "1",
        "ARX_SEC_EGRESS_ROLE": "DISABLED",
    }
    with patch.dict(os.environ, env):
        r_np = RadarSmartMoneyAdapter.get_radar_insider_trades("NOPROOF", as_of=END, postgres_repo=repo)
        assert r_np["status"] == "UNVERIFIED"
        ev_np = SmartMoneyEngine.evaluate_smart_money_feeds("NOPROOF", window_days=90, as_of=END)
        assert ev_np["overall_status"] == "PIPELINE_PENDING"
        ev_col = SmartMoneyEngine.evaluate_smart_money_feeds("COLLIDE", window_days=90, as_of=END)
        assert ev_col["overall_status"] == "PIPELINE_PENDING"
