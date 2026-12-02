"""Disposable PostgreSQL 16 qualification tests for cohort-to-canonical transfer."""

from __future__ import annotations

from datetime import date, datetime, timezone
import hashlib
import os
import tempfile
import uuid

import pytest

psycopg2 = pytest.importorskip("psycopg2")

from analyst_dashboard.smart_money.cohort_canonical_transfer import (  # noqa: E402
    CanonicalTransferConflictError,
    promote_verified_cohort_filings,
)
from analyst_dashboard.smart_money.storage.postgres_schema import initialize_postgres_schema  # noqa: E402


COHORT_COUNTS = {
    ("AAPL", "0000320193"): 21,
    ("AMZN", "0001018724"): 16,
    ("BRK-B", "0001067983"): 6,
    ("GOOGL", "0001652044"): 29,
    ("JPM", "0000019617"): 4,
    ("META", "0001326801"): 31,
    ("MSFT", "0000789019"): 41,
    ("V", "0001403161"): 16,
}

UNRESOLVED_BRKB_ACCESSIONS = (
    "0001193125-26-397059",
    "0001193125-26-403089",
    "0001193125-26-409451",
    "0001193125-26-414744",
)

RECOVERED_JPM_ACCESSIONS = (
    "0001225208-26-007727",
    "0001225208-26-008050",
    "0001225208-26-008051",
    "0001225208-26-008974",
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_xml(cik: str, ticker: str, acc: str) -> str:
    return (
        f"<ownershipDocument><issuer><issuerCik>{cik}</issuerCik>"
        f"<issuerTradingSymbol>{ticker}</issuerTradingSymbol></issuer>"
        f"<accession>{acc}</accession></ownershipDocument>"
    )


@pytest.fixture()
def pg16_pair():
    admin_dsn = os.environ.get("PG16_TEST_DATABASE_URL")
    server = None
    tmpdir = None
    if not admin_dsn:
        pgserver = pytest.importorskip("pgserver")
        tmpdir = tempfile.mkdtemp(prefix="pg16_transfer_")
        server = pgserver.get_server(tmpdir)
        admin_dsn = server.get_uri()

    suffix = uuid.uuid4().hex[:8]
    coh_db = f"sim_coh_{suffix}"
    can_db = f"sim_can_{suffix}"
    base_dsn = admin_dsn.rsplit("/", 1)[0]

    admin_conn = psycopg2.connect(admin_dsn)
    admin_conn.autocommit = True
    with admin_conn.cursor() as cur:
        cur.execute("SELECT current_setting('server_version_num')::int")
        ver_num = cur.fetchone()[0]
        assert 160000 <= ver_num < 170000, f"Expected PostgreSQL 16, got {ver_num}"
        cur.execute(f"CREATE DATABASE {coh_db}")
        cur.execute(f"CREATE DATABASE {can_db}")
    admin_conn.close()

    coh_dsn = f"{base_dsn}/{coh_db}"
    can_dsn = f"{base_dsn}/{can_db}"

    for dsn in (coh_dsn, can_dsn):
        with psycopg2.connect(dsn) as conn:
            initialize_postgres_schema(conn)

    try:
        yield coh_dsn, can_dsn
    finally:
        if server is not None:
            server.cleanup()
        else:
            drop_conn = psycopg2.connect(admin_dsn)
            drop_conn.autocommit = True
            with drop_conn.cursor() as cur:
                cur.execute(f"DROP DATABASE IF EXISTS {coh_db} WITH (FORCE)")
                cur.execute(f"DROP DATABASE IF EXISTS {can_db} WITH (FORCE)")
            drop_conn.close()


def _seed_canonical(can_dsn: str, total_rows: int = 55) -> list[str]:
    seeded_accs: list[str] = []
    with psycopg2.connect(can_dsn) as conn:
        with conn.cursor() as cur:
            for idx in range(total_rows):
                acc = f"0009990000-26-{idx + 1:06d}"
                cik = "0001045810" if idx < 17 else "0001318605"
                ticker = "NVDA" if idx < 17 else "TSLA"
                xml = _make_xml(cik, ticker, acc)
                ch = _sha256(xml)
                ts = datetime(2026, 10, 15, 22, 0, idx % 60, tzinfo=timezone.utc)
                cur.execute(
                    """
                    INSERT INTO form4_raw_filings (
                        accession_number, cik, ticker, company_name, filing_date,
                        accepted_datetime, xml_content, content_hash, source_url
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (acc, cik, ticker, ticker, date(2026, 10, 15), ts, xml, ch, f"https://www.sec.gov/Archives/{acc}.xml"),
                )
                cur.execute(
                    """
                    INSERT INTO form4_parsed_transactions (
                        transaction_id, accession_number, transaction_date, transaction_code,
                        shares, price_per_share, total_value_usd, reporting_owner_name,
                        reporting_owner_role, ownership_type
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (f"tx-can-{idx}", acc, date(2026, 10, 14), "S", 100, 10, 1000, "Insider", "Officer", "D"),
                )
                if idx >= 6:
                    cur.execute(
                        """
                        INSERT INTO sm_source_availability_ledger (
                            accession_number, public_availability_at, source, source_reference
                        )
                        VALUES (%s, %s, %s, %s)
                        """,
                        (acc, ts, "SEC_EDGAR_PILOT_PROD", f"https://www.sec.gov/Archives/{acc}.xml"),
                    )
                seeded_accs.append(acc)
    return seeded_accs


def _seed_cohort(coh_dsn: str) -> None:
    with psycopg2.connect(coh_dsn) as conn:
        with conn.cursor() as cur:
            for (ticker, cik), count in sorted(COHORT_COUNTS.items()):
                for i in range(count):
                    if ticker == "JPM":
                        acc = RECOVERED_JPM_ACCESSIONS[i]
                    else:
                        acc = f"{cik}-26-{900000 + i:06d}"
                    xml = _make_xml(cik, ticker, acc)
                    ch = _sha256(xml)
                    ts = datetime(2026, 11, 17, 21, 0, i % 60, tzinfo=timezone.utc)
                    cur.execute(
                        """
                        INSERT INTO form4_raw_filings (
                            accession_number, cik, ticker, company_name, filing_date,
                            accepted_datetime, xml_content, content_hash, source_url
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (acc, cik, ticker, ticker, date(2026, 11, 17), ts, xml, ch, f"https://www.sec.gov/Archives/{acc}.xml"),
                    )
                    cur.execute(
                        """
                        INSERT INTO form4_parsed_transactions (
                            transaction_id, accession_number, transaction_date, transaction_code,
                            shares, price_per_share, total_value_usd, reporting_owner_name,
                            reporting_owner_role, ownership_type
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (f"tx-{acc}", acc, date(2026, 11, 16), "P", 50, 20, 1000, "Insider", "Director", "D"),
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

            for acc in RECOVERED_JPM_ACCESSIONS:
                cur.execute(
                    """
                    INSERT INTO sm_source_gaps (gap_id, accession_number, issuer_cik, gap_type, description, status)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (str(uuid.uuid4()), acc, "0000019617", "HISTORICAL_BACKFILL_FETCH_FAILED", "HTTP_403 recovered", "OPEN"),
                )
            for acc in UNRESOLVED_BRKB_ACCESSIONS:
                cur.execute(
                    """
                    INSERT INTO sm_source_gaps (gap_id, accession_number, issuer_cik, gap_type, description, status)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (str(uuid.uuid4()), acc, "0001067983", "HISTORICAL_BACKFILL_PARSE_FAILED", "SEC_FORM4_ISSUER_MISMATCH", "OPEN"),
                )


def test_verified_transfer_and_idempotency_pg16(pg16_pair):
    coh_dsn, can_dsn = pg16_pair
    _seed_canonical(can_dsn, total_rows=55)
    _seed_cohort(coh_dsn)

    res1 = promote_verified_cohort_filings(
        coh_dsn,
        can_dsn,
        exclude_accessions=UNRESOLVED_BRKB_ACCESSIONS,
    )
    assert res1["verified_cohort_count"] == 164
    assert res1["excluded_unresolved_count"] == 4
    assert res1["inserted_raw"] == 164
    assert res1["inserted_tx"] == 164
    assert res1["inserted_led"] == 164
    assert res1["audit_events_inserted"] == 1

    with psycopg2.connect(can_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT count(*),
                       count(*) FILTER (WHERE content_hash = encode(sha256(xml_content::bytea), 'hex')),
                       (SELECT count(*) FROM form4_parsed_transactions),
                       (SELECT count(*) FROM sm_source_availability_ledger),
                       (SELECT count(*) FROM sm_audit_events WHERE event_type = 'COHORT_CANONICAL_TRANSFER')
                FROM form4_raw_filings
                """
            )
            snap1 = cur.fetchone()
    assert snap1 == (219, 219, 219, 213, 1)

    res2 = promote_verified_cohort_filings(
        coh_dsn,
        can_dsn,
        exclude_accessions=UNRESOLVED_BRKB_ACCESSIONS,
    )
    assert res2["inserted_raw"] == 0
    assert res2["inserted_tx"] == 0
    assert res2["inserted_led"] == 0
    assert res2["audit_events_inserted"] == 0

    with psycopg2.connect(can_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT count(*),
                       count(*) FILTER (WHERE content_hash = encode(sha256(xml_content::bytea), 'hex')),
                       (SELECT count(*) FROM form4_parsed_transactions),
                       (SELECT count(*) FROM sm_source_availability_ledger),
                       (SELECT count(*) FROM sm_audit_events WHERE event_type = 'COHORT_CANONICAL_TRANSFER')
                FROM form4_raw_filings
                """
            )
            snap2 = cur.fetchone()
    assert snap2 == snap1

    with psycopg2.connect(coh_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM sm_source_gaps WHERE status = 'OPEN'")
            assert cur.fetchone()[0] == 8


def test_mid_transaction_hash_conflict_rolls_back_all_writes_pg16(pg16_pair):
    coh_dsn, can_dsn = pg16_pair
    _seed_canonical(can_dsn, total_rows=55)
    _seed_cohort(coh_dsn)

    # Seed an overlapping accession sorted AFTER AAPL/AMZN/BRK-B/GOOGL/JPM so new rows stage first.
    conflict_acc = "0001403161-26-900015"
    with psycopg2.connect(can_dsn) as conn:
        with conn.cursor() as cur:
            xml = _make_xml("0001403161", "V", conflict_acc)
            cur.execute(
                """
                INSERT INTO form4_raw_filings (
                    accession_number, cik, ticker, company_name, filing_date,
                    accepted_datetime, xml_content, content_hash, source_url
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    conflict_acc,
                    "0001403161",
                    "V",
                    "V",
                    date(2026, 11, 17),
                    datetime(2026, 11, 17, 21, 0, 0, tzinfo=timezone.utc),
                    xml,
                    _sha256(xml),
                    f"https://www.sec.gov/Archives/{conflict_acc}.xml",
                ),
            )

    with pytest.raises(CanonicalTransferConflictError, match=conflict_acc):
        promote_verified_cohort_filings(
            coh_dsn,
            can_dsn,
            exclude_accessions=UNRESOLVED_BRKB_ACCESSIONS,
            inject_conflict_accession=conflict_acc,
        )

    with psycopg2.connect(can_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT count(*),
                       (SELECT count(*) FROM form4_parsed_transactions),
                       (SELECT count(*) FROM sm_source_availability_ledger),
                       (SELECT count(*) FROM sm_audit_events WHERE event_type = 'COHORT_CANONICAL_TRANSFER')
                FROM form4_raw_filings
                """
            )
            after = cur.fetchone()
    assert after == (56, 55, 49, 0)
