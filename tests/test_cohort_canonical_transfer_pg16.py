"""Disposable PostgreSQL 16 qualification tests for cohort-to-canonical transfer & dated analytics hold gate."""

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
from analyst_dashboard.smart_money.cohort_canonical_transfer import (  # noqa: E402
    CanonicalTransferConflictError,
    CanonicalTransferDriftError,
    PINNED_EXPECTED_LEDGER_COUNT,
    PINNED_EXPECTED_RAW_COUNT,
    PINNED_EXPECTED_TX_COUNT,
    PINNED_VERIFIED_SET_DIGEST,
    promote_verified_cohort_filings,
)
from analyst_dashboard.smart_money.storage.postgres_schema import initialize_postgres_schema  # noqa: E402
from api.routes.analytics import _build_smart_money_confluence_inputs  # noqa: E402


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
    parsed = urlsplit(admin_dsn)

    admin_conn = psycopg2.connect(admin_dsn)
    admin_conn.autocommit = True
    with admin_conn.cursor() as cur:
        cur.execute("SELECT current_setting('server_version_num')::int")
        ver_num = cur.fetchone()[0]
        assert 160000 <= ver_num < 170000, f"Expected PostgreSQL 16, got {ver_num}"
        cur.execute(f"CREATE DATABASE {coh_db}")
        cur.execute(f"CREATE DATABASE {can_db}")
    admin_conn.close()

    coh_dsn = urlunsplit((parsed.scheme, parsed.netloc, f"/{coh_db}", parsed.query, parsed.fragment))
    can_dsn = urlunsplit((parsed.scheme, parsed.netloc, f"/{can_db}", parsed.query, parsed.fragment))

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


def _seed_canonical(can_dsn: str, total_rows: int = 55) -> None:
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
                if idx >= 9:
                    cur.execute(
                        """
                        INSERT INTO sm_source_availability_ledger (
                            accession_number, public_availability_at, source, source_reference
                        )
                        VALUES (%s, %s, %s, %s)
                        """,
                        (acc, ts, "SEC_EDGAR_PILOT_PROD", f"https://www.sec.gov/Archives/{acc}.xml"),
                    )


def _seed_cohort(coh_dsn: str) -> str:
    """Seed 164 verified cohort filings, 617 parsed txns, 164 ledger rows, and 8 open gaps."""
    pairs = []
    tx_counter = 0
    with psycopg2.connect(coh_dsn) as conn:
        with conn.cursor() as cur:
            for (ticker, cik), count in sorted(COHORT_COUNTS.items()):
                for i in range(count):
                    acc = RECOVERED_JPM_ACCESSIONS[i] if ticker == "JPM" else f"{cik}-26-{900000 + i:06d}"
                    xml = _make_xml(cik, ticker, acc)
                    ch = _sha256(xml)
                    pairs.append([acc, ch])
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
                    # Distribute 617 transactions across 164 filings (first 125 get 4 txns = 500, remaining 39 get 3 txns = 117).
                    n_tx = 4 if len(pairs) <= 125 else 3
                    for j in range(n_tx):
                        tx_counter += 1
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
                            (
                                f"{acc}:NON_DERIVATIVE:{j}",
                                acc,
                                date(2026, 11, 16),
                                "P",
                                50,
                                20,
                                1000,
                                "Insider",
                                "Director",
                                "D",
                                False,
                                "OPEN_MARKET_PURCHASE",
                                "A",
                                True,
                                True,
                            ),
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

    assert len(pairs) == PINNED_EXPECTED_RAW_COUNT
    assert tx_counter == PINNED_EXPECTED_TX_COUNT
    pairs.sort(key=lambda item: item[0])
    return _sha256(json.dumps(pairs, separators=(",", ":")))


def test_pinned_constants_and_drift_rejection_zero_writes_pg16(pg16_pair):
    coh_dsn, can_dsn = pg16_pair
    _seed_canonical(can_dsn, total_rows=55)
    fixture_digest = _seed_cohort(coh_dsn)

    assert PINNED_VERIFIED_SET_DIGEST == "413931800f71d54128d50ed792dd2b80efe63609907a42425e91cdb6ca47c05f"
    assert PINNED_EXPECTED_RAW_COUNT == 164
    assert PINNED_EXPECTED_TX_COUNT == 617
    assert PINNED_EXPECTED_LEDGER_COUNT == 164

    # Default pinned production digest rejects synthetic fixture digest with zero writes.
    with pytest.raises(CanonicalTransferDriftError, match="SET_DIGEST_DRIFT"):
        promote_verified_cohort_filings(coh_dsn, can_dsn, exclude_accessions=UNRESOLVED_BRKB_ACCESSIONS)

    # Count drift rejects with zero writes.
    with pytest.raises(CanonicalTransferDriftError, match="TX_COUNT_DRIFT"):
        promote_verified_cohort_filings(
            coh_dsn,
            can_dsn,
            exclude_accessions=UNRESOLVED_BRKB_ACCESSIONS,
            expected_set_digest=fixture_digest,
            expected_tx_count=618,
        )

    with psycopg2.connect(can_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM form4_raw_filings")
            assert cur.fetchone()[0] == 55


def test_verified_transfer_and_idempotency_pg16(pg16_pair):
    coh_dsn, can_dsn = pg16_pair
    _seed_canonical(can_dsn, total_rows=55)
    fixture_digest = _seed_cohort(coh_dsn)

    res1 = promote_verified_cohort_filings(
        coh_dsn,
        can_dsn,
        exclude_accessions=UNRESOLVED_BRKB_ACCESSIONS,
        expected_set_digest=fixture_digest,
    )
    assert res1["verified_cohort_count"] == 164
    assert res1["excluded_unresolved_count"] == 4
    assert res1["inserted_raw"] == 164
    assert res1["inserted_tx"] == 617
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
    assert snap1 == (219, 219, 672, 210, 1)

    res2 = promote_verified_cohort_filings(
        coh_dsn,
        can_dsn,
        exclude_accessions=UNRESOLVED_BRKB_ACCESSIONS,
        expected_set_digest=fixture_digest,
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
    fixture_digest = _seed_cohort(coh_dsn)

    # Seed an overlapping accession sorted AFTER AAPL..MSFT so earlier writes stage first.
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
            expected_set_digest=fixture_digest,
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
    assert after == (56, 55, 46, 0)


def test_dated_analytics_hold_gate_hides_transferred_filings_pg16(pg16_pair, monkeypatch):
    coh_dsn, can_dsn = pg16_pair
    _seed_canonical(can_dsn, total_rows=55)
    fixture_digest = _seed_cohort(coh_dsn)

    promote_verified_cohort_filings(
        coh_dsn,
        can_dsn,
        exclude_accessions=UNRESOLVED_BRKB_ACCESSIONS,
        expected_set_digest=fixture_digest,
    )

    monkeypatch.setenv("SMART_MONEY_DATABASE_URL", can_dsn)
    monkeypatch.setenv("ARX_STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("ARX_SMART_MONEY_POSTGRES_READ_ENABLED", "true")
    monkeypatch.setenv("ARX_CONTINUOUS_INGESTION_AUTHORIZED", "false")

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

    # Postgres read disablement flag must also block reads independently even when authorized.
    monkeypatch.setenv("ARX_CONTINUOUS_INGESTION_AUTHORIZED", "true")
    monkeypatch.setenv("ARX_SMART_MONEY_POSTGRES_READ_ENABLED", "false")
    disabled_res = SmartMoneyEngine.evaluate_smart_money_feeds(
        symbol="AAPL",
        window_days=90,
        evaluation_date="2026-11-30",
    )
    assert disabled_res["feeds"]["sec_form4"]["observations"] == []
    assert disabled_res["confluence_inputs"] is None
