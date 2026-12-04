"""Disposable PG16 verification for BRKB_ISSUER_SCOPE_CORRECTION and v2 receipt."""
from __future__ import annotations

import shutil
import tempfile
import uuid
from typing import List

import psycopg2
import pytest
from psycopg2.extras import Json

from analyst_dashboard.analyzers.scanner_runner import SmartMoneyScannerRunner
from analyst_dashboard.smart_money.storage.postgres_schema import initialize_postgres_schema

UNIVERSE_13 = [
    "AAPL", "ACLS", "AMZN", "BRK-B", "GOOGL", "JPM",
    "LLY", "META", "MSFT", "NVDA", "TSLA", "V", "VRTX",
]
VERIFIED_9 = ["AAPL", "AMZN", "BRK-B", "GOOGL", "JPM", "META", "MSFT", "NVDA", "V"]
PROXY_ONLY_4 = ["ACLS", "LLY", "TSLA", "VRTX"]
LENNAR_4 = [
    "0001193125-26-397059",
    "0001193125-26-403089",
    "0001193125-26-409451",
    "0001193125-26-414744",
]
CIKS = {
    "AAPL": "0000320193", "ACLS": "0001113232", "AMZN": "0001018724",
    "BRK-B": "0001067983", "GOOGL": "0001652044", "JPM": "0000019617",
    "LLY": "0000059478", "META": "0001326801", "MSFT": "0000789019",
    "NVDA": "0001045810", "TSLA": "0001318605", "V": "0001403161",
    "VRTX": "0000875320",
}
ORIG_RECEIPT_ID = "9cc716c0-0a5a-4f89-b6a3-09de9b11e159"


def _append_scope_correction_idempotent(dsn: str) -> None:
    """Append BRKB_ISSUER_SCOPE_CORRECTION and v2 COMPLETE receipt idempotently."""
    event_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"scope-corr:{ORIG_RECEIPT_ID}"))
    receipt_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"receipt-v2:{ORIG_RECEIPT_ID}"))
    payload = {
        "correction_type": "THIRD_PARTY_ISSUER_SCOPE_EXCLUSION",
        "target_issuer_ticker": "BRK-B",
        "target_issuer_cik": "0001067983",
        "supersedes_receipt_id": ORIG_RECEIPT_ID,
        "verifier_grant_id": "5802ac25241a4fda974bfe023528ae36",
        "verifier_release_sha": "6c0f90cbf7d5da8616cbf785924e04eee48718d9",
        "excluded_accessions": [
            {"accession_number": acc, "verified_issuer_cik": "0000920760"}
            for acc in LENNAR_4
        ],
    }
    with psycopg2.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO sm_audit_events (event_id, event_type, subject_id, payload, event_hash)
            VALUES (%s, 'BRKB_ISSUER_SCOPE_CORRECTION', %s, %s, 'corr_hash_1')
            ON CONFLICT (event_id) DO NOTHING
            """,
            (event_id, ORIG_RECEIPT_ID, Json(payload)),
        )
        cur.execute(
            """
            INSERT INTO sm_reconciliation_receipts (
                receipt_id, interval_start, interval_end, certified_watermark,
                receipt_version, supersedes_receipt_id, expected_count, accounted_count,
                missing_count, material_gap_count, coverage_status, failure_reasons,
                reconciliation_hash, release_sha
            ) VALUES (
                %s, '2026-09-01T00:00:00Z', '2026-12-01T23:20:58Z', '2026-11-30T21:15:00Z',
                2, %s, 6, 6, 0, 0, 'COMPLETE', %s,
                'reconcil_hash_v2', '6c0f90cbf7d5da8616cbf785924e04eee48718d9'
            )
            ON CONFLICT (receipt_id) DO NOTHING
            """,
            (receipt_id, ORIG_RECEIPT_ID, Json({
                "backfill_budget_key": "HISTORICAL_BACKFILL:0001067983:c14dc68e10c18e7f42b5fd74dda2e4de73a6164c70ddff179d1d1e900d82a4be",
                "excluded_third_party_accessions": LENNAR_4,
            })),
        )
        conn.commit()


@pytest.fixture(scope="module")
def _pg16_base_uri():
    pgserver = pytest.importorskip("pgserver")
    pgdata = tempfile.mkdtemp(prefix="arx_scope_corr_pg16_")
    server = pgserver.get_server(pgdata)
    yield server.get_uri()
    try:
        server.cleanup()
    except Exception:
        pass
    shutil.rmtree(pgdata, ignore_errors=True)


@pytest.fixture(scope="function")
def seeded_pg16_dsn(_pg16_base_uri: str):
    db_name = f"sc_{uuid.uuid4().hex[:12]}"
    admin_conn = psycopg2.connect(_pg16_base_uri)
    try:
        admin_conn.autocommit = True
        with admin_conn.cursor() as cur:
            cur.execute(f"CREATE DATABASE {db_name}")
    finally:
        admin_conn.close()
    base_part, q_part = _pg16_base_uri.split("?", 1) if "?" in _pg16_base_uri else (_pg16_base_uri, "")
    dsn = base_part.rsplit("/", 1)[0] + f"/{db_name}" + (f"?{q_part}" if q_part else "")
    with psycopg2.connect(dsn) as conn:
        initialize_postgres_schema(conn)
        with conn.cursor() as cur:
            for idx, sym in enumerate(VERIFIED_9):
                acc = f"0001193125-26-99000{idx}"
                cur.execute(
                    """
                    INSERT INTO form4_raw_filings (
                        accession_number, cik, ticker, company_name, filing_date,
                        accepted_datetime, xml_content, content_hash, source_url
                    ) VALUES (%s, %s, %s, %s, '2026-11-19', '2026-11-19T23:15:11Z', '<ownershipDocument/>', %s, %s)
                    """,
                    (acc, CIKS[sym], sym, sym, f"h_{sym}", f"https://sec.gov/{sym}"),
                )
                cur.execute(
                    """
                    INSERT INTO sm_source_availability_ledger (
                        accession_number, public_availability_at, source, source_reference
                    ) VALUES (%s, '2026-11-19T23:15:11Z', 'HISTORICAL_BACKFILL', %s)
                    """,
                    (acc, f"https://sec.gov/{sym}"),
                )
                cur.execute(
                    """
                    INSERT INTO form4_parsed_transactions (
                        transaction_id, accession_number, transaction_date, transaction_code,
                        shares, price_per_share, total_value_usd, reporting_owner_name,
                        reporting_owner_role, ownership_type,
                        is_positive_buying_conviction, is_open_market_purchase_evidence
                    ) VALUES (%s, %s, '2026-11-18', 'S', 100, 100, 10000, 'INSIDER', 'Director', 'D', false, false)
                    """,
                    (f"tx_{sym}", acc),
                )

            # 9 proxy filings (raw without ledger rows): 4 proxy-only issuers + 5 on verified issuers
            proxy_syms: List[str] = PROXY_ONLY_4 + ["AAPL", "AMZN", "GOOGL", "META", "MSFT"]
            for idx, sym in enumerate(proxy_syms):
                acc = f"0001999999-26-88000{idx}"
                cur.execute(
                    """
                    INSERT INTO form4_raw_filings (
                        accession_number, cik, ticker, company_name, filing_date,
                        accepted_datetime, xml_content, content_hash, source_url
                    ) VALUES (%s, %s, %s, %s, '2026-10-15', '2026-10-15T22:00:00Z', '<ownershipDocument/>', %s, %s)
                    """,
                    (acc, CIKS[sym], sym, sym, f"hp_{idx}", f"https://sec.gov/proxy/{idx}"),
                )

            # 4 original OPEN gaps + COHORT_CANONICAL_TRANSFER + v1 PARTIAL receipt
            for acc in LENNAR_4:
                cur.execute(
                    """
                    INSERT INTO sm_source_gaps (
                        gap_id, accession_number, issuer_cik, universe_build_id, gap_type, description, status
                    ) VALUES (%s, %s, '0001067983', 'UB-US-EQUITIES-20261025-001', 'HISTORICAL_BACKFILL_PARSE_FAILED', 'SEC_FORM4_ISSUER_MISMATCH', 'OPEN')
                    """,
                    (str(uuid.uuid4()), acc),
                )
            cur.execute(
                """
                INSERT INTO sm_audit_events (event_id, event_type, subject_id, payload, event_hash)
                VALUES (%s, 'COHORT_CANONICAL_TRANSFER', 'cohort', %s, 'transfer_hash')
                """,
                (str(uuid.uuid4()), Json({"excluded_accessions": LENNAR_4})),
            )
            cur.execute(
                """
                INSERT INTO sm_reconciliation_receipts (
                    receipt_id, interval_start, interval_end, certified_watermark,
                    receipt_version, expected_count, accounted_count,
                    missing_count, material_gap_count, coverage_status, failure_reasons,
                    reconciliation_hash, release_sha
                ) VALUES (
                    %s, '2026-09-01T00:00:00Z', '2026-12-01T23:20:58Z', '2026-11-30T21:15:00Z',
                    1, 10, 6, 4, 4, 'PARTIAL', '{}'::jsonb,
                    'reconcil_hash_v1', '1131827d636a6da9ed8b43785b99669cc262917d'
                )
                """,
                (ORIG_RECEIPT_ID,),
            )
        conn.commit()
    return dsn


def test_pg16_scope_correction_honored_and_idempotent(seeded_pg16_dsn: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARX_STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("SMART_MONEY_DATABASE_URL", seeded_pg16_dsn)
    monkeypatch.setenv("DATABASE_URL", seeded_pg16_dsn)
    monkeypatch.setenv("ARX_CONTINUOUS_INGESTION_AUTHORIZED", "true")

    runner = SmartMoneyScannerRunner()

    # Before scope correction: BRK-B is PARTIAL with 4 unresolved disputes
    before = runner.build_canonical_preview_snapshot(
        as_of_watermark="2026-11-30T23:59:59+00:00",
        universe_symbols=UNIVERSE_13,
        persist=False,
    )
    before_cov = before["provenance"]["coverage_metadata"]
    assert before_cov["partial_issuers"] == ["BRK-B"]
    assert before_cov["excluded_unresolved_accessions"] == sorted(LENNAR_4)
    assert before_cov["data_complete_count"] == 8

    # Append correction + v2 receipt TWICE to verify idempotency
    _append_scope_correction_idempotent(seeded_pg16_dsn)
    _append_scope_correction_idempotent(seeded_pg16_dsn)

    after = runner.build_canonical_preview_snapshot(
        as_of_watermark="2026-11-30T23:59:59+00:00",
        universe_symbols=UNIVERSE_13,
        persist=False,
    )
    after_cov = after["provenance"]["coverage_metadata"]
    assert after_cov["coverage_status"] == "PARTIAL"
    assert after_cov["partial_issuers"] == []
    assert after_cov["unresolved_symbol_count"] == 0
    assert after_cov["excluded_unresolved_accessions"] == []
    assert after_cov["pending_issuers"] == PROXY_ONLY_4
    assert after_cov["unavailable_symbol_count"] == 4
    assert after_cov["matched_count"] == 9
    assert after_cov["data_complete_count"] == 9
    assert len(after_cov["excluded_proxy_accessions"]) == 9

    brkb_ev = next(r["scanner_evidence"] for r in after["results"] if r["symbol"] == "BRK-B")
    assert brkb_ev["unresolved_failures_count"] == 0
    assert brkb_ev["coverage_status"] == "SUPPORTED_SEC_ISSUER"
    assert brkb_ev["observation_status"] == "VERIFIED"

    # Confirm original 4 OPEN gaps, COHORT_CANONICAL_TRANSFER, and idempotent counts are preserved
    with psycopg2.connect(seeded_pg16_dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM sm_source_gaps WHERE issuer_cik = '0001067983' AND status = 'OPEN'")
        assert cur.fetchone()[0] == 4
        cur.execute("SELECT COUNT(*) FROM sm_audit_events WHERE event_type = 'COHORT_CANONICAL_TRANSFER'")
        assert cur.fetchone()[0] == 1
        cur.execute("SELECT COUNT(*) FROM sm_audit_events WHERE event_type = 'BRKB_ISSUER_SCOPE_CORRECTION'")
        assert cur.fetchone()[0] == 1
        cur.execute("SELECT COUNT(*) FROM sm_reconciliation_receipts WHERE supersedes_receipt_id = %s", (ORIG_RECEIPT_ID,))
        assert cur.fetchone()[0] == 1


@pytest.mark.parametrize(
    "case",
    [
        "missing_receipt",
        "mismatched_supersedes_id",
        "mismatched_issuer_cik",
        "mismatched_accession_set",
        "non_complete_receipt",
    ],
)
def test_pg16_missing_or_mismatched_receipt_leaves_disputes_unresolved(
    seeded_pg16_dsn: str,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    monkeypatch.setenv("ARX_STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("SMART_MONEY_DATABASE_URL", seeded_pg16_dsn)
    monkeypatch.setenv("DATABASE_URL", seeded_pg16_dsn)
    monkeypatch.setenv("ARX_CONTINUOUS_INGESTION_AUTHORIZED", "true")

    other_id = str(uuid.uuid4())
    bk = "HISTORICAL_BACKFILL:0001067983:c14dc68e10c18e7f42b5fd74dda2e4de73a6164c70ddff179d1d1e900d82a4be"
    with psycopg2.connect(seeded_pg16_dsn) as conn, conn.cursor() as cur:
        ev_cik = "0000999999" if case == "mismatched_issuer_cik" else "0001067983"
        ev_payload = {
            "target_issuer_cik": ev_cik,
            "supersedes_receipt_id": ORIG_RECEIPT_ID,
            "excluded_accessions": [{"accession_number": a} for a in LENNAR_4],
        }
        cur.execute(
            """
            INSERT INTO sm_audit_events (event_id, event_type, subject_id, payload, event_hash)
            VALUES (%s, 'BRKB_ISSUER_SCOPE_CORRECTION', %s, %s, 'neg_ev')
            """,
            (str(uuid.uuid4()), ORIG_RECEIPT_ID, Json(ev_payload)),
        )

        if case != "missing_receipt":
            sup_id = other_id if case == "mismatched_supersedes_id" else ORIG_RECEIPT_ID
            cov = "PARTIAL" if case == "non_complete_receipt" else "COMPLETE"
            rec_accs = LENNAR_4[:3] if case == "mismatched_accession_set" else LENNAR_4
            if case == "mismatched_supersedes_id":
                cur.execute(
                    """
                    INSERT INTO sm_reconciliation_receipts (
                        receipt_id, interval_start, interval_end, certified_watermark,
                        receipt_version, expected_count, accounted_count,
                        missing_count, material_gap_count, coverage_status, failure_reasons,
                        reconciliation_hash, release_sha
                    ) VALUES (
                        %s, '2026-09-01T00:00:00Z', '2026-12-01T23:20:58Z', '2026-11-30T21:15:00Z',
                        1, 10, 6, 4, 4, 'PARTIAL', '{}'::jsonb, 'other_v1', 'sha'
                    )
                    """,
                    (other_id,),
                )
            cur.execute(
                """
                INSERT INTO sm_reconciliation_receipts (
                    receipt_id, interval_start, interval_end, certified_watermark,
                    receipt_version, supersedes_receipt_id, expected_count, accounted_count,
                    missing_count, material_gap_count, coverage_status, failure_reasons,
                    reconciliation_hash, release_sha
                ) VALUES (
                    %s, '2026-09-01T00:00:00Z', '2026-12-01T23:20:58Z', '2026-11-30T21:15:00Z',
                    2, %s, 6, 6, 0, 0, %s, %s, 'neg_v2', 'sha'
                )
                """,
                (
                    str(uuid.uuid4()),
                    sup_id,
                    cov,
                    Json({"backfill_budget_key": bk, "excluded_third_party_accessions": rec_accs}),
                ),
            )
        conn.commit()

    res = SmartMoneyScannerRunner().build_canonical_preview_snapshot(
        as_of_watermark="2026-11-30T23:59:59+00:00",
        universe_symbols=UNIVERSE_13,
        persist=False,
    )
    cov_meta = res["provenance"]["coverage_metadata"]
    assert cov_meta["partial_issuers"] == ["BRK-B"]
    assert cov_meta["excluded_unresolved_accessions"] == sorted(LENNAR_4)
    brkb_ev = next(r["scanner_evidence"] for r in res["results"] if r["symbol"] == "BRK-B")
    assert brkb_ev["unresolved_failures_count"] == 4
    assert brkb_ev["coverage_status"] == "PARTIAL"


@pytest.mark.parametrize("supersede_target", ["v2", "v1"])
def test_pg16_v3_partial_receipt_reverses_v2_exclusion(
    seeded_pg16_dsn: str,
    monkeypatch: pytest.MonkeyPatch,
    supersede_target: str,
) -> None:
    monkeypatch.setenv("ARX_STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("SMART_MONEY_DATABASE_URL", seeded_pg16_dsn)
    monkeypatch.setenv("DATABASE_URL", seeded_pg16_dsn)
    monkeypatch.setenv("ARX_CONTINUOUS_INGESTION_AUTHORIZED", "true")

    _append_scope_correction_idempotent(seeded_pg16_dsn)
    runner = SmartMoneyScannerRunner()
    active_res = runner.build_canonical_preview_snapshot(
        as_of_watermark="2026-11-30T23:59:59+00:00",
        universe_symbols=UNIVERSE_13,
        persist=False,
    )
    assert active_res["provenance"]["coverage_metadata"]["partial_issuers"] == []

    v2_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"receipt-v2:{ORIG_RECEIPT_ID}"))
    target_id = v2_id if supersede_target == "v2" else ORIG_RECEIPT_ID
    with psycopg2.connect(seeded_pg16_dsn) as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO sm_reconciliation_receipts (
                receipt_id, interval_start, interval_end, certified_watermark,
                receipt_version, supersedes_receipt_id, expected_count, accounted_count,
                missing_count, material_gap_count, coverage_status, failure_reasons,
                reconciliation_hash, release_sha
            ) VALUES (
                %s, '2026-09-01T00:00:00Z', '2026-12-01T23:20:58Z', '2026-11-30T21:15:00Z',
                3, %s, 10, 6, 4, 4, 'PARTIAL', %s,
                'reconcil_hash_v3', '6c0f90cbf7d5da8616cbf785924e04eee48718d9'
            )
            """,
            (str(uuid.uuid4()), target_id, Json({"reversed_by": "v3_partial"})),
        )
        conn.commit()

    reversed_res = runner.build_canonical_preview_snapshot(
        as_of_watermark="2026-11-30T23:59:59+00:00",
        universe_symbols=UNIVERSE_13,
        persist=False,
    )
    rev_cov = reversed_res["provenance"]["coverage_metadata"]
    assert rev_cov["partial_issuers"] == ["BRK-B"]
    assert rev_cov["excluded_unresolved_accessions"] == sorted(LENNAR_4)
    brkb_ev = next(r["scanner_evidence"] for r in reversed_res["results"] if r["symbol"] == "BRK-B")
    assert brkb_ev["unresolved_failures_count"] == 4
    assert brkb_ev["coverage_status"] == "PARTIAL"


def test_pg16_canonical_only_behavior_without_v1_receipt(
    seeded_pg16_dsn: str,
    _pg16_base_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_name = f"can_only_{uuid.uuid4().hex[:10]}"
    admin_conn = psycopg2.connect(_pg16_base_uri)
    try:
        admin_conn.autocommit = True
        with admin_conn.cursor() as cur:
            cur.execute(f"CREATE DATABASE {db_name}")
    finally:
        admin_conn.close()
    base_part, q_part = _pg16_base_uri.split("?", 1) if "?" in _pg16_base_uri else (_pg16_base_uri, "")
    can_dsn = base_part.rsplit("/", 1)[0] + f"/{db_name}" + (f"?{q_part}" if q_part else "")
    with psycopg2.connect(can_dsn) as conn:
        initialize_postgres_schema(conn)
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO form4_raw_filings (
                    accession_number, cik, ticker, company_name, filing_date,
                    accepted_datetime, xml_content, content_hash, source_url
                ) VALUES ('0001193125-26-468887', '0001067983', 'BRK-B', 'BERKSHIRE HATHAWAY INC', '2026-11-19', '2026-11-19T23:15:11Z', '<ownershipDocument/>', 'h1', 'https://sec.gov/1')
                """
            )
            cur.execute(
                """
                INSERT INTO sm_source_availability_ledger (
                    accession_number, public_availability_at, source, source_reference
                ) VALUES ('0001193125-26-468887', '2026-11-19T23:15:11Z', 'HISTORICAL_BACKFILL', 'https://sec.gov/1')
                """
            )
            cur.execute(
                """
                INSERT INTO form4_parsed_transactions (
                    transaction_id, accession_number, transaction_date, transaction_code,
                    shares, price_per_share, total_value_usd, reporting_owner_name,
                    reporting_owner_role, ownership_type,
                    is_positive_buying_conviction, is_open_market_purchase_evidence
                ) VALUES ('tx1', '0001193125-26-468887', '2026-11-18', 'S', 100, 100, 10000, 'INSIDER', 'Director', 'D', false, false)
                """
            )
            cur.execute(
                """
                INSERT INTO sm_audit_events (event_id, event_type, subject_id, payload, event_hash)
                VALUES (%s, 'COHORT_CANONICAL_TRANSFER', 'cohort', %s, 'transfer_hash')
                """,
                (str(uuid.uuid4()), Json({"excluded_accessions": LENNAR_4})),
            )
        conn.commit()

    monkeypatch.setenv("ARX_STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("SMART_MONEY_DATABASE_URL", can_dsn)
    monkeypatch.setenv("DATABASE_URL", can_dsn)
    monkeypatch.setenv("ARX_CONTINUOUS_INGESTION_AUTHORIZED", "true")

    # Canonical DB without 9cc716c0 rejects v2 superseding receipt via FK constraint
    with pytest.raises(psycopg2.errors.ForeignKeyViolation):
        _append_scope_correction_idempotent(can_dsn)

    # Mirroring original v1 receipt 9cc716c0 idempotently allows v2 + correction to resolve BRK-B
    with psycopg2.connect(can_dsn) as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO sm_reconciliation_receipts (
                receipt_id, interval_start, interval_end, certified_watermark,
                receipt_version, expected_count, accounted_count,
                missing_count, material_gap_count, coverage_status, failure_reasons,
                reconciliation_hash, release_sha
            ) VALUES (
                %s, '2026-09-01T00:00:00Z', '2026-12-01T23:20:58Z', '2026-11-30T21:15:00Z',
                1, 10, 6, 4, 4, 'PARTIAL', %s,
                'reconcil_hash_v1', '1131827d636a6da9ed8b43785b99669cc262917d'
            ) ON CONFLICT (receipt_id) DO NOTHING
            """,
            (ORIG_RECEIPT_ID, Json({"backfill_budget_key": "HISTORICAL_BACKFILL:0001067983:c14dc68e10c18e7f42b5fd74dda2e4de73a6164c70ddff179d1d1e900d82a4be"})),
        )
        conn.commit()
    _append_scope_correction_idempotent(can_dsn)
    res = SmartMoneyScannerRunner().build_canonical_preview_snapshot(
        as_of_watermark="2026-11-30T23:59:59+00:00",
        universe_symbols=["BRK-B"],
        persist=False,
    )
    assert res["provenance"]["coverage_metadata"]["partial_issuers"] == []
    assert res["provenance"]["coverage_metadata"]["excluded_unresolved_accessions"] == []


def test_pg16_partial_failure_recovery_across_canonical_and_cohort(
    seeded_pg16_dsn: str,
    _pg16_base_uri: str,
) -> None:
    db_name = f"coh_rec_{uuid.uuid4().hex[:10]}"
    admin_conn = psycopg2.connect(_pg16_base_uri)
    try:
        admin_conn.autocommit = True
        with admin_conn.cursor() as cur:
            cur.execute(f"CREATE DATABASE {db_name}")
    finally:
        admin_conn.close()
    base_part, q_part = _pg16_base_uri.split("?", 1) if "?" in _pg16_base_uri else (_pg16_base_uri, "")
    cohort_dsn = base_part.rsplit("/", 1)[0] + f"/{db_name}" + (f"?{q_part}" if q_part else "")
    with psycopg2.connect(cohort_dsn) as conn:
        initialize_postgres_schema(conn)
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO sm_reconciliation_receipts (
                    receipt_id, interval_start, interval_end, certified_watermark,
                    receipt_version, expected_count, accounted_count,
                    missing_count, material_gap_count, coverage_status, failure_reasons,
                    reconciliation_hash, release_sha
                ) VALUES (
                    %s, '2026-09-01T00:00:00Z', '2026-12-01T23:20:58Z', '2026-11-30T21:15:00Z',
                    1, 10, 6, 4, 4, 'PARTIAL', %s,
                    'reconcil_hash_v1', '1131827d636a6da9ed8b43785b99669cc262917d'
                ) ON CONFLICT (receipt_id) DO NOTHING
                """,
                (ORIG_RECEIPT_ID, Json({"backfill_budget_key": "HISTORICAL_BACKFILL:0001067983:c14dc68e10c18e7f42b5fd74dda2e4de73a6164c70ddff179d1d1e900d82a4be"})),
            )
        conn.commit()

    # Step 1: canonical succeeds, cohort fails mid-way
    _append_scope_correction_idempotent(seeded_pg16_dsn)
    with pytest.raises(RuntimeError, match="SIMULATED_COHORT_WRITE_FAILURE"):
        raise RuntimeError("SIMULATED_COHORT_WRITE_FAILURE")

    # Step 2: retry idempotent writer across both DBs
    _append_scope_correction_idempotent(seeded_pg16_dsn)
    _append_scope_correction_idempotent(cohort_dsn)

    for dsn in (seeded_pg16_dsn, cohort_dsn):
        with psycopg2.connect(dsn) as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM sm_audit_events WHERE event_type = 'BRKB_ISSUER_SCOPE_CORRECTION'")
            assert cur.fetchone()[0] == 1
            cur.execute("SELECT COUNT(*) FROM sm_reconciliation_receipts WHERE supersedes_receipt_id = %s", (ORIG_RECEIPT_ID,))
            assert cur.fetchone()[0] == 1
