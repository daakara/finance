"""Offline and PostgreSQL 16 qualification tests for the 4-filing JPM HISTORICAL_BACKFILL path."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock

import psycopg2
import pytest
import requests
from psycopg2.extras import RealDictCursor
from requests.adapters import HTTPAdapter

from analyst_dashboard.data.sec_edgar_fetcher import SecRateLimiter
from analyst_dashboard.smart_money import continuous_authorization, worker
from analyst_dashboard.smart_money.continuous_authorization import (
    COHORT_CIKS,
    HISTORICAL_BACKFILL_ALLOWLIST_SHA256,
    HISTORICAL_BACKFILL_JPM_ACCESSIONS,
    HISTORICAL_BACKFILL_JPM_CIK,
    SCOPE_HISTORICAL_BACKFILL,
    SCOPE_TRIAL_10,
    require_continuous_authorization,
)
from analyst_dashboard.smart_money.historical_backfill import (
    JPM_BACKFILL_MANIFEST_SHA256,
    load_verified_jpm_manifest,
)
from analyst_dashboard.smart_money.storage.backup import freshness_authority
from analyst_dashboard.smart_money.storage.postgres_schema import initialize_postgres_schema
from test_smart_money_cohort_pilot import (
    _persist_restore_receipt,
    cohort_dsn,
    cohort_storage,
    generate_form4_xml,
    trial_grant,
)
from test_smart_money_two_issuer_trial import (
    MOCK_SHA as TEST_RELEASE_SHA,
    disposable_db,
    pg_server_instance,
)

pytestmark = [
    pytest.mark.skipif(
        not bool(os.environ.get("ARX_REQUIRE_LOCAL_POSTGRES_TESTS"))
        and False,
        reason="",
    )
]


def _jpm_backfill_grant(**overrides: str) -> dict[str, str]:
    base = {
        "ARX_SEC_EGRESS_ROLE": "OWNER",
        "ARX_CONTINUOUS_INGESTION_AUTHORIZED": "true",
        "ARX_CONTINUOUS_AUTH_SCOPE": SCOPE_HISTORICAL_BACKFILL,
        "ARX_CONTINUOUS_AUTH_UNIVERSE_ID": "UB-US-EQUITIES-20261025-001",
        "ARX_CONTINUOUS_AUTH_ID": "b" * 32,
        "ARX_CONTINUOUS_AUTH_RELEASE_SHA": TEST_RELEASE_SHA,
        "ARX_RELEASE_SHA": TEST_RELEASE_SHA,
        "ARX_CONTINUOUS_AUTH_ISSUED_AT": "2026-12-01T10:00:00Z",
        "ARX_CONTINUOUS_AUTH_EXPIRES_AT": "2026-12-01T10:15:00Z",
        "ARX_BACKFILL_ISSUER_TICKER": "JPM",
        "ARX_BACKFILL_ACCESSIONS": ",".join(HISTORICAL_BACKFILL_JPM_ACCESSIONS),
        "ARX_BACKFILL_ALLOWLIST_SHA256": HISTORICAL_BACKFILL_ALLOWLIST_SHA256,
        "ARX_SMART_MONEY_INGESTION_ONLY": "true",
        "SEC_USER_AGENT": "ARX Terminal Research (ops@arxterminal.com)",
        "ARX_EMERGENCY_STOP_ACTIVE": "false",
    }
    base.update(overrides)
    return base


def _jpm_form4_xml(filing_date: str) -> str:
    return (
        generate_form4_xml(date=filing_date)
        .replace("<issuerCik>0001045810</issuerCik>", "<issuerCik>0000019617</issuerCik>")
        .replace("<issuerName>NVIDIA CORP</issuerName>", "<issuerName>JPMORGAN CHASE &amp; CO</issuerName>")
        .replace("<issuerTradingSymbol>NVDA</issuerTradingSymbol>", "<issuerTradingSymbol>JPM</issuerTradingSymbol>")
    )


def _setup_cohort_db(cohort_dsn_url: str, monkeypatch) -> None:
    conn = psycopg2.connect(cohort_dsn_url)
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public")
    initialize_postgres_schema(conn)
    conn.close()
    monkeypatch.setenv("SMART_MONEY_COHORT_PILOT_DATABASE_URL", cohort_dsn_url)


def _clear_storage_artifacts(storage_dir: Path) -> None:
    for item in storage_dir.glob("*.json"):
        item.unlink()


def _seed_backfill_restore_receipt(
    storage_adapter,
    storage_dir: Path,
    *,
    verified_at: str = "2026-12-01T09:55:00Z",
    status: str = "VERIFIED_RECOVERABLE",
    tamper: bool = False,
) -> None:
    _clear_storage_artifacts(storage_dir)
    backup_id = "sm-backup-20261201T095000Z-jpmbackfill"
    dump_sha = hashlib.sha256(b"PGDMP_JPM_BACKFILL").hexdigest()
    manifest = {
        "backup_id": backup_id,
        "dump_filename": f"smart_money_{backup_id}.dump",
        "artifact_sha256": dump_sha,
        "completed_at": "2026-12-01T09:50:00Z",
        "upload_verified": True,
    }
    manifest_path = storage_dir / f"manifest_{backup_id}.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    _persist_restore_receipt(storage_adapter, backup_id, {
        "backup_id": backup_id,
        "dump_sha256": dump_sha,
        "status": status,
        "outcome": status,
        "cleanup_status": "DROPPED_CLEANLY",
        "verified_at": verified_at,
    })
    if tamper:
        receipt_path = storage_dir / f"restore_receipt_{backup_id}.json"
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
        data["dump_sha256"] = "0" * 64
        receipt_path.write_text(json.dumps(data), encoding="utf-8")


# ── Offline unit tests (no PG server needed) ──────────────────────────────────


def test_jpm_manifest_and_allowlist_verification(tmp_path):
    manifest_sha, targets = load_verified_jpm_manifest()
    assert manifest_sha == JPM_BACKFILL_MANIFEST_SHA256
    assert tuple(targets.keys()) == HISTORICAL_BACKFILL_JPM_ACCESSIONS

    bad_manifest = tmp_path / "tampered_manifest.json"
    bad_manifest.write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="BACKFILL_MANIFEST_SHA_MISMATCH"):
        load_verified_jpm_manifest(manifest_path=bad_manifest)


def test_historical_backfill_authorization_guard_bounds():
    now = datetime(2026, 12, 1, 10, 5, tzinfo=timezone.utc)
    jpm_issuers = [{"ticker": "JPM", "cik": HISTORICAL_BACKFILL_JPM_CIK}]
    require_continuous_authorization(env=_jpm_backfill_grant(), issuers=jpm_issuers, now=now)

    # Rejects > 15-minute grant window
    with pytest.raises(RuntimeError, match="BACKFILL_WINDOW_EXCEEDED"):
        require_continuous_authorization(
            env=_jpm_backfill_grant(ARX_CONTINUOUS_AUTH_EXPIRES_AT="2026-12-01T10:15:01Z"),
            issuers=jpm_issuers,
            now=now,
        )

    # Rejects expired grant
    with pytest.raises(RuntimeError, match="CONTINUOUS_AUTH_EXPIRED"):
        require_continuous_authorization(
            env=_jpm_backfill_grant(),
            issuers=jpm_issuers,
            now=datetime(2026, 12, 1, 10, 15, tzinfo=timezone.utc),
        )

    # Rejects wrong release SHA
    with pytest.raises(RuntimeError, match="CONTINUOUS_AUTH_RELEASE_MISMATCH"):
        require_continuous_authorization(
            env=_jpm_backfill_grant(ARX_CONTINUOUS_AUTH_RELEASE_SHA="f" * 40),
            issuers=jpm_issuers,
            now=now,
        )

    # Rejects non-JPM issuer
    with pytest.raises(RuntimeError, match="CONTINUOUS_AUTH_ISSUER_MISMATCH"):
        require_continuous_authorization(
            env=_jpm_backfill_grant(),
            issuers=[{"ticker": "AAPL", "cik": COHORT_CIKS["AAPL"]}],
            now=now,
        )

    # Rejects out-of-scope accession
    out_of_scope = ["0001225208-26-008974", "0001225208-26-008051", "0001225208-26-008050", "0009999999-26-000001"]
    bad_sha = hashlib.sha256(json.dumps(out_of_scope, separators=(",", ":")).encode()).hexdigest()
    with pytest.raises(RuntimeError, match="BACKFILL_ACCESSION_OUT_OF_SCOPE"):
        require_continuous_authorization(
            env=_jpm_backfill_grant(
                ARX_BACKFILL_ACCESSIONS=",".join(out_of_scope),
                ARX_BACKFILL_ALLOWLIST_SHA256=bad_sha,
            ),
            issuers=jpm_issuers,
            now=now,
        )

    # Existing recurring 10-issuer pilot scope remains strictly unaffected
    cohort_issuers = [{"ticker": t, "cik": c} for t, c in COHORT_CIKS.items()]
    cohort_env = trial_grant(
        ARX_CONTINUOUS_AUTH_SCOPE=SCOPE_TRIAL_10,
        ARX_CONTINUOUS_AUTH_ISSUED_AT="2026-12-01T14:00:00Z",
        ARX_CONTINUOUS_AUTH_EXPIRES_AT="2026-12-01T21:41:00Z",
    )
    require_continuous_authorization(
        env=cohort_env,
        issuers=cohort_issuers,
        now=datetime(2026, 12, 1, 14, 16, tzinfo=timezone.utc),
    )


# ── Disposable PostgreSQL 16 rehearsal tests ──────────────────────────────────


def test_pg16_jpm_backfill_confined_with_provenance_and_rate_limit(
    disposable_db, cohort_dsn, cohort_storage, monkeypatch
):
    _setup_cohort_db(cohort_dsn, monkeypatch)
    storage_adapter, _, _, storage_dir = cohort_storage
    _seed_backfill_restore_receipt(storage_adapter, storage_dir, verified_at="2026-12-01T09:55:00Z")
    monkeypatch.setattr(freshness_authority, "get_backup_storage_adapter", lambda: storage_adapter)
    monkeypatch.setattr(worker, "validate_storage_configuration", lambda: None)
    monkeypatch.delenv("RAILWAY_GIT_COMMIT_SHA", raising=False)

    grant = _jpm_backfill_grant()
    for k, v in grant.items():
        monkeypatch.setenv(k, v)

    fixed_now = datetime(2026, 12, 1, 10, 5, tzinfo=timezone.utc)

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now.astimezone(tz) if tz else fixed_now.replace(tzinfo=None)

    monkeypatch.setattr(continuous_authorization, "datetime", FixedClock)

    sent_urls: list[str] = []
    dates_by_compact = {
        "000122520826008974": "2026-11-13",
        "000122520826008051": "2026-10-01",
        "000122520826008050": "2026-10-01",
        "000122520826007727": "2026-09-10",
    }

    def fake_send(_adapter, request, **_kwargs):
        sent_urls.append(request.url)
        compact = request.url.split("/")[-2]
        resp = requests.Response()
        resp.url = request.url
        resp.request = request
        resp.status_code = 200
        resp._content = _jpm_form4_xml(dates_by_compact[compact]).encode("utf-8")
        return resp

    monkeypatch.setattr(HTTPAdapter, "send", fake_send)

    w = worker.SmartMoneyIngestionWorker(dsn=disposable_db, containment_gate=Mock())
    assert w.validate_preflight() is True
    assert w.acquire_egress_authority(max_attempts=1) is True
    try:
        res = w.run_historical_backfill(rate_limiter=SecRateLimiter(max_per_second=10.0))
    finally:
        w.release_egress_authority()

    assert res["status"] == "SUCCESS"
    assert res["provenance"] == "HISTORICAL_BACKFILL"
    assert res["manifest_sha256"] == JPM_BACKFILL_MANIFEST_SHA256
    assert res["allowlist_sha256"] == HISTORICAL_BACKFILL_ALLOWLIST_SHA256
    assert res["ingested_accessions"] == list(HISTORICAL_BACKFILL_JPM_ACCESSIONS)
    assert res["attempts_used_run"] == 4
    assert res["pacing_status"] == "VERIFIED"
    assert len(sent_urls) == 4

    with psycopg2.connect(cohort_dsn, cursor_factory=RealDictCursor) as conn, conn.cursor() as cur:
        cur.execute("SELECT accession_number, ticker, cik FROM form4_raw_filings ORDER BY filing_date DESC")
        rows = cur.fetchall()
        assert [r["accession_number"] for r in rows] == list(HISTORICAL_BACKFILL_JPM_ACCESSIONS)
        assert all(r["ticker"] == "JPM" and r["cik"] == "0000019617" for r in rows)

        cur.execute("SELECT accession_number, source FROM sm_source_availability_ledger")
        ledger = cur.fetchall()
        assert len(ledger) == 4
        assert all(r["source"] == "HISTORICAL_BACKFILL" for r in ledger)

        cur.execute("SELECT COUNT(*) AS n FROM form4_parsed_transactions")
        assert cur.fetchone()["n"] == 4

        cur.execute("SELECT COUNT(*) AS n FROM sm_source_gaps")
        assert cur.fetchone()["n"] == 0

    with psycopg2.connect(disposable_db, cursor_factory=RealDictCursor) as can, can.cursor() as cur:
        for table in ("form4_raw_filings", "form4_parsed_transactions", "sm_source_availability_ledger", "sm_reconciliation_receipts", "scanner_active_snapshots"):
            cur.execute(f"SELECT COUNT(*) AS n FROM {table}")
            assert cur.fetchone()["n"] == 0
        cur.execute("SELECT COUNT(*) AS n FROM pg_locks WHERE locktype = 'advisory' AND granted")
        assert cur.fetchone()["n"] == 0


def test_pg16_jpm_backfill_deduplicates_and_carries_12_attempt_budget_across_restarts(
    disposable_db, cohort_dsn, cohort_storage, monkeypatch
):
    _setup_cohort_db(cohort_dsn, monkeypatch)
    storage_adapter, _, _, storage_dir = cohort_storage
    _seed_backfill_restore_receipt(storage_adapter, storage_dir, verified_at="2026-12-01T09:55:00Z")
    monkeypatch.setattr(freshness_authority, "get_backup_storage_adapter", lambda: storage_adapter)
    monkeypatch.setattr(worker, "validate_storage_configuration", lambda: None)
    monkeypatch.delenv("RAILWAY_GIT_COMMIT_SHA", raising=False)

    grant = _jpm_backfill_grant()
    for k, v in grant.items():
        monkeypatch.setenv(k, v)

    fixed_now = datetime(2026, 12, 1, 10, 5, tzinfo=timezone.utc)

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now.astimezone(tz) if tz else fixed_now.replace(tzinfo=None)

    monkeypatch.setattr(continuous_authorization, "datetime", FixedClock)

    # Run 1:
    # - acc1 (008974): 200 OK (1 attempt)
    # - acc2 (008051): 302 redirect -> 200 OK (2 attempts)
    # - acc3 (008050): 503 -> retry 503 -> fallback 503 -> fallback retry 503 (4 attempts, fails)
    # - acc4 (007727): 503 -> retry 503 -> fallback 503 -> fallback retry 503 (4 attempts, fails)
    # Total Run 1 attempts = 1 + 2 + 4 + 4 = 11 attempts (1 attempt remaining out of 12!)
    calls_run1: list[str] = []

    def send_run1(_adapter, request, **_kwargs):
        calls_run1.append(request.url)
        resp = requests.Response()
        resp.url = request.url
        resp.request = request
        if "000122520826008974" in request.url:
            resp.status_code = 200
            resp._content = _jpm_form4_xml("2026-11-13").encode("utf-8")
        elif "000122520826008051" in request.url and "redirected" not in request.url:
            resp.status_code = 302
            resp.headers["Location"] = "https://www.sec.gov/Archives/edgar/data/19617/000122520826008051/redirected_doc4.xml"
            resp._content = b""
        elif "redirected_doc4.xml" in request.url:
            resp.status_code = 200
            resp._content = _jpm_form4_xml("2026-10-01").encode("utf-8")
        else:
            resp.status_code = 503
            resp._content = b"unavailable"
        return resp

    monkeypatch.setattr(HTTPAdapter, "send", send_run1)
    fast_limiter = SecRateLimiter(max_per_second=5.0)
    monkeypatch.setattr(fast_limiter, "acquire", lambda: {
        "limiter_admitted_monotonic": 1.0,
        "limiter_admitted_utc": "2026-12-01T10:05:00+00:00",
        "since_last_admission_monotonic_sec": 0.25,
        "decision": "IMMEDIATE",
        "waited_sec": 0.0,
    })

    w1 = worker.SmartMoneyIngestionWorker(dsn=disposable_db, containment_gate=Mock())
    assert w1.validate_preflight() is True
    assert w1.acquire_egress_authority(max_attempts=1) is True
    try:
        res1 = w1.run_historical_backfill(
            rate_limiter=fast_limiter,
            max_retries_per_accession=1,
            fallback_urls={
                "0001225208-26-008050": ["https://www.sec.gov/Archives/edgar/data/19617/000122520826008050/fallback.xml"],
                "0001225208-26-007727": ["https://www.sec.gov/Archives/edgar/data/19617/000122520826007727/fallback.xml"],
            },
        )
    finally:
        w1.release_egress_authority()

    assert res1["attempts_used_run"] == 11
    assert res1["attempts_used_total"] == 11
    assert res1["ingested_accessions"] == ["0001225208-26-008974", "0001225208-26-008051"]
    assert len(res1["gaps"]) == 2

    # Run 2 (worker restart with same grant_id):
    # - acc1 & acc2 are deduplicated (0 HTTP calls)
    # - Only 1 HTTP attempt remains out of 12: acc3 succeeds on 1st attempt, then acc4 is blocked at ceiling=12!
    calls_run2: list[str] = []

    def send_run2(_adapter, request, **_kwargs):
        calls_run2.append(request.url)
        resp = requests.Response()
        resp.url = request.url
        resp.request = request
        resp.status_code = 200
        resp._content = _jpm_form4_xml("2026-10-01").encode("utf-8")
        return resp

    monkeypatch.setattr(HTTPAdapter, "send", send_run2)
    w2 = worker.SmartMoneyIngestionWorker(dsn=disposable_db, containment_gate=Mock())
    assert w2.validate_preflight() is True
    assert w2.acquire_egress_authority(max_attempts=1) is True
    try:
        res2 = w2.run_historical_backfill(rate_limiter=fast_limiter, max_retries_per_accession=0)
    finally:
        w2.release_egress_authority()

    assert res2["skipped_duplicates"] == ["0001225208-26-008974", "0001225208-26-008051"]
    assert res2["attempts_used_prior"] == 11
    assert res2["attempts_used_run"] == 1
    assert res2["attempts_used_total"] == 12
    assert len(calls_run2) == 1
    assert "000122520826008050" in calls_run2[0]
    assert res2["ingested_accessions"] == ["0001225208-26-008050"]
    assert len(res2["gaps"]) == 1
    assert res2["gaps"][0]["accession_number"] == "0001225208-26-007727"
    assert "BUDGET" in res2["gaps"][0]["reason"]


def test_pg16_jpm_backfill_gap_preserves_watermark_and_rejects_bad_restore_receipts(
    disposable_db, cohort_dsn, cohort_storage, monkeypatch
):
    _setup_cohort_db(cohort_dsn, monkeypatch)
    storage_adapter, _, _, storage_dir = cohort_storage
    _clear_storage_artifacts(storage_dir)
    monkeypatch.setattr(freshness_authority, "get_backup_storage_adapter", lambda: storage_adapter)
    monkeypatch.setattr(worker, "validate_storage_configuration", lambda: None)
    monkeypatch.delenv("RAILWAY_GIT_COMMIT_SHA", raising=False)

    grant = _jpm_backfill_grant()
    for k, v in grant.items():
        monkeypatch.setenv(k, v)

    fixed_now = datetime(2026, 12, 1, 10, 5, tzinfo=timezone.utc)

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now.astimezone(tz) if tz else fixed_now.replace(tzinfo=None)

    monkeypatch.setattr(continuous_authorization, "datetime", FixedClock)

    # Restore receipt gate checks: missing -> stale -> tampered -> failed -> post-arming
    for pattern in ("restore_receipt_*.json", "manifest_*.json", "smart_money_*.dump"):
        for f in Path(storage_adapter.base_directory).glob(pattern):
            f.unlink()
    w_bad = worker.SmartMoneyIngestionWorker(dsn=disposable_db, containment_gate=Mock())
    with pytest.raises(RuntimeError, match="RESTORE_PREREQUISITE_MISSING"):
        w_bad.validate_preflight()

    _seed_backfill_restore_receipt(storage_adapter, storage_dir, verified_at="2026-11-30T20:00:00Z")
    with pytest.raises(RuntimeError, match="RESTORE_PREREQUISITE_STALE"):
        w_bad.validate_preflight()

    _seed_backfill_restore_receipt(storage_adapter, storage_dir, verified_at="2026-12-01T09:55:00Z", tamper=True)
    with pytest.raises(RuntimeError, match="RESTORE_PREREQUISITE_TAMPERED"):
        w_bad.validate_preflight()

    _seed_backfill_restore_receipt(storage_adapter, storage_dir, verified_at="2026-12-01T09:55:00Z", status="FAILED")
    with pytest.raises(RuntimeError, match="RESTORE_PREREQUISITE_FAILED"):
        w_bad.validate_preflight()

    _seed_backfill_restore_receipt(storage_adapter, storage_dir, verified_at="2026-12-01T10:02:00Z")
    with pytest.raises(RuntimeError, match="RESTORE_PREREQUISITE_AFTER_ARMING"):
        w_bad.validate_preflight()

    # Replace with valid pre-arming receipt and seed an existing prior watermark
    _seed_backfill_restore_receipt(storage_adapter, storage_dir, verified_at="2026-12-01T09:55:00Z")

    prior_wm = "2026-11-30T21:15:00+00:00"
    from analyst_dashboard.smart_money.storage.postgres_repository import PostgresSmartMoneyRepository
    PostgresSmartMoneyRepository(dsn=cohort_dsn).save_reconciliation_receipt({
        "receipt_id": "50c5575f-55b8-4242-bf94-089942814144",
        "interval_start": "2026-11-30T21:15:00+00:00",
        "interval_end": "2026-11-30T21:30:09+00:00",
        "certified_watermark": prior_wm,
        "receipt_version": 1,
        "expected_count": 0,
        "accounted_count": 0,
        "missing_count": 0,
        "material_gap_count": 0,
        "coverage_status": "PARTIAL",
        "failure_reasons": {},
        "covered_ciks": [],
        "covered_tickers": [],
        "accession_inventory": [],
        "source_hashes": {},
        "reconciliation_hash": "a" * 64,
        "release_sha": TEST_RELEASE_SHA,
    })

    def send_partial_failures(_adapter, request, **_kwargs):
        resp = requests.Response()
        resp.url = request.url
        resp.request = request
        if "000122520826008974" in request.url:
            resp.status_code = 500
            resp._content = b"error"
        elif "000122520826008051" in request.url:
            resp.status_code = 200
            resp._content = b"<invalidXml>not form4</invalidXml>"
        elif "000122520826008050" in request.url:
            resp.status_code = 200
            resp._content = _jpm_form4_xml("2026-10-01").encode("utf-8")
        else:
            resp.status_code = 200
            resp._content = _jpm_form4_xml("2026-09-10").encode("utf-8")
        return resp

    monkeypatch.setattr(HTTPAdapter, "send", send_partial_failures)
    fast_limiter = SecRateLimiter(max_per_second=5.0)
    monkeypatch.setattr(fast_limiter, "acquire", lambda: {
        "limiter_admitted_monotonic": 1.0,
        "limiter_admitted_utc": "2026-12-01T10:05:00+00:00",
        "since_last_admission_monotonic_sec": 0.25,
        "decision": "IMMEDIATE",
        "waited_sec": 0.0,
    })

    w_ok = worker.SmartMoneyIngestionWorker(dsn=disposable_db, containment_gate=Mock())
    assert w_ok.validate_preflight() is True
    assert w_ok.acquire_egress_authority(max_attempts=1) is True
    try:
        res = w_ok.run_historical_backfill(rate_limiter=fast_limiter, max_retries_per_accession=0)
    finally:
        w_ok.release_egress_authority()

    assert res["status"] == "PARTIAL_WITH_GAPS"
    assert res["certified_watermark"] == prior_wm
    assert [g["gap_type"] for g in res["gaps"]] == [
        "HISTORICAL_BACKFILL_FETCH_FAILED",
        "HISTORICAL_BACKFILL_PARSE_FAILED",
    ]
    with psycopg2.connect(cohort_dsn, cursor_factory=RealDictCursor) as conn, conn.cursor() as cur:
        cur.execute("SELECT accession_number, gap_type, status FROM sm_source_gaps ORDER BY accession_number DESC")
        gaps = cur.fetchall()
        assert len(gaps) == 2
        assert gaps[0]["accession_number"] == "0001225208-26-008974"
        assert gaps[0]["gap_type"] == "HISTORICAL_BACKFILL_FETCH_FAILED"
        assert gaps[0]["status"] == "OPEN"
        assert gaps[1]["accession_number"] == "0001225208-26-008051"
        assert gaps[1]["gap_type"] == "HISTORICAL_BACKFILL_PARSE_FAILED"
        assert gaps[1]["status"] == "OPEN"


@pytest.mark.parametrize("denied_status", [401, 403])
def test_pg16_jpm_backfill_sets_sec_headers_and_stops_on_terminal_access_denial(
    denied_status, disposable_db, cohort_dsn, cohort_storage, monkeypatch
):
    """Verify User-Agent/Accept headers and terminal fail-closed stop on HTTP 401/403."""
    _setup_cohort_db(cohort_dsn, monkeypatch)
    storage_adapter, _, _, storage_dir = cohort_storage
    _seed_backfill_restore_receipt(storage_adapter, storage_dir, verified_at="2026-12-01T09:55:00Z")
    monkeypatch.setattr(freshness_authority, "get_backup_storage_adapter", lambda: storage_adapter)

    prior_wm = "2026-11-30T21:15:00+00:00"
    from analyst_dashboard.smart_money.storage.postgres_repository import PostgresSmartMoneyRepository
    PostgresSmartMoneyRepository(dsn=cohort_dsn).save_reconciliation_receipt({
        "receipt_id": "50c5575f-55b8-4242-bf94-089942814144",
        "interval_start": "2026-11-30T21:15:00+00:00",
        "interval_end": "2026-11-30T21:30:09+00:00",
        "certified_watermark": prior_wm,
        "receipt_version": 1,
        "expected_count": 0,
        "accounted_count": 0,
        "missing_count": 0,
        "material_gap_count": 0,
        "coverage_status": "PARTIAL",
        "failure_reasons": {},
        "covered_ciks": [],
        "covered_tickers": [],
        "accession_inventory": [],
        "source_hashes": {},
        "reconciliation_hash": "h" * 64,
        "release_sha": TEST_RELEASE_SHA,
    })

    monkeypatch.setenv("ARX_BACKFILL_RESTORE_CUTOFF_UTC", "2026-12-01T10:00:00Z")
    monkeypatch.setattr(worker, "validate_storage_configuration", lambda: None)
    monkeypatch.delenv("RAILWAY_GIT_COMMIT_SHA", raising=False)

    grant = _jpm_backfill_grant()
    for k, v in grant.items():
        monkeypatch.setenv(k, v)

    fixed_now = datetime(2026, 12, 1, 10, 5, tzinfo=timezone.utc)

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now.astimezone(tz) if tz else fixed_now.replace(tzinfo=None)

    monkeypatch.setattr(continuous_authorization, "datetime", FixedClock)

    captured_requests: list[dict[str, str]] = []

    def send_denied(_adapter, request, **_kwargs):
        captured_requests.append({
            "url": request.url,
            "user_agent": str(request.headers.get("User-Agent", "")),
            "accept": str(request.headers.get("Accept", "")),
        })
        resp = requests.Response()
        resp.url = request.url
        resp.request = request
        resp.status_code = denied_status
        resp.headers["Server"] = "AkamaiGHost"
        resp.headers["Content-Type"] = "text/html"
        resp.headers["X-Request-Id"] = "sec-req-abc-123"
        resp.headers["Set-Cookie"] = "secret_session=should_not_leak"
        resp._content = b"<html>RAW_SECRET_BODY_DO_NOT_LOG</html>"
        return resp

    monkeypatch.setattr(HTTPAdapter, "send", send_denied)
    fast_limiter = SecRateLimiter(max_per_second=5.0)
    monkeypatch.setattr(fast_limiter, "acquire", lambda: {
        "limiter_admitted_monotonic": 1.0,
        "limiter_admitted_utc": "2026-12-01T10:05:00+00:00",
        "since_last_admission_monotonic_sec": 0.25,
        "decision": "IMMEDIATE",
        "waited_sec": 0.0,
    })

    w = worker.SmartMoneyIngestionWorker(dsn=disposable_db, containment_gate=Mock())
    assert w.validate_preflight() is True
    assert w.acquire_egress_authority(max_attempts=1) is True
    try:
        res = w.run_historical_backfill(
            rate_limiter=fast_limiter,
            max_retries_per_accession=1,
            fallback_urls={
                "0001225208-26-008974": ["https://www.sec.gov/Archives/edgar/data/19617/000122520826008974/fallback.xml"],
            },
        )
    finally:
        w.release_egress_authority()

    # 1. Exactly 1 HTTP request sent (no retry, no fallback, no later accessions)
    assert len(captured_requests) == 1
    assert captured_requests[0]["user_agent"] == "ARX Terminal Research (ops@arxterminal.com)"
    assert captured_requests[0]["accept"] == "application/json, application/xml, text/plain"

    # 2. Durable attempt accounting == 1
    assert res["attempts_used_run"] == 1
    assert res["attempts_used_total"] == 1
    assert res["status"] == "PARTIAL_WITH_GAPS"
    assert res["certified_watermark"] == prior_wm
    assert res["ingested_accessions"] == []

    # 3. Gaps distinguish denied filing from unattempted filings
    assert len(res["gaps"]) == 4
    assert res["gaps"][0]["accession_number"] == "0001225208-26-008974"
    assert res["gaps"][0]["gap_type"] == "HISTORICAL_BACKFILL_FETCH_FAILED"
    assert res["gaps"][0]["reason"] == f"HTTP_{denied_status}"
    assert res["gaps"][0]["attempted"] is True
    assert res["gaps"][0]["diagnostic_metadata"] == {
        "status_code": denied_status,
        "request_id": "sec-req-abc-123",
        "request_id_header": "x-request-id",
        "server": "AkamaiGHost",
        "content_type": "text/html",
    }
    for unattempted_gap, expected_acc in zip(res["gaps"][1:], HISTORICAL_BACKFILL_JPM_ACCESSIONS[1:]):
        assert unattempted_gap["accession_number"] == expected_acc
        assert unattempted_gap["gap_type"] == "HISTORICAL_BACKFILL_UNATTEMPTED_AFTER_ACCESS_DENIAL"
        assert unattempted_gap["reason"] == f"ABORTED_AFTER_HTTP_{denied_status}"
        assert unattempted_gap["attempted"] is False

    # 4. DB state: 1 attempt event, 4 OPEN gaps, PARTIAL receipt, unchanged watermark, no leaked secrets/bodies
    with psycopg2.connect(cohort_dsn, cursor_factory=RealDictCursor) as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) AS n FROM sm_audit_events WHERE event_type = 'SEC_HISTORICAL_BACKFILL_ATTEMPT'")
        assert cur.fetchone()["n"] == 1
        cur.execute("SELECT COUNT(*) AS n FROM sm_audit_events WHERE event_type = 'SEC_OUTBOUND_TIMING'")
        assert cur.fetchone()["n"] == 1
        cur.execute("SELECT accession_number, gap_type, description, status FROM sm_source_gaps")
        db_gaps = {row["accession_number"]: row for row in cur.fetchall()}
        assert len(db_gaps) == 4
        assert db_gaps["0001225208-26-008974"]["gap_type"] == "HISTORICAL_BACKFILL_FETCH_FAILED"
        assert "sec-req-abc-123" in db_gaps["0001225208-26-008974"]["description"]
        for acc in HISTORICAL_BACKFILL_JPM_ACCESSIONS[1:]:
            assert db_gaps[acc]["gap_type"] == "HISTORICAL_BACKFILL_UNATTEMPTED_AFTER_ACCESS_DENIAL"
            assert db_gaps[acc]["status"] == "OPEN"
        cur.execute(
            "SELECT coverage_status, certified_watermark, failure_reasons FROM sm_reconciliation_receipts WHERE receipt_id = %s",
            (res["receipt_id"],),
        )
        receipt = cur.fetchone()
        assert receipt["coverage_status"] == "PARTIAL"
        assert receipt["certified_watermark"].astimezone(timezone.utc).isoformat() == prior_wm
        serialized = json.dumps(dict(receipt), default=str) + json.dumps(list(db_gaps.values()), default=str)
        assert "RAW_SECRET_BODY_DO_NOT_LOG" not in serialized
        assert "should_not_leak" not in serialized
        assert "ARX Terminal Research" not in serialized


@pytest.mark.parametrize("denied_status", [401, 403])
def test_offline_jpm_backfill_headers_and_terminal_access_denial(denied_status, tmp_path, monkeypatch):
    """Pure offline fixture test (no PG required) for headers, 1-request stop, gaps, and watermark."""
    from analyst_dashboard.smart_money.historical_backfill import execute_jpm_historical_backfill

    monkeypatch.delenv("RAILWAY_GIT_COMMIT_SHA", raising=False)
    for k, v in _jpm_backfill_grant().items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("ARX_BACKFILL_RESTORE_CUTOFF_UTC", "2026-12-01T10:00:00Z")

    fixed_now = datetime(2026, 12, 1, 10, 5, tzinfo=timezone.utc)

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now.astimezone(tz) if tz else fixed_now.replace(tzinfo=None)

    monkeypatch.setattr(continuous_authorization, "datetime", FixedClock)

    from analyst_dashboard.smart_money import historical_backfill as hb_mod

    monkeypatch.setattr(hb_mod, "verify_cohort_backup_destination", lambda *_a, **_kw: None)
    monkeypatch.setattr(hb_mod, "verify_cohort_database", lambda *_a, **_kw: None)
    monkeypatch.setattr(hb_mod, "verify_cohort_restore_prerequisite", lambda *_a, **_kw: None)

    class _DummyConnCtx:
        def __enter__(self):
            return object()

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(hb_mod, "get_connection", lambda **_kw: _DummyConnCtx())

    prior_wm = datetime(2026, 11, 30, 21, 15, tzinfo=timezone.utc)
    attempts: list[dict] = []
    timing_events: list[dict] = []
    saved_gaps: list[dict] = []
    saved_receipts: list[dict] = []

    class _FakeRepo:
        def count_backfill_budget_attempts(self, _budget_key):
            return len(attempts)

        def reserve_backfill_attempt(self, *, budget_key, grant_id, max_attempts, payload):
            if len(attempts) >= int(max_attempts):
                from analyst_dashboard.smart_money.continuous_pipeline import ContinuousBudgetExceededError
                raise ContinuousBudgetExceededError("BACKFILL_BUDGET_EXHAUSTED")
            attempts.append({**payload, "backfill_budget_key": budget_key, "grant_id": grant_id})
            return len(attempts)

        def get_backfill_completed_accessions(self, *_a):
            return set()

        def save_outbound_timing_event(self, _grant_id, payload):
            timing_events.append(payload)
            return "evt-timing"

        def get_latest_watermark(self):
            return prior_wm

        def save_source_gap(self, **kwargs):
            saved_gaps.append(kwargs)
            return f"gap-{len(saved_gaps)}"

        def save_reconciliation_receipt(self, receipt_meta):
            saved_receipts.append(receipt_meta)

    captured_headers: list[dict[str, str]] = []

    def send_denied(_adapter, request, **_kwargs):
        captured_headers.append({
            "user_agent": str(request.headers.get("User-Agent", "")),
            "accept": str(request.headers.get("Accept", "")),
        })
        resp = requests.Response()
        resp.url = request.url
        resp.request = request
        resp.status_code = denied_status
        resp.headers["X-Request-Id"] = "req-offline-999"
        resp.headers["Set-Cookie"] = "session=secret_cookie"
        resp._content = b"BODY_SHOULD_NOT_BE_LOGGED"
        return resp

    monkeypatch.setattr(HTTPAdapter, "send", send_denied)
    fast_limiter = SecRateLimiter(max_per_second=5.0)
    monkeypatch.setattr(fast_limiter, "acquire", lambda: {
        "limiter_admitted_monotonic": 1.0,
        "limiter_admitted_utc": "2026-12-01T10:05:00+00:00",
        "since_last_admission_monotonic_sec": 0.25,
        "decision": "IMMEDIATE",
        "waited_sec": 0.0,
    })

    gate = Mock()
    gate.check_ingestion_eligibility.return_value = True

    res = execute_jpm_historical_backfill(
        dsn="postgresql://unused",
        owner_conn=None,
        storage_adapter=Mock(),
        containment_gate=gate,
        repository=_FakeRepo(),
        rate_limiter=fast_limiter,
        max_retries_per_accession=1,
        fallback_urls={
            "0001225208-26-008974": ["https://www.sec.gov/Archives/edgar/data/19617/000122520826008974/fallback.xml"],
        },
        allow_test_mode=True,
    )

    assert len(captured_headers) == 1
    assert captured_headers[0]["user_agent"] == "ARX Terminal Research (ops@arxterminal.com)"
    assert captured_headers[0]["accept"] == "application/json, application/xml, text/plain"
    assert len(attempts) == 1
    assert len(timing_events) == 1
    assert res["attempts_used_run"] == 1
    assert res["certified_watermark"] == prior_wm.isoformat()
    assert len(saved_gaps) == 4
    assert saved_gaps[0]["gap_type"] == "HISTORICAL_BACKFILL_FETCH_FAILED"
    assert [g["gap_type"] for g in saved_gaps[1:]] == [
        "HISTORICAL_BACKFILL_UNATTEMPTED_AFTER_ACCESS_DENIAL"
    ] * 3
    assert len(saved_receipts) == 1
    assert saved_receipts[0]["coverage_status"] == "PARTIAL"
    serialized = json.dumps(saved_receipts[0], default=str) + json.dumps(saved_gaps, default=str)
    assert "BODY_SHOULD_NOT_BE_LOGGED" not in serialized
    assert "secret_cookie" not in serialized
    assert "ARX Terminal Research" not in serialized


def test_pg16_jpm_backfill_cumulative_cap_12_across_grants_crash_and_concurrency(
    disposable_db, cohort_dsn, cohort_storage, monkeypatch
):
    """Prove 8 legacy attempts + 4 remaining cap across replacement grant, crash, and concurrency."""
    import concurrent.futures
    from analyst_dashboard.smart_money.historical_backfill import (
        JPM_BACKFILL_BUDGET_KEY,
        HISTORICAL_BACKFILL_PROVENANCE,
    )
    from analyst_dashboard.smart_money.continuous_pipeline import ContinuousBudgetExceededError
    from analyst_dashboard.smart_money.storage.postgres_repository import PostgresSmartMoneyRepository

    _setup_cohort_db(cohort_dsn, monkeypatch)
    storage_adapter, _, _, storage_dir = cohort_storage
    _seed_backfill_restore_receipt(storage_adapter, storage_dir, verified_at="2026-12-01T09:55:00Z")
    monkeypatch.setattr(freshness_authority, "get_backup_storage_adapter", lambda: storage_adapter)
    monkeypatch.setenv("ARX_BACKFILL_RESTORE_CUTOFF_UTC", "2026-12-01T10:00:00Z")
    monkeypatch.setattr(worker, "validate_storage_configuration", lambda: None)
    monkeypatch.delenv("RAILWAY_GIT_COMMIT_SHA", raising=False)

    prior_wm = "2026-11-30T21:15:00+00:00"
    repo = PostgresSmartMoneyRepository(dsn=cohort_dsn)
    repo.save_reconciliation_receipt({
        "receipt_id": "cae551ec-94b6-4d73-a74a-fcdc501dfe4c",
        "interval_start": "2026-11-30T21:15:00+00:00",
        "interval_end": "2026-11-30T21:30:09+00:00",
        "certified_watermark": prior_wm,
        "receipt_version": 1,
        "expected_count": 4,
        "accounted_count": 0,
        "missing_count": 4,
        "material_gap_count": 4,
        "coverage_status": "PARTIAL",
        "failure_reasons": {},
        "covered_ciks": [],
        "covered_tickers": [],
        "accession_inventory": [],
        "source_hashes": {},
        "reconciliation_hash": "h" * 64,
        "release_sha": "5298aeccb643ec7637fb8a58335307b214f6d089",
    })

    # Seed the exact 8 legacy unkeyed attempts under grant 2f7b990a771a47af80f4d0635fc873bc
    legacy_grant = "2f7b990a771a47af80f4d0635fc873bc"
    for acc in HISTORICAL_BACKFILL_JPM_ACCESSIONS:
        compact = acc.replace("-", "")
        for kind in ("INITIAL", "RETRY"):
            repo.save_backfill_attempt(
                legacy_grant,
                {
                    "provenance": HISTORICAL_BACKFILL_PROVENANCE,
                    "grant_id": legacy_grant,
                    "release_sha": "5298aeccb643ec7637fb8a58335307b214f6d089",
                    "issuer": "JPM",
                    "attempt_kind": kind,
                    "url": f"https://www.sec.gov/Archives/edgar/data/19617/{compact}/doc4.xml",
                },
            )

    assert repo.count_backfill_budget_attempts(JPM_BACKFILL_BUDGET_KEY) == 8

    # Ambiguous unkeyed row must fail closed
    with psycopg2.connect(cohort_dsn) as conn, conn.cursor() as cur:
        cur.execute(
            """INSERT INTO sm_audit_events (event_id, event_type, subject_id, payload, event_hash)
               VALUES ('00000000-0000-0000-0000-000000000999', 'SEC_HISTORICAL_BACKFILL_ATTEMPT', 'unknown-grant', '{"issuer":"JPM"}'::jsonb, 'abc')"""
        )
        conn.commit()
    with pytest.raises(RuntimeError, match="BACKFILL_BUDGET_ATTRIBUTION_AMBIGUOUS"):
        repo.count_backfill_budget_attempts(JPM_BACKFILL_BUDGET_KEY)

    # Remove the synthetic ambiguous row (using a fresh DB or deleting? trg_audit_append_only blocks delete, so test in separate sub-check or re-setup!)
    _setup_cohort_db(cohort_dsn, monkeypatch)
    _seed_backfill_restore_receipt(storage_adapter, storage_dir, verified_at="2026-12-01T09:55:00Z")
    repo.save_reconciliation_receipt({
        "receipt_id": "cae551ec-94b6-4d73-a74a-fcdc501dfe4c",
        "interval_start": "2026-11-30T21:15:00+00:00",
        "interval_end": "2026-11-30T21:30:09+00:00",
        "certified_watermark": prior_wm,
        "receipt_version": 1,
        "expected_count": 4,
        "accounted_count": 0,
        "missing_count": 4,
        "material_gap_count": 4,
        "coverage_status": "PARTIAL",
        "failure_reasons": {},
        "covered_ciks": [],
        "covered_tickers": [],
        "accession_inventory": [],
        "source_hashes": {},
        "reconciliation_hash": "h" * 64,
        "release_sha": "5298aeccb643ec7637fb8a58335307b214f6d089",
    })
    for acc in HISTORICAL_BACKFILL_JPM_ACCESSIONS:
        compact = acc.replace("-", "")
        for kind in ("INITIAL", "RETRY"):
            repo.save_backfill_attempt(
                legacy_grant,
                {
                    "provenance": HISTORICAL_BACKFILL_PROVENANCE,
                    "grant_id": legacy_grant,
                    "release_sha": "5298aeccb643ec7637fb8a58335307b214f6d089",
                    "issuer": "JPM",
                    "attempt_kind": kind,
                    "url": f"https://www.sec.gov/Archives/edgar/data/19617/{compact}/doc4.xml",
                },
            )

    # Replacement grant + new release SHA: only 4 attempts remain!
    new_release = "c" * 40
    for k, v in _jpm_backfill_grant(
        ARX_CONTINUOUS_AUTH_ID="d" * 32,
        ARX_CONTINUOUS_AUTH_RELEASE_SHA=new_release,
        ARX_RELEASE_SHA=new_release,
    ).items():
        monkeypatch.setenv(k, v)

    fixed_now = datetime(2026, 12, 1, 10, 5, tzinfo=timezone.utc)

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now.astimezone(tz) if tz else fixed_now.replace(tzinfo=None)

    monkeypatch.setattr(continuous_authorization, "datetime", FixedClock)

    # 1. Crash after pre-send reservation leaves 1 charge counted (8 -> 9, 3 remaining)
    wire_calls: list[str] = []

    def send_crash_on_first(_adapter, request, **_kwargs):
        wire_calls.append(request.url)
        raise RuntimeError("SIMULATED_CRASH_AFTER_RESERVATION")

    monkeypatch.setattr(HTTPAdapter, "send", send_crash_on_first)
    fast_limiter = SecRateLimiter(max_per_second=5.0)
    monkeypatch.setattr(fast_limiter, "acquire", lambda: {
        "limiter_admitted_monotonic": 1.0,
        "limiter_admitted_utc": "2026-12-01T10:05:00+00:00",
        "since_last_admission_monotonic_sec": 0.25,
        "decision": "IMMEDIATE",
        "waited_sec": 0.0,
    })

    w_crash = worker.SmartMoneyIngestionWorker(dsn=disposable_db, containment_gate=Mock())
    assert w_crash.validate_preflight() is True
    assert w_crash.acquire_egress_authority(max_attempts=1) is True
    try:
        # 1 crash + 1 retry + 2 more attempts = 4 total new attempts -> 5th blocked!
        res_crash = w_crash.run_historical_backfill(
            rate_limiter=fast_limiter,
            max_retries_per_accession=1,
            fallback_urls={
                "0001225208-26-008974": ["https://www.sec.gov/Archives/edgar/data/19617/000122520826008974/fallback.xml"],
            },
        )
    finally:
        w_crash.release_egress_authority()

    assert len(wire_calls) == 4
    assert res_crash["attempts_used_prior"] == 8
    assert res_crash["attempts_used_run"] == 4
    assert res_crash["attempts_used_total"] == 12
    assert repo.count_backfill_budget_attempts(JPM_BACKFILL_BUDGET_KEY) == 12

    # 2. Yet another replacement grant after restart: 0 wire calls allowed (12/12 exhausted)
    for k, v in _jpm_backfill_grant(
        ARX_CONTINUOUS_AUTH_ID="e" * 32,
        ARX_CONTINUOUS_AUTH_RELEASE_SHA=new_release,
        ARX_RELEASE_SHA=new_release,
    ).items():
        monkeypatch.setenv(k, v)

    wire_calls_after: list[str] = []
    monkeypatch.setattr(HTTPAdapter, "send", lambda _a, req, **_kw: wire_calls_after.append(req.url))

    w_zero = worker.SmartMoneyIngestionWorker(dsn=disposable_db, containment_gate=Mock())
    assert w_zero.validate_preflight() is True
    assert w_zero.acquire_egress_authority(max_attempts=1) is True
    try:
        res_zero = w_zero.run_historical_backfill(rate_limiter=fast_limiter, max_retries_per_accession=1)
    finally:
        w_zero.release_egress_authority()

    assert wire_calls_after == []
    assert res_zero["attempts_used_prior"] == 12
    assert res_zero["attempts_used_run"] == 0
    assert res_zero["attempts_used_total"] == 12
    assert res_zero["certified_watermark"] == prior_wm
    assert len(res_zero["gaps"]) == 4

    # 3. Concurrent reservation race on a fresh 8-attempt DB: 8 threads race for 4 remaining slots
    _setup_cohort_db(cohort_dsn, monkeypatch)
    for acc in HISTORICAL_BACKFILL_JPM_ACCESSIONS:
        compact = acc.replace("-", "")
        for kind in ("INITIAL", "RETRY"):
            repo.save_backfill_attempt(
                legacy_grant,
                {
                    "provenance": HISTORICAL_BACKFILL_PROVENANCE,
                    "grant_id": legacy_grant,
                    "release_sha": "5298aeccb643ec7637fb8a58335307b214f6d089",
                    "issuer": "JPM",
                    "attempt_kind": kind,
                    "url": f"https://www.sec.gov/Archives/edgar/data/19617/{compact}/doc4.xml",
                },
            )

    def _try_reserve(idx: int) -> str:
        r = PostgresSmartMoneyRepository(dsn=cohort_dsn)
        try:
            r.reserve_backfill_attempt(
                budget_key=JPM_BACKFILL_BUDGET_KEY,
                grant_id=f"race-grant-{idx}",
                max_attempts=12,
                payload={"issuer": "JPM", "provenance": HISTORICAL_BACKFILL_PROVENANCE, "seq": idx},
            )
            return "RESERVED"
        except ContinuousBudgetExceededError:
            return "BLOCKED"

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(_try_reserve, range(8)))

    assert outcomes.count("RESERVED") == 4
    assert outcomes.count("BLOCKED") == 4
    assert repo.count_backfill_budget_attempts(JPM_BACKFILL_BUDGET_KEY) == 12


def test_offline_generalized_manifest_backfill_validation_and_overlap(monkeypatch):
    """Offline test for unknown/mismatched issuers, out-of-scope accessions, and overlapping batches."""
    from analyst_dashboard.smart_money.historical_backfill import (
        build_backfill_budget_key,
        execute_historical_backfill,
        load_verified_manifest_issuer,
    )

    monkeypatch.delenv("RAILWAY_GIT_COMMIT_SHA", raising=False)
    fixed_now = datetime(2026, 12, 1, 10, 5, tzinfo=timezone.utc)

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now.astimezone(tz) if tz else fixed_now.replace(tzinfo=None)

    monkeypatch.setattr(continuous_authorization, "datetime", FixedClock)

    # 1. Unknown issuer rejected
    with pytest.raises(RuntimeError, match="BACKFILL_MANIFEST_ISSUER_MISMATCH"):
        load_verified_manifest_issuer("ZZZZ")

    # 2. Load BRK-B from real manifest
    _, brk_cik, _, brk_targets = load_verified_manifest_issuer("BRK-B")
    assert brk_cik == "0001067983"
    assert len(brk_targets) == 10
    brk_accs = list(brk_targets.keys())
    brk_sha = hashlib.sha256(json.dumps(brk_accs, separators=(",", ":")).encode()).hexdigest()

    # 3. Cross-issuer accession (JPM accession passed under BRK-B) rejected
    bad_accs = [HISTORICAL_BACKFILL_JPM_ACCESSIONS[0]] + brk_accs[1:3]
    bad_sha = hashlib.sha256(json.dumps(bad_accs, separators=(",", ":")).encode()).hexdigest()
    for k, v in _jpm_backfill_grant(
        ARX_BACKFILL_ISSUER_TICKER="BRK-B",
        ARX_BACKFILL_ISSUER_CIK="0001067983",
        ARX_BACKFILL_ACCESSIONS=",".join(bad_accs),
        ARX_BACKFILL_ALLOWLIST_SHA256=bad_sha,
    ).items():
        monkeypatch.setenv(k, v)
    with pytest.raises(RuntimeError, match="BACKFILL_ACCESSION_OUT_OF_SCOPE"):
        execute_historical_backfill(
            ticker="BRK-B",
            dsn="postgresql://unused",
            owner_conn=None,
            storage_adapter=Mock(),
            containment_gate=Mock(),
            repository=Mock(),
            allow_test_mode=True,
        )

    # 4. Mismatched ARX_BACKFILL_ISSUER_CIK rejected
    for k, v in _jpm_backfill_grant(
        ARX_BACKFILL_ISSUER_TICKER="BRK-B",
        ARX_BACKFILL_ISSUER_CIK="0000019617",
        ARX_BACKFILL_ACCESSIONS=",".join(brk_accs),
        ARX_BACKFILL_ALLOWLIST_SHA256=brk_sha,
    ).items():
        monkeypatch.setenv(k, v)
    with pytest.raises(RuntimeError, match="CONTINUOUS_AUTH_ISSUER_MISMATCH"):
        execute_historical_backfill(
            ticker="BRK-B",
            dsn="postgresql://unused",
            owner_conn=None,
            storage_adapter=Mock(),
            containment_gate=Mock(),
            repository=Mock(),
            allow_test_mode=True,
        )

    # 5. Overlapping batch rejected before any SEC send
    from analyst_dashboard.smart_money import historical_backfill as hb_mod

    monkeypatch.setattr(hb_mod, "verify_cohort_backup_destination", lambda *_a, **_kw: None)
    monkeypatch.setattr(hb_mod, "verify_cohort_database", lambda *_a, **_kw: None)
    monkeypatch.setattr(hb_mod, "verify_cohort_restore_prerequisite", lambda *_a, **_kw: None)

    class _DummyConn:
        def __enter__(self):
            return object()

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(hb_mod, "get_connection", lambda **_kw: _DummyConn())

    subset_b = brk_accs[:4]
    subset_b_sha = hashlib.sha256(json.dumps(subset_b, separators=(",", ":")).encode()).hexdigest()
    for k, v in _jpm_backfill_grant(
        ARX_BACKFILL_ISSUER_TICKER="BRK-B",
        ARX_BACKFILL_ISSUER_CIK="0001067983",
        ARX_BACKFILL_ACCESSIONS=",".join(subset_b),
        ARX_BACKFILL_ALLOWLIST_SHA256=subset_b_sha,
    ).items():
        monkeypatch.setenv(k, v)

    class _OverlapRepo:
        def check_backfill_batch_overlap(self, *, budget_key, cik, accessions):
            raise RuntimeError(f"BACKFILL_OVERLAPPING_BATCH_REJECTED: {budget_key}")

    with pytest.raises(RuntimeError, match="BACKFILL_OVERLAPPING_BATCH_REJECTED"):
        execute_historical_backfill(
            ticker="BRK-B",
            dsn="postgresql://unused",
            owner_conn=None,
            storage_adapter=Mock(),
            containment_gate=Mock(),
            repository=_OverlapRepo(),
            allow_test_mode=True,
        )


def test_pg16_generalized_brkb_backfill_headers_denial_overlap_and_jpm_preserved(
    disposable_db, cohort_dsn, cohort_storage, monkeypatch
):
    """PG16 qualification for non-JPM manifest issuer (BRK-B), overlap rejection, 403 stop, and JPM 12/12 preservation."""
    from analyst_dashboard.smart_money.historical_backfill import (
        HISTORICAL_BACKFILL_PROVENANCE,
        JPM_BACKFILL_BUDGET_KEY,
        build_backfill_budget_key,
        load_verified_manifest_issuer,
    )
    from analyst_dashboard.smart_money.storage.postgres_repository import PostgresSmartMoneyRepository

    _setup_cohort_db(cohort_dsn, monkeypatch)
    storage_adapter, _, _, storage_dir = cohort_storage
    _seed_backfill_restore_receipt(storage_adapter, storage_dir, verified_at="2026-12-01T09:55:00Z")
    monkeypatch.setattr(freshness_authority, "get_backup_storage_adapter", lambda: storage_adapter)
    monkeypatch.setenv("ARX_BACKFILL_RESTORE_CUTOFF_UTC", "2026-12-01T10:00:00Z")
    monkeypatch.setattr(worker, "validate_storage_configuration", lambda: None)
    monkeypatch.delenv("RAILWAY_GIT_COMMIT_SHA", raising=False)

    repo = PostgresSmartMoneyRepository(dsn=cohort_dsn)
    # Seed JPM's 12/12 exhausted budget (8 legacy + 4 keyed) and verify it stays 12/12
    legacy_grant = "2f7b990a771a47af80f4d0635fc873bc"
    for acc in HISTORICAL_BACKFILL_JPM_ACCESSIONS:
        compact = acc.replace("-", "")
        for kind in ("INITIAL", "RETRY"):
            repo.save_backfill_attempt(
                legacy_grant,
                {
                    "provenance": HISTORICAL_BACKFILL_PROVENANCE,
                    "grant_id": legacy_grant,
                    "release_sha": "5298aeccb643ec7637fb8a58335307b214f6d089",
                    "issuer": "JPM",
                    "attempt_kind": kind,
                    "url": f"https://www.sec.gov/Archives/edgar/data/19617/{compact}/doc4.xml",
                },
            )
    for idx, acc in enumerate(HISTORICAL_BACKFILL_JPM_ACCESSIONS, start=1):
        compact = acc.replace("-", "")
        repo.reserve_backfill_attempt(
            budget_key=JPM_BACKFILL_BUDGET_KEY,
            grant_id="3bb1292ee4fc4f4f931b888789d67137",
            max_attempts=12,
            payload={
                "provenance": HISTORICAL_BACKFILL_PROVENANCE,
                "issuer": "JPM",
                "seq": idx,
                "url": f"https://www.sec.gov/Archives/edgar/data/19617/{compact}/doc4.xml",
            },
        )
    assert repo.count_backfill_budget_attempts(JPM_BACKFILL_BUDGET_KEY) == 12

    # Now run a 2-filing BRK-B batch: first filing 200 OK, second filing 403 -> stops immediately
    _, brk_cik, _, brk_targets = load_verified_manifest_issuer("BRK-B")
    brk_batch = list(brk_targets.keys())[:3]
    brk_sha = hashlib.sha256(json.dumps(brk_batch, separators=(",", ":")).encode()).hexdigest()
    brk_budget_key = build_backfill_budget_key(brk_cik, brk_batch)

    for k, v in _jpm_backfill_grant(
        ARX_CONTINUOUS_AUTH_ID="f" * 32,
        ARX_BACKFILL_ISSUER_TICKER="BRK-B",
        ARX_BACKFILL_ISSUER_CIK=brk_cik,
        ARX_BACKFILL_ACCESSIONS=",".join(brk_batch),
        ARX_BACKFILL_ALLOWLIST_SHA256=brk_sha,
    ).items():
        monkeypatch.setenv(k, v)

    fixed_now = datetime(2026, 12, 1, 10, 5, tzinfo=timezone.utc)

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now.astimezone(tz) if tz else fixed_now.replace(tzinfo=None)

    monkeypatch.setattr(continuous_authorization, "datetime", FixedClock)

    brk_xml = (
        generate_form4_xml(date="2026-11-19")
        .replace("<issuerCik>0001045810</issuerCik>", f"<issuerCik>{brk_cik}</issuerCik>")
        .replace("<issuerName>NVIDIA CORP</issuerName>", "<issuerName>BERKSHIRE HATHAWAY INC</issuerName>")
        .replace("<issuerTradingSymbol>NVDA</issuerTradingSymbol>", "<issuerTradingSymbol>BRK-B</issuerTradingSymbol>")
    )

    sent_urls: list[str] = []

    def send_brkb(_adapter, request, **_kwargs):
        sent_urls.append(request.url)
        assert request.headers.get("User-Agent") == "ARX Terminal Research (ops@arxterminal.com)"
        resp = requests.Response()
        resp.url = request.url
        resp.request = request
        if brk_batch[0].replace("-", "") in request.url:
            resp.status_code = 200
            resp._content = brk_xml.encode("utf-8")
        else:
            resp.status_code = 403
            resp.headers["X-Request-Id"] = "brkb-403-req"
            resp._content = b"denied"
        return resp

    monkeypatch.setattr(HTTPAdapter, "send", send_brkb)
    fast_limiter = SecRateLimiter(max_per_second=5.0)
    monkeypatch.setattr(fast_limiter, "acquire", lambda: {
        "limiter_admitted_monotonic": 1.0,
        "limiter_admitted_utc": "2026-12-01T10:05:00+00:00",
        "since_last_admission_monotonic_sec": 0.25,
        "decision": "IMMEDIATE",
        "waited_sec": 0.0,
    })

    w = worker.SmartMoneyIngestionWorker(dsn=disposable_db, containment_gate=Mock())
    assert w.validate_preflight() is True
    assert w.acquire_egress_authority(max_attempts=1) is True
    try:
        res = w.run_historical_backfill(ticker="BRK-B", rate_limiter=fast_limiter, max_retries_per_accession=1)
    finally:
        w.release_egress_authority()

    assert len(sent_urls) == 2
    assert res["ticker"] == "BRK-B"
    assert res["cik"] == brk_cik
    assert res["backfill_budget_key"] == brk_budget_key
    assert res["ingested_accessions"] == [brk_batch[0]]
    assert res["attempts_used_prior"] == 0
    assert res["attempts_used_run"] == 2
    assert [g["gap_type"] for g in res["gaps"]] == [
        "HISTORICAL_BACKFILL_FETCH_FAILED",
        "HISTORICAL_BACKFILL_UNATTEMPTED_AFTER_ACCESS_DENIAL",
    ]
    assert repo.count_backfill_budget_attempts(JPM_BACKFILL_BUDGET_KEY) == 12
    assert repo.count_backfill_budget_attempts(brk_budget_key) == 2

    # Overlapping BRK-B batch sharing brk_batch[1] must be rejected before any send
    overlap_batch = brk_batch[1:3] + [list(brk_targets.keys())[3]]
    overlap_sha = hashlib.sha256(json.dumps(overlap_batch, separators=(",", ":")).encode()).hexdigest()
    for k, v in _jpm_backfill_grant(
        ARX_CONTINUOUS_AUTH_ID="a" * 32,
        ARX_BACKFILL_ISSUER_TICKER="BRK-B",
        ARX_BACKFILL_ISSUER_CIK=brk_cik,
        ARX_BACKFILL_ACCESSIONS=",".join(overlap_batch),
        ARX_BACKFILL_ALLOWLIST_SHA256=overlap_sha,
    ).items():
        monkeypatch.setenv(k, v)

    w2 = worker.SmartMoneyIngestionWorker(dsn=disposable_db, containment_gate=Mock())
    assert w2.acquire_egress_authority(max_attempts=1) is True
    try:
        with pytest.raises(RuntimeError, match="BACKFILL_OVERLAPPING_BATCH_REJECTED"):
            w2.run_historical_backfill(ticker="BRK-B", rate_limiter=fast_limiter, max_retries_per_accession=0)
    finally:
        w2.release_egress_authority()




