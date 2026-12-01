"""Offline + disposable PostgreSQL 16 rehearsal tests for HISTORICAL_BACKFILL (Issue #165)."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import psycopg2
import pytest
import requests

from analyst_dashboard.data.sec_edgar_fetcher import SecRateLimiter
from analyst_dashboard.smart_money import continuous_pipeline
from analyst_dashboard.smart_money.continuous_authorization import (
    COHORT_CIKS,
    HISTORICAL_BACKFILL_MAX_ATTEMPTS,
    SCOPE_HISTORICAL_BACKFILL,
    parse_backfill_allowlist,
    require_continuous_authorization,
)
from analyst_dashboard.smart_money.continuous_pipeline import SmartMoneyContinuousPipeline
from analyst_dashboard.smart_money.storage.backup.restore_verifier import _persist_restore_receipt
from analyst_dashboard.smart_money.storage.backup.storage_adapter import (
    LocalOffVolumeStorageAdapter,
    compute_sha256,
)
from analyst_dashboard.smart_money.storage.config import (
    COHORT_PILOT_BACKUP_PREFIX,
    COHORT_PILOT_DATABASE,
)
from analyst_dashboard.smart_money.storage.postgres_schema import initialize_postgres_schema

JPM_ACCESSIONS = [
    "0001225208-26-008974",
    "0001225208-26-008051",
    "0001225208-26-008050",
    "0001225208-26-007727",
]
JPM_ALLOWLIST_SHA256 = hashlib.sha256(
    json.dumps(JPM_ACCESSIONS, separators=(",", ":")).encode("utf-8")
).hexdigest()
JPM_ISSUERS = [{"ticker": "JPM", "cik": COHORT_CIKS["JPM"], "company_name": "JPMorgan Chase & Co."}]


def _form4_xml(accession: str, shares: int = 1000) -> bytes:
    return f"""<?xml version="1.0"?>
<ownershipDocument>
  <documentType>4</documentType>
  <periodOfReport>2026-10-01</periodOfReport>
  <issuer>
    <issuerCik>0000019617</issuerCik>
    <issuerName>JPMORGAN CHASE &amp; CO</issuerName>
    <issuerTradingSymbol>JPM</issuerTradingSymbol>
  </issuer>
  <reportingOwner>
    <reportingOwnerId><rptOwnerName>Jamie Dimon</rptOwnerName></reportingOwnerId>
    <reportingOwnerRelationship>
      <isDirector>1</isDirector><isOfficer>1</isOfficer><officerTitle>CEO</officerTitle>
    </reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <securityTitle><value>Common Stock</value></securityTitle>
      <transactionDate><value>2026-10-01</value></transactionDate>
      <transactionCoding><transactionFormType>4</transactionFormType><transactionCode>P</transactionCode></transactionCoding>
      <transactionAmounts>
        <transactionShares><value>{shares}</value></transactionShares>
        <transactionPricePerShare><value>220.00</value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode>
      </transactionAmounts>
    </nonDerivativeTransaction>
  </nonDerivativeTable>
</ownershipDocument>""".encode("utf-8")


def _submissions_payload(include_extra: bool = True) -> bytes:
    rows = [
        ("4", "0001225208-26-008974", "2026-11-13", "2026-11-13T21:32:30.000Z", "doc4.xml"),
        ("4", "0001225208-26-008051", "2026-10-01", "2026-10-01T20:16:17.000Z", "doc4.xml"),
        ("4", "0001225208-26-008050", "2026-10-01", "2026-10-01T20:16:15.000Z", "doc4.xml"),
        ("4", "0001225208-26-007727", "2026-09-10", "2026-09-10T20:27:42.000Z", "doc4.xml"),
    ]
    if include_extra:
        rows.append(("4", "0001225208-26-009999", "2026-11-25", "2026-11-25T20:00:00.000Z", "doc4.xml"))
    return json.dumps({
        "cik": "0000019617",
        "filings": {
            "recent": {
                "form": [r[0] for r in rows],
                "accessionNumber": [r[1] for r in rows],
                "filingDate": [r[2] for r in rows],
                "acceptanceDateTime": [r[3] for r in rows],
                "primaryDocument": [r[4] for r in rows],
            }
        },
    }).encode("utf-8")


def _http_response(url: str, body: bytes, status: int = 200, location: str | None = None) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status
    resp.url = url
    resp.request = requests.Request("GET", url).prepare()
    resp._content = body
    if location:
        resp.headers["Location"] = location
    return resp


def test_jpm_allowlist_matches_gap_manifest_and_enforces_15_min_window():
    manifest_path = Path(__file__).resolve().parents[1] / "docs" / "reports" / "SEC_COHORT_GAP_MANIFEST_2026_12_01.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    jpm_missing = [x["accession_number"] for x in manifest["issuers"]["JPM"]["missing_accessions"]]
    assert jpm_missing == JPM_ACCESSIONS

    base_env = {
        "ARX_CONTINUOUS_INGESTION_AUTHORIZED": "true",
        "ARX_SEC_EGRESS_ROLE": "OWNER",
        "ARX_CONTINUOUS_AUTH_SCOPE": SCOPE_HISTORICAL_BACKFILL,
        "ARX_CONTINUOUS_AUTH_UNIVERSE_ID": "UB-US-EQUITIES-20261025-001",
        "ARX_CONTINUOUS_AUTH_ID": "b" * 32,
        "ARX_CONTINUOUS_AUTH_RELEASE_SHA": "a" * 40,
        "ARX_RELEASE_SHA": "a" * 40,
        "ARX_CONTINUOUS_AUTH_ISSUED_AT": "2026-12-01T12:00:00Z",
        "ARX_CONTINUOUS_AUTH_EXPIRES_AT": "2026-12-01T12:15:00Z",
        "ARX_BACKFILL_ACCESSIONS": ",".join(JPM_ACCESSIONS),
        "ARX_BACKFILL_ALLOWLIST_SHA256": JPM_ALLOWLIST_SHA256,
    }
    now = datetime(2026, 12, 1, 12, 5, tzinfo=timezone.utc)
    require_continuous_authorization(env=base_env, issuers=JPM_ISSUERS, now=now)
    assert parse_backfill_allowlist(base_env) == tuple(JPM_ACCESSIONS)

    with pytest.raises(RuntimeError, match="BACKFILL_WINDOW_EXCEEDED"):
        require_continuous_authorization(
            env={**base_env, "ARX_CONTINUOUS_AUTH_EXPIRES_AT": "2026-12-01T12:16:00Z"},
            issuers=JPM_ISSUERS,
            now=now,
        )

    with pytest.raises(RuntimeError, match="BACKFILL_ALLOWLIST_TAMPERED"):
        require_continuous_authorization(
            env={**base_env, "ARX_BACKFILL_ACCESSIONS": ",".join(JPM_ACCESSIONS[:3] + ["0001225208-26-009999"])},
            issuers=JPM_ISSUERS,
            now=now,
        )


@pytest.fixture(scope="module")
def backfill_pg_server(tmp_path_factory):
    pgserver = pytest.importorskip("pgserver")
    tmp_dir = tmp_path_factory.mktemp("pg_jpm_backfill")
    try:
        server = pgserver.get_server(tmp_dir)
    except Exception as exc:
        if os.environ.get("ARX_REQUIRE_LOCAL_POSTGRES_TESTS", "").strip().lower() in ("1", "true", "yes"):
            raise
        pytest.skip(f"Disposable PostgreSQL unavailable locally: {exc}")
    base_uri = server.get_uri()
    conn = psycopg2.connect(base_uri)
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(f'CREATE DATABASE "{COHORT_PILOT_DATABASE}"')
    conn.close()
    try:
        yield base_uri
    finally:
        server.cleanup()


def _make_cohort_storage(tmp_path: Path, verified_at: str = "2026-12-01T11:55:00Z"):
    src_dir = tmp_path / "src"
    storage_dir = tmp_path / "r2"
    src_dir.mkdir(parents=True, exist_ok=True)
    storage_dir.mkdir(parents=True, exist_ok=True)
    adapter = LocalOffVolumeStorageAdapter(str(storage_dir))
    adapter.provider_name = "cloudflare_r2"
    adapter.prefix = COHORT_PILOT_BACKUP_PREFIX
    backup_id = "sm-backup-20261201T115000Z-jpm"
    dump_file = src_dir / f"smart_money_{backup_id}.dump"
    dump_file.write_bytes(b"PGDMP_JPM_BACKFILL")
    dump_sha = compute_sha256(str(dump_file))
    adapter.upload_file(str(dump_file), f"smart_money_{backup_id}.dump")
    manifest_file = src_dir / f"manifest_{backup_id}.json"
    manifest_file.write_text(json.dumps({
        "backup_id": backup_id,
        "dump_filename": f"smart_money_{backup_id}.dump",
        "artifact_sha256": dump_sha,
        "completed_at": "2026-12-01T11:50:00Z",
        "upload_verified": True,
    }), encoding="utf-8")
    adapter.upload_file(str(manifest_file), f"manifest_{backup_id}.json")
    _persist_restore_receipt(adapter, backup_id, {
        "backup_id": backup_id,
        "dump_sha256": dump_sha,
        "status": "VERIFIED_RECOVERABLE",
        "outcome": "VERIFIED_RECOVERABLE",
        "cleanup_status": "DROPPED_CLEANLY",
        "verified_at": verified_at,
    })
    return adapter


def _setup_backfill_env(monkeypatch, cohort_dsn: str, owner_dsn: str):
    monkeypatch.setenv("ARX_ENVIRONMENT", "staging")
    monkeypatch.setenv("ARX_SEC_EGRESS_ROLE", "OWNER")
    monkeypatch.setenv("ARX_SEC_USER_AGENT", "ARX-Backfill-Test contact@arx.example")
    monkeypatch.setenv("ARX_CONTINUOUS_INGESTION_AUTHORIZED", "true")
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_SCOPE", SCOPE_HISTORICAL_BACKFILL)
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_UNIVERSE_ID", "UB-US-EQUITIES-20261025-001")
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_ID", "b" * 32)
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_RELEASE_SHA", "a" * 40)
    monkeypatch.setenv("ARX_RELEASE_SHA", "a" * 40)
    monkeypatch.delenv("RAILWAY_GIT_COMMIT_SHA", raising=False)
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_ISSUED_AT", "2026-12-01T12:00:00Z")
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_EXPIRES_AT", "2026-12-01T12:15:00Z")
    monkeypatch.setenv("ARX_BACKFILL_ISSUER_TICKER", "JPM")
    monkeypatch.setenv("ARX_BACKFILL_ACCESSIONS", ",".join(JPM_ACCESSIONS))
    monkeypatch.setenv("ARX_BACKFILL_ALLOWLIST_SHA256", JPM_ALLOWLIST_SHA256)
    monkeypatch.setenv("ARX_SMART_MONEY_INGESTION_ONLY", "true")
    monkeypatch.setenv("SMART_MONEY_DATABASE_URL", owner_dsn)
    monkeypatch.setenv("SMART_MONEY_COHORT_PILOT_DATABASE_URL", cohort_dsn)
    monkeypatch.setenv("ARX_BACKUP_STORAGE_PROVIDER", "cloudflare_r2")
    monkeypatch.setenv("ARX_BACKUP_BUCKET_NAME", "arx-smart-money-backups")
    monkeypatch.setenv("ARX_BACKUP_PREFIX", COHORT_PILOT_BACKUP_PREFIX)


def test_historical_backfill_postgres_rehearsal_allowlist_dedup_budget_and_gap_watermark(
    backfill_pg_server, monkeypatch, tmp_path
):
    owner_dsn = backfill_pg_server
    cohort_dsn = backfill_pg_server.replace("/postgres?", f"/{COHORT_PILOT_DATABASE}?")
    for dsn in (owner_dsn, cohort_dsn):
        c = psycopg2.connect(dsn)
        c.autocommit = True
        with c.cursor() as cur:
            cur.execute("DROP SCHEMA IF EXISTS public CASCADE; CREATE SCHEMA public")
        initialize_postgres_schema(c)
        c.close()

    _setup_backfill_env(monkeypatch, cohort_dsn, owner_dsn)
    adapter = _make_cohort_storage(tmp_path)

    owner_conn = psycopg2.connect(owner_dsn)
    owner_conn.autocommit = True

    calls = []
    mono = [500.0]
    wall = [1796126700.0]
    monkeypatch.setattr("analyst_dashboard.data.sec_edgar_fetcher.time.monotonic", lambda: mono[0])
    monkeypatch.setattr("analyst_dashboard.data.sec_edgar_fetcher.time.time", lambda: wall[0])
    monkeypatch.setattr("analyst_dashboard.data.sec_edgar_fetcher.time.sleep", lambda s: (mono.__setitem__(0, mono[0] + s), wall.__setitem__(0, wall[0] + s)))

    def fake_send(self_sess, request, **kwargs):
        calls.append(request.url)
        if "CIK0000019617.json" in request.url:
            return _http_response(request.url, _submissions_payload(include_extra=True))
        if "000122520826008974" in request.url:
            if "redirected=1" not in request.url:
                return _http_response(
                    request.url,
                    b"",
                    status=302,
                    location=f"{request.url}?redirected=1",
                )
            return _http_response(request.url, _form4_xml("0001225208-26-008974"))
        if "000122520826008051" in request.url:
            return _http_response(request.url, _form4_xml("0001225208-26-008051"))
        if "000122520826008050" in request.url:
            # Corrupt XML -> parse failure must leave explicit gap and hold watermark
            return _http_response(request.url, b"<not-valid-xml")
        if "000122520826007727" in request.url:
            return _http_response(request.url, b"", status=503)
        raise AssertionError(f"Unexpected non-allowlisted URL: {request.url}")

    from requests.adapters import HTTPAdapter
    monkeypatch.setattr(HTTPAdapter, "send", fake_send)
    monkeypatch.setattr(
        "analyst_dashboard.smart_money.continuous_pipeline.datetime",
        MagicMock(wraps=datetime, now=lambda tz=None: datetime(2026, 12, 1, 12, 5, tzinfo=timezone.utc)),
    )
    monkeypatch.setattr("analyst_dashboard.smart_money.continuous_pipeline.time.monotonic", lambda: mono[0])
    monkeypatch.setattr("analyst_dashboard.smart_money.continuous_pipeline.time.time", lambda: wall[0])
    monkeypatch.setattr("analyst_dashboard.smart_money.continuous_pipeline.time.sleep", lambda s: (mono.__setitem__(0, mono[0] + s), wall.__setitem__(0, wall[0] + s)))

    pipeline = SmartMoneyContinuousPipeline(
        dsn=cohort_dsn,
        issuers=JPM_ISSUERS,
        storage_adapter=adapter,
        rate_limiter=SecRateLimiter(max_per_second=5.0),
        preacquired_lock_conn=owner_conn,
        ingestion_only=True,
    )
    assert pipeline.outbound_session.max_total_requests == HISTORICAL_BACKFILL_MAX_ATTEMPTS == 12
    assert pipeline.rate_limiter.max_per_second == 5.0

    # 1. Run with 2 successes, 1 parse failure, 1 HTTP 503 -> PARTIAL, gaps persisted, watermark held
    res1 = pipeline.run_cycle(trigger_type="HISTORICAL_BACKFILL")
    assert res1["status"] == "PARTIAL" or res1["status"] == "INGESTION_ONLY_COMPLETED"

    cc = psycopg2.connect(cohort_dsn)
    with cc.cursor() as cur:
        cur.execute("SELECT accession_number FROM form4_raw_filings ORDER BY accession_number")
        ingested_1 = [r[0] for r in cur.fetchall()]
        cur.execute("SELECT accession_number, gap_type FROM sm_source_gaps ORDER BY accession_number")
        gaps_1 = cur.fetchall()
        cur.execute("SELECT coverage_status, interval_start, certified_watermark, missing_count FROM sm_reconciliation_receipts ORDER BY created_at DESC LIMIT 1")
        rec_1 = cur.fetchone()
        cur.execute("SELECT count(*) FROM sm_audit_events WHERE event_type = 'TRIAL_CYCLE_EVENT'")
        trial_events = cur.fetchone()[0]
    cc.close()

    assert ingested_1 == ["0001225208-26-008051", "0001225208-26-008974"]
    assert "0001225208-26-009999" not in "".join(calls)
    assert len(gaps_1) == 2
    assert rec_1[0] == "PARTIAL"
    assert rec_1[2] == rec_1[1]  # certified_watermark did NOT advance past interval_start
    assert rec_1[3] == 2
    assert trial_events == 0  # Recurring pilot quota untouched

    # 2. Restart deduplication: fix remaining 2 accessions; must only fetch the missing 2 (never re-fetch first 2)
    calls.clear()

    def fake_send_retry(self_sess, request, **kwargs):
        calls.append(request.url)
        if "CIK0000019617.json" in request.url:
            return _http_response(request.url, _submissions_payload(include_extra=True))
        if "000122520826008050" in request.url:
            return _http_response(request.url, _form4_xml("0001225208-26-008050"))
        if "000122520826007727" in request.url:
            return _http_response(request.url, _form4_xml("0001225208-26-007727"))
        raise AssertionError(f"Should not re-fetch already-ingested accession: {request.url}")

    monkeypatch.setattr(HTTPAdapter, "send", fake_send_retry)
    pipeline.run_cycle(trigger_type="HISTORICAL_BACKFILL")

    cc = psycopg2.connect(cohort_dsn)
    with cc.cursor() as cur:
        cur.execute("SELECT accession_number FROM form4_raw_filings ORDER BY accession_number")
        ingested_2 = [r[0] for r in cur.fetchall()]
    cc.close()
    assert ingested_2 == sorted(JPM_ACCESSIONS)
    assert len(calls) == 3  # 1 submissions + 2 remaining docs
    owner_conn.close()
