"""Boundary, redirect-isolation, and PG16 restart/concurrency tests for BRK-B verification."""
from __future__ import annotations

import hashlib
import shutil
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import psycopg2
import pytest
import requests

from analyst_dashboard.smart_money.brkb_doc_verify import (
    BRKB_DOC_VERIFY_BUDGET_KEY,
    run_brkb_doc_verification,
)
from analyst_dashboard.smart_money.continuous_authorization import (
    BRKB_DOC_VERIFY_ALLOWLIST_SHA256,
    BRKB_DOC_VERIFY_CIK,
    BRKB_DOC_VERIFY_MAX_ATTEMPTS,
    BRKB_DOC_VERIFY_TARGETS,
    BRKB_DOC_VERIFY_TICKER,
    SCOPE_BRKB_DOC_VERIFY,
    require_continuous_authorization,
)
from analyst_dashboard.smart_money.continuous_pipeline import ContinuousBudgetExceededError
from analyst_dashboard.smart_money.storage.postgres_repository import PostgresSmartMoneyRepository
from analyst_dashboard.smart_money.storage.postgres_schema import initialize_postgres_schema


class _InMemoryDocVerifyRepo:
    """In-memory repository simulating persisted sm_audit_events across restarts."""

    def __init__(self, initial_attempts: int = 0) -> None:
        self.attempts: List[Dict[str, Any]] = [
            {"doc_verify_budget_key": BRKB_DOC_VERIFY_BUDGET_KEY, "seq": i + 1}
            for i in range(initial_attempts)
        ]

    def count_doc_verify_attempts(self, budget_key: str) -> int:
        return sum(1 for a in self.attempts if a["doc_verify_budget_key"] == budget_key)

    def reserve_doc_verify_attempt(
        self,
        *,
        budget_key: str,
        grant_id: str,
        max_attempts: int,
        payload: Dict[str, Any],
    ) -> int:
        effective_max = min(int(max_attempts), BRKB_DOC_VERIFY_MAX_ATTEMPTS)
        used = self.count_doc_verify_attempts(budget_key)
        if used >= effective_max:
            raise ContinuousBudgetExceededError(
                f"PILOT_BUDGET_EXCEEDED: DOC_VERIFY_BUDGET_EXHAUSTED: {used}/{effective_max}"
            )
        self.attempts.append({**payload, "doc_verify_budget_key": budget_key, "grant_id": grant_id})
        return used + 1


class _NoopRateLimiter:
    max_per_second = 5.0

    def acquire(self) -> None:
        return None

    def wait_if_needed(self) -> None:
        return None


def _sample_xml(issuer_cik: str = "0000908937", symbol: str = "SIRI", owner_cik: str = "0001067983") -> str:
    return (
        "<ownershipDocument>"
        f"<issuer><issuerCik>{issuer_cik}</issuerCik>"
        "<issuerName>THIRD PARTY INC</issuerName>"
        f"<issuerTradingSymbol>{symbol}</issuerTradingSymbol></issuer>"
        "<reportingOwner><reportingOwnerId>"
        f"<rptOwnerCik>{owner_cik}</rptOwnerCik>"
        "<rptOwnerName>BERKSHIRE HATHAWAY INC</rptOwnerName>"
        "</reportingOwnerId></reportingOwner>"
        "</ownershipDocument>"
    )


def _set_valid_env(monkeypatch: pytest.MonkeyPatch, window_minutes: int = 15, offset_minutes: int = 0) -> None:
    now = datetime.now(timezone.utc) + timedelta(minutes=offset_minutes)
    issued = now - timedelta(minutes=1)
    expires = issued + timedelta(minutes=window_minutes)
    sha = "a" * 40
    monkeypatch.setenv("ARX_CONTINUOUS_INGESTION_AUTHORIZED", "true")
    monkeypatch.setenv("ARX_SEC_EGRESS_ROLE", "OWNER")
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_SCOPE", SCOPE_BRKB_DOC_VERIFY)
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_UNIVERSE_ID", "UB-US-EQUITIES-20261025-001")
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_ID", uuid.uuid4().hex)
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_RELEASE_SHA", sha)
    monkeypatch.setenv("ARX_RELEASE_SHA", sha)
    monkeypatch.setenv("ARX_DOC_VERIFY_ALLOWLIST_SHA256", BRKB_DOC_VERIFY_ALLOWLIST_SHA256)
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_ISSUED_AT", issued.strftime("%Y-%m-%dT%H:%M:%SZ"))
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_EXPIRES_AT", expires.strftime("%Y-%m-%dT%H:%M:%SZ"))
    monkeypatch.setenv("SEC_USER_AGENT", "ARXResearch ops@arxterminal.dev")


@pytest.fixture(scope="module")
def pg16_dsn():
    """Spin up an isolated PostgreSQL 16 instance via pgserver for concurrency/restart tests."""
    pgserver = pytest.importorskip("pgserver")
    pgdata = tempfile.mkdtemp(prefix="arx_brkb_verify_pg16_")
    server = pgserver.get_server(pgdata)
    uri = server.get_uri()
    with psycopg2.connect(uri) as conn:
        initialize_postgres_schema(conn)
        conn.commit()
    yield uri
    try:
        server.cleanup()
    except Exception:
        pass
    shutil.rmtree(pgdata, ignore_errors=True)


def test_auth_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    issuers = [{"ticker": BRKB_DOC_VERIFY_TICKER, "cik": BRKB_DOC_VERIFY_CIK}]

    _set_valid_env(monkeypatch, window_minutes=15)
    require_continuous_authorization(issuers=issuers)

    # Window > 15m rejected
    _set_valid_env(monkeypatch, window_minutes=16)
    with pytest.raises(RuntimeError, match="DOC_VERIFY_WINDOW_EXCEEDED"):
        require_continuous_authorization(issuers=issuers)

    # Tampered allowlist rejected
    _set_valid_env(monkeypatch, window_minutes=15)
    monkeypatch.setenv("ARX_DOC_VERIFY_ALLOWLIST_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="DOC_VERIFY_ALLOWLIST_MISMATCH"):
        require_continuous_authorization(issuers=issuers)

    # Expired grant rejected
    _set_valid_env(monkeypatch, window_minutes=15, offset_minutes=-20)
    with pytest.raises(RuntimeError, match="CONTINUOUS_AUTH_EXPIRED"):
        require_continuous_authorization(issuers=issuers)

    # Non-OWNER role rejected
    _set_valid_env(monkeypatch, window_minutes=15)
    monkeypatch.setenv("ARX_SEC_EGRESS_ROLE", "DISABLED")
    with pytest.raises(RuntimeError, match="CONTINUOUS_AUTH_OWNER_REQUIRED"):
        require_continuous_authorization(issuers=issuers)


def test_clean_four_requests_captures_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_valid_env(monkeypatch)
    repo = _InMemoryDocVerifyRepo()
    sent_urls: List[str] = []

    def fake_send(self, request, **kwargs):
        sent_urls.append(request.url)
        resp = requests.Response()
        resp.status_code = 200
        resp.url = request.url
        resp._content = _sample_xml().encode("utf-8")
        return resp

    monkeypatch.setattr(requests.Session, "send", fake_send)

    report = run_brkb_doc_verification(
        repository=repo,
        rate_limiter=_NoopRateLimiter(),
        allow_test_mode=True,
    )

    assert len(sent_urls) == 4
    assert sent_urls == list(BRKB_DOC_VERIFY_TARGETS.values())
    assert report["attempts_used_total"] == 4
    assert report["verified_count"] == 4
    assert report["unverified_count"] == 0
    expected_sha = hashlib.sha256(_sample_xml().encode("utf-8")).hexdigest()
    for row in report["results"]:
        assert row["verified"] is True
        assert row["fetch_outcome"] == "FETCHED_AND_INSPECTED"
        assert row["issuer_cik"] == "0000908937"
        assert row["issuer_symbol"] == "SIRI"
        assert row["reporting_owner_ciks"] == ["0001067983"]
        assert row["xml_sha256"] == expected_sha
        assert row["third_party_issuer"] is True


def test_redirect_outside_approved_urls_is_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_valid_env(monkeypatch)
    repo = _InMemoryDocVerifyRepo()
    sent_urls: List[str] = []
    redirect_target = "https://www.sec.gov/Archives/edgar/data/1067983/redirected.xml"

    def fake_send(self, request, **kwargs):
        sent_urls.append(request.url)
        resp = requests.Response()
        resp.request = request
        if len(sent_urls) == 1:
            resp.status_code = 302
            resp.url = request.url
            resp.headers["Location"] = redirect_target
            resp._content = b""
            return resp
        resp.status_code = 200
        resp.url = request.url
        resp._content = _sample_xml().encode("utf-8")
        return resp

    monkeypatch.setattr(requests.Session, "send", fake_send)

    report = run_brkb_doc_verification(
        repository=repo,
        rate_limiter=_NoopRateLimiter(),
        allow_test_mode=True,
    )

    assert redirect_target not in sent_urls
    assert set(sent_urls) == set(BRKB_DOC_VERIFY_TARGETS.values())
    assert report["attempts_used_total"] == 4
    assert report["results"][0]["verified"] is False
    assert report["results"][0]["fetch_outcome"] == "REDIRECT_BLOCKED_302"
    assert report["verified_count"] == 3
    assert report["unverified_count"] == 1


def test_restart_cannot_reset_four_request_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_valid_env(monkeypatch)
    repo = _InMemoryDocVerifyRepo(initial_attempts=2)
    sent_urls: List[str] = []

    def fake_send(self, request, **kwargs):
        sent_urls.append(request.url)
        resp = requests.Response()
        resp.status_code = 200
        resp.url = request.url
        resp._content = _sample_xml().encode("utf-8")
        return resp

    monkeypatch.setattr(requests.Session, "send", fake_send)

    report = run_brkb_doc_verification(
        repository=repo,
        rate_limiter=_NoopRateLimiter(),
        allow_test_mode=True,
    )

    assert len(sent_urls) == 2
    assert report["attempts_used_prior"] == 2
    assert report["attempts_used_run"] == 2
    assert report["attempts_used_total"] == 4
    assert report["verified_count"] == 2
    assert report["unverified_count"] == 2
    assert report["results"][2]["fetch_outcome"] == "UNVERIFIED_BUDGET_CAP_REACHED"
    assert report["results"][3]["fetch_outcome"] == "UNVERIFIED_BUDGET_CAP_REACHED"


def test_pg16_restart_concurrency_and_write_isolation(pg16_dsn: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_valid_env(monkeypatch)
    sent_urls: List[str] = []

    def fake_send(self, request, **kwargs):
        sent_urls.append(request.url)
        resp = requests.Response()
        resp.status_code = 200
        resp.url = request.url
        resp._content = _sample_xml().encode("utf-8")
        return resp

    monkeypatch.setattr(requests.Session, "send", fake_send)

    # Phase 1: Initial run verifies first 2 accessions (2/4 attempts persisted in PG16)
    first_two = list(BRKB_DOC_VERIFY_TARGETS.keys())[:2]
    report1 = run_brkb_doc_verification(
        repository=PostgresSmartMoneyRepository(dsn=pg16_dsn),
        accessions=first_two,
        rate_limiter=_NoopRateLimiter(),
        allow_test_mode=True,
    )
    assert report1["attempts_used_total"] == 2
    assert report1["verified_count"] == 2

    # Phase 2: Simulated restart + 4 concurrent threads racing against the 4-request cap
    def _worker(_idx: int) -> Dict[str, Any]:
        return run_brkb_doc_verification(
            repository=PostgresSmartMoneyRepository(dsn=pg16_dsn),
            rate_limiter=_NoopRateLimiter(),
            allow_test_mode=True,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        concurrent_reports = list(pool.map(_worker, range(4)))

    assert len(sent_urls) == 4
    assert sum(r["attempts_used_run"] for r in concurrent_reports) == 2

    # Verify PG16 state: only 4 SEC_DOC_VERIFICATION_ATTEMPT audit rows, 0 writes to data/gap/ledger tables
    with psycopg2.connect(pg16_dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT event_type, COUNT(*) FROM sm_audit_events GROUP BY event_type ORDER BY event_type"
        )
        assert cur.fetchall() == [("SEC_DOC_VERIFICATION_ATTEMPT", 4)]
        for tbl in (
            "form4_raw_filings",
            "form4_parsed_transactions",
            "sm_source_availability_ledger",
            "sm_source_gaps",
            "sm_reconciliation_receipts",
            "scanner_snapshots",
        ):
            cur.execute(f"SELECT COUNT(*) FROM {tbl}")
            assert cur.fetchone()[0] == 0, f"Unexpected write to {tbl}"


def test_pg16_expired_grant_cannot_send(pg16_dsn: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_valid_env(monkeypatch, window_minutes=15, offset_minutes=-20)
    sent_urls: List[str] = []

    def fake_send(self, request, **kwargs):
        sent_urls.append(request.url)
        raise AssertionError("Expired grant must never reach HTTP send")

    monkeypatch.setattr(requests.Session, "send", fake_send)

    with pytest.raises(RuntimeError, match="CONTINUOUS_AUTH_EXPIRED"):
        run_brkb_doc_verification(
            repository=PostgresSmartMoneyRepository(dsn=pg16_dsn),
            rate_limiter=_NoopRateLimiter(),
            allow_test_mode=True,
        )
    assert len(sent_urls) == 0
