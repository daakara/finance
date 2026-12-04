"""Tests and disposable PG16 rehearsal for the 2-CIK expansion catalog discovery scope."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import psycopg2
import pytest
import requests

from analyst_dashboard.smart_money.continuous_authorization import (
    EXPANSION_DISCOVERY_ALLOWLIST_SHA256,
    EXPANSION_DISCOVERY_UNIVERSE_ID,
    SCOPE_EXPANSION_CATALOG_DISCOVERY,
    require_continuous_authorization,
)
from analyst_dashboard.smart_money.expansion_catalog_discovery import (
    EXPANSION_DISCOVERY_BUDGET_KEY,
    run_expansion_catalog_discovery,
)
from analyst_dashboard.smart_money.storage.postgres_repository import PostgresSmartMoneyRepository


def _valid_env(sha: str = "a" * 40, per_cik: str = "4", total: str = "8") -> Dict[str, str]:
    now = datetime.now(timezone.utc)
    return {
        "ARX_CONTINUOUS_INGESTION_AUTHORIZED": "true",
        "ARX_SEC_EGRESS_ROLE": "OWNER",
        "ARX_CONTINUOUS_AUTH_SCOPE": SCOPE_EXPANSION_CATALOG_DISCOVERY,
        "ARX_CONTINUOUS_AUTH_UNIVERSE_ID": EXPANSION_DISCOVERY_UNIVERSE_ID,
        "ARX_CONTINUOUS_AUTH_ID": "0123456789abcdef0123456789abcdef",
        "ARX_CONTINUOUS_AUTH_RELEASE_SHA": sha,
        "ARX_RELEASE_SHA": sha,
        "ARX_DISCOVERY_ALLOWLIST_SHA256": EXPANSION_DISCOVERY_ALLOWLIST_SHA256,
        "ARX_DISCOVERY_MAX_PER_CIK": per_cik,
        "ARX_DISCOVERY_MAX_TOTAL": total,
        "ARX_CONTINUOUS_AUTH_ISSUED_AT": (now - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ARX_CONTINUOUS_AUTH_EXPIRES_AT": (now + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "SEC_USER_AGENT": "ARX-Terminal Test (ops@arxterminal.com)",
    }


class _InMemoryRepo:
    """In-memory repository stub matching PostgresSmartMoneyRepository budget contract."""

    def __init__(self) -> None:
        self.attempts: List[Dict[str, Any]] = []
        self.summaries: List[Dict[str, Any]] = []

    def count_catalog_discovery_attempts(self, budget_key: str) -> int:
        return sum(1 for a in self.attempts if a.get("discovery_budget_key") == budget_key)

    def reserve_catalog_discovery_attempt(
        self,
        *,
        budget_key: str,
        grant_id: str,
        max_attempts: int,
        payload: Dict[str, Any],
    ) -> int:
        from analyst_dashboard.smart_money.continuous_pipeline import ContinuousBudgetExceededError

        used = self.count_catalog_discovery_attempts(budget_key)
        if used >= max_attempts:
            raise ContinuousBudgetExceededError(
                f"PILOT_BUDGET_EXCEEDED: CATALOG_DISCOVERY_BUDGET_EXHAUSTED: {used}/{max_attempts}"
            )
        self.attempts.append({**payload, "discovery_budget_key": budget_key, "grant_id": grant_id})
        return used + 1

    def record_audit_event(self, *, event_type: str, subject_id: str, payload: Dict[str, Any]) -> str:
        self.summaries.append({"event_type": event_type, "subject_id": subject_id, "payload": payload})
        return "00000000-0000-0000-0000-000000000001"


def _make_response(status: int, payload: Dict[str, Any] | None = None, headers: Dict[str, str] | None = None) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status
    if headers:
        resp.headers.update(headers)
    resp._content = json.dumps(payload or {}).encode("utf-8")
    return resp


def test_authorization_rejects_wrong_universe_and_wrong_ciks() -> None:
    issuers = [{"ticker": "FOX", "cik": "0001754301"}, {"ticker": "NWS", "cik": "0001564708"}]
    env = _valid_env()
    require_continuous_authorization(env=env, issuers=issuers)

    bad_universe = {**env, "ARX_CONTINUOUS_AUTH_UNIVERSE_ID": "UB-US-EQUITIES-20261025-001"}
    with pytest.raises(RuntimeError, match="CONTINUOUS_AUTH_UNIVERSE_MISMATCH"):
        require_continuous_authorization(env=bad_universe, issuers=issuers)

    bad_allowlist = {**env, "ARX_DISCOVERY_ALLOWLIST_SHA256": "0" * 64}
    with pytest.raises(RuntimeError, match="DISCOVERY_ALLOWLIST_MISMATCH"):
        require_continuous_authorization(env=bad_allowlist, issuers=issuers)

    with pytest.raises(RuntimeError, match="CONTINUOUS_AUTH_ISSUER_MISMATCH"):
        require_continuous_authorization(
            env=env,
            issuers=[{"ticker": "FOX", "cik": "0001754301"}, {"ticker": "NVDA", "cik": "0001045810"}],
        )

    over_cap = {**env, "ARX_DISCOVERY_MAX_PER_CIK": "5"}
    with pytest.raises(RuntimeError, match="DISCOVERY_PER_CIK_CAP_EXCEEDED"):
        require_continuous_authorization(env=over_cap, issuers=issuers)


def test_discovery_counts_pagination_redirects_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    for k, v in _valid_env().items():
        monkeypatch.setenv(k, v)

    fox_recent = {
        "form": ["4", "10-Q"],
        "accessionNumber": ["0001754301-26-000001", "0001754301-26-000002"],
        "filingDate": ["2026-11-20", "2026-11-10"],
        "acceptanceDateTime": ["2026-11-20T21:00:00Z", "2026-11-10T21:00:00Z"],
        "primaryDocument": ["f4.xml", "q.htm"],
    }
    fox_page1 = {
        "form": ["4/A"],
        "accessionNumber": ["0001754301-26-000003"],
        "filingDate": ["2026-10-15"],
        "acceptanceDateTime": ["2026-10-15T20:00:00Z"],
        "primaryDocument": ["f4a.xml"],
    }
    nws_recent = {
        "form": ["4"],
        "accessionNumber": ["0001564708-26-000010"],
        "filingDate": ["2026-11-18"],
        "acceptanceDateTime": ["2026-11-18T21:30:00Z"],
        "primaryDocument": ["nws_f4.xml"],
    }

    calls: List[str] = []

    def fake_send(self: requests.Session, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        url = str(request.url)
        calls.append(url)
        if url == "https://data.sec.gov/submissions/CIK0001754301.json":
            # 1st call: 302 redirect to same-host canonical path; redirected call returns 200
            return _make_response(
                302,
                headers={"Location": "https://data.sec.gov/submissions/CIK0001754301-canonical.json"},
            )
        if url == "https://data.sec.gov/submissions/CIK0001754301-canonical.json":
            return _make_response(200, {
                "filings": {
                    "recent": fox_recent,
                    "files": [{"name": "CIK0001754301-submissions-001.json"}],
                }
            })
        if url == "https://data.sec.gov/submissions/CIK0001754301-submissions-001.json":
            return _make_response(200, fox_page1)
        if url == "https://data.sec.gov/submissions/CIK0001564708.json":
            if calls.count(url) == 1:
                return _make_response(429, {"error": "rate_limit"})
            return _make_response(200, {"filings": {"recent": nws_recent, "files": []}})
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(requests.Session, "send", fake_send)
    repo = _InMemoryRepo()
    result = run_expansion_catalog_discovery(repository=repo, max_retries_per_url=1)

    assert result["overall_status"] == "COMPLETE"
    # FOX: discovery (1) + redirect (1) + pagination (1) = 3; NWS: discovery 429 (1) + retry (1) = 2 -> total 5
    assert result["total_wire_requests_this_run"] == 5
    assert len(repo.attempts) == 5

    by_cik = {r["cik"]: r for r in result["cik_results"]}
    assert by_cik["0001754301"]["discovery_status"] == "COMPLETE"
    assert by_cik["0001754301"]["pagination_exhausted"] is True
    assert by_cik["0001754301"]["wire_requests_used"] == 3
    assert by_cik["0001754301"]["form4_accessions"] == ["0001754301-26-000001", "0001754301-26-000003"]

    assert by_cik["0001564708"]["discovery_status"] == "COMPLETE"
    assert by_cik["0001564708"]["pagination_exhausted"] is True
    assert by_cik["0001564708"]["wire_requests_used"] == 2
    assert by_cik["0001564708"]["form4_accessions"] == ["0001564708-26-000010"]


def test_discovery_reports_explicit_incomplete_when_budget_runs_out_before_pagination_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for k, v in _valid_env(per_cik="2", total="4").items():
        monkeypatch.setenv(k, v)

    def fake_send(self: requests.Session, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        url = str(request.url)
        if url == "https://data.sec.gov/submissions/CIK0001754301.json":
            return _make_response(200, {
                "filings": {
                    "recent": {"form": ["4"], "accessionNumber": ["0001754301-26-000001"], "filingDate": ["2026-11-20"]},
                    "files": [
                        {"name": "CIK0001754301-submissions-001.json"},
                        {"name": "CIK0001754301-submissions-002.json"},
                    ],
                }
            })
        if url == "https://data.sec.gov/submissions/CIK0001754301-submissions-001.json":
            return _make_response(200, {"form": [], "accessionNumber": []})
        if url == "https://data.sec.gov/submissions/CIK0001564708.json":
            return _make_response(200, {
                "filings": {
                    "recent": {"form": ["4"], "accessionNumber": ["0001564708-26-000010"], "filingDate": ["2026-11-18"]},
                    "files": [],
                }
            })
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(requests.Session, "send", fake_send)
    repo = _InMemoryRepo()
    result = run_expansion_catalog_discovery(repository=repo, max_retries_per_url=0)

    assert result["overall_status"] == "INCOMPLETE_BUDGET_EXHAUSTED"
    by_cik = {r["cik"]: r for r in result["cik_results"]}
    assert by_cik["0001754301"]["discovery_status"] == "INCOMPLETE_BUDGET_EXHAUSTED"
    assert by_cik["0001754301"]["pagination_exhausted"] is False
    assert by_cik["0001754301"]["incomplete_reason"] == "PER_CIK_BUDGET_EXHAUSTED"
    assert by_cik["0001754301"]["remaining_pagination_files"] == ["CIK0001754301-submissions-002.json"]
    assert by_cik["0001754301"]["wire_requests_used"] == 2

    assert by_cik["0001564708"]["discovery_status"] == "COMPLETE"
    assert by_cik["0001564708"]["wire_requests_used"] == 1


def test_redirects_and_pagination_cannot_escape_catalog_or_switch_cik(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for k, v in _valid_env().items():
        monkeypatch.setenv(k, v)

    sent_urls: List[str] = []

    def fake_send(self: requests.Session, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        url = str(request.url)
        sent_urls.append(url)
        if url == "https://data.sec.gov/submissions/CIK0001754301.json":
            # Redirect attempting to switch to unapproved CIK 0001045810
            return _make_response(
                302,
                headers={"Location": "https://data.sec.gov/submissions/CIK0001045810.json"},
            )
        if url == "https://data.sec.gov/submissions/CIK0001564708.json":
            # Pagination attempting to switch to unapproved CIK 0001045810
            return _make_response(200, {
                "filings": {
                    "recent": {"form": ["4"], "accessionNumber": ["0001564708-26-000010"]},
                    "files": [{"name": "CIK0001045810-submissions-001.json"}],
                }
            })
        raise AssertionError(f"Unapproved URL reached wire send: {url}")

    monkeypatch.setattr(requests.Session, "send", fake_send)
    repo = _InMemoryRepo()
    result = run_expansion_catalog_discovery(repository=repo, max_retries_per_url=0)

    assert result["overall_status"] == "INCOMPLETE"
    by_cik = {r["cik"]: r for r in result["cik_results"]}
    assert by_cik["0001754301"]["discovery_status"] == "INCOMPLETE_ERROR"
    assert "CATALOG_DISCOVERY_CIK_OUT_OF_SCOPE" in (by_cik["0001754301"]["incomplete_reason"] or "")
    assert by_cik["0001564708"]["discovery_status"] == "INCOMPLETE_INVALID_PAGE_NAME"
    assert "UNSAFE_PAGE_NAME:CIK0001045810-submissions-001.json" == by_cik["0001564708"]["incomplete_reason"]
    assert "https://data.sec.gov/submissions/CIK0001045810.json" not in sent_urls
    assert "https://data.sec.gov/submissions/CIK0001045810-submissions-001.json" not in sent_urls

    # Also verify redirect outside /submissions/ (e.g. www.sec.gov) is blocked before wire send
    sent_urls.clear()

    def fake_send_off_path(self: requests.Session, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        url = str(request.url)
        sent_urls.append(url)
        if url == "https://data.sec.gov/submissions/CIK0001754301.json":
            return _make_response(302, headers={"Location": "https://www.sec.gov/Archives/edgar/data/1754301/f4.xml"})
        if url == "https://data.sec.gov/submissions/CIK0001564708.json":
            return _make_response(200, {"filings": {"recent": {"form": [], "accessionNumber": []}, "files": []}})
        raise AssertionError(f"Off-path URL reached wire send: {url}")

    monkeypatch.setattr(requests.Session, "send", fake_send_off_path)
    res2 = run_expansion_catalog_discovery(repository=_InMemoryRepo(), max_retries_per_url=0)
    by_cik2 = {r["cik"]: r for r in res2["cik_results"]}
    assert by_cik2["0001754301"]["discovery_status"] == "INCOMPLETE_ERROR"
    assert "CATALOG_DISCOVERY_URL_OUT_OF_SCOPE" in (by_cik2["0001754301"]["incomplete_reason"] or "")
    assert "https://www.sec.gov/Archives/edgar/data/1754301/f4.xml" not in sent_urls


@pytest.mark.skipif(not os.environ.get("TEST_EXPANSION_DISCOVERY_PG_DSN"), reason="PG16 rehearsal DSN not provided")
def test_pg16_rehearsal_persists_only_audit_and_enforces_cap_across_restarts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsn = os.environ["TEST_EXPANSION_DISCOVERY_PG_DSN"]
    for k, v in _valid_env().items():
        monkeypatch.setenv(k, v)

    with psycopg2.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM form4_raw_filings")
        raw_before = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM scanner_snapshots")
        snap_before = cur.fetchone()[0]

    def fake_send(self: requests.Session, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        url = str(request.url)
        if "CIK0001754301" in url:
            return _make_response(200, {
                "filings": {
                    "recent": {"form": ["4"], "accessionNumber": ["0001754301-26-000001"], "filingDate": ["2026-11-20"]},
                    "files": [],
                }
            })
        if "CIK0001564708" in url:
            return _make_response(200, {
                "filings": {
                    "recent": {"form": ["4"], "accessionNumber": ["0001564708-26-000010"], "filingDate": ["2026-11-18"]},
                    "files": [],
                }
            })
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(requests.Session, "send", fake_send)
    repo = PostgresSmartMoneyRepository(dsn=dsn)
    prior_attempts = repo.count_catalog_discovery_attempts(EXPANSION_DISCOVERY_BUDGET_KEY)
    res1 = run_expansion_catalog_discovery(repository=repo, max_retries_per_url=0)
    assert res1["overall_status"] == "COMPLETE"
    assert res1["total_wire_requests_this_run"] == 2
    assert repo.count_catalog_discovery_attempts(EXPANSION_DISCOVERY_BUDGET_KEY) == prior_attempts + 2

    # Simulate restart when total cap equals already-persisted attempts -> explicit incomplete
    monkeypatch.setenv("ARX_DISCOVERY_MAX_TOTAL", str(prior_attempts + 2))
    res2 = run_expansion_catalog_discovery(repository=repo, max_retries_per_url=0)
    assert res2["overall_status"] == "INCOMPLETE_BUDGET_EXHAUSTED"
    assert res2["total_wire_requests_this_run"] == 0

    with psycopg2.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM form4_raw_filings")
        assert cur.fetchone()[0] == raw_before
        cur.execute("SELECT COUNT(*) FROM scanner_snapshots")
        assert cur.fetchone()[0] == snap_before
