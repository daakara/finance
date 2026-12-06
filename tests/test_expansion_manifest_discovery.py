"""Offline tests for reusable manifest-bound expansion catalog discovery (Batch 2 fixture)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import pytest
import requests

from analyst_dashboard.smart_money.continuous_authorization import (
    BRKB_CATALOG_REFRESH_ALLOWLIST_SHA256,
    EXPANSION_BATCH_2_ALLOWLIST_SHA256,
    EXPANSION_DISCOVERY_UNIVERSE_ID,
    SCOPE_EXPANSION_MANIFEST_DISCOVERY,
    SCOPE_EXPANSION_MANIFEST_HOLDBACK_REENUMERATION,
    require_continuous_authorization,
)
from analyst_dashboard.smart_money.expansion_catalog_discovery import (
    load_and_verify_discovery_manifest,
    run_expansion_manifest_discovery,
    run_manifest_holdback_reenumeration,
)

BATCH2_MANIFEST_PATH = Path("docs/research/UB-ARX-EXPANSION-BATCH2-10-ISSUER-MANIFEST.json")
BRKB_MANIFEST_PATH = Path("docs/research/UB-ARX-BRKB-90D-REFRESH-MANIFEST.json")


def _valid_manifest_env(
    sha: str = "a" * 40,
    per_cik: str = "4",
    total: str = "40",
    window_mins: int = 15,
) -> Dict[str, str]:
    now = datetime.now(timezone.utc)
    return {
        "ARX_CONTINUOUS_INGESTION_AUTHORIZED": "true",
        "ARX_SEC_EGRESS_ROLE": "OWNER",
        "ARX_CONTINUOUS_AUTH_SCOPE": SCOPE_EXPANSION_MANIFEST_DISCOVERY,
        "ARX_CONTINUOUS_AUTH_UNIVERSE_ID": EXPANSION_DISCOVERY_UNIVERSE_ID,
        "ARX_CONTINUOUS_AUTH_ID": "0123456789abcdef0123456789abcdef",
        "ARX_CONTINUOUS_AUTH_RELEASE_SHA": sha,
        "ARX_RELEASE_SHA": sha,
        "ARX_DISCOVERY_ALLOWLIST_SHA256": EXPANSION_BATCH_2_ALLOWLIST_SHA256,
        "ARX_DISCOVERY_MAX_PER_CIK": per_cik,
        "ARX_DISCOVERY_MAX_TOTAL": total,
        "ARX_CONTINUOUS_AUTH_ISSUED_AT": (now - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ARX_CONTINUOUS_AUTH_EXPIRES_AT": (now + timedelta(minutes=window_mins - 1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "SEC_USER_AGENT": "ARX-Terminal Test (ops@arxterminal.com)",
    }


def _make_response(status_code: int, payload: Dict[str, Any]) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    resp._content = json.dumps(payload).encode("utf-8")
    resp.headers["Content-Type"] = "application/json"
    return resp


class _RestartableManifestRepo:
    def __init__(self) -> None:
        self.counts: Dict[str, Dict[str, int]] = {}

    def count_catalog_discovery_attempts(self, budget_key: str) -> int:
        return sum(self.counts.get(budget_key, {}).values())

    def count_catalog_discovery_attempts_by_issuer(self, budget_key: str) -> Dict[str, int]:
        return dict(self.counts.get(budget_key, {}))

    def reserve_catalog_discovery_attempt(
        self, *, budget_key: str, grant_id: str, max_attempts: int, payload: Dict[str, Any]
    ) -> int:
        by_issuer = self.counts.setdefault(budget_key, {})
        total = sum(by_issuer.values())
        if total >= min(int(max_attempts), 40):
            raise RuntimeError("CATALOG_DISCOVERY_BUDGET_EXHAUSTED")
        issuer = str(payload.get("issuer") or "UNKNOWN")
        by_issuer[issuer] = by_issuer.get(issuer, 0) + 1
        return total + 1


def test_batch2_manifest_sha_and_governed_cik_membership() -> None:
    loaded = load_and_verify_discovery_manifest(BATCH2_MANIFEST_PATH)
    assert loaded["allowlist_sha256"] == EXPANSION_BATCH_2_ALLOWLIST_SHA256
    assert len(loaded["issuers"]) == 10
    assert loaded["issuer_ciks"] == {
        "A": "0001090872",
        "ABBV": "0001551152",
        "ABNB": "0001559720",
        "ABT": "0000001800",
        "ACN": "0001467373",
        "ADBE": "0000796343",
        "ADI": "0000006281",
        "ADM": "0000007084",
        "AEP": "0000004904",
        "AFL": "0000004977",
    }


def test_tampered_manifest_and_unapproved_cik_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for k, v in _valid_manifest_env().items():
        monkeypatch.setenv(k, v)

    called = False

    def fail_send(self: requests.Session, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        nonlocal called
        called = True
        raise AssertionError("SEC request must not fire on invalid manifest or auth")

    monkeypatch.setattr(requests.Session, "send", fail_send)

    # 1. Tampered CIK in manifest fails closed
    raw = json.loads(BATCH2_MANIFEST_PATH.read_text())
    raw["issuers"][0]["cik"] = "0009999999"
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(raw))
    with pytest.raises(RuntimeError, match="DISCOVERY_MANIFEST_TAMPERED"):
        run_expansion_manifest_discovery(manifest_path=tampered, repository=_RestartableManifestRepo())
    assert called is False

    # 2. Unapproved CIK in authorization call fails closed
    loaded = load_and_verify_discovery_manifest(BATCH2_MANIFEST_PATH)
    bad_issuers = list(loaded["issuers"])
    bad_issuers[0] = {"ticker": "UNAPPROVED", "cik": "0009999999"}
    with pytest.raises(RuntimeError, match="CONTINUOUS_AUTH_ISSUER_MISMATCH"):
        require_continuous_authorization(issuers=bad_issuers)


def test_manifest_discovery_window_and_cap_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded = load_and_verify_discovery_manifest(BATCH2_MANIFEST_PATH)
    issuers = loaded["issuers"]

    # >15 minute grant fails closed
    for k, v in _valid_manifest_env(window_mins=20).items():
        monkeypatch.setenv(k, v)
    with pytest.raises(RuntimeError, match="DISCOVERY_WINDOW_EXCEEDED"):
        require_continuous_authorization(issuers=issuers)

    # >4 per-CIK fails closed
    for k, v in _valid_manifest_env(per_cik="5").items():
        monkeypatch.setenv(k, v)
    with pytest.raises(RuntimeError, match="DISCOVERY_PER_CIK_CAP_EXCEEDED"):
        require_continuous_authorization(issuers=issuers)

    # >40 total fails closed
    for k, v in _valid_manifest_env(total="41").items():
        monkeypatch.setenv(k, v)
    with pytest.raises(RuntimeError, match="DISCOVERY_TOTAL_CAP_EXCEEDED"):
        require_continuous_authorization(issuers=issuers)


def test_manifest_discovery_persists_counts_across_restarts(monkeypatch: pytest.MonkeyPatch) -> None:
    for k, v in _valid_manifest_env().items():
        monkeypatch.setenv(k, v)

    repo = _RestartableManifestRepo()
    budget_key = f"{SCOPE_EXPANSION_MANIFEST_DISCOVERY}:{EXPANSION_DISCOVERY_UNIVERSE_ID}:{EXPANSION_BATCH_2_ALLOWLIST_SHA256}"
    # Seed prior restart state: 3 requests already used on A, 35 total across other issuers -> 5 remaining total
    repo.counts[budget_key] = {"A": 3, "ABBV": 4, "ABNB": 4, "ABT": 4, "ACN": 4, "ADBE": 4, "ADI": 4, "ADM": 4, "AEP": 4}

    def fake_send(self: requests.Session, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        url = str(request.url)
        if "CIK0001090872.json" in url:
            return _make_response(200, {
                "filings": {
                    "recent": {"form": [], "accessionNumber": []},
                    "files": [{"name": "CIK0001090872-submissions-001.json"}],
                }
            })
        if "CIK0000004977.json" in url:
            return _make_response(200, {
                "filings": {
                    "recent": {"form": [], "accessionNumber": []},
                    "files": [{"name": f"CIK0000004977-submissions-00{i}.json"} for i in range(1, 5)],
                }
            })
        return _make_response(200, {"filings": {"recent": {"form": [], "accessionNumber": []}, "files": []}})

    monkeypatch.setattr(requests.Session, "send", fake_send)
    res = run_expansion_manifest_discovery(
        manifest_path=BATCH2_MANIFEST_PATH,
        repository=repo,
        max_retries_per_url=0,
    )
    assert res["prior_attempts_used"] == 35
    assert res["total_wire_requests_this_run"] == 5
    assert res["cumulative_wire_requests"] == 40
    by_cik = {r["cik"]: r for r in res["cik_results"]}
    # A had 3 prior + 1 primary request = 4/4 -> overflow page blocked by per-CIK cap
    assert by_cik["0001090872"]["cumulative_wire_requests_cik"] == 4
    assert by_cik["0001090872"]["discovery_status"] == "INCOMPLETE_BUDGET_EXHAUSTED"
    assert by_cik["0001090872"]["incomplete_reason"] == "PER_CIK_BUDGET_EXHAUSTED"
    # Restarting again when 40/40 are persisted sends 0 requests
    res2 = run_expansion_manifest_discovery(
        manifest_path=BATCH2_MANIFEST_PATH,
        repository=repo,
        max_retries_per_url=0,
    )
    assert res2["total_wire_requests_this_run"] == 0
    assert res2["cumulative_wire_requests"] == 40


def _brkb_manifest_env(
    sha: str = "a" * 40,
    per_cik: str = "4",
    total: str = "4",
    window_mins: int = 15,
) -> Dict[str, str]:
    env = _valid_manifest_env(sha=sha, per_cik=per_cik, total=total, window_mins=window_mins)
    env["ARX_DISCOVERY_ALLOWLIST_SHA256"] = BRKB_CATALOG_REFRESH_ALLOWLIST_SHA256
    return env


def test_brkb_manifest_sha_and_single_cik_membership() -> None:
    loaded = load_and_verify_discovery_manifest(BRKB_MANIFEST_PATH)
    assert loaded["allowlist_sha256"] == "b6d3d99a45449af37f3371543f6481769be3b788b45e75c76f6eac91e74d621a"
    assert loaded["allowlist_sha256"] == BRKB_CATALOG_REFRESH_ALLOWLIST_SHA256
    assert loaded["issuers"] == [{"cik": "0001067983", "ticker": "BRK-B"}]
    assert loaded["issuer_ciks"] == {"BRK-B": "0001067983"}
    assert loaded["manifest"]["review_window"] == {
        "start_utc": "2026-09-06T19:41:36Z",
        "end_utc": "2026-12-05T19:41:36Z",
        "window_days": 90,
    }


def test_brkb_tampered_second_issuer_and_gt4_cap_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for k, v in _brkb_manifest_env().items():
        monkeypatch.setenv(k, v)

    called = False

    def fail_send(self: requests.Session, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        nonlocal called
        called = True
        raise AssertionError("SEC request must not fire on invalid BRK-B manifest or cap")

    monkeypatch.setattr(requests.Session, "send", fail_send)

    # 1. Tampered manifest fails closed
    raw = json.loads(BRKB_MANIFEST_PATH.read_text())
    raw["issuers"][0]["cik"] = "0009999999"
    tampered = tmp_path / "brkb_tampered.json"
    tampered.write_text(json.dumps(raw))
    with pytest.raises(RuntimeError, match="DISCOVERY_MANIFEST_TAMPERED"):
        run_expansion_manifest_discovery(manifest_path=tampered, repository=_RestartableManifestRepo())

    # 2. Second issuer in manifest fails closed
    raw2 = json.loads(BRKB_MANIFEST_PATH.read_text())
    raw2["issuers"].append({"cik": "0001045810", "ticker": "NVDA"})
    second_issuer = tmp_path / "brkb_two_issuers.json"
    second_issuer.write_text(json.dumps(raw2))
    with pytest.raises(RuntimeError, match="DISCOVERY_MANIFEST_TAMPERED"):
        run_expansion_manifest_discovery(manifest_path=second_issuer, repository=_RestartableManifestRepo())

    # 3. Second issuer in authorization call fails closed
    with pytest.raises(RuntimeError, match="CONTINUOUS_AUTH_ISSUER_MISMATCH"):
        require_continuous_authorization(
            issuers=[{"cik": "0001067983", "ticker": "BRK-B"}, {"cik": "0001045810", "ticker": "NVDA"}]
        )

    # 4. Grant requesting >4 total attempts or >4 per-CIK attempts fails closed
    for k, v in _brkb_manifest_env(total="5").items():
        monkeypatch.setenv(k, v)
    with pytest.raises(RuntimeError, match="DISCOVERY_TOTAL_CAP_EXCEEDED"):
        require_continuous_authorization(issuers=[{"cik": "0001067983", "ticker": "BRK-B"}])

    for k, v in _brkb_manifest_env(per_cik="5", total="5").items():
        monkeypatch.setenv(k, v)
    with pytest.raises(RuntimeError, match="DISCOVERY_PER_CIK_CAP_EXCEEDED"):
        require_continuous_authorization(issuers=[{"cik": "0001067983", "ticker": "BRK-B"}])

    assert called is False


def test_brkb_4_wire_cap_counts_pagination_redirects_retries_and_restarts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for k, v in _brkb_manifest_env().items():
        monkeypatch.setenv(k, v)

    repo = _RestartableManifestRepo()
    budget_key = f"{SCOPE_EXPANSION_MANIFEST_DISCOVERY}:{EXPANSION_DISCOVERY_UNIVERSE_ID}:{BRKB_CATALOG_REFRESH_ALLOWLIST_SHA256}"
    calls: List[str] = []

    def fake_send(self: requests.Session, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        url = str(request.url)
        calls.append(url)
        # Attempt 1: 302 redirect -> Attempt 2: 200 primary with 3 overflow pages
        if len(calls) == 1:
            resp = requests.Response()
            resp.status_code = 302
            resp.headers["Location"] = "https://data.sec.gov/submissions/CIK0001067983.json"
            return resp
        if len(calls) == 2:
            return _make_response(200, {
                "filings": {
                    "recent": {"form": [], "accessionNumber": []},
                    "files": [
                        {"name": "CIK0001067983-submissions-001.json"},
                        {"name": "CIK0001067983-submissions-002.json"},
                    ],
                }
            })
        # Attempt 3: transient 503 on page 001 -> Attempt 4: 200 on page 001 (cap 4/4 reached; page 002 blocked)
        if len(calls) == 3:
            return _make_response(503, {})
        return _make_response(200, {"filings": {"recent": {"form": [], "accessionNumber": []}, "files": []}})

    monkeypatch.setattr(requests.Session, "send", fake_send)
    res = run_expansion_manifest_discovery(
        manifest_path=BRKB_MANIFEST_PATH,
        repository=repo,
        max_retries_per_url=1,
    )
    assert len(calls) == 4
    assert res["total_wire_requests_this_run"] == 4
    assert res["cumulative_wire_requests"] == 4
    assert res["review_window"] == {
        "start_utc": "2026-09-06T19:41:36Z",
        "end_utc": "2026-12-05T19:41:36Z",
        "window_days": 90,
    }
    by_cik = {r["cik"]: r for r in res["cik_results"]}
    assert by_cik["0001067983"]["cumulative_wire_requests_cik"] == 4
    assert by_cik["0001067983"]["discovery_status"] == "INCOMPLETE_BUDGET_EXHAUSTED"

    # Restarting after 4/4 persisted sends 0 wire requests
    res2 = run_expansion_manifest_discovery(
        manifest_path=BRKB_MANIFEST_PATH,
        repository=repo,
        max_retries_per_url=1,
    )
    assert res2["prior_attempts_used"] == 4
    assert res2["total_wire_requests_this_run"] == 0
    assert res2["cumulative_wire_requests"] == 4
    assert repo.count_catalog_discovery_attempts(budget_key) == 4


def _brkb_holdback_env(now_utc: datetime) -> Dict[str, str]:
    env = _brkb_manifest_env()
    env["ARX_CONTINUOUS_AUTH_ISSUED_AT"] = (now_utc - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    env["ARX_CONTINUOUS_AUTH_EXPIRES_AT"] = (now_utc + timedelta(minutes=14)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return env


def _brkb_12_recent_payload(accessions: List[str], *, overflow_files: List[Dict[str, str]] | None = None) -> Dict[str, Any]:
    return {
        "filings": {
            "recent": _brkb_page_block(accessions),
            "files": overflow_files or [],
        }
    }


def _brkb_page_block(accessions: List[str]) -> Dict[str, Any]:
    return {
        "form": ["4"] * len(accessions),
        "accessionNumber": accessions,
        "acceptanceDateTime": ["2026-11-19T23:15:11.000Z"] * len(accessions),
        "filingDate": ["2026-11-19"] * len(accessions),
        "primaryDocument": ["xslF345X06/ownership.xml"] * len(accessions),
    }


def _elapsed_brkb_manifest(tmp_path: Path, now_utc: datetime) -> Path:
    raw = json.loads(BRKB_MANIFEST_PATH.read_text())
    elapsed_end = now_utc - timedelta(hours=25)
    raw["review_window"]["end_utc"] = elapsed_end.strftime("%Y-%m-%dT%H:%M:%SZ")
    raw["review_window"]["start_utc"] = (elapsed_end - timedelta(days=90)).strftime("%Y-%m-%dT%H:%M:%SZ")
    raw["retained_baseline"]["holdback_start_utc"] = elapsed_end.strftime("%Y-%m-%dT%H:%M:%SZ")
    p = tmp_path / "brkb_elapsed.json"
    p.write_text(json.dumps(raw))
    return p


def test_brkb_holdback_rejects_before_24h_elapsed(monkeypatch: pytest.MonkeyPatch) -> None:
    early = datetime(2026, 12, 6, 21, 34, 0, tzinfo=timezone.utc)
    for k, v in _brkb_holdback_env(early).items():
        monkeypatch.setenv(k, v)

    called = False

    def fail_send(self: requests.Session, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        nonlocal called
        called = True
        raise AssertionError("SEC request must not fire before holdback elapses")

    monkeypatch.setattr(requests.Session, "send", fail_send)
    with pytest.raises(RuntimeError, match="HOLDBACK_WINDOW_NOT_ELAPSED"):
        run_manifest_holdback_reenumeration(
            manifest_path=BRKB_MANIFEST_PATH,
            repository=_RestartableManifestRepo(),
            now=early,
        )
    assert called is False


def test_brkb_holdback_passes_with_2_remaining_budget_and_exact_12_accessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    eligible_now = datetime.now(timezone.utc)
    for k, v in _brkb_holdback_env(eligible_now).items():
        monkeypatch.setenv(k, v)

    manifest = _elapsed_brkb_manifest(tmp_path, eligible_now)
    expected_12 = json.loads(manifest.read_text())["retained_baseline"]["expected_accessions"]
    repo = _RestartableManifestRepo()
    budget_key = f"{SCOPE_EXPANSION_MANIFEST_DISCOVERY}:{EXPANSION_DISCOVERY_UNIVERSE_ID}:{BRKB_CATALOG_REFRESH_ALLOWLIST_SHA256}"
    repo.counts[budget_key] = {"BRK-B": 2}

    def fake_send(self: requests.Session, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        url = str(request.url)
        if "CIK0001067983.json" in url:
            return _make_response(
                200,
                _brkb_12_recent_payload(
                    expected_12[:8],
                    overflow_files=[{"name": "CIK0001067983-submissions-001.json"}],
                ),
            )
        return _make_response(200, _brkb_page_block(expected_12[8:]))

    monkeypatch.setattr(requests.Session, "send", fake_send)
    res = run_manifest_holdback_reenumeration(
        manifest_path=manifest,
        repository=repo,
        max_retries_per_url=0,
        now=eligible_now,
    )
    assert res["eligible_for_certification"] is True
    assert res["certification_status"] == "ELIGIBLE"
    assert res["discovery"]["total_wire_requests_this_run"] == 2
    assert res["discovery"]["cumulative_wire_requests"] == 4
    comp = res["issuer_comparisons"]["BRK-B"]
    assert comp["expected_count"] == 12
    assert comp["observed_count"] == 12
    assert comp["pagination_exhausted"] is True
    assert comp["added_accessions"] == []
    assert comp["missing_accessions"] == []


def test_brkb_holdback_incomplete_pagination_leaves_certification_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    eligible_now = datetime.now(timezone.utc)
    for k, v in _brkb_holdback_env(eligible_now).items():
        monkeypatch.setenv(k, v)

    manifest = _elapsed_brkb_manifest(tmp_path, eligible_now)
    expected_12 = json.loads(manifest.read_text())["retained_baseline"]["expected_accessions"]
    repo = _RestartableManifestRepo()
    budget_key = f"{SCOPE_EXPANSION_MANIFEST_DISCOVERY}:{EXPANSION_DISCOVERY_UNIVERSE_ID}:{BRKB_CATALOG_REFRESH_ALLOWLIST_SHA256}"
    repo.counts[budget_key] = {"BRK-B": 3}  # Only 1 remaining -> overflow page blocked

    def fake_send(self: requests.Session, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        return _make_response(
            200,
            _brkb_12_recent_payload(
                expected_12,
                overflow_files=[{"name": "CIK0001067983-submissions-001.json"}],
            ),
        )

    monkeypatch.setattr(requests.Session, "send", fake_send)
    res = run_manifest_holdback_reenumeration(
        manifest_path=manifest,
        repository=repo,
        max_retries_per_url=0,
        now=eligible_now,
    )
    assert res["eligible_for_certification"] is False
    assert res["certification_status"] == "PENDING"
    comp = res["issuer_comparisons"]["BRK-B"]
    assert comp["pagination_exhausted"] is False
    assert "PAGINATION_INCOMPLETE" in comp["pending_reasons"]


def test_brkb_holdback_changed_set_leaves_certification_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    eligible_now = datetime.now(timezone.utc)
    for k, v in _brkb_holdback_env(eligible_now).items():
        monkeypatch.setenv(k, v)

    manifest = _elapsed_brkb_manifest(tmp_path, eligible_now)
    expected_12 = json.loads(manifest.read_text())["retained_baseline"]["expected_accessions"]
    changed = expected_12[:11] + ["0001193125-26-999999"]
    repo = _RestartableManifestRepo()
    budget_key = f"{SCOPE_EXPANSION_MANIFEST_DISCOVERY}:{EXPANSION_DISCOVERY_UNIVERSE_ID}:{BRKB_CATALOG_REFRESH_ALLOWLIST_SHA256}"
    repo.counts[budget_key] = {"BRK-B": 2}

    def fake_send(self: requests.Session, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        return _make_response(200, _brkb_12_recent_payload(changed))

    monkeypatch.setattr(requests.Session, "send", fake_send)
    res = run_manifest_holdback_reenumeration(
        manifest_path=manifest,
        repository=repo,
        max_retries_per_url=0,
        now=eligible_now,
    )
    assert res["eligible_for_certification"] is False
    assert res["certification_status"] == "PENDING"
    comp = res["issuer_comparisons"]["BRK-B"]
    assert comp["added_accessions"] == ["0001193125-26-999999"]
    assert comp["missing_accessions"] == [expected_12[11]]
    assert "INVENTORY_CHANGED" in comp["pending_reasons"]


def _batch2_replay_env(now_utc: datetime) -> Dict[str, str]:
    env = _valid_manifest_env()
    env["ARX_CONTINUOUS_AUTH_SCOPE"] = SCOPE_EXPANSION_MANIFEST_HOLDBACK_REENUMERATION
    env["ARX_CONTINUOUS_AUTH_ISSUED_AT"] = (now_utc - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    env["ARX_CONTINUOUS_AUTH_EXPIRES_AT"] = (now_utc + timedelta(minutes=14)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return env


def _batch2_initial_result(obs_utc: datetime, *, drop_cik: str | None = None, incomplete_cik: str | None = None) -> tuple[Dict[str, Any], Dict[str, str]]:
    loaded = load_and_verify_discovery_manifest(BATCH2_MANIFEST_PATH)
    cik_results: List[Dict[str, Any]] = []
    acc_by_cik: Dict[str, str] = {}
    obs_iso = obs_utc.isoformat()
    obs_in_win = (obs_utc - timedelta(days=5)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    for idx, item in enumerate(loaded["issuers"]):
        cik = item["cik"]
        acc = f"0001000000-26-{100000 + idx:06d}"
        acc_by_cik[cik] = acc
        if cik == drop_cik:
            continue
        is_inc = cik == incomplete_cik
        cik_results.append({
            "cik": cik,
            "primary_ticker": item["ticker"],
            "covered_tickers": [item["ticker"]],
            "observed_at_utc": obs_iso,
            "discovery_status": "INCOMPLETE_BUDGET_EXHAUSTED" if is_inc else "COMPLETE",
            "pagination_exhausted": not is_inc,
            "form4_entries": [{
                "accession_number": acc,
                "form": "4",
                "filing_date": obs_in_win[:10],
                "acceptance_datetime": obs_in_win,
                "primary_document": "ownership.xml",
            }],
        })
    return {"completed_at": obs_iso, "cik_results": cik_results}, acc_by_cik


def test_batch2_holdback_replay_separate_budget_after_full_initial_40(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now_utc = datetime.now(timezone.utc)
    obs_utc = now_utc - timedelta(hours=25)
    initial_res, acc_by_cik = _batch2_initial_result(obs_utc)

    repo = _RestartableManifestRepo()
    init_key = f"{SCOPE_EXPANSION_MANIFEST_DISCOVERY}:{EXPANSION_DISCOVERY_UNIVERSE_ID}:{EXPANSION_BATCH_2_ALLOWLIST_SHA256}"
    replay_key = f"{SCOPE_EXPANSION_MANIFEST_HOLDBACK_REENUMERATION}:{EXPANSION_DISCOVERY_UNIVERSE_ID}:{EXPANSION_BATCH_2_ALLOWLIST_SHA256}"
    loaded = load_and_verify_discovery_manifest(BATCH2_MANIFEST_PATH)
    # Full 40/40 initial allowance already consumed across all 10 CIKs
    repo.counts[init_key] = {item["ticker"]: 4 for item in loaded["issuers"]}

    for k, v in _batch2_replay_env(now_utc).items():
        monkeypatch.setenv(k, v)

    def fake_send(self: requests.Session, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        url = str(request.url)
        for cik, acc in acc_by_cik.items():
            if f"CIK{cik}.json" in url:
                return _make_response(200, {
                    "filings": {
                        "recent": {
                            "form": ["4"],
                            "accessionNumber": [acc],
                            "acceptanceDateTime": [(obs_utc - timedelta(days=5)).strftime("%Y-%m-%dT%H:%M:%S.000Z")],
                            "filingDate": [(obs_utc - timedelta(days=5)).strftime("%Y-%m-%d")],
                            "primaryDocument": ["ownership.xml"],
                        },
                        "files": [],
                    }
                })
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(requests.Session, "send", fake_send)
    res = run_manifest_holdback_reenumeration(
        manifest_path=BATCH2_MANIFEST_PATH,
        initial_discovery_result=initial_res,
        repository=repo,
        max_retries_per_url=0,
        now=now_utc,
    )
    assert res["scope"] == SCOPE_EXPANSION_MANIFEST_HOLDBACK_REENUMERATION
    assert res["eligible_for_certification"] is True
    assert res["certification_status"] == "ELIGIBLE"
    assert res["discovery"]["total_wire_requests_this_run"] == 10
    assert repo.count_catalog_discovery_attempts(init_key) == 40
    assert repo.count_catalog_discovery_attempts(replay_key) == 10
    assert len(res["issuer_comparisons"]) == 10
    for ticker, comp in res["issuer_comparisons"].items():
        assert comp["stable"] is True
        assert comp["expected_count"] == 1
        assert comp["observed_count"] == 1


def test_batch2_holdback_rejects_missing_incomplete_or_early_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now_utc = datetime.now(timezone.utc)
    for k, v in _batch2_replay_env(now_utc).items():
        monkeypatch.setenv(k, v)

    called = False

    def fail_send(self: requests.Session, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        nonlocal called
        called = True
        raise AssertionError("SEC request must not fire on invalid initial evidence or holdback")

    monkeypatch.setattr(requests.Session, "send", fail_send)
    repo = _RestartableManifestRepo()

    missing_res, _ = _batch2_initial_result(now_utc - timedelta(hours=25), drop_cik="0001090872")
    with pytest.raises(RuntimeError, match="INITIAL_DISCOVERY_EVIDENCE_MISSING"):
        run_manifest_holdback_reenumeration(
            manifest_path=BATCH2_MANIFEST_PATH, initial_discovery_result=missing_res, repository=repo, now=now_utc
        )

    incomplete_res, _ = _batch2_initial_result(now_utc - timedelta(hours=25), incomplete_cik="0001551152")
    with pytest.raises(RuntimeError, match="INITIAL_DISCOVERY_INCOMPLETE"):
        run_manifest_holdback_reenumeration(
            manifest_path=BATCH2_MANIFEST_PATH, initial_discovery_result=incomplete_res, repository=repo, now=now_utc
        )

    early_res, _ = _batch2_initial_result(now_utc - timedelta(hours=23))
    with pytest.raises(RuntimeError, match="HOLDBACK_WINDOW_NOT_ELAPSED"):
        run_manifest_holdback_reenumeration(
            manifest_path=BATCH2_MANIFEST_PATH, initial_discovery_result=early_res, repository=repo, now=now_utc
        )
    assert called is False


def test_batch2_holdback_multi_cik_isolation_changed_and_exhausted_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now_utc = datetime.now(timezone.utc)
    obs_utc = now_utc - timedelta(hours=25)
    initial_res, acc_by_cik = _batch2_initial_result(obs_utc)

    for k, v in _batch2_replay_env(now_utc).items():
        monkeypatch.setenv(k, v)

    repo = _RestartableManifestRepo()
    replay_key = f"{SCOPE_EXPANSION_MANIFEST_HOLDBACK_REENUMERATION}:{EXPANSION_DISCOVERY_UNIVERSE_ID}:{EXPANSION_BATCH_2_ALLOWLIST_SHA256}"
    # Seed 3/4 replay requests already used on ABBV -> overflow page blocked across restart
    repo.counts[replay_key] = {"ABBV": 3}

    def fake_send(self: requests.Session, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        url = str(request.url)
        for cik, acc in acc_by_cik.items():
            if f"CIK{cik}.json" in url:
                # A (0001090872) has a changed accession; ABBV (0001551152) has an overflow page blocked by 4/4 cap
                ret_acc = "0001000000-26-999999" if cik == "0001090872" else acc
                files = [{"name": "CIK0001551152-submissions-001.json"}] if cik == "0001551152" else []
                return _make_response(200, {
                    "filings": {
                        "recent": {
                            "form": ["4"],
                            "accessionNumber": [ret_acc],
                            "acceptanceDateTime": [(obs_utc - timedelta(days=5)).strftime("%Y-%m-%dT%H:%M:%S.000Z")],
                            "filingDate": [(obs_utc - timedelta(days=5)).strftime("%Y-%m-%d")],
                            "primaryDocument": ["ownership.xml"],
                        },
                        "files": files,
                    }
                })
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(requests.Session, "send", fake_send)
    res = run_manifest_holdback_reenumeration(
        manifest_path=BATCH2_MANIFEST_PATH,
        initial_discovery_result=initial_res,
        repository=repo,
        max_retries_per_url=0,
        now=now_utc,
    )
    assert res["eligible_for_certification"] is False
    assert res["certification_status"] == "PENDING"
    comps = res["issuer_comparisons"]
    assert comps["A"]["certification_status"] == "PENDING"
    assert "INVENTORY_CHANGED" in comps["A"]["pending_reasons"]
    assert comps["ABBV"]["certification_status"] == "PENDING"
    assert "PAGINATION_INCOMPLETE" in comps["ABBV"]["pending_reasons"]
    # Other 8 CIKs remain isolated and ELIGIBLE
    for t in ("ABNB", "ABT", "ACN", "ADBE", "ADI", "ADM", "AEP", "AFL"):
        assert comps[t]["certification_status"] == "ELIGIBLE"
