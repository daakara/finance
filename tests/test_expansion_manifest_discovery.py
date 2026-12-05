"""Offline tests for reusable manifest-bound expansion catalog discovery (Batch 2 fixture)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import pytest
import requests

from analyst_dashboard.smart_money.continuous_authorization import (
    EXPANSION_BATCH_2_ALLOWLIST_SHA256,
    EXPANSION_DISCOVERY_UNIVERSE_ID,
    SCOPE_EXPANSION_MANIFEST_DISCOVERY,
    require_continuous_authorization,
)
from analyst_dashboard.smart_money.expansion_catalog_discovery import (
    load_and_verify_discovery_manifest,
    run_expansion_manifest_discovery,
)

BATCH2_MANIFEST_PATH = Path("docs/research/UB-ARX-EXPANSION-BATCH2-10-ISSUER-MANIFEST.json")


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
