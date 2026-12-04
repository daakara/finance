"""One-shot isolated read-only SEC Form 4 document verification for the 4 unresolved BRK-B filings.

Makes zero writes to form4_raw_filings, form4_parsed_transactions,
sm_source_availability_ledger, sm_source_gaps, sm_reconciliation_receipts,
or scanner_snapshots. Persists only pre-send attempt reservations and an
audit summary in sm_audit_events so restarts cannot reset the 4-request cap.
"""
from __future__ import annotations

import hashlib
import os
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

from analyst_dashboard.data.sec_edgar_fetcher import SecRateLimiter, get_sec_user_agent
from analyst_dashboard.smart_money.continuous_authorization import (
    BRKB_DOC_VERIFY_ALLOWLIST_SHA256,
    BRKB_DOC_VERIFY_CIK,
    BRKB_DOC_VERIFY_MAX_ATTEMPTS,
    BRKB_DOC_VERIFY_TARGETS,
    BRKB_DOC_VERIFY_TICKER,
    SCOPE_BRKB_DOC_VERIFY,
    require_continuous_authorization,
    resolve_release_identity,
)
from analyst_dashboard.smart_money.continuous_pipeline import ContinuousOutboundSession
from analyst_dashboard.smart_money.storage.postgres_repository import PostgresSmartMoneyRepository

BRKB_DOC_VERIFY_BUDGET_KEY = (
    f"{SCOPE_BRKB_DOC_VERIFY}:{BRKB_DOC_VERIFY_CIK}:{BRKB_DOC_VERIFY_ALLOWLIST_SHA256}"
)


def _extract_xml_metadata(xml_text: str) -> Dict[str, Any]:
    """Parse issuer CIK/symbol/name and reporting-owner CIKs from Form 4 XML."""
    root = ET.fromstring(xml_text)
    if root.tag != "ownershipDocument" and root.find(".//ownershipDocument") is not None:
        root = root.find(".//ownershipDocument")  # type: ignore[assignment]
    issuer_cik = (root.findtext(".//issuer/issuerCik") or "").strip().zfill(10)
    issuer_name = (root.findtext(".//issuer/issuerName") or "").strip()
    issuer_symbol = (root.findtext(".//issuer/issuerTradingSymbol") or "").strip().upper() or None
    owner_ciks: List[str] = []
    for owner in root.findall(".//reportingOwner"):
        raw_cik = (owner.findtext(".//reportingOwnerId/rptOwnerCik") or "").strip()
        if raw_cik:
            owner_ciks.append(raw_cik.zfill(10))
    return {
        "issuer_cik": issuer_cik,
        "issuer_name": issuer_name,
        "issuer_symbol": issuer_symbol,
        "reporting_owner_ciks": owner_ciks,
    }


def run_brkb_doc_verification(
    *,
    repository: Optional[Any] = None,
    dsn: Optional[str] = None,
    accessions: Optional[Sequence[str]] = None,
    rate_limiter: Optional[Any] = None,
    allow_test_mode: bool = False,
) -> Dict[str, Any]:
    """Execute read-only verification for the 4 unresolved BRK-B filings under a hard 4-request cap."""
    if os.environ.get("ARX_EMERGENCY_STOP_ACTIVE", "").strip().upper() in ("TRUE", "1", "YES"):
        raise RuntimeError("EMERGENCY_STOP_ACTIVE")

    issuers = [{"ticker": BRKB_DOC_VERIFY_TICKER, "cik": BRKB_DOC_VERIFY_CIK}]
    require_continuous_authorization(issuers=issuers)

    ua = get_sec_user_agent()
    if not ua:
        raise RuntimeError("SEC_USER_AGENT_INVALID")

    target_accessions = list(accessions) if accessions is not None else list(BRKB_DOC_VERIFY_TARGETS.keys())
    for acc in target_accessions:
        if acc not in BRKB_DOC_VERIFY_TARGETS:
            raise RuntimeError(f"DOC_VERIFY_ACCESSION_OUT_OF_SCOPE: {acc}")

    repo = repository or PostgresSmartMoneyRepository(dsn=dsn)
    grant_id = os.environ.get("ARX_CONTINUOUS_AUTH_ID", "")
    release_sha = resolve_release_identity()
    budget_key = BRKB_DOC_VERIFY_BUDGET_KEY

    attempts_used_prior = int(repo.count_doc_verify_attempts(budget_key))
    remaining_attempts = max(0, BRKB_DOC_VERIFY_MAX_ATTEMPTS - attempts_used_prior)

    limiter = rate_limiter or SecRateLimiter(max_per_second=5.0)
    if hasattr(limiter, "max_per_second") and float(limiter.max_per_second) > 5.0:
        limiter = SecRateLimiter(max_per_second=5.0)

    _allowed_urls = frozenset(BRKB_DOC_VERIFY_TARGETS.values())

    def _guard_send() -> None:
        if os.environ.get("ARX_EMERGENCY_STOP_ACTIVE", "").strip().upper() in ("TRUE", "1", "YES"):
            raise RuntimeError("EMERGENCY_STOP_ACTIVE")
        require_continuous_authorization(issuers=issuers)

    def _reserve_attempt(ev: Dict[str, Any]) -> None:
        req_url = str(ev.get("url") or "")
        if req_url not in _allowed_urls:
            raise RuntimeError(f"DOC_VERIFY_URL_OUT_OF_SCOPE: {req_url}")
        enriched = {
            **ev,
            "scope": SCOPE_BRKB_DOC_VERIFY,
            "grant_id": grant_id,
            "release_sha": release_sha,
            "doc_verify_budget_key": budget_key,
        }
        repo.reserve_doc_verify_attempt(
            budget_key=budget_key,
            grant_id=grant_id,
            max_attempts=BRKB_DOC_VERIFY_MAX_ATTEMPTS,
            payload=enriched,
        )

    session = ContinuousOutboundSession(
        rate_limiter=limiter,
        max_total_requests=remaining_attempts,
        max_per_issuer_requests=remaining_attempts,
        issuers=issuers,
        allow_test_mode=allow_test_mode,
        cohort_send_guard=_guard_send,
        pre_send_reserve_hook=_reserve_attempt,
    )
    session.current_issuer = BRKB_DOC_VERIFY_TICKER
    session.current_trial_id = grant_id
    session.current_slot_id = SCOPE_BRKB_DOC_VERIFY
    session.headers.update({
        "User-Agent": ua,
        "Accept": "application/xml, text/xml, text/plain",
    })

    results: List[Dict[str, Any]] = []
    cap_exhausted = remaining_attempts <= 0

    for acc in target_accessions:
        url = BRKB_DOC_VERIFY_TARGETS[acc]
        if cap_exhausted or session.total_transmissions >= remaining_attempts:
            cap_exhausted = True
            results.append({
                "accession_number": acc,
                "url": url,
                "verified": False,
                "fetch_outcome": "UNVERIFIED_BUDGET_CAP_REACHED",
                "http_status": None,
                "issuer_cik": None,
                "issuer_symbol": None,
                "reporting_owner_ciks": [],
                "xml_sha256": None,
                "third_party_issuer": None,
            })
            continue

        try:
            resp = session.get(url, timeout=15, allow_redirects=False)
        except Exception as exc:
            err_msg = str(exc)
            outcome = (
                "UNVERIFIED_BUDGET_CAP_REACHED"
                if ("BUDGET_EXHAUSTED" in err_msg or "CYCLE_BUDGET_EXCEEDED" in err_msg)
                else f"UNVERIFIED_FETCH_ERROR: {err_msg}"
            )
            if "BUDGET_EXHAUSTED" in err_msg or "CYCLE_BUDGET_EXCEEDED" in err_msg:
                cap_exhausted = True
            results.append({
                "accession_number": acc,
                "url": url,
                "verified": False,
                "fetch_outcome": outcome,
                "http_status": None,
                "issuer_cik": None,
                "issuer_symbol": None,
                "reporting_owner_ciks": [],
                "xml_sha256": None,
                "third_party_issuer": None,
            })
            continue

        if 300 <= resp.status_code < 400:
            results.append({
                "accession_number": acc,
                "url": url,
                "verified": False,
                "fetch_outcome": f"REDIRECT_BLOCKED_{resp.status_code}",
                "http_status": int(resp.status_code),
                "issuer_cik": None,
                "issuer_symbol": None,
                "reporting_owner_ciks": [],
                "xml_sha256": None,
                "third_party_issuer": None,
            })
            continue

        if resp.status_code != 200 or not resp.text:
            results.append({
                "accession_number": acc,
                "url": url,
                "verified": False,
                "fetch_outcome": f"HTTP_{resp.status_code}",
                "http_status": int(resp.status_code),
                "issuer_cik": None,
                "issuer_symbol": None,
                "reporting_owner_ciks": [],
                "xml_sha256": None,
                "third_party_issuer": None,
            })
            continue

        xml_bytes = resp.content if isinstance(resp.content, (bytes, bytearray)) else resp.text.encode("utf-8")
        xml_sha256 = hashlib.sha256(xml_bytes).hexdigest()
        try:
            meta = _extract_xml_metadata(resp.text)
        except Exception as parse_exc:
            results.append({
                "accession_number": acc,
                "url": url,
                "verified": False,
                "fetch_outcome": f"UNVERIFIED_XML_INVALID: {parse_exc}",
                "http_status": int(resp.status_code),
                "issuer_cik": None,
                "issuer_symbol": None,
                "reporting_owner_ciks": [],
                "xml_sha256": xml_sha256,
                "third_party_issuer": None,
            })
            continue

        results.append({
            "accession_number": acc,
            "url": url,
            "verified": True,
            "fetch_outcome": "FETCHED_AND_INSPECTED",
            "http_status": int(resp.status_code),
            "issuer_cik": meta["issuer_cik"],
            "issuer_name": meta["issuer_name"],
            "issuer_symbol": meta["issuer_symbol"],
            "reporting_owner_ciks": meta["reporting_owner_ciks"],
            "xml_sha256": xml_sha256,
            "third_party_issuer": meta["issuer_cik"] != BRKB_DOC_VERIFY_CIK,
        })

    return {
        "scope": SCOPE_BRKB_DOC_VERIFY,
        "budget_key": budget_key,
        "grant_id": grant_id,
        "release_sha": release_sha,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "max_attempts": BRKB_DOC_VERIFY_MAX_ATTEMPTS,
        "attempts_used_prior": attempts_used_prior,
        "attempts_used_run": session.total_transmissions,
        "attempts_used_total": attempts_used_prior + session.total_transmissions,
        "verified_count": sum(1 for r in results if r["verified"]),
        "unverified_count": sum(1 for r in results if not r["verified"]),
        "results": results,
    }
