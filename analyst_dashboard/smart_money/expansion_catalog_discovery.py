"""One-shot read-only SEC catalog discovery for the 2-CIK expansion batch.

Bound to UB-ARX-EXPANSION-500-20261108 and exactly two CIKs:
- 0001754301 (FOX / FOXA)
- 0001564708 (NWS / NWSA)

Reuses ContinuousOutboundSession for wire-level accounting of discovery,
pagination, redirects, and retries. Makes zero writes to form4_raw_filings,
form4_parsed_transactions, sm_source_availability_ledger, sm_source_gaps,
sm_reconciliation_receipts, or scanner_snapshots.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import urlsplit

from analyst_dashboard.data.sec_edgar_fetcher import SecRateLimiter, get_sec_user_agent
from analyst_dashboard.smart_money.continuous_authorization import (
    EXPANSION_APPROVED_MANIFEST_ALLOWLIST_SHA256S,
    EXPANSION_DISCOVERY_ALIAS_PAIRS,
    EXPANSION_DISCOVERY_ALLOWLIST_SHA256,
    EXPANSION_DISCOVERY_CIKS,
    EXPANSION_DISCOVERY_UNIVERSE_ID,
    EXPANSION_HOLDBACK_CUTOFFS,
    EXPANSION_HOLDBACK_REENUMERATION_BINDING_SHA256,
    EXPANSION_HOLDBACK_SECONDS,
    EXPANSION_MANIFEST_DISCOVERY_MAX_PER_CIK_ATTEMPTS,
    SCOPE_EXPANSION_CATALOG_DISCOVERY,
    SCOPE_EXPANSION_HOLDBACK_REENUMERATION,
    SCOPE_EXPANSION_MANIFEST_DISCOVERY,
    SCOPE_EXPANSION_MANIFEST_HOLDBACK_REENUMERATION,
    manifest_discovery_max_total,
    parse_discovery_caps,
    require_continuous_authorization,
    resolve_release_identity,
)
from analyst_dashboard.smart_money.continuous_pipeline import ContinuousOutboundSession
from analyst_dashboard.smart_money.storage.postgres_repository import PostgresSmartMoneyRepository

_SAFE_PAGE_NAME_TEMPLATE = r"^CIK{cik}-submissions-[0-9]{{3,}}\.json$"
_CIK_IN_PATH = re.compile(r"CIK([0-9]{10})", re.IGNORECASE)
_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})

EXPANSION_DISCOVERY_BUDGET_KEY = (
    f"{SCOPE_EXPANSION_CATALOG_DISCOVERY}:{EXPANSION_DISCOVERY_UNIVERSE_ID}:{EXPANSION_DISCOVERY_ALLOWLIST_SHA256}"
)
EXPANSION_HOLDBACK_BUDGET_KEY = (
    f"{SCOPE_EXPANSION_HOLDBACK_REENUMERATION}:{EXPANSION_DISCOVERY_UNIVERSE_ID}:{EXPANSION_HOLDBACK_REENUMERATION_BINDING_SHA256}"
)


def _extract_form4_entries(block: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract Form 4 and 4/A accession metadata from an SEC submissions filings block."""
    forms = block.get("form") or []
    accessions = block.get("accessionNumber") or []
    filing_dates = block.get("filingDate") or []
    acceptance_dts = block.get("acceptanceDateTime") or []
    primary_docs = block.get("primaryDocument") or []
    out: List[Dict[str, Any]] = []
    for idx, form_type in enumerate(forms):
        if form_type not in ("4", "4/A"):
            continue
        acc = accessions[idx] if idx < len(accessions) else None
        if not acc:
            continue
        out.append({
            "accession_number": str(acc),
            "form": str(form_type),
            "filing_date": filing_dates[idx] if idx < len(filing_dates) else None,
            "acceptance_datetime": acceptance_dts[idx] if idx < len(acceptance_dts) else None,
            "primary_document": primary_docs[idx] if idx < len(primary_docs) else None,
        })
    return out


def _validate_sec_submissions_url(url: str, *, expected_cik: Optional[str] = None) -> None:
    """Ensure discovery, pagination, and redirect URLs stay on https://data.sec.gov/submissions/ for the active CIK."""
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname != "data.sec.gov" or not parsed.path.startswith("/submissions/"):
        raise RuntimeError(f"CATALOG_DISCOVERY_URL_OUT_OF_SCOPE: {url}")
    if expected_cik is not None:
        norm_cik = str(expected_cik).strip().zfill(10)
        filename = parsed.path[len("/submissions/"):]
        if "/" in filename or not filename.endswith(".json"):
            raise RuntimeError(f"CATALOG_DISCOVERY_URL_OUT_OF_SCOPE: {url}")
        cik_matches = _CIK_IN_PATH.findall(filename)
        if not cik_matches or any(m.zfill(10) != norm_cik for m in cik_matches):
            raise RuntimeError(f"CATALOG_DISCOVERY_CIK_OUT_OF_SCOPE: {url} (expected CIK {norm_cik})")


def _fetch_with_retry(
    session: ContinuousOutboundSession,
    url: str,
    *,
    expected_cik: str,
    max_retries_per_url: int = 1,
) -> Any:
    """Fetch an SEC catalog URL via ContinuousOutboundSession, counting retries at the wire boundary."""
    _validate_sec_submissions_url(url, expected_cik=expected_cik)
    last_resp = None
    for attempt in range(max_retries_per_url + 1):
        resp = session.get(url, timeout=15, allow_redirects=True)
        last_resp = resp
        if int(resp.status_code) not in _RETRYABLE_STATUSES or attempt >= max_retries_per_url:
            return resp
    return last_resp


def _parse_utc_ts(raw: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp or YYYY-MM-DD date string into UTC datetime."""
    if not raw:
        return None
    s = str(raw).strip()
    if not s:
        return None
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        return datetime.fromisoformat(s + "T00:00:00+00:00")
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def build_90d_form4_inventory(
    discovery_result: Dict[str, Any],
    *,
    window_days: int = 90,
    cutoff_overrides: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Build a deduplicated 90-day Form 4/4-A inventory from retained catalog discovery entries."""
    run_cutoff = _parse_utc_ts(discovery_result.get("completed_at"))
    if run_cutoff is None:
        raise ValueError("Discovery result missing completed_at cutoff")
    run_start = run_cutoff - timedelta(days=window_days)

    per_cik: List[Dict[str, Any]] = []
    for cik_res in discovery_result.get("cik_results") or []:
        cik = str(cik_res.get("cik") or "").zfill(10)
        obs_cutoff = (
            _parse_utc_ts((cutoff_overrides or {}).get(cik))
            or _parse_utc_ts(cik_res.get("observed_at_utc"))
            or run_cutoff
        )
        obs_start = obs_cutoff - timedelta(days=window_days)

        deduped: Dict[str, Dict[str, Any]] = {}
        for entry in cik_res.get("form4_entries") or []:
            acc = str(entry.get("accession_number") or "").strip()
            if not acc:
                continue
            ev_ts = _parse_utc_ts(entry.get("acceptance_datetime")) or _parse_utc_ts(entry.get("filing_date"))
            if ev_ts is None or ev_ts < obs_start or ev_ts > obs_cutoff:
                continue
            if acc not in deduped:
                deduped[acc] = dict(entry)

        entries_90d = sorted(
            deduped.values(),
            key=lambda e: (str(e.get("acceptance_datetime") or e.get("filing_date") or ""), str(e.get("accession_number") or "")),
            reverse=True,
        )
        for entry in entries_90d:
            if str(entry.get("form") or "").upper() == "4/A":
                entry["amendment_link_status"] = "UNRESOLVED_REQUIRES_FILING_RETRIEVAL"
                entry["amendment_target_accession"] = None
        amendments = [e for e in entries_90d if str(e.get("form") or "").upper() == "4/A"]
        originals = [e for e in entries_90d if str(e.get("form") or "").upper() == "4"]
        is_complete = bool(cik_res.get("pagination_exhausted")) and cik_res.get("discovery_status") == "COMPLETE"
        per_cik.append({
            "cik": cik,
            "primary_ticker": cik_res.get("primary_ticker"),
            "covered_tickers": cik_res.get("covered_tickers") or [],
            "inventory_status": "COMPLETE" if is_complete else "INCOMPLETE_PAGINATION",
            "pagination_exhausted": bool(cik_res.get("pagination_exhausted")),
            "window_start_utc": obs_start.isoformat(),
            "cutoff_utc": obs_cutoff.isoformat(),
            "total_90d_count": len(entries_90d),
            "form4_count": len(originals),
            "form4a_count": len(amendments),
            "amendment_accessions": [e["accession_number"] for e in amendments],
            "unresolved_amendment_accessions": [e["accession_number"] for e in amendments],
            "entries": entries_90d,
        })

    all_complete = bool(per_cik) and all(item["inventory_status"] == "COMPLETE" for item in per_cik)
    return {
        "inventory_status": "COMPLETE" if all_complete else "INCOMPLETE_PAGINATION",
        "window_days": window_days,
        "window_start_utc": run_start.isoformat(),
        "cutoff_utc": run_cutoff.isoformat(),
        "total_90d_count": sum(item["total_90d_count"] for item in per_cik),
        "per_cik": per_cik,
    }


def load_and_verify_discovery_manifest(manifest_path: str | Path) -> Dict[str, Any]:
    """Load an expansion discovery manifest and fail closed if SHA-256 or CIK membership is invalid."""
    raw = json.loads(Path(manifest_path).read_text())
    if raw.get("universe_id") != EXPANSION_DISCOVERY_UNIVERSE_ID:
        raise RuntimeError("DISCOVERY_MANIFEST_UNIVERSE_MISMATCH")
    items = raw.get("issuers") or []
    if not items:
        raise RuntimeError("DISCOVERY_MANIFEST_EMPTY")
    issuers: List[Dict[str, str]] = []
    issuer_ciks: Dict[str, str] = {}
    seen_ciks: set[str] = set()
    for item in items:
        t = str(item.get("ticker") or "").strip().upper()
        raw_c = str(item.get("cik") or "").strip()
        if not t or not raw_c.isdigit():
            raise RuntimeError("DISCOVERY_MANIFEST_TAMPERED")
        c = raw_c.zfill(10)
        if c in seen_ciks or t in issuer_ciks:
            raise RuntimeError("DISCOVERY_MANIFEST_TAMPERED")
        seen_ciks.add(c)
        issuer_ciks[t] = c
        issuers.append({"cik": c, "ticker": t})
    computed_sha = hashlib.sha256(
        json.dumps(issuers, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    declared_sha = str(raw.get("allowlist_sha256") or "").strip().lower()
    if computed_sha != declared_sha or computed_sha not in EXPANSION_APPROVED_MANIFEST_ALLOWLIST_SHA256S:
        raise RuntimeError("DISCOVERY_MANIFEST_TAMPERED")
    return {
        "manifest": raw,
        "issuers": issuers,
        "issuer_ciks": issuer_ciks,
        "allowlist_sha256": computed_sha,
    }


def _execute_catalog_discovery_loop(
    *,
    active_scope: str,
    budget_key: str,
    allowlist_sha256: str,
    issuer_ciks: Dict[str, str],
    per_cik_cap: int,
    total_cap: int,
    repository: Optional[Any],
    dsn: Optional[str],
    rate_limiter: Optional[Any],
    allow_test_mode: bool,
    session_factory: Optional[Any],
    max_retries_per_url: int,
    now: Optional[datetime],
) -> Dict[str, Any]:
    issuers: List[Dict[str, str]] = [
        {"ticker": ticker, "cik": cik}
        for ticker, cik in issuer_ciks.items()
    ]
    require_continuous_authorization(issuers=issuers, now=now)

    ua = get_sec_user_agent()
    if not ua:
        raise RuntimeError("SEC_USER_AGENT_INVALID")

    repo = repository or PostgresSmartMoneyRepository(dsn=dsn)
    grant_id = os.environ.get("ARX_CONTINUOUS_AUTH_ID", "")
    release_sha = resolve_release_identity()

    prior_by_issuer: Dict[str, int] = (
        dict(repo.count_catalog_discovery_attempts_by_issuer(budget_key))
        if hasattr(repo, "count_catalog_discovery_attempts_by_issuer")
        else {}
    )
    prior_used = max(
        int(repo.count_catalog_discovery_attempts(budget_key)),
        sum(prior_by_issuer.values()),
    )
    remaining_total = max(0, total_cap - prior_used)

    limiter = rate_limiter or SecRateLimiter(max_per_second=5.0)
    if hasattr(limiter, "max_per_second") and float(limiter.max_per_second) > 5.0:
        limiter = SecRateLimiter(max_per_second=5.0)

    def _guard_send() -> None:
        if os.environ.get("ARX_EMERGENCY_STOP_ACTIVE", "").strip().upper() in ("TRUE", "1", "YES"):
            raise RuntimeError("EMERGENCY_STOP_ACTIVE")
        require_continuous_authorization(issuers=issuers, now=now)

    def _reserve_attempt(ev: Dict[str, Any]) -> None:
        active_ticker = str(session.current_issuer or "").upper().strip()
        active_cik = issuer_ciks.get(active_ticker)
        _validate_sec_submissions_url(str(ev.get("url") or ""), expected_cik=active_cik)
        enriched = {
            **ev,
            "scope": active_scope,
            "universe_id": EXPANSION_DISCOVERY_UNIVERSE_ID,
            "grant_id": grant_id,
            "release_sha": release_sha,
            "discovery_budget_key": budget_key,
        }
        repo.reserve_catalog_discovery_attempt(
            budget_key=budget_key,
            grant_id=grant_id,
            max_attempts=total_cap,
            payload=enriched,
        )

    session_cls = session_factory or ContinuousOutboundSession
    session = session_cls(
        rate_limiter=limiter,
        max_total_requests=remaining_total,
        max_per_issuer_requests=per_cik_cap,
        issuers=issuers,
        allow_test_mode=allow_test_mode,
        cohort_send_guard=_guard_send,
        pre_send_reserve_hook=_reserve_attempt,
    )
    session.current_trial_id = grant_id
    session.current_slot_id = active_scope
    session.headers.update({
        "User-Agent": ua,
        "Accept": "application/json",
    })

    cik_results: List[Dict[str, Any]] = []
    for ticker, cik in issuer_ciks.items():
        session.set_current_issuer(ticker)
        prior_for_cik = int(prior_by_issuer.get(ticker, 0))
        session.issuer_transmissions[ticker] = prior_for_cik
        aliases = list(EXPANSION_DISCOVERY_ALIAS_PAIRS.get(cik, (ticker,)))
        catalog_url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        discovered_entries: List[Dict[str, Any]] = []
        pages_fetched: List[str] = []
        remaining_pages: List[str] = []
        pagination_exhausted = False
        discovery_status = "PENDING"
        incomplete_reason: Optional[str] = None
        http_status: Optional[int] = None

        if session.issuer_transmissions.get(ticker, 0) >= per_cik_cap or session.total_transmissions >= remaining_total:
            discovery_status = "INCOMPLETE_BUDGET_EXHAUSTED"
            incomplete_reason = (
                "PER_CIK_BUDGET_EXHAUSTED"
                if session.issuer_transmissions.get(ticker, 0) >= per_cik_cap
                else "TOTAL_BUDGET_EXHAUSTED"
            )
        else:
            try:
                resp = _fetch_with_retry(session, catalog_url, expected_cik=cik, max_retries_per_url=max_retries_per_url)
                http_status = int(resp.status_code)
                if http_status != 200:
                    discovery_status = "INCOMPLETE_HTTP_ERROR"
                    incomplete_reason = f"CATALOG_HTTP_{http_status}"
                else:
                    pages_fetched.append(catalog_url)
                    payload = resp.json()
                    filings = payload.get("filings") or {}
                    recent = filings.get("recent") or {}
                    discovered_entries.extend(_extract_form4_entries(recent))

                    page_pattern = re.compile(_SAFE_PAGE_NAME_TEMPLATE.format(cik=re.escape(cik)))
                    overflow_files = [
                        str(f.get("name") or "").strip()
                        for f in (filings.get("files") or [])
                        if isinstance(f, dict) and str(f.get("name") or "").strip()
                    ]
                    for idx, page_name in enumerate(overflow_files):
                        if not page_pattern.fullmatch(page_name):
                            discovery_status = "INCOMPLETE_INVALID_PAGE_NAME"
                            incomplete_reason = f"UNSAFE_PAGE_NAME:{page_name}"
                            remaining_pages = overflow_files[idx:]
                            break
                        if (
                            session.issuer_transmissions.get(ticker, 0) >= per_cik_cap
                            or session.total_transmissions >= remaining_total
                        ):
                            discovery_status = "INCOMPLETE_BUDGET_EXHAUSTED"
                            incomplete_reason = (
                                "PER_CIK_BUDGET_EXHAUSTED"
                                if session.issuer_transmissions.get(ticker, 0) >= per_cik_cap
                                else "TOTAL_BUDGET_EXHAUSTED"
                            )
                            remaining_pages = overflow_files[idx:]
                            break

                        page_url = f"https://data.sec.gov/submissions/{page_name}"
                        try:
                            p_resp = _fetch_with_retry(
                                session,
                                page_url,
                                expected_cik=cik,
                                max_retries_per_url=max_retries_per_url,
                            )
                        except Exception as exc:
                            err_msg = str(exc)
                            if "BUDGET_EXCEEDED" in err_msg or "BUDGET_EXHAUSTED" in err_msg:
                                discovery_status = "INCOMPLETE_BUDGET_EXHAUSTED"
                                incomplete_reason = (
                                    "PER_CIK_BUDGET_EXHAUSTED"
                                    if "ISSUER_BUDGET_EXCEEDED" in err_msg
                                    else "TOTAL_BUDGET_EXHAUSTED"
                                )
                                remaining_pages = overflow_files[idx:]
                                break
                            raise
                        if int(p_resp.status_code) != 200:
                            discovery_status = "INCOMPLETE_HTTP_ERROR"
                            incomplete_reason = f"PAGE_HTTP_{p_resp.status_code}"
                            remaining_pages = overflow_files[idx:]
                            break
                        pages_fetched.append(page_url)
                        discovered_entries.extend(_extract_form4_entries(p_resp.json()))
                    else:
                        pagination_exhausted = True
                        discovery_status = "COMPLETE"
            except Exception as exc:
                err_msg = str(exc)
                if "BUDGET_EXCEEDED" in err_msg or "BUDGET_EXHAUSTED" in err_msg:
                    discovery_status = "INCOMPLETE_BUDGET_EXHAUSTED"
                    incomplete_reason = (
                        "PER_CIK_BUDGET_EXHAUSTED"
                        if "ISSUER_BUDGET_EXCEEDED" in err_msg
                        else "TOTAL_BUDGET_EXHAUSTED"
                    )
                else:
                    discovery_status = "INCOMPLETE_ERROR"
                    incomplete_reason = err_msg

        seen_acc: set[str] = set()
        unique_entries: List[Dict[str, Any]] = []
        for entry in discovered_entries:
            acc = entry["accession_number"]
            if acc not in seen_acc:
                seen_acc.add(acc)
                unique_entries.append(entry)

        issuer_logs = [e for e in session.transmission_log if e.get("issuer") == ticker and e.get("response_end_utc")]
        observed_at_utc = issuer_logs[-1]["response_end_utc"] if issuer_logs else datetime.now(timezone.utc).isoformat()
        cumulative_for_cik = session.issuer_transmissions.get(ticker, prior_for_cik)
        run_for_cik = max(0, cumulative_for_cik - prior_for_cik)

        cik_results.append({
            "cik": cik,
            "primary_ticker": ticker,
            "covered_tickers": aliases,
            "catalog_url": catalog_url,
            "observed_at_utc": observed_at_utc,
            "http_status": http_status,
            "discovery_status": discovery_status,
            "pagination_exhausted": pagination_exhausted,
            "incomplete_reason": incomplete_reason,
            "pages_fetched_count": len(pages_fetched),
            "remaining_pagination_files": remaining_pages,
            "form4_count": len(unique_entries),
            "form4_accessions": [e["accession_number"] for e in unique_entries],
            "form4_entries": unique_entries,
            "prior_wire_requests_used": prior_for_cik,
            "wire_requests_used": run_for_cik,
            "cumulative_wire_requests_cik": cumulative_for_cik,
        })

    all_complete = all(r["discovery_status"] == "COMPLETE" and r["pagination_exhausted"] for r in cik_results)
    overall_status = "COMPLETE" if all_complete else "INCOMPLETE_BUDGET_EXHAUSTED" if any(
        r["discovery_status"] == "INCOMPLETE_BUDGET_EXHAUSTED" for r in cik_results
    ) else "INCOMPLETE"

    summary = {
        "scope": active_scope,
        "budget_key": budget_key,
        "universe_id": EXPANSION_DISCOVERY_UNIVERSE_ID,
        "allowlist_sha256": allowlist_sha256,
        "grant_id": grant_id,
        "release_sha": release_sha,
        "overall_status": overall_status,
        "per_cik_cap": per_cik_cap,
        "total_cap": total_cap,
        "prior_attempts_used": prior_used,
        "total_wire_requests_this_run": session.total_transmissions,
        "cumulative_wire_requests": prior_used + session.total_transmissions,
        "cik_results": cik_results,
        "transmission_log": session.transmission_log,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    return summary


def run_expansion_catalog_discovery(
    *,
    repository: Optional[Any] = None,
    dsn: Optional[str] = None,
    rate_limiter: Optional[Any] = None,
    allow_test_mode: bool = False,
    session_factory: Optional[Any] = None,
    max_retries_per_url: int = 1,
    budget_key: Optional[str] = None,
    scope_override: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Execute one-shot read-only SEC catalog discovery for FOX/FOXA and NWS/NWSA."""
    if os.environ.get("ARX_EMERGENCY_STOP_ACTIVE", "").strip().upper() in ("TRUE", "1", "YES"):
        raise RuntimeError("EMERGENCY_STOP_ACTIVE")

    active_scope = scope_override or SCOPE_EXPANSION_CATALOG_DISCOVERY
    if active_scope not in (SCOPE_EXPANSION_CATALOG_DISCOVERY, SCOPE_EXPANSION_HOLDBACK_REENUMERATION):
        raise RuntimeError("CONTINUOUS_AUTH_SCOPE_MISMATCH")
    if os.environ.get("ARX_CONTINUOUS_AUTH_SCOPE") != active_scope:
        raise RuntimeError("CONTINUOUS_AUTH_SCOPE_MISMATCH")

    expected_budget_key = (
        EXPANSION_HOLDBACK_BUDGET_KEY
        if active_scope == SCOPE_EXPANSION_HOLDBACK_REENUMERATION
        else EXPANSION_DISCOVERY_BUDGET_KEY
    )
    if budget_key is not None and budget_key != expected_budget_key:
        raise RuntimeError("DISCOVERY_BUDGET_KEY_MISMATCH")

    per_cik_cap, total_cap = parse_discovery_caps()
    return _execute_catalog_discovery_loop(
        active_scope=active_scope,
        budget_key=expected_budget_key,
        allowlist_sha256=EXPANSION_DISCOVERY_ALLOWLIST_SHA256,
        issuer_ciks=EXPANSION_DISCOVERY_CIKS,
        per_cik_cap=per_cik_cap,
        total_cap=total_cap,
        repository=repository,
        dsn=dsn,
        rate_limiter=rate_limiter,
        allow_test_mode=allow_test_mode,
        session_factory=session_factory,
        max_retries_per_url=max_retries_per_url,
        now=now,
    )


def run_expansion_manifest_discovery(
    *,
    manifest_path: str | Path,
    repository: Optional[Any] = None,
    dsn: Optional[str] = None,
    rate_limiter: Optional[Any] = None,
    allow_test_mode: bool = False,
    session_factory: Optional[Any] = None,
    max_retries_per_url: int = 1,
    scope_override: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Execute bounded, manifest-bound SEC catalog discovery for an approved expansion batch."""
    if os.environ.get("ARX_EMERGENCY_STOP_ACTIVE", "").strip().upper() in ("TRUE", "1", "YES"):
        raise RuntimeError("EMERGENCY_STOP_ACTIVE")
    active_scope = scope_override or SCOPE_EXPANSION_MANIFEST_DISCOVERY
    if active_scope not in (SCOPE_EXPANSION_MANIFEST_DISCOVERY, SCOPE_EXPANSION_MANIFEST_HOLDBACK_REENUMERATION):
        raise RuntimeError("CONTINUOUS_AUTH_SCOPE_MISMATCH")
    if os.environ.get("ARX_CONTINUOUS_AUTH_SCOPE") != active_scope:
        raise RuntimeError("CONTINUOUS_AUTH_SCOPE_MISMATCH")

    loaded = load_and_verify_discovery_manifest(manifest_path)
    allowlist_sha = loaded["allowlist_sha256"]
    per_cik_cap, total_cap = parse_discovery_caps(
        max_per_cik=EXPANSION_MANIFEST_DISCOVERY_MAX_PER_CIK_ATTEMPTS,
        max_total=manifest_discovery_max_total(allowlist_sha),
    )
    budget_key = f"{active_scope}:{EXPANSION_DISCOVERY_UNIVERSE_ID}:{allowlist_sha}"
    result = _execute_catalog_discovery_loop(
        active_scope=active_scope,
        budget_key=budget_key,
        allowlist_sha256=allowlist_sha,
        issuer_ciks=loaded["issuer_ciks"],
        per_cik_cap=per_cik_cap,
        total_cap=total_cap,
        repository=repository,
        dsn=dsn,
        rate_limiter=rate_limiter,
        allow_test_mode=allow_test_mode,
        session_factory=session_factory,
        max_retries_per_url=max_retries_per_url,
        now=now,
    )
    if loaded["manifest"].get("review_window") is not None:
        result["review_window"] = loaded["manifest"]["review_window"]
    return result


def run_expansion_holdback_reenumeration(
    *,
    manifest_path: str,
    repository: Optional[Any] = None,
    dsn: Optional[str] = None,
    rate_limiter: Optional[Any] = None,
    allow_test_mode: bool = False,
    session_factory: Optional[Any] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Run bounded post-holdback SEC catalog re-enumeration and compare exact cutoff accession sets.

    Does not publish receipts or advance watermarks. Leaves certification PENDING if
    pagination is incomplete or any issuer's accession set changed at its original cutoff.
    """
    from analyst_dashboard.smart_money.expansion_manifest_retrieval import load_and_verify_retrieval_manifest

    if os.environ.get("ARX_EMERGENCY_STOP_ACTIVE", "").strip().upper() in ("TRUE", "1", "YES"):
        raise RuntimeError("EMERGENCY_STOP_ACTIVE")

    issuers: List[Dict[str, str]] = [
        {"ticker": ticker, "cik": cik}
        for ticker, cik in EXPANSION_DISCOVERY_CIKS.items()
    ]
    require_continuous_authorization(issuers=issuers, now=now)

    current_utc = now or datetime.now(timezone.utc)
    if current_utc.tzinfo is None:
        raise RuntimeError("HOLDBACK_CLOCK_INVALID")
    for cik, cutoff_iso in EXPANSION_HOLDBACK_CUTOFFS.items():
        cutoff_dt = _parse_utc_ts(cutoff_iso)
        if cutoff_dt is None or current_utc < cutoff_dt + timedelta(seconds=EXPANSION_HOLDBACK_SECONDS):
            raise RuntimeError(f"HOLDBACK_WINDOW_NOT_ELAPSED: {cik}")

    loaded = load_and_verify_retrieval_manifest(manifest_path)
    expected_by_cik: Dict[str, set[str]] = {cik: set() for cik in EXPANSION_DISCOVERY_CIKS.values()}
    for t in loaded["targets"]:
        expected_by_cik[str(t["cik"]).zfill(10)].add(str(t["accession_number"]).strip())

    discovery = run_expansion_catalog_discovery(
        repository=repository,
        dsn=dsn,
        rate_limiter=rate_limiter,
        allow_test_mode=allow_test_mode,
        session_factory=session_factory,
        budget_key=EXPANSION_HOLDBACK_BUDGET_KEY,
        scope_override=SCOPE_EXPANSION_HOLDBACK_REENUMERATION,
        now=now,
    )
    inventory_90d = build_90d_form4_inventory(discovery, cutoff_overrides=EXPANSION_HOLDBACK_CUTOFFS)
    inv_by_cik = {item["cik"]: item for item in inventory_90d["per_cik"]}

    issuer_comparisons: Dict[str, Dict[str, Any]] = {}
    for ticker, cik in EXPANSION_DISCOVERY_CIKS.items():
        inv_item = inv_by_cik.get(cik) or {}
        observed_set = {str(e["accession_number"]).strip() for e in (inv_item.get("entries") or [])}
        expected_set = expected_by_cik[cik]
        added = sorted(observed_set - expected_set)
        missing = sorted(expected_set - observed_set)
        pagination_ok = bool(inv_item.get("pagination_exhausted")) and inv_item.get("inventory_status") == "COMPLETE"
        reasons: List[str] = []
        if not pagination_ok:
            reasons.append("PAGINATION_INCOMPLETE")
        if added or missing:
            reasons.append("INVENTORY_CHANGED")
        eligible = pagination_ok and not added and not missing
        issuer_comparisons[ticker] = {
            "cik": cik,
            "ticker": ticker,
            "cutoff_utc": EXPANSION_HOLDBACK_CUTOFFS[cik],
            "expected_count": len(expected_set),
            "observed_count": len(observed_set),
            "pagination_exhausted": pagination_ok,
            "added_accessions": added,
            "missing_accessions": missing,
            "stable": eligible,
            "certification_status": "ELIGIBLE" if eligible else "PENDING",
            "pending_reasons": reasons,
        }

    all_eligible = all(v["certification_status"] == "ELIGIBLE" for v in issuer_comparisons.values())
    return {
        "scope": SCOPE_EXPANSION_HOLDBACK_REENUMERATION,
        "budget_key": EXPANSION_HOLDBACK_BUDGET_KEY,
        "binding_sha256": EXPANSION_HOLDBACK_REENUMERATION_BINDING_SHA256,
        "holdback_seconds": EXPANSION_HOLDBACK_SECONDS,
        "evaluated_at_utc": current_utc.isoformat(),
        "certification_status": "ELIGIBLE" if all_eligible else "PENDING",
        "eligible_for_certification": all_eligible,
        "issuer_comparisons": issuer_comparisons,
        "discovery": discovery,
        "inventory_90d": inventory_90d,
    }


def run_manifest_holdback_reenumeration(
    *,
    manifest_path: str | Path,
    initial_discovery_result: Optional[Dict[str, Any]] = None,
    repository: Optional[Any] = None,
    dsn: Optional[str] = None,
    rate_limiter: Optional[Any] = None,
    allow_test_mode: bool = False,
    session_factory: Optional[Any] = None,
    max_retries_per_url: int = 1,
    scope_override: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Run manifest-bound post-holdback catalog re-enumeration and compare exact cutoff accessions.

    Reuses ``run_expansion_manifest_discovery``. When ``initial_discovery_result`` is provided,
    binds each CIK's exact accession set, 90-day review window, and ``observed_at_utc`` to that
    recorded initial run and defaults to ``EXPANSION_MANIFEST_HOLDBACK_REENUMERATION`` so replay
    has its own auditable budget. Leaves certification ``PENDING`` if any issuer fails.
    """
    if os.environ.get("ARX_EMERGENCY_STOP_ACTIVE", "").strip().upper() in ("TRUE", "1", "YES"):
        raise RuntimeError("EMERGENCY_STOP_ACTIVE")

    loaded = load_and_verify_discovery_manifest(manifest_path)
    manifest = loaded["manifest"]
    allowlist_sha = loaded["allowlist_sha256"]
    current_utc = now or datetime.now(timezone.utc)
    if current_utc.tzinfo is None:
        raise RuntimeError("HOLDBACK_CLOCK_INVALID")

    expected_by_cik: Dict[str, set[str]] = {}
    window_start_by_cik: Dict[str, str] = {}
    cutoff_overrides: Dict[str, str] = {}
    holdback_start_by_cik: Dict[str, str] = {}
    earliest_by_cik: Dict[str, datetime] = {}

    if initial_discovery_result is not None:
        review_window = manifest.get("review_window") or {}
        window_days = int(review_window.get("window_days") or 90)
        init_by_cik = {
            str(r.get("cik") or "").zfill(10): r
            for r in (initial_discovery_result.get("cik_results") or [])
        }
        for ticker, cik in loaded["issuer_ciks"].items():
            init_res = init_by_cik.get(cik)
            if not init_res:
                raise RuntimeError(f"INITIAL_DISCOVERY_EVIDENCE_MISSING: {ticker} ({cik})")
            if not bool(init_res.get("pagination_exhausted")) or init_res.get("discovery_status") != "COMPLETE":
                raise RuntimeError(f"INITIAL_DISCOVERY_INCOMPLETE: {ticker} ({cik})")
            obs_iso = str(init_res.get("observed_at_utc") or "").strip()
            obs_dt = _parse_utc_ts(obs_iso)
            if obs_dt is None:
                raise RuntimeError(f"INITIAL_DISCOVERY_EVIDENCE_MISSING: {ticker} ({cik}) observed_at_utc")
            earliest_dt = obs_dt + timedelta(seconds=EXPANSION_HOLDBACK_SECONDS)
            if current_utc < earliest_dt:
                raise RuntimeError(f"HOLDBACK_WINDOW_NOT_ELAPSED: {cik}")
            holdback_start_by_cik[cik] = obs_iso
            cutoff_overrides[cik] = obs_iso
            earliest_by_cik[cik] = earliest_dt

        init_inv = build_90d_form4_inventory(
            initial_discovery_result,
            window_days=window_days,
            cutoff_overrides=cutoff_overrides,
        )
        init_inv_by_cik = {item["cik"]: item for item in init_inv["per_cik"]}
        for cik in loaded["issuer_ciks"].values():
            item = init_inv_by_cik.get(cik) or {}
            expected_by_cik[cik] = {str(e["accession_number"]).strip() for e in (item.get("entries") or [])}
            window_start_by_cik[cik] = str(item.get("window_start_utc") or "")
        active_scope = scope_override or SCOPE_EXPANSION_MANIFEST_HOLDBACK_REENUMERATION
    else:
        review_window = manifest.get("review_window") or {}
        baseline = manifest.get("retained_baseline") or {}
        window_start_iso = str(review_window.get("start_utc") or "").strip()
        window_end_iso = str(review_window.get("end_utc") or "").strip()
        window_days = int(review_window.get("window_days") or 90)
        holdback_start_iso = str(baseline.get("holdback_start_utc") or window_end_iso).strip()
        expected_accessions = [str(a).strip() for a in (baseline.get("expected_accessions") or []) if str(a).strip()]

        if not window_start_iso or not window_end_iso or not expected_accessions:
            raise RuntimeError("MANIFEST_HOLDBACK_ANCHOR_MISSING")
        expected_set = set(expected_accessions)

        holdback_dt = _parse_utc_ts(holdback_start_iso)
        cutoff_dt = _parse_utc_ts(window_end_iso)
        if holdback_dt is None or cutoff_dt is None:
            raise RuntimeError("MANIFEST_HOLDBACK_ANCHOR_INVALID")
        earliest_eligible = max(holdback_dt, cutoff_dt) + timedelta(seconds=EXPANSION_HOLDBACK_SECONDS)
        if current_utc < earliest_eligible:
            raise RuntimeError(f"HOLDBACK_WINDOW_NOT_ELAPSED: {','.join(loaded['issuer_ciks'].values())}")

        for cik in loaded["issuer_ciks"].values():
            expected_by_cik[cik] = set(expected_set)
            window_start_by_cik[cik] = window_start_iso
            cutoff_overrides[cik] = window_end_iso
            holdback_start_by_cik[cik] = holdback_start_iso
            earliest_by_cik[cik] = earliest_eligible
        active_scope = scope_override or SCOPE_EXPANSION_MANIFEST_DISCOVERY

    discovery = run_expansion_manifest_discovery(
        manifest_path=manifest_path,
        repository=repository,
        dsn=dsn,
        rate_limiter=rate_limiter,
        allow_test_mode=allow_test_mode,
        session_factory=session_factory,
        max_retries_per_url=max_retries_per_url,
        scope_override=active_scope,
        now=current_utc,
    )
    inventory_90d = build_90d_form4_inventory(
        discovery,
        window_days=window_days,
        cutoff_overrides=cutoff_overrides,
    )
    inv_by_cik = {item["cik"]: item for item in inventory_90d["per_cik"]}

    issuer_comparisons: Dict[str, Dict[str, Any]] = {}
    for ticker, cik in loaded["issuer_ciks"].items():
        inv_item = inv_by_cik.get(cik) or {}
        observed_set = {str(e["accession_number"]).strip() for e in (inv_item.get("entries") or [])}
        expected_set = expected_by_cik[cik]
        added = sorted(observed_set - expected_set)
        missing = sorted(expected_set - observed_set)
        pagination_ok = bool(inv_item.get("pagination_exhausted")) and inv_item.get("inventory_status") == "COMPLETE"
        reasons: List[str] = []
        if not pagination_ok:
            reasons.append("PAGINATION_INCOMPLETE")
        if added or missing:
            reasons.append("INVENTORY_CHANGED")
        eligible = pagination_ok and not added and not missing
        issuer_comparisons[ticker] = {
            "cik": cik,
            "ticker": ticker,
            "window_start_utc": window_start_by_cik[cik],
            "cutoff_utc": cutoff_overrides[cik],
            "holdback_start_utc": holdback_start_by_cik[cik],
            "earliest_eligible_utc": earliest_by_cik[cik].isoformat(),
            "expected_count": len(expected_set),
            "observed_count": len(observed_set),
            "pagination_exhausted": pagination_ok,
            "added_accessions": added,
            "missing_accessions": missing,
            "stable": eligible,
            "certification_status": "ELIGIBLE" if eligible else "PENDING",
            "pending_reasons": reasons,
        }

    all_eligible = bool(issuer_comparisons) and all(
        v["certification_status"] == "ELIGIBLE" for v in issuer_comparisons.values()
    )
    budget_key = f"{active_scope}:{EXPANSION_DISCOVERY_UNIVERSE_ID}:{allowlist_sha}"
    return {
        "scope": active_scope,
        "budget_key": budget_key,
        "allowlist_sha256": allowlist_sha,
        "holdback_seconds": EXPANSION_HOLDBACK_SECONDS,
        "holdback_start_utc": min(holdback_start_by_cik.values()) if holdback_start_by_cik else None,
        "earliest_eligible_utc": max(earliest_by_cik.values()).isoformat() if earliest_by_cik else None,
        "evaluated_at_utc": current_utc.isoformat(),
        "certification_status": "ELIGIBLE" if all_eligible else "PENDING",
        "eligible_for_certification": all_eligible,
        "issuer_comparisons": issuer_comparisons,
        "discovery": discovery,
        "inventory_90d": inventory_90d,
    }
