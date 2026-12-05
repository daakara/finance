"""Dedicated one-time HISTORICAL_BACKFILL execution path for the 4 missing JPM Form 4s."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import requests

from analyst_dashboard.data.sec_edgar_fetcher import SecRateLimiter, get_sec_user_agent
from analyst_dashboard.smart_money.cohort_catalog import evidence_sha256
from analyst_dashboard.smart_money.continuous_authorization import (
    COHORT_CIKS,
    HISTORICAL_BACKFILL_MAX_ATTEMPTS,
    SCOPE_HISTORICAL_BACKFILL,
    parse_backfill_allowlist,
    require_continuous_authorization,
    resolve_release_identity,
)
from analyst_dashboard.smart_money.continuous_pipeline import (
    ContinuousOutboundSession,
    evaluate_outbound_pacing,
)
from analyst_dashboard.smart_money.form4_parser import Form4XmlParser
from analyst_dashboard.smart_money.storage.backup.containment_gate import BackupAgeContainmentGate
from analyst_dashboard.smart_money.storage.backup.restore_verifier import (
    resolve_cohort_restore_cutoff_utc,
    verify_cohort_restore_prerequisite,
)
from analyst_dashboard.smart_money.storage.config import (
    verify_cohort_backup_destination,
    verify_cohort_database,
)
from analyst_dashboard.smart_money.storage.postgres_repository import PostgresSmartMoneyRepository
from analyst_dashboard.smart_money.storage.postgres_connection import get_connection

logger = logging.getLogger("smart_money.historical_backfill")

JPM_BACKFILL_TICKER = "JPM"
JPM_BACKFILL_CIK = "0000019617"
JPM_BACKFILL_COMPANY_NAME = "JPMORGAN CHASE & CO"
JPM_BACKFILL_UNIVERSE_ID = "UB-US-EQUITIES-20261025-001"
JPM_BACKFILL_MANIFEST_REL = Path("docs/reports/SEC_COHORT_GAP_MANIFEST_2026_12_01.json")
JPM_BACKFILL_MANIFEST_SHA256 = "dcebb1394d2c490e777c0a12675e7997cda2d493af82e3d444923a2e3f50c763"
JPM_BACKFILL_ALLOWLIST_SHA256 = "364395b291a3a8fa18b9fc7e2ffbb09d719b2ce50b3a9b157543497e0cffce5a"
JPM_BACKFILL_ACCESSIONS: Tuple[str, ...] = (
    "0001225208-26-008974",
    "0001225208-26-008051",
    "0001225208-26-008050",
    "0001225208-26-007727",
)
HISTORICAL_BACKFILL_PROVENANCE = "HISTORICAL_BACKFILL"
JPM_BACKFILL_BUDGET_KEY = (
    f"{HISTORICAL_BACKFILL_PROVENANCE}:{JPM_BACKFILL_CIK}:{JPM_BACKFILL_ALLOWLIST_SHA256}"
)
HISTORICAL_BACKFILL_DEFAULT_WATERMARK = datetime(2026, 9, 1, 0, 0, 0, tzinfo=timezone.utc)
_ACCESS_DENIAL_STATUS_CODES = frozenset({401, 403})
_ALLOWLISTED_REQUEST_ID_HEADERS: Tuple[str, ...] = (
    "x-request-id",
    "x-amzn-requestid",
    "cf-ray",
    "x-akamai-request-id",
    "akamai-grn",
)


def _extract_allowlisted_response_metadata(resp: requests.Response) -> Dict[str, Any]:
    """Extract only approved, non-sensitive response metadata (never request headers, cookies, credentials, or raw body)."""
    raw_headers = getattr(resp, "headers", None) or {}
    lower_headers = {str(k).lower(): str(v).strip() for k, v in raw_headers.items() if v is not None}
    meta: Dict[str, Any] = {"status_code": int(resp.status_code)}
    for hdr in _ALLOWLISTED_REQUEST_ID_HEADERS:
        val = lower_headers.get(hdr)
        if val:
            meta["request_id"] = val[:128]
            meta["request_id_header"] = hdr
            break
    for hdr, key in (("server", "server"), ("content-type", "content_type"), ("retry-after", "retry_after")):
        val = lower_headers.get(hdr)
        if val:
            meta[key] = val[:128]
    return meta


def build_backfill_budget_key(cik: str, allowlist: Sequence[str]) -> str:
    """Build stable budget key HISTORICAL_BACKFILL:<cik>:<allowlist_sha256>."""
    allowlist_sha = hashlib.sha256(
        json.dumps(list(allowlist), separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return f"{HISTORICAL_BACKFILL_PROVENANCE}:{str(cik).zfill(10)}:{allowlist_sha}"


def load_verified_manifest_issuer(
    ticker: str,
    *,
    manifest_path: Optional[Path] = None,
    expected_manifest_sha256: str = JPM_BACKFILL_MANIFEST_SHA256,
) -> Tuple[str, str, str, Dict[str, Dict[str, Any]]]:
    """Load SEC_COHORT_GAP_MANIFEST_2026_12_01.json, verify SHA-256, and bind the requested issuer."""
    norm_ticker = (ticker or "").strip().upper()
    if not norm_ticker or norm_ticker not in COHORT_CIKS:
        raise RuntimeError("BACKFILL_MANIFEST_ISSUER_MISMATCH")
    expected_cik = COHORT_CIKS[norm_ticker]

    path = manifest_path or (Path(__file__).resolve().parents[2] / JPM_BACKFILL_MANIFEST_REL)
    raw = path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != expected_manifest_sha256:
        raise RuntimeError("BACKFILL_MANIFEST_SHA_MISMATCH")

    data = json.loads(raw.decode("utf-8"))
    issuer_entry = (data.get("issuers") or {}).get(norm_ticker)
    if not issuer_entry or str(issuer_entry.get("cik", "")).zfill(10) != expected_cik:
        raise RuntimeError("BACKFILL_MANIFEST_ISSUER_MISMATCH")

    missing = issuer_entry.get("missing_accessions") or []
    by_accession: Dict[str, Dict[str, Any]] = {}
    for entry in missing:
        acc = str(entry.get("accession_number") or "").strip()
        if acc:
            by_accession[acc] = dict(entry)

    company_name = str(issuer_entry.get("company_name") or norm_ticker).strip() or norm_ticker
    return actual_sha, expected_cik, company_name, by_accession


def load_verified_jpm_manifest(
    manifest_path: Optional[Path] = None,
    *,
    expected_manifest_sha256: str = JPM_BACKFILL_MANIFEST_SHA256,
) -> Tuple[str, Dict[str, Dict[str, Any]]]:
    """Load SEC_COHORT_GAP_MANIFEST_2026_12_01.json, verify SHA-256, and bind the 4 JPM targets."""
    actual_sha, _, _, by_accession = load_verified_manifest_issuer(
        JPM_BACKFILL_TICKER,
        manifest_path=manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    if tuple(by_accession.keys()) != JPM_BACKFILL_ACCESSIONS:
        raise RuntimeError("BACKFILL_MANIFEST_ACCESSIONS_MISMATCH")

    computed_allowlist_sha = hashlib.sha256(
        json.dumps(list(JPM_BACKFILL_ACCESSIONS), separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if computed_allowlist_sha != JPM_BACKFILL_ALLOWLIST_SHA256:
        raise RuntimeError("BACKFILL_ALLOWLIST_TAMPERED")

    return actual_sha, by_accession


def execute_jpm_historical_backfill(
    *,
    dsn: str,
    owner_conn: Optional[Any],
    storage_adapter: Any,
    containment_gate: BackupAgeContainmentGate,
    repository: Optional[PostgresSmartMoneyRepository] = None,
    manifest_path: Optional[Path] = None,
    rate_limiter: Optional[SecRateLimiter] = None,
    max_attempts: int = HISTORICAL_BACKFILL_MAX_ATTEMPTS,
    max_retries_per_accession: int = 1,
    fallback_urls: Optional[Dict[str, Sequence[str]]] = None,
    max_age_sec: Optional[float] = 43200.0,
    allow_test_mode: bool = False,
    cancellation_token: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Execute the one-time bounded 4-filing JPM HISTORICAL_BACKFILL cycle."""
    return execute_historical_backfill(
        ticker=JPM_BACKFILL_TICKER,
        dsn=dsn,
        owner_conn=owner_conn,
        storage_adapter=storage_adapter,
        containment_gate=containment_gate,
        repository=repository,
        manifest_path=manifest_path,
        rate_limiter=rate_limiter,
        max_attempts=max_attempts,
        max_retries_per_accession=max_retries_per_accession,
        fallback_urls=fallback_urls,
        max_age_sec=max_age_sec,
        allow_test_mode=allow_test_mode,
        cancellation_token=cancellation_token,
    )


def execute_historical_backfill(
    *,
    ticker: Optional[str] = None,
    dsn: str,
    owner_conn: Optional[Any],
    storage_adapter: Any,
    containment_gate: BackupAgeContainmentGate,
    repository: Optional[PostgresSmartMoneyRepository] = None,
    manifest_path: Optional[Path] = None,
    rate_limiter: Optional[SecRateLimiter] = None,
    max_attempts: int = HISTORICAL_BACKFILL_MAX_ATTEMPTS,
    max_retries_per_accession: int = 1,
    fallback_urls: Optional[Dict[str, Sequence[str]]] = None,
    max_age_sec: Optional[float] = 43200.0,
    allow_test_mode: bool = False,
    cancellation_token: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Execute a bounded HISTORICAL_BACKFILL cycle for a verified manifest issuer."""
    if os.environ.get("ARX_EMERGENCY_STOP_ACTIVE", "").strip().upper() in ("TRUE", "1", "YES"):
        raise RuntimeError("EMERGENCY_STOP_ACTIVE")
    if os.environ.get("ARX_CONTINUOUS_AUTH_SCOPE") != SCOPE_HISTORICAL_BACKFILL:
        raise RuntimeError("CONTINUOUS_AUTH_SCOPE_MISMATCH")

    target_ticker = (ticker or os.environ.get("ARX_BACKFILL_ISSUER_TICKER") or "").strip().upper()
    if not target_ticker:
        raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")

    manifest_sha256, target_cik, target_company_name, manifest_targets = load_verified_manifest_issuer(
        target_ticker,
        manifest_path=manifest_path,
    )
    issuers = [{"ticker": target_ticker, "cik": target_cik}]
    require_continuous_authorization(issuers=issuers)

    allowlist = parse_backfill_allowlist()
    if not allowlist or any(acc not in manifest_targets for acc in allowlist):
        raise RuntimeError("BACKFILL_ACCESSION_OUT_OF_SCOPE")

    allowlist_sha256 = hashlib.sha256(
        json.dumps(list(allowlist), separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    budget_key = build_backfill_budget_key(target_cik, allowlist)

    if not allow_test_mode:
        if owner_conn is None:
            raise RuntimeError("BACKFILL_CANONICAL_OWNER_LOCK_REQUIRED")
        verify_cohort_database(owner_conn, evidence=False)

    verify_cohort_backup_destination(storage_adapter)
    with get_connection(dsn=dsn) as conn:
        verify_cohort_database(conn, evidence=True)

    raw_issued = os.environ.get("ARX_CONTINUOUS_AUTH_ISSUED_AT")
    grant_issued_utc = (
        datetime.fromisoformat(raw_issued.replace("Z", "+00:00")).astimezone(timezone.utc)
        if raw_issued
        else None
    )
    as_of_utc = resolve_cohort_restore_cutoff_utc(
        datetime.now(timezone.utc),
        grant_issued_at_utc=grant_issued_utc,
    )
    verify_cohort_restore_prerequisite(
        storage_adapter=storage_adapter,
        as_of_utc=as_of_utc,
        max_age_sec=max_age_sec,
    )

    if not containment_gate.check_ingestion_eligibility():
        raise RuntimeError("BACKUP_CONTAINMENT_GATE_CLOSED")

    repo = repository or PostgresSmartMoneyRepository(dsn=dsn, containment_gate=containment_gate)
    grant_id = os.environ.get("ARX_CONTINUOUS_AUTH_ID", "")
    release_sha = resolve_release_identity()

    ua = get_sec_user_agent()
    if not ua:
        raise RuntimeError("SEC_USER_AGENT_INVALID")

    limiter = rate_limiter or SecRateLimiter(max_per_second=5.0)
    if hasattr(limiter, "max_per_second") and float(limiter.max_per_second) > 5.0:
        limiter = SecRateLimiter(max_per_second=5.0)

    effective_max_attempts = min(int(max_attempts), HISTORICAL_BACKFILL_MAX_ATTEMPTS)
    if hasattr(repo, "check_backfill_batch_overlap"):
        repo.check_backfill_batch_overlap(
            budget_key=budget_key,
            cik=target_cik,
            accessions=allowlist,
        )
    attempts_used_prior = repo.count_backfill_budget_attempts(budget_key)
    remaining_attempts = max(0, effective_max_attempts - attempts_used_prior)
    completed_before = repo.get_backfill_completed_accessions(
        target_ticker,
        target_cik,
        allowlist,
    )

    def _guard_send() -> None:
        if os.environ.get("ARX_EMERGENCY_STOP_ACTIVE", "").strip().upper() in ("TRUE", "1", "YES"):
            raise RuntimeError("EMERGENCY_STOP_ACTIVE")
        require_continuous_authorization(issuers=issuers)

    def _reserve_attempt(ev: Dict[str, Any]) -> None:
        enriched = {
            **ev,
            "provenance": HISTORICAL_BACKFILL_PROVENANCE,
            "grant_id": grant_id,
            "release_sha": release_sha,
            "backfill_budget_key": budget_key,
        }
        repo.reserve_backfill_attempt(
            budget_key=budget_key,
            grant_id=grant_id,
            max_attempts=effective_max_attempts,
            payload=enriched,
        )

    def _record_telemetry(ev: Dict[str, Any]) -> None:
        enriched = {
            **ev,
            "provenance": HISTORICAL_BACKFILL_PROVENANCE,
            "grant_id": grant_id,
            "release_sha": release_sha,
            "backfill_budget_key": budget_key,
        }
        repo.save_outbound_timing_event(grant_id, enriched)

    session = ContinuousOutboundSession(
        rate_limiter=limiter,
        max_total_requests=remaining_attempts,
        max_per_issuer_requests=remaining_attempts,
        issuers=issuers,
        allow_test_mode=allow_test_mode,
        cancellation_token=cancellation_token,
        cohort_send_guard=_guard_send,
        telemetry_sink=_record_telemetry,
        pre_send_reserve_hook=_reserve_attempt,
    )
    session.current_issuer = target_ticker
    session.current_trial_id = grant_id
    session.current_slot_id = HISTORICAL_BACKFILL_PROVENANCE
    session.current_grant_ref = evidence_sha256({
        "grant_id": grant_id,
        "scope": SCOPE_HISTORICAL_BACKFILL,
        "release": release_sha,
        "allowlist_sha256": allowlist_sha256,
    })
    session.headers.update({
        "User-Agent": ua,
        "Accept": "application/json, application/xml, text/plain",
    })

    prior_watermark = repo.get_latest_watermark() or HISTORICAL_BACKFILL_DEFAULT_WATERMARK
    ingested_accessions: List[str] = []
    skipped_duplicates: List[str] = []
    gaps: List[Dict[str, Any]] = []
    max_accepted_dt: Optional[datetime] = None
    access_denied_status: Optional[int] = None
    access_denied_accession: Optional[str] = None
    cycle_id = f"sm-backfill-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"

    for accession in allowlist:
        if accession in completed_before:
            skipped_duplicates.append(accession)
            continue

        if access_denied_status is not None:
            gap_type = "HISTORICAL_BACKFILL_UNATTEMPTED_AFTER_ACCESS_DENIAL"
            reason = f"ABORTED_AFTER_HTTP_{access_denied_status}"
            gap_desc = (
                f"Historical backfill unattempted for {target_ticker} {accession}: "
                f"aborted after HTTP_{access_denied_status} on {access_denied_accession}"
            )
            gap_id = repo.save_source_gap(
                accession_number=accession,
                issuer_cik=target_cik,
                universe_build_id=JPM_BACKFILL_UNIVERSE_ID,
                gap_type=gap_type,
                description=gap_desc,
            )
            gaps.append({
                "gap_id": gap_id,
                "accession_number": accession,
                "gap_type": gap_type,
                "reason": reason,
                "attempted": False,
                "aborted_by_accession": access_denied_accession,
            })
            continue

        target = manifest_targets.get(accession)
        if not target:
            raise RuntimeError("BACKFILL_ACCESSION_OUT_OF_SCOPE")

        candidate_urls: List[str] = [str(target["sec_xml_url"])]
        for extra_url in (fallback_urls or {}).get(accession, ()):
            candidate_urls.append(str(extra_url))

        fetched_resp: Optional[requests.Response] = None
        last_err: Optional[str] = None
        last_diag_meta: Optional[Dict[str, Any]] = None
        for url_idx, url in enumerate(candidate_urls):
            attempts_for_url = 1 + max(0, int(max_retries_per_accession))
            for retry_idx in range(attempts_for_url):
                if session.total_transmissions >= remaining_attempts:
                    last_err = "BACKFILL_ATTEMPT_BUDGET_EXHAUSTED"
                    break
                try:
                    resp = session.get(url, timeout=15)
                    if resp.status_code == 200 and resp.text:
                        fetched_resp = resp
                        break
                    last_err = f"HTTP_{resp.status_code}"
                    last_diag_meta = _extract_allowlisted_response_metadata(resp)
                    if resp.status_code in _ACCESS_DENIAL_STATUS_CODES:
                        access_denied_status = int(resp.status_code)
                        access_denied_accession = accession
                        break
                except Exception as exc:
                    last_err = str(exc)
                    if "BACKFILL_BUDGET_ATTRIBUTION_AMBIGUOUS" in last_err:
                        raise
                    if (
                        "CONTINUOUS_AUTH_" in last_err
                        or "EMERGENCY_STOP" in last_err
                        or "CYCLE_BUDGET_EXCEEDED" in last_err
                        or "BACKFILL_BUDGET_EXHAUSTED" in last_err
                    ):
                        break
            if fetched_resp is not None or access_denied_status is not None:
                break
            if last_err and (
                "CONTINUOUS_AUTH_" in last_err
                or "EMERGENCY_STOP" in last_err
                or "BACKFILL_ATTEMPT_BUDGET_EXHAUSTED" in last_err
                or "CYCLE_BUDGET_EXCEEDED" in last_err
                or "BACKFILL_BUDGET_EXHAUSTED" in last_err
            ):
                break

        if fetched_resp is None:
            diag_suffix = ""
            if last_diag_meta and last_diag_meta.get("request_id"):
                diag_suffix = f" (request_id={last_diag_meta['request_id']})"
            gap_desc = f"Historical backfill fetch failed for {target_ticker} {accession}: {last_err or 'UNKNOWN'}{diag_suffix}"
            gap_id = repo.save_source_gap(
                accession_number=accession,
                issuer_cik=target_cik,
                universe_build_id=JPM_BACKFILL_UNIVERSE_ID,
                gap_type="HISTORICAL_BACKFILL_FETCH_FAILED",
                description=gap_desc,
            )
            gap_entry: Dict[str, Any] = {
                "gap_id": gap_id,
                "accession_number": accession,
                "gap_type": "HISTORICAL_BACKFILL_FETCH_FAILED",
                "reason": last_err or "UNKNOWN",
                "attempted": True,
            }
            if last_diag_meta is not None:
                gap_entry["diagnostic_metadata"] = last_diag_meta
            gaps.append(gap_entry)
            continue

        xml = fetched_resp.text
        try:
            if "<ownershipdocument" not in xml.lower():
                raise RuntimeError("SEC_FORM4_XML_INVALID")
            parsed_filing = Form4XmlParser.parse_filing(
                xml,
                accession_number=accession,
                acceptance_datetime=target["acceptance_datetime"],
                source_url=fetched_resp.url,
            )
            if not parsed_filing or parsed_filing.disposition not in (
                "FETCHED_AND_PARSED",
                "FETCHED_NO_RELEVANT_TRANSACTIONS",
            ):
                raise RuntimeError("SEC_FORM4_PARSE_FAILED")
            from analyst_dashboard.smart_money.form4_parser import verify_form4_xml_issuer_cik
            verify_form4_xml_issuer_cik(xml, target_cik, accession_number=accession)
        except Exception as parse_exc:
            gap_desc = f"Historical backfill parse failed for {target_ticker} {accession}: {parse_exc}"
            gap_id = repo.save_source_gap(
                accession_number=accession,
                issuer_cik=target_cik,
                universe_build_id=JPM_BACKFILL_UNIVERSE_ID,
                gap_type="HISTORICAL_BACKFILL_PARSE_FAILED",
                description=gap_desc,
            )
            gaps.append({
                "gap_id": gap_id,
                "accession_number": accession,
                "gap_type": "HISTORICAL_BACKFILL_PARSE_FAILED",
                "reason": str(parse_exc),
            })
            continue

        # Re-check authorization & containment immediately before persistence
        require_continuous_authorization(issuers=issuers)
        if not containment_gate.check_ingestion_eligibility():
            raise RuntimeError("BACKUP_CONTAINMENT_GATE_CLOSED")

        content_hash = hashlib.sha256(xml.encode("utf-8")).hexdigest()
        filing_record = {
            "ticker": target_ticker,
            "cik": target_cik,
            "company_name": target_company_name,
            "accession_number": accession,
            "filing_date": target["filing_date"],
            "accepted_datetime": target["acceptance_datetime"],
            "document_type": target.get("form", "4"),
            "xml_content": xml,
            "source_url": fetched_resp.url,
            "content_hash": content_hash,
        }

        raw_tx_dicts: List[Dict[str, Any]] = []
        for tx in parsed_filing.transactions:
            if not tx.issuer_symbol:
                tx.issuer_symbol = target_ticker
            if not tx.issuer_cik:
                tx.issuer_cik = target_cik
            if not tx.issuer_name:
                tx.issuer_name = target_company_name
            raw_tx_dicts.append({
                "transaction_id": tx.record_key,
                "accession_number": tx.accession_number,
                "transaction_date": tx.transaction_date,
                "transaction_code": tx.transaction_code,
                "shares": tx.shares,
                "price_per_share": tx.price_per_share,
                "total_value_usd": tx.total_value_usd,
                "reporting_owner_name": tx.reporting_owner_name,
                "reporting_owner_role": tx.officer_title or ("Director" if tx.is_director else "Insider"),
                "is_director": tx.is_director,
                "is_officer": tx.is_officer,
                "is_ten_percent": tx.is_ten_percent_owner,
                "officer_title": tx.officer_title,
                "ownership_type": tx.ownership_nature.value if hasattr(tx.ownership_nature, "value") else str(tx.ownership_nature),
                "is_derivative": bool(tx.is_derivative),
                "signal_type": tx.signal_type.value if hasattr(tx.signal_type, "value") else (str(tx.signal_type) if tx.signal_type else None),
                "acquired_disposed": tx.acquired_disposed,
                "is_positive_buying_conviction": bool(tx.is_positive_buying_conviction),
                "is_open_market_purchase_evidence": bool(tx.is_open_market_purchase_evidence),
            })

        with repo.ingestion_transaction() as tx_conn:
            repo.save_raw_filing(filing_record, conn=tx_conn, enforce_issuer_cik_guard=True)
            repo.save_availability(
                accession,
                target["acceptance_datetime"],
                source=HISTORICAL_BACKFILL_PROVENANCE,
                source_reference=fetched_resp.url,
                conn=tx_conn,
            )
            if raw_tx_dicts:
                repo.save_parsed_transactions(raw_tx_dicts, conn=tx_conn)

        acc_dt = datetime.fromisoformat(str(target["acceptance_datetime"]).replace("Z", "+00:00")).astimezone(timezone.utc)
        max_accepted_dt = acc_dt if max_accepted_dt is None else max(max_accepted_dt, acc_dt)
        ingested_accessions.append(accession)

    if gaps:
        certified_watermark = prior_watermark
    else:
        certified_watermark = (
            max(prior_watermark, max_accepted_dt)
            if max_accepted_dt is not None
            else prior_watermark
        )

    now_iso = datetime.now(timezone.utc).isoformat()
    pacing_status = evaluate_outbound_pacing(
        session.transmission_log,
        max_rps=5.0,
        telemetry_failures=session.telemetry_failures,
    )
    receipt_id = str(uuid.uuid4())
    receipt_meta = {
        "receipt_id": receipt_id,
        "interval_start": HISTORICAL_BACKFILL_DEFAULT_WATERMARK.isoformat(),
        "interval_end": now_iso,
        "certified_watermark": certified_watermark.isoformat(),
        "receipt_version": 1,
        "expected_count": len(allowlist),
        "accounted_count": len(ingested_accessions) + len(skipped_duplicates),
        "missing_count": len(gaps),
        "material_gap_count": len(gaps),
        "coverage_status": "PARTIAL",
        "failure_reasons": {
            "provenance": HISTORICAL_BACKFILL_PROVENANCE,
            "backfill_budget_key": budget_key,
            "grant_id": grant_id,
            "release_sha": release_sha,
            "manifest_sha256": manifest_sha256,
            "allowlist_sha256": allowlist_sha256,
            "ingested_accessions": ingested_accessions,
            "skipped_duplicates": skipped_duplicates,
            "gaps": gaps,
            "attempts_used_prior": attempts_used_prior,
            "attempts_used_run": session.total_transmissions,
            "attempts_used_total": attempts_used_prior + session.total_transmissions,
            "pacing_status": pacing_status,
        },
        "covered_ciks": [target_cik],
        "covered_tickers": [target_ticker],
        "accession_inventory": list(allowlist),
        "source_hashes": {
            acc: manifest_targets[acc].get("sec_xml_url")
            for acc in allowlist
        },
        "reconciliation_hash": evidence_sha256({
            "cycle_id": cycle_id,
            "grant_id": grant_id,
            "allowlist": list(allowlist),
            "ingested": ingested_accessions,
            "skipped": skipped_duplicates,
            "gaps": gaps,
        }),
        "release_sha": release_sha,
    }
    repo.save_reconciliation_receipt(receipt_meta)

    return {
        "cycle_id": cycle_id,
        "status": "PARTIAL_WITH_GAPS" if gaps else "SUCCESS",
        "provenance": HISTORICAL_BACKFILL_PROVENANCE,
        "ticker": target_ticker,
        "cik": target_cik,
        "backfill_budget_key": budget_key,
        "grant_id": grant_id,
        "release_sha": release_sha,
        "manifest_sha256": manifest_sha256,
        "allowlist_sha256": allowlist_sha256,
        "receipt_id": receipt_id,
        "certified_watermark": certified_watermark.isoformat(),
        "ingested_accessions": ingested_accessions,
        "skipped_duplicates": skipped_duplicates,
        "gaps": gaps,
        "attempts_used_prior": attempts_used_prior,
        "attempts_used_run": session.total_transmissions,
        "attempts_used_total": attempts_used_prior + session.total_transmissions,
        "pacing_status": pacing_status,
    }
