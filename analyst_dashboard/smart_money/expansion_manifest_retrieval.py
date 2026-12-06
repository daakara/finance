"""Bounded manifest-driven Form 4 retrieval runner for FOX (0001754301) and NWS (0001564708).

Reuses ContinuousOutboundSession, Form4XmlParser, and PostgresSmartMoneyRepository's
atomic ingestion_transaction() (form4_raw_filings + sm_source_availability_ledger +
form4_parsed_transactions). Enforces exact URL and issuer binding, restart-safe caps
(36 FOX, 24 NWS, 60 total), holding-only completion (0 transactions), and skip-on-resume
without touching sm_reconciliation_receipts, scanner_snapshots, or verdict scoring.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import urlsplit

from analyst_dashboard.data.sec_edgar_fetcher import SecRateLimiter, get_sec_user_agent
from analyst_dashboard.smart_money.continuous_authorization import (
    EXPANSION_BATCH_2_RETRIEVAL_CIKS,
    EXPANSION_BATCH_2_RETRIEVAL_MANIFEST_SHA256,
    EXPANSION_BATCH_2_RETRIEVAL_MAX_TOTAL_ATTEMPTS,
    EXPANSION_DISCOVERY_CIKS,
    EXPANSION_DISCOVERY_UNIVERSE_ID,
    EXPANSION_RETRIEVAL_MANIFEST_SHA256,
    EXPANSION_RETRIEVAL_MAX_TOTAL_ATTEMPTS,
    EXPANSION_RETRIEVAL_PER_CIK_CAPS,
    SCOPE_EXPANSION_FILING_RETRIEVAL,
    SCOPE_EXPANSION_MANIFEST_FILING_RETRIEVAL,
    require_continuous_authorization,
    resolve_release_identity,
)
from analyst_dashboard.smart_money.continuous_pipeline import ContinuousOutboundSession
from analyst_dashboard.smart_money.form4_ingestion import Form4XmlParser
from analyst_dashboard.smart_money.storage.postgres_repository import PostgresSmartMoneyRepository

EXPANSION_RETRIEVAL_PROVENANCE = "EXPANSION_2_CIK_RETRIEVAL"
EXPANSION_RETRIEVAL_BUDGET_KEY = (
    f"{SCOPE_EXPANSION_FILING_RETRIEVAL}:{EXPANSION_DISCOVERY_UNIVERSE_ID}:{EXPANSION_RETRIEVAL_MANIFEST_SHA256}"
)
_COMPANY_NAMES: Dict[str, str] = {
    "0001754301": "FOX CORP",
    "0001564708": "NEWS CORP",
    "0001090872": "AGILENT TECHNOLOGIES, INC.",
    "0001551152": "AbbVie Inc.",
    "0001559720": "Airbnb, Inc.",
    "0000001800": "ABBOTT LABORATORIES",
    "0001467373": "Accenture plc",
    "0000796343": "ADOBE INC.",
    "0000006281": "ANALOG DEVICES INC",
    "0000007084": "Archer-Daniels-Midland Co",
    "0000004904": "AMERICAN ELECTRIC POWER CO INC",
    "0000004977": "AFLAC INC",
}
_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
_RETRIEVAL_CONFIG_BY_SHA256: Dict[str, Dict[str, Any]] = {
    EXPANSION_RETRIEVAL_MANIFEST_SHA256: {
        "scope": SCOPE_EXPANSION_FILING_RETRIEVAL,
        "provenance": EXPANSION_RETRIEVAL_PROVENANCE,
        "ciks": EXPANSION_DISCOVERY_CIKS,
        "per_cik_caps": EXPANSION_RETRIEVAL_PER_CIK_CAPS,
        "total_cap": EXPANSION_RETRIEVAL_MAX_TOTAL_ATTEMPTS,
    },
    EXPANSION_BATCH_2_RETRIEVAL_MANIFEST_SHA256: {
        "scope": SCOPE_EXPANSION_MANIFEST_FILING_RETRIEVAL,
        "provenance": "EXPANSION_BATCH_2_RETRIEVAL",
        "ciks": EXPANSION_BATCH_2_RETRIEVAL_CIKS,
        "per_cik_caps": {
            t: EXPANSION_BATCH_2_RETRIEVAL_MAX_TOTAL_ATTEMPTS
            for t in EXPANSION_BATCH_2_RETRIEVAL_CIKS
        },
        "total_cap": EXPANSION_BATCH_2_RETRIEVAL_MAX_TOTAL_ATTEMPTS,
    },
}


def _compute_manifest_sha256(targets: Sequence[Dict[str, Any]]) -> str:
    canonical = sorted(
        [
            {
                "cik": str(t["cik"]).zfill(10),
                "accession_number": str(t["accession_number"]).strip(),
                "raw_xml_document": str(t["raw_xml_document"]).strip(),
                "url": str(t["url"]).strip(),
            }
            for t in targets
        ],
        key=lambda x: (x["cik"], x["accession_number"]),
    )
    # Match manifest canonical sort by (cik, acceptance_datetime, accession_number) via targets order
    ordered = [
        {
            "cik": str(t["cik"]).zfill(10),
            "accession_number": str(t["accession_number"]).strip(),
            "raw_xml_document": str(t["raw_xml_document"]).strip(),
            "url": str(t["url"]).strip(),
        }
        for t in targets
    ]
    _ = canonical
    return hashlib.sha256(
        json.dumps(ordered, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _inspect_form4a_amendment(
    xml: str,
    *,
    accession: str,
    approved_accessions: frozenset[str],
) -> Optional[str]:
    """Return an unresolved reason if a Form 4/A's base filing cannot be resolved within the manifest."""
    import re

    candidates = [
        m for m in re.findall(r"\b\d{10}-\d{2}-\d{6}\b", xml or "")
        if m != accession
    ]
    if not candidates:
        return "BASE_FILING_UNIDENTIFIED"
    if not any(c in approved_accessions for c in candidates):
        return "BASE_FILING_OUTSIDE_APPROVED_MANIFEST"
    return None


def load_and_verify_retrieval_manifest(manifest_path: str | Path) -> Dict[str, Any]:
    """Load retrieval manifest JSON and fail closed if SHA-256 or target bindings mismatch."""
    raw = json.loads(Path(manifest_path).read_text())
    targets = raw.get("targets") or []
    computed = _compute_manifest_sha256(targets)
    declared = str(raw.get("manifest_sha256") or "").strip().lower()
    cfg = _RETRIEVAL_CONFIG_BY_SHA256.get(computed)
    if cfg is None or declared != computed:
        raise RuntimeError("RETRIEVAL_MANIFEST_TAMPERED")

    allowed_ciks = set(cfg["ciks"].values())
    expected_urls: Dict[str, str] = {}
    for t in targets:
        cik = str(t["cik"]).zfill(10)
        acc = str(t["accession_number"]).strip()
        doc = str(t["raw_xml_document"]).strip()
        expected_url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{doc}"
        if t.get("url") != expected_url or cik not in allowed_ciks:
            raise RuntimeError(f"RETRIEVAL_TARGET_OUT_OF_SCOPE: {cik} {acc}")
        expected_urls[acc] = expected_url

    return {
        "manifest": raw,
        "manifest_sha256": computed,
        "config": cfg,
        "targets": targets,
        "expected_urls": expected_urls,
    }


def _validate_archive_url(url: str, *, allowed_urls: frozenset[str], expected_cik: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname != "www.sec.gov" or url not in allowed_urls:
        raise RuntimeError(f"RETRIEVAL_URL_OUT_OF_SCOPE: {url}")
    expected_prefix = f"/Archives/edgar/data/{int(expected_cik)}/"
    if not parsed.path.startswith(expected_prefix):
        raise RuntimeError(f"RETRIEVAL_CIK_URL_MISMATCH: {url}")


def run_expansion_manifest_retrieval(
    *,
    manifest_path: str | Path,
    repository: Optional[Any] = None,
    dsn: Optional[str] = None,
    rate_limiter: Optional[Any] = None,
    allow_test_mode: bool = False,
    max_retries_per_accession: int = 1,
) -> Dict[str, Any]:
    """Execute bounded manifest-driven Form 4 retrieval without receipts or scoring."""
    if os.environ.get("ARX_EMERGENCY_STOP_ACTIVE", "").strip().upper() in ("TRUE", "1", "YES"):
        raise RuntimeError("EMERGENCY_STOP_ACTIVE")
    if int(max_retries_per_accession) < 0 or int(max_retries_per_accession) > 1:
        raise RuntimeError("RETRIEVAL_RETRY_CAP_EXCEEDED")

    loaded = load_and_verify_retrieval_manifest(manifest_path)
    cfg = loaded["config"]
    active_scope: str = cfg["scope"]
    manifest_sha: str = loaded["manifest_sha256"]
    active_ciks: Dict[str, str] = cfg["ciks"]
    per_cik_caps: Dict[str, int] = cfg["per_cik_caps"]
    total_cap: int = cfg["total_cap"]
    provenance: str = cfg["provenance"]

    issuers = [{"ticker": t, "cik": c} for t, c in active_ciks.items()]
    require_continuous_authorization(issuers=issuers)

    ua = get_sec_user_agent()
    if not ua:
        raise RuntimeError("SEC_USER_AGENT_INVALID")

    targets: List[Dict[str, Any]] = loaded["targets"]
    expected_urls: Dict[str, str] = loaded["expected_urls"]
    allowed_urls = frozenset(expected_urls.values())
    approved_accessions = frozenset(expected_urls.keys())

    repo = repository or PostgresSmartMoneyRepository(dsn=dsn)
    grant_id = os.environ.get("ARX_CONTINUOUS_AUTH_ID", "")
    release_sha = resolve_release_identity()
    budget_key = f"{active_scope}:{EXPANSION_DISCOVERY_UNIVERSE_ID}:{manifest_sha}"

    prior_by_issuer = dict(repo.count_expansion_retrieval_attempts_by_issuer(budget_key))
    prior_total = max(
        int(repo.count_expansion_retrieval_attempts(budget_key)),
        sum(prior_by_issuer.values()),
    )
    remaining_total = max(0, total_cap - prior_total)

    completed_by_cik: Dict[str, set[str]] = {}
    stored_states_by_cik: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for _ticker, cik in active_ciks.items():
        cik_accs = [t["accession_number"] for t in targets if str(t["cik"]).zfill(10) == cik]
        states = repo.get_expansion_filing_states(cik, cik_accs)
        stored_states_by_cik[cik] = states
        done: set[str] = set()
        for acc, st in states.items():
            if not st.get("has_ledger"):
                continue
            if int(st.get("tx_count") or 0) > 0:
                done.add(acc)
                continue
            xml_stored = str(st.get("xml_content") or "")
            if xml_stored and hashlib.sha256(xml_stored.encode("utf-8")).hexdigest() == st.get("content_hash"):
                p_chk = Form4XmlParser.parse_filing(
                    xml_stored,
                    accession_number=acc,
                    acceptance_datetime=str(st.get("accepted_datetime") or ""),
                    source_url=str(st.get("source_url") or ""),
                )
                if p_chk and p_chk.disposition == "FETCHED_NO_RELEVANT_TRANSACTIONS" and not p_chk.transactions:
                    done.add(acc)
        completed_by_cik[cik] = done

    limiter = rate_limiter or SecRateLimiter(max_per_second=5.0)
    if hasattr(limiter, "max_per_second") and float(limiter.max_per_second) > 5.0:
        limiter = SecRateLimiter(max_per_second=5.0)

    def _guard_send() -> None:
        if os.environ.get("ARX_EMERGENCY_STOP_ACTIVE", "").strip().upper() in ("TRUE", "1", "YES"):
            raise RuntimeError("EMERGENCY_STOP_ACTIVE")
        require_continuous_authorization(issuers=issuers)

    def _reserve_attempt(ev: Dict[str, Any]) -> None:
        active_ticker = str(session.current_issuer or "").upper().strip()
        active_cik = active_ciks.get(active_ticker, "")
        _validate_archive_url(str(ev.get("url") or ""), allowed_urls=allowed_urls, expected_cik=active_cik)
        enriched = {
            **ev,
            "scope": active_scope,
            "universe_id": EXPANSION_DISCOVERY_UNIVERSE_ID,
            "grant_id": grant_id,
            "release_sha": release_sha,
            "retrieval_budget_key": budget_key,
        }
        repo.reserve_expansion_retrieval_attempt(
            budget_key=budget_key,
            grant_id=grant_id,
            max_attempts=total_cap,
            payload=enriched,
        )

    session = ContinuousOutboundSession(
        rate_limiter=limiter,
        max_total_requests=remaining_total,
        max_per_issuer_requests=max(per_cik_caps.values()),
        issuers=issuers,
        allow_test_mode=allow_test_mode,
        cohort_send_guard=_guard_send,
        pre_send_reserve_hook=_reserve_attempt,
    )
    session.current_trial_id = grant_id
    session.current_slot_id = active_scope
    session.headers.update({"User-Agent": ua, "Accept": "application/xml, text/xml, text/plain"})

    for ticker in active_ciks:
        session.issuer_transmissions[ticker] = int(prior_by_issuer.get(ticker, 0))

    skipped_completed: List[str] = []
    ingested: List[Dict[str, Any]] = []
    holding_only_accessions: List[str] = []
    incomplete_accessions: List[Dict[str, Any]] = []
    unresolved_amendments: List[Dict[str, Any]] = []
    held_receipt_issuers: Dict[str, Dict[str, Any]] = {}

    def _record_if_unresolved_4a(xml_text: str, *, t_cik: str, t_ticker: str, t_acc: str, t_form: str) -> None:
        if str(t_form).upper() != "4/A":
            return
        reason = _inspect_form4a_amendment(
            xml_text, accession=t_acc, approved_accessions=approved_accessions
        )
        if reason:
            unresolved_amendments.append({
                "cik": t_cik,
                "ticker": t_ticker,
                "accession_number": t_acc,
                "reason": reason,
                "hold_receipt_certification": True,
            })
            held = held_receipt_issuers.setdefault(
                t_ticker,
                {"hold_receipt_certification": True, "reason": "UNRESOLVED_FORM_4A_AMENDMENT", "amendment_accessions": []},
            )
            held["amendment_accessions"].append(t_acc)

    for target in targets:
        cik = str(target["cik"]).zfill(10)
        ticker = str(target.get("primary_ticker") or target.get("ticker") or "").upper().strip()
        accession = str(target["accession_number"]).strip()
        url = expected_urls[accession]

        if accession in completed_by_cik.get(cik, set()):
            skipped_completed.append(accession)
            stored_done = stored_states_by_cik.get(cik, {}).get(accession) or {}
            _record_if_unresolved_4a(
                str(stored_done.get("xml_content") or ""),
                t_cik=cik,
                t_ticker=ticker,
                t_acc=accession,
                t_form=str(target.get("form") or "4"),
            )
            continue

        stored_st = stored_states_by_cik.get(cik, {}).get(accession)
        if (
            stored_st
            and stored_st.get("has_ledger")
            and int(stored_st.get("tx_count") or 0) == 0
            and stored_st.get("xml_content")
            and hashlib.sha256(str(stored_st["xml_content"]).encode("utf-8")).hexdigest() == stored_st.get("content_hash")
        ):
            # Recover missing expected transactions from verified stored raw XML without extra wire fetch
            from analyst_dashboard.smart_money.form4_parser import verify_form4_xml_issuer_cik
            verify_form4_xml_issuer_cik(str(stored_st["xml_content"]), cik, accession_number=accession)
            parsed_stored = Form4XmlParser.parse_filing(
                str(stored_st["xml_content"]),
                accession_number=accession,
                acceptance_datetime=target["acceptance_datetime"],
                source_url=str(stored_st.get("source_url") or url),
            )
            if parsed_stored and parsed_stored.transactions:
                recovered_txs = [
                    {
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
                    }
                    for tx in parsed_stored.transactions
                ]
                with repo.ingestion_transaction() as tx_conn:
                    repo.save_parsed_transactions(recovered_txs, conn=tx_conn)
                ingested.append({
                    "cik": cik,
                    "ticker": ticker,
                    "accession_number": accession,
                    "disposition": "RECOVERED_MISSING_TRANSACTIONS",
                    "transactions_count": len(recovered_txs),
                    "content_hash": stored_st["content_hash"],
                    "accepted_datetime": target["acceptance_datetime"],
                    "filing_date": target["filing_date"],
                    "observed_at_utc": datetime.now(timezone.utc).isoformat(),
                    "persisted_at_utc": datetime.now(timezone.utc).isoformat(),
                })
                continue

        session.set_current_issuer(ticker)
        per_cik_cap = per_cik_caps[ticker]
        if (
            session.issuer_transmissions.get(ticker, 0) >= per_cik_cap
            or session.total_transmissions >= remaining_total
        ):
            incomplete_accessions.append({
                "cik": cik,
                "ticker": ticker,
                "accession_number": accession,
                "reason": "PER_CIK_BUDGET_EXHAUSTED" if session.issuer_transmissions.get(ticker, 0) >= per_cik_cap else "TOTAL_BUDGET_EXHAUSTED",
            })
            continue

        fetched_resp = None
        fetch_error = None
        for attempt in range(max_retries_per_accession + 1):
            if (
                session.issuer_transmissions.get(ticker, 0) >= per_cik_cap
                or session.total_transmissions >= remaining_total
            ):
                fetch_error = "BUDGET_EXHAUSTED"
                break
            try:
                resp = session.get(url, timeout=15, allow_redirects=True)
            except Exception as exc:
                fetch_error = str(exc)
                break
            if int(resp.status_code) == 200:
                fetched_resp = resp
                break
            if int(resp.status_code) not in _RETRYABLE_STATUSES or attempt >= max_retries_per_accession:
                fetch_error = f"HTTP_{resp.status_code}"
                break

        if fetched_resp is None:
            incomplete_accessions.append({
                "cik": cik,
                "ticker": ticker,
                "accession_number": accession,
                "reason": fetch_error or "FETCH_FAILED",
            })
            continue

        xml = fetched_resp.text
        if "<ownershipdocument" not in xml.lower():
            incomplete_accessions.append({
                "cik": cik,
                "ticker": ticker,
                "accession_number": accession,
                "reason": "SEC_FORM4_XML_INVALID",
            })
            continue

        parsed = Form4XmlParser.parse_filing(
            xml,
            accession_number=accession,
            acceptance_datetime=target["acceptance_datetime"],
            source_url=fetched_resp.url,
        )
        if not parsed or parsed.disposition not in ("FETCHED_AND_PARSED", "FETCHED_NO_RELEVANT_TRANSACTIONS"):
            incomplete_accessions.append({
                "cik": cik,
                "ticker": ticker,
                "accession_number": accession,
                "reason": "SEC_FORM4_PARSE_FAILED",
            })
            continue
        from analyst_dashboard.smart_money.form4_parser import verify_form4_xml_issuer_cik
        verify_form4_xml_issuer_cik(xml, cik, accession_number=accession)

        content_hash = hashlib.sha256(xml.encode("utf-8")).hexdigest()
        filing_record = {
            "ticker": ticker,
            "cik": cik,
            "company_name": _COMPANY_NAMES[cik],
            "accession_number": accession,
            "filing_date": target["filing_date"],
            "accepted_datetime": target["acceptance_datetime"],
            "document_type": target.get("form", "4"),
            "xml_content": xml,
            "source_url": fetched_resp.url,
            "content_hash": content_hash,
        }
        raw_tx_dicts = [
            {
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
            }
            for tx in parsed.transactions
        ]

        persisted_at_utc = datetime.now(timezone.utc).isoformat()
        with repo.ingestion_transaction() as tx_conn:
            repo.save_raw_filing(filing_record, conn=tx_conn, enforce_issuer_cik_guard=True)
            repo.save_availability(
                accession,
                target["acceptance_datetime"],
                source=provenance,
                source_reference=fetched_resp.url,
                conn=tx_conn,
            )
            if raw_tx_dicts:
                repo.save_parsed_transactions(raw_tx_dicts, conn=tx_conn)

        _record_if_unresolved_4a(
            xml,
            t_cik=cik,
            t_ticker=ticker,
            t_acc=accession,
            t_form=str(target.get("form") or "4"),
        )

        if not raw_tx_dicts:
            holding_only_accessions.append(accession)

        ingested.append({
            "cik": cik,
            "ticker": ticker,
            "accession_number": accession,
            "disposition": parsed.disposition,
            "transactions_count": len(raw_tx_dicts),
            "content_hash": content_hash,
            "accepted_datetime": target["acceptance_datetime"],
            "filing_date": target["filing_date"],
            "observed_at_utc": persisted_at_utc,
            "persisted_at_utc": persisted_at_utc,
        })

    return {
        "scope": active_scope,
        "universe_id": EXPANSION_DISCOVERY_UNIVERSE_ID,
        "manifest_sha256": manifest_sha,
        "budget_key": budget_key,
        "per_cik_caps": per_cik_caps,
        "total_cap": total_cap,
        "prior_attempts_total": prior_total,
        "prior_attempts_by_issuer": prior_by_issuer,
        "wire_requests_this_run": session.total_transmissions,
        "cumulative_wire_requests": prior_total + session.total_transmissions,
        "cumulative_by_issuer": {
            t: session.issuer_transmissions.get(t, 0) for t in active_ciks
        },
        "skipped_completed_count": len(skipped_completed),
        "skipped_completed": skipped_completed,
        "ingested_count": len(ingested),
        "holding_only_count": len(holding_only_accessions),
        "holding_only_accessions": holding_only_accessions,
        "incomplete_count": len(incomplete_accessions),
        "incomplete_accessions": incomplete_accessions,
        "unresolved_amendments_count": len(unresolved_amendments),
        "unresolved_amendments": unresolved_amendments,
        "held_receipt_issuers": held_receipt_issuers,
        "ingested": ingested,
    }
