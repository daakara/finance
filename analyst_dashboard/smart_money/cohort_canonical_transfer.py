"""Atomic, idempotent cohort-to-canonical Form 4 promotion transfer."""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any, Sequence

import psycopg2
from psycopg2.extras import Json


PINNED_VERIFIED_SET_DIGEST = "413931800f71d54128d50ed792dd2b80efe63609907a42425e91cdb6ca47c05f"
PINNED_EXPECTED_RAW_COUNT = 164
PINNED_EXPECTED_TX_COUNT = 617
PINNED_EXPECTED_LEDGER_COUNT = 164


class CanonicalTransferConflictError(RuntimeError):
    """Raised when an incoming cohort accession conflicts with canonical content_hash."""


class CanonicalTransferDriftError(RuntimeError):
    """Raised when cohort input drifts from pinned accession/hash digest or counts."""


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def compute_accession_hash_digest(rows: Sequence[Sequence[Any]]) -> str:
    """Compute canonical SHA-256 digest over sorted (accession_number, content_hash) pairs."""
    pairs = [[row[0], row[7]] for row in rows]
    return _sha256_text(json.dumps(pairs, separators=(",", ":")))


def promote_verified_cohort_filings(
    cohort_dsn: str,
    canonical_dsn: str,
    *,
    exclude_accessions: Sequence[str] = (),
    expected_set_digest: str = PINNED_VERIFIED_SET_DIGEST,
    expected_raw_count: int = PINNED_EXPECTED_RAW_COUNT,
    expected_tx_count: int = PINNED_EXPECTED_TX_COUNT,
    expected_ledger_count: int = PINNED_EXPECTED_LEDGER_COUNT,
    inject_conflict_accession: str | None = None,
) -> dict[str, Any]:
    """Transfer verified cohort filings, parsed txns, and availability ledger into canonical.

    Excludes any accession with an OPEN ``HISTORICAL_BACKFILL_PARSE_FAILED`` gap
    plus any explicit ``exclude_accessions``. Validates pinned counts, accession/hash
    digest, and every XML SHA-256 in memory before opening canonical writes, then
    writes that exact validated dataset atomically.
    """
    explicit_excluded = sorted({acc.strip() for acc in exclude_accessions if acc.strip()})

    with psycopg2.connect(cohort_dsn) as coh_conn:
        with coh_conn.cursor() as cur_coh:
            cur_coh.execute(
                """
                SELECT accession_number
                FROM sm_source_gaps
                WHERE status = 'OPEN'
                  AND gap_type = 'HISTORICAL_BACKFILL_PARSE_FAILED'
                ORDER BY accession_number
                """
            )
            unresolved_gap_accs = [row[0] for row in cur_coh.fetchall()]
            excluded_set = sorted(set(unresolved_gap_accs) | set(explicit_excluded))

            cur_coh.execute(
                """
                SELECT accession_number, cik, ticker, company_name, filing_date,
                       accepted_datetime, xml_content, content_hash, source_url, created_at
                FROM form4_raw_filings
                WHERE NOT (accession_number = ANY(%s))
                ORDER BY accession_number
                """,
                (excluded_set,),
            )
            coh_rows = tuple(cur_coh.fetchall())
            accs = [row[0] for row in coh_rows]

            cur_coh.execute(
                """
                SELECT transaction_id, accession_number, transaction_date, transaction_code,
                       shares, price_per_share, total_value_usd, reporting_owner_name,
                       reporting_owner_role, is_director, is_officer, is_ten_percent,
                       officer_title, ownership_type, is_derivative, signal_type,
                       acquired_disposed, is_positive_buying_conviction,
                       is_open_market_purchase_evidence, created_at
                FROM form4_parsed_transactions
                WHERE accession_number = ANY(%s)
                ORDER BY transaction_id
                """,
                (accs,),
            )
            coh_txs = tuple(cur_coh.fetchall())

            cur_coh.execute(
                """
                SELECT accession_number, public_availability_at, source, source_reference, recorded_at
                FROM sm_source_availability_ledger
                WHERE accession_number = ANY(%s)
                ORDER BY accession_number
                """,
                (accs,),
            )
            coh_led = tuple(cur_coh.fetchall())

    # Fail-closed validation on the exact in-memory dataset before opening canonical writes.
    if len(coh_rows) != expected_raw_count:
        raise CanonicalTransferDriftError(
            f"RAW_COUNT_DRIFT: expected {expected_raw_count}, got {len(coh_rows)}"
        )
    if len(coh_txs) != expected_tx_count:
        raise CanonicalTransferDriftError(
            f"TX_COUNT_DRIFT: expected {expected_tx_count}, got {len(coh_txs)}"
        )
    if len(coh_led) != expected_ledger_count:
        raise CanonicalTransferDriftError(
            f"LEDGER_COUNT_DRIFT: expected {expected_ledger_count}, got {len(coh_led)}"
        )

    actual_set_digest = compute_accession_hash_digest(coh_rows)
    if actual_set_digest != expected_set_digest:
        raise CanonicalTransferDriftError(
            f"SET_DIGEST_DRIFT: expected {expected_set_digest}, got {actual_set_digest}"
        )

    for row in coh_rows:
        acc, xml_text, stored_hash = row[0], row[6], row[7]
        if _sha256_text(xml_text) != stored_hash:
            raise CanonicalTransferConflictError(f"COHORT_XML_HASH_MISMATCH:{acc}")

    inserted_raw = 0
    inserted_tx = 0
    inserted_led = 0
    audit_events_inserted = 0

    with psycopg2.connect(canonical_dsn) as can_conn:
        with can_conn.cursor() as cur_can:
            cur_can.execute(
                """
                SELECT accession_number, content_hash
                FROM form4_raw_filings
                WHERE accession_number = ANY(%s)
                """,
                (accs,),
            )
            existing_hashes = dict(cur_can.fetchall())

            for row in coh_rows:
                acc = row[0]
                incoming_hash = (
                    ("0" * 64)
                    if (inject_conflict_accession and acc == inject_conflict_accession)
                    else row[7]
                )
                if acc in existing_hashes:
                    if existing_hashes[acc] != incoming_hash:
                        raise CanonicalTransferConflictError(f"CANONICAL_CONTENT_HASH_CONFLICT:{acc}")
                    continue
                from analyst_dashboard.smart_money.form4_parser import verify_form4_xml_issuer_cik
                verify_form4_xml_issuer_cik(row[6], row[1], accession_number=acc)
                cur_can.execute(
                    """
                    INSERT INTO form4_raw_filings (
                        accession_number, cik, ticker, company_name, filing_date,
                        accepted_datetime, xml_content, content_hash, source_url, created_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (*row[:7], incoming_hash, row[8], row[9]),
                )
                inserted_raw += cur_can.rowcount

            for tx in coh_txs:
                if tx[1] in existing_hashes:
                    continue
                cur_can.execute(
                    """
                    INSERT INTO form4_parsed_transactions (
                        transaction_id, accession_number, transaction_date, transaction_code,
                        shares, price_per_share, total_value_usd, reporting_owner_name,
                        reporting_owner_role, is_director, is_officer, is_ten_percent,
                        officer_title, ownership_type, is_derivative, signal_type,
                        acquired_disposed, is_positive_buying_conviction,
                        is_open_market_purchase_evidence, created_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (transaction_id) DO NOTHING
                    """,
                    tx,
                )
                inserted_tx += cur_can.rowcount

            cur_can.execute(
                """
                SELECT accession_number
                FROM sm_source_availability_ledger
                WHERE accession_number = ANY(%s)
                """,
                (accs,),
            )
            existing_led = {row[0] for row in cur_can.fetchall()}
            for led in coh_led:
                if led[0] in existing_led:
                    continue
                cur_can.execute(
                    """
                    INSERT INTO sm_source_availability_ledger (
                        accession_number, public_availability_at, source, source_reference, recorded_at
                    )
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    led,
                )
                inserted_led += cur_can.rowcount

            if inserted_raw > 0 or inserted_tx > 0 or inserted_led > 0:
                payload = {
                    "verified_cohort_count": len(coh_rows),
                    "set_digest": actual_set_digest,
                    "excluded_unresolved_count": len(excluded_set),
                    "excluded_accessions": excluded_set,
                    "inserted_raw": inserted_raw,
                    "inserted_tx": inserted_tx,
                    "inserted_led": inserted_led,
                }
                event_hash = _sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))
                cur_can.execute(
                    """
                    INSERT INTO sm_audit_events (event_id, event_type, subject_id, payload, event_hash)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (
                        str(uuid.uuid4()),
                        "COHORT_CANONICAL_TRANSFER",
                        "finance_smart_money_cohort_001",
                        Json(payload),
                        event_hash,
                    ),
                )
                audit_events_inserted = cur_can.rowcount

    return {
        "verified_cohort_count": len(coh_rows),
        "set_digest": actual_set_digest,
        "excluded_unresolved_count": len(excluded_set),
        "excluded_accessions": excluded_set,
        "inserted_raw": inserted_raw,
        "inserted_tx": inserted_tx,
        "inserted_led": inserted_led,
        "audit_events_inserted": audit_events_inserted,
    }
