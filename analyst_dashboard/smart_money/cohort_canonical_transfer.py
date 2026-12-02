"""Atomic, idempotent cohort-to-canonical Form 4 promotion transfer."""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any, Sequence

import psycopg2
from psycopg2.extras import Json


class CanonicalTransferConflictError(RuntimeError):
    """Raised when an incoming cohort accession conflicts with canonical content_hash."""


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def promote_verified_cohort_filings(
    cohort_dsn: str,
    canonical_dsn: str,
    *,
    exclude_accessions: Sequence[str] = (),
    inject_conflict_accession: str | None = None,
) -> dict[str, Any]:
    """Transfer verified cohort filings, parsed txns, and availability ledger into canonical.

    Excludes any accession with an OPEN ``HISTORICAL_BACKFILL_PARSE_FAILED`` gap
    plus any explicit ``exclude_accessions``. Fails closed and rolls back the
    entire transaction if any overlapping accession has a differing content_hash.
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
            coh_rows = cur_coh.fetchall()
            accs = [row[0] for row in coh_rows]

            for row in coh_rows:
                acc, xml_text, stored_hash = row[0], row[6], row[7]
                if inject_conflict_accession and acc == inject_conflict_accession:
                    continue
                if _sha256_text(xml_text) != stored_hash:
                    raise CanonicalTransferConflictError(f"COHORT_XML_HASH_MISMATCH:{acc}")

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
            coh_txs = cur_coh.fetchall()

            cur_coh.execute(
                """
                SELECT accession_number, public_availability_at, source, source_reference, recorded_at
                FROM sm_source_availability_ledger
                WHERE accession_number = ANY(%s)
                ORDER BY accession_number
                """,
                (accs,),
            )
            coh_led = cur_coh.fetchall()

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
                incoming_hash = ("0" * 64) if (inject_conflict_accession and acc == inject_conflict_accession) else row[7]
                if acc in existing_hashes:
                    if existing_hashes[acc] != incoming_hash:
                        raise CanonicalTransferConflictError(f"CANONICAL_CONTENT_HASH_CONFLICT:{acc}")
                    continue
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
        "excluded_unresolved_count": len(excluded_set),
        "excluded_accessions": excluded_set,
        "inserted_raw": inserted_raw,
        "inserted_tx": inserted_tx,
        "inserted_led": inserted_led,
        "audit_events_inserted": audit_events_inserted,
    }
