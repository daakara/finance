"""Tests for issuer-bound load_scope_excluded_accessions filtering across readers & validator."""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest

from analyst_dashboard.data.sec_edgar_fetcher import _validate_issuer_reconciliation_receipt
from analyst_dashboard.smart_money.storage.postgres_repository import (
    PostgresSmartMoneyRepository,
    compute_canonical_receipt_hash,
)

LENNAR_4 = [
    "0001193125-26-397059",
    "0001193125-26-403089",
    "0001193125-26-409451",
    "0001193125-26-414744",
]
DVA_ACC = "0001193125-26-438090"
SIRI_ACC = "0001193125-26-445930"
EXCLUDED_6 = [*LENNAR_4, DVA_ACC, SIRI_ACC]
TRUE_BRKB_7 = [
    "0001728451-26-000003",
    "0001728451-26-000004",
    "0001728451-26-000005",
    "0001193125-26-463989",
    "0001193125-26-464003",
    "0001193125-26-465872",
    "0001193125-26-468887",
]


def test_bulk_transactions_as_of_filters_only_bound_issuer_cik() -> None:
    """Radar bulk reader excludes accessions bound to BRK-B CIK without affecting AAPL."""
    fake_cur = MagicMock()
    # 1) governed_issuers query, 2) effective_query rows
    fake_cur.fetchall.side_effect = [
        [
            {"cik": "0001067983", "ticker": "BRK-B", "ticker_aliases": []},
            {"cik": "0000320193", "ticker": "AAPL", "ticker_aliases": []},
        ],
        [
            {
                "transaction_id": "tx-true",
                "accession_number": "0001728451-26-000005",
                "symbol": "BRK-B",
                "issuer_cik": "0001067983",
            },
            {
                "transaction_id": "tx-dva",
                "accession_number": DVA_ACC,
                "symbol": "BRK-B",
                "issuer_cik": "0001067983",
            },
            {
                "transaction_id": "tx-siri",
                "accession_number": SIRI_ACC,
                "symbol": "BRK-B",
                "issuer_cik": "0001067983",
            },
            {
                "transaction_id": "tx-aapl",
                "accession_number": DVA_ACC,
                "symbol": "AAPL",
                "issuer_cik": "0000320193",
            },
        ],
    ]
    fake_conn = MagicMock()
    fake_conn.cursor.return_value.__enter__.return_value = fake_cur

    def _fake_loader(_cur: Any, issuer_cik: str | None = None) -> set[str]:
        if issuer_cik == "0001067983":
            return {DVA_ACC, SIRI_ACC}
        return set()

    repo = PostgresSmartMoneyRepository("postgresql://unused")
    with patch(
        "analyst_dashboard.smart_money.storage.postgres_repository.load_scope_excluded_accessions",
        side_effect=_fake_loader,
    ):
        res = repo.get_bulk_transactions_as_of(
            as_of_watermark="2026-11-30T21:15:00Z",
            symbols=["BRK-B", "AAPL"],
            min_date="2026-09-01",
            conn=fake_conn,
        )

    assert [r["accession_number"] for r in res["BRK-B"]] == ["0001728451-26-000005"]
    assert [r["accession_number"] for r in res["AAPL"]] == [DVA_ACC]


def test_receipt_validator_excludes_scope_corrected_accessions_for_contract_cik() -> None:
    """UNINVENTORIED_FILINGS_PRESENT excludes only accessions bound to contract_cik."""
    inv = sorted(TRUE_BRKB_7)
    source_hashes = {acc: f"hash-{acc}" for acc in inv}
    start = datetime(2026, 9, 1, 0, 0, 0, tzinfo=timezone.utc)
    end = datetime(2026, 11, 30, 21, 15, 0, tzinfo=timezone.utc)
    rec_hash = compute_canonical_receipt_hash(
        schema_version=2,
        ticker="BRK-B",
        issuer_cik="0001067983",
        interval_start=start,
        interval_end=end,
        certified_watermark=end,
        receipt_version=2,
        supersedes_receipt_id="571023f0-11b0-57d8-bf3b-b0384d89486d",
        accession_inventory=inv,
        source_hashes=source_hashes,
        material_gaps=[],
        zero_activity_proof=None,
    )
    receipt = {
        "receipt_id": str(uuid.uuid4()),
        "interval_start": start,
        "interval_end": end,
        "certified_watermark": end,
        "receipt_version": 2,
        "supersedes_receipt_id": "571023f0-11b0-57d8-bf3b-b0384d89486d",
        "expected_count": 7,
        "accounted_count": 7,
        "missing_count": 0,
        "material_gap_count": 0,
        "coverage_status": "COMPLETE",
        "reconciliation_hash": rec_hash,
        "failure_reasons": {
            "schema_version": 2,
            "ticker": "BRK-B",
            "issuer_cik": "0001067983",
            "accession_inventory": inv,
            "source_hashes": source_hashes,
            "material_gaps": [],
        },
    }

    fake_cur = MagicMock()
    # 1) source filings check, 2) supersession check (None), 3) uninventoried count (0)
    fake_cur.fetchall.return_value = [
        {
            "accession_number": acc,
            "cik": "0001067983",
            "ticker": "BRK-B",
            "content_hash": f"hash-{acc}",
            "public_availability_at": end,
        }
        for acc in inv
    ]
    fake_cur.fetchone.side_effect = [
        {"receipt_id": "571023f0-11b0-57d8-bf3b-b0384d89486d", "receipt_version": 1},
        None,
        {"cnt": 0},
    ]

    with patch(
        "analyst_dashboard.smart_money.storage.postgres_repository.load_scope_excluded_accessions",
        return_value=set(EXCLUDED_6),
    ) as mock_loader:
        ok, _, err = _validate_issuer_reconciliation_receipt(
            receipt, clean_ticker="BRK-B", clean_cik="0001067983", cur=fake_cur
        )

    assert err is None and ok is True
    mock_loader.assert_called_once_with(fake_cur, issuer_cik="0001067983")


@pytest.mark.skipif(
    not os.environ.get("SMART_MONEY_TEST_PG_DSN"),
    reason="Set SMART_MONEY_TEST_PG_DSN to run live disposable PG16 verification",
)
def test_pg16_brkb_17_to_13_scoped_correction_and_isolation() -> None:
    """Full disposable PG16 proof: 17 pre-correction rows -> 13 Berkshire rows after correction."""
    import psycopg2
    from analyst_dashboard.analyzers.smart_money import SmartMoneyEngine
    from analyst_dashboard.data.sec_edgar_fetcher import SecEdgarFetcher
    from analyst_dashboard.smart_money.storage.postgres_schema import initialize_postgres_schema
    import api.routes.analytics as analytics_mod

    dsn = os.environ["SMART_MONEY_TEST_PG_DSN"]
    fixture = json.loads(open(os.environ["BRKB_FIXTURE_JSON"]).read())

    conn = psycopg2.connect(dsn)
    initialize_postgres_schema(conn)
    with conn.cursor() as cur:
        for g in fixture["gov"]:
            cur.execute(
                "INSERT INTO governed_issuers (ticker, cik, company_name, manifest_hash, universe_build_id) "
                "VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING;",
                (g["ticker"], g["cik"], g.get("company_name", g["ticker"]), g.get("manifest_hash", "t"), g.get("universe_build_id", "t")),
            )
        cur.execute(
            "INSERT INTO governed_issuers (ticker, cik, company_name, manifest_hash, universe_build_id) "
            "VALUES ('AAPL', '0000320193', 'Apple Inc.', 't', 't') ON CONFLICT DO NOTHING;"
        )
        cur.execute(
            """
            INSERT INTO scanner_snapshots (
                snapshot_id, scanner_id, run_id, api_contract_version, ruleset_version,
                evidence_schema_version, score_model_version, data_provenance_version,
                universe_version, freshness_policy_version, implementation_release_sha,
                semantic_fingerprint, generated_at, data_as_of, status_at_publication,
                universe_id, universe_size, matched_count, results_json,
                provenance_json, freshness_json, publication_decision
            ) VALUES (
                'SNAP_SM_ACTIVE_1796380311_fa5eb83e', 'SMART_MONEY', 'run_1', '1.0', '1.0',
                '1.0', '1.0', '1.0', '1.0', '1.0', '0e6adf12',
                'fp_1', '2026-12-04T10:32:08Z', '2026-11-30T21:30:07.108187Z', 'COMPLETE',
                'GOV_CORE', 15, 0, '[]'::jsonb, '{}'::jsonb, '{}'::jsonb, 'PUBLISHED'
            ) ON CONFLICT DO NOTHING;
            """
        )
        cur.execute(
            "INSERT INTO scanner_active_snapshots (scan_type, active_snapshot_id, published_by) "
            "VALUES ('SMART_MONEY', 'SNAP_SM_ACTIVE_1796380311_fa5eb83e', 'op') ON CONFLICT DO NOTHING;"
        )
        cur.execute(
            """
            INSERT INTO sm_reconciliation_receipts (
                receipt_id, interval_start, interval_end, certified_watermark,
                receipt_version, expected_count, accounted_count, missing_count,
                material_gap_count, coverage_status, failure_reasons, reconciliation_hash, release_sha
            ) VALUES (
                'fbcf97a2-d5da-4a47-adda-80ef31de3270', '2026-09-01T00:00:00Z', '2026-11-30T21:30:07.108187Z', '2026-11-30T21:30:07.108187Z',
                1, 16, 16, 0, 0, 'COMPLETE', %s::jsonb, 'nvda-hash', '7de109ca'
            );
            """,
            (json.dumps({"schema_version": 2, "ticker": "NVDA", "issuer_cik": "0001045810", "accession_inventory": [], "source_hashes": {}}),),
        )
        prior_id = "571023f0-11b0-57d8-bf3b-b0384d89486d"
        cur.execute(
            """
            INSERT INTO sm_reconciliation_receipts (
                receipt_id, interval_start, interval_end, certified_watermark,
                receipt_version, expected_count, accounted_count, missing_count,
                material_gap_count, coverage_status, failure_reasons, reconciliation_hash, release_sha
            ) VALUES (
                %s, '2026-09-01T00:00:00Z', '2026-11-30T21:15:00Z', '2026-11-30T21:15:00Z',
                1, 6, 6, 0, 0, 'COMPLETE', %s::jsonb, 'prior-brkb', '0dad794e'
            );
            """,
            (prior_id, json.dumps({"schema_version": 2, "ticker": "BRK-B", "issuer_cik": "0001067983", "backfill_budget_key": "BRK-B:0001067983:2026-11-30", "accession_inventory": [], "source_hashes": {}})),
        )

        source_hashes_all: Dict[str, str] = {}
        for acc, cik, ticker, cname, fdate, acc_dt, chash, surl in fixture["filings"]:
            source_hashes_all[acc] = chash
            cur.execute(
                "INSERT INTO form4_raw_filings (accession_number, cik, ticker, company_name, filing_date, accepted_datetime, xml_content, content_hash, source_url) "
                "VALUES (%s, %s, %s, %s, %s, %s, '<ownershipDocument/>', %s, %s);",
                (acc, cik, ticker, cname, fdate, acc_dt, chash, surl),
            )
        for acc, pub_at, src, sref in fixture["ledger"]:
            cur.execute(
                "INSERT INTO sm_source_availability_ledger (accession_number, public_availability_at, source, source_reference) VALUES (%s, %s, %s, %s);",
                (acc, pub_at, src, sref),
            )
        for tx in fixture["txs"]:
            cur.execute(
                """
                INSERT INTO form4_parsed_transactions (
                    transaction_id, accession_number, transaction_date, transaction_code,
                    shares, price_per_share, total_value_usd,
                    reporting_owner_name, reporting_owner_role, is_director, is_officer,
                    is_ten_percent, officer_title, ownership_type, is_derivative,
                    signal_type, acquired_disposed, is_positive_buying_conviction, is_open_market_purchase_evidence
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                """,
                (
                    tx["transaction_id"], tx["accession_number"], tx["transaction_date"], tx["transaction_code"],
                    tx["shares"], tx["price_per_share"], tx["total_value_usd"],
                    tx["reporting_owner_name"], tx["reporting_owner_role"], tx["is_director"], tx["is_officer"],
                    tx["is_ten_percent"], tx["officer_title"], tx["ownership_type"], tx["is_derivative"],
                    tx["signal_type"], tx["acquired_disposed"], tx["is_positive_buying_conviction"], tx["is_open_market_purchase_evidence"],
                ),
            )
        # Unrelated issuer AAPL
        cur.execute(
            "INSERT INTO form4_raw_filings (accession_number, cik, ticker, company_name, filing_date, accepted_datetime, xml_content, content_hash, source_url) "
            "VALUES ('0000320193-26-000001', '0000320193', 'AAPL', 'Apple Inc.', '2026-10-15', '2026-10-15T20:00:00Z', '<ownershipDocument/>', 'aapl-h1', 'https://sec.gov/aapl');"
        )
        cur.execute(
            "INSERT INTO sm_source_availability_ledger (accession_number, public_availability_at, source, source_reference) "
            "VALUES ('0000320193-26-000001', '2026-10-15T20:00:00Z', 'SEC_EDGAR_PILOT_PROD', 'https://sec.gov/aapl');"
        )
        cur.execute(
            """
            INSERT INTO form4_parsed_transactions (
                transaction_id, accession_number, transaction_date, transaction_code,
                shares, price_per_share, total_value_usd,
                reporting_owner_name, reporting_owner_role, is_director, is_officer,
                is_ten_percent, officer_title, ownership_type, is_derivative,
                signal_type, acquired_disposed, is_positive_buying_conviction, is_open_market_purchase_evidence
            ) VALUES ('aapl-tx-1', '0000320193-26-000001', '2026-10-14', 'S', 100, 220, 22000, 'Cook Tim', 'CEO', false, true, false, 'CEO', 'D', false, 'OPEN_MARKET_SALE', 'D', false, false);
            """
        )
    conn.commit()

    env_patch = {
        "SMART_MONEY_DATABASE_URL": dsn,
        "ARX_STORAGE_BACKEND": "postgres",
        "ARX_SMART_MONEY_POSTGRES_READ_ENABLED": "true",
        "ARX_CONTINUOUS_INGESTION_AUTHORIZED": "true",
    }
    repo_obj = PostgresSmartMoneyRepository(dsn)
    with patch.dict(os.environ, env_patch):
        wm_before = repo_obj.get_latest_watermark()
        with conn.cursor() as cur:
            cur.execute("SELECT active_snapshot_id FROM scanner_active_snapshots WHERE scan_type = 'SMART_MONEY';")
            snap_before = cur.fetchone()[0]

        dated_before = SmartMoneyEngine.evaluate_smart_money_feeds(
            symbol="BRK-B", window_days=90, include_curated=False, as_of="2026-11-30T21:15:00Z", replay_mode="PUBLIC_AVAILABLE"
        )
        bulk_before = repo_obj.get_bulk_transactions_as_of(
            as_of_watermark="2026-11-30T21:15:00Z", symbols=["BRK-B", "AAPL"], min_date="2026-09-01", conn=conn
        )
        assert len(dated_before["feeds"]["sec_form4"]["observations"]) == 17
        assert len(bulk_before["BRK-B"]) == 17
        assert len(bulk_before["AAPL"]) == 1

        # Apply scoped correction: 4 Lennar + 1 DVA + 1 SIRI
        brkb_start = datetime(2026, 9, 1, 0, 0, 0, tzinfo=timezone.utc)
        brkb_end = datetime(2026, 11, 30, 21, 15, 0, tzinfo=timezone.utc)
        source_hashes_7 = {k: v for k, v in source_hashes_all.items() if k not in {DVA_ACC, SIRI_ACC}}
        inv_7 = sorted(source_hashes_7.keys())
        rec_id = str(uuid.uuid4())
        rec_hash = compute_canonical_receipt_hash(
            schema_version=2, ticker="BRK-B", issuer_cik="0001067983",
            interval_start=brkb_start, interval_end=brkb_end, certified_watermark=brkb_end,
            receipt_version=2, supersedes_receipt_id=prior_id,
            accession_inventory=inv_7, source_hashes=source_hashes_7, material_gaps=[], zero_activity_proof=None,
        )
        audit_payload = {
            "correction_type": "THIRD_PARTY_ISSUER_SCOPE_EXCLUSION",
            "target_issuer_cik": "0001067983",
            "target_issuer_ticker": "BRK-B",
            "supersedes_receipt_id": prior_id,
            "excluded_accessions": [
                *[{"accession_number": a, "verified_issuer_cik": "0000920760", "verified_issuer": "LENNAR"} for a in LENNAR_4],
                {"accession_number": DVA_ACC, "verified_issuer_cik": "0000927066", "verified_symbol": "DVA"},
                {"accession_number": SIRI_ACC, "verified_issuer_cik": "0000908937", "verified_symbol": "SIRI"},
            ],
        }
        fr = {
            "schema_version": 2, "ticker": "BRK-B", "issuer_cik": "0001067983",
            "covered_tickers": ["BRK-B"], "covered_ciks": ["0001067983"],
            "backfill_budget_key": "BRK-B:0001067983:2026-11-30",
            "accession_inventory": inv_7, "source_hashes": source_hashes_7,
            "material_gaps": [], "excluded_third_party_accessions": EXCLUDED_6,
        }
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO sm_audit_events (event_id, event_type, subject_id, payload, event_hash) VALUES (%s, 'BRKB_ISSUER_SCOPE_CORRECTION', %s, %s::jsonb, 'corr-6');",
                (str(uuid.uuid4()), prior_id, json.dumps(audit_payload)),
            )
            cur.execute(
                """
                INSERT INTO sm_reconciliation_receipts (
                    receipt_id, interval_start, interval_end, certified_watermark,
                    receipt_version, supersedes_receipt_id, expected_count, accounted_count, missing_count,
                    material_gap_count, coverage_status, failure_reasons, reconciliation_hash, release_sha
                ) VALUES (%s, %s, %s, %s, 2, %s, 7, 7, 0, 0, 'COMPLETE', %s::jsonb, %s, '0e6adf12');
                """,
                (rec_id, brkb_start, brkb_end, brkb_end, prior_id, json.dumps(fr), rec_hash),
            )
        conn.commit()

        dated_after = SmartMoneyEngine.evaluate_smart_money_feeds(
            symbol="BRK-B", window_days=90, include_curated=False, as_of="2026-11-30T21:15:00Z", replay_mode="PUBLIC_AVAILABLE"
        )
        bulk_after = repo_obj.get_bulk_transactions_as_of(
            as_of_watermark="2026-11-30T21:15:00Z", symbols=["BRK-B", "AAPL"], min_date="2026-09-01", conn=conn
        )
        assert len(dated_after["feeds"]["sec_form4"]["observations"]) == 13
        assert len(bulk_after["BRK-B"]) == 13
        assert all(DVA_ACC not in t.get("sec_url", "") and SIRI_ACC not in t.get("sec_url", "") for t in dated_after["feeds"]["sec_form4"]["observations"])
        assert all(t["accession_number"] not in {DVA_ACC, SIRI_ACC} for t in bulk_after["BRK-B"])
        assert bulk_after["AAPL"] == bulk_before["AAPL"]

        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM form4_raw_filings WHERE cik = '0001067983';")
            assert cur.fetchone()[0] == 9
            cur.execute("SELECT count(*) FROM form4_parsed_transactions WHERE accession_number != '0000320193-26-000001';")
            assert cur.fetchone()[0] == 17

        fetcher = SecEdgarFetcher()
        with patch("analyst_dashboard.data.sec_edgar_fetcher.is_nvda_form4_shadow_scoring_enabled", return_value=True):
            env = fetcher.get_shadow_form4_envelope("BRK-B")
        assert env is not None and env["status"] == "AVAILABLE_WITH_RESULTS" and env["receipt_inventory_count"] == 7
        with patch.object(analytics_mod.sec_fetcher, "get_shadow_form4_envelope", return_value=env):
            prepared, prep_err = analytics_mod._validate_and_prepare_nvda_form4_envelope("BRK-B", env)
        assert prep_err is None and prepared is not None and len(prepared["items"]) == 7

        wm_after = repo_obj.get_latest_watermark()
        with conn.cursor() as cur:
            cur.execute("SELECT active_snapshot_id FROM scanner_active_snapshots WHERE scan_type = 'SMART_MONEY';")
            snap_after = cur.fetchone()[0]
        assert wm_before == wm_after
        assert snap_before == snap_after
    conn.close()
