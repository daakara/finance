"""Focused offline tests for Issue #165 reliability patch:
1. Durable restore receipts (persisted, SHA-bound, pre-arming timestamp gated)
2. Outbound timing evidence (monotonic pacing, redirects, secret stripping, fail-closed telemetry)
3. Explicit readiness separation (preparation vs worker readiness vs auth vs slot, no late-start fallback)
4. Coverage continuity across grants and unresolved gaps
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
import requests

from analyst_dashboard.data.sec_edgar_fetcher import SecRateLimiter
from analyst_dashboard.smart_money.cohort_catalog import resolve_cohort_coverage_start
from analyst_dashboard.smart_money.continuous_authorization import COHORT_CIKS, SCOPE_TRIAL_10
from analyst_dashboard.smart_money.continuous_pipeline import (
    ContinuousOutboundSession,
    evaluate_outbound_pacing,
)
from analyst_dashboard.smart_money.smart_money_scheduler import CohortPilotScheduler
from analyst_dashboard.smart_money.storage.backup.restore_verifier import (
    BackupRestoreVerifier,
    restore_receipt_filename,
    update_restore_cleanup_status,
    verify_restore_prerequisite,
)
from analyst_dashboard.smart_money.storage.backup.storage_adapter import (
    LocalOffVolumeStorageAdapter,
    compute_sha256,
)


def test_durable_restore_receipt_persists_and_fails_closed(tmp_path):
    backup_id = "sm-backup-20261130T205155Z-15f60f6a"
    adapter = LocalOffVolumeStorageAdapter(str(tmp_path))

    dump_src = tmp_path / "source.dump"
    dump_src.write_bytes(b"PGDMP_SYNTHETIC_ARCHIVE")
    dump_sha = compute_sha256(str(dump_src))
    adapter.upload_file(str(dump_src), f"smart_money_{backup_id}.dump")

    manifest_src = tmp_path / "source_manifest.json"
    original_manifest = {
        "backup_id": backup_id,
        "dump_filename": f"smart_money_{backup_id}.dump",
        "artifact_sha256": dump_sha,
        "postgres_major_version": 16,
        "restore_verified": False,
        "restore_validation_status": "PENDING_VERIFICATION",
    }
    manifest_src.write_text(json.dumps(original_manifest), encoding="utf-8")
    adapter.upload_file(str(manifest_src), f"manifest_{backup_id}.json")

    fake_cur = MagicMock()
    fake_cur.fetchone.side_effect = [
        (160015,),  # SHOW server_version_num
    ] + [{"count": 0} for _ in range(12)] + [None]
    fake_cur.fetchall.side_effect = [
        [{"table_name": t} for t in [
            "scanner_active_snapshots", "scanner_snapshots", "form4_raw_filings",
            "sm_run_requests", "form4_parsed_transactions", "governed_issuers",
            "sm_amendments", "sm_audit_events", "sm_reconciliation_receipts",
            "sm_schema_migrations", "sm_source_availability_ledger", "sm_source_gaps",
        ]],
        [
            {"tgname": "trg_raw_filings_immutable", "relname": "form4_raw_filings", "tgenabled": "O", "tgtype": 27, "proname": "abort_immutable_record", "function_schema": "public"},
            {"tgname": "trg_receipts_append_only", "relname": "sm_reconciliation_receipts", "tgenabled": "O", "tgtype": 27, "proname": "abort_immutable_record", "function_schema": "public"},
            {"tgname": "trg_snapshots_append_only", "relname": "scanner_snapshots", "tgenabled": "O", "tgtype": 27, "proname": "abort_immutable_record", "function_schema": "public"},
            {"tgname": "trg_audit_append_only", "relname": "sm_audit_events", "tgenabled": "O", "tgtype": 27, "proname": "abort_immutable_record", "function_schema": "public"},
        ],
    ]
    fake_conn = MagicMock()
    fake_conn.cursor.return_value.__enter__.return_value = fake_cur

    with (
        patch("analyst_dashboard.smart_money.storage.backup.restore_verifier.find_pg_binary", return_value="pg_restore"),
        patch("analyst_dashboard.smart_money.storage.backup.restore_verifier.subprocess.run", return_value=MagicMock(returncode=0)),
        patch("analyst_dashboard.smart_money.storage.backup.restore_verifier.psycopg2.connect", return_value=fake_conn),
        patch("analyst_dashboard.smart_money.storage.backup.restore_verifier.PostgresSmartMoneyRepository") as mock_repo,
    ):
        mock_repo.return_value.get_latest_active_snapshot.return_value = None
        receipt = BackupRestoreVerifier(storage_adapter=adapter).verify_backup(
            backup_id=backup_id,
            target_dsn="postgresql://postgres:SUPER_SECRET_PWD@127.0.0.1:5432/arx_disposable_restore",
            require_active_snapshot=False,
        )

    assert receipt["status"] == "VERIFIED_RECOVERABLE"
    assert receipt["dump_sha256"] == dump_sha
    assert "SUPER_SECRET_PWD" not in json.dumps(receipt)
    assert receipt["disposable_target"] == "loopback:5432/arx_disposable_restore"
    # Original manifest remains untouched
    persisted_manifest = json.loads((tmp_path / f"manifest_{backup_id}.json").read_text(encoding="utf-8"))
    assert persisted_manifest["restore_validation_status"] == "PENDING_VERIFICATION"

    # Simulate process restart with a fresh adapter instance
    fresh_adapter = LocalOffVolumeStorageAdapter(str(tmp_path))
    verified_at = datetime.fromisoformat(receipt["verified_at"].replace("Z", "+00:00"))
    loaded = verify_restore_prerequisite(
        fresh_adapter, backup_id, dump_sha, as_of_utc=verified_at,
    )
    assert loaded["backup_id"] == backup_id

    # Cleanup status update preserves hash verification
    update_restore_cleanup_status(fresh_adapter, backup_id, "DROPPED_CLEANLY")
    loaded_clean = verify_restore_prerequisite(
        fresh_adapter, backup_id, dump_sha, as_of_utc=verified_at, require_cleanup_status=True,
    )
    assert loaded_clean["cleanup_status"] == "DROPPED_CLEANLY"

    # Missing, wrong SHA, later verification, or tampered receipt must fail closed
    with pytest.raises(RuntimeError, match="RESTORE_PREREQUISITE_MISSING"):
        verify_restore_prerequisite(fresh_adapter, "missing-backup", dump_sha, as_of_utc=verified_at)
    with pytest.raises(RuntimeError, match="RESTORE_PREREQUISITE_SHA_MISMATCH"):
        verify_restore_prerequisite(fresh_adapter, backup_id, "0" * 64, as_of_utc=verified_at)
    with pytest.raises(RuntimeError, match="RESTORE_PREREQUISITE_AFTER_ARMING"):
        verify_restore_prerequisite(
            fresh_adapter, backup_id, dump_sha, as_of_utc=datetime(2026, 11, 30, 1, 0, tzinfo=timezone.utc),
        )
    receipt_path = tmp_path / restore_receipt_filename(backup_id)
    tampered = json.loads(receipt_path.read_text(encoding="utf-8"))
    tampered["status"] = "FAILED"
    receipt_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RuntimeError, match="RESTORE_PREREQUISITE_TAMPERED"):
        verify_restore_prerequisite(fresh_adapter, backup_id, dump_sha, as_of_utc=verified_at)


def test_sec_rate_limiter_deterministic_monotonic_pacing():
    mono_clock = [100.0]
    wall_clock = [1796074200.0]
    sleeps = []

    def fake_sleep(secs: float) -> None:
        sleeps.append(round(secs, 6))
        mono_clock[0] += secs
        wall_clock[0] += secs

    with (
        patch("analyst_dashboard.data.sec_edgar_fetcher.time.monotonic", side_effect=lambda: mono_clock[0]),
        patch("analyst_dashboard.data.sec_edgar_fetcher.time.time", side_effect=lambda: wall_clock[0]),
        patch("analyst_dashboard.data.sec_edgar_fetcher.time.sleep", side_effect=fake_sleep),
    ):
        limiter = SecRateLimiter(max_per_second=5.0)
        d1 = limiter.acquire()
        assert d1["limiter_decision"] == "IMMEDIATE"
        assert d1["waited_sec"] == 0.0
        assert d1["since_last_request_monotonic_sec"] is None

        mono_clock[0] += 0.08
        wall_clock[0] += 0.08
        d2 = limiter.acquire()
        assert d2["limiter_decision"] == "THROTTLED"
        assert d2["waited_sec"] == pytest.approx(0.12, abs=1e-6)
        assert d2["since_last_request_monotonic_sec"] == pytest.approx(0.20, abs=1e-6)
        assert sleeps == [0.12]


def test_outbound_session_persists_redirects_and_fails_closed_on_telemetry_error():
    persisted = []
    issuers = [{"ticker": t, "cik": c} for t, c in COHORT_CIKS.items()]
    session = ContinuousOutboundSession(
        rate_limiter=SecRateLimiter(max_per_second=5.0),
        issuers=issuers,
        allow_test_mode=True,
        cohort_send_guard=lambda: None,
        telemetry_sink=persisted.append,
    )
    session.current_trial_id = "ARX-TRIAL-10-ISSUER-001"
    session.current_slot_id = "2026-11-30:SLOT_3:1630"
    session.current_grant_ref = "c71e8432a9018e47bf1025a183d94f20"
    session.set_current_issuer("NVDA")

    redirect_resp = requests.Response()
    redirect_resp.status_code = 302
    redirect_resp.url = "https://data.sec.gov/submissions/CIK0001045810.json?secret=DROP_ME"
    redirect_resp.request = requests.Request("GET", redirect_resp.url).prepare()
    redirect_resp.headers["Location"] = "https://www.sec.gov/Archives/edgar/data/1045810/form4.xml?token=SECRET_Q"
    redirect_resp._content = b""
    redirect_resp.raw = None

    final_resp = requests.Response()
    final_resp.status_code = 200
    final_resp.url = "https://www.sec.gov/Archives/edgar/data/1045810/form4.xml?token=SECRET_Q"
    final_resp._content = b"<ownershipDocument/>"
    final_resp.raw = None

    from requests.adapters import HTTPAdapter
    with patch.object(HTTPAdapter, "send", side_effect=[redirect_resp, final_resp]):
        resp = session.get(
            "https://data.sec.gov/submissions/CIK0001045810.json?secret=DROP_ME",
            headers={"Authorization": "Bearer TOP_SECRET", "User-Agent": "ARX test@example.com"},
        )
    assert resp.status_code == 200
    assert len(persisted) == 2
    assert {ev["url"] for ev in persisted} == {
        "https://data.sec.gov/submissions/CIK0001045810.json",
        "https://www.sec.gov/Archives/edgar/data/1045810/form4.xml",
    }
    assert {ev["seq"] for ev in persisted} == {1, 2}
    assert persisted[0]["slot_id"] == "2026-11-30:SLOT_3:1630"
    assert persisted[0]["grant_ref"] == "c71e8432a9018e47bf1025a183d94f20"
    dumped = json.dumps(persisted)
    assert "SECRET_Q" not in dumped
    assert "DROP_ME" not in dumped
    assert "TOP_SECRET" not in dumped
    ordered = sorted(persisted, key=lambda ev: ev["seq"])
    assert evaluate_outbound_pacing(ordered, max_rps=5.0, telemetry_failures=session.telemetry_failures) == "VERIFIED"

    # Telemetry failure cannot produce a VERIFIED pacing claim
    failing_session = ContinuousOutboundSession(
        rate_limiter=SecRateLimiter(max_per_second=5.0),
        issuers=issuers,
        allow_test_mode=True,
        cohort_send_guard=lambda: None,
        telemetry_sink=lambda _ev: (_ for _ in ()).throw(RuntimeError("SINK_DOWN")),
    )
    failing_session.set_current_issuer("NVDA")
    with patch.object(HTTPAdapter, "send", return_value=final_resp):
        failing_session.get("https://data.sec.gov/submissions/CIK0001045810.json")
    assert len(failing_session.telemetry_failures) == 1
    assert evaluate_outbound_pacing(
        failing_session.transmission_log,
        max_rps=5.0,
        telemetry_failures=failing_session.telemetry_failures,
    ) == "UNVERIFIED"


def test_explicit_readiness_separates_prep_worker_auth_and_slot_no_late_fallback(monkeypatch):
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_ISSUED_AT", "2026-11-30T21:15:00Z")
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_EXPIRES_AT", "2026-11-30T21:45:00Z")
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_SCOPE", SCOPE_TRIAL_10)
    scheduler = CohortPilotScheduler()

    prep_time = datetime(2026, 11, 30, 20, 52, 53, tzinfo=timezone.utc)
    slot_open = datetime(2026, 11, 30, 21, 30, 3, tzinfo=timezone.utc)

    # 1. Preparation complete alone does NOT make worker ready
    no_worker = scheduler.evaluate_readiness(
        now=slot_open,
        preparation_completed_at=prep_time,
        restore_verified=True,
        worker_ready_at=None,
        owner_lock_acquired=False,
    )
    assert no_worker["ready"] is False
    assert no_worker["preparation_ok"] is True
    assert no_worker["worker_ready_ok"] is False
    assert no_worker["reason"] == "WORKER_NOT_READY"

    # 2. Armed worker ready at 21:17:35Z (~12.4m before 21:30:00Z) breaches explicit 15m lead rule
    late_worker = scheduler.evaluate_readiness(
        now=slot_open,
        preparation_completed_at=prep_time,
        restore_verified=True,
        worker_ready_at=datetime(2026, 11, 30, 21, 17, 35, tzinfo=timezone.utc),
        owner_lock_acquired=True,
        min_readiness_lead_sec=900.0,
    )
    assert late_worker["ready"] is False
    assert late_worker["reason"] == "READINESS_LEAD_TIME_NOT_MET"
    assert late_worker["readiness_lead_sec"] == pytest.approx(745.0)

    # 3. Armed worker ready 16m before slot passes all four gates
    ready = scheduler.evaluate_readiness(
        now=slot_open,
        preparation_completed_at=prep_time,
        restore_verified=True,
        worker_ready_at=datetime(2026, 11, 30, 21, 14, 0, tzinfo=timezone.utc),
        owner_lock_acquired=True,
        min_readiness_lead_sec=900.0,
    )
    assert ready["ready"] is True
    assert ready["slot_id"] == "2026-11-30:SLOT_3:1630"

    # 4. Outside slot window (21:41Z): no late-start fallback
    past_slot = scheduler.evaluate_readiness(
        now=datetime(2026, 11, 30, 21, 41, 0, tzinfo=timezone.utc),
        preparation_completed_at=prep_time,
        restore_verified=True,
        worker_ready_at=datetime(2026, 11, 30, 21, 14, 0, tzinfo=timezone.utc),
        owner_lock_acquired=True,
    )
    assert past_slot["ready"] is False
    assert past_slot["slot_eligible"] is False


def test_coverage_start_preserves_inter_grant_horizon_and_unresolved_gap():
    prior_wm = "2026-11-30T21:30:06+00:00"
    new_grant = datetime(2026, 12, 1, 14, 0, tzinfo=timezone.utc)
    assert resolve_cohort_coverage_start(prior_wm, "2026-11-30T21:15:00+00:00", new_grant) == datetime(
        2026, 11, 30, 21, 30, 6, tzinfo=timezone.utc,
    )
    assert resolve_cohort_coverage_start(None, "2026-11-30T21:15:00+00:00", new_grant) == datetime(
        2026, 11, 30, 21, 15, 0, tzinfo=timezone.utc,
    )
