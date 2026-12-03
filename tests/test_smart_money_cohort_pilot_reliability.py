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
        assert d1["since_last_admission_monotonic_sec"] is None
        assert "limiter_admitted_monotonic" in d1
        assert "request_start_monotonic" not in d1

        mono_clock[0] += 0.08
        wall_clock[0] += 0.08
        d2 = limiter.acquire()
        assert d2["limiter_decision"] == "THROTTLED"
        assert d2["waited_sec"] == pytest.approx(0.12, abs=1e-6)
        assert d2["since_last_admission_monotonic_sec"] == pytest.approx(0.20, abs=1e-6)
        assert sleeps == [0.12]


def test_outbound_session_persists_redirects_retries_failures_and_separates_admission_vs_socket_time():
    persisted = []
    issuers = [{"ticker": t, "cik": c} for t, c in COHORT_CIKS.items()]
    mono_clock = [200.0]
    wall_clock = [1796074200.0]

    def fake_sleep(secs: float) -> None:
        mono_clock[0] += secs
        wall_clock[0] += secs

    guard_calls = [0]

    def delayed_guard() -> None:
        guard_calls[0] += 1
        # Simulate non-zero DB advisory-lock query latency between limiter admission and socket send
        mono_clock[0] += 0.015
        wall_clock[0] += 0.015

    session = ContinuousOutboundSession(
        rate_limiter=SecRateLimiter(max_per_second=5.0),
        issuers=issuers,
        allow_test_mode=True,
        cohort_send_guard=delayed_guard,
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
    with (
        patch("analyst_dashboard.data.sec_edgar_fetcher.time.monotonic", side_effect=lambda: mono_clock[0]),
        patch("analyst_dashboard.data.sec_edgar_fetcher.time.time", side_effect=lambda: wall_clock[0]),
        patch("analyst_dashboard.data.sec_edgar_fetcher.time.sleep", side_effect=fake_sleep),
        patch("analyst_dashboard.smart_money.continuous_pipeline.time.monotonic", side_effect=lambda: mono_clock[0]),
        patch("analyst_dashboard.smart_money.continuous_pipeline.time.time", side_effect=lambda: wall_clock[0]),
        patch("analyst_dashboard.smart_money.continuous_pipeline.time.sleep", side_effect=fake_sleep),
        patch.object(HTTPAdapter, "send", side_effect=[
            redirect_resp,
            requests.ConnectionError("transient_reset"),
            final_resp,
        ]),
    ):
        with pytest.raises(requests.ConnectionError):
            session.get(
                "https://data.sec.gov/submissions/CIK0001045810.json?secret=DROP_ME",
                headers={"Authorization": "Bearer TOP_SECRET", "User-Agent": "ARX test@example.com"},
            )
        # Explicit retry on redirected document succeeds
        retry_resp = session.get("https://www.sec.gov/Archives/edgar/data/1045810/form4.xml?token=SECRET_Q")

    assert retry_resp.status_code == 200
    assert len(persisted) == 3
    ordered = sorted(persisted, key=lambda ev: ev["seq"])
    assert [ev["seq"] for ev in ordered] == [1, 2, 3]
    assert ordered[0]["attempt_kind"] == "INITIAL"
    assert ordered[1]["attempt_kind"] == "REDIRECT_HOP"
    assert ordered[1]["redirect_hop_index"] == 1
    assert "ConnectionError" in ordered[1]["error"]
    assert ordered[1]["socket_transmitted"] is True
    assert ordered[2]["attempt_kind"] == "RETRY"
    assert ordered[2]["attempt_number"] == 2
    assert ordered[2]["status_code"] == 200

    # Limiter admission timestamp must NOT equal or be mislabelled as socket transmission timestamp
    for ev in ordered:
        assert ev["socket_send_start_monotonic"] > ev["limiter_admitted_monotonic"]
        assert ev["socket_send_start_utc"] != ev["limiter_admitted_utc"]
    assert {ev["url"] for ev in ordered} == {
        "https://data.sec.gov/submissions/CIK0001045810.json",
        "https://www.sec.gov/Archives/edgar/data/1045810/form4.xml",
    }
    dumped = json.dumps(ordered)
    assert "SECRET_Q" not in dumped
    assert "DROP_ME" not in dumped
    assert "TOP_SECRET" not in dumped
    assert evaluate_outbound_pacing(persisted, max_rps=5.0, telemetry_failures=session.telemetry_failures) == "VERIFIED"
    assert evaluate_outbound_pacing(ordered, max_rps=5.0, telemetry_failures=session.telemetry_failures) == "VERIFIED"

    # Pre-socket guard failure still emits telemetry with socket_transmitted=False and None socket timestamps
    guard_fail_events = []
    guard_fail_session = ContinuousOutboundSession(
        rate_limiter=SecRateLimiter(max_per_second=5.0),
        issuers=issuers,
        allow_test_mode=True,
        cohort_send_guard=lambda: (_ for _ in ()).throw(RuntimeError("LOCK_LOST")),
        telemetry_sink=guard_fail_events.append,
    )
    guard_fail_session.set_current_issuer("NVDA")
    with pytest.raises(RuntimeError, match="LOCK_LOST"):
        guard_fail_session.get("https://data.sec.gov/submissions/CIK0001045810.json")
    assert len(guard_fail_events) == 1
    assert guard_fail_events[0]["socket_transmitted"] is False
    assert guard_fail_events[0]["socket_send_start_monotonic"] is None
    assert guard_fail_events[0]["limiter_admitted_monotonic"] is not None
    assert evaluate_outbound_pacing(guard_fail_events, max_rps=5.0) == "UNVERIFIED"

    # Missing limiter admission evidence (e.g. mocked acquire returning None) -> UNVERIFIED
    unlim_events = []
    mock_lim = MagicMock(max_per_second=5.0, interval=0.2)
    mock_lim.acquire.return_value = None
    unlim_session = ContinuousOutboundSession(
        rate_limiter=mock_lim,
        issuers=issuers,
        allow_test_mode=True,
        cohort_send_guard=lambda: None,
        telemetry_sink=unlim_events.append,
    )
    unlim_session.set_current_issuer("NVDA")
    with patch.object(HTTPAdapter, "send", return_value=final_resp):
        unlim_session.get("https://data.sec.gov/submissions/CIK0001045810.json")
    assert unlim_events[0]["limiter_decision"] == "UNAVAILABLE"
    assert unlim_events[0]["limiter_admitted_monotonic"] is None
    assert evaluate_outbound_pacing(unlim_events, max_rps=5.0) == "UNVERIFIED"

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


def test_worker_preflight_enforces_restore_receipt_and_dispatch_checks_readiness(monkeypatch, tmp_path):
    from analyst_dashboard.smart_money import worker
    from analyst_dashboard.smart_money.storage.config import COHORT_PILOT_BACKUP_PREFIX

    monkeypatch.setenv("ARX_SEC_EGRESS_ROLE", "OWNER")
    monkeypatch.setenv("ARX_CONTINUOUS_INGESTION_AUTHORIZED", "true")
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_SCOPE", SCOPE_TRIAL_10)
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_ID", "a" * 32)
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_ISSUED_AT", "2026-11-30T14:00:00Z")
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_EXPIRES_AT", "2026-11-30T21:41:00Z")
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_UNIVERSE", "UB-US-EQUITIES-20261025-001")
    monkeypatch.setenv("ARX_CONTINUOUS_AUTH_RELEASE_SHA", "a" * 40)
    monkeypatch.setenv("ARX_RELEASE_SHA", "a" * 40)
    monkeypatch.delenv("RAILWAY_GIT_COMMIT_SHA", raising=False)
    monkeypatch.setenv("ARX_EMERGENCY_STOP_ACTIVE", "false")
    monkeypatch.setenv("SMART_MONEY_DATABASE_URL", "postgresql://u:p@localhost:5432/finance_smart_money")
    monkeypatch.setenv("SMART_MONEY_COHORT_PILOT_DATABASE_URL", "postgresql://u:p@localhost:5432/finance_smart_money_cohort_001")

    adapter = LocalOffVolumeStorageAdapter(str(tmp_path))
    adapter.prefix = COHORT_PILOT_BACKUP_PREFIX
    adapter.provider_name = "cloudflare_r2"
    w = worker.SmartMoneyIngestionWorker.__new__(worker.SmartMoneyIngestionWorker)
    w.dsn = "postgresql://u:p@localhost:5432/finance_smart_money_cohort_001"
    w.owner_dsn = "postgresql://u:p@localhost:5432/finance_smart_money"
    w.is_cohort_pilot = True
    w.is_trial_2_issuer = False
    w.governed_issuers = [
        {"ticker": t, "cik": c, "company_name": t} for t, c in COHORT_CIKS.items()
    ]
    w.trial_scheduler = CohortPilotScheduler()
    w.containment_policy = MagicMock(enabled=False, production_authorized=False, max_verified_age_seconds=43200.0)
    w.freshness_authority = MagicMock(storage_adapter=adapter)
    w.state = worker.WorkerHealthState.HEALTHY
    w._owner_conn = MagicMock(closed=False)
    w._last_stale_recovery_at = 9e99
    w.stale_recovery_interval_sec = 30
    w.containment_gate = MagicMock(check_ingestion_eligibility=MagicMock(return_value=True))

    with (
        patch.object(worker, "require_continuous_authorization"),
        patch.object(worker, "validate_storage_configuration"),
        patch.object(worker, "verify_cohort_backup_destination"),
    ):
        # 1. Missing manifest fails closed without env pins
        with pytest.raises(RuntimeError, match="RESTORE_PREREQUISITE_MISSING"):
            w.validate_preflight()

        # 2. Pinned config partial or missing receipt fails closed
        monkeypatch.setenv("ARX_RESTORE_VERIFIED_BACKUP_ID", "sm-backup-20261130T205155Z-15f60f6a")
        with pytest.raises(RuntimeError, match="RESTORE_PREREQUISITE_CONFIG_MISSING"):
            w.validate_preflight()
        monkeypatch.setenv("ARX_RESTORE_VERIFIED_DUMP_SHA256", "f" * 64)
        with pytest.raises(RuntimeError, match="RESTORE_PREREQUISITE_MISSING"):
            w.validate_preflight()

        # 3. Post-arming receipt fails closed even with valid signature
        import hashlib
        def write_signed_receipt(fields):
            body = {k: v for k, v in fields.items()}
            body["receipt_sha256"] = hashlib.sha256(
                json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            rf = tmp_path / "src_receipt.json"
            rf.write_text(json.dumps(body), encoding="utf-8")
            adapter.upload_file(str(rf), restore_receipt_filename("sm-backup-20261130T205155Z-15f60f6a"))

        write_signed_receipt({
            "backup_id": "sm-backup-20261130T205155Z-15f60f6a",
            "status": "VERIFIED_RECOVERABLE",
            "outcome": "VERIFIED_RECOVERABLE",
            "dump_sha256": "f" * 64,
            "verified_at": "2026-11-30T14:05:00Z",
        })
        with pytest.raises(RuntimeError, match="RESTORE_PREREQUISITE_AFTER_ARMING"):
            w.validate_preflight()

        # 4. Valid pre-arming durable receipt passes preflight and populates restore state
        write_signed_receipt({
            "backup_id": "sm-backup-20261130T205155Z-15f60f6a",
            "status": "VERIFIED_RECOVERABLE",
            "outcome": "VERIFIED_RECOVERABLE",
            "dump_sha256": "f" * 64,
            "verified_at": "2026-11-30T13:50:00Z",
        })
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        with (
            patch.object(worker, "get_connection", return_value=mock_conn),
            patch.object(worker, "verify_cohort_database"),
        ):
            assert w.validate_preflight() is True
        assert w._cohort_restore_receipt["backup_id"] == "sm-backup-20261130T205155Z-15f60f6a"

    # 5. dispatch_trial_slot AND process_run_requests invoke evaluate_readiness before dispatch/claim
    w.repository = MagicMock()
    w.repository.get_trial_progress.return_value = {
        "executed_slots": set(),
        "cycles_today": 0,
        "cycles_trial": 0,
        "requests_today": 0,
        "requests_trial": 0,
    }
    w._owner_lock_acquired = True
    w._owner_lock_acquired_at = datetime(2026, 11, 30, 21, 20, 0, tzinfo=timezone.utc)
    monkeypatch.setenv("ARX_COHORT_MIN_READINESS_LEAD_SEC", "900")
    with (
        patch.object(worker, "require_continuous_authorization"),
        patch.object(w, "_has_verified_owner_lock", return_value=True),
        patch.object(w.trial_scheduler, "get_ny_now", return_value=datetime(2026, 11, 30, 16, 31, tzinfo=w.trial_scheduler.get_ny_now().tzinfo)),
    ):
        assert w.dispatch_trial_slot() is None
        w.repository.enqueue_trial_slot_request.assert_not_called()
        assert w.process_run_requests() == 0
        w.repository.claim_next_run_request.assert_not_called()
