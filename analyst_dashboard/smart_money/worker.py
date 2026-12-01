"""
ARX Terminal — Dedicated Smart Money SEC Egress & Ingestion Worker.

Production entrypoint for the sole authorized live SEC EDGAR egress worker.
Enforces:
1. ARX_SEC_EGRESS_ROLE=OWNER environment configuration;
2. Exclusive PostgreSQL session-level advisory lock (SEC_EGRESS_OWNER);
3. Observable machine-readable health states;
4. Discovery, ingestion, reconciliation, and snapshot publication cycles;
5. Background processing of operator run requests.
"""

import os
import sys
import json
import time
import signal
import logging
import hashlib
from datetime import datetime, timezone
from enum import Enum
from typing import Optional, Dict, Any, List

from analyst_dashboard.smart_money.storage.config import (
    get_database_url,
    get_database_role,
    ROLE_INGESTION,
    validate_storage_configuration,
    verify_cohort_backup_destination,
    verify_cohort_database,
)
from analyst_dashboard.smart_money.storage.postgres_connection import get_connection
from analyst_dashboard.smart_money.storage.postgres_coordination import (
    acquire_sec_owner_lock,
    release_sec_owner_lock,
    LOCK_SEC_EGRESS_OWNER,
    LOCK_BACKUP_EXECUTION,
)
from analyst_dashboard.smart_money.storage.postgres_repository import (
    PostgresSmartMoneyRepository,
    StaleLeaseOwnershipLostError,
)
from analyst_dashboard.data.sec_edgar_fetcher import get_sec_egress_role
from analyst_dashboard.smart_money.storage.backup.backup_engine import SmartMoneyBackupEngine
from analyst_dashboard.smart_money.storage.backup.restore_verifier import (
    resolve_cohort_restore_cutoff_utc,
    verify_cohort_restore_prerequisite,
    verify_restore_prerequisite,
)
from analyst_dashboard.smart_money.storage.backup.retention import BackupRetentionManager
from analyst_dashboard.smart_money.storage.backup.storage_adapter import (
    get_backup_storage_adapter,
    BackupStorageAdapter,
)
from analyst_dashboard.smart_money.storage.backup.freshness_authority import (
    BackupFreshnessAuthority,
    BackupFreshnessState,
    BackupContainmentPolicy,
    FreshnessEvaluationReceipt,
)
from analyst_dashboard.smart_money.storage.backup.containment_gate import (
    BackupAgeContainmentGate,
    ContainmentState,
    BackupAgeContainmentViolationException,
)
from analyst_dashboard.smart_money.continuous_pipeline import (
    SmartMoneyContinuousPipeline,
    DEFAULT_GOVERNED_ISSUERS,
    TRIAL_2_GOVERNED_ISSUERS,
)
from analyst_dashboard.smart_money.continuous_authorization import (
    COHORT_CIKS,
    SCOPE_TRIAL_2,
    SCOPE_TRIAL_10,
    SCOPE_HISTORICAL_BACKFILL,
    require_continuous_authorization,
)
from analyst_dashboard.smart_money.smart_money_scheduler import CohortPilotScheduler, TwoIssuerTrialScheduler
import threading

logger = logging.getLogger("smart_money.worker")

def _sanitize_worker_event(event: Dict[str, Any], hint: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Sanitizes sensitive values from worker Sentry payloads before transmission."""
    try:
        import re
        from api.observability.sentry_adapter import recursive_sanitize

        def _scrub_worker_secrets(obj: Any) -> Any:
            if isinstance(obj, dict):
                res = {}
                for k, v in obj.items():
                    k_lower = str(k).lower()
                    if any(s in k_lower for s in ("secret", "token", "auth", "password", "database_url", "db_url", "dsn", "api_key", "credential")):
                        res[k] = "[REDACTED]"
                    else:
                        res[k] = _scrub_worker_secrets(v)
                return res
            if isinstance(obj, (list, tuple, set)):
                return [_scrub_worker_secrets(x) for x in obj]
            if isinstance(obj, str):
                # Scrub password in connection string URLs (e.g. postgres://user:pass@host)
                return re.sub(r'(://[^:]+:)[^@]+(@)', r'\1[REDACTED]\2', obj)
            return obj

        cleaned = _scrub_worker_secrets(event)
        return recursive_sanitize(cleaned)
    except Exception:
        return event


def init_worker_sentry() -> bool:
    """Initializes Sentry telemetry for smart-money-worker with subsystem=smart_money."""
    dsn = os.environ.get("SENTRY_DSN", "").strip()
    if not dsn:
        return False
    try:
        import sentry_sdk
        release_sha = os.environ.get("ARX_RELEASE_SHA") or os.environ.get("RAILWAY_GIT_COMMIT_SHA")
        env = os.environ.get("ARX_ENVIRONMENT", "production")
        sentry_sdk.init(
            dsn=dsn,
            environment=env,
            release=release_sha,
            send_default_pii=False,
            traces_sample_rate=0.0,
            before_send=_sanitize_worker_event,
        )
        if hasattr(sentry_sdk, "get_global_scope"):
            scope = sentry_sdk.get_global_scope()
            scope.set_tag("service", "arx-smart-money-worker")
            scope.set_tag("subsystem", "smart_money")
            scope.set_tag("environment", env)
            if release_sha:
                scope.set_tag("release", release_sha)
        elif hasattr(sentry_sdk, "Hub"):
            scope = sentry_sdk.Hub.current.scope
            scope.set_tag("service", "arx-smart-money-worker")
            scope.set_tag("subsystem", "smart_money")
            scope.set_tag("environment", env)
            if release_sha:
                scope.set_tag("release", release_sha)
        logger.info("Worker Sentry telemetry initialized with subsystem=smart_money.")
        return True
    except Exception as e:
        logger.warning(f"Worker Sentry initialization skipped/failed: {e}")
        return False


def capture_worker_exception(exc: BaseException, tags: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Captures exception to Sentry with explicit subsystem=smart_money attribution."""
    try:
        import sentry_sdk
        init_worker_sentry()
        release_sha = os.environ.get("ARX_RELEASE_SHA") or os.environ.get("RAILWAY_GIT_COMMIT_SHA")
        env = os.environ.get("ARX_ENVIRONMENT", "production")
        with sentry_sdk.push_scope() as scope:
            scope.set_tag("service", "arx-smart-money-worker")
            scope.set_tag("subsystem", "smart_money")
            scope.set_tag("environment", env)
            if release_sha:
                scope.set_tag("release", release_sha)
            if tags:
                for k, v in tags.items():
                    scope.set_tag(k, v)
            event_id = sentry_sdk.capture_exception(exc)
            return str(event_id) if event_id else None
    except Exception:
        return None


def emit_worker_telemetry_probe(
    directive_id: str = "ARX-SM-ACT-020-SENTRY-ACCEPTANCE-005",
    probe_uuid: Optional[str] = None,
    probe_type: str = "worker_telemetry_acceptance",
) -> Dict[str, Any]:
    """
    Emits a safe, attributable, nonfatal diagnostic telemetry event to Sentry.
    Enforces:
    1. Zero database connectivity or mutation;
    2. Zero SEC network requests;
    3. Zero advisory lock or lease acquisition;
    4. One-shot execution (disabled by default);
    5. Strict required tags: subsystem=smart_money, service=arx-smart-money-worker,
       synthetic=true, directive_id, probe_uuid, probe_type.
    """
    import uuid
    from datetime import datetime, timezone

    probe_uuid = probe_uuid or str(uuid.uuid4())
    now_utc = datetime.now(timezone.utc).isoformat()
    release_sha = (
        os.environ.get("ARX_RELEASE_SHA")
        or os.environ.get("RAILWAY_GIT_COMMIT_SHA")
        or "unknown"
    )
    env = os.environ.get("ARX_ENVIRONMENT", "production")

    dsn = os.environ.get("SENTRY_DSN", "").strip()
    if not dsn:
        return {
            "status": "SKIPPED_NO_DSN",
            "error": "SENTRY_DSN not configured",
            "probe_uuid": probe_uuid,
            "directive_id": directive_id,
            "probe_type": probe_type,
            "subsystem": "smart_money",
            "service": "arx-smart-money-worker",
            "environment": env,
            "release_sha": release_sha,
            "timestamp": now_utc,
            "synthetic": True,
            "sec_traffic_generated": False,
            "database_mutated": False,
            "advisory_lock_held": False,
        }

    try:
        import sentry_sdk
        init_worker_sentry()

        with sentry_sdk.push_scope() as scope:
            scope.set_tag("directive_id", directive_id)
            scope.set_tag("probe_uuid", probe_uuid)
            scope.set_tag("subsystem", "smart_money")
            scope.set_tag("service", "arx-smart-money-worker")
            scope.set_tag("synthetic", "true")
            scope.set_tag("probe_type", probe_type)
            scope.set_tag("environment", env)
            if release_sha != "unknown":
                scope.set_tag("release", release_sha)

            scope.set_extra("directive_id", directive_id)
            scope.set_extra("probe_uuid", probe_uuid)
            scope.set_extra("utc_timestamp", now_utc)
            scope.set_extra("production_release_sha", release_sha)
            scope.set_extra("synthetic", True)
            scope.set_extra("probe_type", probe_type)
            scope.set_extra("sec_traffic_generated", False)
            scope.set_extra("database_mutated", False)
            scope.set_extra("advisory_lock_held", False)

            message = (
                f"[SYNTHETIC TEST] {directive_id} — "
                f"Production Worker Telemetry Acceptance Probe ({probe_uuid[:8]})"
            )
            event_id = sentry_sdk.capture_message(message, level="warning")

        sentry_sdk.flush(timeout=5.0)

        return {
            "status": "SENT" if event_id else "FAILED",
            "event_id": str(event_id) if event_id else None,
            "probe_uuid": probe_uuid,
            "directive_id": directive_id,
            "probe_type": probe_type,
            "subsystem": "smart_money",
            "service": "arx-smart-money-worker",
            "environment": env,
            "release_sha": release_sha,
            "timestamp": now_utc,
            "synthetic": True,
            "sec_traffic_generated": False,
            "database_mutated": False,
            "advisory_lock_held": False,
        }
    except Exception as e:
        logger.warning(f"Telemetry probe emission failed: {e}")
        return {
            "status": "FAILED",
            "error": str(e),
            "probe_uuid": probe_uuid,
            "directive_id": directive_id,
            "probe_type": probe_type,
            "subsystem": "smart_money",
            "service": "arx-smart-money-worker",
            "environment": env,
            "release_sha": release_sha,
            "timestamp": now_utc,
            "synthetic": True,
            "sec_traffic_generated": False,
            "database_mutated": False,
            "advisory_lock_held": False,
        }



class SmartMoneyBackupSchedulerThread(threading.Thread):
    """
    Dedicated background thread executing periodic PostgreSQL logical backups.
    Enforces:
    1. Complete isolation from SEC ingestion cycles;
    2. Mutual exclusion via session-level LOCK_BACKUP_EXECUTION advisory lock;
    3. Configurable schedule interval (default: 21600s / 6 hours);
    4. Routine backups run with unprivileged role (include_globals=False);
    5. Automatic safe retention pruning protecting the latest verified recovery point;
    6. Missed-run detection, storage capacity monitoring, and failure alerting;
    7. Instant containment gate recheck upon successful backup completion.
    """

    def __init__(
        self,
        interval_sec: int = 21600,
        retention_count: int = 10,
        retention_days: int = 7,
        containment_gate: Optional[BackupAgeContainmentGate] = None,
        storage_adapter: Optional[BackupStorageAdapter] = None,
        warning_threshold_sec: Optional[float] = None,
        critical_threshold_sec: Optional[float] = None,
        max_execution_duration_sec: Optional[float] = None,
    ):
        super().__init__(daemon=True, name="SmartMoneyBackupScheduler")
        self.interval_sec = max(60, interval_sec)
        self.retention_count = retention_count
        self.retention_days = retention_days
        self.containment_gate = containment_gate
        self.storage_adapter = storage_adapter
        self.warning_threshold_sec = warning_threshold_sec or float(os.environ.get("ARX_BACKUP_WARNING_AGE_SEC", "28800.0"))
        self.critical_threshold_sec = critical_threshold_sec or float(os.environ.get("ARX_BACKUP_CRITICAL_AGE_SEC", "43200.0"))
        self.max_execution_duration_sec = max_execution_duration_sec or float(os.environ.get("ARX_BACKUP_MAX_DURATION_SEC", "1800.0"))
        self._running = False
        self._lock = threading.Lock()
        self.thread_started_at: Optional[float] = None
        self.last_attempt_timestamp: Optional[float] = None
        self.last_run_timestamp = 0.0
        self.last_successful_timestamp: Optional[float] = None
        self.last_status = "INITIALIZING"
        self.successful_runs = 0
        self.failed_runs = 0
        self.consecutive_failures = 0
        self.startup_completed = False
        self.startup_error: Optional[str] = None
        self.lock_held = False
        self.lock_key = LOCK_BACKUP_EXECUTION
        self.last_backup_id = None
        self.last_error = None

    def run_backup_pass(self) -> bool:
        if not self._lock.acquire(blocking=False):
            logger.warning("Backup scheduler pass skipped: previous pass still executing.")
            return False
        self.lock_held = True
        self.last_attempt_timestamp = time.time()
        if self.containment_gate:
            self.containment_gate.mark_backup_in_progress()
        try:
            logger.info("Executing scheduled automated backup pass (routine, unprivileged)...")
            adapter = self.storage_adapter or get_backup_storage_adapter()
            engine = SmartMoneyBackupEngine(storage_adapter=adapter)
            # Defect 3: Verify PostgreSQL client toolchain matches PG16 policy before backup
            from analyst_dashboard.smart_money.storage.backup.pg_client_compat import validate_backup_toolchain
            pg_dump_bin = getattr(engine, "pg_dump_path", "pg_dump")
            validate_backup_toolchain("16.0", pg_dump_bin)
            retention = BackupRetentionManager(
                storage_adapter=adapter,
                retention_count=self.retention_count,
                retention_days=self.retention_days,
            )
            manifest = engine.create_backup(include_globals=False)
            pruned = retention.prune_backups()
            now = time.time()
            self.last_run_timestamp = now
            self.last_successful_timestamp = now
            self.last_status = "SUCCESS"
            self.last_backup_id = manifest["backup_id"]
            self.last_error = None
            self.successful_runs += 1
            self.consecutive_failures = 0
            self.startup_completed = True
            logger.info(
                f"Scheduled backup {manifest['backup_id']} verified and stored in {manifest['storage_destination']}. "
                f"Pruned: {len(pruned)} expired sets."
            )
            # Instantly recheck freshness to restore ingestion eligibility
            if self.containment_gate:
                self.containment_gate.check_ingestion_eligibility(force_refresh=True)
            return True
        except Exception as e:
            self.last_status = "FAILED"
            self.last_error = str(e)
            self.failed_runs += 1
            self.consecutive_failures += 1
            if not self.startup_completed:
                self.startup_error = str(e)
            logger.error(f"Scheduled backup failed: {e}", exc_info=True)
            return False
        finally:
            self.lock_held = False
            if self.containment_gate:
                self.containment_gate.mark_backup_completed()
            self._lock.release()

    def run(self):
        self._running = True
        self.thread_started_at = time.time()
        logger.info(f"Backup scheduler thread started (interval={self.interval_sec}s / {self.interval_sec/3600:.1f}h).")
        # Run initial pass shortly after startup if configured (responsive to stop)
        elapsed_startup = 0.0
        startup_wait = min(5.0, float(self.interval_sec))
        while self._running and elapsed_startup < startup_wait:
            time.sleep(0.1)
            elapsed_startup += 0.1
        while self._running:
            self.run_backup_pass()
            elapsed = 0
            while self._running and elapsed < self.interval_sec:
                time.sleep(min(1.0, float(self.interval_sec - elapsed)))
                elapsed += 1
        logger.info("Backup scheduler thread stopped.")

    def stop(self):
        self._running = False

    def get_status_envelope(self) -> Dict[str, Any]:
        thread_alive = bool(self.is_alive())
        is_running = bool(self._running)
        is_alive_and_running = bool(thread_alive and is_running)
        now = time.time()
        age_since_last_success = (now - self.last_successful_timestamp) if self.last_successful_timestamp else None
        is_stale_warning = bool(age_since_last_success and age_since_last_success >= self.warning_threshold_sec)
        is_stale_critical = bool(age_since_last_success and age_since_last_success >= self.critical_threshold_sec)

        pass_duration_sec = (now - self.last_attempt_timestamp) if (self.lock_held and self.last_attempt_timestamp) else 0.0
        is_execution_overdue = bool(self.lock_held and pass_duration_sec > self.max_execution_duration_sec)

        time_since_last_attempt = (now - self.last_attempt_timestamp) if self.last_attempt_timestamp else None
        is_stalled = bool(
            self.startup_completed
            and thread_alive
            and is_running
            and not self.lock_held
            and time_since_last_attempt
            and (time_since_last_attempt > (self.interval_sec * 1.5))
        )

        return {
            "is_alive": is_alive_and_running,
            "thread_alive": thread_alive,
            "is_running": is_running,
            "thread_running": is_running,
            "thread_name": self.name,
            "thread_started_at": self.thread_started_at,
            "interval_sec": self.interval_sec,
            "warning_threshold_sec": self.warning_threshold_sec,
            "critical_threshold_sec": self.critical_threshold_sec,
            "max_execution_duration_sec": self.max_execution_duration_sec,
            "last_status": self.last_status,
            "last_attempt_timestamp": self.last_attempt_timestamp,
            "last_run_timestamp": self.last_run_timestamp,
            "last_successful_timestamp": self.last_successful_timestamp,
            "age_since_last_success_sec": age_since_last_success,
            "is_stale_warning": is_stale_warning,
            "is_stale_critical": is_stale_critical,
            "consecutive_failures": self.consecutive_failures,
            "successful_runs": self.successful_runs,
            "failed_runs": self.failed_runs,
            "startup_completed": self.startup_completed,
            "startup_error": self.startup_error,
            "lock_held": self.lock_held,
            "lock_key": self.lock_key,
            "pass_duration_sec": pass_duration_sec,
            "is_execution_overdue": is_execution_overdue,
            "is_stalled": is_stalled,
            "last_backup_id": self.last_backup_id,
            "last_error": self.last_error,
        }


class WorkerHealthState(Enum):
    STARTING = "STARTING"
    OWNER_LOCK_ACQUIRED = "OWNER_LOCK_ACQUIRED"
    HEALTHY = "HEALTHY"
    SOURCE_DEGRADED = "SOURCE_DEGRADED"
    RECONCILIATION_PENDING = "RECONCILIATION_PENDING"
    BLOCKED_DATA_INTEGRITY = "BLOCKED_DATA_INTEGRITY"
    OWNER_LOCK_LOST = "OWNER_LOCK_LOST"
    STANDBY = "STANDBY"
    FATAL = "FATAL"


class SmartMoneyIngestionWorker:
    """Dedicated single-active SEC egress worker backed by PostgreSQL."""

    def __init__(
        self,
        dsn: Optional[str] = None,
        containment_gate: Optional[BackupAgeContainmentGate] = None,
        containment_policy: Optional[BackupContainmentPolicy] = None,
    ):
        scope = os.environ.get("ARX_CONTINUOUS_AUTH_SCOPE", "")
        self.is_trial_2_issuer = scope == SCOPE_TRIAL_2
        self.is_cohort_pilot = scope == SCOPE_TRIAL_10
        self.is_historical_backfill = scope == SCOPE_HISTORICAL_BACKFILL
        self.owner_dsn = dsn or get_database_url()
        self.dsn = self.owner_dsn
        if self.is_cohort_pilot or self.is_historical_backfill:
            self.dsn = os.environ.get("SMART_MONEY_COHORT_PILOT_DATABASE_URL")
        self.containment_policy = containment_policy or BackupContainmentPolicy.from_environment()
        self.freshness_authority = BackupFreshnessAuthority(
            dsn=self.dsn,
            policy=self.containment_policy,
        )
        self.containment_gate = containment_gate or BackupAgeContainmentGate(
            freshness_authority=self.freshness_authority,
            policy=self.containment_policy,
        )
        self.repository = PostgresSmartMoneyRepository(
            dsn=self.dsn,
            containment_gate=self.containment_gate,
        )
        self.state = WorkerHealthState.STARTING
        self.worker_id = f"worker-{os.getpid()}-{int(time.time())}"
        self._owner_conn = None
        self._owner_lock_acquired = False
        self._running = False
        self.lease_duration_sec = int(os.environ.get("SMART_MONEY_LEASE_DURATION_SEC", "60"))
        self.heartbeat_interval_sec = int(os.environ.get("SMART_MONEY_HEARTBEAT_INTERVAL_SEC", "10"))
        self.stale_recovery_interval_sec = int(os.environ.get("SMART_MONEY_STALE_RECOVERY_INTERVAL_SEC", "30"))
        self._last_stale_recovery_at = 0.0
        self._is_executing_cycle = False
        self._shutdown_requested = False
        env_ingestion_only = os.environ.get("ARX_SMART_MONEY_INGESTION_ONLY", "").strip().lower()
        if self.is_trial_2_issuer or self.is_cohort_pilot or self.is_historical_backfill:
            if env_ingestion_only in ("false", "0", "no"):
                raise RuntimeError(
                    "TRIAL_INGESTION_ONLY_NON_OVERRIDABLE: Ingestion-only mode cannot be disabled under recurring trial or backfill scope."
                )
            self.ingestion_only = True
        else:
            self.ingestion_only = (env_ingestion_only in ("true", "1", "yes"))
        if self.is_historical_backfill:
            raw_tickers = os.environ.get("ARX_BACKFILL_ISSUER_TICKER", "JPM")
            selected = [t.strip().upper() for t in raw_tickers.split(",") if t.strip()]
            self.governed_issuers = [
                item for item in DEFAULT_GOVERNED_ISSUERS if item.get("ticker") in selected
            ] or [
                {"ticker": t, "cik": COHORT_CIKS[t], "company_name": t}
                for t in selected if t in COHORT_CIKS
            ]
        else:
            self.governed_issuers = TRIAL_2_GOVERNED_ISSUERS if self.is_trial_2_issuer else DEFAULT_GOVERNED_ISSUERS
        self.trial_scheduler = None
        if self.is_cohort_pilot and get_sec_egress_role() == "OWNER":
            self.trial_scheduler = CohortPilotScheduler()
        elif self.is_trial_2_issuer:
            self.trial_scheduler = TwoIssuerTrialScheduler()

    def dispatch_trial_slot(self) -> Optional[str]:
        """Enqueue a due ingestion-only slot after live authorization and fencing.

        Eligibility is rechecked by the pipeline when the request is consumed.
        Dispatch itself makes no SEC requests and consumes no execution budget.
        """
        if getattr(self, "trial_scheduler", None) is None:
            return None
        require_continuous_authorization(issuers=self.governed_issuers)
        if os.environ.get("ARX_EMERGENCY_STOP_ACTIVE", "").upper() in ("TRUE", "1", "YES"):
            raise RuntimeError("EMERGENCY_STOP_ACTIVE")
        if not self._has_verified_owner_lock():
            raise RuntimeError("TRIAL_DISPATCH_OWNER_LOCK_UNVERIFIED")
        if getattr(self, "is_trial_2_issuer", False) and (
            not os.environ.get("ARX_TRIAL_START_DATE") or not os.environ.get("ARX_TRIAL_END_DATE")
        ):
            raise RuntimeError("TRIAL_DISPATCH_DATES_REQUIRED")
        now = self.trial_scheduler.get_ny_now()
        if getattr(self, "is_cohort_pilot", False):
            pre_readiness = self._evaluate_cohort_readiness(now=now)
            if not pre_readiness["ready"]:
                logger.debug("Trial dispatch skipped (readiness): %s", pre_readiness["reason"])
                return None
            progress = self.repository.get_trial_progress(self.trial_scheduler.trial_id, now.date().isoformat())
            readiness = self._evaluate_cohort_readiness(now=now, progress=progress)
            if not readiness["ready"]:
                logger.debug("Trial dispatch skipped (readiness): %s", readiness["reason"])
                return None
            slot_id = readiness["slot_id"]
        else:
            progress = self.repository.get_trial_progress(self.trial_scheduler.trial_id, now.date().isoformat())
            due, slot_id, reason = self.trial_scheduler.evaluate_execution_eligibility(
                now=now, progress=progress, issuers=self.governed_issuers,
            )
            if not due:
                logger.debug("Trial dispatch skipped: %s", reason)
                return None
        subject = self._trial_slot_subject(slot_id)
        request_id = self.repository.enqueue_trial_slot_request(subject)
        logger.info("Trial slot delivery: trial=%s slot=%s request=%s", self.trial_scheduler.trial_id, slot_id, request_id)
        return request_id

    def _evaluate_cohort_readiness(
        self,
        now: Optional[datetime] = None,
        progress: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Evaluate four-part readiness contract strictly without fallbacks."""
        raw_lead = (
            os.environ.get("ARX_COHORT_MIN_READINESS_LEAD_SEC")
            or os.environ.get("ARX_COHORT_PILOT_MIN_READINESS_LEAD_SEC")
            or "0"
        ).strip()
        try:
            min_lead = float(raw_lead)
        except ValueError as exc:
            raise RuntimeError(f"INVALID_READINESS_LEAD_SEC: {raw_lead}") from exc
        if min_lead < 0 or min_lead != min_lead:
            raise RuntimeError(f"INVALID_READINESS_LEAD_SEC: {raw_lead}")

        eval_now = now if now is not None else self.trial_scheduler.get_ny_now()
        receipt = getattr(self, "_cohort_restore_receipt", None)
        prep_at = getattr(self, "_cohort_restore_verified_at", None)
        worker_ready_at = getattr(self, "_owner_lock_acquired_at", None)
        readiness = self.trial_scheduler.evaluate_readiness(
            now=eval_now,
            preparation_completed_at=prep_at,
            restore_verified=receipt is not None,
            worker_ready_at=worker_ready_at,
            owner_lock_acquired=self._has_verified_owner_lock(),
            min_readiness_lead_sec=min_lead,
            progress=progress,
            issuers=self.governed_issuers,
        )
        self.last_readiness_evaluation = readiness
        return readiness

    def _trial_slot_subject(self, slot_id: str) -> str:
        payload = json.dumps([self.trial_scheduler.trial_id, slot_id], separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    def validate_preflight(self) -> bool:
        """
        Validates environment prerequisites before attempting lock or network operations:
        1. ARX_SEC_EGRESS_ROLE must equal 'OWNER' for active live egress.
           Fails closed with UNAUTHORIZED_WORKER_ROLE if not OWNER.
        2. Database configuration must be valid PostgreSQL.
        3. Containment policy configuration authorization in production.
        """
        # 0. Emergency stop killswitch check
        if os.environ.get("ARX_EMERGENCY_STOP_ACTIVE", "").strip().upper() in ("TRUE", "1", "YES"):
            self.state = WorkerHealthState.FATAL
            raise RuntimeError("EMERGENCY_STOP_ACTIVE: Worker startup halted by emergency stop killswitch.")

        role = get_sec_egress_role()
        if role != "OWNER":
            self.state = WorkerHealthState.FATAL
            raise RuntimeError(
                f"UNAUTHORIZED_WORKER_ROLE: Worker requires ARX_SEC_EGRESS_ROLE=OWNER. Active role is '{role}'."
            )

        # Require an unexpired, release- and universe-bound grant before any OWNER lock.
        require_continuous_authorization(issuers=getattr(self, "governed_issuers", DEFAULT_GOVERNED_ISSUERS))

        if getattr(self, "is_cohort_pilot", False) and self.trial_scheduler is None:
            self.trial_scheduler = CohortPilotScheduler()
        if getattr(self, "trial_scheduler", None) is not None:
            env_ing = os.environ.get("ARX_SMART_MONEY_INGESTION_ONLY", "").strip().lower()
            if env_ing in ("false", "0", "no"):
                self.state = WorkerHealthState.FATAL
                raise RuntimeError(
                    "TRIAL_INGESTION_ONLY_NON_OVERRIDABLE: Ingestion-only mode cannot be disabled under recurring trial scope."
                )

        validate_storage_configuration()
        if not self.dsn:
            self.state = WorkerHealthState.FATAL
            raise RuntimeError("DATABASE_URL_REQUIRED: PostgreSQL connection string is required.")

        if getattr(self, "is_cohort_pilot", False) or getattr(self, "is_historical_backfill", False):
            if not self.owner_dsn:
                raise RuntimeError("COHORT_PILOT_CANONICAL_OWNER_DB_REQUIRED")
            if getattr(self, "is_historical_backfill", False):
                require_continuous_authorization(issuers=self.governed_issuers)
            verify_cohort_backup_destination(self.freshness_authority.storage_adapter)
            now_utc = (
                self.trial_scheduler.get_ny_now().astimezone(timezone.utc)
                if getattr(self, "trial_scheduler", None) is not None
                else datetime.now(timezone.utc)
            )
            raw_issued = os.environ.get("ARX_CONTINUOUS_AUTH_ISSUED_AT")
            grant_issued = (
                self.trial_scheduler.issued_at
                if getattr(self, "trial_scheduler", None) is not None
                else (
                    datetime.fromisoformat(raw_issued.replace("Z", "+00:00")).astimezone(timezone.utc)
                    if raw_issued
                    else None
                )
            )
            as_of_utc = resolve_cohort_restore_cutoff_utc(
                now_utc,
                grant_issued_at_utc=grant_issued,
            )
            receipt = verify_cohort_restore_prerequisite(
                storage_adapter=self.freshness_authority.storage_adapter,
                as_of_utc=as_of_utc,
                max_age_sec=self.containment_policy.max_verified_age_seconds,
            )
            self._cohort_restore_receipt = receipt
            verified_str = str(receipt["verified_at"]).replace("Z", "+00:00")
            self._cohort_restore_verified_at = datetime.fromisoformat(verified_str).astimezone(timezone.utc)
            with get_connection(dsn=self.dsn) as conn:
                verify_cohort_database(conn, evidence=True)

        # Containment authorization check in production environment
        if self.containment_policy.enabled:
            is_prod = os.environ.get("ARX_ENVIRONMENT", "").strip().lower() == "production"
            if is_prod and not self.containment_policy.production_authorized:
                self.state = WorkerHealthState.FATAL
                raise RuntimeError(
                    "UNAUTHORIZED_PRODUCTION_BACKUP_CONTAINMENT: Policy A activation in production "
                    "requires explicit ARX_BACKUP_CONTAINMENT_PRODUCTION_AUTHORIZED=True ratification."
                )
        return True

    def _has_verified_owner_lock(self) -> bool:
        """Read-only proof that THIS worker session currently holds the SEC advisory lock.

        A healthy STANDBY loop is never evidence of ownership. Fail closed when
        the session disappears, a query fails, or the lock has been lost.
        """
        if self.state not in (WorkerHealthState.OWNER_LOCK_ACQUIRED, WorkerHealthState.HEALTHY, WorkerHealthState.BLOCKED_DATA_INTEGRITY):
            return False
        conn = getattr(self, "_owner_conn", None)
        if not getattr(self, "_owner_lock_acquired", False) or conn is None:
            return False
        if getattr(conn, "closed", True):
            return False
        # A bigint advisory lock uses the high and low 32-bit words in
        # pg_locks.classid and .objid, with objsubid=1.
        lock_hi = (LOCK_SEC_EGRESS_OWNER >> 32) & 0xFFFFFFFF
        lock_lo = LOCK_SEC_EGRESS_OWNER & 0xFFFFFFFF
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT EXISTS (
                        SELECT 1 FROM pg_locks
                        WHERE locktype = 'advisory'
                          AND pid = pg_backend_pid()
                          AND granted
                          AND classid::bigint = %s
                          AND objid::bigint = %s
                          AND objsubid = 1
                    )
                    """,
                    (lock_hi, lock_lo),
                )
                row = cur.fetchone()
                return bool(row and row[0])
        except Exception:
            logger.warning("Unable to verify SEC owner advisory lock; reporting no ownership.")
            return False

    def acquire_egress_authority(self, max_attempts: int = 5, retry_interval_sec: float = 2.0) -> bool:
        """
        Acquires dedicated PostgreSQL session-level advisory lock.
        Permits short retry window for deployment handover (SIGTERM / container swap).
        Fails closed if another worker holds the lock after retries.
        """
        import psycopg2
        self._owner_conn = psycopg2.connect(getattr(self, "owner_dsn", self.dsn))
        if getattr(self, "is_cohort_pilot", False):
            try:
                verify_cohort_database(self._owner_conn, evidence=False)
            except Exception:
                self._owner_conn.close()
                self._owner_conn = None
                raise
        with self._owner_conn.cursor() as cur:
            cur.execute("SET TIME ZONE 'GMT';")
            cur.execute("SET application_name = %s;", (f"sm_worker_{self.worker_id}",))

        for attempt in range(1, max_attempts + 1):
            acquired = acquire_sec_owner_lock(self._owner_conn)
            if acquired:
                self._owner_lock_acquired = True
                raw_ready = os.environ.get("ARX_WORKER_READY_AT_UTC", "").strip()
                if raw_ready:
                    ready_dt = datetime.fromisoformat(raw_ready.replace("Z", "+00:00"))
                    self._owner_lock_acquired_at = (
                        ready_dt.replace(tzinfo=timezone.utc)
                        if ready_dt.tzinfo is None
                        else ready_dt.astimezone(timezone.utc)
                    )
                elif getattr(self, "trial_scheduler", None) is not None:
                    self._owner_lock_acquired_at = self.trial_scheduler.get_ny_now().astimezone(timezone.utc)
                else:
                    self._owner_lock_acquired_at = datetime.now(timezone.utc)
                self.state = WorkerHealthState.OWNER_LOCK_ACQUIRED
                logger.info(f"Worker {self.worker_id} acquired exclusive SEC_EGRESS_OWNER advisory lock.")
                return True
            if attempt < max_attempts:
                logger.warning(
                    f"SEC_EGRESS_OWNER lock contention (attempt {attempt}/{max_attempts}). "
                    f"Waiting {retry_interval_sec}s for outgoing worker handover..."
                )
                time.sleep(retry_interval_sec)

        self._owner_lock_acquired = False
        self.state = WorkerHealthState.OWNER_LOCK_LOST
        logger.error(
            "DUPLICATE_OWNER_REJECTED: Another worker currently holds SEC_EGRESS_OWNER lock. "
            "Failing closed to prevent aggregate rate violation."
        )
        self._owner_conn.close()
        self._owner_conn = None
        return False

    def release_egress_authority(self) -> None:
        """Releases session advisory lock on shutdown."""
        self._owner_lock_acquired = False
        if self._owner_conn and not self._owner_conn.closed:
            try:
                release_sec_owner_lock(self._owner_conn)
            except Exception as e:
                logger.warning(f"Error releasing SEC owner lock: {e}")
            finally:
                self._owner_conn.close()
                self._owner_conn = None
        self.state = WorkerHealthState.OWNER_LOCK_LOST

    def _handle_shutdown_signal(self, signum: int, frame: Any) -> None:
        """
        Catches SIGTERM / SIGINT for worker shutdown (Control B).

        Signal handling semantics:
        - If the worker is idle, immediately releases the session advisory lock
          and terminates the process cleanly.
        - If a work cycle is currently in-flight, defers graceful lock release until
          the active cycle concludes, preventing dropping advisory locks underneath
          active state modification.
        - For forced emergency termination, container runtimes (e.g. Railway) issue
          SIGKILL or terminate the container, dropping the TCP connection to PostgreSQL.
          The PostgreSQL server kernel automatically detects TCP socket EOF and releases
          session advisory lock LOCK_SEC_EGRESS_OWNER immediately upon connection teardown.
        """
        logger.info(
            f"Worker {self.worker_id} received shutdown signal {signum}."
        )
        self._running = False
        if getattr(self, "_is_executing_cycle", False):
            logger.warning(
                f"Worker {self.worker_id} is currently executing cycle; deferring graceful lock release until cycle completion."
            )
            self._shutdown_requested = True
            return

        logger.info("Executing immediate Control B teardown and releasing advisory lock...")
        self.release_egress_authority()
        if getattr(self, "backup_scheduler", None):
            self.backup_scheduler.stop()
        sys.exit(0)

    def _setup_signals(self) -> None:
        """Registers signal handlers for graceful shutdown (Control B)."""
        try:
            signal.signal(signal.SIGTERM, self._handle_shutdown_signal)
            signal.signal(signal.SIGINT, self._handle_shutdown_signal)
        except (ValueError, AttributeError):
            pass

    def _recover_stale_run_requests(self) -> int:
        if getattr(self, "is_cohort_pilot", False):
            scheduler = self.trial_scheduler
            subjects = [
                self._trial_slot_subject(f"{scheduler.start_date}:SLOT_{idx}:{hour:02d}{minute:02d}")
                for idx, (hour, minute) in enumerate(scheduler.slots, start=1)
            ]
            return self.repository.recover_stale_run_requests(trial_slot_subjects=subjects)
        return self.repository.recover_stale_run_requests()

    def process_run_requests(self) -> int:
        """
        Checks for pending operator run requests, claims them with atomic lease,
        renews heartbeat, and marks them completed under lease fencing.
        Periodically executes stale claim recovery to self-heal abandoned work.
        Enforces backup freshness containment gate fail-closed.
        Returns the number of processed requests.
        """
        now = time.time()
        if now - self._last_stale_recovery_at >= self.stale_recovery_interval_sec:
            try:
                recovered = self._recover_stale_run_requests()
                self._last_stale_recovery_at = now
                if recovered > 0:
                    logger.info(f"Self-healed {recovered} stale run request(s).")
            except Exception as e:
                logger.warning(f"Error during periodic stale request recovery: {e}")

        # Gate check before claiming request
        if not self.containment_gate.check_ingestion_eligibility():
            return 0

        claim_scope = {}
        if getattr(self, "is_cohort_pilot", False):
            scheduler = self.trial_scheduler
            now_ny = scheduler.get_ny_now()
            pre_readiness = self._evaluate_cohort_readiness(now=now_ny)
            if not pre_readiness["ready"]:
                logger.debug("Cohort claim skipped (readiness): %s", pre_readiness["reason"])
                return 0
            progress = self.repository.get_trial_progress(scheduler.trial_id, now_ny.date().isoformat())
            readiness = self._evaluate_cohort_readiness(now=now_ny, progress=progress)
            if not readiness["ready"]:
                logger.debug("Cohort claim skipped (readiness): %s", readiness["reason"])
                return 0
            slot = readiness["slot_id"]
            if slot is None:
                return 0
            claim_scope = {"trial_slot_subject": self._trial_slot_subject(slot)}
        claimed = self.repository.claim_next_run_request(
            self.worker_id, lease_duration_sec=self.lease_duration_sec, **claim_scope
        )
        if not claimed:
            return 0

        req_id = claimed["request_id"]
        lease_token = claimed["lease_token"]
        if claimed.get("request_type") == "TRIAL_SLOT_FORM4":
            # A delayed job must not silently execute under a later slot's quota.
            scheduler = getattr(self, "trial_scheduler", None)
            slot_id = scheduler.get_slot_for_time(scheduler.get_ny_now())[1] if scheduler else None
            if (not slot_id
                    or claimed.get("requested_by_subject_hash") != self._trial_slot_subject(slot_id)):
                self.repository.complete_run_request(
                    req_id, lease_token=lease_token, status="SKIPPED_NOT_ELIGIBLE",
                    failure_code="TRIAL_SLOT_DELIVERY_EXPIRED",
                )
                return 1
        logger.info(f"Claimed operator run request: {req_id} (token={lease_token})")

        # Heartbeat renewal during processing
        self.repository.heartbeat_run_request(req_id, lease_token, extension_sec=self.lease_duration_sec)

        # Gate check before completing request (prevent in-flight threshold breach)
        if not self.containment_gate.check_ingestion_eligibility():
            logger.warning(f"Aborting completion of request {req_id}: backup became stale during execution.")
            return 0

        self._is_executing_cycle = True
        try:
            pipeline = SmartMoneyContinuousPipeline(
                dsn=self.dsn,
                containment_gate=self.containment_gate,
                repository=self.repository,
                allow_test_mode=False,
                cancellation_token=lambda: getattr(self, "_shutdown_requested", False),
                preacquired_lock_conn=self._owner_conn,
                issuers=getattr(self, "governed_issuers", DEFAULT_GOVERNED_ISSUERS),
                ingestion_only=getattr(self, "ingestion_only", False),
                scheduler=getattr(self, "trial_scheduler", None),
            )
            res = pipeline.execute_cycle(
                run_request_id=req_id,
                lease_token=lease_token,
                trigger_type="SCHEDULED" if claimed.get("request_type") == "TRIAL_SLOT_FORM4" else "OPERATOR",
                **({"expected_trial_slot_id": slot_id} if claimed.get("request_type") == "TRIAL_SLOT_FORM4" else {}),
            )
            cycle_status = res.get("status")
            if cycle_status in ("SKIPPED_NOT_ELIGIBLE", "SKIPPED_ALREADY_EXECUTED_TODAY"):
                logger.info(
                    f"Operator run request {req_id} skipped ({cycle_status}): {res.get('reason')}"
                )
                try:
                    req_row = self.repository.get_run_request(req_id)
                    if req_row and req_row.get("status") == "RUNNING":
                        self.repository.complete_run_request(
                            req_id,
                            lease_token=lease_token,
                            status=cycle_status,
                            failure_code=None,
                        )
                except Exception as comp_err:
                    logger.warning(f"Could not record skip terminal status for {req_id}: {comp_err}")
                return 1

            logger.info(f"Completed operator run request: {req_id} -> snapshot {res.get('snapshot_id')}")
            return 1
        except StaleLeaseOwnershipLostError as e:
            logger.warning(f"Lease lost for request {req_id} (stale worker fenced): {e}")
            return 0
        except Exception as e:
            logger.error(f"Failed processing operator run request {req_id}: {e}")
            try:
                self.repository.complete_run_request(
                    req_id,
                    lease_token=lease_token,
                    status="FAILED",
                    failure_code=str(type(e).__name__),
                )
            except Exception as fail_err:
                logger.warning(f"Could not record failure status for request {req_id}: {fail_err}")
            return 0
        finally:
            self._is_executing_cycle = False
            if getattr(self, "_shutdown_requested", False):
                logger.info(
                    f"Worker {self.worker_id} completed in-flight cycle; executing deferred shutdown."
                )
                self.release_egress_authority()
                if getattr(self, "backup_scheduler", None):
                    self.backup_scheduler.stop()
                sys.exit(0)

    def run_historical_backfill(
        self,
        *,
        ticker: Optional[str] = None,
        manifest_path: Optional[Any] = None,
        rate_limiter: Optional[Any] = None,
        max_retries_per_accession: int = 1,
        fallback_urls: Optional[Dict[str, Any]] = None,
        allow_test_mode: bool = False,
    ) -> Dict[str, Any]:
        """Execute dedicated one-time HISTORICAL_BACKFILL path under verified owner lock."""
        from analyst_dashboard.smart_money.historical_backfill import execute_historical_backfill

        resolved_ticker = ticker or os.environ.get("ARX_BACKFILL_ISSUER_TICKER") or "JPM"
        result = execute_historical_backfill(
            ticker=resolved_ticker,
            dsn=self.dsn,
            owner_conn=self._owner_conn,
            storage_adapter=self.freshness_authority.storage_adapter,
            containment_gate=self.containment_gate,
            repository=self.repository,
            manifest_path=manifest_path,
            rate_limiter=rate_limiter,
            max_retries_per_accession=max_retries_per_accession,
            fallback_urls=fallback_urls,
            max_age_sec=self.containment_policy.max_verified_age_seconds,
            allow_test_mode=allow_test_mode,
            cancellation_token=lambda: getattr(self, "_shutdown_requested", False),
        )
        self.last_backfill_result = result
        return result

    def run_cycle(self) -> None:
        """Executes a single operational work cycle."""
        # 0. Emergency stop killswitch check
        if os.environ.get("ARX_EMERGENCY_STOP_ACTIVE", "").strip().upper() in ("TRUE", "1", "YES"):
            logger.warning("Emergency stop active during run_cycle. Entering STANDBY and releasing lock.")
            self.state = WorkerHealthState.STANDBY
            self.release_egress_authority()
            return

        # Revalidate per cycle: an expired grant terminates the OWNER loop and
        # the finally block releases its session-level advisory lock.
        require_continuous_authorization(issuers=getattr(self, "governed_issuers", DEFAULT_GOVERNED_ISSUERS))
        # 1. Evaluate Backup Freshness Containment Gate
        if not self.containment_gate.check_ingestion_eligibility():
            self.state = WorkerHealthState.BLOCKED_DATA_INTEGRITY
            logger.warning(
                f"Work cycle suspended: Backup age containment gate closed "
                f"(status={self.containment_gate.current_state.value}, reason={self.containment_gate.last_error_code})."
            )
            return

        if self.state in (WorkerHealthState.OWNER_LOCK_ACQUIRED, WorkerHealthState.BLOCKED_DATA_INTEGRITY):
            self.state = WorkerHealthState.HEALTHY

        if getattr(self, "is_historical_backfill", False):
            self.run_historical_backfill()
            return

        # Process any pending run requests
        self.dispatch_trial_slot()
        try:
            self.process_run_requests()
        except Exception as e:
            logger.warning(f"Error processing run requests: {e}")

    def start(self, single_cycle: bool = False, poll_interval_sec: float = 5.0) -> None:
        """Starts worker event loop."""
        self._setup_signals()
        init_worker_sentry()
        is_owner = False
        try:
            is_owner = self.validate_preflight()
        except RuntimeError as e:
            if "UNAUTHORIZED_WORKER_ROLE" in str(e):
                self.state = WorkerHealthState.STANDBY
                logger.info(
                    f"Worker {self.worker_id} operating in STANDBY mode: "
                    f"ARX_SEC_EGRESS_ROLE is not OWNER ({e})."
                )
            else:
                raise

        if not is_owner:
            self._running = True
            logger.info(f"Worker {self.worker_id} entered STANDBY loop (status={self.state.value}).")
            try:
                while self._running:
                    if single_cycle:
                        break
                    time.sleep(poll_interval_sec)
                    if os.environ.get("ARX_EMERGENCY_STOP_ACTIVE", "").strip().upper() in ("TRUE", "1", "YES"):
                        continue
                    if get_sec_egress_role() == "OWNER":
                        logger.info("ARX_SEC_EGRESS_ROLE transitioned to OWNER. Attempting activation...")
                        try:
                            if self.validate_preflight():
                                is_owner = True
                                break
                        except RuntimeError:
                            pass
            except (KeyboardInterrupt, SystemExit):
                self._running = False

            if not self._running or not is_owner:
                logger.info(f"Worker {self.worker_id} standby terminated cleanly.")
                return

        if not self.acquire_egress_authority():
            sys.exit(1)

        # Startup recovery of abandoned/stale requests
        try:
            startup_recovered = self._recover_stale_run_requests()
            if startup_recovered > 0:
                logger.info(f"Startup recovery: self-healed {startup_recovered} abandoned run request(s).")
        except Exception as e:
            logger.warning(f"Error during startup stale request recovery: {e}")

        self._running = True

        # Initialize automated scheduled backup thread if enabled
        self.backup_scheduler = None
        if not getattr(self, "is_cohort_pilot", False) and not getattr(self, "is_historical_backfill", False) and (
            os.environ.get("ARX_BACKUP_ENABLED", "").strip().lower() in ("true", "1", "yes")
        ):
            interval_sec = int(os.environ.get("ARX_BACKUP_INTERVAL_SEC", "21600"))
            self.backup_scheduler = SmartMoneyBackupSchedulerThread(
                interval_sec=interval_sec,
                containment_gate=self.containment_gate,
            )
            self.backup_scheduler.start()

        def _sig_handler(signum, frame):
            logger.info(f"Received signal {signum}. Terminating worker gracefully...")
            self._shutdown_requested = True
            self._running = False

        signal.signal(signal.SIGINT, _sig_handler)
        signal.signal(signal.SIGTERM, _sig_handler)

        logger.info(f"Worker {self.worker_id} is running with status {self.state.value}.")

        try:
            if single_cycle or getattr(self, "is_historical_backfill", False):
                self.run_cycle()
            else:
                while self._running:
                    self.run_cycle()
                    time.sleep(poll_interval_sec)
        finally:
            if self.backup_scheduler:
                self.backup_scheduler.stop()
            self.release_egress_authority()
            logger.info(f"Worker {self.worker_id} terminated cleanly.")

    def get_health_envelope(self) -> Dict[str, Any]:
        """
        Returns standardized machine-readable composite health envelope.
        Differentiates worker process health from backup subsystem health.
        Zero secrets or connection strings exposed.
        """
        scheduler_envelope = (
            self.backup_scheduler.get_status_envelope()
            if getattr(self, "backup_scheduler", None)
            else None
        )
        containment_envelope = (
            self.containment_gate.get_observability_envelope()
            if getattr(self, "containment_gate", None)
            else None
        )

        worker_subsystem_healthy = self.state in {
            WorkerHealthState.OWNER_LOCK_ACQUIRED,
            WorkerHealthState.HEALTHY,
            WorkerHealthState.STANDBY,
        }

        degradation_reasons: List[str] = []
        backup_subsystem_healthy = True

        if getattr(self, "backup_scheduler", None) and scheduler_envelope:
            is_running = scheduler_envelope.get("is_running", scheduler_envelope.get("thread_running", False))
            is_alive = scheduler_envelope.get("is_alive", False)
            if not is_alive and is_running:
                backup_subsystem_healthy = False
                degradation_reasons.append("SCHEDULER_THREAD_TERMINATED")
            if scheduler_envelope.get("consecutive_failures", 0) > 0:
                backup_subsystem_healthy = False
                degradation_reasons.append(f"CONSECUTIVE_BACKUP_FAILURES_{scheduler_envelope.get('consecutive_failures')}")
            if scheduler_envelope.get("startup_error"):
                backup_subsystem_healthy = False
                degradation_reasons.append("SCHEDULER_STARTUP_FAILED")
            if scheduler_envelope.get("is_execution_overdue"):
                backup_subsystem_healthy = False
                degradation_reasons.append("BACKUP_EXECUTION_OVERDUE")
            if scheduler_envelope.get("is_stalled"):
                backup_subsystem_healthy = False
                degradation_reasons.append("SCHEDULER_STALLED_NO_PROGRESS")
            if scheduler_envelope.get("is_stale_warning"):
                degradation_reasons.append("BACKUP_FRESHNESS_WARNING")

        if containment_envelope:
            crit_thresh = (
                scheduler_envelope.get("critical_threshold_sec", 43200.0)
                if scheduler_envelope
                else 43200.0
            )
            age = containment_envelope.get("latest_verified_backup_age_seconds")
            if age is not None and age >= crit_thresh:
                backup_subsystem_healthy = False
                degradation_reasons.append("BACKUP_FRESHNESS_CRITICAL")
            if containment_envelope.get("current_state") == "INGESTION_SUSPENDED":
                backup_subsystem_healthy = False
                degradation_reasons.append("CONTAINMENT_GATE_SUSPENDED")

        if not worker_subsystem_healthy:
            degradation_reasons.append(f"WORKER_STATE_{self.state.value}")

        overall_healthy = worker_subsystem_healthy and backup_subsystem_healthy

        return {
            "worker_id": self.worker_id,
            "status": self.state.value,
            "overall_healthy": overall_healthy,
            "worker_subsystem_healthy": worker_subsystem_healthy,
            "backup_subsystem_healthy": backup_subsystem_healthy,
            "has_owner_lock": self._has_verified_owner_lock(),
            "degradation_reasons": degradation_reasons,
            "backup_scheduler": scheduler_envelope,
            "containment": containment_envelope,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }


def main():
    """CLI Entrypoint: python -m analyst_dashboard.smart_money.worker"""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    import argparse
    parser = argparse.ArgumentParser(description="ARX Terminal Smart Money Worker")
    parser.add_argument("--canary-nvda", action="store_true", help="Execute bounded single-shot NVDA SEC canary")
    parser.add_argument("--ten-issuer-pilot", action="store_true", help="Execute bounded sequential 10-issuer SEC pilot")
    parser.add_argument("--authorize-pilot", action="store_true", help="Explicit one-shot owner authorization for --ten-issuer-pilot")
    parser.add_argument("--pilot-expires-at", type=str, default=None, help="Authorization expiry ISO timestamp")
    parser.add_argument("--pilot-release-sha", type=str, default=None, help="Authorization production release SHA binding")
    parser.add_argument("--two-issuer-trial", action="store_true", help="Execute bounded 2-issuer recurring SEC trial")
    parser.add_argument("--historical-backfill", action="store_true", help="Execute bounded one-time JPM HISTORICAL_BACKFILL")
    parser.add_argument("--single-cycle", action="store_true", help="Execute a single worker cycle and terminate")
    parser.add_argument("--telemetry-probe", action="store_true", help="Emit safe nonfatal diagnostic telemetry probe and exit")
    parser.add_argument("--probe-uuid", type=str, default=None, help="Explicit UUID for telemetry probe")
    parser.add_argument("--directive-id", type=str, default="ARX-SM-ACT-020-SENTRY-ACCEPTANCE-005", help="Directive ID for telemetry probe")
    args, _ = parser.parse_known_args()

    if args.telemetry_probe:
        logger.info(f"Emitting safe diagnostic telemetry probe for directive {args.directive_id}...")
        res = emit_worker_telemetry_probe(directive_id=args.directive_id, probe_uuid=args.probe_uuid)
        print(json.dumps(res, indent=2, default=str))
        sys.exit(0 if res.get("status") == "SENT" else 1)

    if args.canary_nvda:
        from analyst_dashboard.smart_money.canary_runner import run_nvda_canary
        logger.info("Executing bounded NVDA SEC Form 4 canary via worker CLI...")
        res = run_nvda_canary()
        print(json.dumps(res, indent=2, default=str))
        sys.exit(0 if res.get("verdict") == "SUCCESS" else 1)

    if args.ten_issuer_pilot:
        if args.authorize_pilot:
            os.environ["ARX_TEN_ISSUER_PILOT_AUTHORIZED"] = "true"
        if args.pilot_expires_at:
            os.environ["ARX_TEN_ISSUER_PILOT_EXPIRES_AT"] = args.pilot_expires_at
        if args.pilot_release_sha:
            os.environ["ARX_TEN_ISSUER_PILOT_RELEASE_SHA"] = args.pilot_release_sha
        from analyst_dashboard.smart_money.pilot_runner import run_ten_issuer_pilot
        logger.info("Executing bounded 10-issuer SEC Form 4 pilot via worker CLI (supervised process)...")
        res = run_ten_issuer_pilot()
        print(json.dumps(res, indent=2, default=str))
        sys.exit(0 if res.get("verdict") == "SUCCESS" else 1)

    if args.two_issuer_trial:
        os.environ["ARX_CONTINUOUS_AUTH_SCOPE"] = "RECURRING_2_ISSUER_FORM4_TRIAL"
        os.environ["ARX_SMART_MONEY_INGESTION_ONLY"] = "true"
    elif args.historical_backfill:
        os.environ["ARX_CONTINUOUS_AUTH_SCOPE"] = SCOPE_HISTORICAL_BACKFILL
        os.environ["ARX_SMART_MONEY_INGESTION_ONLY"] = "true"
        args.single_cycle = True

    worker = SmartMoneyIngestionWorker()
    try:
        worker.start(single_cycle=args.single_cycle)
    except Exception as e:
        capture_worker_exception(e)
        logger.critical(f"FATAL: Worker terminated with exception: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
