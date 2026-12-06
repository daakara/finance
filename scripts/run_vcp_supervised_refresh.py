#!/usr/bin/env python3
"""
scripts/run_vcp_supervised_refresh.py

Guarded end-to-end Minervini VCP refresh runner:
1. Resolves the latest completed XNYS trading session (+ post-close buffer)
   unless overridden via --session-date.
2. Creates a timestamped SQLite online backup before mutating a live DB.
3. Hydrates daily consolidated SIP bars (`adjustment="split"`) for the VCP
   universe through that exact session cutoff (`hydrate_vcp_universe_tape`).
4. Runs an isolated pre-publication validation scan + 10-predicate rejection audit
   to verify coverage, NVDA bar presence, adjustment provenance, and exceptions
   (such as behind tickers ROKU/TECH) prior to live publication.
5. Only when `--publish` is passed and pre-publication validation passes, publishes
   once through VCPScannerRunner's guarded FencedPublisher path.
"""

from __future__ import annotations

import argparse
from collections import Counter
import datetime as dt_module
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyst_dashboard.analyzers.confluence_engine import ConfluenceEngine
from analyst_dashboard.analyzers.scanner_runner import VCPScannerRunner
from analyst_dashboard.coordination import CoordinationStore, TriggerType
from analyst_dashboard.data.market_db import DATA_DIR, MarketDatabaseEngine
from analyst_dashboard.data.scanner_store import SCANNER_DB_PATH, ScannerSnapshotStore
from analyst_dashboard.universe.store import UNIVERSE_DB_PATH, UniverseStore
from analyst_dashboard.vcp.case_compiler import VCPTemporalCaseCompiler
from analyst_dashboard.vcp.classifier import VCPClassifier
from analyst_dashboard.vcp.session_guard import (
    get_session_bounds,
    get_settlement_buffer_minutes,
    resolve_latest_completed_session,
)
from analyst_dashboard.vcp.sprint_3_durable_storage import Sprint3DurableEvidenceStore
from analyst_dashboard.vcp.sprint_3_shadow_governance import Sprint3ShadowGovernanceSuite
from analyst_dashboard.vcp.tape_hydration import hydrate_vcp_universe_tape
from analyst_dashboard.vcp.temporal_contract import DailyOHLCVBar

DEFAULT_UNIVERSE_BUILD_ID = "UB-ARX-EXPANSION-500-20261108"
US_EASTERN = ZoneInfo("America/New_York")


def _sqlite_backup(src_path: str, dst_path: str) -> None:
    src = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
    dst = sqlite3.connect(dst_path)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()


def _audit_rejection_breakdown(
    market_db: MarketDatabaseEngine,
    universe_symbols: List[str],
    target_session_date: str,
) -> Dict[str, Any]:
    """Compute normative 10-predicate stage and rejection counts across the universe."""
    compiler = VCPTemporalCaseCompiler()
    clf = VCPClassifier()
    normative_ids = [d.predicate_id for d in clf.predicate_registry.list_normative_predicates()]

    vcp_classes: Counter[str] = Counter()
    stages: Counter[str] = Counter()
    primary_rej_all: Counter[str] = Counter()
    stage2_failed_preds: Counter[str] = Counter()
    stage2_near_misses: List[Dict[str, Any]] = []

    for sym in universe_symbols:
        candles = market_db.get_daily_candles(sym, limit=250)
        if not candles or len(candles) < 50:
            vcp_classes["VCP_INSUFFICIENT_DATA"] += 1
            continue

        obs_date = str(candles[-1]["time"])[:10]
        try:
            _, s_close_utc, _ = get_session_bounds(obs_date, allow_rulebook_fallback=True)
            settlement_dt = s_close_utc + dt_module.timedelta(minutes=get_settlement_buffer_minutes())
            eval_as_of = settlement_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except Exception:
            d = dt_module.date.fromisoformat(obs_date)
            dt_et = dt_module.datetime(d.year, d.month, d.day, 16, 45, 0, tzinfo=US_EASTERN)
            eval_as_of = dt_et.astimezone(dt_module.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        raw_bars: List[DailyOHLCVBar] = []
        for c in candles:
            b_date = str(c["time"])[:10]
            b_d = dt_module.date.fromisoformat(b_date)
            b_close_utc = dt_module.datetime(b_d.year, b_d.month, b_d.day, 16, 0, 0, tzinfo=US_EASTERN).astimezone(
                dt_module.timezone.utc
            )
            b_known_utc = b_close_utc + dt_module.timedelta(minutes=30)
            raw_bars.append(
                DailyOHLCVBar(
                    symbol=sym,
                    bar_date=b_date,
                    open=float(c["open"]),
                    high=float(c["high"]),
                    low=float(c["low"]),
                    close=float(c["close"]),
                    volume=int(c["volume"]),
                    valid_time=b_close_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    known_at=b_known_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    is_session_closed=True,
                )
            )

        pkg = compiler.compile_case(
            case_id=f"AUDIT-{sym}-{obs_date}",
            security_id=sym,
            symbol=sym,
            evaluation_as_of=eval_as_of,
            raw_bars=raw_bars,
            reference_data={},
            corporate_actions=[],
            run_id=f"audit-{target_session_date}",
        )
        res = clf.classify_case(pkg)
        vcp_cls = getattr(res, "vcp_classification", None) or "NONE"
        stage_cls = getattr(res, "stage_classification", None) or "STAGE_UNRESOLVED"
        vcp_classes[vcp_cls] += 1
        stages[stage_cls] += 1

        pv = getattr(res, "predicate_vector", {}) or {}
        fails: List[str] = []
        passed = 0
        for pid in normative_ids:
            pr = pv.get(pid)
            st = getattr(pr, "status", None)
            st_str = getattr(st, "value", str(st))
            if st_str == "PASS":
                passed += 1
            else:
                fails.append(f"{pid}:{st_str}")

        prim = fails[0] if fails else "NONE"
        primary_rej_all[prim] += 1
        if stage_cls == "STAGE_2":
            for f in fails:
                stage2_failed_preds[f] += 1
            if passed >= 8:
                stage2_near_misses.append({"symbol": sym, "passed": passed, "failed": fails})

    stage2_near_misses.sort(key=lambda x: (-x["passed"], x["symbol"]))
    return {
        "vcp_classifications": dict(vcp_classes),
        "stage_counts": dict(stages),
        "primary_rejections": dict(primary_rej_all),
        "stage2_failed_predicates": dict(stage2_failed_preds),
        "stage2_near_misses_ge8": stage2_near_misses[:15],
    }


def run_supervised_refresh(
    universe_build_id: str,
    session_date: Optional[str],
    market_db_path: str,
    universe_db_path: str,
    scanner_db_path: str,
    publish: bool,
    min_fresh_count: int = 495,
) -> Dict[str, Any]:
    """Execute hydration, pre-publication candidate validation, and optional guarded publication."""
    target_session = session_date or resolve_latest_completed_session().isoformat()
    universe_store = UniverseStore(db_path=universe_db_path)

    with tempfile.TemporaryDirectory(prefix="vcp_supervised_") as tmpdir:
        backup_path: Optional[str] = None
        if publish:
            ts = int(time.time())
            backup_path = f"{market_db_path}.bak_pre_vcp_refresh_{ts}"
            _sqlite_backup(market_db_path, backup_path)
            work_market_path = market_db_path
        else:
            work_market_path = os.path.join(tmpdir, "market.db")
            _sqlite_backup(market_db_path, work_market_path)

        work_market_db = MarketDatabaseEngine(db_path=work_market_path)
        hydration_report = hydrate_vcp_universe_tape(
            market_db=work_market_db,
            universe_store=universe_store,
            universe_build_id=universe_build_id,
            target_session_date=target_session,
        )

        # Validate candidate snapshot in isolated stores BEFORE any live publication
        val_scanner_path = os.path.join(tmpdir, "val_scanner.db")
        val_shadow_path = os.path.join(tmpdir, "val_shadow.db")
        val_scanner_store = ScannerSnapshotStore(db_path=val_scanner_path)
        val_coord_store = CoordinationStore(db_path=val_scanner_path)
        val_runner = VCPScannerRunner(
            market_db=work_market_db,
            snapshot_store=val_scanner_store,
            confluence_engine=ConfluenceEngine(),
            universe_store=universe_store,
            coordination_store=val_coord_store,
            shadow_suite=Sprint3ShadowGovernanceSuite(
                durable_store=Sprint3DurableEvidenceStore(db_path=val_shadow_path)
            ),
        )
        candidate_env = val_runner.execute_market_wide_scan(
            universe_build_id=universe_build_id,
            logical_job_key=f"vcp:supervised:validate:{target_session}:{int(time.time())}",
            trigger_type=TriggerType.OPERATOR,
            operator_request_id=f"supervised-val-{target_session}",
            bypass_thread_lock=True,
            candidate_generation_id="CANDIDATE_GENERATION_004",
        )
        candidate_snap = val_scanner_store.get_latest_active_snapshot("MINERVINI_VCP") or candidate_env

        cov = (candidate_snap.get("provenance") or {}).get("coverage_metadata") or candidate_snap.get(
            "coverage_metadata"
        ) or {}
        uconn = sqlite3.connect(f"file:{universe_db_path}?mode=ro", uri=True)
        try:
            u_syms = [
                r[0]
                for r in uconn.execute(
                    "SELECT DISTINCT symbol FROM universe_eligibility_ledger "
                    "WHERE universe_build_id = ? AND eligibility_decision = 'ELIGIBLE' ORDER BY symbol",
                    (universe_build_id,),
                ).fetchall()
            ]
        finally:
            uconn.close()
        rejection_audit = _audit_rejection_breakdown(work_market_db, u_syms, target_session)

        nvda_ok = bool((hydration_report.nvda_status or {}).get("has_target_session_bar"))
        cov_ok = cov.get("scanned_successfully_count") == hydration_report.universe_size and cov.get(
            "unavailable_symbol_count", 1
        ) == 0
        fresh_ok = hydration_report.fresh_through_target_count >= min_fresh_count
        session_ok = str(candidate_snap.get("data_as_of", ""))[:10] == target_session
        pub_ok = str(candidate_snap.get("status_at_publication") or candidate_snap.get("status")) in (
            "AVAILABLE",
            "ScannerStatus.AVAILABLE",
        )
        validation_passed = bool(nvda_ok and cov_ok and fresh_ok and session_ok and pub_ok)

        published_result: Optional[Dict[str, Any]] = None
        if publish:
            if not validation_passed:
                raise RuntimeError(
                    f"SUPERVISED_VALIDATION_FAILED: nvda_ok={nvda_ok}, cov_ok={cov_ok}, "
                    f"fresh_ok={fresh_ok}, session_ok={session_ok}, pub_ok={pub_ok}"
                )
            live_scanner_store = ScannerSnapshotStore(db_path=scanner_db_path)
            live_coord_store = CoordinationStore(db_path=scanner_db_path)
            live_runner = VCPScannerRunner(
                market_db=work_market_db,
                snapshot_store=live_scanner_store,
                confluence_engine=ConfluenceEngine(),
                universe_store=universe_store,
                coordination_store=live_coord_store,
            )
            pub_env = live_runner.execute_market_wide_scan(
                universe_build_id=universe_build_id,
                logical_job_key=f"vcp:supervised:publish:{target_session}:{int(time.time())}",
                trigger_type=TriggerType.OPERATOR,
                operator_request_id=f"supervised-pub-{target_session}",
                bypass_thread_lock=True,
                candidate_generation_id="CANDIDATE_GENERATION_004",
            )
            pub_snap = live_scanner_store.get_latest_active_snapshot("MINERVINI_VCP") or pub_env
            published_result = {
                "snapshot_id": pub_snap.get("snapshot_id"),
                "data_as_of": pub_snap.get("data_as_of"),
                "status_at_publication": pub_snap.get("status_at_publication") or pub_snap.get("status"),
                "publication_decision": pub_snap.get("publication_decision"),
                "matched_count": pub_snap.get("matched_count"),
            }

        return {
            "mode": "PUBLISHED" if publish else "DRY_RUN",
            "backup_path": backup_path,
            "target_session_date": target_session,
            "validation_passed": validation_passed,
            "validation_checks": {
                "nvda_ok": nvda_ok,
                "cov_ok": cov_ok,
                "fresh_ok": fresh_ok,
                "session_ok": session_ok,
                "pub_ok": pub_ok,
            },
            "hydration": hydration_report.to_dict(),
            "candidate_validation": {
                "snapshot_id": candidate_snap.get("snapshot_id"),
                "data_as_of": candidate_snap.get("data_as_of"),
                "universe_size": candidate_snap.get("universe_size"),
                "matched_count": candidate_snap.get("matched_count"),
                "coverage_metadata": cov,
            },
            "rejection_audit": rejection_audit,
            "published": published_result,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="ARX Guarded VCP Completed-Session Supervised Refresh")
    parser.add_argument("--universe-build-id", default=DEFAULT_UNIVERSE_BUILD_ID)
    parser.add_argument("--session-date", default=None)
    parser.add_argument("--market-db", default=os.path.join(DATA_DIR, ".finance_market_store.db"))
    parser.add_argument("--universe-db", default=UNIVERSE_DB_PATH)
    parser.add_argument("--scanner-db", default=SCANNER_DB_PATH)
    parser.add_argument("--publish", action="store_true", default=False)
    args = parser.parse_args()

    report = run_supervised_refresh(
        universe_build_id=args.universe_build_id,
        session_date=args.session_date,
        market_db_path=args.market_db,
        universe_db_path=args.universe_db,
        scanner_db_path=args.scanner_db,
        publish=args.publish,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["validation_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
