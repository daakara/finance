"""ARX Terminal — VCP Market-Tape Hydration Service (Completed XNYS Session Cutoff).

Hydrates persistent daily OHLCV bars and sidecar provenance for the active VCP
executable universe using Alpaca consolidated SIP (`feed="sip"`, `adjustment="split"`),
anchored strictly to the newest completed XNYS trading session with settlement buffer
elapsed. Preserves fail-closed classification whenever a symbol lacks a completed
session bar or has unverified/unknown adjustment history.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
import json
import logging
import math
import os
import sqlite3
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.parse
import urllib.request

try:
    import pandas as pd
except ImportError:
    pd = None

from analyst_dashboard.data.market_db import MarketDatabaseEngine
from analyst_dashboard.data.market_evidence import (
    AdjustmentState,
    IngestionSource,
    MarketProvenance,
    ObservationPrecision,
    ObservationSource,
    Provider,
    assess_structural_quality,
)
from analyst_dashboard.vcp.session_guard import (
    get_session_bounds,
    is_us_equity_trading_session,
    resolve_latest_completed_session,
)

logger = logging.getLogger("arx.vcp.tape_hydration")

DEFAULT_REBUILD_START_DATE = "2025-01-02"
DEFAULT_MIN_BARS_REQUIRED = 252
DEFAULT_REBUILD_BATCH_SIZE = 15
DEFAULT_APPEND_BATCH_SIZE = 40
DEFAULT_BATCH_PACING_SEC = 0.35

FetchBarsFn = Callable[[List[str], str, str], Dict[str, List[Dict[str, Any]]]]


@dataclass
class VcpTapeHydrationReport:
    """Audit summary returned by `hydrate_vcp_universe_tape`."""

    target_session_date: str
    latest_completed_session: str
    universe_build_id: Optional[str]
    universe_size: int
    rebuilt_count: int
    appended_count: int
    skipped_count: int
    failed_validation_count: int
    fresh_through_target_count: int
    split_adjusted_only_count: int
    unknown_adjustment_symbols: List[str] = field(default_factory=list)
    stale_exceptions: List[Dict[str, Any]] = field(default_factory=list)
    nvda_status: Optional[Dict[str, Any]] = None
    hydrated_at_utc: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def default_fetch_alpaca_sip_bars(
    symbols: List[str],
    start_date: str,
    end_date: str,
) -> Dict[str, List[Dict[str, Any]]]:
    """Fetch split-adjusted daily consolidated SIP bars from Alpaca Markets Data v2."""
    api_key = os.getenv("ALPACA_API_KEY_ID", "").strip()
    api_secret = os.getenv("ALPACA_API_SECRET_KEY", "").strip()
    if not api_key or not api_secret:
        raise RuntimeError(
            "ALPACA_CREDENTIALS_MISSING: ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY are required for SIP hydration."
        )

    out: Dict[str, List[Dict[str, Any]]] = {s: [] for s in symbols}
    page_token: Optional[str] = None
    end_iso = f"{end_date[:10]}T23:59:59Z"

    while True:
        params: Dict[str, str] = {
            "symbols": ",".join(symbols),
            "timeframe": "1Day",
            "start": start_date[:10],
            "end": end_iso,
            "adjustment": "split",
            "feed": "sip",
            "limit": "10000",
        }
        if page_token:
            params["page_token"] = page_token
        url = "https://data.alpaca.markets/v2/stocks/bars?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(
            url,
            headers={
                "APCA-API-KEY-ID": api_key,
                "APCA-API-SECRET-KEY": api_secret,
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        bars_map = payload.get("bars") or {}
        for sym, sym_bars in bars_map.items():
            if isinstance(sym_bars, list):
                out.setdefault(sym.upper().strip(), []).extend(sym_bars)
        page_token = payload.get("next_page_token")
        if not page_token:
            break
    return out


def _validate_and_frame_sip_bars(
    bars: List[Dict[str, Any]],
    target_session_date: str,
) -> Tuple[bool, Any, Optional[str]]:
    """Validate raw Alpaca SIP bars before committing any DB mutation."""
    if not bars:
        return False, None, "EMPTY_SIP_RESPONSE"

    cleaned_rows: List[Dict[str, Any]] = []
    seen_dates = set()
    for idx, bar in enumerate(bars):
        if not isinstance(bar, dict):
            return False, None, f"MALFORMED_BAR_AT_{idx}"
        raw_t = bar.get("t") or bar.get("time") or bar.get("trade_date")
        if not raw_t:
            return False, None, f"MISSING_TIMESTAMP_AT_{idx}"
        t_str = str(raw_t)[:10]
        try:
            date.fromisoformat(t_str)
        except ValueError:
            return False, None, f"INVALID_TRADE_DATE_{t_str}"
        if t_str > target_session_date:
            return False, None, f"BAR_AFTER_TARGET_SESSION_{t_str}"
        if t_str in seen_dates:
            continue
        seen_dates.add(t_str)

        try:
            o_val = float(bar["o"] if "o" in bar else bar["open"])
            h_val = float(bar["h"] if "h" in bar else bar["high"])
            l_val = float(bar["l"] if "l" in bar else bar["low"])
            c_val = float(bar["c"] if "c" in bar else bar["close"])
            v_raw = bar["v"] if "v" in bar else bar["volume"]
            v_val = float(v_raw)
        except Exception:
            return False, None, f"NON_NUMERIC_OHLCV_{t_str}"

        if any(math.isnan(x) or math.isinf(x) for x in (o_val, h_val, l_val, c_val, v_val)):
            return False, None, f"NON_FINITE_OHLCV_{t_str}"
        if min(o_val, h_val, l_val, c_val) <= 0 or v_val < 0:
            return False, None, f"NON_POSITIVE_PRICE_OR_VOLUME_{t_str}"
        if not v_val.is_integer():
            return False, None, f"FRACTIONAL_VOLUME_{t_str}"
        if h_val < max(o_val, c_val, l_val) or l_val > min(o_val, c_val):
            return False, None, f"OHLC_GEOMETRY_VIOLATION_{t_str}"

        cleaned_rows.append(
            {
                "Date": t_str,
                "Open": o_val,
                "High": h_val,
                "Low": l_val,
                "Close": c_val,
                "Volume": int(v_val),
            }
        )

    if not cleaned_rows:
        return False, None, "EMPTY_VALIDATED_SERIES"

    cleaned_rows.sort(key=lambda r: r["Date"])
    if pd is not None:
        df = pd.DataFrame(cleaned_rows)
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")
        return True, df, None

    list_rows = [
        {
            "time": r["Date"],
            "open": r["Open"],
            "high": r["High"],
            "low": r["Low"],
            "close": r["Close"],
            "volume": r["Volume"],
        }
        for r in cleaned_rows
    ]
    return True, list_rows, None


def _resolve_universe_symbols(
    universe_store: Optional[Any],
    universe_build_id: Optional[str],
    symbols_override: Optional[List[str]],
) -> List[str]:
    if symbols_override:
        return sorted({s.strip().upper() for s in symbols_override if s and s.strip()})
    if universe_store is None or not universe_build_id:
        raise ValueError("UNIVERSE_REQUIRED: Either symbols_override or universe_store + universe_build_id is required.")

    if hasattr(universe_store, "get_scannable_membership"):
        members = universe_store.get_scannable_membership(universe_build_id)
        if members:
            return sorted({s.strip().upper() for s in members})
    if hasattr(universe_store, "get_eligible_membership"):
        members = universe_store.get_eligible_membership(universe_build_id)
        if members:
            return sorted({s.strip().upper() for s in members})

    db_path = getattr(universe_store, "db_path", None)
    if db_path and os.path.exists(db_path):
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                "SELECT DISTINCT symbol FROM universe_eligibility_ledger "
                "WHERE universe_build_id = ? AND eligibility_decision = 'ELIGIBLE' ORDER BY symbol",
                (universe_build_id,),
            ).fetchall()
            if rows:
                return [str(r[0]).strip().upper() for r in rows]
        finally:
            conn.close()

    raise ValueError(f"EMPTY_OR_MISSING_UNIVERSE: No eligible symbols resolved for build '{universe_build_id}'.")


def _inspect_symbol_tape_state(db_path: str, symbols: List[str]) -> Dict[str, Dict[str, Any]]:
    """Inspect daily OHLCV coverage and per-row adjustment purity in a single SQLite pass."""
    state: Dict[str, Dict[str, Any]] = {}
    if not symbols:
        return state

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        for idx in range(0, len(symbols), 250):
            chunk = symbols[idx : idx + 250]
            ph = ",".join("?" * len(chunk))
            rows = cur.execute(
                f"""
                SELECT
                    d.symbol,
                    COUNT(*) AS bar_count,
                    MIN(d.trade_date) AS min_date,
                    MAX(d.trade_date) AS max_date,
                    SUM(CASE WHEN d.open IS NULL OR d.high IS NULL OR d.low IS NULL OR d.close IS NULL
                                  OR d.open <= 0 OR d.high <= 0 OR d.low <= 0 OR d.close <= 0
                                  OR d.volume IS NULL OR d.volume < 0
                                  OR d.high < d.low OR d.high < d.open OR d.high < d.close
                                  OR d.low > d.open OR d.low > d.close
                             THEN 1 ELSE 0 END) AS invalid_cnt,
                    SUM(CASE WHEN p.adjustment_state IS NULL OR p.adjustment_state != ?
                             THEN 1 ELSE 0 END) AS non_split_cnt
                FROM asset_ohlcv_daily d
                LEFT JOIN asset_ohlcv_provenance p
                    ON d.symbol = p.symbol AND d.trade_date = p.trade_date
                WHERE d.symbol IN ({ph})
                GROUP BY d.symbol
                """,
                [AdjustmentState.SPLIT_ADJUSTED_ONLY, *chunk],
            ).fetchall()

            prov_rows = cur.execute(
                f"""
                SELECT p.symbol, p.adjustment_state
                FROM asset_ohlcv_provenance p
                INNER JOIN (
                    SELECT symbol, MAX(trade_date) AS mx
                    FROM asset_ohlcv_provenance
                    WHERE symbol IN ({ph})
                    GROUP BY symbol
                ) m ON p.symbol = m.symbol AND p.trade_date = m.mx
                """,
                chunk,
            ).fetchall()
            latest_adj_map = {r[0]: r[1] for r in prov_rows}

            for sym, bar_cnt, min_d, max_d, inv_cnt, non_split_cnt in rows:
                non_split = int(non_split_cnt or 0)
                latest_adj = latest_adj_map.get(sym, AdjustmentState.UNKNOWN)
                effective_adj = (
                    AdjustmentState.SPLIT_ADJUSTED_ONLY
                    if non_split == 0 and latest_adj == AdjustmentState.SPLIT_ADJUSTED_ONLY
                    else (latest_adj if latest_adj != AdjustmentState.SPLIT_ADJUSTED_ONLY else AdjustmentState.UNKNOWN)
                )
                state[sym] = {
                    "bar_count": int(bar_cnt or 0),
                    "min_date": min_d,
                    "max_date": max_d,
                    "invalid_cnt": int(inv_cnt or 0),
                    "non_split_cnt": non_split,
                    "latest_adjustment_state": latest_adj,
                    "window_adjustment_state": effective_adj,
                }
    finally:
        conn.close()
    return state


def _last_session_from_series(series: Any) -> str:
    if pd is not None and isinstance(series, pd.DataFrame):
        return series.index[-1].strftime("%Y-%m-%d")
    return str(series[-1]["time"])[:10]


def hydrate_vcp_universe_tape(
    market_db: MarketDatabaseEngine,
    universe_store: Optional[Any] = None,
    universe_build_id: Optional[str] = None,
    symbols_override: Optional[List[str]] = None,
    target_session_date: Optional[str] = None,
    now_utc: Optional[datetime] = None,
    settlement_buffer_minutes: Optional[int] = None,
    rebuild_start_date: str = DEFAULT_REBUILD_START_DATE,
    min_bars_required: int = DEFAULT_MIN_BARS_REQUIRED,
    pacing_sec: float = DEFAULT_BATCH_PACING_SEC,
    fetch_bars_fn: Optional[FetchBarsFn] = None,
) -> VcpTapeHydrationReport:
    """Hydrate VCP universe daily bars through the newest completed XNYS session."""
    latest_completed = resolve_latest_completed_session(
        now_utc=now_utc,
        settlement_buffer_minutes=settlement_buffer_minutes,
        allow_rulebook_fallback=False,
    )
    if target_session_date:
        clean_target = str(target_session_date).strip()[:10]
        if not is_us_equity_trading_session(clean_target, allow_rulebook_fallback=False):
            raise ValueError(
                f"NON_TRADING_SESSION: Requested VCP tape session '{clean_target}' is not an open XNYS trading day."
            )
        if date.fromisoformat(clean_target) > latest_completed:
            raise ValueError(
                f"FUTURE_OR_INCOMPLETE_SESSION_BOUND: Requested session '{clean_target}' exceeds latest completed XNYS session '{latest_completed.isoformat()}'."
            )
        eff_target_date = clean_target
    else:
        eff_target_date = latest_completed.isoformat()

    symbols = _resolve_universe_symbols(universe_store, universe_build_id, symbols_override)
    pre_state = _inspect_symbol_tape_state(market_db.db_path, symbols)

    rebuild_syms: List[str] = []
    append_syms: List[str] = []
    skip_syms: List[str] = []

    for sym in symbols:
        st = pre_state.get(sym)
        if not st or st["bar_count"] < min_bars_required or st["invalid_cnt"] > 0 or st["non_split_cnt"] > 0:
            rebuild_syms.append(sym)
        elif st["max_date"] != eff_target_date:
            append_syms.append(sym)
        else:
            skip_syms.append(sym)

    fetcher = fetch_bars_fn or default_fetch_alpaca_sip_bars
    now_iso = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    rebuilt_count = 0
    appended_count = 0
    failed_validation: Dict[str, str] = {}

    def _run_batch(batch: List[str], fetch_start: str, is_rebuild: bool) -> None:
        nonlocal rebuilt_count, appended_count
        bars_map = fetcher(batch, fetch_start, eff_target_date)
        for sym in batch:
            raw_bars = bars_map.get(sym) or []
            ok, framed, err = _validate_and_frame_sip_bars(raw_bars, eff_target_date)
            if not ok:
                # Fail closed: preserve existing rows untouched so stale/UNKNOWN states remain explicit
                failed_validation[sym] = err or "VALIDATION_FAILED"
                continue

            last_sess = _last_session_from_series(framed)
            if not is_rebuild and pre_state.get(sym, {}).get("max_date") == last_sess:
                failed_validation[sym] = f"NO_NEWER_SIP_BAR_BEYOND_{last_sess}"
                continue

            sq = assess_structural_quality(framed)
            prov = MarketProvenance(
                provider=Provider.ALPACA,
                ingestion_source=IngestionSource.DIRECT_PROVIDER,
                observed_at=now_iso,
                observed_date=last_sess,
                observation_precision=ObservationPrecision.DATE,
                observation_source=ObservationSource.PROVIDER_BAR_TIMESTAMP,
                ingested_at=now_iso,
                adjustment_state=AdjustmentState.SPLIT_ADJUSTED_ONLY,
                structural_quality=sq,
                fallback_status=False,
            )
            min_stored = pre_state.get(sym, {}).get("min_date")
            scope_start = (
                min(str(min_stored), rebuild_start_date)
                if (is_rebuild and min_stored)
                else fetch_start
            )
            market_db.save_daily_candles_with_evidence(
                sym,
                framed,
                prov,
                replace_existing_scope=True,
                scope_start_date=scope_start,
                scope_end_date=eff_target_date,
            )
            if is_rebuild:
                rebuilt_count += 1
            else:
                appended_count += 1

    for idx in range(0, len(rebuild_syms), DEFAULT_REBUILD_BATCH_SIZE):
        _run_batch(rebuild_syms[idx : idx + DEFAULT_REBUILD_BATCH_SIZE], rebuild_start_date, is_rebuild=True)
        if pacing_sec > 0 and idx + DEFAULT_REBUILD_BATCH_SIZE < len(rebuild_syms):
            time.sleep(pacing_sec)

    for idx in range(0, len(append_syms), DEFAULT_APPEND_BATCH_SIZE):
        batch = append_syms[idx : idx + DEFAULT_APPEND_BATCH_SIZE]
        min_needed = min(str(pre_state[s]["max_date"]) for s in batch)
        _run_batch(batch, min_needed, is_rebuild=False)
        if pacing_sec > 0 and idx + DEFAULT_APPEND_BATCH_SIZE < len(append_syms):
            time.sleep(pacing_sec)

    post_state = _inspect_symbol_tape_state(market_db.db_path, symbols)
    fresh_count = 0
    split_only_count = 0
    unknown_adj_syms: List[str] = []
    stale_exceptions: List[Dict[str, Any]] = []

    for sym in symbols:
        st = post_state.get(sym)
        if not st:
            unknown_adj_syms.append(sym)
            stale_exceptions.append(
                {
                    "symbol": sym,
                    "max_trade_date": None,
                    "bar_count": 0,
                    "adjustment_state": AdjustmentState.UNKNOWN,
                    "reason": failed_validation.get(sym, "MISSING_OHLCV_HISTORY"),
                }
            )
            continue

        if st["window_adjustment_state"] == AdjustmentState.SPLIT_ADJUSTED_ONLY:
            split_only_count += 1
        else:
            unknown_adj_syms.append(sym)

        is_fresh = st["max_date"] == eff_target_date and st["bar_count"] >= min_bars_required and st["invalid_cnt"] == 0
        if is_fresh:
            fresh_count += 1
        else:
            stale_exceptions.append(
                {
                    "symbol": sym,
                    "max_trade_date": st["max_date"],
                    "bar_count": st["bar_count"],
                    "adjustment_state": st["window_adjustment_state"],
                    "reason": failed_validation.get(sym, f"STALE_TAPE_AS_OF_{st['max_date']}"),
                }
            )

    nvda_state = post_state.get("NVDA") or _inspect_symbol_tape_state(market_db.db_path, ["NVDA"]).get("NVDA")
    nvda_status = (
        {
            "symbol": "NVDA",
            "max_trade_date": nvda_state["max_date"],
            "bar_count": nvda_state["bar_count"],
            "adjustment_state": nvda_state["window_adjustment_state"],
            "has_target_session_bar": nvda_state["max_date"] == eff_target_date,
        }
        if nvda_state
        else {
            "symbol": "NVDA",
            "max_trade_date": None,
            "bar_count": 0,
            "adjustment_state": AdjustmentState.UNKNOWN,
            "has_target_session_bar": False,
        }
    )

    return VcpTapeHydrationReport(
        target_session_date=eff_target_date,
        latest_completed_session=latest_completed.isoformat(),
        universe_build_id=universe_build_id,
        universe_size=len(symbols),
        rebuilt_count=rebuilt_count,
        appended_count=appended_count,
        skipped_count=len(skip_syms),
        failed_validation_count=len(failed_validation),
        fresh_through_target_count=fresh_count,
        split_adjusted_only_count=split_only_count,
        unknown_adjustment_symbols=unknown_adj_syms,
        stale_exceptions=stale_exceptions,
        nvda_status=nvda_status,
        hydrated_at_utc=now_iso,
    )
