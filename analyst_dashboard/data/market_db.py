import sqlite3
import os
import json
import math
import time
import functools
import logging
from datetime import date, datetime, timedelta, timezone
from typing import Dict, Any, List, Optional, Union, Tuple

logger = logging.getLogger(__name__)

try:
    import pandas as pd
except ImportError:
    pd = None

from analyst_dashboard.data.market_evidence import (
    MarketProvenance,
    MarketEvidence,
    Provider,
    IngestionSource,
    ServingSource,
    CacheOrigin,
    ObservationPrecision,
    ObservationSource,
    AdjustmentState,
    StructuralQuality,
    create_legacy_provenance,
    create_cached_evidence,
    assess_structural_quality,
)
from analyst_dashboard.governance.decision_context import (
    is_pit_eligible,
    parse_utc_instant,
)

DATA_DIR = os.getenv("FINANCE_DATA_DIR", os.getenv("DATA_DIR", os.path.expanduser("~")))
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, ".finance_market_store.db")


def retry_sqlite(max_retries: int = 3, base_delay: float = 0.05):
    """Decorator to retry SQLite operations with exponential backoff on database lock contention."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_err = None
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except sqlite3.OperationalError as e:
                    last_err = e
                    err_msg = str(e).lower()
                    if "locked" in err_msg or "busy" in err_msg:
                        if attempt < max_retries - 1:
                            logger.warning(
                                f"SQLite contention on {func.__name__} (attempt {attempt + 1}/{max_retries}): {e}. Retrying in {base_delay * (2 ** attempt):.3f}s..."
                            )
                            time.sleep(base_delay * (2 ** attempt))
                            continue
                    raise
                except Exception:
                    raise
            if last_err:
                raise last_err
        return wrapper
    return decorator


class MarketDatabaseEngine:
    """Production-grade SQLite persistent store for market data, eliminating synthetic fallbacks."""

    def __init__(self, db_path: str = DB_PATH, auto_init: bool = True):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        if auto_init:
            self._init_schema()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.row_factory = sqlite3.Row
        return conn

    @retry_sqlite()
    def _init_schema(self):
        """Create tables for persistent market storage if they do not exist."""
        conn = self._get_connection()
        try:
            with conn:
                cursor = conn.cursor()
                # 1. Historical Daily Candles
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS asset_ohlcv_daily (
                        symbol TEXT NOT NULL,
                        trade_date TEXT NOT NULL,
                        open REAL NOT NULL,
                        high REAL NOT NULL,
                        low REAL NOT NULL,
                        close REAL NOT NULL,
                        volume INTEGER NOT NULL,
                        PRIMARY KEY (symbol, trade_date)
                    )
                """)
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_ohlcv_sym_date ON asset_ohlcv_daily (symbol, trade_date)")

                # 1b. Historical Daily Candles Provenance Sidecar (F_13A Additive)
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS asset_ohlcv_provenance (
                        symbol TEXT NOT NULL,
                        trade_date TEXT NOT NULL,
                        provider TEXT NOT NULL,
                        ingestion_source TEXT NOT NULL,
                        observed_at TEXT,
                        observed_date TEXT,
                        observation_precision TEXT NOT NULL,
                        observation_source TEXT NOT NULL,
                        ingested_at TEXT,
                        adjustment_state TEXT NOT NULL,
                        structural_quality TEXT NOT NULL,
                        fallback_status INTEGER NOT NULL DEFAULT 0,
                        PRIMARY KEY (symbol, trade_date)
                    )
                """)
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_provenance_sym_date ON asset_ohlcv_provenance (symbol, trade_date)")

                # 2. Asset Factor & Fundamentals Snapshot (Versioned Point-in-Time Schema)
                cursor.execute("PRAGMA table_info(asset_factor_snapshots)")
                existing_cols = {row["name"] for row in cursor.fetchall()}
                if not existing_cols:
                    cursor.execute("""
                        CREATE TABLE IF NOT EXISTS asset_factor_snapshots (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            symbol TEXT NOT NULL,
                            as_of_date TEXT,
                            period_end TEXT,
                            filing_date TEXT,
                            acceptance_datetime TEXT,
                            available_from TEXT,
                            fetched_at TEXT,
                            point_in_time_status TEXT DEFAULT 'CURRENT_ONLY',
                            source TEXT DEFAULT 'unknown',
                            accession_number TEXT,
                            current_price REAL,
                            price_change_24h REAL,
                            growth_score INTEGER,
                            quality_score INTEGER,
                            valuation_score INTEGER,
                            momentum_score INTEGER,
                            tail_risk_score INTEGER,
                            composite_score INTEGER,
                            piotroski_f INTEGER,
                            verdict TEXT,
                            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                        )
                    """)
                    cursor.execute("CREATE INDEX IF NOT EXISTS idx_factor_sym_avail ON asset_factor_snapshots (symbol, available_from)")
                    cursor.execute("CREATE INDEX IF NOT EXISTS idx_factor_sym_asof ON asset_factor_snapshots (symbol, as_of_date)")
                    cursor.execute("CREATE INDEX IF NOT EXISTS idx_factor_sym_id ON asset_factor_snapshots (symbol, id DESC)")
                elif "available_from" not in existing_cols:
                    logger.info("Migrating legacy asset_factor_snapshots table to versioned point-in-time schema...")
                    cursor.execute("ALTER TABLE asset_factor_snapshots RENAME TO asset_factor_snapshots_legacy")
                    cursor.execute("""
                        CREATE TABLE asset_factor_snapshots (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            symbol TEXT NOT NULL,
                            as_of_date TEXT,
                            period_end TEXT,
                            filing_date TEXT,
                            acceptance_datetime TEXT,
                            available_from TEXT,
                            fetched_at TEXT,
                            point_in_time_status TEXT DEFAULT 'CURRENT_ONLY',
                            source TEXT DEFAULT 'unknown',
                            accession_number TEXT,
                            current_price REAL,
                            price_change_24h REAL,
                            growth_score INTEGER,
                            quality_score INTEGER,
                            valuation_score INTEGER,
                            momentum_score INTEGER,
                            tail_risk_score INTEGER,
                            composite_score INTEGER,
                            piotroski_f INTEGER,
                            verdict TEXT,
                            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                        )
                    """)
                    updated_at_expr = "updated_at" if "updated_at" in existing_cols else "CURRENT_TIMESTAMP"
                    cursor.execute(f"""
                        INSERT INTO asset_factor_snapshots (
                            symbol, current_price, price_change_24h, growth_score, quality_score,
                            valuation_score, momentum_score, tail_risk_score, composite_score,
                            piotroski_f, verdict, as_of_date, available_from, fetched_at,
                            point_in_time_status, source, created_at
                        )
                        SELECT
                            symbol, current_price, price_change_24h, growth_score, quality_score,
                            valuation_score, momentum_score, tail_risk_score, composite_score,
                            piotroski_f, verdict,
                            COALESCE(strftime('%Y-%m-%d', {updated_at_expr}), ''),
                            NULL,
                            {updated_at_expr},
                            'CURRENT_ONLY',
                            'legacy_migration',
                            {updated_at_expr}
                        FROM asset_factor_snapshots_legacy
                    """)
                    cursor.execute("DROP TABLE asset_factor_snapshots_legacy")
                    cursor.execute("CREATE INDEX IF NOT EXISTS idx_factor_sym_avail ON asset_factor_snapshots (symbol, available_from)")
                    cursor.execute("CREATE INDEX IF NOT EXISTS idx_factor_sym_asof ON asset_factor_snapshots (symbol, as_of_date)")
                    cursor.execute("CREATE INDEX IF NOT EXISTS idx_factor_sym_id ON asset_factor_snapshots (symbol, id DESC)")
                    logger.info("Migration of asset_factor_snapshots to versioned PIT store complete.")
                else:
                    if "accession_number" not in existing_cols:
                        cursor.execute("ALTER TABLE asset_factor_snapshots ADD COLUMN accession_number TEXT")
                    cursor.execute("CREATE INDEX IF NOT EXISTS idx_factor_sym_avail ON asset_factor_snapshots (symbol, available_from)")
                    cursor.execute("CREATE INDEX IF NOT EXISTS idx_factor_sym_asof ON asset_factor_snapshots (symbol, as_of_date)")
                    cursor.execute("CREATE INDEX IF NOT EXISTS idx_factor_sym_id ON asset_factor_snapshots (symbol, id DESC)")

                # 3. Verified Company Catalysts
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS asset_catalyst_registry (
                        symbol TEXT PRIMARY KEY,
                        company_name TEXT NOT NULL,
                        sector TEXT NOT NULL,
                        primary_drug_trial TEXT NOT NULL,
                        trial_phase TEXT NOT NULL,
                        trial_readout_timeline TEXT NOT NULL,
                        efficacy_summary TEXT NOT NULL,
                        competitive_edge TEXT NOT NULL,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)

                # 4. Insider & Congressional Disclosures
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS insider_disclosures (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        symbol TEXT NOT NULL,
                        politician TEXT NOT NULL,
                        chamber TEXT NOT NULL,
                        transaction_type TEXT NOT NULL,
                        amount_range TEXT NOT NULL,
                        filing_date TEXT NOT NULL,
                        transaction_date TEXT NOT NULL,
                        performance_since_pct REAL DEFAULT 0.0,
                        sentiment TEXT DEFAULT 'Bullish'
                    )
                """)
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_insider_sym ON insider_disclosures (symbol)")
        finally:
            conn.close()

    @staticmethod
    def _parse_valid_ohlcv_row(
        open_val: Any,
        high_val: Any,
        low_val: Any,
        close_val: Any,
        volume_val: Any = 0,
    ) -> Optional[Tuple[float, float, float, float, int]]:
        """Validate OHLC prices are finite positive numbers and coerce volume safely."""
        parsed: List[float] = []
        for val in (open_val, high_val, low_val, close_val):
            if val is None or isinstance(val, bool):
                return None
            try:
                num = float(val)
            except (ValueError, TypeError):
                return None
            if not math.isfinite(num) or num <= 0.0:
                return None
            parsed.append(round(num, 2))

        vol = 0
        if volume_val is not None and not isinstance(volume_val, bool):
            try:
                vol_num = float(volume_val)
                if math.isfinite(vol_num) and vol_num >= 0.0:
                    vol = int(vol_num)
            except (ValueError, TypeError):
                vol = 0

        return parsed[0], parsed[1], parsed[2], parsed[3], vol

    @retry_sqlite()
    def save_daily_candles(self, symbol: str, data: Any):
        """Save OHLCV candles (pandas DataFrame or list of dicts) to database."""
        if data is None:
            return
        upper = symbol.upper().strip()
        rows_to_save: List[Tuple[str, float, float, float, float, int]] = []
        if pd is not None and isinstance(data, pd.DataFrame):
            if data.empty:
                return
            for idx, row in data.iterrows():
                date_str = idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx).split("T")[0]
                ohlcv = self._parse_valid_ohlcv_row(
                    row["Open"],
                    row["High"],
                    row["Low"],
                    row["Close"],
                    row.get("Volume", 0),
                )
                if ohlcv is None:
                    logger.warning(f"Skipping invalid OHLCV candle for {upper} on {date_str}")
                    continue
                rows_to_save.append((date_str, *ohlcv))
        elif isinstance(data, list):
            for item in data:
                date_str = str(item.get("time") or item.get("trade_date") or item.get("date")).split("T")[0]
                ohlcv = self._parse_valid_ohlcv_row(
                    item.get("open", item.get("Open")),
                    item.get("high", item.get("High")),
                    item.get("low", item.get("Low")),
                    item.get("close", item.get("Close")),
                    item.get("volume", item.get("Volume", 0)),
                )
                if ohlcv is None:
                    logger.warning(f"Skipping invalid OHLCV candle for {upper} on {date_str}")
                    continue
                rows_to_save.append((date_str, *ohlcv))
        if not rows_to_save:
            return

        conn = self._get_connection()
        try:
            with conn:
                cursor = conn.cursor()
                for date_str, o_val, h_val, l_val, c_val, vol in rows_to_save:
                    cursor.execute("""
                        INSERT OR REPLACE INTO asset_ohlcv_daily (symbol, trade_date, open, high, low, close, volume)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (upper, date_str, o_val, h_val, l_val, c_val, vol))
                    # Prevent contradictory candle provenance after legacy replacement (PREFLIGHT-001 Target 5)
                    cursor.execute("""
                        DELETE FROM asset_ohlcv_provenance WHERE symbol = ? AND trade_date = ?
                    """, (upper, date_str))
        finally:
            conn.close()

    @retry_sqlite()
    def get_daily_candles(self, symbol: str, limit: int = 252) -> List[Dict[str, Any]]:
        """Retrieve stored historical daily candles for a symbol, sorted chronologically."""
        upper = symbol.upper().strip()
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT trade_date AS time, open, high, low, close, volume
                FROM asset_ohlcv_daily
                WHERE symbol = ?
                ORDER BY trade_date DESC
                LIMIT ?
            """, (upper, limit))
            rows = cursor.fetchall()
            if not rows:
                return []
            candles = [dict(row) for row in reversed(rows)]
            return candles
        finally:
            conn.close()

    @retry_sqlite()
    def save_daily_candles_with_evidence(
        self,
        symbol: str,
        data: Any,
        provenance: Union[MarketProvenance, MarketEvidence],
        replace_existing_scope: bool = False,
        scope_start_date: Optional[str] = None,
        scope_end_date: Optional[str] = None,
    ) -> None:
        """Atomically save OHLCV candles AND sidecar provenance to database.

        Both writes occur within a single SQLite transaction. If either fails,
        the entire operation is rolled back. If replace_existing_scope is True:
        - Both scope_start_date and scope_end_date must be provided, valid ISO dates,
          and ordered (start <= end).
        - Only existing candles and provenance records within [scope_start_date, scope_end_date]
          are removed within the transaction, preserving rows outside the reviewed scope.
        - Missing bounds, invalid date strings, or reversed intervals fail closed with
          ValueError prior to any database mutation. Unbounded whole-history replacement
          is strictly prohibited.
        """
        if data is None:
            return

        if replace_existing_scope:
            if not scope_start_date or not scope_end_date:
                raise ValueError(
                    "INVALID_REPLACEMENT_SCOPE_BOUNDS: Both scope_start_date and scope_end_date are required "
                    "when replace_existing_scope=True. Unbounded whole-history replacement is strictly prohibited."
                )
            try:
                d_scope_start = date.fromisoformat(str(scope_start_date)[:10])
                d_scope_end = date.fromisoformat(str(scope_end_date)[:10])
            except Exception as e:
                raise ValueError(f"INVALID_REPLACEMENT_SCOPE_BOUNDS: Could not parse replacement scope dates: {e}")
            if d_scope_start > d_scope_end:
                raise ValueError(
                    f"INVALID_REPLACEMENT_SCOPE_BOUNDS: Reversed replacement scope: "
                    f"start '{scope_start_date}' cannot be after end '{scope_end_date}'."
                )
        prov = provenance.provenance if isinstance(provenance, MarketEvidence) else provenance
        if not isinstance(prov, MarketProvenance):
            prov = MarketProvenance.from_dict(prov)

        upper = symbol.upper().strip()
        candle_rows = []
        provenance_rows = []

        if pd is not None and isinstance(data, pd.DataFrame):
            if data.empty:
                return
            for idx, row in data.iterrows():
                date_str = idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx).split("T")[0]
                candle_rows.append((
                    upper,
                    date_str,
                    round(float(row["Open"]), 2),
                    round(float(row["High"]), 2),
                    round(float(row["Low"]), 2),
                    round(float(row["Close"]), 2),
                    int(row.get("Volume", 0)),
                ))
                provenance_rows.append((
                    upper,
                    date_str,
                    prov.provider,
                    prov.ingestion_source,
                    prov.observed_at,
                    date_str,
                    prov.observation_precision,
                    prov.observation_source,
                    prov.ingested_at,
                    prov.adjustment_state,
                    prov.structural_quality,
                    1 if prov.fallback_status else 0,
                ))
        elif isinstance(data, list):
            if not data:
                return
            for item in data:
                date_str = str(item.get("time") or item.get("trade_date") or item.get("date")).split("T")[0]
                candle_rows.append((
                    upper,
                    date_str,
                    round(float(item.get("open", item.get("Open", 0.0))), 2),
                    round(float(item.get("high", item.get("High", 0.0))), 2),
                    round(float(item.get("low", item.get("Low", 0.0))), 2),
                    round(float(item.get("close", item.get("Close", 0.0))), 2),
                    int(item.get("volume", item.get("Volume", 0))),
                ))
                provenance_rows.append((
                    upper,
                    date_str,
                    prov.provider,
                    prov.ingestion_source,
                    prov.observed_at,
                    date_str,
                    prov.observation_precision,
                    prov.observation_source,
                    prov.ingested_at,
                    prov.adjustment_state,
                    prov.structural_quality,
                    1 if prov.fallback_status else 0,
                ))

        conn = self._get_connection()
        try:
            with conn:
                cursor = conn.cursor()
                if replace_existing_scope:
                    cursor.execute(
                        "DELETE FROM asset_ohlcv_daily WHERE symbol = ? AND trade_date >= ? AND trade_date <= ?",
                        (upper, str(scope_start_date), str(scope_end_date)),
                    )
                    cursor.execute(
                        "DELETE FROM asset_ohlcv_provenance WHERE symbol = ? AND trade_date >= ? AND trade_date <= ?",
                        (upper, str(scope_start_date), str(scope_end_date)),
                    )
                cursor.executemany("""
                    INSERT OR REPLACE INTO asset_ohlcv_daily (symbol, trade_date, open, high, low, close, volume)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, candle_rows)
                cursor.executemany("""
                    INSERT OR REPLACE INTO asset_ohlcv_provenance (
                        symbol, trade_date, provider, ingestion_source, observed_at, observed_date,
                        observation_precision, observation_source, ingested_at, adjustment_state,
                        structural_quality, fallback_status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, provenance_rows)
        finally:
            conn.close()

    @retry_sqlite()
    def get_daily_candles_with_evidence(self, symbol: str, limit: int = 252) -> Tuple[List[Dict[str, Any]], MarketEvidence]:
        """Retrieve stored historical daily candles along with their factual provenance envelope."""
        upper = symbol.upper().strip()
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT
                    c.trade_date AS time, c.open, c.high, c.low, c.close, c.volume,
                    p.provider, p.ingestion_source, p.observed_at, p.observed_date,
                    p.observation_precision, p.observation_source, p.ingested_at,
                    p.adjustment_state, p.structural_quality, p.fallback_status
                FROM asset_ohlcv_daily c
                LEFT JOIN asset_ohlcv_provenance p
                    ON c.symbol = p.symbol AND c.trade_date = p.trade_date
                WHERE c.symbol = ?
                ORDER BY c.trade_date DESC
                LIMIT ?
            """, (upper, limit))
            rows = cursor.fetchall()
            if not rows:
                empty_prov = create_legacy_provenance(trade_date=None)
                return [], create_cached_evidence(empty_prov, cache_origin=CacheOrigin.SQLITE_MARKET_STORE, candle_count=0)

            candles = [
                {
                    "time": r["time"],
                    "open": r["open"],
                    "high": r["high"],
                    "low": r["low"],
                    "close": r["close"],
                    "volume": r["volume"],
                }
                for r in reversed(rows)
            ]

            latest_row = rows[0]  # Most recent by trade_date DESC
            if latest_row["provider"] is None:
                # Legacy unmigrated row: derive factual legacy provenance
                prov = create_legacy_provenance(
                    trade_date=str(latest_row["time"])[:10],
                    structural_quality=assess_structural_quality(candles),
                )
            else:
                prov = MarketProvenance(
                    provider=latest_row["provider"],
                    ingestion_source=latest_row["ingestion_source"],
                    observed_at=latest_row["observed_at"],
                    observed_date=latest_row["observed_date"],
                    observation_precision=latest_row["observation_precision"],
                    observation_source=latest_row["observation_source"],
                    ingested_at=latest_row["ingested_at"],
                    adjustment_state=latest_row["adjustment_state"],
                    structural_quality=latest_row["structural_quality"] or assess_structural_quality(candles),
                    fallback_status=bool(latest_row["fallback_status"]),
                )

            evidence = create_cached_evidence(
                provenance=prov,
                cache_origin=CacheOrigin.SQLITE_MARKET_STORE,
                candle_count=len(candles),
            )
            return candles, evidence
        finally:
            conn.close()

    @retry_sqlite()
    def get_candles_with_freshness(self, symbol: str, limit: int = 252) -> Dict[str, Any]:
        """Retrieve stored daily candles along with calculated freshness metadata."""
        candles = self.get_daily_candles(symbol, limit=limit)
        if not candles:
            return {
                "candles": [],
                "freshness_status": "UNAVAILABLE",
                "last_trade_date": None,
                "staleness_days": None,
                "candle_count": 0,
            }
        last_date_str = str(candles[-1]["time"])[:10]
        staleness_days = 0
        try:
            last_date = datetime.strptime(last_date_str, "%Y-%m-%d").date()
            today = datetime.utcnow().date()
            staleness_days = max(0, (today - last_date).days)
        except Exception:
            staleness_days = 0

        # Account for weekend gap (up to 4 calendar days is still considered recent)
        if staleness_days <= 1:
            freshness = "LIVE"
        elif staleness_days <= 4:
            freshness = "RECENT"
        else:
            freshness = "STALE_HISTORICAL"

        return {
            "candles": candles,
            "freshness_status": freshness,
            "last_trade_date": last_date_str,
            "staleness_days": staleness_days,
            "candle_count": len(candles),
        }

    @retry_sqlite()
    def get_latest_price(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get the latest stored close price and 24h change for an asset."""
        upper = symbol.upper().strip()
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT trade_date, close
                FROM asset_ohlcv_daily
                WHERE symbol = ?
                ORDER BY trade_date DESC
                LIMIT 2
            """, (upper,))
            rows = cursor.fetchall()
            if not rows:
                return None
            current = float(rows[0]["close"])
            prev = float(rows[1]["close"]) if len(rows) > 1 else current
            change_pct = round(((current - prev) / prev) * 100, 2)

            last_date_str = str(rows[0]["trade_date"])[:10]
            staleness_days = 0
            try:
                last_date = datetime.strptime(last_date_str, "%Y-%m-%d").date()
                today = datetime.utcnow().date()
                staleness_days = max(0, (today - last_date).days)
            except Exception:
                staleness_days = 0

            freshness = "LIVE" if staleness_days <= 1 else ("RECENT" if staleness_days <= 4 else "STALE_HISTORICAL")

            return {
                "symbol": upper,
                "date": rows[0]["trade_date"],
                "currentPrice": current,
                "priceChangePct24h": change_pct,
                "freshnessStatus": freshness,
                "stalenessDays": staleness_days,
            }
        finally:
            conn.close()

    @retry_sqlite()
    def save_factor_snapshot(self, symbol: str, snapshot: Dict[str, Any]):
        """Save factor score and fundamental snapshot to database with versioned PIT provenance.

        Does not overwrite prior historical records, enabling true Point-in-Time temporal queries.
        """
        upper = symbol.upper().strip()
        conn = self._get_connection()
        try:
            with conn:
                cursor = conn.cursor()
                as_of = snapshot.get("as_of_date") or snapshot.get("asOf") or snapshot.get("asOfDate")
                period_end = snapshot.get("period_end") or snapshot.get("periodEnd")
                filing_date = snapshot.get("filing_date") or snapshot.get("filingDate")
                acceptance_dt = snapshot.get("acceptance_datetime") or snapshot.get("acceptanceDatetime")
                available_from = snapshot.get("available_from") or snapshot.get("availableFrom")
                # Canonical Rule: If official SEC acceptance datetime is present, availableFrom = acceptanceDatetime
                if not available_from and acceptance_dt:
                    available_from = acceptance_dt

                fetched_at = snapshot.get("fetched_at") or snapshot.get("fetchedAt")
                if not fetched_at:
                    fetched_at = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

                pit_status = snapshot.get("point_in_time_status") or snapshot.get("pointInTimeStatus")
                if not pit_status:
                    pit_status = "POINT_IN_TIME" if available_from else "CURRENT_ONLY"
                elif hasattr(pit_status, "value"):
                    pit_status = pit_status.value

                source = snapshot.get("source") or ("SEC_EDGAR" if acceptance_dt else "LIVE_RUNTIME")
                accession_number = snapshot.get("accession_number") or snapshot.get("accessionNumber")

                # Robust extraction supporting both camelCase and snake_case factor score keys
                growth = snapshot.get("growthScore") if snapshot.get("growthScore") is not None else snapshot.get("growth_score")
                quality = snapshot.get("qualityScore") if snapshot.get("qualityScore") is not None else snapshot.get("quality_score")
                valuation = snapshot.get("valuationScore") if snapshot.get("valuationScore") is not None else snapshot.get("valuation_score")
                momentum = snapshot.get("momentumScore") if snapshot.get("momentumScore") is not None else snapshot.get("momentum_score")
                tail_risk = snapshot.get("tailRiskScore") if snapshot.get("tailRiskScore") is not None else snapshot.get("tail_risk_score")
                composite = snapshot.get("compositeFactorScore") if snapshot.get("compositeFactorScore") is not None else snapshot.get("composite_score")
                piotroski = snapshot.get("piotroskiFScore") if snapshot.get("piotroskiFScore") is not None else snapshot.get("piotroski_f")

                cursor.execute("""
                    INSERT INTO asset_factor_snapshots (
                        symbol, as_of_date, period_end, filing_date, acceptance_datetime,
                        available_from, fetched_at, point_in_time_status, source,
                        accession_number, current_price, price_change_24h, growth_score, quality_score,
                        valuation_score, momentum_score, tail_risk_score, composite_score,
                        piotroski_f, verdict
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    upper,
                    as_of,
                    period_end,
                    filing_date,
                    acceptance_dt,
                    available_from,
                    fetched_at,
                    str(pit_status),
                    source,
                    accession_number,
                    float(snapshot["currentPrice"]) if snapshot.get("currentPrice") is not None else (float(snapshot["current_price"]) if snapshot.get("current_price") is not None else None),
                    float(snapshot["priceChangePct24h"]) if snapshot.get("priceChangePct24h") is not None else (float(snapshot["price_change_24h"]) if snapshot.get("price_change_24h") is not None else None),
                    int(growth) if growth is not None else None,
                    int(quality) if quality is not None else None,
                    int(valuation) if valuation is not None else None,
                    int(momentum) if momentum is not None else None,
                    int(tail_risk) if tail_risk is not None else None,
                    int(composite) if composite is not None else None,
                    int(piotroski) if piotroski is not None else None,
                    str(snapshot["verdict"]) if snapshot.get("verdict") is not None else None,
                ))
        finally:
            conn.close()

    @retry_sqlite()
    def get_factor_snapshot(
        self, symbol: str, evaluation_timestamp: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Retrieve stored factor snapshot from database.

        If evaluation_timestamp is None (live/current evaluation):
            Returns the latest stored snapshot for the symbol.
        If evaluation_timestamp is provided (historical replay / backtest cutoff T):
            Returns the latest snapshot strictly satisfying:
                is_pit_eligible(available_from, evaluation_timestamp) is True
            with point_in_time_status == 'POINT_IN_TIME'.
            Never returns a record where available_from > evaluation_timestamp in true UTC instant.
            Returns None if no eligible point-in-time record exists.
        """
        upper = symbol.upper().strip()
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            if evaluation_timestamp is None:
                # Anti-masking: prefer latest filing-backed POINT_IN_TIME snapshot over LIVE_RUNTIME rows
                cursor.execute("""
                    SELECT * FROM asset_factor_snapshots
                    WHERE symbol = ?
                      AND point_in_time_status = 'POINT_IN_TIME'
                      AND LOWER(COALESCE(source, '')) IN (
                          'sec_edgar', 'sec_10k', 'sec_10q', 'sec_form4', 'sec_13f',
                          'financial_modeling_prep', 'fmp', 'alphavantage', 'bloomberg', 'factset'
                      )
                      AND (filing_date IS NOT NULL OR as_of_date IS NOT NULL OR available_from IS NOT NULL)
                    ORDER BY id DESC
                    LIMIT 1
                """, (upper,))
                row = cursor.fetchone()
                if not row:
                    cursor.execute("""
                        SELECT * FROM asset_factor_snapshots
                        WHERE symbol = ?
                        ORDER BY id DESC
                        LIMIT 1
                    """, (upper,))
                    row = cursor.fetchone()
                if not row:
                    return None
                return dict(row)

            # Historical evaluation at cutoff T: fail closed if evaluation_timestamp cannot be parsed
            eval_instant = parse_utc_instant(evaluation_timestamp)
            if eval_instant is None:
                return None

            cursor.execute("""
                SELECT * FROM asset_factor_snapshots
                WHERE symbol = ?
                  AND point_in_time_status = 'POINT_IN_TIME'
                  AND available_from IS NOT NULL
                ORDER BY id DESC
            """, (upper,))
            rows = cursor.fetchall()
            eligible = []
            for r in rows:
                d = dict(r)
                avail = d.get("available_from")
                if is_pit_eligible(avail, evaluation_timestamp):
                    instant = parse_utc_instant(avail)
                    if instant is not None:
                        eligible.append((instant, d.get("id", 0), d))
            if not eligible:
                return None
            # Sort by normalized UTC instant descending, tie-breaking by id descending
            eligible.sort(key=lambda item: (item[0], item[1]), reverse=True)
            return eligible[0][2]
        finally:
            conn.close()

    @retry_sqlite()
    def get_factor_history(self, symbol: str) -> List[Dict[str, Any]]:
        """Retrieve all historical factor snapshots for a symbol, ordered chronologically."""
        upper = symbol.upper().strip()
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM asset_factor_snapshots
                WHERE symbol = ?
                ORDER BY id ASC
            """, (upper,))
            rows = [dict(row) for row in cursor.fetchall()]
            def _sort_key(r: Dict[str, Any]) -> Tuple[datetime, int]:
                instant = parse_utc_instant(r.get("available_from"))
                ts = instant if instant is not None else datetime.min.replace(tzinfo=timezone.utc)
                return (ts, r.get("id", 0))
            rows.sort(key=_sort_key)
            return rows
        finally:
            conn.close()

    @retry_sqlite()
    def save_catalyst(self, symbol: str, catalyst: Dict[str, Any]):
        """Save verified business catalyst for an asset."""
        upper = symbol.upper().strip()
        conn = self._get_connection()
        try:
            with conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT OR REPLACE INTO asset_catalyst_registry (
                        symbol, company_name, sector, primary_drug_trial, trial_phase,
                        trial_readout_timeline, efficacy_summary, competitive_edge
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    upper,
                    catalyst.get("company_name", f"{upper} Corporation"),
                    catalyst.get("sector", "Multi-Asset Technology / Growth"),
                    catalyst.get("primary_drug_trial", "Next-Gen Product Cycle & AI Architecture"),
                    catalyst.get("trial_phase", "Production & Enterprise Scaling"),
                    catalyst.get("trial_readout_timeline", "Quarterly Earnings & Developer Conferences"),
                    catalyst.get("efficacy_summary", "Strong operational leverage and continuous cash conversion."),
                    catalyst.get("competitive_edge", "Ecosystem network effects and high switching costs."),
                ))
        finally:
            conn.close()

    @retry_sqlite()
    def get_catalyst(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Retrieve verified business catalyst for an asset."""
        upper = symbol.upper().strip()
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM asset_catalyst_registry WHERE symbol = ?", (upper,))
            row = cursor.fetchone()
            if not row:
                return None
            return dict(row)
        finally:
            conn.close()

    @retry_sqlite()
    def purge_stale_data(self, max_factor_age_hours: int = 24) -> int:
        """Purge records older than specified TTL from local store to prevent stale data retention."""
        conn = self._get_connection()
        try:
            with conn:
                cursor = conn.cursor()
                cursor.execute("""
                    DELETE FROM asset_factor_snapshots
                    WHERE updated_at < datetime('now', ?)
                """, (f"-{max_factor_age_hours} hours",))
                purged_count = cursor.rowcount
                logger.info(f"Purged {purged_count} stale factor snapshots older than {max_factor_age_hours}h.")
                return purged_count
        finally:
            conn.close()


# Backward compatibility alias
MarketDatabase = MarketDatabaseEngine


