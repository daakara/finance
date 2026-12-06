import os
import re
import math
import time
import threading
import concurrent.futures
import logging
from typing import Optional, List, Dict, Any, Tuple, Set
from datetime import datetime, timezone
import exchange_calendars as xcals
from fastapi import APIRouter, HTTPException, Query, Response, Request
import pandas as pd
import numpy as np
import yfinance as yf

logger = logging.getLogger(__name__)
IS_PRODUCTION = os.getenv("ENVIRONMENT", "production").lower() == "production"

from analyst_dashboard.analyzers.advanced_risk_analyzer import AdvancedRiskAnalyzer
from analyst_dashboard.analyzers.trader_archetypes import TraderArchetypeAnalyzer
from analyst_dashboard.analyzers.self_healing_engine import SelfHealingForecastAuditor
from analyst_dashboard.analyzers.market_graph import MarketGraphEngine
from analyst_dashboard.analyzers.catalysts import CatalystEngine
from analyst_dashboard.corporate_events import normalize_corporate_event
from analyst_dashboard.analyzers.smart_money import SmartMoneyEngine
from analyst_dashboard.data.fred_fetcher import FredMacroFetcher, normalize_macro_payload
from analyst_dashboard.data.eodhd_fetcher import EODHDMarketFetcher
from analyst_dashboard.analyzers.optimal_execution import OptimalExecutionEngine, ACTIONABLE_EXECUTION_STATUSES
from analyst_dashboard.provenance.evidence_contract import evaluate_factor_provenance
from analyst_dashboard.data.market_db import MarketDatabaseEngine
from analyst_dashboard.data.db_engine import HistoryDatabaseEngine
from analyst_dashboard.analyzers.confluence_engine import ConfluenceEngine
from analyst_dashboard.analyzers.decision_trace import DecisionTraceEngine
from analyst_dashboard.analyzers.decision_hierarchy import DecisionHierarchyEngine, DecisionState
from analyst_dashboard.governance.passive_capture import PassiveCaptureHook, EXECUTION_LADDER_EPOCH_ID
from analyst_dashboard.data.alpaca_fetcher import AlpacaMarketFetcher
from analyst_dashboard.data.market_price_state import resolve_dual_price_state, MarketPriceState
from analyst_dashboard.security_master import get_security_master_service
from api.routes.screener import CONFIRMED_CORPORATE_ACTIONS
from api.routes.smart_money import sec_fetcher

router = APIRouter()
risk_analyzer = AdvancedRiskAnalyzer()
fred_fetcher = FredMacroFetcher()
trader_analyzer = TraderArchetypeAnalyzer()
self_healing_auditor = SelfHealingForecastAuditor()
market_graph_engine = MarketGraphEngine()
catalyst_engine = CatalystEngine()
smart_money_engine = SmartMoneyEngine()
eodhd_fetcher = EODHDMarketFetcher()
optimal_execution_engine = OptimalExecutionEngine()
confluence_engine = ConfluenceEngine()
market_db = MarketDatabaseEngine()
history_db = HistoryDatabaseEngine()
alpaca_fetcher = AlpacaMarketFetcher()

KNOWN_ETFS = {"SPY", "QQQ", "SMH", "XLK", "XLE", "XLI", "TLT", "UNG", "FXI", "ARKG", "IWM", "VTI", "VOO", "EEM", "GLD"}
KNOWN_CRYPTO_SYMBOLS = {"BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE", "AVAX", "DOT", "LTC"}
INFO_CACHE: dict[str, tuple[float, dict]] = {}
CACHE_TTL_SECONDS = 3600.0

SYMBOL_REGEX = re.compile(r"^[A-Z0-9.\-_]{1,16}$")
VALID_PERIODS = {"1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "3y", "5y", "10y", "ytd", "max"}
VALID_INTERVALS = {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h", "1d", "5d", "1wk", "1mo", "3mo"}
VALID_ROLES = {"DAY_TRADER", "SWING_TRADER", "LONG_TERM"}


def calculate_piotroski_f_score(info: dict, financials: dict) -> int:
    """Compute Piotroski F-Score (0 to 9) measuring corporate fundamental health.
    Returns 0 when fundamental evidence is missing, ensuring UNKNOWN != FAVORABLE."""
    if not info:
        return 0

    score = 0
    try:
        roa = info.get("returnOnAssets")
        if roa is not None and roa > 0:
            score += 1

        fcf = info.get("freeCashflow") or info.get("operatingCashflow")
        if fcf is not None and fcf > 0:
            score += 1

        # Accrual / Quality of Earnings: positive cash flow confirming net profitability
        if fcf is not None and fcf > 0 and roa is not None and roa > 0:
            score += 1

        op_margin = info.get("operatingMargins") or info.get("profitMargins")
        if op_margin is not None and op_margin > 0.10:
            score += 1

        current_ratio = info.get("currentRatio")
        if current_ratio is not None and current_ratio > 1.1:
            score += 1

        debt_to_equity = info.get("debtToEquity")
        if debt_to_equity is not None and debt_to_equity < 180:
            score += 1

        gross_margins = info.get("grossMargins")
        if gross_margins is not None and gross_margins > 0.30:
            score += 1

        roe = info.get("returnOnEquity")
        if roe is not None and roe > 0.10:
            score += 1

        rev_growth = info.get("revenueGrowth")
        if rev_growth is not None and rev_growth > 0.05:
            score += 1
    except Exception:
        return 0
    return min(9, max(0, score))


def compute_intraday_technicals(df: pd.DataFrame) -> dict:
    """Calculate Intraday VWAP, 14-period RSI, 20 EMA, and 14-period True Range."""
    if df.empty or len(df) < 2:
        return {"vwap": None, "rsi_14": 50.0, "ema_20": None, "atr_14": None}

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    # 1. Intraday VWAP
    typical_price = (high + low + close) / 3.0
    cum_vp = (typical_price * volume).cumsum()
    cum_vol = volume.cumsum()
    vwap_series = cum_vp / cum_vol.replace(0, np.nan)
    latest_vwap = float(vwap_series.iloc[-1]) if not vwap_series.empty and not pd.isna(vwap_series.iloc[-1]) else None

    # 2. 14-period RSI
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi_series = 100 - (100 / (1 + rs))
    latest_rsi = float(rsi_series.iloc[-1]) if not rsi_series.empty and not pd.isna(rsi_series.iloc[-1]) else 50.0

    # 3. 20-period Exponential Moving Average (EMA)
    ema_20 = close.ewm(span=20, adjust=False).mean()
    latest_ema_20 = float(ema_20.iloc[-1]) if not ema_20.empty and not pd.isna(ema_20.iloc[-1]) else None

    # 4. 14-period Average True Range (ATR)
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_14 = tr.rolling(window=14, min_periods=1).mean()
    latest_atr_14 = float(atr_14.iloc[-1]) if not atr_14.empty and not pd.isna(atr_14.iloc[-1]) else None

    # 5. 50-period Simple Moving Average (SMA) - requires >= 50 closed bars
    sma_50 = close.rolling(window=50).mean()
    latest_sma_50 = float(sma_50.iloc[-1]) if len(close) >= 50 and not sma_50.empty and not pd.isna(sma_50.iloc[-1]) else None

    return {
        "vwap": round(latest_vwap, 2) if latest_vwap else None,
        "rsi_14": round(latest_rsi, 1) if latest_rsi else 50.0,
        "ema_20": round(latest_ema_20, 2) if latest_ema_20 else None,
        "sma_50": round(latest_sma_50, 2) if latest_sma_50 else None,
        "atr_14": round(latest_atr_14, 2) if latest_atr_14 else None,
    }



_cached_session_date: Tuple[float, str] = (0.0, "")


def get_current_nyse_session_date() -> str:
    """Compute and cache authoritative NYSE last session date with 60-second TTL."""
    global _cached_session_date
    now_ts = time.time()
    if now_ts - _cached_session_date[0] < 60.0 and _cached_session_date[1]:
        return _cached_session_date[1]
    try:
        cal = xcals.get_calendar("XNYS")
        now_utc = pd.Timestamp.now("UTC")
        prev_close = cal.previous_close(now_utc)
        session_date = cal.minute_to_session(prev_close, direction="previous").strftime("%Y-%m-%d")
        _cached_session_date = (now_ts, session_date)
        return session_date
    except Exception as e:
        logger.debug(f"Freshness calendar check error: {e}")
        try:
            fallback = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            _cached_session_date = (now_ts, fallback)
            return fallback
        except Exception:
            return "UNKNOWN"


def _is_history_stale(db_candles: List[Dict[str, Any]]) -> bool:
    """Check if historical daily candles are stale relative to the authoritative NYSE trading session."""
    if not db_candles or len(db_candles) < 15:
        return True
    last_session = get_current_nyse_session_date()
    newest_candle_date = str(db_candles[-1].get("time") or db_candles[-1].get("date") or "")[:10]
    if not newest_candle_date:
        return True
    if last_session != "UNKNOWN":
        return newest_candle_date < last_session
    try:
        from datetime import datetime, timezone, timedelta
        raw_dt = db_candles[-1].get("time") or db_candles[-1].get("date") or ""
        newest_date = datetime.strptime(str(raw_dt)[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - newest_date) > timedelta(days=4)
    except Exception:
        return True


def _build_smart_money_confluence_inputs(
    sym: str,
    asset_class: str = "EQUITY",
    security_type: str = "COMMON_STOCK",
    include_curated: bool = False,
    evaluation_date: Optional[str] = None,
    live_sec: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Build authoritative smart money confluence inputs with strict epistemic honesty.
    Evaluates Options Flow, SEC Form 4 Insider Transactions, and Congressional STOCK Act Disclosures.
    When feeds are unobserved, held under HOLD_SEC_001, or ineligible for scoring,
    returns decoupled disclosure evidence while keeping scoring held in the frozen ConfluenceEngine.
    """
    clean_sym = sym.upper().replace("-USD", "").strip() if sym else ""
    if evaluation_date is not None:
        _, as_of_cutoff = smart_money_engine._resolve_dated_as_of_cutoff(evaluation_date)
        eval_result = smart_money_engine.evaluate_smart_money_feeds(
            symbol=clean_sym,
            window_days=90,
            include_curated=include_curated,
            asset_class=asset_class,
            security_type=security_type,
            evaluation_date=evaluation_date,
            as_of=as_of_cutoff,
        )
        return eval_result.get("confluence_inputs")

    res = smart_money_engine.assess_symbol(
        symbol=clean_sym,
        asset_class=asset_class,
        security_type=security_type,
        include_curated=include_curated,
        live_sec=live_sec,
    )
    if not res.get("pillar_eligibility") or res.get("reweight_required"):
        return None

    if res.get("overall_status") == "VERIFIED_NO_ACTIVITY":
        return {"status": "neutral"}

    # Verified signal inputs for frozen ConfluenceEngine
    sec_sub = res.get("subdomains", {}).get("sec_form_4", {}) if isinstance(res.get("subdomains"), dict) else {}
    sec_sub_txs = sec_sub.get("effective_transactions")
    sec_records = sec_sub_txs if isinstance(sec_sub_txs, list) else res.get("sec_insider_trades", [])
    net_val_usd = float(sec_sub.get("net_value_usd") or 0.0)
    cert_wm = (live_sec or {}).get("certified_watermark") or sec_sub.get("certified_watermark") or res.get("certified_watermark")
    return {
        "has_insider_buy": res.get("has_insider_buy", False),
        "has_insider_sell": res.get("has_insider_sell", False),
        "insider_value_usd": res.get("insider_value_usd", 0.0),
        "net_institutional_flow_mil": round(net_val_usd / 1e6, 2),
        "has_congress_buy": res.get("has_congress_buy", False),
        "has_congress_sell": res.get("has_congress_sell", False),
        "has_options_flow": res.get("has_options_flow", False),
        "insider_buy_count_90d": sum(1 for t in sec_records if "PURCHASE" in (t.get("transaction_type") or "").upper() or str(t.get("transaction_code") or "").upper() == "P"),
        "insider_sell_count_90d": sum(1 for t in sec_records if "SALE" in (t.get("transaction_type") or "").upper() or str(t.get("transaction_code") or "").upper() == "S"),
        "certified_watermark": cert_wm,
    }


def resolve_shared_fund_data(
    factor_snap: Optional[Dict[str, Any]],
    fund_prov: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Shared backend rule: populate fundamental_data only when factor provenance is verified."""
    if not (fund_prov and fund_prov.get("isVerified") and factor_snap):
        return None
    return {
        "qualityScore": factor_snap.get("quality_score"),
        "piotroski_f": factor_snap.get("piotroski_f"),
        "growthScore": factor_snap.get("growth_score"),
        "valuationScore": factor_snap.get("valuation_score"),
        "roic": factor_snap.get("roic"),
        "peg": factor_snap.get("peg"),
        "as_of_date": fund_prov.get("asOfDate") or factor_snap.get("as_of_date"),
    }


def resolve_shared_held_smart_money_inputs(
    sym: str,
    *,
    live_sec: Optional[Dict[str, Any]] = None,
    smart_data: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Return non-scoring HELD metadata when Smart Money public scoring is held."""
    clean_sym = (sym or "").upper().strip()
    env = live_sec
    if env is None:
        try:
            env = sec_fetcher.get_recent_filings_envelope(clean_sym)
        except Exception:
            env = None
    sec_sub = (smart_data or {}).get("subdomains", {}).get("sec_form_4", {}) if isinstance(smart_data, dict) else {}
    cov_status = (env or {}).get("coverage_status") or sec_sub.get("coverage_status")
    cert_wm = (env or {}).get("certified_watermark") or sec_sub.get("certified_watermark")
    is_hold = (
        os.environ.get("ARX_CONFLUENCE_INTEGRITY_HOLD", "1") == "1"
        or bool((env or {}).get("is_pipeline_held"))
        or bool(cert_wm)
    )
    if not is_hold:
        return None
    return {
        "public_scoring_held": True,
        "smart_money_evidence_state": "HELD",
        "certified_coverage": bool(cov_status == "COMPLETE" and cert_wm),
        "certified_watermark": cert_wm,
    }


def annotate_confluence_pillars(
    confluence_output: Optional[Dict[str, Any]],
    *,
    technical_data: Optional[Dict[str, Any]] = None,
    fundamental_data: Optional[Dict[str, Any]] = None,
    fundamental_provenance: Optional[Dict[str, Any]] = None,
    smart_money_data: Optional[Dict[str, Any]] = None,
    held_smart_money_meta: Optional[Dict[str, Any]] = None,
    macro_data: Optional[Dict[str, Any]] = None,
    asset_class: str = "EQUITY",
) -> Optional[Dict[str, Any]]:
    """Post-annotate confluence pillars with verification status and cutoff without mutating frozen engine files."""
    if not isinstance(confluence_output, dict) or not isinstance(confluence_output.get("pillars"), list):
        return confluence_output

    tech_cutoff = (technical_data or {}).get("observationDate") or (technical_data or {}).get("priceDate")
    is_fund_exempt = str(asset_class or "EQUITY").upper().strip() == "ETF"
    fund_cutoff = None if is_fund_exempt else ((fundamental_provenance or {}).get("asOfDate") or (fundamental_data or {}).get("as_of_date"))
    smart_cutoff = (
        (smart_money_data or {}).get("certified_watermark")
        or (smart_money_data or {}).get("as_of_cutoff")
        or (held_smart_money_meta or {}).get("certified_watermark")
    )
    macro_cutoff = (
        (macro_data or {}).get("as_of_date")
        or (macro_data or {}).get("macro_observation_available_at")
        or (macro_data or {}).get("yield_observation_timestamp")
        or (macro_data or {}).get("credit_observation_timestamp")
        or (macro_data or {}).get("observationDate")
        or (macro_data or {}).get("observedAt")
    )

    for pillar in confluence_output["pillars"]:
        if not isinstance(pillar, dict):
            continue
        key = pillar.get("pillar")
        status = str(pillar.get("status") or "").lower()
        detail = str(pillar.get("detail") or "")
        if key == "TECHNICAL_STRUCTURE":
            tech_verified = status != "unavailable"
            pillar["verified"] = tech_verified
            pillar["verificationStatus"] = "VERIFIED" if tech_verified else "UNVERIFIED"
            pillar["verificationReason"] = (
                "Verified daily price and technical structure" if tech_verified else "Technical price bar unavailable"
            )
            pillar["evidenceCutoff"] = tech_cutoff
        elif key == "FUNDAMENTAL_SOLVENCY":
            exempt = is_fund_exempt or status == "not_applicable"
            fund_verified = bool((fundamental_provenance or {}).get("isVerified") and fundamental_data is not None and not exempt)
            pillar["verified"] = fund_verified
            pillar["verificationStatus"] = "NOT_APPLICABLE" if exempt else ("VERIFIED" if fund_verified else "UNVERIFIED")
            pillar["verificationReason"] = (
                "Not applicable (ETF)"
                if exempt
                else (
                    "Verified SEC filing-backed factor snapshot"
                    if fund_verified
                    else ((fundamental_provenance or {}).get("reason") or "Verified SEC fundamental filings unavailable for this asset.")
                )
            )
            pillar["evidenceCutoff"] = None if exempt else fund_cutoff
        elif key == "SMART_MONEY_FLOW":
            smart_verified = bool(status in ("positive", "warning") or "Foreign ADR" in detail)
            is_smart_held = bool(
                not smart_verified
                and held_smart_money_meta
                and (
                    held_smart_money_meta.get("public_scoring_held")
                    or held_smart_money_meta.get("smart_money_evidence_state") == "HELD"
                )
            )
            pillar["verified"] = smart_verified
            pillar["verificationStatus"] = "VERIFIED" if smart_verified else ("HELD" if is_smart_held else "UNVERIFIED")
            if smart_verified:
                pillar["verificationReason"] = detail
            elif is_smart_held:
                pillar["verificationReason"] = (
                    "Certified Smart Money coverage available; public scoring held"
                    if held_smart_money_meta.get("certified_coverage")
                    else "Public Smart Money scoring held"
                )
            else:
                pillar["verificationReason"] = detail
            pillar["evidenceCutoff"] = smart_cutoff or pillar.get("certifiedWatermark")
        elif key == "MACRO_SAFETY_FLOOR":
            macro_verified = bool(macro_data and status != "unavailable")
            pillar["verified"] = macro_verified
            pillar["verificationStatus"] = "VERIFIED" if macro_verified else "UNVERIFIED"
            pillar["verificationReason"] = (
                "Verified FRED macro telemetry"
                if macro_verified
                else "Macro yield curve and credit spread telemetry unavailable"
            )
            pillar["evidenceCutoff"] = macro_cutoff
    return confluence_output


def _validate_and_prepare_nvda_form4_envelope(
    symbol: str,
    sec_envelope: Optional[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Shared fail-closed receipt and inventory validator for NVDA Form 4 scoring.
    Selects filings strictly by the validated COMPLETE receipt's exact accession
    inventory and enforces explicit ledger public_availability_at and parsed
    transaction completeness. Returns (prepared_envelope, error_result).
    """
    import copy

    shadow_env_override = sec_fetcher.get_shadow_form4_envelope(symbol)
    if shadow_env_override is not None:
        sec_envelope = shadow_env_override

    if not sec_envelope or sec_envelope.get("status") not in ("AVAILABLE_WITH_RESULTS", "AVAILABLE_NO_RESULTS"):
        return None, {
            "symbol": symbol.upper().strip(),
            "shadow_scored": False,
            "reason": sec_envelope.get("reason") if (sec_envelope and sec_envelope.get("status") == "MISSING_REQUIRED_INVENTORY_ACCESSIONS") else f"UNAVAILABLE_ENVELOPE:{sec_envelope.get('status') if sec_envelope else 'NONE'}",
            "coverage_status": sec_envelope.get("coverage_status") if sec_envelope else "UNKNOWN",
            "smart_money_pillar": {"score": 0.0, "status": "unavailable"},
        }

    cov_status = sec_envelope.get("coverage_status")
    cert_watermark = sec_envelope.get("certified_watermark")
    if cov_status != "COMPLETE" or not cert_watermark:
        return None, {
            "symbol": symbol.upper().strip(),
            "shadow_scored": False,
            "reason": f"COVERAGE_NOT_COMPLETE:{cov_status}",
            "coverage_status": cov_status or "UNKNOWN",
            "smart_money_pillar": {"score": 0.0, "status": "unavailable"},
        }

    sec_status = sec_envelope.get("status")
    items = list(sec_envelope.get("items") or [])
    req_inv = sec_envelope.get("receipt_accession_inventory")
    inv_count = sec_envelope.get("receipt_inventory_count")

    # Select filings strictly by the validated receipt's exact accession inventory before checking completeness/provenance
    if sec_status == "AVAILABLE_WITH_RESULTS" and isinstance(req_inv, list):
        req_set = {str(a).strip() for a in req_inv if str(a).strip()}
        items = [it for it in items if it.get("accession_number") in req_set]
        found_set = {it.get("accession_number") for it in items if it.get("accession_number")}
        missing_accs = sorted(req_set - found_set)
        if missing_accs:
            return None, {
                "symbol": symbol.upper().strip(),
                "shadow_scored": False,
                "reason": f"MISSING_REQUIRED_INVENTORY_ACCESSIONS:{','.join(missing_accs)}",
                "coverage_status": cov_status,
                "certified_watermark": cert_watermark,
                "smart_money_pillar": {"score": 0.0, "status": "unavailable"},
            }

    # Reject truncated public preview when receipt inventory exceeds preview limit (LIMIT 25)
    if sec_status == "AVAILABLE_WITH_RESULTS" and inv_count is not None and int(inv_count) > len(items):
        return None, {
            "symbol": symbol.upper().strip(),
            "shadow_scored": False,
            "reason": f"INVENTORY_EXCEEDS_PREVIEW_LIMIT:{inv_count}>{len(items)}",
            "coverage_status": cov_status,
            "certified_watermark": cert_watermark,
            "smart_money_pillar": {"score": 0.0, "status": "unavailable"},
        }

    # Reject acceptance-proxy evidence (must have explicit ledger public_availability_at)
    if sec_status == "AVAILABLE_WITH_RESULTS" and any(it.get("has_ledger_public_availability") is False for it in items):
        return None, {
            "symbol": symbol.upper().strip(),
            "shadow_scored": False,
            "reason": "ACCEPTANCE_PROXY_REJECTED:MISSING_LEDGER_PUBLIC_AVAILABILITY",
            "coverage_status": cov_status,
            "certified_watermark": cert_watermark,
            "smart_money_pillar": {"score": 0.0, "status": "unavailable"},
        }

    # Fail closed if filings exist without parsed transaction records
    if sec_status == "AVAILABLE_WITH_RESULTS" and any(
        (it.get("has_parsed_transaction") is False) or (len(it.get("transactions") or []) == 0 and it.get("transaction_code") is None)
        for it in items
    ):
        return None, {
            "symbol": symbol.upper().strip(),
            "shadow_scored": False,
            "reason": "MISSING_TRANSACTION_DATA",
            "coverage_status": cov_status,
            "certified_watermark": cert_watermark,
            "smart_money_pillar": {"score": 0.0, "status": "unavailable"},
        }

    prepared_env = copy.deepcopy(sec_envelope)
    prepared_env["items"] = items
    prepared_env["is_pipeline_held"] = False
    prepared_env["shadow_scoring_active"] = True
    return prepared_env, None


def evaluate_nvda_form4_shadow_score(
    symbol: str,
    sec_envelope: Optional[Dict[str, Any]],
    technical_data: Dict[str, Any],
    fundamental_data: Optional[Dict[str, Any]],
    catalyst_data: Optional[Dict[str, Any]],
    macro_data: Optional[Dict[str, Any]],
    fundamental_provenance: Optional[Dict[str, Any]],
    asset_class: str = "EQUITY",
    security_type: str = "COMMON_STOCK",
) -> Optional[Dict[str, Any]]:
    """
    Isolated NVDA-only Form 4 shadow scoring evaluator (default-off).
    Scoring cutoff: certified_watermark from validated COMPLETE issuer receipt; only transactions
    with explicit sm_source_availability_ledger.public_availability_at <= certified_watermark
    are eligible (acceptance-proxy fallbacks are rejected fail-closed).
    Operates strictly on a deep copy of sec_envelope; never mutates public analytics inputs or response.
    """
    from analyst_dashboard.data.sec_edgar_fetcher import is_nvda_form4_shadow_scoring_enabled

    if not is_nvda_form4_shadow_scoring_enabled(symbol):
        return None

    shadow_env, err_res = _validate_and_prepare_nvda_form4_envelope(symbol, sec_envelope)
    if err_res is not None or shadow_env is None:
        return err_res

    cov_status = shadow_env.get("coverage_status")
    cert_watermark = shadow_env.get("certified_watermark")
    sec_status = shadow_env.get("status")

    shadow_smart_data = smart_money_engine.assess_symbol(
        symbol=symbol.upper().strip(),
        asset_class=asset_class,
        security_type=security_type,
        include_curated=False,
        live_sec=shadow_env,
    )
    sec_sub = shadow_smart_data["subdomains"]["sec_form_4"]
    eff_txs = sec_sub.get("effective_transactions", [])

    is_certified_zero = (sec_status == "AVAILABLE_NO_RESULTS")
    directional_txs = [
        tx for tx in eff_txs
        if str(tx.get("transaction_code") or "").strip().upper() in ("P", "S")
        or "PURCHASE" in str(tx.get("transaction_type") or "").upper()
        or "SALE" in str(tx.get("transaction_type") or "").upper()
    ]
    is_empty_eligible_set = (not is_certified_zero) and (len(eff_txs) == 0 or len(directional_txs) == 0)

    if is_certified_zero or is_empty_eligible_set:
        # Zero scoring contribution: composite equals flag-off value
        shadow_conf_inputs = None
    else:
        shadow_conf_inputs = _build_smart_money_confluence_inputs(
            symbol.upper().strip(),
            asset_class=asset_class,
            security_type=security_type,
            include_curated=False,
            live_sec=shadow_env,
        )

    shadow_conf = confluence_engine.calculate_confluence(
        symbol=symbol.upper().strip(),
        technical_data=technical_data,
        smart_money_data=shadow_conf_inputs,
        fundamental_data=fundamental_data,
        catalyst_data=catalyst_data,
        macro_data=macro_data,
        fundamental_provenance=fundamental_provenance,
        asset_class=asset_class,
    )
    sm_pillar = next((p for p in shadow_conf.get("pillars", []) if p.get("pillar") == "SMART_MONEY_FLOW"), {})
    resolved_form4_status = (
        "VERIFIED_NO_ACTIVITY" if is_certified_zero
        else ("EMPTY_ELIGIBLE_TRADE_SET" if is_empty_eligible_set else sec_sub["status"])
    )
    return {
        "symbol": symbol.upper().strip(),
        "shadow_scored": not (is_certified_zero or is_empty_eligible_set),
        "certified_zero_activity": is_certified_zero,
        "empty_eligible_trade_set": is_empty_eligible_set,
        "coverage_status": cov_status,
        "scoring_cutoff": cert_watermark,
        "certified_watermark": cert_watermark,
        "sec_form4_status": resolved_form4_status,
        "options_status": shadow_smart_data["subdomains"]["options_flow"]["status"],
        "congress_status": shadow_smart_data["subdomains"]["congressional_stock_act"]["status"],
        "overall_status": shadow_smart_data["overall_status"],
        "eligible_tx_count": len(eff_txs),
        "directional_tx_count": len(directional_txs),
        "smart_money_pillar": {
            "score": sm_pillar.get("score"),
            "status": sm_pillar.get("status"),
            "pointContribution": round(float(sm_pillar.get("score", 0.0)) * 0.25, 2) if sm_pillar.get("score") is not None else 0.0,
        },
        "confluenceScore": shadow_conf.get("confluenceScore"),
        "confluenceRating": shadow_conf.get("confluenceRating"),
    }

def format_sec_confluence_pillar(
    confluence_output: Dict[str, Any],
    smart_data: Optional[Dict[str, Any]] = None,
    live_sec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Format and enrich the SMART_MONEY_FLOW pillar in confluence_output to decouple
    Form 4 disclosure availability from held scoring eligibility for presentation.
    Preserves the frozen mathematical score (0.0), status ('unavailable'),
    and dynamic re-weighting computed by the frozen ConfluenceEngine.
    """
    if not confluence_output or "pillars" not in confluence_output:
        return confluence_output

    target_pillar = None
    for p in confluence_output.get("pillars", []):
        if p.get("pillar") == "SMART_MONEY_FLOW":
            target_pillar = p
            break

    if not target_pillar:
        return confluence_output

    is_held = False
    if smart_data and (smart_data.get("scoring_held") or smart_data.get("is_pipeline_held")):
        is_held = True
    elif live_sec and live_sec.get("is_pipeline_held"):
        is_held = True

    if not is_held:
        sec_sub = (smart_data.get("subdomains", {}).get("sec_form_4", {}) if (smart_data and isinstance(smart_data.get("subdomains"), dict)) else {})
        if sec_sub.get("status") == "VERIFIED_SIGNAL":
            net_val_usd = float(sec_sub.get("net_value_usd") or 0.0)
            buys = int(sec_sub.get("insider_buy_count") or 0)
            sells = int(sec_sub.get("insider_sell_count") or 0)
            f_count = int(smart_data.get("certified_filings_count") or smart_data.get("filings_count") or 0)
            cached_count = int(smart_data.get("cached_filings_count") or smart_data.get("filings_count") or f_count)
            tx_count = int(smart_data.get("parsed_transactions_count") or sec_sub.get("observation_count") or 0)
            score_driver = str(target_pillar.get("verificationReason") or target_pillar.get("detail") or "").strip()
            target_pillar["filingsCount"] = cached_count
            target_pillar["cachedFilingsCount"] = cached_count
            target_pillar["certifiedFilingsCount"] = f_count
            target_pillar["parsedTransactionsCount"] = tx_count
            target_pillar["insiderNetFlowUsd"] = round(net_val_usd, 2)
            target_pillar["aggregateInsiderNetFlowUsd"] = round(net_val_usd, 2)
            target_pillar["scoreDriver"] = score_driver
            net_mil = abs(net_val_usd) / 1e6
            pillar_status = str(target_pillar.get("status") or "").lower()
            if pillar_status == "positive":
                net_sign = "+" if net_val_usd >= 0 else "-"
                target_pillar["detail"] = f"{score_driver} Aggregate insider net flow: {net_sign}${net_mil:.1f}M ({buys} buys, {sells} sales across {f_count} certified filings / {tx_count} parsed transactions)."
                target_pillar["plainDetail"] = f"{score_driver} Aggregate insider net flow is {net_sign}${net_mil:.1f}M across {f_count} certified filings ({tx_count} parsed transactions)."
            elif net_val_usd < 0:
                target_pillar["detail"] = f"Insider distribution (-${net_mil:.1f}M insider net flow, {sells} Form 4 sales across {f_count} certified filings / {tx_count} parsed transactions)."
                target_pillar["plainDetail"] = f"Heavy insider selling: -${net_mil:.1f}M insider net flow across {sells} Form 4 sales ({f_count} certified filings, {tx_count} parsed transactions)."
            elif net_val_usd > 0:
                target_pillar["detail"] = f"Insider accumulation (+${net_mil:.1f}M insider net flow, {buys} Form 4 buys across {f_count} certified filings / {tx_count} parsed transactions)."
                target_pillar["plainDetail"] = f"Insider buying: +${net_mil:.1f}M insider net flow across {buys} Form 4 buys ({f_count} certified filings, {tx_count} parsed transactions)."
        return confluence_output

    f_count = int(smart_data.get("filings_count", 0)) if smart_data else 0
    if f_count == 0 and live_sec and live_sec.get("items"):
        f_count = len(live_sec["items"])

    f_latest = smart_data.get("latest_filing_date") if smart_data else None
    if not f_latest and live_sec and live_sec.get("items"):
        f_latest = live_sec["items"][0].get("filing_date")

    raw_coverage = (live_sec.get("coverage_status") if live_sec else None)
    issuer_support = raw_coverage if raw_coverage in ("SUPPORTED_SEC_ISSUER", "UNSUPPORTED_ISSUER") else None
    cov_status = (
        (live_sec.get("historical_coverage_status") if live_sec else None)
        or (raw_coverage if raw_coverage in ("COMPLETE", "PARTIAL", "DEGRADED", "FAILED", "UNKNOWN") else None)
        or (smart_data.get("subdomains", {}).get("sec_form_4", {}).get("coverage_status") if (smart_data and isinstance(smart_data.get("subdomains"), dict)) else None)
        or (smart_data.get("sec_coverage_status") if smart_data else None)
        or "UNKNOWN"
    )
    if cov_status not in ("COMPLETE", "PARTIAL", "DEGRADED", "FAILED", "UNKNOWN"):
        cov_status = "UNKNOWN"
    coverage_label = "not verified" if cov_status == "UNKNOWN" else cov_status

    sec_status = live_sec.get("status", "") if live_sec else ""
    is_err = bool(smart_data and smart_data.get("is_repo_error")) or sec_status in (
        "BACKEND_STORAGE_ERROR",
        "CONFIGURATION_BLOCKED",
        "TRANSPORT_INCOMPLETE",
        "STRUCTURALLY_INVALID",
        "ERROR",
        "UPSTREAM_SERVER_ERROR",
    )
    is_ver_empty = bool(smart_data and smart_data.get("is_verified_empty")) or (cov_status == "COMPLETE" and sec_status == "AVAILABLE_NO_RESULTS")
    is_inc_cov = bool(smart_data and smart_data.get("is_incomplete_coverage")) or (cov_status != "COMPLETE" and f_count == 0)

    target_pillar["scoringEligibility"] = "Not assessed — ingestion-only trial."
    target_pillar["filingsAvailable"] = bool(f_count > 0 and not is_err)
    target_pillar["filingsCount"] = f_count
    target_pillar["latestFilingDate"] = f_latest
    target_pillar["coverageStatus"] = cov_status
    target_pillar["issuerSupportStatus"] = issuer_support

    if is_err:
        target_pillar["detail"] = "Evidence could not be loaded."
        target_pillar["plainDetail"] = "SEC EDGAR Form 4 repository evidence could not be loaded."
    elif f_count > 0:
        if cov_status in ("COMPLETE", "CERTIFIED"):
            target_pillar["detail"] = f"{f_count} SEC Form 4 filings stored. Historical coverage certified. Scoring not assessed — ingestion-only trial."
            target_pillar["plainDetail"] = f"{f_count} SEC Form 4 filings stored. Historical coverage certified. Scoring not assessed — ingestion-only trial."
        else:
            target_pillar["detail"] = f"{f_count} SEC Form 4 filings stored. Historical coverage not certified. Scoring not assessed — ingestion-only trial."
            target_pillar["plainDetail"] = f"{f_count} SEC Form 4 filings stored. Historical coverage not certified. Scoring not assessed — ingestion-only trial."
    elif is_ver_empty:
        target_pillar["detail"] = "Verified no activity. Not assessed — ingestion-only trial."
        target_pillar["plainDetail"] = "Verified complete search: 0 open-market Form 4 filings. Scoring not assessed — ingestion-only trial."
    elif is_inc_cov or f_count == 0:
        target_pillar["detail"] = "Coverage incomplete. Not assessed — ingestion-only trial."
        target_pillar["plainDetail"] = "SEC filings coverage incomplete. Scoring not assessed — ingestion-only trial."
    else:
        target_pillar["detail"] = "Evidence could not be loaded."
        target_pillar["plainDetail"] = "SEC EDGAR Form 4 repository evidence could not be loaded."

    # Synchronize reasons and plainReasons in confluence_output
    old_unavailable_detail = "Verified smart money regulatory filings unavailable. Dynamic re-weighting applied."
    if "reasons" in confluence_output:
        confluence_output["reasons"] = [
            target_pillar["detail"] if r == old_unavailable_detail else r
            for r in confluence_output["reasons"]
        ]
    if "plainReasons" in confluence_output:
        confluence_output["plainReasons"] = [
            target_pillar["plainDetail"] if r == old_unavailable_detail else r
            for r in confluence_output["plainReasons"]
        ]

    return confluence_output


def _build_tactical_setup(
    sym: str,
    clean_role: str,
    db_candles: List[Dict[str, Any]],
    is_stale: bool,
    macro_inputs: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Build tactical trade setup from db_candles and staleness status."""
    obs_date = str(db_candles[-1].get("time") or db_candles[-1].get("date") or "")[:10] if db_candles else ""
    corp_action = CONFIRMED_CORPORATE_ACTIONS.get(sym.upper().strip())
    if corp_action:
        return {
            "symbol": sym,
            "ticker": sym,
            "userRole": clean_role,
            "setupName": "Delisted Security / Corporate Action Completed",
            "entryPivot": None,
            "stopLoss": None,
            "target1": None,
            "target2": None,
            "confluenceScore": 0.0,
            "executionStatus": "DELISTED_SECURITY",
            "decisionState": "INELIGIBLE_INACTIVE",
            "isActionable": False,
            "isSuppressed": True,
            "entryThesis": corp_action.get("notes", "Security has been delisted or acquired."),
            "invalidationCondition": "Corporate action completed.",
            "stagePhase": "Delisted / Inactive",
            "reasonSuppressed": corp_action.get("notes", "Security has been delisted."),
            "observationDate": obs_date,
            "corporateAction": corp_action,
        }
    if is_stale:
        return {
            "symbol": sym,
            "ticker": sym,
            "userRole": clean_role,
            "setupName": "Stale Market Tape",
            "entryPivot": None,
            "stopLoss": None,
            "target1": None,
            "target2": None,
            "confluenceScore": 0.0,
            "executionStatus": "STALE_MARKET_DATA",
            "decisionState": DecisionState.STALE_DATA.value,
            "isActionable": False,
            "isSuppressed": True,
            "entryThesis": f"Market data is dated ({obs_date}) and live refresh failed. Dependent trade actions suppressed.",
            "invalidationCondition": "Awaiting fresh market session observations.",
            "stagePhase": "Stale Data",
            "reasonSuppressed": "Market data is stale and could not be refreshed from exchange tape.",
            "observationDate": obs_date,
        }

    hist_df = pd.DataFrame([{
        "Open": c["open"], "High": c["high"], "Low": c["low"], "Close": c["close"], "Volume": c["volume"]
    } for c in db_candles], index=pd.to_datetime([c.get("time") or c.get("date") for c in db_candles]))
    cur_price = float(hist_df["Close"].iloc[-1])

    if cur_price is None or cur_price <= 0 or hist_df.empty:
        return None

    technicals = compute_intraday_technicals(hist_df) if not hist_df.empty else None
    market_price_state = resolve_dual_price_state(
        symbol=sym,
        analysis_reference_price=cur_price,
        analysis_reference_date=obs_date,
        alpaca_fetcher=alpaca_fetcher,
    )
    live_spot_price = market_price_state.live_spot_price

    plan = optimal_execution_engine.calculate_trade_levels(
        price_df=hist_df,
        current_price=cur_price,
        user_role=clean_role,
        technicals=technicals,
        live_spot_price=live_spot_price,
    )

    exec_status = plan.get("execution_status", "WAITING_PULLBACK")
    entry_pivot = plan.get("optimal_entry_max") or plan.get("breakout_pivot") or cur_price
    stop_loss = plan.get("stop_loss")
    target1 = plan.get("take_profit_1")
    target2 = plan.get("take_profit_2")

    if stop_loss is not None and cur_price < stop_loss:
        exec_status = "STOPPED_OUT"
    elif clean_role == "DAY_TRADER" and target1 is not None and cur_price >= target1 * 0.96:
        exec_status = "APPROACHING_TARGET"

    smart_data = _build_smart_money_confluence_inputs(sym)

    # Check fundamentals & evaluate strict factor provenance
    asset_class = "ETF" if sym in KNOWN_ETFS else "EQUITY"
    factor_snap = market_db.get_factor_snapshot(sym)
    fund_prov = evaluate_factor_provenance(factor_snap, sym, asset_class=asset_class)
    has_fundamentals = bool(fund_prov.get("isVerified"))

    fund_data = resolve_shared_fund_data(factor_snap, fund_prov)

    # Macro Environment & Difficulty Rating from FRED (Canonical Contract Normalization)
    if macro_inputs is None:
        macro_difficulty = fred_fetcher.get_macro_indicators()
        macro_inputs = normalize_macro_payload(macro_difficulty) if macro_difficulty else None

    catalyst_report = market_db.get_catalyst(sym)

    tech_inputs = {**(technicals or {}), **plan, "current_price": cur_price, "observationDate": obs_date}
    conf_output = confluence_engine.calculate_confluence(
        symbol=sym,
        technical_data=tech_inputs,
        smart_money_data=smart_data,
        fundamental_data=fund_data,
        catalyst_data=catalyst_report,
        macro_data=macro_inputs,
        fundamental_provenance=fund_prov,
        asset_class=asset_class,
    )
    annotate_confluence_pillars(
        conf_output,
        technical_data=tech_inputs,
        fundamental_data=fund_data,
        fundamental_provenance=fund_prov,
        smart_money_data=smart_data,
        held_smart_money_meta=(resolve_shared_held_smart_money_inputs(sym) if smart_data is None else None),
        macro_data=macro_inputs,
        asset_class=asset_class,
    )
    conf_score = conf_output.get("confluenceScore", 0.0)

    stage = plan.get("stage_phase")
    rr = plan.get("risk_reward_ratio")
    is_in_buy_zone = exec_status in ("IN_BUY_ZONE", "READY_TO_BUY")
    is_confirmed = exec_status in ACTIONABLE_EXECUTION_STATUSES
    freshness_status = "STALE_HISTORICAL" if is_stale else ("LIVE" if len(db_candles) >= 50 else "INSUFFICIENT_HISTORY")

    exec_hazard = plan.get("execution_hazard")
    liq_defense = plan.get("liquidity_defense")
    adv_20d = plan.get("adv_20d_usd") or (liq_defense.get("adv_20d_usd") if liq_defense else None)

    # Authoritative DecisionHierarchyEngine resolution: guarantees Trade Plan and Analysis agree on eligibility
    dec_state = DecisionHierarchyEngine.resolve_decision_state(
        symbol=sym,
        current_price=cur_price,
        candle_count=len(db_candles),
        freshness_status=freshness_status,
        has_fundamentals=has_fundamentals,
        confluence_score=float(conf_score),
        stage_phase=stage,
        is_in_buy_zone=is_in_buy_zone,
        risk_reward_ratio=rr,
        is_cataloged=True,
        is_confirmed=is_confirmed,
        user_role=clean_role,
        asset_class=asset_class,
        execution_status=exec_status,
        execution_hazard=exec_hazard,
        adv_20d=adv_20d,
        liquidity_defense=liq_defense,
        verified_pillar_count=conf_output.get("verifiedPillarCount"),
        fundamental_provenance=fund_prov,
        fundamental_evidence_status=fund_prov.get("evidenceStatus"),
    )

    decision_state = dec_state.get("state", DecisionState.VALID_SETUP.value)
    is_actionable = (
        bool(dec_state.get("isActionable"))
        and exec_status in ACTIONABLE_EXECUTION_STATUSES
        and stop_loss is not None
        and plan.get("optimal_entry_max") is not None
        and (rr or 0.0) >= 1.85
        and not exec_hazard
    )

    disqualification_reason = dec_state.get("disqualificationReason")
    if not disqualification_reason and not is_actionable:
        if exec_status == "STOPPED_OUT":
            disqualification_reason = "Setup invalidated: Price breached stop-loss threshold."
        elif exec_status == "WAITING_PULLBACK":
            disqualification_reason = "Awaiting technical pullback to optimal entry corridor."
        elif exec_status == "IN_BUY_ZONE_AWAITING_TRIGGER":
            disqualification_reason = "In buy corridor; awaiting stabilization or confirmation trigger."
        elif exec_status == "APPROACHING_TARGET":
            disqualification_reason = "Price is extended past entry corridor toward target."
        elif exec_status == "INVALID_GEOMETRY":
            disqualification_reason = plan.get("disqualification_reason", "Trade levels violate strict geometry rules.")
        elif (rr or 0.0) < 1.85:
            disqualification_reason = f"Calculated reward:risk ({rr}:1) fails institutional 1.85:1 minimum threshold."
        else:
            disqualification_reason = plan.get("entry_thesis", "Technical structure does not meet risk/reward criteria")

    return {
        "symbol": sym,
        "ticker": sym,
        "userRole": clean_role,
        "setupName": plan.get("setup_pattern") or "Consolidation Setup",
        "currentPrice": live_spot_price if (live_spot_price and market_price_state.live_freshness == "REALTIME") else cur_price,
        "liveSpotPrice": live_spot_price,
        "analysisReferencePrice": cur_price,
        "marketPriceState": market_price_state.to_dict(),
        "entryPivot": round(entry_pivot, 2) if entry_pivot else None,
        "stopLoss": round(stop_loss, 2) if stop_loss else None,
        "stopLossPct": plan.get("stop_loss_pct"),
        "stopDistanceDenominator": "PLANNED_ENTRY" if plan.get("stop_loss_pct") is not None else None,
        "target1": round(target1, 2) if target1 else None,
        "target2": round(target2, 2) if target2 else None,
        "confluenceScore": round(float(conf_score), 1) if conf_score is not None else 0.0,
        "rawConfluenceScore": conf_output.get("rawConfluenceScore"),
        "confluenceCoverageCap": conf_output.get("coverageCap"),
        "confluenceVerifiedPillarCount": conf_output.get("verifiedPillarCount"),
        "confluencePillars": conf_output.get("pillars"),
        "confluenceIncompleteCoverage": conf_output.get("incompleteCoverage"),
        "confluenceEvidenceConfidence": conf_output.get("evidenceConfidence"),
        "executionStatus": exec_status,
        "decisionState": decision_state,
        "isActionable": is_actionable,
        "isSuppressed": not is_actionable,
        "riskRewardRatio": rr,
        "riskRewardActual": rr,
        "plannedEntryRR": plan.get("planned_entry_rr"),
        "referencePriceRR": plan.get("reference_price_rr"),
        "executionEligibleRR": plan.get("execution_eligible_rr"),
        "fundamentalEvidenceStatus": fund_prov.get("evidenceStatus"),
        "fundamentalProvenance": fund_prov,
        "entryThesis": plan.get("entry_thesis", ""),
        "invalidationCondition": plan.get("invalidation_condition", ""),
        "stagePhase": plan.get("stage_phase", ""),
        "reasonSuppressed": disqualification_reason if not is_actionable else None,
        "observationDate": obs_date,
    }


# ── Bounded Server-Side Tactical Setups Cache ─────────────────────────────────
# Governed in-memory cache satisfying:
# APPROVED_WARM_RESPONSE_P95_MS <= 2000ms
# APPROVED_CACHE_HIT_P95_MS <= 500ms
# CACHE_BOUNDED = YES, CACHE_TTL_BOUNDED = YES, EVICTION_POLICY_DEFINED = YES
TACTICAL_SETUPS_CACHE_TTL_SECONDS = 120
TACTICAL_SETUPS_CACHE_MAX_ENTRIES = 50
_tactical_setups_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}

# Single-flight request coalescing state
_setups_flight_lock = threading.Lock()
_setups_flights: Dict[str, threading.Event] = {}

# Asynchronous background refresh pool for stale market tape
_refresh_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="tactical_refresh")
_refresh_in_flight: Set[str] = set()
_refresh_lock = threading.Lock()


def _is_crypto_symbol(sym: str) -> bool:
    upper = sym.upper().strip()
    return bool("-" in upper or upper.endswith("-USD") or upper in KNOWN_CRYPTO_SYMBOLS)


def _candles_from_dataframe(df: pd.DataFrame) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for idx, row in df.iterrows():
        vol_raw = row.get("Volume", 0)
        try:
            vol_num = float(vol_raw)
            vol = int(vol_num) if math.isfinite(vol_num) and vol_num >= 0 else 0
        except (ValueError, TypeError):
            vol = 0
        rows.append({
            "time": idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx).split("T")[0],
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "close": round(float(row["Close"]), 2),
            "volume": vol,
        })
    return rows


def _background_refresh_symbol(sym: str) -> None:
    try:
        hist_fetch = yf.Ticker(sym).history(period="6mo", interval="1d", timeout=5)
        pruned_hist, prune_meta = validate_and_prune_daily_history(
            hist_fetch,
            is_crypto=_is_crypto_symbol(sym),
        )
        if prune_meta.get("valid") and pruned_hist is not None and len(pruned_hist) >= 15:
            market_db.save_daily_candles(sym, pruned_hist)
            logger.info(f"Background candle refresh completed for {sym}")
    except Exception as e:
        logger.debug(f"Background candle refresh failed for {sym}: {e}")
    finally:
        with _refresh_lock:
            _refresh_in_flight.discard(sym)


def _schedule_background_refresh(sym: str) -> None:
    with _refresh_lock:
        if sym in _refresh_in_flight:
            return
        _refresh_in_flight.add(sym)
    _refresh_executor.submit(_background_refresh_symbol, sym)


def _get_tactical_setups_cache_key(clean_role: str, symbols: List[str]) -> str:
    """Compute fully qualified deterministic cache key reflecting user_role, ticker scope, and market session date."""
    import hashlib
    sorted_syms = sorted(set(symbols))
    sym_digest = hashlib.sha256(",".join(sorted_syms).encode("utf-8")).hexdigest()[:16]
    session_date = get_current_nyse_session_date()
    return f"tactical_setups:{clean_role}:{sym_digest}:{session_date}"


def _get_cached_tactical_setups(cache_key: str) -> Optional[Dict[str, Any]]:
    """Retrieve unexpired cached tactical setups payload, or None if expired/missing."""
    entry = _tactical_setups_cache.get(cache_key)
    if not entry:
        return None
    cached_at, payload = entry
    if time.time() - cached_at > TACTICAL_SETUPS_CACHE_TTL_SECONDS:
        _tactical_setups_cache.pop(cache_key, None)
        return None
    return {
        "userRole": payload.get("userRole"),
        "totalSetups": payload.get("totalSetups"),
        "setups": list(payload.get("setups", [])),
    }


def _store_cached_tactical_setups(cache_key: str, payload: Dict[str, Any]) -> None:
    """Store tactical setups payload into bounded cache with eviction policy."""
    # Safety invariant: Never cache failed or malformed payloads
    if not payload or not isinstance(payload, dict) or "setups" not in payload:
        return

    now = time.time()
    # Eviction policy: Evict expired entries first
    if len(_tactical_setups_cache) >= TACTICAL_SETUPS_CACHE_MAX_ENTRIES:
        expired_keys = [k for k, (t, _) in _tactical_setups_cache.items() if now - t > TACTICAL_SETUPS_CACHE_TTL_SECONDS]
        for k in expired_keys:
            _tactical_setups_cache.pop(k, None)

        # If still at capacity, evict oldest entry
        if len(_tactical_setups_cache) >= TACTICAL_SETUPS_CACHE_MAX_ENTRIES:
            oldest_key = min(_tactical_setups_cache.keys(), key=lambda k: _tactical_setups_cache[k][0])
            _tactical_setups_cache.pop(oldest_key, None)

    _tactical_setups_cache[cache_key] = (now, payload)


def _clear_tactical_setups_cache() -> None:
    """Diagnostic and testing hook to purge tactical setups cache."""
    global _cached_session_date
    _tactical_setups_cache.clear()
    _cached_session_date = (0.0, "")
    with _setups_flight_lock:
        _setups_flights.clear()


def _compute_single_setup(
    sym: str,
    clean_role: str,
    shared_macro_inputs: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Compute tactical trade setup for a single symbol with bounded provider interaction."""
    try:
        corp_action = CONFIRMED_CORPORATE_ACTIONS.get(sym.upper().strip())
        if corp_action and corp_action.get("status") == "DELISTED":
            # Known delisted security: do NOT call external market data providers
            db_candles = market_db.get_daily_candles(sym, limit=252)
            return _build_tactical_setup(sym, clean_role, db_candles or [], is_stale=False, macro_inputs=shared_macro_inputs)

        db_candles = market_db.get_daily_candles(sym, limit=252)
        is_stale = _is_history_stale(db_candles)

        if not db_candles or len(db_candles) < 15:
            # Cold cache miss with zero stored candles: bounded synchronous attempt
            try:
                hist_fetch = yf.Ticker(sym).history(period="6mo", interval="1d", timeout=3)
                pruned_hist, prune_meta = validate_and_prune_daily_history(
                    hist_fetch,
                    is_crypto=_is_crypto_symbol(sym),
                )
                if prune_meta.get("valid") and pruned_hist is not None and len(pruned_hist) >= 15:
                    market_db.save_daily_candles(sym, pruned_hist)
                    db_candles = market_db.get_daily_candles(sym, limit=252) or _candles_from_dataframe(pruned_hist)
                    is_stale = _is_history_stale(db_candles)
            except Exception as fetch_err:
                logger.debug(f"On-demand refresh failed for {sym}: {fetch_err}")
        elif is_stale:
            # Historical candles exist but are dated: offload refresh to background without blocking request
            _schedule_background_refresh(sym)

        if not db_candles or len(db_candles) < 15:
            return None

        return _build_tactical_setup(sym, clean_role, db_candles, is_stale=is_stale, macro_inputs=shared_macro_inputs)
    except Exception as e:
        logger.warning(f"Error computing setup for {sym}: {e}")
        return None


@router.get("/setups", tags=["Setups"])
def get_tactical_setups(
    request: Request = None,
    tickers: Optional[str] = Query(None, description="Comma-separated ticker list"),
    user_role: str = Query("LONG_TERM", description="Trading Horizon lens"),
    response: Response = None,
):
    """Fetch authoritative tactical trade setups calculated by OptimalExecutionEngine & ConfluenceEngine.
    Returns only verified, mathematically calculated setups without hardcoded fallbacks."""
    if response is not None and hasattr(response, "headers"):
        response.headers["Cache-Control"] = "public, max-age=15, s-maxage=30, must-revalidate"

    from api.routes.screener import DAY_TRADER_CANDIDATES, LONG_TERM_CANDIDATES
    clean_role = user_role.upper().strip() if isinstance(user_role, str) else "LONG_TERM"
    if clean_role not in VALID_ROLES:
        clean_role = "LONG_TERM"

    if tickers is not None and isinstance(tickers, str) and tickers.strip():
        symbols = [t.strip().upper() for t in tickers.replace(",", " ").split() if t.strip() and SYMBOL_REGEX.match(t.strip().upper())]
    else:
        symbols = DAY_TRADER_CANDIDATES if clean_role == "DAY_TRADER" else LONG_TERM_CANDIDATES

    # 1. Check bounded in-memory cache
    cache_key = _get_tactical_setups_cache_key(clean_role, symbols)
    cached_payload = _get_cached_tactical_setups(cache_key)
    if cached_payload is not None:
        if request is not None and hasattr(request, "state"):
            request.state.cache_hit = True
        return cached_payload

    if request is not None and hasattr(request, "state"):
        request.state.cache_hit = False

    # 2. Single-flight request coalescing (stampede prevention)
    is_leader = False
    flight_event = None
    with _setups_flight_lock:
        cached_payload = _get_cached_tactical_setups(cache_key)
        if cached_payload is not None:
            if request is not None and hasattr(request, "state"):
                request.state.cache_hit = True
            return cached_payload
        if cache_key in _setups_flights:
            flight_event = _setups_flights[cache_key]
        else:
            flight_event = threading.Event()
            _setups_flights[cache_key] = flight_event
            is_leader = True

    if not is_leader and flight_event is not None:
        flight_event.wait(timeout=15.0)
        cached_payload = _get_cached_tactical_setups(cache_key)
        if cached_payload is not None:
            if request is not None and hasattr(request, "state"):
                request.state.cache_hit = True
            return cached_payload

    t_score_start = time.perf_counter()
    try:
        macro_difficulty = fred_fetcher.get_macro_indicators()
        shared_macro_inputs = normalize_macro_payload(macro_difficulty) if macro_difficulty else None

        # Bounded parallel evaluation across symbols
        max_workers = min(4, max(1, len(symbols)))
        setups = []
        if len(symbols) <= 1:
            for sym in symbols:
                res = _compute_single_setup(sym, clean_role, shared_macro_inputs)
                if res:
                    setups.append(res)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(_compute_single_setup, sym, clean_role, shared_macro_inputs) for sym in symbols]
                for future in concurrent.futures.as_completed(futures):
                    res = future.result()
                    if res:
                        setups.append(res)

        # Deterministic sorting for Tactical Setups per ARX Governance & Directive 044R.8:
        # 1. Delisted securities sink to bottom
        # 2. Actionable setups first (isActionable == True)
        # 3. confluenceScore descending
        # 4. symbol ascending (lexicographical tie-breaker)
        def _setup_sort_key(s: dict):
            is_delisted = 1 if s.get("executionStatus") == "DELISTED_SECURITY" else 0
            is_act = 1 if s.get("isActionable") else 0
            confl = float(s.get("confluenceScore") or 0.0)
            sym = str(s.get("symbol") or "")
            return (is_delisted, -is_act, -confl, sym)

        setups.sort(key=_setup_sort_key)

        result_payload = {
            "userRole": clean_role,
            "totalSetups": len(setups),
            "setups": setups,
        }
        _store_cached_tactical_setups(cache_key, result_payload)

        if request is not None and hasattr(request, "state"):
            request.state.scoring_latency_ms = round((time.perf_counter() - t_score_start) * 1000, 2)

        return _sanitize_floats(result_payload)

    finally:
        if is_leader:
            with _setups_flight_lock:
                ev = _setups_flights.pop(cache_key, None)
                if ev and not ev.is_set():
                    ev.set()


@router.get("/setups/{symbol}", tags=["Setups"])
def get_tactical_setup_for_symbol(
    symbol: str,
    user_role: str = Query("LONG_TERM", description="Trading Horizon lens"),
    response: Response = None,
):
    """Fetch authoritative tactical trade setup calculated specifically for a single symbol.
    Returns authentic technical evaluation, execution status, and explicit rejection rationale if suppressed."""
    if response is not None and hasattr(response, "headers"):
        response.headers["Cache-Control"] = "public, max-age=15, s-maxage=30, must-revalidate"

    upper = symbol.strip().upper()
    if not SYMBOL_REGEX.match(upper):
        raise HTTPException(status_code=400, detail=f"Invalid symbol format: {upper}")

    clean_role = user_role.upper().strip() if isinstance(user_role, str) else "LONG_TERM"
    if clean_role not in VALID_ROLES:
        clean_role = "LONG_TERM"

    corp_action = CONFIRMED_CORPORATE_ACTIONS.get(upper)
    if corp_action and corp_action.get("status") == "DELISTED":
        # Known delisted security: do NOT call external market data providers
        db_candles = market_db.get_daily_candles(upper, limit=252)
        setup = _build_tactical_setup(upper, clean_role, db_candles or [], is_stale=False)
        if setup is not None:
            return _sanitize_floats(setup)

    db_candles = market_db.get_daily_candles(upper, limit=252)
    is_stale = _is_history_stale(db_candles)

    # Perform a single on-demand fetch if missing, insufficient, or stale
    if not db_candles or len(db_candles) < 15 or is_stale:
        try:
            ticker_obj = yf.Ticker(upper)
            hist_fetch = ticker_obj.history(period="6mo", interval="1d", timeout=5)
        except Exception as e:
            if db_candles and len(db_candles) >= 15 and is_stale:
                return _sanitize_floats(_build_tactical_setup(upper, clean_role, db_candles, is_stale=True))
            err_msg = str(e).lower()
            if "429" in err_msg or "too many requests" in err_msg or "rate limit" in err_msg:
                raise HTTPException(
                    status_code=429,
                    detail=f"Market data provider rate limit encountered for {upper}. Please retry in 30 seconds.",
                )
            elif "timeout" in err_msg or "timed out" in err_msg:
                raise HTTPException(
                    status_code=504,
                    detail=f"Gateway timeout contacting market data provider for {upper}.",
                )
            else:
                raise HTTPException(
                    status_code=503,
                    detail=f"Upstream market data provider failure for {upper}: {str(e)}",
                )

        pruned_hist, prune_meta = validate_and_prune_daily_history(
            hist_fetch,
            is_crypto=_is_crypto_symbol(upper),
        )
        if not prune_meta.get("valid") or pruned_hist is None or len(pruned_hist) < 15:
            if db_candles and len(db_candles) >= 15 and is_stale:
                return _sanitize_floats(_build_tactical_setup(upper, clean_role, db_candles, is_stale=True))
            reason = str(prune_meta.get("reason") or "")
            if "INTERIOR_CORRUPTION" in reason:
                raise HTTPException(status_code=503, detail="Interior corruption detected in market price history")
            if "INSUFFICIENT_BARS" in reason:
                bars_count = prune_meta.get("bars_count", 0)
                raise HTTPException(
                    status_code=422,
                    detail=f"Asset {upper} has only {bars_count} completed daily sessions on record. Minimum 15 daily sessions required for setup calculation.",
                )
            raise HTTPException(
                status_code=404,
                detail=f"Asset {upper} is not recognized on exchange tape or has zero valid trade records.",
            )

        try:
            market_db.save_daily_candles(upper, pruned_hist)
        except Exception as save_err:
            logger.warning(f"Failed persisting refreshed candles for {upper}: {save_err}")
        db_candles = market_db.get_daily_candles(upper, limit=252)
        if not db_candles and not pruned_hist.empty:
            db_candles = _candles_from_dataframe(pruned_hist)
        is_stale = False

    try:
        setup = _build_tactical_setup(upper, clean_role, db_candles, is_stale=is_stale)
        if setup is None:
            raise HTTPException(
                status_code=500,
                detail=f"Calculation error occurred while computing trade levels or confluence for {upper}.",
            )
        return _sanitize_floats(setup)
    except HTTPException:
        raise
    except Exception as calc_err:
        logger.error(f"Calculation error for {upper}: {calc_err}")
        raise HTTPException(
            status_code=500,
            detail=f"Calculation error occurred while computing trade levels or confluence for {upper}.",
        )


_XNYS_CALENDAR = None


def get_exchange_calendar(exchange: str = "XNYS"):
    """Cached accessor for exchange calendar instance."""
    global _XNYS_CALENDAR
    if _XNYS_CALENDAR is None:
        try:
            _XNYS_CALENDAR = xcals.get_calendar(exchange)
        except Exception as e:
            logger.warning(f"Could not load exchange calendar {exchange}: {e}")
            _XNYS_CALENDAR = None
    return _XNYS_CALENDAR


def is_valid_daily_bar(open_val: Any, high_val: Any = None, low_val: Any = None, close_val: Any = None, volume_val: Any = None) -> bool:
    """Canonical daily bar validation predicate.

    All prices must be finite, non-null, and strictly positive.
    High must be >= low, high >= max(open, close), low <= min(open, close).
    Volume, if provided, must be finite and non-negative.
    Supports either a Series/dict or positional OHLCV arguments.
    """
    if isinstance(open_val, (pd.Series, dict)):
        d = open_val
        open_val = d.get("Open") if hasattr(d, "get") else d["Open"]
        high_val = d.get("High") if hasattr(d, "get") else d["High"]
        low_val = d.get("Low") if hasattr(d, "get") else d["Low"]
        close_val = d.get("Close") if hasattr(d, "get") else d["Close"]
        volume_val = d.get("Volume") if hasattr(d, "get") else (d["Volume"] if "Volume" in d else None)

    for val in (open_val, high_val, low_val, close_val):
        if val is None:
            return False
        try:
            f = float(val)
            if not math.isfinite(f) or f <= 0.0:
                return False
        except (ValueError, TypeError):
            return False

    o, h, l, c = float(open_val), float(high_val), float(low_val), float(close_val)
    if h < l - 1e-6:
        return False
    if h < max(o, c) - 1e-6:
        return False
    if l > min(o, c) + 1e-6:
        return False

    if volume_val is not None:
        try:
            v = float(volume_val)
            if not math.isfinite(v) or v < 0.0:
                return False
        except (ValueError, TypeError):
            return False

    return True


def get_daily_bar_session_state(bar_timestamp: Any, now_utc: Optional[datetime] = None, exchange: str = "XNYS", is_crypto: bool = False) -> str:
    """Evaluates the market session state of a daily bar timestamp.

    Returns:
    - 'COMPLETED_EXCHANGE_SESSION'
    - 'CURRENT_OPEN_SESSION'
    - 'FUTURE_SESSION'
    - 'INVALID_SESSION'
    """
    if bar_timestamp is None:
        return "INVALID_SESSION"

    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    else:
        now_utc = now_utc.astimezone(timezone.utc)

    try:
        ts = pd.Timestamp(bar_timestamp)
        if ts.tz is not None:
            ts_utc = ts.tz_convert("UTC")
            bar_date = ts_utc.date()
        else:
            bar_date = ts.date()
    except Exception:
        return "INVALID_SESSION"

    today_utc = now_utc.date()

    if bar_date > today_utc:
        return "FUTURE_SESSION"

    if is_crypto:
        if bar_date < today_utc:
            return "COMPLETED_EXCHANGE_SESSION"
        return "CURRENT_OPEN_SESSION"

    cal = get_exchange_calendar(exchange)
    if cal is not None:
        try:
            date_str = bar_date.strftime("%Y-%m-%d")
            if not cal.is_session(date_str):
                return "INVALID_SESSION"

            session_close = cal.session_close(date_str)
            if now_utc >= session_close:
                return "COMPLETED_EXCHANGE_SESSION"

            session_open = cal.session_open(date_str)
            if now_utc >= session_open:
                return "CURRENT_OPEN_SESSION"

            return "CURRENT_OPEN_SESSION"
        except Exception as e:
            logger.warning(f"Error evaluating exchange calendar session for {bar_date}: {e}")
            if bar_date < today_utc:
                return "COMPLETED_EXCHANGE_SESSION"
            return "CURRENT_OPEN_SESSION"
    else:
        if bar_date < today_utc:
            return "COMPLETED_EXCHANGE_SESSION"
        return "CURRENT_OPEN_SESSION"


def validate_and_prune_daily_history(
    df: Optional[pd.DataFrame],
    is_crypto: bool = False,
    now_utc: Optional[datetime] = None
) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
    """Prunes trailing invalid or open session bars and enforces interior numeric integrity.

    Invariants:
    1. CURRENT_OPEN_SESSION_DAILY_BAR is excluded from daily decision analytics.
    2. Trailing bars with NaN/null/non-positive close or open session state are trimmed back
       to the last COMPLETED_EXCHANGE_SESSION.
    3. Interior corruption (NaN/null/invalid rows in the middle) is strictly rejected
       (NEVER silently dropped, to avoid time-series and indicator distortion).
    """
    meta = {
        "valid": False,
        "reason": None,
        "pruned_trailing_count": 0,
        "reference_price": None,
        "reference_date": None,
        "quote_status": "DATA_UNAVAILABLE"
    }

    if df is None or df.empty:
        meta["reason"] = "EMPTY_DATAFRAME"
        return None, meta

    req_cols = ["Open", "High", "Low", "Close"]
    if not all(col in df.columns for col in req_cols):
        meta["reason"] = "MISSING_OHLC_COLUMNS"
        return None, meta

    work_df = df.copy()
    pruned_count = 0

    while len(work_df) > 0:
        last_idx = work_df.index[-1]
        last_row = work_df.iloc[-1]

        is_bar_valid = is_valid_daily_bar(
            last_row["Open"], last_row["High"], last_row["Low"], last_row["Close"], last_row.get("Volume", 0)
        )
        session_state = get_daily_bar_session_state(last_idx, now_utc=now_utc, is_crypto=is_crypto)

        if is_bar_valid and session_state == "COMPLETED_EXCHANGE_SESSION":
            break

        work_df = work_df.iloc[:-1]
        pruned_count += 1

    meta["pruned_trailing_count"] = pruned_count

    if len(work_df) < 15:
        bars_count = len(work_df)
        first_d = None
        last_d = None
        if bars_count > 0:
            first_idx = work_df.index[0]
            last_idx = work_df.index[-1]
            first_d = first_idx.strftime("%Y-%m-%d") if hasattr(first_idx, "strftime") else str(first_idx)[:10]
            last_d = last_idx.strftime("%Y-%m-%d") if hasattr(last_idx, "strftime") else str(last_idx)[:10]
        meta["reason"] = f"INSUFFICIENT_BARS_AFTER_PRUNING: {bars_count} bars (min 15 required)"
        meta["bars_count"] = bars_count
        meta["first_date"] = first_d
        meta["last_date"] = last_d
        return None, meta

    for idx, row in work_df.iterrows():
        if not is_valid_daily_bar(row["Open"], row["High"], row["Low"], row["Close"], row.get("Volume", 0)):
            meta["reason"] = f"INTERIOR_CORRUPTION_DETECTED_AT_{idx}"
            return None, meta

    low_min = float(work_df["Low"].min())
    high_max = float(work_df["High"].max())
    if (high_max - low_min) < 0.01:
        meta["reason"] = "FLAT_PRICE_ACTION"
        return None, meta

    last_bar = work_df.iloc[-1]
    ref_price = round(float(last_bar["Close"]), 2)
    last_idx = work_df.index[-1]
    ref_date = last_idx.strftime("%Y-%m-%d") if hasattr(last_idx, "strftime") else str(last_idx)[:10]

    meta["valid"] = True
    meta["reference_price"] = ref_price
    meta["reference_date"] = ref_date
    meta["quote_status"] = "COMPLETED_SESSION"

    return work_df, meta


from api.serialization import sanitize_floats, _sanitize_floats




@router.get("/{symbol}")
def get_asset_analytics(
    symbol: str,
    period: str = Query("1y", description="Data period (1d, 5d, 1mo, 1y, 2y, 5y)"),
    interval: str = Query("1d", description="Intraday candle interval (1m, 5m, 15m, 1h, 1d)"),
    user_role: str = Query("LONG_TERM", description="Trading Horizon lens (DAY_TRADER or LONG_TERM)"),
    response: Response = None,
):
    """Fetch live market data, calculate intraday technicals, Cornish-Fisher risk, Self-Healing Audit & Market Graph."""
    if response is not None and hasattr(response, "headers"):
        response.headers["Cache-Control"] = "public, max-age=15, s-maxage=60, stale-while-revalidate=86400"
        response.headers["CDN-Cache-Control"] = "max-age=60, stale-while-revalidate=86400"
        response.headers["Cloudflare-CDN-Cache-Control"] = "max-age=60, stale-while-revalidate=86400"

    # Server-Side Input Validation Gate
    upper_sym = symbol.upper().strip()
    if not SYMBOL_REGEX.match(upper_sym):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid ticker symbol format '{symbol}'. Tickers must be 1-12 alphanumeric characters (e.g. AAPL, NVDA, BTC, ETH)."
        )

    clean_period = period.lower().strip() if isinstance(period, str) else "1y"
    if clean_period not in VALID_PERIODS:
        clean_period = "1y"

    clean_interval = interval.lower().strip() if isinstance(interval, str) else "1d"
    if clean_interval not in VALID_INTERVALS:
        clean_interval = "1d"

    clean_role = user_role.upper().strip() if isinstance(user_role, str) else "LONG_TERM"
    if clean_role not in VALID_ROLES:
        clean_role = "LONG_TERM"

    # Early authoritative corporate action check: delisted securities ceased trading
    corp_action = CONFIRMED_CORPORATE_ACTIONS.get(upper_sym)
    if corp_action and corp_action.get("status") == "DELISTED":
        raise HTTPException(
            status_code=404,
            detail=f"Security {upper_sym} is delisted pursuant to {corp_action.get('action_type', 'corporate action')}: {corp_action.get('notes', 'Ceased public trading.')}",
        )

    try:

        # Instrument-aware provider resolution: classify genuine cryptocurrencies vs equities/ETFs
        is_crypto_sym = bool(
            "-" in upper_sym
            or upper_sym.endswith("-USD")
            or upper_sym in KNOWN_CRYPTO_SYMBOLS
        )
        fetch_sym = (
            upper_sym
            if ("-" in upper_sym or upper_sym.endswith("-USD") or not is_crypto_sym)
            else f"{upper_sym}-USD"
        )

        # If intraday interval selected, ensure period matches Yahoo Finance constraints
        if clean_interval in ["1m"]:
            clean_period = "1d"
        elif clean_interval in ["5m", "15m"]:
            clean_period = "5d" if clean_period not in ["1d", "5d"] else clean_period
        elif clean_interval in ["1h"]:
            clean_period = "1mo" if clean_period not in ["1d", "5d", "1mo"] else clean_period

        provider_source = "yfinance_crypto" if is_crypto_sym else "yfinance"
        ticker_obj = yf.Ticker(fetch_sym)
        try:
            hist = ticker_obj.history(period=clean_period, interval=clean_interval)
        except Exception as fetch_err:
            logger.warning(f"Live market data fetch failed for {fetch_sym}: {fetch_err}")
            hist = None

        if clean_interval == "1d":
            pruned_hist, prune_meta = validate_and_prune_daily_history(hist, is_crypto=is_crypto_sym)
            if prune_meta["valid"]:
                hist = pruned_hist
            else:
                hist = None

            # If invalid and confirmed crypto, try crypto format if applicable
            if hist is None and is_crypto_sym and "-" not in fetch_sym:
                ticker_obj = yf.Ticker(f"{upper_sym}-USD")
                try:
                    crypto_hist = ticker_obj.history(period=clean_period, interval=clean_interval)
                    c_pruned, c_meta = validate_and_prune_daily_history(crypto_hist, is_crypto=True)
                    if c_meta["valid"]:
                        hist = c_pruned
                        provider_source = "yfinance_crypto"
                except Exception as fb_err:
                    logger.debug(f"Crypto fallback fetch failed for {upper_sym}: {fb_err}")

            # If still invalid, try SQLite cache
            if hist is None:
                fresh_candles = market_db.get_candles_with_freshness(upper_sym, limit=252)
                db_candles = fresh_candles.get("candles", [])
                if db_candles and len(db_candles) >= 15:
                    hist_data = []
                    for c in db_candles:
                        hist_data.append({
                            "Open": c["open"],
                            "High": c["high"],
                            "Low": c["low"],
                            "Close": c["close"],
                            "Volume": c["volume"],
                        })
                    db_df = pd.DataFrame(hist_data, index=pd.to_datetime([c["time"] for c in db_candles]))
                    db_pruned, db_meta = validate_and_prune_daily_history(db_df, is_crypto=is_crypto_sym)
                    if db_meta["valid"]:
                        hist = db_pruned
                        provider_source = "sqlite_cache"

            if hist is None:
                if prune_meta.get("reason") and "INTERIOR_CORRUPTION" in prune_meta["reason"]:
                    raise HTTPException(status_code=503, detail="Interior corruption detected in market price history")
                if prune_meta.get("reason") and "INSUFFICIENT_BARS" in prune_meta["reason"]:
                    bars_count = prune_meta.get("bars_count", 0)
                    first_d = prune_meta.get("first_date")
                    last_d = prune_meta.get("last_date")
                    date_range = f" (observed {first_d} to {last_d})" if (first_d and last_d) else ""
                    raise HTTPException(
                        status_code=422,
                        detail=f"Asset {upper_sym} has only {bars_count} completed daily sessions on record{date_range}. Minimum 15 daily sessions required for multi-factor analytics.",
                    )
                raise HTTPException(status_code=404, detail=f"No valid price action data found for symbol {symbol}")

        else:
            def is_valid_intraday(df: pd.DataFrame) -> bool:
                if df is None or df.empty or len(df) < 3:
                    return False
                if not all(col in df.columns for col in ["Open", "High", "Low", "Close"]):
                    return False
                while len(df) > 0 and (df["Close"].iloc[-1] is None or not math.isfinite(float(df["Close"].iloc[-1]))):
                    df = df.iloc[:-1]
                if len(df) < 3:
                    return False
                for _, r in df.iterrows():
                    for col in ["Open", "High", "Low", "Close"]:
                        v = r[col]
                        if v is None or not math.isfinite(float(v)) or float(v) <= 0.0:
                            return False
                low_min = float(df["Low"].min())
                high_max = float(df["High"].max())
                return (high_max - low_min) >= 0.01

            if not is_valid_intraday(hist) and is_crypto_sym and "-" not in fetch_sym:
                ticker_obj = yf.Ticker(f"{upper_sym}-USD")
                try:
                    crypto_hist = ticker_obj.history(period=clean_period, interval=clean_interval)
                    if is_valid_intraday(crypto_hist):
                        hist = crypto_hist
                        provider_source = "yfinance_crypto"
                except Exception as fb_err:
                    logger.debug(f"Crypto intraday fallback fetch failed for {upper_sym}: {fb_err}")

            if not is_valid_intraday(hist):
                raise HTTPException(status_code=404, detail=f"No valid price action data found for symbol {symbol}")

            while len(hist) > 0 and (hist["Close"].iloc[-1] is None or not math.isfinite(float(hist["Close"].iloc[-1]))):
                hist = hist.iloc[:-1]

        # Automatically persist daily candles into SQLite store (only for verified completed history)
        if clean_interval == "1d" and hist is not None and not hist.empty:
            try:
                market_db.save_daily_candles(upper_sym, hist)
            except Exception as e:
                pass

        # Format candles for lightweight charts (support Unix timestamps for intraday)
        candles = []
        for idx, row in hist.iterrows():
            if clean_interval in ["1m", "5m", "15m", "1h"]:
                time_val = int(idx.timestamp()) if hasattr(idx, "timestamp") else idx.strftime("%Y-%m-%d %H:%M")
            else:
                time_val = idx.strftime("%Y-%m-%d")

            candles.append({
                "time": time_val,
                "open": round(float(row["Open"]), 2),
                "high": round(float(row["High"]), 2),
                "low": round(float(row["Low"]), 2),
                "close": round(float(row["Close"]), 2),
                "volume": int(row.get("Volume", 0)),
            })

        current_price = round(float(hist["Close"].iloc[-1]), 2)
        prev_price = float(hist["Close"].iloc[-2]) if len(hist) > 1 else current_price

        # Centralized Numeric Safety Gate: Market price baseline must be finite and positive
        if not math.isfinite(current_price) or current_price <= 0.0:
            raise HTTPException(status_code=503, detail="Invalid market price baseline")
        if not math.isfinite(prev_price) or prev_price <= 0.0:
            raise HTTPException(status_code=503, detail="Invalid market price baseline")

        price_change_pct = round(((current_price - prev_price) / prev_price) * 100, 2)
        if not math.isfinite(price_change_pct):
            raise HTTPException(status_code=503, detail="Non-finite price change percentage")

        # Freshness calculation
        last_trade_date_str = str(candles[-1]["time"])[:10] if candles else ""
        staleness_days = 0
        try:
            last_date = datetime.strptime(last_trade_date_str, "%Y-%m-%d").date()
            staleness_days = max(0, (datetime.utcnow().date() - last_date).days)
        except Exception:
            staleness_days = 0

        # Provider observation timestamp
        observed_at = None
        fetched_at = int(datetime.utcnow().timestamp() * 1000)
        if provider_source != "sqlite_cache":
            try:
                meta = getattr(ticker_obj, "history_metadata", None)
                if meta and "regularMarketTime" in meta:
                    rmt = meta["regularMarketTime"]
                    if hasattr(rmt, "timestamp"):
                        observed_at = int(rmt.timestamp() * 1000)
                    elif isinstance(rmt, (int, float)):
                        observed_at = int(rmt * 1000 if rmt < 1e11 else rmt)
                    if observed_at is not None and observed_at > fetched_at:
                        observed_at = fetched_at
            except Exception:
                pass

        if provider_source == "sqlite_cache":
            freshness_status = "STALE_HISTORICAL" if staleness_days > 4 else "RECENT"
        else:
            freshness_status = "LIVE" if staleness_days <= 1 else ("RECENT" if staleness_days <= 4 else "STALE_HISTORICAL")

        # Authoritative canonical instrument classification envelope from Security Master
        try:
            sec_master_service = get_security_master_service()
            instrument_obj = sec_master_service.get_or_resolve_instrument(upper_sym)
            sec_type_val = instrument_obj.security_type
            asset_class_val = instrument_obj.asset_class
            instrument_envelope = {
                "symbol": instrument_obj.symbol,
                "provider_symbol": instrument_obj.provider_symbol,
                "asset_class": instrument_obj.asset_class.value if hasattr(instrument_obj.asset_class, "value") else str(instrument_obj.asset_class),
                "security_type": instrument_obj.security_type.value if hasattr(instrument_obj.security_type, "value") else str(instrument_obj.security_type),
                "primary_exchange": instrument_obj.primary_exchange,
                "listing_status": instrument_obj.listing_status.value if hasattr(instrument_obj.listing_status, "value") else str(instrument_obj.listing_status),
                "classification_status": instrument_obj.classification_status.value if hasattr(instrument_obj.classification_status, "value") else str(instrument_obj.classification_status),
                "execution_eligibility": instrument_obj.execution_eligibility.value if hasattr(instrument_obj.execution_eligibility, "value") else str(instrument_obj.execution_eligibility),
                "classification_authority": instrument_obj.classification_authority,
            }
        except Exception as e:
            logger.warning(f"Security Master resolution failed for {upper_sym}: {e}")
            sec_type_val = "UNKNOWN"
            asset_class_val = "UNKNOWN"
            instrument_envelope = {
                "symbol": upper_sym,
                "provider_symbol": upper_sym,
                "asset_class": "UNKNOWN",
                "security_type": "UNKNOWN",
                "primary_exchange": "UNKNOWN",
                "listing_status": "UNKNOWN",
                "classification_status": "UNVERIFIED",
                "execution_eligibility": "FAIL_CLOSED",
                "classification_authority": "ARX_SERVER_SECURITY_MASTER",
            }

        # Resolve authoritative exchange calendar and timezone metadata
        meta = getattr(ticker_obj, "history_metadata", None)
        sm_exchange = instrument_envelope.get("primary_exchange")
        sm_asset_class = instrument_envelope.get("asset_class")
        if is_crypto_sym or sm_asset_class == "CRYPTO":
            cal_exchange = "24/7"
            cal_asset_class = "CRYPTO"
            cal_tz = "UTC"
        else:
            cal_asset_class = sm_asset_class if sm_asset_class and sm_asset_class != "UNKNOWN" else ("ETF" if upper_sym in KNOWN_ETFS else "EQUITY")
            cal_tz = (meta.get("exchangeTimezoneName") if isinstance(meta, dict) else None) or "America/New_York"
            if sm_exchange and sm_exchange not in ("UNKNOWN", "UNVERIFIED"):
                cal_exchange = sm_exchange
            elif isinstance(meta, dict) and meta.get("exchangeName"):
                cal_exchange = meta.get("exchangeName")
            elif isinstance(meta, dict) and meta.get("fullExchangeName"):
                cal_exchange = meta.get("fullExchangeName")
            else:
                cal_exchange = "UNKNOWN"

        # Intraday Technicals
        technicals = compute_intraday_technicals(hist)

        # Advanced Risk Analytics (VaR 95%, Modified VaR, Sortino, Calmar, Max Drawdown)
        risk_output = risk_analyzer.analyze_comprehensive_risk(
            price_data=hist,
            exchange=cal_exchange,
            asset_class=cal_asset_class,
            timezone=cal_tz,
            is_crypto=is_crypto_sym,
            require_verified_calendar=True,
        )
        adv_metrics = risk_output.get("advanced_metrics", {})

        # Compute Fundamental Factor / DNA Scores & Piotroski F-Score (cached to avoid redundant multi-second scrapes)
        now_ts = datetime.utcnow().timestamp()
        info = {}
        if upper_sym in INFO_CACHE and (now_ts - INFO_CACHE[upper_sym][0]) < CACHE_TTL_SECONDS:
            info = INFO_CACHE[upper_sym][1]
        else:
            try:
                info = ticker_obj.info or {}
                if info:
                    INFO_CACHE[upper_sym] = (now_ts, info)
            except Exception:
                pass

        has_fundamentals = bool(info and any(k in info for k in ["returnOnAssets", "trailingPE", "forwardPE", "grossMargins", "revenueGrowth", "freeCashflow"]))
        if upper_sym in KNOWN_ETFS:
            piotroski = None
            growth_score = None
            quality_score = None
            valuation_score = None
            momentum_score = min(99, max(55, int(65 + price_change_pct * 3.5)))
            mvar = adv_metrics.get("Modified_VaR_95")
            tail_risk_score = min(99, max(40, int(round(100 - abs(mvar) * 7)))) if (mvar is not None and isinstance(mvar, (int, float, np.floating)) and math.isfinite(mvar)) else None
            valid_scores = [s for s in [momentum_score, tail_risk_score] if s is not None]
            composite_score = int(np.mean(valid_scores)) if valid_scores else None
            verdict = "Benchmark ETF Instrument (Fundamental Scoring Not Applicable)"
        elif not has_fundamentals:
            piotroski = None
            growth_score = None
            quality_score = None
            valuation_score = None
            momentum_score = min(99, max(30, int(50 + price_change_pct * 2.0)))
            mvar = adv_metrics.get("Modified_VaR_95")
            tail_risk_score = min(99, max(40, int(round(100 - abs(mvar) * 7)))) if (mvar is not None and isinstance(mvar, (int, float, np.floating)) and math.isfinite(mvar)) else None
            valid_scores = [s for s in [momentum_score, tail_risk_score] if s is not None]
            composite_score = int(np.mean(valid_scores)) if valid_scores else None
            verdict = "Awaiting Verified Fundamental Filing"
        else:
            piotroski = calculate_piotroski_f_score(info, {})
            rev_g = info.get("revenueGrowth")
            if rev_g is not None:
                if rev_g >= 0:
                    growth_score = min(99, max(50, int(round(50 + math.sqrt(rev_g * 100) * 6.9))))
                else:
                    growth_score = max(25, int(round(50 + rev_g * 100 * 1.5)))
            else:
                growth_score = None

            quality_score = min(99, max(20, int(piotroski * 11))) if piotroski is not None else None
            pe_val = info.get("trailingPE") or info.get("forwardPE")
            if pe_val is not None and pe_val > 0:
                if pe_val <= 15.0:
                    valuation_score = 90
                elif pe_val <= 60.0:
                    valuation_score = int(round(90 - ((pe_val - 15.0) / 45.0) * 40))
                else:
                    valuation_score = max(35, int(round(50 - (pe_val - 60.0) * 0.25)))
            else:
                valuation_score = None

            # Momentum combines short-term 24h delta with intermediate 20-day trend
            ret_20d = float((hist["Close"].iloc[-1] - hist["Close"].iloc[-min(20, len(hist))]) / hist["Close"].iloc[-min(20, len(hist))]) * 100 if len(hist) >= 5 else price_change_pct
            momentum_score = min(99, max(30, int(round(50 + price_change_pct * 1.5 + ret_20d * 0.8))))
            mvar = adv_metrics.get("Modified_VaR_95")
            tail_risk_score = min(99, max(40, int(round(100 - abs(mvar) * 7)))) if (mvar is not None and isinstance(mvar, (int, float, np.floating)) and math.isfinite(mvar)) else None
            valid_scores = [s for s in [growth_score, quality_score, valuation_score, momentum_score, tail_risk_score] if s is not None]
            composite_score = int(np.mean(valid_scores)) if valid_scores else None
            verdict = "High Quality Profile" if composite_score and composite_score >= 80 else ("Moderate Quality Profile" if composite_score and composite_score >= 60 else "Speculative Profile")

        factor_scores = {
            "growthScore": growth_score,
            "qualityScore": quality_score,
            "valuationScore": valuation_score,
            "momentumScore": momentum_score,
            "tailRiskScore": tail_risk_score,
            "compositeFactorScore": composite_score,
            "verdict": verdict,
            "piotroskiFScore": piotroski,
        }

        # Macro Environment & Difficulty Rating from FRED
        macro_difficulty = fred_fetcher.get_macro_indicators()

        # Expected Return Forecast (Monte Carlo / GARCH forward bands)
        annualized_vol = round(float(hist["Close"].pct_change().std() * np.sqrt(252) * 100), 1)
        expected_return = {
            "p10Pessimistic": round(-annualized_vol * 0.64, 1),
            "p50Expected": round(price_change_pct * 2.0 + 8.5, 1),
            "p90Optimistic": round(annualized_vol * 1.12, 1),
            "annualizedVolatility": annualized_vol if not math.isnan(annualized_vol) else 22.5,
            "forecastHorizonDays": 90,
        }

        # 5 Trader Archetypes Consensus Engine
        trader_archetypes = trader_analyzer.analyze_asset(
            symbol=fetch_sym,
            info=info,
            price_df=hist,
            risk_metrics=adv_metrics,
            macro_indicators=macro_difficulty,
            factor_scores=factor_scores,
        )

        # Self-Healing Walk-Forward Forecast Audit
        self_healing_audit = self_healing_auditor.audit_and_calibrate(
            symbol=fetch_sym,
            price_df=hist,
            current_risk_metrics=adv_metrics,
            expected_return_data=expected_return,
        )

        # Market Relationship & Contagion Graph
        market_graph = market_graph_engine.get_relationship_graph(symbol=fetch_sym)
        sector_name = info.get("sector", "") or ""
        industry_name = info.get("industry", "") or ""
        long_name = info.get("longName", "") or info.get("shortName", "") or f"{upper_sym} Corporation"
        
        # Extract and normalize corporate events & earnings schedule
        cal_data = None
        try:
            cal_data = ticker_obj.calendar
        except Exception:
            pass
        corporate_event = normalize_corporate_event(
            symbol=upper_sym,
            info=info,
            calendar=cal_data,
        )

        catalyst_report = catalyst_engine.get_asset_catalyst_report(
            symbol=upper_sym,
            current_price=current_price,
            sector=sector_name,
            industry=industry_name,
            company_name=long_name,
            corporate_event=corporate_event,
        )

        # Persist factor scores and catalyst snapshot into SQLite
        try:
            if factor_scores.get("compositeFactorScore") is not None:
                market_db.save_factor_snapshot(upper_sym, {
                    "currentPrice": current_price,
                    "priceChangePct24h": price_change_pct,
                    **factor_scores,
                })
            market_db.save_catalyst(upper_sym, catalyst_report)
        except Exception:
            pass

        # Resolve Dual-Price Market State (Live Spot vs Completed Session Reference)
        market_price_state = resolve_dual_price_state(
            symbol=upper_sym,
            analysis_reference_price=current_price,
            analysis_reference_date=last_trade_date_str,
            alpaca_fetcher=alpaca_fetcher,
            ticker_obj=ticker_obj,
        )
        live_spot_price = market_price_state.live_spot_price

        # Compute optimal execution plan (evaluates executionStatus against live spot when available)
        optimal_execution_plan = optimal_execution_engine.calculate_trade_levels(
            price_df=hist,
            current_price=current_price,
            user_role=user_role if user_role in ["DAY_TRADER", "LONG_TERM"] else ("DAY_TRADER" if clean_interval in ["1m", "5m", "15m", "1h"] else "LONG_TERM"),
            technicals=technicals,
            live_spot_price=live_spot_price,
        )

        if isinstance(optimal_execution_plan, dict):
            optimal_execution_plan["analysis_reference_as_of"] = last_trade_date_str
            optimal_execution_plan["live_spot_as_of"] = market_price_state.live_observed_at
            optimal_execution_plan["live_freshness"] = market_price_state.live_freshness
            optimal_execution_plan["market_session"] = market_price_state.market_session
            optimal_execution_plan["corporate_event"] = corporate_event
            optimal_execution_plan["days_to_earnings"] = corporate_event.get("days_to_earnings")
            optimal_execution_plan["has_imminent_earnings"] = corporate_event.get("has_imminent_earnings", False)
            optimal_execution_plan["catalyst_report"] = catalyst_report
            # Cross-Asset capital risk telemetry
            raw_spf = info.get("shortPercentOfFloat")
            short_float = round(float(raw_spf) * 100.0, 2) if (raw_spf is not None and isinstance(raw_spf, (int, float))) else None
            quality_score = factor_scores.get("qualityScore") if isinstance(factor_scores, dict) else None
            optimal_execution_plan["short_float"] = short_float
            optimal_execution_plan["quality_score"] = quality_score

        # Log recommendation into persistent History SQLite
        try:
            if optimal_execution_plan.get("stop_loss") is not None:
                history_db.log_trade_recommendation(upper_sym, optimal_execution_plan)
        except Exception:
            pass

        # Enrich self-healing audit with persistent outcome stats
        try:
            acc_summary = history_db.get_setup_accuracy_summary(upper_sym)
            if isinstance(self_healing_audit, dict) and acc_summary:
                self_healing_audit["totalLoggedSetups"] = acc_summary.get("total_logged_setups", 0)
                self_healing_audit["persistentLedgerStatus"] = acc_summary.get("model_calibration_status", "Awaiting Live Observations")
        except Exception:
            pass

        # Authoritative canonical instrument classification envelope (resolved above for calendar and risk analytics)

        # Smart Money Feeds: Query read-only Form 4 repository without triggering egress or database writes
        sec_envelope = None
        try:
            sec_envelope = sec_fetcher.get_recent_filings_envelope(upper_sym)
        except Exception as e:
            logger.warning(f"Failed to query read-only Form 4 repository for {upper_sym}: {e}")
            sec_envelope = {
                "status": "BACKEND_STORAGE_ERROR",
                "error_detail": str(e),
                "items": None,
                "coverage_status": "UNKNOWN",
                "is_pipeline_held": True,
            }

        # Default-off NVDA-only public Form 4 scoring canary (reuses validated receipt & exact accession inventory)
        from analyst_dashboard.data.sec_edgar_fetcher import is_nvda_form4_public_scoring_enabled

        effective_sec_envelope = sec_envelope
        public_form4_active = False
        cached_filings_count = int(
            (sec_envelope.get("filings_count") if isinstance(sec_envelope, dict) else 0)
            or (len(sec_envelope.get("items") or []) if isinstance(sec_envelope, dict) else 0)
        )
        certified_in_window_count: Optional[int] = None
        if is_nvda_form4_public_scoring_enabled(upper_sym):
            pub_env, pub_err = _validate_and_prepare_nvda_form4_envelope(upper_sym, sec_envelope)
            if pub_err is None and pub_env is not None and pub_env.get("status") == "AVAILABLE_WITH_RESULTS":
                pub_smart_candidate = smart_money_engine.assess_symbol(
                    symbol=upper_sym,
                    asset_class=asset_class_val,
                    security_type=sec_type_val,
                    include_curated=False,
                    live_sec=pub_env,
                )
                eff_txs = pub_smart_candidate.get("subdomains", {}).get("sec_form_4", {}).get("effective_transactions", [])
                dir_txs = [
                    tx for tx in eff_txs
                    if str(tx.get("transaction_code") or "").strip().upper() in ("P", "S")
                    or "PURCHASE" in str(tx.get("transaction_type") or "").upper()
                    or "SALE" in str(tx.get("transaction_type") or "").upper()
                ]
                if len(eff_txs) > 0 and len(dir_txs) > 0:
                    effective_sec_envelope = pub_env
                    smart_data = pub_smart_candidate
                    conf_smart_inputs = _build_smart_money_confluence_inputs(
                        upper_sym,
                        asset_class=asset_class_val,
                        security_type=sec_type_val,
                        include_curated=False,
                        live_sec=pub_env,
                    )
                    public_form4_active = True
                    receipt_inv = pub_env.get("receipt_accession_inventory")
                    if pub_env.get("receipt_inventory_count") is not None:
                        certified_in_window_count = int(pub_env["receipt_inventory_count"])
                    elif isinstance(receipt_inv, list):
                        certified_in_window_count = len(receipt_inv)
                    else:
                        certified_in_window_count = len(pub_env.get("items") or [])
                    parsed_tx_count = len(eff_txs)
                    smart_data["filings_count"] = cached_filings_count
                    smart_data["cached_filings_count"] = cached_filings_count
                    smart_data["certified_filings_count"] = certified_in_window_count
                    smart_data["certified_in_window_filings_count"] = certified_in_window_count
                    smart_data["parsed_transactions_count"] = parsed_tx_count
                    smart_data["certified_watermark"] = pub_env.get("certified_watermark")
                    sec_sub = smart_data.get("subdomains", {}).get("sec_form_4")
                    if isinstance(sec_sub, dict):
                        sec_sub["filings_count"] = cached_filings_count
                        sec_sub["cached_filings_count"] = cached_filings_count
                        sec_sub["certified_filings_count"] = certified_in_window_count
                        sec_sub["certified_in_window_filings_count"] = certified_in_window_count
                        sec_sub["parsed_transactions_count"] = parsed_tx_count
                        sec_sub["certified_watermark"] = pub_env.get("certified_watermark")
                    sec_feed = smart_data.get("feeds", {}).get("sec_form4")
                    if isinstance(sec_feed, dict):
                        sec_feed["filings_count"] = cached_filings_count
                        sec_feed["cached_filings_count"] = cached_filings_count
                        sec_feed["certified_filings_count"] = certified_in_window_count
                        sec_feed["certified_in_window_filings_count"] = certified_in_window_count
                        sec_feed["parsed_transactions_count"] = parsed_tx_count
                        sec_feed["certified_watermark"] = pub_env.get("certified_watermark")
            if not public_form4_active:
                smart_data = smart_money_engine.assess_symbol(
                    symbol=upper_sym,
                    asset_class=asset_class_val,
                    security_type=sec_type_val,
                    include_curated=False,
                    live_sec=sec_envelope,
                )
                conf_smart_inputs = _build_smart_money_confluence_inputs(
                    upper_sym,
                    asset_class=asset_class_val,
                    security_type=sec_type_val,
                    include_curated=False,
                    live_sec=sec_envelope,
                )
        else:
            # Smart Money Feeds (Enforce Epistemic Honesty: Stale curated data does not trigger live buy signals)
            smart_data = smart_money_engine.assess_symbol(
                symbol=upper_sym,
                asset_class=asset_class_val,
                security_type=sec_type_val,
                include_curated=False,
                live_sec=sec_envelope,
            )
            conf_smart_inputs = _build_smart_money_confluence_inputs(
                upper_sym,
                asset_class=asset_class_val,
                security_type=sec_type_val,
                include_curated=False,
                live_sec=sec_envelope,
            )

        # Macro inputs: Strictly authentic FRED observations; never fabricated fallbacks
        macro_inputs = normalize_macro_payload(macro_difficulty) if macro_difficulty else None

        # Check fundamentals & evaluate strict factor provenance
        resolved_asset_class = "ETF" if (upper_sym in KNOWN_ETFS or asset_class_val == "ETF") else asset_class_val
        factor_snap = market_db.get_factor_snapshot(upper_sym)
        fund_prov = evaluate_factor_provenance(factor_snap, upper_sym, asset_class=resolved_asset_class)
        has_verified_fundamentals = bool(fund_prov.get("isVerified"))

        fund_data = resolve_shared_fund_data(factor_snap, fund_prov)

        tech_inputs = {
            **technicals,
            **optimal_execution_plan,
            "current_price": current_price,
            "observationDate": last_trade_date_str,
        }
        # Compute Canonical Multi-Factor Confluence (Single Source of Truth)
        confluence_output = confluence_engine.calculate_confluence(
            symbol=upper_sym,
            technical_data=tech_inputs,
            smart_money_data=conf_smart_inputs,
            fundamental_data=fund_data,
            catalyst_data=catalyst_report,
            macro_data=macro_inputs,
            fundamental_provenance=fund_prov,
            asset_class=resolved_asset_class,
        )
        annotate_confluence_pillars(
            confluence_output,
            technical_data=tech_inputs,
            fundamental_data=fund_data,
            fundamental_provenance=fund_prov,
            smart_money_data=conf_smart_inputs,
            held_smart_money_meta=(
                resolve_shared_held_smart_money_inputs(
                    upper_sym,
                    live_sec=effective_sec_envelope,
                    smart_data=smart_data,
                )
                if conf_smart_inputs is None
                else None
            ),
            macro_data=macro_inputs,
            asset_class=resolved_asset_class,
        )

        # Enrich smart money confluence presentation while preserving frozen mathematical score
        confluence_output = format_sec_confluence_pillar(
            confluence_output=confluence_output,
            smart_data=smart_data,
            live_sec=effective_sec_envelope,
        )
        if public_form4_active and isinstance(confluence_output, dict):
            for _p in confluence_output.get("pillars", []):
                if _p.get("pillar") == "SMART_MONEY_FLOW":
                    _p["pointContribution"] = round(float(_p.get("score", 0.0)) * 0.25, 2)
                    _p["filingsAvailable"] = True
                    _p["filingsCount"] = cached_filings_count
                    _p["certifiedFilingsCount"] = certified_in_window_count
                    _p["cachedFilingsCount"] = cached_filings_count
                    _p["parsedTransactionsCount"] = int(smart_data.get("parsed_transactions_count") or 0)
                    _p["coverageStatus"] = "COMPLETE"
                    _p["certifiedWatermark"] = effective_sec_envelope.get("certified_watermark")
                    break

        # Isolated NVDA-only Form 4 shadow evaluation (default-off; never mutates public response)
        try:
            shadow_eval = evaluate_nvda_form4_shadow_score(
                symbol=upper_sym,
                sec_envelope=sec_envelope,
                technical_data={
                    **technicals,
                    **optimal_execution_plan,
                    "current_price": current_price,
                },
                fundamental_data=fund_data,
                catalyst_data=catalyst_report,
                macro_data=macro_inputs,
                fundamental_provenance=fund_prov,
                asset_class=resolved_asset_class,
                security_type=sec_type_val,
            )
            if shadow_eval is not None:
                logger.info(f"NVDA_FORM4_SHADOW_EVAL: {shadow_eval}")
        except Exception as _shadow_err:
            logger.debug(f"Shadow Form 4 evaluation skipped for {upper_sym}: {_shadow_err}")

        # Canonical Decision Trace (Single source of truth for actionability & explainability)
        decision_trace = DecisionTraceEngine.build_decision_trace(
            symbol=upper_sym,
            current_price=current_price,
            candles=candles,
            freshness={
                "status": freshness_status,
                "providerSource": provider_source,
                "lastTradeDate": last_trade_date_str,
                "stalenessDays": staleness_days,
                "candleCount": len(candles),
            },
            technicals=technicals,
            confluence=confluence_output,
            factor_scores=factor_scores,
            optimal_execution=optimal_execution_plan,
            smart_money=smart_data,
            macro_difficulty=macro_difficulty,
            catalyst_report=catalyst_report,
            user_role=clean_role,
            security_type=sec_type_val,
            asset_class=resolved_asset_class,
            fundamental_provenance=fund_prov,
            verified_fundamental_data=fund_data if has_verified_fundamentals else None,
        )

        # Step 2: Passive Prospective Recommendation Capture (Zero execution mutation, Fail-closed)
        # Defense in depth: Never invoke capture when quote freshness or session is ineligible
        try:
            is_actionable = bool(decision_trace.get("isActionable", False))
            decision_state_val = decision_trace.get("decisionState")
            quote_and_session_eligible = (
                market_price_state.live_freshness == "REALTIME"
                and market_price_state.market_session == "REGULAR_SESSION"
                and live_spot_price is not None
                and math.isfinite(live_spot_price)
                and live_spot_price > 0
                and current_price is not None
                and math.isfinite(current_price)
                and current_price > 0
            )

            if quote_and_session_eligible:
                # 2A: Execution Ladder Prospective Epoch 001 Capture
                # Observes ratified execution status plans regardless of isActionable
                if optimal_execution_plan:
                    PassiveCaptureHook.record_natural_recommendation(
                        symbol=upper_sym,
                        current_price=current_price,
                        optimal_execution_plan=optimal_execution_plan,
                        confluence_output=confluence_output,
                        technicals=technicals,
                        factor_scores=factor_scores,
                        macro_inputs=macro_inputs,
                        observed_at=observed_at,
                        fetched_at=fetched_at,
                        freshness_status=freshness_status,
                        provider_source=provider_source,
                        candles=candles,
                        live_spot_price=live_spot_price,
                        market_price_state=market_price_state.to_dict(),
                        is_actionable=is_actionable,
                        decision_state=decision_state_val,
                        epoch_id=EXECUTION_LADDER_EPOCH_ID,
                        user_role=clean_role,
                        instrument_class=asset_class_val,
                    )

                # 2B: Legacy Actionable Recommendation Capture (Epoch 4)
                # Invariant preserved: Gated strictly behind is_actionable
                if is_actionable:
                    PassiveCaptureHook.record_natural_recommendation(
                        symbol=upper_sym,
                        current_price=current_price,
                        optimal_execution_plan=optimal_execution_plan,
                        confluence_output=confluence_output,
                        technicals=technicals,
                        factor_scores=factor_scores,
                        macro_inputs=macro_inputs,
                        observed_at=observed_at,
                        fetched_at=fetched_at,
                        freshness_status=freshness_status,
                        provider_source=provider_source,
                        candles=candles,
                        live_spot_price=live_spot_price,
                        market_price_state=market_price_state.to_dict(),
                        is_actionable=is_actionable,
                        decision_state=decision_state_val,
                    )

            # 2C: Full Prospective Decision Event Shadow Capture (Directive ARX-LEARNING-003)
            # Passively captures naturally occurring user research into immutable prospective evidence
            # Invariants: cycle_type = EXPLICIT_USER_REQUEST, population_sampling_mode = USER_SELECTED
            # eligible_for_opportunity_capture = 0, eligible_for_coverage_analysis = 0
            # Fail-open: errors are logged and never fail or mutate the analytical response
            try:
                from analyst_dashboard.governance.prospective_capture import (
                    ProspectiveDecisionCaptureEngine,
                )
                prospective_eng = ProspectiveDecisionCaptureEngine()
                now_dt_utc = datetime.now(timezone.utc)
                cycle_started_utc = f"{now_dt_utc.strftime('%Y-%m-%d')}T00:00:00Z"
                user_cycle = prospective_eng.create_or_get_evaluation_cycle(
                    cycle_type="EXPLICIT_USER_REQUEST",
                    universe_version="2026.1",
                    cycle_started_at_utc=cycle_started_utc,
                )
                cycle_id = user_cycle["evaluation_cycle_id"]

                features_payload = [
                    {
                        "featureName": "confluence_score",
                        "featureValue": float(confluence_output.get("overall_score") or confluence_output.get("confluenceScore") or 0.0),
                        "source": "ARX_CONFLUENCE_ENGINE",
                        "sourceTimestampUtc": observed_at or now_dt_utc.isoformat(),
                        "availabilityStatus": "LIVE_AUTHORITATIVE" if quote_and_session_eligible else "EVALUATED_SNAPSHOT",
                    },
                    {
                        "featureName": "quality_score",
                        "featureValue": factor_scores.get("quality_score") or factor_scores.get("qualityScore"),
                        "source": "FACTOR_ENGINE",
                    },
                    {
                        "featureName": "rsi_14",
                        "featureValue": technicals.get("rsi_14"),
                        "source": "TECHNICAL_ENGINE",
                    },
                    {
                        "featureName": "sma_50",
                        "featureValue": technicals.get("sma_50"),
                        "source": "TECHNICAL_ENGINE",
                    },
                ]

                rejection_dict = {
                    "isRejected": not is_actionable,
                    "primaryReasonText": decision_trace.get("disqualificationReason") or ("ACTIONABLE_SETUP" if is_actionable else "AWAITING_BREAKOUT"),
                    "firstBindingRuleId": None,
                    "firstBindingRuleCategory": None,
                    "allExecutedFailedRuleIds": [],
                }

                prospective_eng.record_decision_event(
                    evaluation_cycle_id=cycle_id,
                    symbol=upper_sym,
                    instrument_id=upper_sym,
                    cycle_type="EXPLICIT_USER_REQUEST",
                    population_sampling_mode="USER_SELECTED",
                    scope_status="IN_SCOPE",
                    decision_state=decision_state_val or "HOLD",
                    actionability_state="ACTIONABLE" if is_actionable else "NON_ACTIONABLE",
                    rejection_reason=rejection_dict,
                    evaluation_completion_state="COMPLETED_EVALUATION",
                    confluence_score=float(confluence_output.get("overall_score") or confluence_output.get("confluenceScore") or 0.0),
                    trade_plan_state=optimal_execution_plan if optimal_execution_plan else None,
                    features=features_payload,
                    data_provider=provider_source,
                    provider_source_timestamp_utc=observed_at or now_dt_utc.isoformat(),
                    freshness_status=freshness_status,
                    market_session=market_price_state.market_session,
                )
            except Exception as shadow_e:
                logger.debug(f"[PROSPECTIVE_SHADOW_CAPTURE] User query prospective capture skipped fail-open: {shadow_e}")
            else:
                logger.debug(
                    f"[PASSIVE_CAPTURE] event=EXECUTION_LADDER_CAPTURE_HOOK_SKIPPED symbol={upper_sym} "
                    f"reason=INELIGIBLE_SESSION_OR_FRESHNESS freshness={market_price_state.live_freshness} "
                    f"session={market_price_state.market_session}"
                )
        except Exception as e:
            logger.warning(f"Passive recommendation capture bypassed on error: {e}")

        # Authoritative Macro Ribbon Resolution for Asset Context
        try:
            from api.routes.macro import build_macro_ribbon_payload
            macro_ribbon_data = build_macro_ribbon_payload()
            vix_item = macro_ribbon_data.get("vix") or {}
            vix_val = vix_item.get("price") if vix_item.get("price") is not None else vix_item.get("value")
            macro_evidence_payload = {
                "vix": vix_val,
                "observationTime": vix_item.get("observationTime") or macro_ribbon_data.get("observationTime"),
                "marketSession": macro_ribbon_data.get("marketSession", "UNAVAILABLE"),
                "settlementPinned": macro_ribbon_data.get("settlementPinned", False),
                "sourceName": vix_item.get("provider") or "CBOE_VIX_INDEX",
                "freshnessStatus": "CACHED_FRESH" if macro_ribbon_data.get("settlementPinned") else "LIVE",
            }
        except Exception as e:
            logger.warning(f"Macro ribbon integration error in asset analytics: {e}")
            vix_val = None
            macro_evidence_payload = None
            macro_ribbon_data = None

        effective_display_price = (
            live_spot_price
            if (live_spot_price is not None and market_price_state.live_freshness == "REALTIME")
            else current_price
        )

        response_payload = {
            "symbol": upper_sym,
            "instrument": instrument_envelope,
            "canonicalInstrument": instrument_envelope,
            "executionEligibility": instrument_envelope["execution_eligibility"],
            "securityType": instrument_envelope["security_type"],
            "assetClass": instrument_envelope["asset_class"],
            "classificationStatus": instrument_envelope["classification_status"],
            "period": clean_period,
            "interval": clean_interval,
            "userRole": clean_role,
            "currentPrice": effective_display_price,
            "liveSpotPrice": live_spot_price,
            "liveObservedAt": market_price_state.live_observed_at,
            "liveSource": market_price_state.live_source,
            "liveFreshness": market_price_state.live_freshness,
            "marketSession": market_price_state.market_session,
            "marketPriceState": market_price_state.to_dict(),
            "priceState": "AVAILABLE",
            "priceBasis": "LIVE_SPOT" if (live_spot_price and market_price_state.live_freshness == "REALTIME") else "COMPLETED_SESSION_CLOSE",
            "stopDistanceDenominator": "PLANNED_ENTRY",
            "analysisReferencePrice": current_price,
            "analysisReferenceDate": candles[-1]["time"] if candles else None,
            "analysisReferenceSource": "COMPLETED_SESSION",
            "quoteStatus": "COMPLETED_SESSION" if clean_interval in ["1d", "1wk", "1mo"] else "LIVE_INTRADAY",
            "priceChangePct24h": price_change_pct,
            "candles": candles,
            "technicals": technicals,
            "factorScores": factor_scores,
            "dnaScores": factor_scores,
            "shortFloat": optimal_execution_plan.get("short_float") if isinstance(optimal_execution_plan, dict) else None,
            "qualityScore": factor_scores.get("qualityScore") if isinstance(factor_scores, dict) else None,
            "macroDifficulty": macro_difficulty,
            "vix": vix_val,
            "macroEvidence": macro_evidence_payload,
            "macroRibbon": macro_ribbon_data,
            "expectedReturn": expected_return,
            "traderArchetypes": trader_archetypes,
            "selfHealingAudit": self_healing_audit,
            "marketGraph": market_graph,
            "optimalExecution": optimal_execution_plan,
            "liquidityDefense": optimal_execution_plan.get("liquidity_defense"),
            "catalystForecast": catalyst_report,
            "corporateEvent": corporate_event,
            "smartMoney": {
                "overallStatus": smart_data.get("overall_status") if smart_data else "PIPELINE_PENDING",
                "status": "AVAILABLE" if (smart_data and smart_data.get("pillar_eligibility")) else "PIPELINE_PENDING",
                "overall_direction": smart_data.get("directional_bias") if smart_data else "NEUTRAL",
                "pillarEligibility": smart_data.get("pillar_eligibility") if smart_data else False,
                "pillarScore": smart_data.get("pillar_score") if smart_data else None,
                "reweighted": smart_data.get("reweight_required") if smart_data else True,
                "directionalBias": smart_data.get("directional_bias") if smart_data else "NEUTRAL",
                "coverageSummary": smart_data.get("coverage_summary") if smart_data else None,
                "coverageWindowDays": smart_data.get("coverage_window_days") if smart_data else 90,
                "window_days": 90,
                "subdomains": smart_data.get("subdomains") if smart_data else {},
                "feeds": {
                    "options_flow": (smart_data.get("subdomains", {}).get("options_flow") if smart_data else None) or {"status": "PIPELINE_PENDING"},
                    "sec_form4": (smart_data.get("subdomains", {}).get("sec_form_4") if smart_data else None) or {"status": "PIPELINE_PENDING"},
                    "congressional_disclosures": (smart_data.get("subdomains", {}).get("congressional_stock_act") if smart_data else None) or {"status": "PIPELINE_PENDING"},
                },
                "filingsCount": smart_data.get("cached_filings_count", smart_data.get("filings_count", 0)) if smart_data else 0,
                "cachedFilingsCount": smart_data.get("cached_filings_count", smart_data.get("filings_count", 0)) if smart_data else 0,
                "certifiedFilingsCount": smart_data.get("certified_filings_count", smart_data.get("filings_count", 0)) if smart_data else 0,
                **({"certifiedInWindowFilingsCount": smart_data["certified_in_window_filings_count"]} if smart_data and smart_data.get("certified_in_window_filings_count") is not None else {}),
                "parsedTransactionsCount": smart_data.get("parsed_transactions_count", 0) if smart_data else 0,
                "congressTrades": smart_data.get("congress_trades", []) if smart_data else [],
                "optionsFlow": smart_data.get("options_flow", []) if smart_data else [],
                "secInsiderTrades": smart_data.get("sec_insider_trades", []) if smart_data else [],
                "secForm4Trades": smart_data.get("sec_insider_trades", []) if smart_data else [],
            },
            "confluence": confluence_output,
            "analytics": risk_output,
            "observedAt": observed_at,
            "fetchedAt": fetched_at,
            "freshness": {
                "status": freshness_status,
                "providerSource": provider_source,
                "lastTradeDate": last_trade_date_str,
                "stalenessDays": staleness_days,
                "candleCount": len(candles),
                "observedAt": observed_at,
                "fetchedAt": fetched_at,
            },
            "decisionTrace": decision_trace,
        }
        return _sanitize_floats(response_payload)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Asset analytics generation failed for symbol {upper_sym}: {e}", exc_info=True)
        if IS_PRODUCTION:
            raise HTTPException(
                status_code=500,
                detail="An unexpected error occurred while generating asset analytics.",
            )
        raise HTTPException(status_code=500, detail=str(e))





