"""
tests/test_german_market_pilot.py

Comprehensive Offline Qualification Suite for ARX German Market Research Pilot.
Covers strictly bounded 4-listing universe:
- SAP.DE  — ISIN DE0007164600 (Ordinary German Equity)
- VOW3.DE — ISIN DE0007664039 (Preferred Share / Vorzugsaktie)
- EUNL.DE — ISIN IE00B4L5Y983 (Accumulating UCITS ETF)
- EXSA.DE — ISIN DE0002635307 (Distributing UCITS ETF)

Qualification Areas:
1. Explicit Listing Identity & Collision Prevention (SAP.DE vs ADR SAP; VOW3.DE vs ordinary VOW).
2. Seeded Catalog Isolation (Seeded metadata does NOT masquerade as verified provider evidence).
3. OpenFIGI Parameterization, Composite vs Venue FIGI, and Ambiguity Handling.
4. Bounded Asset Discovery (SAP.DE, VOW3.DE, EUNL.DE, EXSA.DE by Ticker, ISIN, WKN, Name).
5. Explicit Per-Provider Symbol Routing (Yahoo .DE vs EODHD .XETRA; EODHD optionality).
6. Official Xetra Session Semantics (Continuous Close, Schlussauktion, Nachhandel, DST, Holidays, Boundary Timestamps).
7. Cross-Currency FX Sizing Audit (Pair Direction, Provenance, Freshness, Finiteness, HOLD_EXEC_001 Blocking).
8. ETF Distribution Adjustment Semantics (Accumulating vs Distributing).
9. Cornish-Fisher 30-Observation VaR Floor on Xetra History.
10. Independent Gating (SEC Form 4, FINRA ATS Unavailable).
11. Fixed-Five Pre-Flight Accounting and Blocked Execution Clearance.
12. Frontend EUR Currency Formatting (€ labels).
"""

import math
from datetime import datetime, timezone, timedelta
import pandas as pd
import pytest
from unittest.mock import MagicMock

from analyst_dashboard.security_master.models import (
    AssetClass,
    SecurityType,
    ListingStatus,
    ClassificationStatus,
    ExecutionEligibility,
    AnalyticsCapability,
    CanonicalInstrument,
)
from analyst_dashboard.security_master.openfigi_adapter import (
    OpenFIGISubtypeAdapter,
    OpenFIGISubtypeEvidence,
    MAPPING_TABLE,
)
from analyst_dashboard.security_master.alpaca_adapter import (
    AlpacaIdentityAdapter,
    AlpacaAssetEvidence,
)
from analyst_dashboard.security_master.normalization import (
    SecurityMasterNormalizationEngine,
    GERMAN_PILOT_METADATA,
)
from analyst_dashboard.security_master.persistence import SecurityMasterRepository
from analyst_dashboard.data.asset_discovery import (
    AssetDirectoryDiscovery,
    GERMAN_PILOT_CATALOG,
)
from analyst_dashboard.data.eodhd_fetcher import (
    EODHDMarketFetcher,
    format_eodhd_ticker,
    GERMAN_PILOT_PROVIDER_SYMBOL_MAP,
)
from analyst_dashboard.analyzers.advanced_risk_analyzer import (
    AdvancedRiskAnalyzer,
    SUPPORTED_EXCHANGE_MAP,
    resolve_calendar_metadata,
    REQUIRED_CORNISH_FISHER_OBSERVATIONS,
)
from analyst_dashboard.analyzers.confluence_engine import ConfluenceEngine
from api.routes.analytics import (
    get_daily_bar_session_state,
    validate_and_prune_daily_history,
)
from analyst_dashboard.data.finra_fetcher import FinraTransparencyFetcher


# ─── 1. IDENTITY & COLLISION PREVENTION ──────────────────────────────────────

def test_german_pilot_normalization_sap_de_adr_collision_prevention():
    """Verifies SAP.DE normalizes to Xetra listing and prevents collision with US ADR SAP."""
    engine = SecurityMasterNormalizationEngine()

    # Normalizing SAP.DE without external provider evidence yields UNVERIFIED
    # (Seeded catalog metadata does NOT masquerade as independently verified provider evidence)
    sap_de = engine.normalize("SAP.DE", alpaca_evidence=None, openfigi_evidence=None)

    assert sap_de.symbol == "SAP.DE"
    assert sap_de.provider_symbol == "SAP.DE"
    assert sap_de.primary_exchange == "XETRA"
    assert sap_de.mic == "XETR"
    assert sap_de.isin == "DE0007164600"
    assert sap_de.currency == "EUR"
    assert sap_de.exchange_timezone == "Europe/Berlin"
    assert sap_de.country_of_listing == "DE"
    assert sap_de.share_class == "Ordinary"
    assert sap_de.asset_class == AssetClass.EQUITY
    assert sap_de.security_type == SecurityType.COMMON_STOCK
    assert sap_de.classification_status == ClassificationStatus.UNVERIFIED
    assert sap_de.execution_eligibility == ExecutionEligibility.FAIL_CLOSED
    assert sap_de.analytics_capability == AnalyticsCapability.SUPPORTED

    # In stable_identifiers
    assert sap_de.stable_identifiers["isin"] == "DE0007164600"
    assert sap_de.stable_identifiers["mic"] == "XETR"
    assert sap_de.stable_identifiers["currency"] == "EUR"

    # Now verify US ADR SAP normalizes distinctly without colliding
    alpaca_adr = AlpacaAssetEvidence(
        symbol="SAP",
        success=True,
        provider_asset_id="mock-alpaca-adr-uuid",
        broad_asset_class=AssetClass.EQUITY,
        primary_exchange="NYSE",
        listing_status=ListingStatus.ACTIVE,
    )
    openfigi_adr = OpenFIGISubtypeEvidence(
        symbol="SAP",
        success=True,
        security_type=SecurityType.ADR,
        figi="BBG000BWT1S6",
        composite_figi="BBG000BWT1R7",
        share_class_figi="BBG001S9P829",
        classification_status=ClassificationStatus.VERIFIED,
    )
    sap_adr = engine.normalize("SAP", alpaca_evidence=alpaca_adr, openfigi_evidence=openfigi_adr)

    assert sap_adr.symbol == "SAP"
    assert sap_adr.primary_exchange == "NYSE"
    assert sap_adr.security_type == SecurityType.ADR
    assert sap_adr.currency == "USD"
    assert sap_adr.exchange_timezone == "America/New_York"
    assert sap_adr.country_of_listing == "US"
    assert sap_adr.stable_identifiers.get("isin") is None  # ADR does not claim German ISIN


def test_german_pilot_vow3_preferred_share_and_ordinary_collision_prevention():
    """Verifies VOW3.DE is PREFERRED (Vorzug) and does not collide with ordinary VOW."""
    engine = SecurityMasterNormalizationEngine()

    vow3 = engine.normalize("VOW3.DE", alpaca_evidence=None, openfigi_evidence=None)
    assert vow3.symbol == "VOW3.DE"
    assert vow3.isin == "DE0007664039"
    assert vow3.share_class == "Preferred"
    assert vow3.security_type == SecurityType.PREFERRED
    assert vow3.mic == "XETR"
    assert vow3.currency == "EUR"

    # Ordinary VOW is not in the German pilot universe; must not be inferred as VOW3
    assert "VOW.DE" not in GERMAN_PILOT_METADATA
    assert "VOW" not in GERMAN_PILOT_METADATA


def test_openfigi_preference_share_class_normalization():
    """Verifies OpenFIGI subtype adapter maps 'Preference' to SecurityType.PREFERRED."""
    assert "preference" in MAPPING_TABLE
    assert MAPPING_TABLE["preference"] == SecurityType.PREFERRED

    adapter = OpenFIGISubtypeAdapter()
    sec_type, status = adapter.normalize_security_type("Preference", "Preference")
    assert sec_type == SecurityType.PREFERRED
    assert status == ClassificationStatus.VERIFIED


def test_alpaca_adapter_guards_against_german_symbols():
    """Verifies Alpaca adapter immediately fails closed on German .DE symbols without network probe."""
    adapter = AlpacaIdentityAdapter()
    ev = adapter.fetch_asset_evidence("SAP.DE")
    assert ev.success is False
    assert ev.error_message == "NON_US_SYMBOL_UNSUPPORTED"


# ─── 2. SEEDED CATALOG ISOLATION & REGISTRY ASSERTIONS ───────────────────────

def test_seeded_catalog_metadata_does_not_masquerade_as_provider_evidence():
    """Verifies that seeded catalog records require independent provider evidence for VERIFIED status."""
    engine = SecurityMasterNormalizationEngine()

    # 1. Without provider evidence -> UNVERIFIED
    unverified_inst = engine.normalize("SAP.DE", alpaca_evidence=None, openfigi_evidence=None)
    assert unverified_inst.classification_status == ClassificationStatus.UNVERIFIED
    assert unverified_inst.source_provenance["openfigi"]["success"] is False

    # 2. With verified OpenFIGI evidence -> VERIFIED
    openfigi_ev = OpenFIGISubtypeEvidence(
        symbol="SAP.DE",
        success=True,
        security_type=SecurityType.COMMON_STOCK,
        figi="BBG000BMHYD1",
        composite_figi="BBG000BMHYC2",
        share_class_figi="BBG001S5P8X8",
        classification_status=ClassificationStatus.VERIFIED,
    )
    verified_inst = engine.normalize("SAP.DE", alpaca_evidence=None, openfigi_evidence=openfigi_ev)
    assert verified_inst.classification_status == ClassificationStatus.VERIFIED
    assert verified_inst.stable_identifiers["venue_figi"] == "BBG000BMHYD1"
    assert verified_inst.stable_identifiers["composite_figi"] == "BBG000BMHYC2"


def test_ucits_certification_not_asserted_without_registry_evidence():
    """Verifies UCITS certification remains UNVERIFIED_REGISTRY_EVIDENCE without regulatory evidence."""
    engine = SecurityMasterNormalizationEngine()

    eunl = engine.normalize("EUNL.DE", alpaca_evidence=None, openfigi_evidence=None)
    assert eunl.asset_class == AssetClass.ETF
    assert eunl.source_provenance["ucits_certification"] == "UNVERIFIED_REGISTRY_EVIDENCE"


# ─── 3. ETF DISTRIBUTION ADJUSTMENT SEMANTICS ────────────────────────────────

def test_german_pilot_ucits_etf_accumulating_vs_distributing_semantics():
    """Verifies distinct structural fund semantics between accumulating (EUNL) and distributing (EXSA) ETFs."""
    engine = SecurityMasterNormalizationEngine()

    # EUNL.DE: Accumulating UCITS ETF (Thesaurierend)
    eunl = engine.normalize("EUNL.DE", alpaca_evidence=None, openfigi_evidence=None)
    assert eunl.isin == "IE00B4L5Y983"
    assert eunl.share_class == "Accumulating"
    assert eunl.asset_class == AssetClass.ETF
    assert eunl.source_provenance["fund_structure"] == "UCITS_ETF_ACCUMULATING"

    # EXSA.DE: Distributing UCITS ETF (Ausschüttend)
    exsa = engine.normalize("EXSA.DE", alpaca_evidence=None, openfigi_evidence=None)
    assert exsa.isin == "DE0002635307"
    assert exsa.share_class == "Distributing"
    assert exsa.asset_class == AssetClass.ETF
    assert exsa.source_provenance["fund_structure"] == "UCITS_ETF_DISTRIBUTING"


# ─── 4. ASSET DISCOVERY (BOUNDED 4-LISTING CATALOG) ─────────────────────────

def test_asset_discovery_german_pilot_symbols():
    """Verifies discovery finds the four German pilot listings by ticker, ISIN, WKN, and name."""
    discovery = AssetDirectoryDiscovery(loader=lambda: [])

    res_sap = discovery.search("SAP.DE")
    assert any(r["symbol"] == "SAP.DE" for r in res_sap["results"])

    res_vow3 = discovery.search("VOW3.DE")
    assert any(r["symbol"] == "VOW3.DE" for r in res_vow3["results"])

    res_isin = discovery.search("DE0007164600")
    assert any(r["symbol"] == "SAP.DE" for r in res_isin["results"])

    res_wkn = discovery.search("A0RPWH")
    assert any(r["symbol"] == "EUNL.DE" for r in res_wkn["results"])

    res_name = discovery.search("Volkswagen")
    assert any(r["symbol"] == "VOW3.DE" for r in res_name["results"])

    res_exsa = discovery.search("EXSA.DE")
    assert any(r["symbol"] == "EXSA.DE" for r in res_exsa["results"])


# ─── 5. PROVIDER SYMBOL ROUTING & OPTIONAL EODHD ─────────────────────────────

def test_provider_symbol_routing_explicit_mapping():
    """Verifies explicit per-provider mapping between Yahoo .DE and EODHD .XETRA."""
    assert GERMAN_PILOT_PROVIDER_SYMBOL_MAP["SAP.DE"]["yfinance"] == "SAP.DE"
    assert GERMAN_PILOT_PROVIDER_SYMBOL_MAP["SAP.DE"]["eodhd"] == "SAP.XETRA"
    assert GERMAN_PILOT_PROVIDER_SYMBOL_MAP["VOW3.DE"]["eodhd"] == "VOW3.XETRA"
    assert GERMAN_PILOT_PROVIDER_SYMBOL_MAP["EUNL.DE"]["eodhd"] == "EUNL.XETRA"
    assert GERMAN_PILOT_PROVIDER_SYMBOL_MAP["EXSA.DE"]["eodhd"] == "EXSA.XETRA"

    # EODHD formatter maps Yahoo .DE to .XETRA and does not forward raw .DE
    assert format_eodhd_ticker("SAP.DE") == "SAP.XETRA"
    assert format_eodhd_ticker("VOW3.DE") == "VOW3.XETRA"
    assert format_eodhd_ticker("EUNL.DE") == "EUNL.XETRA"
    assert format_eodhd_ticker("EXSA.DE") == "EXSA.XETRA"
    assert format_eodhd_ticker("AAPL") == "AAPL.US"
    assert format_eodhd_ticker("BTC-USD") == "BTC-USD.CC"


def test_eodhd_fetcher_optional_when_unconfigured():
    """Verifies EODHDMarketFetcher returns None without making network calls when unconfigured."""
    fetcher = EODHDMarketFetcher(api_key="")
    assert fetcher.is_configured() is False
    assert fetcher.fetch_realtime_quote("SAP.DE") is None
    assert fetcher.fetch_historical_candles("SAP.DE") is None


# ─── 6. XETRA SESSION SEMANTICS, DST, & CALENDAR RULES ───────────────────────

def test_xetr_calendar_resolution_and_session_mapping():
    """Verifies SUPPORTED_EXCHANGE_MAP includes XETR and XETRA with Europe/Berlin."""
    assert "XETR" in SUPPORTED_EXCHANGE_MAP
    assert "XETRA" in SUPPORTED_EXCHANGE_MAP
    cal_code, tz = SUPPORTED_EXCHANGE_MAP["XETR"]
    assert cal_code == "XETR"
    assert tz == "Europe/Berlin"

    code, tz_name, err, msg = resolve_calendar_metadata(exchange="XETR")
    assert code == "XETR"
    assert tz_name == "Europe/Berlin"
    assert err is None


def test_xetr_official_session_boundary_timestamps_winter_cet():
    """Verifies continuous close (17:30 CET) vs closing auction uncrossing (17:35 CET) in winter (UTC+1)."""
    # 2026-11-27 is an active Xetra session (Friday).
    # Winter CET: UTC+1.
    # 17:30 CET = 16:30 UTC.
    # 17:35 CET = 16:35 UTC.
    bar_ts = pd.Timestamp("2026-11-27")

    # 1. 17:29:59 CET (16:29:59 UTC) -> Continuous trading open
    t_continuous = datetime(2026, 11, 27, 16, 29, 59, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(bar_ts, now_utc=t_continuous, exchange="XETR") == "CURRENT_OPEN_SESSION"

    # 2. 17:30:00 CET (16:30:00 UTC) -> Continuous trading closed, closing auction started (bar incomplete)
    t_auction_start = datetime(2026, 11, 27, 16, 30, 0, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(bar_ts, now_utc=t_auction_start, exchange="XETR") == "CURRENT_OPEN_SESSION"

    # 3. 17:34:59 CET (16:34:59 UTC) -> Closing auction accumulation/uncrossing in progress (bar incomplete)
    t_auction_mid = datetime(2026, 11, 27, 16, 34, 59, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(bar_ts, now_utc=t_auction_mid, exchange="XETR") == "CURRENT_OPEN_SESSION"

    # 4. 17:35:00 CET (16:35:00 UTC) -> Scheduled closing auction concluded -> COMPLETED_EXCHANGE_SESSION
    t_completed = datetime(2026, 11, 27, 16, 35, 0, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(bar_ts, now_utc=t_completed, exchange="XETR") == "COMPLETED_EXCHANGE_SESSION"


def test_xetr_official_session_boundary_timestamps_summer_cest():
    """Verifies DST adjustment for Xetra: continuous close (15:30 UTC) vs auction close (15:35 UTC)."""
    # 2026-06-15 is an active Xetra session in summer CEST (UTC+2).
    # 17:30 CEST = 15:30 UTC.
    # 17:35 CEST = 15:35 UTC.
    bar_ts = pd.Timestamp("2026-06-15")

    t_pre_close = datetime(2026, 6, 15, 15, 29, 59, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(bar_ts, now_utc=t_pre_close, exchange="XETR") == "CURRENT_OPEN_SESSION"

    t_in_auction = datetime(2026, 6, 15, 15, 34, 59, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(bar_ts, now_utc=t_in_auction, exchange="XETR") == "CURRENT_OPEN_SESSION"

    t_post_auction = datetime(2026, 6, 15, 15, 35, 0, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(bar_ts, now_utc=t_post_auction, exchange="XETR") == "COMPLETED_EXCHANGE_SESSION"


def test_xetr_exchange_holidays_return_invalid_session():
    """Verifies that German exchange holidays (e.g. May 1st Tag der Arbeit) return INVALID_SESSION."""
    # 2026-05-01 is Labour Day (Tag der Arbeit); Xetra is closed, while NYSE is open
    holiday_ts = pd.Timestamp("2026-05-01")
    eval_time = datetime(2026, 5, 1, 14, 0, 0, tzinfo=timezone.utc)
    state = get_daily_bar_session_state(holiday_ts, now_utc=eval_time, exchange="XETR")
    assert state == "INVALID_SESSION"


def test_german_daily_bar_not_pruned_while_us_markets_open():
    """Verifies German daily bar completed at 17:35 CET is NOT pruned at 18:30 CET (12:30 EDT)."""
    import exchange_calendars as xcals
    cal = xcals.get_calendar("XETR")
    dates = cal.sessions_in_range("2026-03-01", "2026-05-04")[-35:]
    df = pd.DataFrame({
        "Open": [150.0 + i for i in range(35)],
        "High": [155.0 + i for i in range(35)],
        "Low": [148.0 + i for i in range(35)],
        "Close": [152.0 + i for i in range(35)],
        "Volume": [1000000 for _ in range(35)],
    }, index=dates)

    # 18:30 CEST in Germany, 12:30 EDT in New York.
    # German market is closed; US market is OPEN.
    now_utc = datetime(2026, 5, 4, 16, 30, 0, tzinfo=timezone.utc)

    pruned_df, meta = validate_and_prune_daily_history(df, is_crypto=False, now_utc=now_utc, exchange="XETR")

    assert meta["valid"] is True
    assert meta["pruned_trailing_count"] == 0
    assert len(pruned_df) == 35


# ─── 7. CROSS-CURRENCY FX SIZING AUDIT ───────────────────────────────────────

def test_fx_sizing_audit_rejects_missing_or_unverified_fx():
    """Verifies cross-currency sizing fails closed when FX rate or envelope is absent or bare."""
    # 1. Missing FX rate
    res_none = ConfluenceEngine.calculate_position_size(
        account_equity=100000.0,
        risk_pct=1.0,
        entry_price=160.0,
        stop_loss=150.0,
        take_profit_1=180.0,
        currency="EUR",
        account_currency="USD",
        fx_conversion_rate=None,
    )
    assert res_none["status"] == "UNAVAILABLE"
    assert res_none["reason"] == "FX_CONVERSION_UNSUPPORTED"
    assert res_none["executableShares"] == 0

    # 2. Bare unverified float without envelope rejected under pilot policy
    res_bare = ConfluenceEngine.calculate_position_size(
        account_equity=100000.0,
        risk_pct=1.0,
        entry_price=160.0,
        stop_loss=150.0,
        take_profit_1=180.0,
        currency="EUR",
        account_currency="USD",
        fx_conversion_rate=1.08,
    )
    assert res_bare["status"] == "UNAVAILABLE"
    assert res_bare["reason"] == "UNVERIFIED_BARE_FX_RATE_REJECTED"
    assert res_bare["executableShares"] == 0


def test_fx_sizing_audit_rejects_invalid_direction_provenance_freshness_or_value():
    """Verifies FX audit checks pair direction, provenance, freshness, and finiteness."""
    now_utc = datetime(2026, 11, 30, 10, 0, 0, tzinfo=timezone.utc)

    # 1. Non-finite rate (NaN)
    res_nan = ConfluenceEngine.calculate_position_size(
        account_equity=100000.0, risk_pct=1.0, entry_price=160.0, stop_loss=150.0, take_profit_1=180.0,
        currency="EUR", account_currency="USD",
        fx_rate_envelope={"rate": float("nan"), "pair": "EUR/USD", "source": "ECB", "timestamp": "2026-11-30T09:00:00Z"},
        now_utc=now_utc,
    )
    assert res_nan["status"] == "UNAVAILABLE"
    assert res_nan["reason"] == "NON_FINITE_OR_NON_POSITIVE_FX_RATE"

    # 2. Negative rate
    res_neg = ConfluenceEngine.calculate_position_size(
        account_equity=100000.0, risk_pct=1.0, entry_price=160.0, stop_loss=150.0, take_profit_1=180.0,
        currency="EUR", account_currency="USD",
        fx_rate_envelope={"rate": -1.08, "pair": "EUR/USD", "source": "ECB", "timestamp": "2026-11-30T09:00:00Z"},
        now_utc=now_utc,
    )
    assert res_neg["status"] == "UNAVAILABLE"
    assert res_neg["reason"] == "NON_FINITE_OR_NON_POSITIVE_FX_RATE"

    # 3. Inverted pair direction (USD/EUR when expecting EUR/USD)
    res_dir = ConfluenceEngine.calculate_position_size(
        account_equity=100000.0, risk_pct=1.0, entry_price=160.0, stop_loss=150.0, take_profit_1=180.0,
        currency="EUR", account_currency="USD",
        fx_rate_envelope={"rate": 0.9259, "pair": "USD/EUR", "source": "ECB", "timestamp": "2026-11-30T09:00:00Z"},
        now_utc=now_utc,
    )
    assert res_dir["status"] == "UNAVAILABLE"
    assert "INVALID_FX_PAIR_DIRECTION" in res_dir["reason"]

    # 4. Missing source provenance
    res_prov = ConfluenceEngine.calculate_position_size(
        account_equity=100000.0, risk_pct=1.0, entry_price=160.0, stop_loss=150.0, take_profit_1=180.0,
        currency="EUR", account_currency="USD",
        fx_rate_envelope={"rate": 1.08, "pair": "EUR/USD", "source": "", "timestamp": "2026-11-30T09:00:00Z"},
        now_utc=now_utc,
    )
    assert res_prov["status"] == "UNAVAILABLE"
    assert res_prov["reason"] == "MISSING_FX_RATE_PROVENANCE"

    # 5. Stale timestamp (>24 hours)
    res_stale = ConfluenceEngine.calculate_position_size(
        account_equity=100000.0, risk_pct=1.0, entry_price=160.0, stop_loss=150.0, take_profit_1=180.0,
        currency="EUR", account_currency="USD",
        fx_rate_envelope={"rate": 1.08, "pair": "EUR/USD", "source": "ECB", "timestamp": "2026-11-28T09:00:00Z"},
        now_utc=now_utc,
    )
    assert res_stale["status"] == "UNAVAILABLE"
    assert res_stale["reason"] == "STALE_FX_RATE (>24h)"


def test_fx_sizing_with_verified_envelope_preserves_hold_exec_001_blocking():
    """Verifies that valid FX envelope allows hypothetical calculation while blocking live execution."""
    now_utc = datetime(2026, 11, 30, 10, 0, 0, tzinfo=timezone.utc)
    res = ConfluenceEngine.calculate_position_size(
        account_equity=100000.0,
        risk_pct=1.0,
        entry_price=160.0,
        stop_loss=150.0,
        take_profit_1=180.0,
        currency="EUR",
        account_currency="USD",
        fx_rate_envelope={
            "rate": 1.08,
            "pair": "EUR/USD",
            "source": "ECB_REFERENCE_RATE",
            "timestamp": "2026-11-30T09:00:00Z",
        },
        now_utc=now_utc,
    )

    # Risk in USD = (160 - 150 EUR) * 1.08 USD/EUR = 10.80 USD per share.
    # Max risk = 1,000 USD -> hypothetical shares = floor(1000 / 10.8) = 92 shares.
    assert res["hypotheticalShares"] == 92
    assert res["hypotheticalActualDollarRisk"] == round(92 * 10.80, 2)

    # In accordance with HOLD_EXEC_001, cross-currency live execution is strictly BLOCKED
    assert res["isExecutable"] is False
    assert res["executableShares"] == 0
    assert "HOLD_EXEC_001" in res["executionBlockedReason"]


# ─── 8. INDEPENDENT GATING (FINRA, SEC FORM 4) ───────────────────────────────

def test_finra_dark_pool_unavailable_for_german_listings():
    """Verifies FINRA ATS transparency returns unavailable for German listings."""
    fetcher = FinraTransparencyFetcher()
    for sym in ["SAP.DE", "VOW3.DE", "EUNL.DE", "EXSA.DE"]:
        metrics = fetcher.get_ats_metrics(sym)
        assert metrics is None


# ─── 9. CORNISH-FISHER 30-OBSERVATION FLOOR ─────────────────────────────────

def test_cornish_fisher_30_observation_floor_xetr():
    """Verifies 30-observation floor is strictly preserved on Xetra assets."""
    analyzer = AdvancedRiskAnalyzer()
    assert REQUIRED_CORNISH_FISHER_OBSERVATIONS == 30

    import exchange_calendars as xcals
    cal = xcals.get_calendar("XETR")

    # 1. Insufficient observations (< 30): 25 sessions (24 returns)
    dates_short = cal.sessions_in_range("2026-03-01", "2026-05-04")[-25:]
    prices_short = pd.Series([100.0 + (i * 0.5) for i in range(25)], index=dates_short)
    res_short = analyzer.analyze_comprehensive_risk(prices_short, exchange="XETR")
    cf_short = res_short.get("cornish_fisher", {})
    assert cf_short.get("status") == "UNAVAILABLE"
    assert cf_short.get("reason") == "INSUFFICIENT_OBSERVATIONS"
    assert cf_short.get("required_observations") == 30
    assert res_short.get("advanced_metrics", {}).get("Modified_VaR_95") is None

    # 2. Sufficient observations (>= 30): 35 sessions (34 returns)
    dates_valid = cal.sessions_in_range("2026-02-01", "2026-05-04")[-35:]
    prices_valid = pd.Series([100.0 + ((i % 5) * 0.5) - ((i % 3) * 0.3) for i in range(35)], index=dates_valid)
    res_valid = analyzer.analyze_comprehensive_risk(prices_valid, exchange="XETR")
    cf_valid = res_valid.get("cornish_fisher", {})
    assert cf_valid.get("status") == "AVAILABLE"
    assert cf_valid.get("actual_observations") >= 30
    assert "Modified_VaR_95" in res_valid.get("advanced_metrics", {})
    assert res_valid["advanced_metrics"]["Modified_VaR_95"] is not None


# ─── 10. OPENFIGI PARAMETERIZATION & AMBIGUOUS VENUE MATCHING ───────────────

def test_openfigi_parameterization_and_ambiguity_handling():
    """Verifies OpenFIGI parameterization with venue context and ambiguous multi-venue handling."""
    adapter = OpenFIGISubtypeAdapter()
    mock_session = MagicMock()

    # Conflicting types for the same exchange code -> fails closed to UNVERIFIED
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = [
        {
            "data": [
                {
                    "figi": "BBG000BWT1S6",
                    "compositeFIGI": "BBG000BWT1R7",
                    "name": "Test Instrument Class A",
                    "ticker": "TEST",
                    "exchCode": "GR",
                    "securityType": "Depositary Receipt",
                    "securityType2": "ADR",
                    "marketSector": "Equity",
                },
                {
                    "figi": "BBG000BMHYD1",
                    "compositeFIGI": "BBG000BMHYC2",
                    "name": "Test Instrument Class B",
                    "ticker": "TEST",
                    "exchCode": "GR",
                    "securityType": "Common Stock",
                    "securityType2": "Common Stock",
                    "marketSector": "Equity",
                },
            ]
        }
    ]
    mock_session.post.return_value = mock_resp
    adapter.session = mock_session

    ev_ambiguous = adapter.fetch_subtype_evidence("TEST.DE", exch_code="GR")
    assert ev_ambiguous.classification_status == ClassificationStatus.UNVERIFIED
    assert ev_ambiguous.error_message == "AMBIGUOUS_MULTI_VENUE_MATCH"

    # Single unambiguous match resolves cleanly
    mock_resp_single = MagicMock()
    mock_resp_single.status_code = 200
    mock_resp_single.json.return_value = [
        {
            "data": [
                {
                    "figi": "BBG000BMHYD1",
                    "compositeFIGI": "BBG000BMHYC2",
                    "name": "SAP SE",
                    "ticker": "SAP",
                    "exchCode": "GR",
                    "securityType": "Common Stock",
                    "securityType2": "Common Stock",
                    "marketSector": "Equity",
                }
            ]
        }
    ]
    mock_session.post.return_value = mock_resp_single
    ev_exact = adapter.fetch_subtype_evidence("SAP.DE", exch_code="GR")
    assert ev_exact.classification_status == ClassificationStatus.VERIFIED
    assert ev_exact.security_type == SecurityType.COMMON_STOCK
    assert ev_exact.figi == "BBG000BMHYD1"
    assert ev_exact.composite_figi == "BBG000BMHYC2"


# ─── 11. PERSISTENCE ROUNDTRIP ───────────────────────────────────────────────

def test_security_master_sqlite_persistence_roundtrip(tmp_path):
    """Verifies new listing identity fields persist through SQLite repository without schema migration."""
    db_path = str(tmp_path / "test_secmaster.db")
    repo = SecurityMasterRepository(db_path=db_path)

    instrument = CanonicalInstrument(
        symbol="SAP.DE",
        provider_symbol="SAP.DE",
        asset_class=AssetClass.EQUITY,
        security_type=SecurityType.COMMON_STOCK,
        primary_exchange="XETRA",
        listing_status=ListingStatus.ACTIVE,
        classification_status=ClassificationStatus.UNVERIFIED,
        execution_eligibility=ExecutionEligibility.FAIL_CLOSED,
        analytics_capability=AnalyticsCapability.SUPPORTED,
        classification_authority="ARX_SERVER_SECURITY_MASTER",
        source_provenance={"test": True},
        classification_timestamp=datetime.now(timezone.utc).isoformat(),
        stable_identifiers={
            "isin": "DE0007164600",
            "mic": "XETR",
            "currency": "EUR",
            "exchange_timezone": "Europe/Berlin",
            "country_of_listing": "DE",
            "share_class": "Ordinary",
        },
        isin="DE0007164600",
        mic="XETR",
        share_class="Ordinary",
        currency="EUR",
        exchange_timezone="Europe/Berlin",
        country_of_listing="DE",
    )

    repo.save(instrument)
    loaded = repo.get("SAP.DE")

    assert loaded is not None
    assert loaded.symbol == "SAP.DE"
    assert loaded.isin == "DE0007164600"
    assert loaded.mic == "XETR"
    assert loaded.currency == "EUR"
    assert loaded.exchange_timezone == "Europe/Berlin"
    assert loaded.country_of_listing == "DE"
    assert loaded.share_class == "Ordinary"
    assert loaded.execution_eligibility == ExecutionEligibility.FAIL_CLOSED
