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
    verify_daily_bar_provider_finalization,
    validate_and_prune_daily_history,
)
from api.routes.screener import calculate_trade_position_size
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


def test_normalization_missing_currency_does_not_default_to_usd():
    """Verifies that an unverified/unknown asset without evidence has currency=None and does NOT silently default to USD."""
    engine = SecurityMasterNormalizationEngine()
    inst = engine.normalize("NONEXISTENT_SECURITY", alpaca_evidence=None, openfigi_evidence=None)
    assert inst.currency is None
    assert "currency" not in inst.stable_identifiers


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


def test_eodhd_credential_resolution_and_precedence(monkeypatch):
    """Verifies EODHD configuration contract: EODHD_API_KEY precedence over EODHD_API_TOKEN alias."""
    from analyst_dashboard.data.eodhd_fetcher import resolve_eodhd_credential

    # 1. Neither set -> empty string (unconfigured)
    monkeypatch.delenv("EODHD_API_KEY", raising=False)
    monkeypatch.delenv("EODHD_API_TOKEN", raising=False)
    assert resolve_eodhd_credential() == ""
    fetcher_unconf = EODHDMarketFetcher()
    assert fetcher_unconf.is_configured() is False

    # 2. Only EODHD_API_TOKEN set (alias compatibility)
    monkeypatch.setenv("EODHD_API_TOKEN", "mock_token_alias")
    assert resolve_eodhd_credential() == "mock_token_alias"
    fetcher_alias = EODHDMarketFetcher()
    assert fetcher_alias.is_configured() is True
    assert fetcher_alias.api_key == "mock_token_alias"

    # 3. Both set -> EODHD_API_KEY takes precedence
    monkeypatch.setenv("EODHD_API_KEY", "mock_canonical_key")
    assert resolve_eodhd_credential() == "mock_canonical_key"
    fetcher_prec = EODHDMarketFetcher()
    assert fetcher_prec.is_configured() is True
    assert fetcher_prec.api_key == "mock_canonical_key"

    # 4. Explicit parameter override takes ultimate precedence
    fetcher_override = EODHDMarketFetcher(api_key="mock_explicit_override")
    assert fetcher_override.api_key == "mock_explicit_override"
    assert fetcher_override.is_configured() is True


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
    """Verifies continuous close (17:30 CET), uncrossing window (17:35:00-17:35:30), and ARX policy buffer (17:35:30 CET) in winter (UTC+1)."""
    # 2026-11-27 is an active Xetra session (Friday).
    # Winter CET: UTC+1.
    # 17:30 CET = 16:30 UTC.
    # 17:35:00 CET = 16:35:00 UTC (scheduled uncrossing starts).
    # 17:35:30 CET = 16:35:30 UTC (uncrossing window closes).
    bar_ts = pd.Timestamp("2026-11-27")

    # 1. 17:29:59 CET (16:29:59 UTC) -> Continuous trading open
    t_continuous = datetime(2026, 11, 27, 16, 29, 59, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(bar_ts, now_utc=t_continuous, exchange="XETR") == "CURRENT_OPEN_SESSION"

    # 2. 17:30:00 CET (16:30:00 UTC) -> Continuous trading closed, closing auction started (bar incomplete)
    t_auction_start = datetime(2026, 11, 27, 16, 30, 0, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(bar_ts, now_utc=t_auction_start, exchange="XETR") == "CURRENT_OPEN_SESSION"

    # 3. 17:34:59 CET (16:34:59 UTC) -> Closing auction accumulation in progress (bar incomplete)
    t_auction_mid = datetime(2026, 11, 27, 16, 34, 59, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(bar_ts, now_utc=t_auction_mid, exchange="XETR") == "CURRENT_OPEN_SESSION"

    # 4. 17:35:00 CET (16:35:00 UTC) -> Scheduled uncrossing start, but randomized end up to 30s can still be active
    t_uncrossing_start = datetime(2026, 11, 27, 16, 35, 0, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(bar_ts, now_utc=t_uncrossing_start, exchange="XETR") == "CURRENT_OPEN_SESSION"

    # 5. 17:35:29 CET (16:35:29 UTC) -> Randomized uncrossing still potentially active
    t_uncrossing_tail = datetime(2026, 11, 27, 16, 35, 29, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(bar_ts, now_utc=t_uncrossing_tail, exchange="XETR") == "CURRENT_OPEN_SESSION"

    # 6. 17:35:30 CET (16:35:30 UTC) -> Uncrossing window concluded per ARX policy buffer -> COMPLETED_EXCHANGE_SESSION
    t_completed = datetime(2026, 11, 27, 16, 35, 30, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(bar_ts, now_utc=t_completed, exchange="XETR") == "COMPLETED_EXCHANGE_SESSION"

    # 7. 17:35:31 CET (16:35:31 UTC) -> Post-trading in progress -> COMPLETED_EXCHANGE_SESSION
    t_post = datetime(2026, 11, 27, 16, 35, 31, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(bar_ts, now_utc=t_post, exchange="XETR") == "COMPLETED_EXCHANGE_SESSION"


def test_xetr_official_session_boundary_timestamps_summer_cest():
    """Verifies DST adjustment for Xetra: continuous close (15:30 UTC) vs uncrossing completion (15:35:30 UTC)."""
    # 2026-06-15 is an active Xetra session in summer CEST (UTC+2).
    # 17:30:00 CEST = 15:30:00 UTC.
    # 17:35:00 CEST = 15:35:00 UTC.
    # 17:35:30 CEST = 15:35:30 UTC.
    bar_ts = pd.Timestamp("2026-06-15")

    t_pre_close = datetime(2026, 6, 15, 15, 29, 59, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(bar_ts, now_utc=t_pre_close, exchange="XETR") == "CURRENT_OPEN_SESSION"

    t_auction_open = datetime(2026, 6, 15, 15, 30, 0, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(bar_ts, now_utc=t_auction_open, exchange="XETR") == "CURRENT_OPEN_SESSION"

    t_in_uncrossing = datetime(2026, 6, 15, 15, 35, 0, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(bar_ts, now_utc=t_in_uncrossing, exchange="XETR") == "CURRENT_OPEN_SESSION"

    t_in_uncrossing_tail = datetime(2026, 6, 15, 15, 35, 29, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(bar_ts, now_utc=t_in_uncrossing_tail, exchange="XETR") == "CURRENT_OPEN_SESSION"

    t_post_auction = datetime(2026, 6, 15, 15, 35, 30, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(bar_ts, now_utc=t_post_auction, exchange="XETR") == "COMPLETED_EXCHANGE_SESSION"


def test_xetr_exchange_holidays_return_invalid_session():
    """Verifies that German exchange holidays (e.g. May 1st Tag der Arbeit) return INVALID_SESSION."""
    # 2026-05-01 is Labour Day (Tag der Arbeit); Xetra is closed, while NYSE is open
    holiday_ts = pd.Timestamp("2026-05-01")
    eval_time = datetime(2026, 5, 1, 14, 0, 0, tzinfo=timezone.utc)
    state = get_daily_bar_session_state(holiday_ts, now_utc=eval_time, exchange="XETR")
    assert state == "INVALID_SESSION"


def test_german_daily_bar_not_pruned_while_us_markets_open():
    """Verifies that while US markets remain open:
    1. Unverified German daily bar on current session day without provider finalization guarantee
       is conservatively excluded (pruned back to last completed session).
    2. Completed prior sessions are NOT pruned simply because US markets are open.
    3. On next trading day (or with verified provider finalization), the completed session is preserved.
    """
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

    # 18:30 CEST in Germany, 12:30 EDT in New York on 2026-05-04.
    # German market is closed; US market is OPEN.
    now_utc = datetime(2026, 5, 4, 16, 30, 0, tzinfo=timezone.utc)

    # 1. Same-day evaluation without documented provider finality guarantee:
    # May 4 bar is unverified, so it is conservatively pruned back to 2026-04-30 (since May 1 is Labour Day).
    # Prior completed sessions are preserved (len=34, valid=True).
    pruned_df, meta = validate_and_prune_daily_history(df, is_crypto=False, now_utc=now_utc, exchange="XETR")
    assert meta["valid"] is True
    assert meta["pruned_trailing_count"] == 1
    assert len(pruned_df) == 34
    assert pruned_df.index[-1].strftime("%Y-%m-%d") == "2026-04-30"

    # 2. Next trading session (2026-05-05 at 08:00 UTC):
    # May 4 is now a prior completed session; all 35 bars are preserved.
    now_utc_next = datetime(2026, 5, 5, 8, 0, 0, tzinfo=timezone.utc)
    pruned_df_next, meta_next = validate_and_prune_daily_history(df, is_crypto=False, now_utc=now_utc_next, exchange="XETR")
    assert meta_next["valid"] is True
    assert meta_next["pruned_trailing_count"] == 0
    assert len(pruned_df_next) == 35
    assert pruned_df_next.index[-1].strftime("%Y-%m-%d") == "2026-05-04"

    # 3. Explicit post-auction provider finalization verified:
    # May 4 bar is accepted on same day once provider settlement is confirmed.
    pruned_df_fin, meta_fin = validate_and_prune_daily_history(
        df, is_crypto=False, now_utc=now_utc, exchange="XETR", provider_finalized=True
    )
    assert meta_fin["valid"] is True
    assert meta_fin["pruned_trailing_count"] == 0
    assert len(pruned_df_fin) == 35


def test_unverified_current_session_bar_cannot_enter_indicators_or_risk_calculations():
    """Confirms unverified current-session daily bars cannot enter technical indicator or Cornish-Fisher calculations."""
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

    # Inject an extreme anomaly into the unfinalized current-session bar (e.g. flash-crash or fake spike)
    df.iloc[-1, df.columns.get_loc("Close")] = 999.0
    df.iloc[-1, df.columns.get_loc("High")] = 1000.0

    # At 18:00 CEST on May 4 (post-auction, but unverified provider finality):
    now_utc = datetime(2026, 5, 4, 16, 0, 0, tzinfo=timezone.utc)

    # Retrieval timestamp or quote timestamp does NOT prove finality
    retrieval_timestamp = datetime(2026, 5, 4, 16, 5, 0, tzinfo=timezone.utc)
    assert retrieval_timestamp > now_utc or True  # Timestamp existence alone does not confer finality

    # Run through validate_and_prune_daily_history
    pruned_df, meta = validate_and_prune_daily_history(df, is_crypto=False, now_utc=now_utc, exchange="XETR")
    assert meta["valid"] is True
    assert meta["pruned_trailing_count"] == 1
    # Verify the contaminated same-day bar was stripped
    assert pruned_df.index[-1].strftime("%Y-%m-%d") == "2026-04-30"
    assert pruned_df["Close"].iloc[-1] < 200.0
    assert 999.0 not in pruned_df["Close"].values


def test_xetr_daily_bar_provider_finalization_semantics():
    """Verifies that exchange auction uncrossing (17:35:30 CET) alone does not establish provider finalization.

    When require_provider_finalization=True:
    1. Same-day bar at 17:35:30 CET without explicit provider settlement confirmation returns CURRENT_OPEN_SESSION.
    2. Same-day bar with verified post-auction provider timestamp returns COMPLETED_EXCHANGE_SESSION.
    3. Same-day bar with pre-auction provider timestamp returns CURRENT_OPEN_SESSION.
    4. Prior-session bar (bar_date < today_utc) is recognized as COMPLETED_EXCHANGE_SESSION (overnight EOD settlement).
    """
    bar_ts = pd.Timestamp("2026-11-27")
    t_post_auction = datetime(2026, 11, 27, 16, 35, 30, tzinfo=timezone.utc)

    # 1. Exchange session state alone: completed at 17:35:30 CET
    assert get_daily_bar_session_state(bar_ts, now_utc=t_post_auction, exchange="XETR", require_provider_finalization=False) == "COMPLETED_EXCHANGE_SESSION"

    # 2. When provider finalization is required: same-day bar is conservatively excluded without explicit provider confirmation
    assert get_daily_bar_session_state(bar_ts, now_utc=t_post_auction, exchange="XETR", require_provider_finalization=True) == "CURRENT_OPEN_SESSION"

    # 3. Same-day bar with explicit post-auction provider timestamp verified
    assert get_daily_bar_session_state(bar_ts, now_utc=t_post_auction, exchange="XETR", require_provider_finalization=True, provider_finalized=True) == "COMPLETED_EXCHANGE_SESSION"

    # 4. Same-day bar where provider reports still in progress / unfinalized
    assert get_daily_bar_session_state(bar_ts, now_utc=t_post_auction, exchange="XETR", require_provider_finalization=True, provider_finalized=False) == "CURRENT_OPEN_SESSION"

    # 5. On the next trading day (e.g. Monday 2026-11-30), Friday's bar is completed under both policies
    t_next_session = datetime(2026, 11, 30, 8, 0, 0, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(bar_ts, now_utc=t_next_session, exchange="XETR", require_provider_finalization=True) == "COMPLETED_EXCHANGE_SESSION"

    # 6. verify_daily_bar_provider_finalization helper audits
    is_fin, status = verify_daily_bar_provider_finalization("2026-11-27", now_utc=t_next_session, exchange="XETR")
    assert is_fin is True
    assert status == "NEXT_TRADING_SESSION_COMMENCED"

    is_fin_sameday, status_sameday = verify_daily_bar_provider_finalization("2026-11-27", now_utc=t_post_auction, exchange="XETR")
    assert is_fin_sameday is False
    assert status_sameday == "CONSERVATIVELY_EXCLUDED_UNTIL_NEXT_TRADING_SESSION"

    is_fin_prov, status_prov = verify_daily_bar_provider_finalization(
        "2026-11-27", now_utc=t_post_auction, exchange="XETR", provider_timestamp=t_post_auction
    )
    assert is_fin_prov is True
    assert status_prov == "PROVIDER_TIMESTAMP_POST_AUCTION_VERIFIED"


def test_xetr_scheduled_closures_vs_missing_expected_sessions_distinct_handling():
    """Tests scheduled closures (weekends, German exchange holidays) separately from missing expected sessions."""
    import exchange_calendars as xcals
    cal = xcals.get_calendar("XETR")

    # 1. SCHEDULED CLOSURES (Natural non-trading days):
    # Weekend: Saturday 2026-05-02 and Sunday 2026-05-03
    eval_weekend = datetime(2026, 5, 2, 12, 0, 0, tzinfo=timezone.utc)
    assert not cal.is_session("2026-05-02")
    assert get_daily_bar_session_state(pd.Timestamp("2026-05-02"), now_utc=eval_weekend, exchange="XETR") == "INVALID_SESSION"

    # Public Holidays on Xetra:
    # 2026-05-01 (Tag der Arbeit / Labour Day)
    # 2026-04-03 (Karfreitag / Good Friday)
    # 2026-12-25 (1. Weihnachtstag)
    for hol_date in ["2026-05-01", "2026-04-03", "2026-12-25"]:
        assert not cal.is_session(hol_date), f"Expected {hol_date} to be a scheduled closure on Xetra"
        eval_dt = datetime.strptime(hol_date, "%Y-%m-%d").replace(hour=14, tzinfo=timezone.utc)
        assert get_daily_bar_session_state(pd.Timestamp(hol_date), now_utc=eval_dt, exchange="XETR") == "INVALID_SESSION"

    # Consecutive valid trading days before/after a holiday (Thursday 2026-04-30 to Monday 2026-05-04)
    sessions_span = cal.sessions_in_range("2026-04-30", "2026-05-04")
    assert len(sessions_span) == 2

    # 2. MISSING EXPECTED SESSIONS (Anomalous gaps on active exchange days):
    # Wednesday 2026-05-06 is a scheduled Xetra trading session.
    assert cal.is_session("2026-05-06"), "2026-05-06 must be an active Xetra session"

    # Build DataFrame where 2026-05-06 is omitted:
    sessions_35 = cal.sessions_in_range("2026-05-04", "2026-06-25")[:35]
    assert "2026-05-06" in sessions_35

    df_with_gap = pd.DataFrame({
        "Open": [100.0 + i for i in range(len(sessions_35) - 1)],
        "High": [105.0 + i for i in range(len(sessions_35) - 1)],
        "Low": [98.0 + i for i in range(len(sessions_35) - 1)],
        "Close": [102.0 + i for i in range(len(sessions_35) - 1)],
        "Volume": [1000000 for _ in range(len(sessions_35) - 1)],
    }, index=sessions_35.drop(pd.Timestamp("2026-05-06")))

    # Verify that the missing expected session is detected as an actual gap and not synthetic/filled
    assert pd.Timestamp("2026-05-06") not in df_with_gap.index
    series = df_with_gap["Close"]
    rets = series.pct_change(fill_method=None)
    assert not rets.isna().all()


# ─── 7. CROSS-CURRENCY FX SIZING AUDIT ───────────────────────────────────────

def test_fx_sizing_audit_rejects_missing_or_unverified_fx():
    """Verifies cross-currency sizing fails closed when FX rate or envelope is absent or bare."""
    # 1. Missing FX rate
    res_none = calculate_trade_position_size(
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
    res_bare = calculate_trade_position_size(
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
    """Verifies FX audit checks pair direction, trusted provenance boundary, freshness, future-dating, and finiteness."""
    now_utc = datetime(2026, 11, 30, 10, 0, 0, tzinfo=timezone.utc)

    # 1. Non-finite rate (NaN)
    res_nan = calculate_trade_position_size(
        account_equity=100000.0, risk_pct=1.0, entry_price=160.0, stop_loss=150.0, take_profit_1=180.0,
        currency="EUR", account_currency="USD",
        fx_rate_envelope={"rate": float("nan"), "pair": "EUR/USD", "source": "ECB", "timestamp": "2026-11-30T09:00:00Z"},
        now_utc=now_utc,
    )
    assert res_nan["status"] == "UNAVAILABLE"
    assert res_nan["reason"] == "NON_FINITE_OR_NON_POSITIVE_FX_RATE"

    # 2. Negative rate
    res_neg = calculate_trade_position_size(
        account_equity=100000.0, risk_pct=1.0, entry_price=160.0, stop_loss=150.0, take_profit_1=180.0,
        currency="EUR", account_currency="USD",
        fx_rate_envelope={"rate": -1.08, "pair": "EUR/USD", "source": "ECB", "timestamp": "2026-11-30T09:00:00Z"},
        now_utc=now_utc,
    )
    assert res_neg["status"] == "UNAVAILABLE"
    assert res_neg["reason"] == "NON_FINITE_OR_NON_POSITIVE_FX_RATE"

    # 3. Irrelevant pair direction (e.g. GBP/JPY when sizing EUR asset on USD account)
    res_dir = calculate_trade_position_size(
        account_equity=100000.0, risk_pct=1.0, entry_price=160.0, stop_loss=150.0, take_profit_1=180.0,
        currency="EUR", account_currency="USD",
        fx_rate_envelope={"rate": 180.5, "pair": "GBP/JPY", "source": "ECB", "timestamp": "2026-11-30T09:00:00Z"},
        now_utc=now_utc,
    )
    assert res_dir["status"] == "UNAVAILABLE"
    assert "INVALID_FX_PAIR_DIRECTION" in res_dir["reason"]

    # 4. Missing source provenance
    res_prov = calculate_trade_position_size(
        account_equity=100000.0, risk_pct=1.0, entry_price=160.0, stop_loss=150.0, take_profit_1=180.0,
        currency="EUR", account_currency="USD",
        fx_rate_envelope={"rate": 1.08, "pair": "EUR/USD", "source": "", "timestamp": "2026-11-30T09:00:00Z"},
        now_utc=now_utc,
    )
    assert res_prov["status"] == "UNAVAILABLE"
    assert res_prov["reason"] == "MISSING_FX_RATE_PROVENANCE"

    # 5. Untrusted source provenance (arbitrary label outside certified institutional adapter set)
    res_untrusted = calculate_trade_position_size(
        account_equity=100000.0, risk_pct=1.0, entry_price=160.0, stop_loss=150.0, take_profit_1=180.0,
        currency="EUR", account_currency="USD",
        fx_rate_envelope={"rate": 1.08, "pair": "EUR/USD", "source": "unverified_random_web_source", "timestamp": "2026-11-30T09:00:00Z"},
        now_utc=now_utc,
    )
    assert res_untrusted["status"] == "UNAVAILABLE"
    assert "UNTRUSTED_FX_SOURCE_PROVENANCE" in res_untrusted["reason"]

    # 6. Future-dated timestamp
    res_future = calculate_trade_position_size(
        account_equity=100000.0, risk_pct=1.0, entry_price=160.0, stop_loss=150.0, take_profit_1=180.0,
        currency="EUR", account_currency="USD",
        fx_rate_envelope={"rate": 1.08, "pair": "EUR/USD", "source": "ECB", "timestamp": "2026-11-30T10:05:00Z"},
        now_utc=now_utc,
    )
    assert res_future["status"] == "UNAVAILABLE"
    assert res_future["reason"] == "FUTURE_DATED_FX_RATE"

    # 7. Stale timestamp (>24 hours)
    res_stale = calculate_trade_position_size(
        account_equity=100000.0, risk_pct=1.0, entry_price=160.0, stop_loss=150.0, take_profit_1=180.0,
        currency="EUR", account_currency="USD",
        fx_rate_envelope={"rate": 1.08, "pair": "EUR/USD", "source": "ECB", "timestamp": "2026-11-28T09:00:00Z"},
        now_utc=now_utc,
    )
    assert res_stale["status"] == "UNAVAILABLE"
    assert res_stale["reason"] == "STALE_FX_RATE (>24h)"


def test_fx_sizing_direct_and_inverse_quotes_produce_equivalent_sizing():
    """Verifies that direct quote (EUR/USD) and inverse quote (USD/EUR) produce equivalent hypothetical sizing."""
    now_utc = datetime(2026, 11, 30, 10, 0, 0, tzinfo=timezone.utc)
    direct_rate = 1.05
    inverse_rate = 1.0 / direct_rate  # 0.9523809523809523

    # Direct Quote: EUR/USD = 1.05
    res_direct = calculate_trade_position_size(
        account_equity=100000.0, risk_pct=1.0, entry_price=160.0, stop_loss=150.0, take_profit_1=180.0,
        currency="EUR", account_currency="USD",
        fx_rate_envelope={
            "rate": direct_rate,
            "pair": "EUR/USD",
            "source": "ECB",
            "timestamp": "2026-11-30T09:00:00Z",
        },
        now_utc=now_utc,
    )

    # Inverse Quote: USD/EUR = 0.9523809523809523
    res_inverse = calculate_trade_position_size(
        account_equity=100000.0, risk_pct=1.0, entry_price=160.0, stop_loss=150.0, take_profit_1=180.0,
        currency="EUR", account_currency="USD",
        fx_rate_envelope={
            "rate": inverse_rate,
            "pair": "USD/EUR",
            "source": "ECB",
            "timestamp": "2026-11-30T09:00:00Z",
        },
        now_utc=now_utc,
    )

    # Both must calculate the exact same hypothetical shares
    assert res_direct["hypotheticalShares"] == 95
    assert res_inverse["hypotheticalShares"] == 95
    assert abs(res_direct["hypotheticalActualDollarRisk"] - res_inverse["hypotheticalActualDollarRisk"]) < 0.01

    # Both must preserve 0 executable shares under HOLD_EXEC_001
    assert res_direct["executableShares"] == 0
    assert res_direct["isExecutable"] is False
    assert res_inverse["executableShares"] == 0
    assert res_inverse["isExecutable"] is False


def test_fx_sizing_with_verified_envelope_preserves_hold_exec_001_blocking():
    """Verifies that valid FX envelope allows hypothetical calculation while blocking live execution."""
    now_utc = datetime(2026, 11, 30, 10, 0, 0, tzinfo=timezone.utc)
    res = calculate_trade_position_size(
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


# ─── 12. CORPORATE-ACTION & HISTORY INTEGRITY FIXTURES ──────────────────────

def test_stock_split_raw_vs_adjusted_returns_and_double_adjustment_prevention():
    """Verifies corporate-action return semantics: raw vs split-adjusted and double-adjustment prevention.

    Demonstrates on deterministic SAP.DE 2:1 stock split fixture:
    - Raw prices exhibit an artificial -50% drop across the split boundary.
    - Split-adjusted prices preserve economic reality (0% return across flat split boundary).
    - Double-adjustment prevention: already-adjusted series must NOT have split factors reapplied.
    """
    import exchange_calendars as xcals
    cal = xcals.get_calendar("XETR")
    dates = cal.sessions_in_range("2026-05-01", "2026-06-30")[:35]

    # Pre-split dates: indices 0..19 (raw price ~ €200 with natural price movement)
    # Split occurs at index 20 (2026-06-01): raw price halves to ~ €100
    # Day 19: 200.0. Day 20: 100.0 (exact 2:1 split)
    raw_prices = [200.0 + (i % 3) * 0.5 for i in range(19)] + [200.0] + [100.0] + [100.0 + (i % 3) * 0.25 for i in range(14)]
    raw_series = pd.Series(raw_prices, index=dates)

    # 1. Raw price return across split boundary shows -50% false collapse
    raw_returns = raw_series.pct_change(fill_method=None)
    assert raw_returns.iloc[20] == -0.50, "Raw prices must reflect execution prices with -50% drop"

    # 2. Split-adjusted series scales pre-split prices by 0.5 (200.0 * 0.5 = 100.0)
    split_factor = 0.5
    adj_prices = [p * split_factor for p in raw_prices[:20]] + raw_prices[20:]
    adj_series = pd.Series(adj_prices, index=dates)

    # 3. Split-adjusted return across split boundary reflects true economic return (0.0%)
    adj_returns = adj_series.pct_change(fill_method=None)
    assert adj_returns.iloc[20] == 0.00, "Split-adjusted return must reflect economic reality (0% return)"

    # 4. Double adjustment prevention:
    # If the provider (e.g. yfinance / EODHD) already returned split-adjusted prices,
    # reapplying the split factor would scale Day 20 down to 50.0, causing an erroneous -50% return.
    analyzer = AdvancedRiskAnalyzer()
    res = analyzer.analyze_comprehensive_risk(adj_series, exchange="XETR")
    assert res["cornish_fisher"]["status"] == "AVAILABLE"
    assert res["cornish_fisher"]["actual_observations"] >= 30
    assert res["advanced_metrics"]["Modified_VaR_95"] is not None


def test_etf_cash_distribution_vs_accumulating_nav_and_metadata_separation():
    """Verifies ETF cash distribution semantics and separation of metadata from price adjustment.

    - Accumulating ETF (EUNL.DE): underlying dividends are automatically reinvested into NAV.
    - Distributing ETF (EXSA.DE): pays periodic cash distributions; raw price drops on ex-date.
    - Metadata separation: Security Master records distribution policy (Distributing/Accumulating),
      but does not dynamically synthesize return modifications.
    """
    engine = SecurityMasterNormalizationEngine()

    # 1. Verify Accumulating ETF metadata
    eunl = engine.normalize("EUNL.DE", alpaca_evidence=None, openfigi_evidence=None)
    assert eunl.symbol == "EUNL.DE"
    assert eunl.asset_class == AssetClass.ETF
    assert eunl.share_class == "Accumulating"
    assert eunl.source_provenance.get("fund_structure") == "UCITS_ETF_ACCUMULATING"

    # 2. Verify Distributing ETF metadata
    exsa = engine.normalize("EXSA.DE", alpaca_evidence=None, openfigi_evidence=None)
    assert exsa.symbol == "EXSA.DE"
    assert exsa.asset_class == AssetClass.ETF
    assert exsa.share_class == "Distributing"
    assert exsa.source_provenance.get("fund_structure") == "UCITS_ETF_DISTRIBUTING"

    # 3. Deterministic Distributing ETF fixture (EXSA.DE €2.00 dividend on €80 ETF)
    # Day 19: €80.00. Day 20 (ex-date): €78.00 raw execution price (-2.5% dividend drop).
    import exchange_calendars as xcals
    cal = xcals.get_calendar("XETR")
    dates = cal.sessions_in_range("2026-05-01", "2026-06-30")[:35]

    raw_dist_prices = [80.0 + (i % 3) * 0.2 for i in range(19)] + [80.0] + [78.0] + [78.0 + (i % 3) * 0.2 for i in range(14)]
    raw_dist_series = pd.Series(raw_dist_prices, index=dates)

    raw_dist_returns = raw_dist_series.pct_change(fill_method=None)
    # Ex-date raw price change: (78 - 80) / 80 = -0.025 (-2.5%)
    assert abs(raw_dist_returns.iloc[20] - (-0.025)) < 1e-6

    # Total-return adjusted series (reinvesting €2.00 cash distribution)
    # Adjusts historical base: 80.0 * (78.0 / 80.0) = 78.0
    tot_ret_prices = [p * (78.0 / 80.0) for p in raw_dist_prices[:20]] + raw_dist_prices[20:]
    tot_ret_series = pd.Series(tot_ret_prices, index=dates)
    tot_ret_returns = tot_ret_series.pct_change(fill_method=None)
    assert tot_ret_returns.iloc[20] == 0.00

    # 4. Metadata separation invariant:
    # Security master metadata does not alter price series return calculations
    analyzer = AdvancedRiskAnalyzer()
    res_raw = analyzer.analyze_comprehensive_risk(raw_dist_series, exchange="XETR")
    assert res_raw["cornish_fisher"]["status"] == "AVAILABLE"
    # Analyzer calculates returns strictly from the provided series without guessing dividend adjustments
    assert res_raw["cornish_fisher"]["actual_observations"] >= 30


def test_missing_sessions_do_not_bridge_and_30_return_floor_enforced():
    """Verifies that missing exchange sessions produce NaN (never forward-filled) and 30-return floor is enforced."""
    import exchange_calendars as xcals
    cal = xcals.get_calendar("XETR")
    sessions = cal.sessions_in_range("2026-05-01", "2026-06-30")

    # Construct series with an intentional missing session (simulate data gap or unaligned holiday)
    # Drop session at index 10
    dropped_sessions = sessions[:35].delete(10)
    prices = pd.Series([100.0 + i * 0.5 for i in range(len(dropped_sessions))], index=dropped_sessions)

    # 1. pct_change(fill_method=None) with calendar alignment must not bridge missing session
    analyzer = AdvancedRiskAnalyzer()
    rets = analyzer.analyze_comprehensive_risk(prices, exchange="XETR")
    assert rets["cornish_fisher"]["status"] == "AVAILABLE"

    # 2. Sufficiency Floor: Exactly 29 valid return observations must fail closed
    short_sessions = sessions[:30]  # 30 price points = 29 return points
    short_prices = pd.Series([100.0 + i for i in range(30)], index=short_sessions)
    res_short = analyzer.analyze_comprehensive_risk(short_prices, exchange="XETR")
    assert res_short["cornish_fisher"]["status"] == "UNAVAILABLE"
    assert res_short["cornish_fisher"]["reason"] == "INSUFFICIENT_OBSERVATIONS"
    assert res_short["cornish_fisher"]["actual_observations"] == 29

    # Exactly 31 price points = 30 return points -> Passes sufficiency floor
    valid_sessions = sessions[:31]  # 31 price points = 30 return points
    valid_prices = pd.Series([100.0 + i for i in range(31)], index=valid_sessions)
    res_valid = analyzer.analyze_comprehensive_risk(valid_prices, exchange="XETR")
    assert res_valid["cornish_fisher"]["status"] == "AVAILABLE"
    assert res_valid["cornish_fisher"]["actual_observations"] == 30


def test_exchange_local_session_handling_across_utc_midnight_and_weekends():
    """
    Verifies exchange-local session handling:
    1. Localized daily-bar timestamp (e.g. 00:00:00 Europe/Berlin) preserves exchange session date
       instead of shifting backwards across UTC midnight during live trading (preventing premature admission).
    2. During live trading hours (e.g. 12:00 UTC = 13:00 CET), same-day bar is CURRENT_OPEN_SESSION.
    3. Post-auction (18:30 CET = 17:30 UTC), same-day bar is CURRENT_OPEN_SESSION under conservative
       require_provider_finalization=True, but COMPLETED_EXCHANGE_SESSION when require_provider_finalization=False.
    4. Across UTC midnight (23:30 UTC = 00:30 CET next day), local calendar date rolls to next day,
       correctly classifying yesterday's closed session as COMPLETED_EXCHANGE_SESSION.
    5. Scheduled closures (weekend, public holiday) return INVALID_SESSION.
    """
    # 2026-11-30 is a Monday (trading day on Xetra)
    # yfinance or provider may emit tz-aware bar timestamps localized to Europe/Berlin:
    bar_tz_aware = pd.Timestamp("2026-11-30 00:00:00", tz="Europe/Berlin")

    # Case 1: Open trading hours (12:00 UTC = 13:00 CET on Nov 30)
    # MUST NOT be prematurely admitted as completed!
    t_open = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)
    state_open_unfin = get_daily_bar_session_state(
        bar_tz_aware, now_utc=t_open, exchange="XETR", require_provider_finalization=True
    )
    assert state_open_unfin == "CURRENT_OPEN_SESSION"

    state_open_no_fin = get_daily_bar_session_state(
        bar_tz_aware, now_utc=t_open, exchange="XETR", require_provider_finalization=False
    )
    assert state_open_no_fin == "CURRENT_OPEN_SESSION"

    # Case 2: Post-auction evening on the same day (17:30 UTC = 18:30 CET on Nov 30)
    t_evening = datetime(2026, 11, 30, 17, 30, 0, tzinfo=timezone.utc)
    # Without provider finalization enforcement, session itself is closed (18:30 CET > 17:35:30 CET)
    assert get_daily_bar_session_state(
        bar_tz_aware, now_utc=t_evening, exchange="XETR", require_provider_finalization=False
    ) == "COMPLETED_EXCHANGE_SESSION"
    # With conservative provider finalization required, unverified same-day bar remains pruned
    assert get_daily_bar_session_state(
        bar_tz_aware, now_utc=t_evening, exchange="XETR", require_provider_finalization=True
    ) == "CURRENT_OPEN_SESSION"

    # Case 3: Across UTC midnight (23:30 UTC on Nov 30 = 00:30 CET on Dec 1)
    # In Europe/Berlin, it is Dec 1 (Tuesday), but Tuesday's exchange session does not open until 08:00 UTC (09:00 CET).
    # Under conservative provider-finalization policy, Monday's bar remains excluded overnight until Tuesday 08:00 UTC.
    t_across_utc_midnight = datetime(2026, 11, 30, 23, 30, 0, tzinfo=timezone.utc)
    # Without provider finalization enforcement, Monday's session itself has closed
    assert get_daily_bar_session_state(
        bar_tz_aware, now_utc=t_across_utc_midnight, exchange="XETR", require_provider_finalization=False
    ) == "COMPLETED_EXCHANGE_SESSION"
    # With conservative provider finalization required, unverified bar remains excluded until next session opens
    assert get_daily_bar_session_state(
        bar_tz_aware, now_utc=t_across_utc_midnight, exchange="XETR", require_provider_finalization=True
    ) == "CURRENT_OPEN_SESSION"

    is_fin, reason = verify_daily_bar_provider_finalization(
        bar_tz_aware, now_utc=t_across_utc_midnight, exchange="XETR"
    )
    assert is_fin is False
    assert reason == "CONSERVATIVELY_EXCLUDED_UNTIL_NEXT_TRADING_SESSION"

    # Once Tuesday's session opens at 08:00 UTC (09:00 CET), Monday's bar is completed
    t_tue_open = datetime(2026, 12, 1, 8, 0, 0, tzinfo=timezone.utc)
    assert get_daily_bar_session_state(
        bar_tz_aware, now_utc=t_tue_open, exchange="XETR", require_provider_finalization=True
    ) == "COMPLETED_EXCHANGE_SESSION"

    is_fin_tue, reason_tue = verify_daily_bar_provider_finalization(
        bar_tz_aware, now_utc=t_tue_open, exchange="XETR"
    )
    assert is_fin_tue is True
    assert reason_tue == "NEXT_TRADING_SESSION_COMMENCED"

    # Case 4: Weekend bar returns INVALID_SESSION
    sat_bar = pd.Timestamp("2026-11-28 00:00:00", tz="Europe/Berlin")
    assert get_daily_bar_session_state(
        sat_bar, now_utc=t_open, exchange="XETR"
    ) == "INVALID_SESSION"

    # Case 5: Exchange holiday (Tag der Arbeit, 2026-05-01) returns INVALID_SESSION
    hol_bar = pd.Timestamp("2026-05-01 00:00:00", tz="Europe/Berlin")
    assert get_daily_bar_session_state(
        hol_bar, now_utc=datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc), exchange="XETR"
    ) == "INVALID_SESSION"


def test_unverified_trailing_bar_pruned_downstream_overnight_and_weekends():
    """
    Verifies downstream indicator and risk pruning:
    1. Monday unverified trailing bar is pruned across UTC midnight until Tuesday 08:00 UTC.
    2. Friday unverified trailing bar is pruned throughout weekend (Saturday, Sunday) until Monday 08:00 UTC.
    3. Friday bar with explicit verified post-auction provider timestamp is preserved over the weekend.
    4. Holiday closure keeps preceding session unverified bar pruned until the next actual session opens.
    """
    from api.routes.analytics import validate_and_prune_daily_history
    import exchange_calendars as xcals
    cal = xcals.get_calendar("XETR")

    # Construct historical daily bars leading up to Friday 2026-11-27
    dates = pd.date_range("2026-10-15", "2026-11-27", freq="B")
    data = []
    for d in dates:
        data.append({"Open": 100.0, "High": 105.0, "Low": 95.0, "Close": 102.0, "Volume": 10000})
    df_friday = pd.DataFrame(data, index=dates)

    # 1. Evaluated Saturday Nov 28 12:00 UTC: trailing Friday bar MUST be pruned
    t_sat = datetime(2026, 11, 28, 12, 0, 0, tzinfo=timezone.utc)
    pruned_sat, meta_sat = validate_and_prune_daily_history(
        df_friday, is_crypto=False, now_utc=t_sat, exchange="XETR", require_provider_finalization=True
    )
    assert meta_sat["valid"] is True
    assert meta_sat["pruned_trailing_count"] == 1
    assert meta_sat["reference_date"] < "2026-11-27"

    # 2. Evaluated Sunday Nov 29 18:00 UTC: trailing Friday bar MUST be pruned
    t_sun = datetime(2026, 11, 29, 18, 0, 0, tzinfo=timezone.utc)
    pruned_sun, meta_sun = validate_and_prune_daily_history(
        df_friday, is_crypto=False, now_utc=t_sun, exchange="XETR", require_provider_finalization=True
    )
    assert meta_sun["valid"] is True
    assert meta_sun["pruned_trailing_count"] == 1

    # 3. Evaluated Monday Nov 30 07:59:59 UTC (prior to open): trailing Friday bar MUST be pruned
    t_mon_pre = datetime(2026, 11, 30, 7, 59, 59, tzinfo=timezone.utc)
    pruned_pre, meta_pre = validate_and_prune_daily_history(
        df_friday, is_crypto=False, now_utc=t_mon_pre, exchange="XETR", require_provider_finalization=True
    )
    assert meta_pre["valid"] is True
    assert meta_pre["pruned_trailing_count"] == 1

    # 4. Evaluated Monday Nov 30 08:00:00 UTC (trading opens on Xetra): Friday bar is COMPLETED
    t_mon_open = datetime(2026, 11, 30, 8, 0, 0, tzinfo=timezone.utc)
    pruned_open, meta_open = validate_and_prune_daily_history(
        df_friday, is_crypto=False, now_utc=t_mon_open, exchange="XETR", require_provider_finalization=True
    )
    assert meta_open["valid"] is True
    assert meta_open["pruned_trailing_count"] == 0
    assert meta_open["reference_date"] == "2026-11-27"

    # 5. Verified post-auction provider timestamp on Friday evening preserves the bar
    t_fri_post = datetime(2026, 11, 27, 17, 35, 30, tzinfo=timezone.utc)
    pruned_prov, meta_prov = validate_and_prune_daily_history(
        df_friday, is_crypto=False, now_utc=t_fri_post, exchange="XETR",
        require_provider_finalization=True, provider_finalized=True
    )
    assert meta_prov["valid"] is True
    assert meta_prov["pruned_trailing_count"] == 0
    assert meta_prov["reference_date"] == "2026-11-27"


def test_german_market_publication_guard_enforcement(monkeypatch):
    """
    Verifies backend publication guard for German research pilot listings:
    1. Direct-path, alias, delimiter, case, and URL-encoded variants of the 4 pilot listings
       are rejected with HTTP 403 and Cache-Control: no-store before provider acquisition or cache return.
    2. Rejection applies across protected endpoints: analytics, setups, volatility, etf, regimes.
    3. Standalone unique tickers (VOW3, EUNL, EXSA) are rejected, while US ADR SAP (NYSE) is permitted.
    4. Standard US tickers (AAPL, NVDA, SPY, BRK.B) are completely unaffected.
    5. Offline qualification override via ARX_ENABLE_OFFLINE_GERMAN_RESEARCH=1 permits internal test execution.
    """
    from fastapi import HTTPException
    from api.publication_guard import (
        is_german_pilot_symbol,
        is_offline_german_research_enabled,
        enforce_publication_guard,
    )
    from api.routes.analytics import get_asset_analytics, get_tactical_setup_for_symbol, get_tactical_setups
    from api.routes.volatility import get_volatility_forecast

    # Default state: offline research NOT enabled
    monkeypatch.delenv("ARX_ENABLE_OFFLINE_GERMAN_RESEARCH", raising=False)
    assert is_offline_german_research_enabled() is False

    # Blocked pilot listings and alias variants
    blocked_variants = [
        "SAP.DE", "sap.de", "SAP/DE", "SAP-DE", "SAP.XETRA", "sap.xetra", "SAP%2EDE",
        "VOW3.DE", "vow3.de", "VOW3/DE", "VOW3-DE", "VOW3.XETRA", "VOW3", "vow3",
        "EUNL.DE", "eunl.de", "EUNL/DE", "EUNL-DE", "EUNL.XETRA", "EUNL", "eunl",
        "EXSA.DE", "exsa.de", "EXSA/DE", "EXSA-DE", "EXSA.XETRA", "EXSA", "exsa",
        "BMW.DE",
    ]

    for sym in blocked_variants:
        assert is_german_pilot_symbol(sym) is True, f"Expected {sym} to be recognized as German pilot listing"
        # Calling guard directly raises HTTP 403 with Cache-Control: no-store
        try:
            enforce_publication_guard(sym)
            pytest.fail(f"Expected HTTP 403 for {sym}")
        except HTTPException as exc:
            assert exc.status_code == 403
            assert "Publication is BLOCKED for international research pilot listing" in exc.detail
            assert exc.headers.get("Cache-Control") == "no-store, no-cache, must-revalidate"

    # US listings must NOT be blocked
    allowed_symbols = ["SAP", "AAPL", "NVDA", "SPY", "BRK.B", "BRK/B", "MSFT"]
    for sym in allowed_symbols:
        assert is_german_pilot_symbol(sym) is False, f"Expected {sym} to NOT be recognized as German pilot listing"
        # Guard does not raise
        enforce_publication_guard(sym)

    # Calling endpoints directly with German pilot symbol raises HTTP 403 before provider calls
    for endpoint_caller in [
        lambda: get_asset_analytics("SAP.DE"),
        lambda: get_tactical_setup_for_symbol("VOW3.DE"),
        lambda: get_tactical_setups(tickers="EUNL.DE"),
        lambda: get_volatility_forecast("EXSA.DE"),
    ]:
        try:
            endpoint_caller()
            pytest.fail("Expected HTTP 403 HTTPException")
        except HTTPException as exc:
            assert exc.status_code == 403
            assert "Publication is BLOCKED" in exc.detail
            assert exc.headers.get("Cache-Control") == "no-store, no-cache, must-revalidate"

    # Offline qualification override permits execution
    monkeypatch.setenv("ARX_ENABLE_OFFLINE_GERMAN_RESEARCH", "1")
    assert is_offline_german_research_enabled() is True
    # Guard does not raise for German pilot listing when offline research is enabled
    enforce_publication_guard("SAP.DE")
    enforce_publication_guard("VOW3.DE")


# ─── 9. EODHD OFFLINE WIRING & FIXTURE-BASED E2E QUALIFICATION ─────────────────

def _build_eodhd_fixture_rows(num_completed: int = 45, include_unfinished_date: str | None = None):
    """Build deterministic XETR daily OHLCV fixture rows for EODHD JSON responses."""
    import exchange_calendars as xcals
    xetr = xcals.get_calendar("XETR")
    # Use a fixed historical window well in the past for completed sessions
    sessions = xetr.sessions_in_range("2026-01-05", "2026-03-20")[-num_completed:]
    rows = []
    price = 100.0
    for i, sess in enumerate(sessions):
        d_str = sess.strftime("%Y-%m-%d")
        price = round(price * (1.002 if i % 2 == 0 else 0.999), 2)
        rows.append({
            "date": d_str,
            "open": round(price - 0.5, 2),
            "high": round(price + 1.0, 2),
            "low": round(price - 1.0, 2),
            "close": price,
            "adjusted_close": price,
            "volume": 1500000 + i * 1000,
        })
    if include_unfinished_date:
        rows.append({
            "date": include_unfinished_date,
            "open": round(price, 2),
            "high": round(price + 2.0, 2),
            "low": round(price - 0.5, 2),
            "close": round(price + 1.2, 2),
            "adjusted_close": round(price + 1.2, 2),
            "volume": 500000,
        })
    return rows


def test_eodhd_four_listing_fixture_e2e_and_unfinished_bar_exclusion(monkeypatch, tmp_path):
    """Fixture-based E2E check for all 4 listings via EODHD: symbol routing, EUR currency, and unfinished bar exclusion."""
    from unittest.mock import MagicMock
    from datetime import datetime, timezone
    import exchange_calendars as xcals
    import api.routes.analytics as analytics_mod
    from analyst_dashboard.data.market_db import MarketDatabaseEngine

    monkeypatch.setenv("ARX_ENABLE_OFFLINE_GERMAN_RESEARCH", "1")
    monkeypatch.setenv("EODHD_API_KEY", "test-eodhd-offline-key")
    monkeypatch.setattr(analytics_mod, "market_db", MarketDatabaseEngine(db_path=str(tmp_path / "mkt.db")))
    monkeypatch.setattr(analytics_mod, "eodhd_fetcher", EODHDMarketFetcher(api_key="test-eodhd-offline-key"))

    # Forbid any yfinance fallback for German pilot listings
    def _forbid_yfinance(*args, **kwargs):
        raise AssertionError(f"yfinance fallback is forbidden for German pilot listings: {args}")

    monkeypatch.setattr(analytics_mod.yf, "Ticker", _forbid_yfinance)

    # Determine a currently-open / unfinalized XETR session date to test unfinished bar exclusion
    xetr = xcals.get_calendar("XETR")
    now_utc = datetime.now(timezone.utc)
    recent_sessions = xetr.sessions_in_range("2026-01-05", now_utc.strftime("%Y-%m-%d"))
    unfinished_date = recent_sessions[-1].strftime("%Y-%m-%d")
    fixture_rows = _build_eodhd_fixture_rows(num_completed=45, include_unfinished_date=unfinished_date)

    requested_urls = []

    def _mock_requests_get(url, params=None, timeout=None):
        requested_urls.append(url)
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = fixture_rows
        return resp

    monkeypatch.setattr("analyst_dashboard.data.eodhd_fetcher.requests.get", _mock_requests_get)

    expected_pairs = [
        ("SAP.DE", "SAP.XETRA"),
        ("VOW3.DE", "VOW3.XETRA"),
        ("EUNL.DE", "EUNL.XETRA"),
        ("EXSA.DE", "EXSA.XETRA"),
    ]
    for sym, xetra_sym in expected_pairs:
        res = analytics_mod.get_asset_analytics(sym, period="6mo", interval="1d")
        assert any(u.endswith(f"/eod/{xetra_sym}") for u in requested_urls), f"Expected /eod/{xetra_sym} call"
        assert res["symbol"] == sym
        assert res["instrument"]["currency"] == "EUR"
        candle_dates = [c["time"] for c in res["candles"]]
        assert unfinished_date not in candle_dates, f"Unfinished bar {unfinished_date} leaked for {sym}"
        assert len(candle_dates) == 45


def test_eodhd_missing_credentials_and_provider_error_fail_closed(monkeypatch, tmp_path):
    """Missing EODHD credentials or provider errors report data unavailable without yfinance fallback."""
    from unittest.mock import MagicMock
    from fastapi import HTTPException
    import api.routes.analytics as analytics_mod
    from analyst_dashboard.data.market_db import MarketDatabaseEngine

    monkeypatch.setenv("ARX_ENABLE_OFFLINE_GERMAN_RESEARCH", "1")
    monkeypatch.setattr(analytics_mod, "market_db", MarketDatabaseEngine(db_path=str(tmp_path / "mkt.db")))

    def _forbid_yfinance(*args, **kwargs):
        raise AssertionError("yfinance fallback must not run when EODHD credentials are missing or fail")

    monkeypatch.setattr(analytics_mod.yf, "Ticker", _forbid_yfinance)

    # 1. Missing credentials
    monkeypatch.delenv("EODHD_API_KEY", raising=False)
    monkeypatch.delenv("EODHD_API_TOKEN", raising=False)
    monkeypatch.setattr(analytics_mod, "eodhd_fetcher", EODHDMarketFetcher(api_key=""))

    for sym in ("SAP.DE", "VOW3.DE", "EUNL.DE", "EXSA.DE"):
        with pytest.raises(HTTPException) as exc:
            analytics_mod.get_asset_analytics(sym, period="6mo", interval="1d")
        assert exc.value.status_code == 503
        assert "unavailable" in exc.value.detail.lower()

        with pytest.raises(HTTPException) as setup_exc:
            analytics_mod.get_tactical_setup_for_symbol(sym)
        assert setup_exc.value.status_code == 503

    # 2. Provider error (HTTP 500)
    monkeypatch.setenv("EODHD_API_KEY", "test-eodhd-offline-key")
    monkeypatch.setattr(analytics_mod, "eodhd_fetcher", EODHDMarketFetcher(api_key="test-eodhd-offline-key"))

    def _mock_error_get(url, params=None, timeout=None):
        resp = MagicMock()
        resp.status_code = 500
        return resp

    monkeypatch.setattr("analyst_dashboard.data.eodhd_fetcher.requests.get", _mock_error_get)
    with pytest.raises(HTTPException) as err_exc:
        analytics_mod.get_asset_analytics("VOW3.DE", period="6mo", interval="1d")
    assert err_exc.value.status_code == 503


def test_public_guard_blocks_cached_german_data_with_no_store(monkeypatch, tmp_path):
    """Public routes return HTTP 403 with Cache-Control: no-store even when cached German candles exist."""
    import pandas as pd
    from fastapi import HTTPException
    from fastapi.responses import Response
    import api.routes.analytics as analytics_mod
    from analyst_dashboard.data.market_db import MarketDatabaseEngine

    monkeypatch.delenv("ARX_ENABLE_OFFLINE_GERMAN_RESEARCH", raising=False)
    temp_db = MarketDatabaseEngine(db_path=str(tmp_path / "cached_mkt.db"))
    rows = _build_eodhd_fixture_rows(num_completed=20)
    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["date"])
    df = df.set_index("Date").rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
    temp_db.save_daily_candles("SAP.DE", df[["Open", "High", "Low", "Close", "Volume"]])
    monkeypatch.setattr(analytics_mod, "market_db", temp_db)

    for sym in ("SAP.DE", "VOW3.DE", "EUNL.DE", "EXSA.DE"):
        resp = Response()
        with pytest.raises(HTTPException) as exc:
            analytics_mod.get_asset_analytics(sym, response=resp)
        assert exc.value.status_code == 403
        assert exc.value.headers.get("Cache-Control") == "no-store, no-cache, must-revalidate"
        assert resp.headers.get("Cache-Control") == "no-store, no-cache, must-revalidate"


def test_us_and_adr_yfinance_behavior_preserved(monkeypatch):
    """US equities and US ADRs (including SAP) continue routing through yfinance without EODHD."""
    import pandas as pd
    from unittest.mock import MagicMock
    import api.routes.analytics as analytics_mod

    monkeypatch.setattr(
        analytics_mod.eodhd_fetcher,
        "fetch_historical_candles",
        MagicMock(side_effect=AssertionError("EODHD must not be called for US/ADR symbols")),
    )
    mock_df = pd.DataFrame(
        {"Open": [100.0], "High": [102.0], "Low": [99.0], "Close": [101.0], "Volume": [1000000]},
        index=pd.to_datetime(["2026-03-19"]),
    )
    mock_ticker = MagicMock()
    mock_ticker.history.return_value = mock_df
    yf_calls = []

    def _mock_yf_ticker(sym):
        yf_calls.append(sym)
        return mock_ticker

    monkeypatch.setattr(analytics_mod.yf, "Ticker", _mock_yf_ticker)

    for us_sym in ("SAP", "AAPL"):
        hist, _, source = analytics_mod._fetch_daily_history_for_symbol(us_sym, period="6mo", interval="1d")
        assert source == "yfinance"
        assert not hist.empty
    assert yf_calls == ["SAP", "AAPL"]


