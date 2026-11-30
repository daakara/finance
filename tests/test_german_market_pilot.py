"""
tests/test_german_market_pilot.py

Comprehensive Offline Test Suite for ARX German Market Research Pilot.
Validates:
1. Explicit Listing Identity (ISIN, MIC, Share Class, Currency, Exchange Timezone).
2. Collision Prevention (SAP.DE vs US ADR SAP; VOW3.DE vs ordinary VOW).
3. OpenFIGI Venue Context, "Preference" mapping, and Composite vs Venue FIGI.
4. Bounded Asset Discovery (SAP.DE, VOW3.DE, EUNL.DE, EXSA.DE by Ticker, Name, ISIN, WKN).
5. XETR Calendar Session Completion (17:35 CET closing auction; no pruning during open US hours).
6. EODHD Symbol Formatting (preserves .XETRA and .DE; never appends .US to non-US tickers).
7. Cross-Currency FX Safety Gate (UNAVAILABLE for EUR without verified FX rate; 0 shares).
8. 30-Observation Cornish-Fisher VaR Floor on Xetra assets.
9. Independent Gating (SEC Form 4, FINRA dark pool unavailable for German listings).
"""

import os
from datetime import datetime, timezone
import pandas as pd
import pytest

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

    # Normalize SAP.DE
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
        classification_status=ClassificationStatus.VERIFIED,
        raw_security_type="Depositary Receipt",
        figi="BBG000BWT1S6",
        composite_figi="BBG000BWT1S6",
    )
    sap_us = engine.normalize("SAP", alpaca_evidence=alpaca_adr, openfigi_evidence=openfigi_adr)

    assert sap_us.symbol == "SAP"
    assert sap_us.provider_symbol == "SAP"
    assert sap_us.security_type == SecurityType.ADR
    assert sap_us.currency == "USD"
    assert sap_us.primary_exchange == "NYSE"
    assert sap_us.isin is None or sap_us.isin != sap_de.isin
    assert sap_us.symbol != sap_de.symbol


def test_german_pilot_normalization_vow3_de_dual_class_preferred():
    """Verifies VOW3.DE normalizes as Preferred and does not collide with ordinary VOW."""
    engine = SecurityMasterNormalizationEngine()

    vow3 = engine.normalize("VOW3.DE", alpaca_evidence=None, openfigi_evidence=None)

    assert vow3.symbol == "VOW3.DE"
    assert vow3.isin == "DE0007664039"
    assert vow3.share_class == "Preferred"
    assert vow3.security_type == SecurityType.PREFERRED
    assert vow3.currency == "EUR"
    assert vow3.primary_exchange == "XETRA"
    assert vow3.mic == "XETR"
    assert vow3.execution_eligibility == ExecutionEligibility.FAIL_CLOSED


def test_openfigi_preference_vocabulary_mapping():
    """Verifies OpenFIGI raw 'Preference' maps to SecurityType.PREFERRED."""
    adapter = OpenFIGISubtypeAdapter()
    assert "preference" in MAPPING_TABLE
    assert MAPPING_TABLE["preference"] == SecurityType.PREFERRED
    assert MAPPING_TABLE["preference shares"] == SecurityType.PREFERRED

    sec_type, status = adapter.normalize_security_type("Preference", None)
    assert sec_type == SecurityType.PREFERRED
    assert status == ClassificationStatus.VERIFIED


def test_ucits_etf_identity_and_fund_structure_distinction():
    """Verifies EUNL.DE (accumulating) and EXSA.DE (distributing) ETF normalization."""
    engine = SecurityMasterNormalizationEngine()

    eunl = engine.normalize("EUNL.DE", alpaca_evidence=None, openfigi_evidence=None)
    assert eunl.symbol == "EUNL.DE"
    assert eunl.isin == "IE00B4L5Y983"
    assert eunl.asset_class == AssetClass.ETF
    assert eunl.security_type == SecurityType.ETF
    assert eunl.share_class == "Accumulating"
    assert eunl.source_provenance.get("fund_structure") == "UCITS_ETF_ACCUMULATING"

    exsa = engine.normalize("EXSA.DE", alpaca_evidence=None, openfigi_evidence=None)
    assert exsa.symbol == "EXSA.DE"
    assert exsa.isin == "DE0002635307"
    assert exsa.asset_class == AssetClass.ETF
    assert exsa.security_type == SecurityType.ETF
    assert exsa.share_class == "Distributing"
    assert exsa.source_provenance.get("fund_structure") == "UCITS_ETF_DISTRIBUTING"


def test_alpaca_adapter_guards_against_non_us_symbols():
    """Verifies Alpaca adapter fails closed on German listings without making external calls."""
    adapter = AlpacaIdentityAdapter(api_key_id="mock", api_secret_key="mock")

    for sym in ["SAP.DE", "VOW3.DE", "EUNL.DE", "EXSA.DE"]:
        ev = adapter.fetch_asset_evidence(sym)
        assert not ev.success
        assert ev.error_message == "NON_US_SYMBOL_UNSUPPORTED"
        assert ev.listing_status == ListingStatus.UNVERIFIED


# ─── 2. REPOSITORY & PERSISTENCE ROUND-TRIP ─────────────────────────────────

def test_security_master_persistence_preserves_german_listing_fields():
    """Verifies SQLite repository preserves ISIN, MIC, share_class, currency, and timezone."""
    repo = SecurityMasterRepository(db_path=":memory:")
    engine = SecurityMasterNormalizationEngine()

    inst = engine.normalize("SAP.DE", None, None)
    repo.save(inst)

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


# ─── 3. ASSET DISCOVERY (BOUNDED 4-LISTING CATALOG) ─────────────────────────

def test_asset_discovery_german_pilot_symbols():
    """Verifies discovery finds the four German pilot listings by ticker, ISIN, WKN, and name."""
    discovery = AssetDirectoryDiscovery(loader=lambda: [])

    # Search by ticker
    res_sap = discovery.search("SAP.DE")
    assert any(r["symbol"] == "SAP.DE" for r in res_sap["results"])

    res_vow3 = discovery.search("VOW3.DE")
    assert any(r["symbol"] == "VOW3.DE" for r in res_vow3["results"])

    # Search by ISIN
    res_isin = discovery.search("DE0007164600")
    assert any(r["symbol"] == "SAP.DE" for r in res_isin["results"])

    # Search by WKN
    res_wkn = discovery.search("A0RPWH")
    assert any(r["symbol"] == "EUNL.DE" for r in res_wkn["results"])

    # Search by Name
    res_name = discovery.search("Volkswagen")
    assert any(r["symbol"] == "VOW3.DE" for r in res_name["results"])

    res_exsa = discovery.search("EXSA.DE")
    assert any(r["symbol"] == "EXSA.DE" for r in res_exsa["results"])


# ─── 4. EODHD TICKER FORMATTING ──────────────────────────────────────────────

def test_eodhd_ticker_formatting_preserves_german_suffixes():
    """Verifies EODHD ticker formatter preserves .XETRA and .DE without appending .US."""
    assert format_eodhd_ticker("SAP.DE") == "SAP.XETRA"
    assert format_eodhd_ticker("VOW3.DE") == "VOW3.XETRA"
    assert format_eodhd_ticker("EUNL.XETRA") == "EUNL.XETRA"
    assert format_eodhd_ticker("AAPL") == "AAPL.US"
    assert format_eodhd_ticker("MSFT.US") == "MSFT.US"
    assert format_eodhd_ticker("BTC-USD") == "BTC-USD.CC"


# ─── 5. XETR CALENDAR & SESSION COMPLETION (17:35 CET) ───────────────────────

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


def test_xetr_session_completion_at_1735_cet():
    """Verifies 17:35 CET closing auction completion logic for Xetra."""
    # A trading day: 2026-05-04 (Monday, active Xetra session)
    # Continuous trading closes at 17:30 CET (15:30 UTC in CEST summer time, UTC+2).
    # With 5-min closing auction buffer, completion is 17:35 CET (15:35 UTC).

    bar_ts = pd.Timestamp("2026-05-04")

    # 1. During open continuous trading at 14:00 UTC (16:00 CEST)
    open_time = datetime(2026, 5, 4, 14, 0, 0, tzinfo=timezone.utc)
    state_open = get_daily_bar_session_state(bar_ts, now_utc=open_time, exchange="XETR")
    assert state_open == "CURRENT_OPEN_SESSION"

    # 2. At 15:32 UTC (17:32 CEST): continuous closed, but closing auction in progress
    auction_time = datetime(2026, 5, 4, 15, 32, 0, tzinfo=timezone.utc)
    state_auction = get_daily_bar_session_state(bar_ts, now_utc=auction_time, exchange="XETR")
    assert state_auction == "CURRENT_OPEN_SESSION"

    # 3. At 15:36 UTC (17:36 CEST): closing auction concluded -> COMPLETED_EXCHANGE_SESSION
    completed_time = datetime(2026, 5, 4, 15, 36, 0, tzinfo=timezone.utc)
    state_completed = get_daily_bar_session_state(bar_ts, now_utc=completed_time, exchange="XETR")
    assert state_completed == "COMPLETED_EXCHANGE_SESSION"


def test_german_daily_bar_not_pruned_while_us_markets_open():
    """Verifies German daily bar completed at 17:35 CET is NOT pruned at 18:00 CET (12:00 EST)."""
    import exchange_calendars as xcals
    cal = xcals.get_calendar("XETR")
    # Take 35 actual Xetra trading sessions ending on 2026-05-04
    dates = cal.sessions_in_range("2026-03-01", "2026-05-04")[-35:]
    df = pd.DataFrame({
        "Open": [150.0 + i for i in range(35)],
        "High": [155.0 + i for i in range(35)],
        "Low": [148.0 + i for i in range(35)],
        "Close": [152.0 + i for i in range(35)],
        "Volume": [1000000 for _ in range(35)],
    }, index=dates)

    # Evaluation time: 2026-05-04 at 16:30 UTC (18:30 CEST in Germany, 12:30 EDT in New York)
    # German market is closed (completed at 17:35 CEST). US market is OPEN at lunch.
    now_utc = datetime(2026, 5, 4, 16, 30, 0, tzinfo=timezone.utc)

    # When exchange="XETR" is passed:
    pruned_df, meta = validate_and_prune_daily_history(df, is_crypto=False, now_utc=now_utc, exchange="XETR")

    assert meta["valid"] is True
    # The last bar must NOT be pruned!
    assert meta["pruned_trailing_count"] == 0
    assert len(pruned_df) == 35


# ─── 6. CROSS-CURRENCY FX SAFETY GATE ────────────────────────────────────────

def test_position_sizing_cross_currency_fx_safety_gate():
    """Verifies EUR asset on USD account fails closed to UNAVAILABLE with 0 executable shares."""
    # Attempting to size a position for EUR asset on USD account without verified FX rate
    res = ConfluenceEngine.calculate_position_size(
        account_equity=100000.0,
        risk_pct=1.0,
        entry_price=160.0,
        stop_loss=150.0,
        take_profit_1=180.0,
        currency="EUR",
        account_currency="USD",
        fx_conversion_rate=None,
    )

    assert res["isExecutable"] is False
    assert res["executableShares"] == 0
    assert res["shares"] == 0
    assert res["positionValue"] == 0.0
    assert res["status"] == "UNAVAILABLE"
    assert res["reason"] == "FX_CONVERSION_UNSUPPORTED"
    assert "FX_CONVERSION_UNSUPPORTED" in res["error"]
    assert "Cross-currency FX conversion" in res["guidance"]

    # When verified live FX rate is supplied (e.g. 1.08), sizing is permitted
    res_with_fx = ConfluenceEngine.calculate_position_size(
        account_equity=100000.0,
        risk_pct=1.0,
        entry_price=160.0,
        stop_loss=150.0,
        take_profit_1=180.0,
        currency="EUR",
        account_currency="USD",
        fx_conversion_rate=1.08,
    )
    assert res_with_fx["isExecutable"] is True
    assert res_with_fx["executableShares"] > 0


# ─── 7. INDEPENDENT GATING (FINRA, SEC FORM 4) ───────────────────────────────

def test_finra_dark_pool_unavailable_for_german_listings():
    """Verifies FINRA ATS transparency returns unavailable for German listings."""
    fetcher = FinraTransparencyFetcher()
    for sym in ["SAP.DE", "VOW3.DE", "EUNL.DE", "EXSA.DE"]:
        metrics = fetcher.get_ats_metrics(sym)
        assert metrics is None


# ─── 8. CORNISH-FISHER 30-OBSERVATION FLOOR ─────────────────────────────────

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


# ─── 9. OPENFIGI PARAMETERIZATION & AMBIGUOUS VENUE MATCHING ────────────────

def test_openfigi_parameterization_and_ambiguity_handling():
    """Verifies OpenFIGI parameterization with venue context and ambiguous multi-venue handling."""
    from unittest.mock import MagicMock

    adapter = OpenFIGISubtypeAdapter()
    mock_session = MagicMock()

    # Ambiguous response with conflicting types for the same exchange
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

    # When multiple candidates on target exchange have conflicting types, fail closed to UNVERIFIED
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

