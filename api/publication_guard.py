"""
api/publication_guard.py

Publication Eligibility and Commercial Redistribution Guard for International Research Pilot Listings.

Invariants:
1. German research pilot listings (SAP.DE, VOW3.DE, EUNL.DE, EXSA.DE and exchange aliases)
   are restricted to offline research and qualification until commercial redistribution rights
   are formally contracted.
2. Direct-path, delimiter variants (e.g. SAP/DE, SAP-DE), exchange suffixes (e.g. .XETRA, .FRA),
   case variants, and URL-encoded symbols are normalized and rejected before provider acquisition
   or cached-data return.
3. Isolated offline qualification is permitted when ARX_ENABLE_OFFLINE_GERMAN_RESEARCH=1.
4. Blocked responses emit HTTP 403 with Cache-Control: no-store, no-cache, must-revalidate.
5. US listings (e.g. US ADR SAP, AAPL, NVDA, SPY, BRK.B) are completely unaffected.
"""

from __future__ import annotations

import os
import urllib.parse
from typing import Optional
from fastapi import HTTPException, Response

from analyst_dashboard.security_master.source_governance_policy import normalize_symbol_string

GERMAN_PILOT_CANONICAL_SYMBOLS = {"SAP.DE", "VOW3.DE", "EUNL.DE", "EXSA.DE"}
GERMAN_PILOT_STANDALONE_TICKERS = {"VOW3", "EUNL", "EXSA"}
GERMAN_PILOT_BASE_TICKERS = {"SAP", "VOW3", "EUNL", "EXSA"}
GERMAN_EXCHANGE_SUFFIXES = {".DE", ".XETRA", ".FRA", ".F", ".GER"}


def is_offline_german_research_enabled() -> bool:
    """Checks whether offline German research qualification is explicitly enabled."""
    return os.getenv("ARX_ENABLE_OFFLINE_GERMAN_RESEARCH", "0").lower() in ("1", "true", "yes", "enabled")


def is_german_pilot_symbol(raw_symbol: Optional[str]) -> bool:
    """Identifies German research pilot listings and exchange-specific aliases.

    Distinguishes German ordinary/preferred/ETF listings from US ADRs
    (e.g. SAP.DE vs US ADR SAP) and protects against delimiter/alias variations.
    """
    if not raw_symbol:
        return False
    unquoted = urllib.parse.unquote(str(raw_symbol))
    norm = normalize_symbol_string(unquoted)
    if not norm:
        return False
    if norm in GERMAN_PILOT_CANONICAL_SYMBOLS:
        return True
    if norm in GERMAN_PILOT_STANDALONE_TICKERS:
        return True
    parts = norm.split(".", 1)
    if len(parts) == 2:
        base, sfx = parts[0], "." + parts[1]
        if base in GERMAN_PILOT_BASE_TICKERS and sfx in GERMAN_EXCHANGE_SUFFIXES:
            return True
        if sfx in (".DE", ".XETRA"):
            return True
    return False


def enforce_publication_guard(
    symbol: Optional[str],
    response: Optional[Response] = None,
) -> None:
    """Enforces backend publication guard for German research pilot listings.

    Prevents unauthorized market data acquisition, cached-data return, or public
    display of German pilot listings until commercial redistribution rights are contracted.

    Permits isolated offline qualification when ARX_ENABLE_OFFLINE_GERMAN_RESEARCH=1.
    """
    if not symbol:
        return
    if is_offline_german_research_enabled():
        return
    if is_german_pilot_symbol(symbol):
        if response is not None and hasattr(response, "headers"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        raise HTTPException(
            status_code=403,
            detail=(
                f"Publication is BLOCKED for international research pilot listing '{symbol}'. "
                "Market data publication is unavailable pending commercial redistribution agreements."
            ),
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )
