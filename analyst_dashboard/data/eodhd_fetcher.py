"""High-Performance Market Data Fetcher & Failover Pipeline (EODHD & Financial APIs)."""

import os
import logging
import requests
import pandas as pd
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

def resolve_eodhd_credential() -> str:
    """Resolves EODHD API credential from the environment using documented precedence.

    Documented Configuration Contract:
    1. EODHD_API_KEY (canonical repository configuration, per .env.example and render.yaml)
    2. EODHD_API_TOKEN (supported alias matching official EODHD API query parameter nomenclature)

    If both are set, EODHD_API_KEY takes precedence.
    """
    key = os.getenv("EODHD_API_KEY")
    if key and key.strip():
        return key.strip()
    token = os.getenv("EODHD_API_TOKEN")
    if token and token.strip():
        return token.strip()
    return ""


DEFAULT_EODHD_KEY = resolve_eodhd_credential()


# Authoritative per-provider symbol mapping for German research pilot listings
GERMAN_PILOT_PROVIDER_SYMBOL_MAP: Dict[str, Dict[str, str]] = {
    "SAP.DE": {
        "yfinance": "SAP.DE",
        "eodhd": "SAP.XETRA",
        "openfigi_ticker": "SAP GY",
        "isin": "DE0007164600",
    },
    "VOW3.DE": {
        "yfinance": "VOW3.DE",
        "eodhd": "VOW3.XETRA",
        "openfigi_ticker": "VOW3 GY",
        "isin": "DE0007664039",
    },
    "EUNL.DE": {
        "yfinance": "EUNL.DE",
        "eodhd": "EUNL.XETRA",
        "openfigi_ticker": "EUNL GY",
        "isin": "IE00B4L5Y983",
    },
    "EXSA.DE": {
        "yfinance": "EXSA.DE",
        "eodhd": "EXSA.XETRA",
        "openfigi_ticker": "EXSA GY",
        "isin": "DE0002635307",
    },
}


def format_eodhd_ticker(symbol: str) -> str:
    """Formats ticker symbol for EODHD API using explicit per-provider mapping and Xetra conventions.

    EODHD requires '.XETRA' exchange code for Deutsche Börse Xetra instruments (e.g. 'SAP.XETRA').
    Yahoo Finance '.DE' suffixes MUST NOT be forwarded to EODHD as '.DE' since '.DE' is not a valid EODHD exchange code.
    """
    upper = symbol.upper().strip()
    if upper in GERMAN_PILOT_PROVIDER_SYMBOL_MAP:
        return GERMAN_PILOT_PROVIDER_SYMBOL_MAP[upper]["eodhd"]
    if "-" in upper:  # Crypto (e.g. BTC-USD -> BTC-USD.CC)
        return f"{upper}.CC"
    if upper.endswith(".XETRA") or upper.endswith(".F"):
        return upper
    if upper.endswith(".DE"):
        return f"{upper[:-3]}.XETRA"
    if upper.endswith(".US"):
        return upper
    if "." in upper:
        return upper
    return f"{upper}.US"


class EODHDMarketFetcher:
    """Institutional real-time quote, intraday tape, and EOD historical candlestick fetcher."""

    BASE_URL = "https://eodhd.com/api"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = (api_key if api_key is not None else resolve_eodhd_credential()).strip()

    def is_configured(self) -> bool:
        """Returns True only when an API key is present."""
        return bool(self.api_key and self.api_key.strip())

    def fetch_realtime_quote(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Fetch live ticker snapshot including bid/ask, VWAP proxy, and 24h change."""
        if not self.is_configured():
            return None

        ticker_code = format_eodhd_ticker(symbol)

        url = f"{self.BASE_URL}/real-time/{ticker_code}"
        params = {"api_token": self.api_key, "fmt": "json"}

        try:
            resp = requests.get(url, params=params, timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                if data and "close" in data and data["close"] > 0:
                    return data
        except Exception as e:
            logger.warning(f"EODHD realtime fetch failed for {symbol}: {e}")

        return None

    def fetch_historical_candles(self, symbol: str, period_days: int = 365) -> Optional[pd.DataFrame]:
        """Fetch EOD historical OHLCV candles as a clean Pandas DataFrame."""
        if not self.is_configured():
            return None

        ticker_code = format_eodhd_ticker(symbol)

        url = f"{self.BASE_URL}/eod/{ticker_code}"
        params = {
            "api_token": self.api_key,
            "fmt": "json",
            "period": "d",
            "order": "a",
        }

        try:
            resp = requests.get(url, params=params, timeout=8)
            if resp.status_code == 200:
                rows = resp.json()
                if isinstance(rows, list) and len(rows) > 0:
                    df = pd.DataFrame(rows)
                    df["Date"] = pd.to_datetime(df["date"], errors="coerce")
                    df = df.dropna(subset=["Date"])
                    df = df.set_index("Date")
                    df = df.rename(columns={
                        "open": "Open",
                        "high": "High",
                        "low": "Low",
                        "close": "Close",
                        "volume": "Volume",
                    })
                    return df[["Open", "High", "Low", "Close", "Volume"]]
        except Exception as e:
            logger.warning(f"EODHD historical fetch failed for {symbol}: {e}")

        return None
