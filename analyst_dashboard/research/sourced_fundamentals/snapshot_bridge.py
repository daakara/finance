"""NVDA-only offline 10-Q/10-K -> MarketDatabaseEngine snapshot bridge.

Reuses retained SEC EDGAR submissions/companyfacts via `load_offline_fundamentals`
and `compute_derived_metrics`, maps audited fundamentals into the metrics consumed
by `ConfluenceEngine`, carries full filing lineage (`accession_number`, `source`,
`period_end`, `filing_date`, `acceptance_datetime`, `available_from`), and
preserves `HOLD_SEC_001` unless explicitly released for rehearsal or review.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from analyst_dashboard.data.market_db import MarketDatabaseEngine
from analyst_dashboard.provenance.evidence_contract import evaluate_factor_provenance
from analyst_dashboard.research.sourced_fundamentals.calculations import compute_derived_metrics
from analyst_dashboard.research.sourced_fundamentals.offline_reader import (
    HOLDING_CODE_DEFAULT,
    load_offline_fundamentals,
)


def is_nvda_sec_fundamentals_publish_enabled() -> bool:
    """Return True only when explicit opt-in release env flag is enabled."""
    return os.environ.get("ARX_NVDA_SEC_FUNDAMENTALS_PUBLISH", "false").strip().lower() == "true"


def _normalize_sec_source(reporting_form: Optional[str]) -> str:
    """Map SEC form string ('10-Q', '10-K') to canonical AUTHENTIC_SOURCES token."""
    raw = str(reporting_form or "").strip().upper()
    if raw.startswith("10-K"):
        return "sec_10k"
    if raw.startswith("10-Q"):
        return "sec_10q"
    return "sec_edgar"


def _derive_quality_score(derived: Any) -> Optional[int]:
    """Deterministically score audited quality metrics (ROIC, margins, FCF conversion)."""
    roic = getattr(derived, "roic_pct", None)
    op_margin = getattr(derived, "operating_margin_pct", None)
    fcf_conv = getattr(derived, "fcf_conversion_ebit_pct", None)
    net_margin = getattr(derived, "net_margin_pct", None)

    components = []
    if roic is not None:
        # 40%+ ROIC -> 99, scaled linearly from 0% -> 40
        components.append((min(99.0, max(30.0, 40.0 + float(roic) * 1.4)), 0.40))
    if op_margin is not None:
        components.append((min(99.0, max(30.0, 35.0 + float(op_margin) * 1.0)), 0.25))
    if fcf_conv is not None:
        components.append((min(99.0, max(30.0, 35.0 + float(fcf_conv) * 0.65)), 0.20))
    if net_margin is not None:
        components.append((min(99.0, max(30.0, 35.0 + float(net_margin) * 1.0)), 0.15))

    if not components:
        return None
    total_w = sum(w for _, w in components)
    return int(round(sum(s * w for s, w in components) / total_w))


def build_nvda_offline_factor_snapshot(
    raw_base_dir: Optional[Path] = None,
    current_price: Optional[float] = None,
) -> Dict[str, Any]:
    """Build an NVDA-only factor snapshot payload from retained offline 10-Q/10-K evidence.

    Raises ValueError if required filing lineage or pillar metrics are missing, or if
    the evidence date is ineligible (future or stale).
    """
    offline_result = load_offline_fundamentals("NVDA", raw_base_dir=raw_base_dir)
    prov = offline_result.provenance
    derived = compute_derived_metrics(offline_result.fundamentals, {})

    accession_number = prov.get("accessionNumber")
    period_end = prov.get("latestReportedPeriod")
    filing_date = prov.get("filingDate")
    acceptance_datetime = prov.get("acceptanceDateTime")
    available_from = acceptance_datetime
    source = _normalize_sec_source(prov.get("reportingForm"))

    missing_lineage = [
        name
        for name, val in (
            ("accession_number", accession_number),
            ("source", source),
            ("period_end", period_end),
            ("filing_date", filing_date),
            ("acceptance_datetime", acceptance_datetime),
            ("available_from", available_from),
        )
        if not val
    ]
    if missing_lineage:
        raise ValueError(f"NVDA offline 10-Q/10-K missing required lineage: {missing_lineage}")

    quality_score = _derive_quality_score(derived)
    if quality_score is None:
        raise ValueError("NVDA offline 10-Q/10-K lacks derived quality metrics required by fundamentals pillar.")

    snapshot: Dict[str, Any] = {
        "symbol": "NVDA",
        "source": source,
        "accession_number": accession_number,
        "as_of_date": period_end,
        "period_end": period_end,
        "filing_date": filing_date,
        "acceptance_datetime": acceptance_datetime,
        "available_from": available_from,
        "point_in_time_status": "POINT_IN_TIME",
        "qualityScore": quality_score,
        "growthScore": None,
        "valuationScore": None,
        "piotroskiFScore": None,
        "verdict": "Audited SEC Filing Profile",
        "holdingCode": prov.get("holdingCode", HOLDING_CODE_DEFAULT),
        "scoringHeld": bool(prov.get("scoringHeld", True)),
        "pillarSupportedMetrics": {
            "qualityScore": quality_score,
            "roic_pct": derived.roic_pct,
            "operating_margin_pct": derived.operating_margin_pct,
            "net_margin_pct": derived.net_margin_pct,
            "fcf_conversion_ebit_pct": derived.fcf_conversion_ebit_pct,
            "growthScore": None,
            "valuationScore": None,
            "piotroski_f": None,
        },
        "builtAtUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if current_price is not None:
        snapshot["currentPrice"] = float(current_price)

    verdict = evaluate_factor_provenance(snapshot, "NVDA", asset_class="EQUITY")
    if not verdict.get("isVerified"):
        raise ValueError(
            f"NVDA offline snapshot failed provenance validation: {verdict.get('disqualificationReason')}"
        )

    return snapshot


def publish_nvda_offline_snapshot(
    market_db: MarketDatabaseEngine,
    *,
    symbol: str = "NVDA",
    raw_base_dir: Optional[Path] = None,
    current_price: Optional[float] = None,
    allow_held_publish: bool = False,
) -> Dict[str, Any]:
    """Persist NVDA offline 10-Q/10-K snapshot to `market_db` only when hold is released."""
    clean_sym = symbol.upper().strip()
    if clean_sym != "NVDA":
        raise ValueError(f"NVDA-only snapshot bridge rejected symbol '{clean_sym}'.")

    if not (allow_held_publish or is_nvda_sec_fundamentals_publish_enabled()):
        return {
            "published": False,
            "symbol": "NVDA",
            "holdingCode": HOLDING_CODE_DEFAULT,
            "reason": f"Production scoring and publication held under {HOLDING_CODE_DEFAULT}.",
        }

    snapshot = build_nvda_offline_factor_snapshot(
        raw_base_dir=raw_base_dir,
        current_price=current_price,
    )
    market_db.save_factor_snapshot("NVDA", snapshot)
    return {
        "published": True,
        "symbol": "NVDA",
        "snapshot": snapshot,
    }
