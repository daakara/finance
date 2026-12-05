"""ARX Decision-State Hierarchy & Precedence Engine (Phase 20A).

Establishes the non-negotiable 6-state decision hierarchy with mutually exclusive precedence:
    UNVERIFIED (Precedence 1 - Highest)
        ↓
    INSUFFICIENT_DATA (Precedence 2)
        ↓
    STALE_DATA (Precedence 3)
        ↓
    EVIDENCE_INCOMPLETE (Precedence 4)
        ↓
    VALID_SETUP (Precedence 5)
        ↓
    ACTIONABLE_SETUP (Precedence 6 - Lowest Precedence / Highest Criteria)

Guarantees that contradictory states (e.g. INSUFFICIENT_DATA + ACTIONABLE_SETUP)
are mathematically and structurally impossible.
"""

from enum import Enum
from typing import Dict, Any, Optional, List
from analyst_dashboard.security_master.applicability import (
    get_required_evidence_for_instrument,
    InstrumentEvidenceContract,
)
from analyst_dashboard.security_master.models import SecurityType, AssetClass


class DecisionState(str, Enum):
    UNVERIFIED = "UNVERIFIED"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    STALE_DATA = "STALE_DATA"
    EVIDENCE_INCOMPLETE = "EVIDENCE_INCOMPLETE"
    VALID_SETUP = "VALID_SETUP"
    ACTIONABLE_SETUP = "ACTIONABLE_SETUP"


class DecisionHierarchyEngine:
    """Deterministic, pure evaluator of institutional decision states."""

    @staticmethod
    def normalize_stage(stage_val: Optional[Any]) -> Optional[int]:
        """Normalize integer, string, or descriptive stage phases into standard Minervini 1-4 integers."""
        if stage_val is None:
            return None
        if isinstance(stage_val, int):
            return stage_val
        if isinstance(stage_val, str):
            clean = stage_val.strip().lower()
            if "stage 4" in clean or "markdown" in clean or "correction" in clean:
                return 4
            elif "stage 2" in clean or "advancing" in clean or "growth" in clean or "vcp" in clean:
                return 2
            elif "stage 1" in clean or "basing" in clean or "accumulation" in clean:
                return 1
            elif "stage 3" in clean or "topping" in clean or "distribution" in clean:
                return 3
            elif clean.isdigit():
                return int(clean)
        return None

    @staticmethod
    def is_valid_intraday_stage(stage_val: Any) -> bool:
        """Verify if stage represents confirmed intraday momentum trend expansion."""
        if not stage_val or not isinstance(stage_val, str):
            return False
        clean = stage_val.strip().lower()
        return "intraday momentum" in clean or "trend expansion" in clean

    @staticmethod
    def resolve_decision_state(
        symbol: str,
        current_price: float,
        candle_count: int,
        freshness_status: str,
        has_fundamentals: bool,
        confluence_score: float,
        stage_phase: Optional[Any] = None,
        is_in_buy_zone: bool = False,
        risk_reward_ratio: Optional[float] = None,
        is_cataloged: bool = True,
        is_confirmed: bool = True,
        user_role: Optional[str] = None,
        security_type: Optional[Any] = None,
        asset_class: Optional[Any] = None,
        has_fund_profile: bool = True,
        execution_status: Optional[str] = None,
        execution_hazard: Optional[Any] = None,
        liquidity_status: Optional[str] = None,
        adv_20d: Optional[float] = None,
        liquidity_defense: Optional[Dict[str, Any]] = None,
        verified_pillar_count: Optional[int] = None,
        fundamental_provenance: Optional[Dict[str, Any]] = None,
        fundamental_evidence_status: Optional[str] = None,
        live_freshness: Optional[str] = None,
        market_session: Optional[str] = None,
        has_active_position: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Resolve the active decision state and execution eligibility following strict precedence."""
        clean_sym = symbol.upper().strip()

        # Ingest liquidity defense dictionary if provided
        if isinstance(liquidity_defense, dict):
            if execution_hazard is None:
                execution_hazard = liquidity_defense.get("execution_hazard")
            if liquidity_status is None:
                liquidity_status = liquidity_defense.get("evidence_status")
            if adv_20d is None:
                adv_20d = liquidity_defense.get("adv_20d_usd")

        # ── Canonical Security Master & Evidence Contract Resolution ─────────
        # Routes evidence requirements canonically through security master.
        # NEVER allows an instrument to fail on evidence classified NOT_APPLICABLE.
        if security_type is None and asset_class is None:
            if not is_cataloged:
                sec_type = SecurityType.UNKNOWN
                ass_class = None
            elif clean_sym in {"TEST", "MOCK", "SAMPLE"}:
                sec_type = SecurityType.COMMON_STOCK
                ass_class = AssetClass.EQUITY
            else:
                try:
                    from analyst_dashboard.security_master.service import get_security_master_service
                    repo_item = get_security_master_service().repository.get(clean_sym)
                    if repo_item and repo_item.security_type in (SecurityType.ETF, SecurityType.ADR, SecurityType.REIT):
                        sec_type = repo_item.security_type
                        ass_class = repo_item.asset_class
                    elif clean_sym in {"SPY", "QQQ", "IWM", "XLK", "DIA", "SOXX", "SMH", "XLF", "XLE", "VTI", "VOO"}:
                        sec_type = SecurityType.ETF
                        ass_class = AssetClass.ETF
                    else:
                        sec_type = SecurityType.COMMON_STOCK
                        ass_class = AssetClass.EQUITY
                except Exception:
                    if clean_sym in {"SPY", "QQQ", "IWM", "XLK", "DIA", "SOXX", "SMH", "XLF", "XLE", "VTI", "VOO"}:
                        sec_type = SecurityType.ETF
                        ass_class = AssetClass.ETF
                    else:
                        sec_type = SecurityType.COMMON_STOCK
                        ass_class = AssetClass.EQUITY
        else:
            sec_type = security_type
            ass_class = asset_class

        contract = get_required_evidence_for_instrument(sec_type, ass_class)

        # ── Precedence 1: UNVERIFIED ──────────────────────────────────────────
        # Fail closed for UNKNOWN instruments
        if contract.security_type == SecurityType.UNKNOWN or (security_type and str(security_type).upper() == "UNKNOWN"):
            return {
                "symbol": clean_sym,
                "state": DecisionState.UNVERIFIED.value,
                "label": "Unverified Instrument — Classification Unconfirmed",
                "isActionable": False,
                "canSizeTrade": False,
                "allowedActions": ["RESEARCH_PROFILE"],
                "disqualificationReason": "Unverified market identity: Instrument classification unconfirmed.",
            }

        if current_price <= 0 or candle_count == 0 or not is_cataloged or freshness_status == "UNAVAILABLE":
            return {
                "symbol": clean_sym,
                "state": DecisionState.UNVERIFIED.value,
                "label": "Unverified Asset — Disclosures Required",
                "isActionable": False,
                "canSizeTrade": False,
                "allowedActions": ["RESEARCH_PROFILE"],
                "disqualificationReason": "No verified real-time or historical exchange tape on record.",
            }

        # ── Precedence 2: INSUFFICIENT_DATA ───────────────────────────────────
        if candle_count < 50:
            return {
                "symbol": clean_sym,
                "state": DecisionState.INSUFFICIENT_DATA.value,
                "label": f"Insufficient History ({candle_count}/50 Sessions)",
                "isActionable": False,
                "canSizeTrade": False,
                "allowedActions": ["RESEARCH_PROFILE", "ADD_WATCHLIST"],
                "disqualificationReason": f"Requires minimum 50 daily trading sessions for trend validation; {candle_count} provided.",
            }

        # ── Precedence 3: STALE_DATA ──────────────────────────────────────────
        if freshness_status == "STALE_HISTORICAL":
            return {
                "symbol": clean_sym,
                "state": DecisionState.STALE_DATA.value,
                "label": "Stale Historical Tape (> 4 Days)",
                "isActionable": False,
                "canSizeTrade": False,
                "allowedActions": ["RESEARCH_PROFILE", "ADD_WATCHLIST"],
                "disqualificationReason": "Market data is historical/stale; live trade triggers are suspended.",
            }

        # ── Precedence 4: EVIDENCE_INCOMPLETE ─────────────────────────────────
        # Epistemic & Regulatory Invariants (Synthesis E Wave 3):
        # NOT_APPLICABLE != MISSING != UNVERIFIED != FAILED
        # NO_INSTRUMENT_MAY_BE_FAILED_FOR_EVIDENCE_CLASSIFIED_NOT_APPLICABLE
        # An ETF must NEVER be disqualified with corporate 10-K/10-Q missing filings.
        evidence_incomplete = False
        evidence_reason = contract.incomplete_reason

        fund_status_str = fundamental_evidence_status
        if fund_status_str is None and isinstance(fundamental_provenance, dict):
            fund_status_str = fundamental_provenance.get("evidenceStatus") or fundamental_provenance.get("status")

        if contract.security_type == SecurityType.COMMON_STOCK:
            if not has_fundamentals or fund_status_str in ("SYNTHETIC", "UNVERIFIED", "FAILED", "UNAVAILABLE", "STALE"):
                evidence_incomplete = True
                if fund_status_str == "SYNTHETIC":
                    evidence_reason = "Synthetic fundamental factors: Lacks audited SEC regulatory filing lineage."
                elif fund_status_str == "UNVERIFIED":
                    evidence_reason = "Unverified fundamental disclosures: Audited SEC regulatory filings required."
                elif fund_status_str == "STALE":
                    evidence_reason = "Stale fundamental filings: Annual reporting update required."
                else:
                    evidence_reason = contract.incomplete_reason
        elif contract.security_type == SecurityType.ETF:
            if not has_fund_profile:
                evidence_incomplete = True
                evidence_reason = contract.incomplete_reason
        elif contract.security_type == SecurityType.ADR:
            if not has_fundamentals or fund_status_str in ("SYNTHETIC", "FAILED"):
                evidence_incomplete = True
                evidence_reason = contract.incomplete_reason
        elif contract.security_type == SecurityType.REIT:
            if not has_fundamentals or fund_status_str in ("SYNTHETIC", "FAILED"):
                evidence_incomplete = True
                evidence_reason = contract.incomplete_reason
        elif contract.security_type == SecurityType.OTHER:
            if not has_fundamentals and not has_fund_profile:
                evidence_incomplete = True
                evidence_reason = contract.incomplete_reason

        if evidence_incomplete:
            return {
                "symbol": clean_sym,
                "state": DecisionState.EVIDENCE_INCOMPLETE.value,
                "label": f"Evidence Incomplete — {contract.profile_label}",
                "isActionable": False,
                "canSizeTrade": False,
                "allowedActions": ["RESEARCH_PROFILE", "ADD_WATCHLIST", "SET_ALERT"],
                "disqualificationReason": evidence_reason,
            }

        # ── Precedence 6: ACTIONABLE_SETUP (Highest criteria) ─────────────────
        # Requires: Full evidence + Horizon-specific trend qualification + Confluence >= 75 + in buy zone + confirmed trigger + R:R >= 2.0
        norm_stage = DecisionHierarchyEngine.normalize_stage(stage_phase)
        is_intraday_expansion = DecisionHierarchyEngine.is_valid_intraday_stage(stage_phase)
        clean_role = user_role.upper().strip() if isinstance(user_role, str) else None

        # Explicit horizon-specific eligibility:
        # Day Trader evaluates confirmed intraday momentum trend expansion or Stage 2.
        # Swing / Long-term strictly requires Minervini Stage 2 advancing growth phase.
        is_day_trader = (clean_role == "DAY_TRADER") or (clean_role is None and is_intraday_expansion)
        if is_day_trader:
            is_stage_eligible = is_intraday_expansion or (norm_stage == 2)
        else:
            is_stage_eligible = (norm_stage == 2)

        clean_exec = execution_status.upper().strip() if isinstance(execution_status, str) else None
        rr = risk_reward_ratio if risk_reward_ratio is not None else 0.0

        is_severe_hazard = (execution_hazard is True) or (isinstance(execution_hazard, str) and execution_hazard.upper() == "TRUE")
        is_liq_unknown = (execution_hazard == "UNKNOWN") or (liquidity_status in ("UNAVAILABLE", "UNKNOWN"))

        has_sufficient_evidence = (verified_pillar_count is None or verified_pillar_count >= 3)

        if (
            confluence_score >= 75.0
            and has_sufficient_evidence
            and is_in_buy_zone
            and is_confirmed
            and is_stage_eligible
            and rr >= 2.0
            and clean_exec != "STOPPED_OUT"
            and not is_severe_hazard
            and not is_liq_unknown
        ):
            return {
                "symbol": clean_sym,
                "state": DecisionState.ACTIONABLE_SETUP.value,
                "label": "Actionable Setup — Buy Zone Confirmed",
                "isActionable": True,
                "canSizeTrade": True,
                "setupValid": True,
                "setupValidity": "VALID",
                "stopOutScope": "NONE",
                "allowedActions": ["SIZE_TRADE", "SET_ALERT", "REVIEW_THESIS", "ADD_WATCHLIST"],
                "disqualificationReason": None,
            }

        # ── Precedence 5: VALID_SETUP (Default when verified data is sound) ───
        # Sound verified data, but currently awaiting breakout, in Stage 4, outside buy zone, stopped out, or liquidity restricted
        clean_live_freshness = live_freshness.upper().strip() if isinstance(live_freshness, str) else None
        clean_market_session = market_session.upper().strip() if isinstance(market_session, str) else None
        is_delayed_or_closed_quote = (
            clean_live_freshness == "DELAYED"
            or (clean_market_session == "CLOSED" and clean_live_freshness != "REALTIME")
        )

        reason = "Awaiting volume breakout confirmation."
        label = "Valid Setup — Awaiting Trigger"
        setup_valid = not (is_severe_hazard or is_liq_unknown)
        setup_validity = "RESTRICTED" if (is_severe_hazard or is_liq_unknown) else "VALID"
        stop_out_scope = "NONE"

        if clean_exec == "STOPPED_OUT":
            setup_valid = False
            if has_active_position is None and clean_live_freshness is None and clean_market_session is None:
                # Backward-compatible default for direct legacy callers without quote/position context
                stop_out_scope = "TRACKED_POSITION"
                setup_validity = "POSITION_STOPPED_OUT"
                label = "Setup Invalidated — Stopped Out"
                if is_severe_hazard:
                    reason = "Setup invalidated: Price breached stop-loss threshold. Notice: Authoritative liquidity assessment confirms severe execution hazard."
                else:
                    reason = "Setup invalidated: Price breached stop-loss threshold."
            elif is_delayed_or_closed_quote and not has_active_position:
                stop_out_scope = "DELAYED_QUOTE"
                setup_validity = "DEFERRED_DELAYED_QUOTE"
                label = "Valid Setup — Below Invalidation (Delayed Quote)"
                reason = "Delayed or closed-session quote is below structural invalidation threshold; position stop-out not confirmed."
            elif has_active_position:
                stop_out_scope = "TRACKED_POSITION"
                setup_validity = "POSITION_STOPPED_OUT"
                label = "Setup Invalidated — Stopped Out"
                if is_severe_hazard:
                    reason = "Setup invalidated: Price breached stop-loss threshold. Notice: Authoritative liquidity assessment confirms severe execution hazard."
                else:
                    reason = "Setup invalidated: Price breached stop-loss threshold."
            elif norm_stage == 4 or (is_day_trader and not is_stage_eligible):
                stop_out_scope = "HYPOTHETICAL_SETUP"
                setup_validity = "HYPOTHETICAL_BELOW_INVALIDATION"
                label = "Valid Setup — Below Invalidation (No Position)"
                reason = "Hypothetical setup is below structural invalidation threshold; no tracked position stopped out."
            else:
                stop_out_scope = "CONFIRMED_SETUP_BREACH"
                setup_validity = "SETUP_BREACHED"
                label = "Setup Invalidated — Below Invalidation"
                reason = "Confirmed setup breach: Price breached structural invalidation threshold."
        elif is_severe_hazard:
            adv_str = f" (${adv_20d:,.0f}/day)" if adv_20d is not None and adv_20d > 0 else ""
            reason = f"Execution hazard: Severe liquidity risk detected{adv_str}. Capital allocation prohibited."
            label = "Valid Setup — Liquidity Restricted"
        elif is_liq_unknown:
            reason = "Liquidity unverified: Insufficient historical volume or price impact telemetry to clear execution."
            label = "Valid Setup — Liquidity Unverified"
        elif not has_sufficient_evidence:
            reason = f"Insufficient verified evidence: Minimum 3 verified pillars required for actionability (verified {verified_pillar_count}/4)."
        elif norm_stage == 4:
            reason = "Stage 4 distribution: price below 50-day SMA; wait for floor formation."
        elif norm_stage == 1:
            reason = "Stage 1 structural basing phase: price establishing floor; awaiting Stage 2 breakout."
        elif norm_stage == 3:
            reason = "Stage 3 distribution phase: topping pattern detected; protect capital."
        elif is_day_trader and not is_stage_eligible:
            reason = "Intraday momentum unconfirmed: Active intraday trend expansion required for trade approval."
        elif not is_day_trader and norm_stage is None:
            reason = "Stage unconfirmed: Minervini Stage 2 advancing growth phase required for trade approval."
        elif not is_in_buy_zone:
            reason = "Price is outside the optimal entry corridor; awaiting pullback to buy zone."
        elif not is_confirmed:
            reason = "Price is in optimal buy zone; awaiting reversal/stabilization confirmation candle."
        elif rr < 2.0:
            reason = f"Risk/Reward ratio ({rr:.1f}:1) is below the institutional 2.0:1 minimum threshold."
        elif confluence_score < 75.0:
            reason = f"Confluence conviction ({confluence_score:.1f}/100) is below the actionable 75.0 floor."

        is_restricted = (clean_exec == "STOPPED_OUT") or is_severe_hazard or is_liq_unknown
        allowed_actions = ["ADD_WATCHLIST", "RESEARCH_PROFILE"] if is_restricted else ["SET_ALERT", "ADD_WATCHLIST", "RESEARCH_PROFILE"]

        return {
            "symbol": clean_sym,
            "state": DecisionState.VALID_SETUP.value,
            "label": label,
            "isActionable": False,
            "canSizeTrade": False,
            "setupValid": setup_valid,
            "setupValidity": setup_validity,
            "stopOutScope": stop_out_scope,
            "allowedActions": allowed_actions,
            "disqualificationReason": reason,
        }
