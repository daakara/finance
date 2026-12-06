"""ARX Institutional Decision Trace & Explainability Engine (Phase 20D).

Generates a machine-readable, auditable trace answering:
    "Why did the system produce this decision?"
for every ticker and analytical recommendation.
"""

from typing import Dict, Any, Optional, List
from analyst_dashboard.analyzers.decision_hierarchy import DecisionHierarchyEngine, DecisionState
from analyst_dashboard.security_master.applicability import (
    get_required_evidence_for_instrument,
    SecurityType,
)


class DecisionTraceEngine:
    """Builds full institutional decision traces from underlying analytical pillars."""

    @staticmethod
    def build_decision_trace(
        symbol: str,
        current_price: float,
        candles: List[Dict[str, Any]],
        freshness: Dict[str, Any],
        technicals: Dict[str, Any],
        confluence: Dict[str, Any],
        factor_scores: Dict[str, Any],
        optimal_execution: Dict[str, Any],
        smart_money: Optional[Dict[str, Any]] = None,
        macro_difficulty: Optional[Dict[str, Any]] = None,
        catalyst_report: Optional[Dict[str, Any]] = None,
        user_role: Optional[str] = None,
        security_type: Optional[Any] = None,
        asset_class: Optional[Any] = None,
        has_fund_profile: bool = True,
        fundamental_provenance: Optional[Dict[str, Any]] = None,
        verified_fundamental_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Construct the comprehensive Decision Trace tree."""
        clean_sym = symbol.upper().strip()
        candle_count = len(candles) if candles else 0
        freshness_status = freshness.get("status", "UNAVAILABLE") if freshness else "UNAVAILABLE"

        fund_prov = (
            fundamental_provenance
            or (confluence.get("fundamentalProvenance") if isinstance(confluence, dict) else None)
        )
        fund_status = (fund_prov.get("evidenceStatus") or fund_prov.get("status")) if isinstance(fund_prov, dict) else None
        v_pillars = confluence.get("verifiedPillarCount") if isinstance(confluence, dict) else None

        if isinstance(fund_prov, dict) and fund_prov:
            has_fundamentals = bool(fund_prov.get("isVerified"))
        else:
            has_fundamentals = bool(
                factor_scores and any(factor_scores.get(k) is not None for k in ["qualityScore", "piotroskiFScore", "piotroski_f"])
            )

        confluence_score = float(confluence.get("confluenceScore", 0.0)) if confluence else 0.0
        exec_status = optimal_execution.get("execution_status", "UNKNOWN") if optimal_execution else "UNKNOWN"
        is_in_buy_zone = exec_status in ("IN_BUY_ZONE", "READY_TO_BUY", "IN_BUY_ZONE_CONFIRMED", "IN_BUY_ZONE_AWAITING_TRIGGER")
        is_confirmed = exec_status in ("IN_BUY_ZONE", "READY_TO_BUY", "IN_BUY_ZONE_CONFIRMED")
        rr = optimal_execution.get("risk_reward_ratio") if optimal_execution else None

        stage = None
        if optimal_execution:
            stage = optimal_execution.get("stage_phase") or optimal_execution.get("setup_pattern")

        effective_role = user_role or (optimal_execution.get("user_role") if optimal_execution else None)
        exec_hazard = optimal_execution.get("execution_hazard") if optimal_execution else None
        liq_defense = optimal_execution.get("liquidity_defense") if optimal_execution else None

        # 1. Resolve State via Canonical Precedence Hierarchy
        decision_state = DecisionHierarchyEngine.resolve_decision_state(
            symbol=clean_sym,
            current_price=current_price,
            candle_count=candle_count,
            freshness_status=freshness_status,
            has_fundamentals=has_fundamentals,
            confluence_score=confluence_score,
            stage_phase=stage,
            is_in_buy_zone=is_in_buy_zone,
            risk_reward_ratio=rr,
            is_cataloged=True,
            is_confirmed=is_confirmed,
            user_role=effective_role,
            security_type=security_type,
            asset_class=asset_class,
            has_fund_profile=has_fund_profile,
            execution_status=exec_status,
            execution_hazard=exec_hazard,
            liquidity_defense=liq_defense,
            verified_pillar_count=v_pillars,
            fundamental_provenance=fund_prov,
            fundamental_evidence_status=fund_status,
        )

        # 1b. Backward-compatible setup validity & stop-out scope classification
        state_str = decision_state["state"]
        clean_exec = exec_status.upper().strip() if isinstance(exec_status, str) else None
        live_freshness = (optimal_execution.get("live_freshness") if optimal_execution else None) or ""
        market_session = (optimal_execution.get("market_session") if optimal_execution else None) or ""
        clean_live_freshness = str(live_freshness).upper().strip()
        clean_market_session = str(market_session).upper().strip()
        has_active_position = bool(optimal_execution.get("has_active_position", False)) if optimal_execution else False
        norm_stage = DecisionHierarchyEngine.normalize_stage(stage)

        if state_str == DecisionState.ACTIONABLE_SETUP.value:
            setup_valid = True
            setup_validity = "VALID"
            stop_out_scope = "NONE"
        elif state_str == DecisionState.VALID_SETUP.value:
            is_delayed_or_closed = (
                clean_live_freshness == "DELAYED"
                or (clean_market_session == "CLOSED" and clean_live_freshness != "REALTIME")
            )
            exec_hazard_flag = (exec_hazard is True) or (isinstance(exec_hazard, str) and exec_hazard.upper() == "TRUE")
            liq_status_val = liq_defense.get("evidence_status") if isinstance(liq_defense, dict) else None
            is_liq_restricted = exec_hazard_flag or (exec_hazard == "UNKNOWN") or (liq_status_val in ("UNAVAILABLE", "UNKNOWN"))

            if clean_exec == "STOPPED_OUT":
                setup_valid = False
                if is_delayed_or_closed and not has_active_position:
                    stop_out_scope = "DELAYED_QUOTE"
                    setup_validity = "DEFERRED_DELAYED_QUOTE"
                    decision_state["label"] = "Below Invalidation — Delayed Quote"
                    decision_state["disqualificationReason"] = (
                        "Delayed or closed-session quote is below structural invalidation threshold; position stop-out not confirmed."
                    )
                elif has_active_position:
                    stop_out_scope = "TRACKED_POSITION"
                    setup_validity = "POSITION_STOPPED_OUT"
                    decision_state["label"] = "Setup Invalidated — Stopped Out"
                elif norm_stage == 4:
                    stop_out_scope = "HYPOTHETICAL_SETUP"
                    setup_validity = "HYPOTHETICAL_BELOW_INVALIDATION"
                    decision_state["label"] = "Below Invalidation — No Position"
                    decision_state["disqualificationReason"] = (
                        "Hypothetical setup is below structural invalidation threshold; no tracked position stopped out."
                    )
                else:
                    stop_out_scope = "CONFIRMED_SETUP_BREACH"
                    setup_validity = "SETUP_BREACHED"
                    decision_state["label"] = "Setup Invalidated — Below Invalidation"
                    decision_state["disqualificationReason"] = (
                        "Confirmed setup breach: Price breached structural invalidation threshold."
                    )
            else:
                setup_valid = not is_liq_restricted
                setup_validity = "RESTRICTED" if is_liq_restricted else "VALID"
                stop_out_scope = "NONE"
        else:
            setup_valid = False
            setup_validity = "EVIDENCE_BLOCKED"
            stop_out_scope = "NONE"

        # 2. Extract Pillar Statuses
        pillars = confluence.get("pillars", []) if confluence else []
        tech_pillar = next((p for p in pillars if p.get("pillar") == "TECHNICAL_STRUCTURE"), {})
        fund_pillar = next((p for p in pillars if p.get("pillar") == "FUNDAMENTAL_SOLVENCY"), {})
        smart_pillar = next((p for p in pillars if p.get("pillar") == "SMART_MONEY_FLOW"), {})
        macro_pillar = next((p for p in pillars if p.get("pillar") == "MACRO_SAFETY_FLOOR"), {})

        # 3. Penalties & Warnings
        penalties = confluence.get("warnings", []) if confluence else []

        # 4. Formulate Plain English Explainability Narrative
        evidence_contract = get_required_evidence_for_instrument(security_type, asset_class)
        if state_str == DecisionState.UNVERIFIED.value:
            explanation = f"Trade decision withheld: {decision_state.get('disqualificationReason') or 'No verified real-time or historical market tape on record.'}"
        elif state_str == DecisionState.INSUFFICIENT_DATA.value:
            explanation = f"Trade decision withheld: Asset has {candle_count} daily sessions, below the 50 sessions required for trend confirmation."
        elif state_str == DecisionState.STALE_DATA.value:
            explanation = "Live orders suspended: Historical data is older than 4 calendar days. Awaiting fresh market tape."
        elif state_str == DecisionState.EVIDENCE_INCOMPLETE.value:
            explanation = f"Execution withheld: {decision_state.get('disqualificationReason') or evidence_contract.incomplete_reason} Full due diligence required."
        elif state_str == DecisionState.ACTIONABLE_SETUP.value:
            if evidence_contract.security_type == SecurityType.ETF:
                explanation = f"High conviction ETF setup: Multi-factor confluence ({confluence_score:.1f}/100) confirmed in buy zone with {rr:.1f}:1 R:R. Fund / ETF Profile: Evaluated via fund liquidity, net expense ratio, and underlying index momentum. Corporate 10-K financial filings are not applicable."
            else:
                explanation = f"High conviction buy setup: Multi-factor confluence ({confluence_score:.1f}/100) confirmed in buy zone with {rr:.1f}:1 R:R."
        else:
            if evidence_contract.security_type == SecurityType.ETF:
                disq = decision_state.get("disqualificationReason")
                suffix = f" {disq}" if disq else ""
                explanation = f"Fund / ETF Profile: Evaluated via fund liquidity, net expense ratio, and underlying index momentum. Corporate 10-K financial filings are not applicable.{suffix}".strip()
            else:
                explanation = f"Valid asset structure: Confluence is {confluence_score:.1f}/100. {decision_state.get('disqualificationReason', 'Awaiting directional breakout.')}"

        return {
            "symbol": clean_sym,
            "decisionState": state_str,
            "decisionStateLabel": decision_state["label"],
            "isActionable": decision_state["isActionable"],
            "canSizeTrade": decision_state["canSizeTrade"],
            "setupValid": setup_valid,
            "setupValidity": setup_validity,
            "stopOutScope": stop_out_scope,
            "allowedActions": decision_state["allowedActions"],
            "disqualificationReason": decision_state["disqualificationReason"],
            "confluenceScore": confluence_score,
            "explanation": explanation,
            "instrumentProfile": {
                "securityType": evidence_contract.security_type.value,
                "label": evidence_contract.profile_label,
                "description": evidence_contract.profile_description,
                "notApplicableEvidence": list(evidence_contract.not_applicable_evidence),
            },
            "trace": {
                "marketData": {
                    "currentPrice": current_price,
                    "freshness": freshness_status,
                    "providerSource": freshness.get("providerSource", "unknown"),
                    "candleCount": candle_count,
                    "lastTradeDate": freshness.get("lastTradeDate"),
                },
                "trend": {
                    "stage": stage or 2,
                    "rsi14": technicals.get("rsi_14") if technicals else None,
                    "ema20": technicals.get("ema_20") if technicals else None,
                    "sma50": technicals.get("sma_50") if technicals else None,
                    "score": tech_pillar.get("score"),
                    "status": tech_pillar.get("status", "neutral"),
                },
                "fundamentals": {
                    "piotroski": (verified_fundamental_data.get("piotroski_f") if verified_fundamental_data.get("piotroski_f") is not None else verified_fundamental_data.get("piotroskiFScore")) if (has_fundamentals and isinstance(verified_fundamental_data, dict)) else (factor_scores.get("piotroskiFScore") if factor_scores else None),
                    "qualityScore": verified_fundamental_data.get("qualityScore") if (has_fundamentals and isinstance(verified_fundamental_data, dict)) else (factor_scores.get("qualityScore") if factor_scores else None),
                    "growthScore": verified_fundamental_data.get("growthScore") if (has_fundamentals and isinstance(verified_fundamental_data, dict)) else (factor_scores.get("growthScore") if factor_scores else None),
                    "valuationScore": verified_fundamental_data.get("valuationScore") if (has_fundamentals and isinstance(verified_fundamental_data, dict)) else (factor_scores.get("valuationScore") if factor_scores else None),
                    "score": fund_pillar.get("score"),
                    "status": fund_pillar.get("status", "unavailable"),
                },
                "smartMoney": {
                    "overallStatus": (smart_money.get("overall_status") or smart_money.get("status")) if smart_money else "UNAVAILABLE",
                    "hasCongressBuy": smart_money.get("has_congress_buy", False) if smart_money else False,
                    "hasInsiderBuy": smart_money.get("has_insider_buy", False) if smart_money else False,
                    "hasOptionsFlow": smart_money.get("has_options_flow", False) if smart_money else False,
                    "certifiedFilingsCount": smart_money.get("certified_filings_count", smart_money.get("filings_count", 0)) if smart_money else 0,
                    "parsedTransactionsCount": smart_money.get("parsed_transactions_count", 0) if smart_money else 0,
                    "secForm4Count": len(smart_money.get("secForm4Trades", [])) if smart_money and isinstance(smart_money.get("secForm4Trades"), list) and len(smart_money.get("secForm4Trades", [])) > 0 else (len(smart_money.get("secInsiderTrades", [])) if smart_money and isinstance(smart_money.get("secInsiderTrades"), list) and len(smart_money.get("secInsiderTrades", [])) > 0 else (len(smart_money.get("sec_insider_trades", [])) if smart_money and isinstance(smart_money.get("sec_insider_trades"), list) and len(smart_money.get("sec_insider_trades", [])) > 0 else (smart_money.get("sec_form4_count", 0) if smart_money else 0))),
                    "optionsFlowCount": len(smart_money.get("optionsFlow", [])) if smart_money and isinstance(smart_money.get("optionsFlow"), list) else (len(smart_money.get("options_flow", [])) if smart_money and isinstance(smart_money.get("options_flow"), list) else 0),
                    "congressTradesCount": len(smart_money.get("congressTrades", [])) if smart_money and isinstance(smart_money.get("congressTrades"), list) else (len(smart_money.get("congress_trades", [])) if smart_money and isinstance(smart_money.get("congress_trades"), list) else 0),
                    "optionsFlow": (smart_money.get("optionsFlow") or smart_money.get("options_flow") or []) if smart_money else [],
                    "secInsiderTrades": (smart_money.get("secInsiderTrades") or smart_money.get("sec_insider_trades") or smart_money.get("secForm4Trades") or []) if smart_money else [],
                    "secForm4Trades": (smart_money.get("secForm4Trades") or smart_money.get("secInsiderTrades") or smart_money.get("sec_insider_trades") or []) if smart_money else [],
                    "congressTrades": (smart_money.get("congressTrades") or smart_money.get("congress_trades") or []) if smart_money else [],
                    "subdomains": smart_money.get("subdomains", {}) if smart_money else {},
                    "feedStatuses": {
                        "optionsFlow": smart_money.get("feeds", {}).get("options_flow", {}).get("status", "UNAVAILABLE") if smart_money and "feeds" in smart_money else (smart_money.get("subdomains", {}).get("options_flow", {}).get("status", "UNAVAILABLE") if smart_money and "subdomains" in smart_money else "UNAVAILABLE"),
                        "secForm4": smart_money.get("feeds", {}).get("sec_form4", {}).get("status", "UNAVAILABLE") if smart_money and "feeds" in smart_money else (smart_money.get("subdomains", {}).get("sec_form_4", {}).get("status", "UNAVAILABLE") if smart_money and "subdomains" in smart_money else "UNAVAILABLE"),
                        "congressionalDisclosures": smart_money.get("feeds", {}).get("congressional_disclosures", {}).get("status", "UNAVAILABLE") if smart_money and "feeds" in smart_money else (smart_money.get("subdomains", {}).get("congressional_stock_act", {}).get("status", "UNAVAILABLE") if smart_money and "subdomains" in smart_money else "UNAVAILABLE"),
                    } if smart_money and ("feeds" in smart_money or "subdomains" in smart_money) else None,
                    "score": smart_pillar.get("score"),
                    "status": smart_pillar.get("status", "unavailable"),
                    "pointContribution": round(smart_pillar.get("score", 0.0) * (smart_pillar.get("weight", 25.0) / 100.0 if smart_pillar.get("weight", 0) > 1 else smart_pillar.get("weight", 0.25)), 2) if smart_pillar.get("score") is not None else 0.0,
                    "weightPct": 25.0,
                    "reweighted": smart_pillar.get("status") == "unavailable" or smart_money.get("reweight_required", False) if smart_money else True,
                },
                "macro": {
                    "yieldCurve": macro_difficulty.get("yield_curve_10y2y") if isinstance(macro_difficulty, dict) else None,
                    "creditSpread": macro_difficulty.get("high_yield_credit_spread") if isinstance(macro_difficulty, dict) else None,
                    "score": macro_pillar.get("score"),
                    "status": macro_pillar.get("status", "neutral"),
                },
                "executionPlan": {
                    "executionStatus": exec_status,
                    "optimalEntryMin": optimal_execution.get("optimal_entry_min") if optimal_execution else None,
                    "optimalEntryMax": optimal_execution.get("optimal_entry_max") if optimal_execution else None,
                    "stopLoss": optimal_execution.get("stop_loss") if optimal_execution else None,
                    "takeProfit1": optimal_execution.get("take_profit_1") if optimal_execution else None,
                    "riskRewardRatio": rr,
                },
                "penalties": penalties,
            },
            "explanation": explanation,
        }
