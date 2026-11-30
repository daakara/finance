"""Multi-Factor Confluence & Dynamic Position Sizing Engine.
Fuses Technical Setups (VCP/ATR), Regulatory Filings (SEC Form 4 / Capitol Hill),
Fundamental Moats (ROIC / PEG), and Catalyst Risk Runways into a unified Confluence Score.
"""

from typing import Dict, Any, Optional
import math
from datetime import datetime, timezone
import pandas as pd

# Certified institutional FX source adapters permitted under ARX FX provenance policy
TRUSTED_FX_ADAPTER_SOURCES = {
    "EUROPEAN_CENTRAL_BANK",
    "ECB",
    "ECB_REFERENCE_RATE",
    "FEDERAL_RESERVE",
    "FED",
    "EODHD_FX_FEED",
    "EODHD",
    "INTERACTIVE_BROKERS",
    "REFINITIV",
    "BLOOMBERG",
}


class ConfluenceEngine:
    """Calculates multi-factor trade conviction scores and institutional Kelly risk allocations."""

    @staticmethod
    def calculate_confluence(
        symbol: str,
        technical_data: Optional[Dict[str, Any]] = None,
        smart_money_data: Optional[Dict[str, Any]] = None,
        fundamental_data: Optional[Dict[str, Any]] = None,
        catalyst_data: Optional[Dict[str, Any]] = None,
        macro_data: Optional[Dict[str, Any]] = None,
        fundamental_provenance: Optional[Dict[str, Any]] = None,
        asset_class: str = "EQUITY",
    ) -> Dict[str, Any]:
        """Compute institutional multi-factor confluence score, pillar breakdown, and risk boundaries."""
        clean_sym = symbol.upper().replace("-USD", "").strip()

        # ── 1. TECHNICAL STRUCTURE & MOMENTUM (Weight: 25%) ──────────────────
        tech_score = 55.0
        tech_status = "neutral"
        tech_detail = "Neutral range consolidation. Awaiting directional breakout trigger."
        tech_plain = "Trading inside a sideways channel. Waiting for clear market momentum."

        if technical_data:
            pattern = technical_data.get("setup_pattern", "")
            stage = technical_data.get("stage_phase", "")
            exec_status = technical_data.get("executionStatus") or technical_data.get("execution_status", "")
            raw_rsi = technical_data.get("rsi_14")
            rsi = float(raw_rsi) if raw_rsi is not None else 50.0
            raw_rr = technical_data.get("risk_reward_ratio")
            if raw_rr is None:
                raw_rr = technical_data.get("riskRewardRatio")
            rr = float(raw_rr) if raw_rr is not None else 2.0

            if "Correction" in pattern or "Stage 4" in pattern or "Stage 4" in stage:
                tech_score = 30.0
                tech_status = "warning"
                tech_detail = f"Stage 4 Markdown / Distribution Phase (RSI {rsi:.1f}). Price below key declining moving averages."
                tech_plain = "Falling knife mode: Price is breaking down. Wait for buyers to establish a firm floor."
            elif any(k in pattern for k in ["Breakout", "Stage 2", "VCP", "Pullback"]) or "Stage 2" in stage or exec_status == "IN_BUY_ZONE":
                tech_score = 88.0 if rr >= 2.5 else 80.0 if rr >= 2.0 else 75.0
                # Continuous RSI momentum bonus & overbought penalty (Phase 22 calibration)
                if 42.0 <= rsi <= 65.0:
                    tech_score += 5.0
                elif 35.0 <= rsi < 42.0:
                    tech_score += (rsi - 35.0) * (5.0 / 7.0)
                elif rsi > 65.0:
                    tech_score -= min(10.0, (rsi - 65.0) * (10.0 / 15.0))
                tech_status = "positive"
                tech_detail = f"{stage or 'Stage 2 Accumulation'} with {rr:.1f}:1 R:R structure and healthy RSI ({rsi:.1f})."
                tech_plain = f"Coiled spring setup: Buyers defending key levels with healthy {rsi:.1f} RSI momentum."
            else:
                tech_score = 58.0 if 45.0 <= rsi <= 58.0 else 50.0
                tech_status = "neutral"
                tech_detail = f"Consolidation range with RSI {rsi:.1f}. Awaiting high-volume breakout confirmation."
                tech_plain = f"Sideways price action (RSI {rsi:.1f}). No clear direction yet."

        # ── 2. FUNDAMENTAL QUALITY & SOLVENCY (Weight: 25%) ──────────────────
        fund_prov = fundamental_provenance or (fundamental_data.get("provenance") if isinstance(fundamental_data, dict) else None)
        fund_prov_status = (fund_prov.get("evidenceStatus") or fund_prov.get("status")) if isinstance(fund_prov, dict) else None

        is_fund_synthetic = (fund_prov_status == "SYNTHETIC")
        is_fund_unverified = (fund_prov_status in ("UNVERIFIED", "FAILED", "STALE", "UNAVAILABLE"))
        # Raw scores are never sufficient to establish a verified evidence pillar.
        is_fund_verified = bool(
            isinstance(fund_prov, dict)
            and fund_prov_status == "VERIFIED"
            and fund_prov.get("isVerified") is True
            and not fund_prov.get("isSynthetic", False)
            and not fund_prov.get("isStale", False)
            and fund_prov.get("sourceId")
            and (fund_prov.get("filingDate") or fund_prov.get("asOfDate"))
        )
        # Exemption follows canonical instrument classification, never a
        # caller-provided NOT_APPLICABLE tag on an ordinary common stock.
        is_fund_exempt = (asset_class == "ETF" or clean_sym in {"SPY", "QQQ", "IWM", "XLK", "DIA", "SOXX", "SMH", "XLF", "XLE", "VTI", "VOO"})

        if not is_fund_exempt and not is_fund_verified:
            has_fundamentals = False
            fund_score = 0.0
            fund_status = "synthetic" if is_fund_synthetic else "unverified"
            fund_detail = (
                fund_prov.get("disqualificationReason")
                if fund_prov and fund_prov.get("disqualificationReason")
                else "Fundamental data is synthetic or unverified; audited SEC regulatory filings required."
            )
            fund_plain = "Financial health data unverified — awaiting audited SEC financial statements."
        elif is_fund_exempt:
            # An ETF is exempt from corporate 10-K/10-Q requirements, but
            # exemption is not an observed, verified portfolio-quality score.
            has_fundamentals = False
            fund_score = 0.0
            fund_status = "not_applicable"
            fund_detail = "ETF structure: Corporate 10-K/10-Q filings not applicable; holdings quality not verified."
            fund_plain = "Corporate fundamentals exempt; no inferred portfolio-quality score."
        else:
            raw_p = fundamental_data.get("piotroski_f") if fundamental_data and fundamental_data.get("piotroski_f") is not None else (fundamental_data.get("piotroskiFScore") if fundamental_data else None)
            piotroski = int(raw_p) if raw_p is not None else None
            raw_q = fundamental_data.get("qualityScore") if fundamental_data else None
            quality = float(raw_q) if raw_q is not None else None
            raw_g = fundamental_data.get("growthScore") if fundamental_data else None
            growth = float(raw_g) if raw_g is not None else None
            raw_v = fundamental_data.get("valuationScore") if fundamental_data else None
            valuation = float(raw_v) if raw_v is not None else None

            score_components = []
            if quality is not None:
                score_components.append((quality, 0.45))
            elif piotroski is not None:
                score_components.append((min(100.0, (piotroski / 9.0) * 100.0), 0.45))
            elif fundamental_data and fundamental_data.get("roic") is not None:
                score_components.append((min(100.0, max(0.0, float(fundamental_data["roic"]) * 2.5)), 0.45))

            if growth is not None:
                score_components.append((growth, 0.30))
            elif fundamental_data and fundamental_data.get("roic") is not None:
                score_components.append((min(100.0, max(0.0, float(fundamental_data["roic"]) * 2.5)), 0.30))

            if valuation is not None:
                score_components.append((valuation, 0.25))
            elif fundamental_data and fundamental_data.get("peg") is not None:
                peg_val = float(fundamental_data["peg"])
                val_pts = 90.0 if peg_val < 0.8 else (80.0 if peg_val < 1.2 else (65.0 if peg_val < 2.0 else 40.0))
                score_components.append((val_pts, 0.25))

            has_fundamentals = len(score_components) > 0

            if has_fundamentals:
                total_weight = sum(w for _, w in score_components)
                fund_score = round(sum(s * w for s, w in score_components) / total_weight, 1)

                p_desc = f"Piotroski F-Score {piotroski}/9" if piotroski is not None else "Piotroski Unassessed"
                q_desc = f"Quality Factor {quality:.0f}/100" if quality is not None else "Quality Unassessed"

                if (piotroski is not None and piotroski >= 8) or (quality is not None and quality >= 82.0):
                    fund_status = "positive"
                    fund_detail = f"Fortress Solvency: {p_desc}, {q_desc}."
                    fund_plain = f"Rock-solid balance sheet: Top-tier financial strength with strong margins."
                elif (piotroski is not None and piotroski <= 4) or (quality is not None and quality < 45.0):
                    fund_status = "warning"
                    fund_detail = f"Elevated Balance Sheet Risk: {p_desc}. Sensitive to credit tightening."
                    fund_plain = f"Weaker financial health. Carries elevated debt or thinning margins."
                else:
                    fund_status = "neutral"
                    fund_detail = f"Stable Solvency: {p_desc}, {q_desc}."
                    fund_plain = f"Stable core financials without acute balance sheet concerns."
            else:
                fund_score = 0.0
                fund_status = "unavailable"
                fund_detail = "Verified SEC fundamental filings unavailable for this asset."
                fund_plain = "Financial health data unavailable — awaiting audited SEC financial statements."

        # ── 3. SMART MONEY & REGULATORY FILINGS (Weight: 25%) ────────────────
        smart_score = 0.0
        smart_status = "unavailable"
        smart_detail = "Verified smart money regulatory filings unavailable for this asset."
        smart_plain = "No verified insider or institutional order flow records connected."
        
        # Check if Foreign Private Issuer / ADR (American Depositary Receipt)
        known_foreign_adrs = {
            "DHLGY", "NVO", "ASML", "TSM", "BABA", "AZN", "BP", "SHEL", "SAP", "SNY",
            "TM", "HMC", "VALE", "BTI", "RIO", "UL", "LVMUY", "TCEHY", "NPSNY", "ADDYY",
            "BAYRY", "DDAIF", "VWAGY", "BMWYY", "RHHBY", "SAN", "BBVA", "ING", "BNPQY", "CRH"
        }
        is_foreign_adr = (len(clean_sym) == 5 and clean_sym.endswith(("Y", "F"))) or clean_sym in known_foreign_adrs

        if is_foreign_adr:
            smart_score = 50.0
            smart_status = "neutral"
            smart_detail = "Foreign ADR (FPI): Executive transactions governed by local regulatory filings (e.g., BaFin Directors' Dealings, FCA DTR, TSE) rather than US SEC Form 4."
            smart_plain = "Foreign regulatory filings apply (FPI): Non-US corporate governance disclosures monitored via local stock exchanges."
        elif smart_money_data:
            has_insider_buy = bool(smart_money_data.get("has_insider_buy", False))
            insider_val = float(smart_money_data.get("insider_value_usd", 0.0))
            insider_name = smart_money_data.get("insider_name", "")
            has_congress_buy = bool(smart_money_data.get("has_congress_buy", False))
            has_options = bool(smart_money_data.get("has_options_flow", False))
            net_institutional = float(smart_money_data.get("net_institutional_flow_mil", 0.0))
            insider_buys = int(smart_money_data.get("insider_buy_count_90d", 0))
            insider_sells = int(smart_money_data.get("insider_sell_count_90d", 0))

            if has_insider_buy and insider_val > 0:
                smart_score = 90.0
                smart_status = "positive"
                smart_detail = f"{insider_name or 'C-Suite Executive'} purchased ${(insider_val / 1e6):.1f}M USD on open market."
                smart_plain = f"Insider skin in the game: ${(insider_val / 1e6):.1f}M bought directly by corporate executives."
            elif has_insider_buy or has_congress_buy or has_options or net_institutional > 10.0 or insider_buys >= 2:
                smart_score = 85.0 if (has_insider_buy or has_congress_buy) else 82.0
                smart_status = "positive"
                if has_congress_buy:
                    smart_detail = "Congressional STOCK Act filing: Capitol Hill committee member buy disclosure active."
                    smart_plain = "Congress buy reported: Lawmaker disclosed an open-market purchase in this stock/sector."
                elif has_options:
                    smart_detail = "Unusual institutional order flow: High-volume call sweeps detected in options tape."
                    smart_plain = "Big money call options detected: Institutional traders positioning for upside."
                elif has_insider_buy:
                    smart_detail = "Verified SEC Form 4 insider open-market purchases recorded."
                    smart_plain = "Corporate insiders actively purchasing company stock."
                else:
                    smart_detail = f"Institutional accumulation (+${net_institutional:.1f}M net flow, {insider_buys} Form 4 insider buys)."
                    smart_plain = f"Smart money accumulating: Net +${net_institutional:.1f}M institutional inflow and insider buying recorded."
            elif net_institutional < -20.0 or (insider_sells > 4 and insider_buys == 0):
                smart_score = 35.0
                smart_status = "warning"
                smart_detail = f"Institutional distribution (-${abs(net_institutional):.1f}M net flow, {insider_sells} Form 4 sales)."
                smart_plain = f"Heavy insider selling: Net -${abs(net_institutional):.1f}M institutional outflow recorded."
            else:
                smart_score = 55.0
                smart_status = "neutral"
                smart_detail = "Neutral smart money flow. No significant directional cluster."
                smart_plain = "No recent big boss insider purchases filed with the SEC this month."

        # ── 4. MACRO REGIME & DOWNSIDE SAFETY FLOOR (Weight: 25%) ────────────
        has_macro = bool(macro_data and (macro_data.get("yield_curve_10y2y") is not None or macro_data.get("credit_spread") is not None))

        stop_loss = None
        if technical_data:
            raw_curr = technical_data.get("current_price")
            raw_stop = technical_data.get("stop_loss")
            if raw_curr and raw_stop:
                stop_loss = float(raw_stop)
                risk_pct = max(1.0, round(((float(raw_curr) - stop_loss) / float(raw_curr)) * 100, 1))
            else:
                risk_pct = 5.0

        stop_desc = f"at ${stop_loss:.2f}" if stop_loss is not None else "(stop unverified)"

        if has_macro:
            yield_curve = float(macro_data.get("yield_curve_10y2y", 0.0))
            credit_spread = float(macro_data.get("credit_spread", 4.0))
            if yield_curve >= 0.0 and credit_spread < 4.2:
                macro_score = 85.0
                macro_status = "positive"
                macro_detail = f"FRED 10Y-2Y yield curve positive (+{yield_curve:.2f}%), credit spreads tight ({credit_spread:.2f}%). Exit floor {stop_desc}."
                macro_plain = f"Macro green light: Credit markets healthy and treasury yield curve normal. Clear exit floor set {stop_desc}."
            elif yield_curve < 0.0 or credit_spread >= 5.0:
                macro_score = 38.0
                macro_status = "warning"
                macro_detail = f"Macro risk elevated: Inverted curve ({yield_curve:.2f}%) or credit spreads wide ({credit_spread:.2f}%). Defensive sizing required."
                macro_plain = f"Macro warning flags: Tight financial conditions. Size down carefully."
            else:
                macro_score = 60.0
                macro_status = "neutral"
                macro_detail = f"Supportive liquidity background with stop floor {stop_desc}."
                macro_plain = f"Stable economic background with safety exit floor set {stop_desc}."
        else:
            macro_score = 0.0
            macro_status = "unavailable"
            macro_detail = "Macro yield curve and credit spread telemetry unavailable."
            macro_plain = "Macroeconomic liquidity indicators unavailable."

        # ── 5. CATALYST RUNWAY RISK ADJUSTMENT ────────────────────────────────
        catalyst_mod = 0.0
        warnings = []
        if catalyst_data and isinstance(catalyst_data, dict):
            # Guard against past or completed events
            is_completed = bool(
                catalyst_data.get("is_completed", False)
                or catalyst_data.get("status") in ("COMPLETED", "ELAPSED", "ELAPSED_RECENT")
                or catalyst_data.get("coverage_status") in ("COMPLETED", "ELAPSED", "ELAPSED_RECENT")
            )
            raw_dte = catalyst_data.get("days_to_earnings")
            if raw_dte is not None and not is_completed:
                try:
                    days_to_earnings = float(raw_dte)
                    if math.isnan(days_to_earnings) or math.isinf(days_to_earnings):
                        days_to_earnings = None
                except (ValueError, TypeError):
                    days_to_earnings = None

                if days_to_earnings is not None:
                    if 0.0 <= days_to_earnings <= 1.0:
                        catalyst_mod -= 25.0
                        hours_left = max(1, int(days_to_earnings * 24))
                        warnings.append(f"⚠️ HIGH BINARY GAP RISK: Earnings in <={hours_left}h! Limit position sizing.")
                    elif 1.0 < days_to_earnings <= 7.0:
                        catalyst_mod -= 8.0
                        warnings.append(f"Caution: Earnings in {days_to_earnings} days.")
                    elif days_to_earnings < 0.0:
                        # Elapsed event: historical reporting cannot indefinitely penalize future setups
                        pass

        # ── COMPOSITE SYNTHESIS (Dynamic Normalized Reweighting) ─────────────
        # If an asset has verified fundamentals but Smart Money regulatory filings or Macro are unavailable,
        # dynamically re-weight across the verified pillars so missing disclosures do not act as an artificial penalty ceiling.
        # Note: If fundamentals are missing/unverified, standard 4-pillar weighting applies (with unavailable pillars at 0)
        # to strictly preserve mathematical compression below 50.0 (defensive posture for unverified assets).
        if is_fund_exempt:
            # ETF corporate 10-K/10-Q is not applicable. Renormalize ONLY the
            # independently observed remaining pillars, without assigning a
            # fictitious fundamental/holdings quality score. The coverage cap
            # below still prevents three-pillar high conviction.
            available_etf_scores = []
            if technical_data and technical_data.get("current_price"):
                available_etf_scores.append(tech_score)
            if smart_status in ("positive", "warning"):
                available_etf_scores.append(smart_score)
            if has_macro:
                available_etf_scores.append(macro_score)
            raw_composite = (
                (sum(available_etf_scores) / len(available_etf_scores))
                if available_etf_scores else 0.0
            ) + catalyst_mod
        elif smart_status in ("unavailable", "synthetic") and macro_status == "unavailable" and has_fundamentals:
            raw_composite = (
                0.50 * tech_score +
                0.50 * fund_score +
                catalyst_mod
            )
        elif smart_status in ("unavailable", "synthetic") and has_fundamentals:
            raw_composite = (
                0.35 * tech_score +
                0.35 * fund_score +
                0.30 * macro_score +
                catalyst_mod
            )
        elif macro_status == "unavailable" and has_fundamentals:
            raw_composite = (
                0.35 * tech_score +
                0.35 * fund_score +
                0.30 * smart_score +
                catalyst_mod
            )
        else:
            raw_composite = (
                0.25 * tech_score +
                0.25 * fund_score +
                0.25 * smart_score +
                0.25 * macro_score +
                catalyst_mod
            )

        # ── VERIFIED EVIDENCE & COVERAGE AUDIT (ARX-CONFLUENCE-INTEGRITY-002) ──
        tech_verified = bool(technical_data and technical_data.get("current_price"))
        fund_verified = bool(has_fundamentals and is_fund_verified)
        smart_verified = bool(smart_status in ("positive", "warning") or is_foreign_adr)
        macro_verified = bool(has_macro and macro_status != "unavailable")

        verified_pillars_count = sum([tech_verified, fund_verified, smart_verified, macro_verified])
        coverage_ratio = round(verified_pillars_count / 4.0, 2)
        incomplete_coverage = (verified_pillars_count < 4)

        # Hierarchical score caps derived from actual verified evidence:
        # <= 1 pillar:  50.0 (Defensive compression)
        # 2 pillars:    72.0 (Prevents score >= 75 actionability gate & >= 80 high-conviction)
        # 3 pillars:    84.0 (Selective confluence, guarded from pristine high-conviction claims)
        # 4 pillars:    96.0 (Pristine verified multi-factor confluence)
        if verified_pillars_count <= 1:
            coverage_cap = 50.0
        elif verified_pillars_count == 2:
            coverage_cap = 72.0
        elif verified_pillars_count == 3:
            coverage_cap = 84.0
        else:
            coverage_cap = 96.0

        final_score = max(0.0, min(coverage_cap, round(raw_composite, 1)))

        pillars = [
            {
                "pillar": "TECHNICAL_STRUCTURE",
                "label": "Technical Structure",
                "plainLabel": "Chart Structure",
                "score": round(tech_score, 1),
                "status": tech_status,
                "detail": tech_detail,
                "plainDetail": tech_plain,
                "icon": "📈" if tech_status == "positive" else "⚠️" if tech_status == "warning" else "📊",
            },
            {
                "pillar": "FUNDAMENTAL_SOLVENCY",
                "label": "Fundamental Solvency",
                "plainLabel": "Company Health",
                "score": round(fund_score, 1),
                "status": fund_status,
                "detail": fund_detail,
                "plainDetail": fund_plain,
                "icon": "🏢",
            },
            {
                "pillar": "SMART_MONEY_FLOW",
                "label": "Corporate Insiders & Flow",
                "plainLabel": "Smart Money Flow",
                "score": round(smart_score, 1),
                "status": smart_status,
                "detail": smart_detail,
                "plainDetail": smart_plain,
                "icon": "🏛️",
            },
            {
                "pillar": "MACRO_SAFETY_FLOOR",
                "label": "Macro Regime & Safety Floor",
                "plainLabel": "Market Tailwinds & Stop",
                "score": round(macro_score, 1),
                "status": macro_status,
                "detail": macro_detail,
                "plainDetail": macro_plain,
                "icon": "🛡️" if macro_status == "positive" else "⚠️" if macro_status == "warning" else "⚖️",
            },
        ]

        positives = len([p for p in pillars if p["status"] == "positive"])
        warns = len([p for p in pillars if p["status"] == "warning"])

        if positives == 4 and verified_pillars_count == 4:
            confluence_badge = "4-Pillar Confluence (Pristine)"
            plain_badge = "4/4 High Conviction"
        elif positives >= 3:
            confluence_badge = f"{positives}-Feed Confluence (Selective)"
            plain_badge = f"{positives}/4 Strong Alignment"
        elif warns >= 2:
            confluence_badge = "Multi-Feed Divergence (Risk-Off)"
            plain_badge = "⚠️ Mixed / Caution"
        else:
            confluence_badge = f"{positives}-Feed Mixed Confluence"
            plain_badge = f"{positives}/4 Positive Signals"

        if final_score >= 80.0 and verified_pillars_count == 4:
            if smart_status == "positive":
                rating = "HIGH-CONVICTION INSTITUTIONAL ALIGNMENT"
                plain_rating = "🟢 GREEN LIGHT: HIGH CONVICTION"
                badge_color = "emerald"
            else:
                rating = "HIGH-CONVICTION MULTI-FACTOR ALIGNMENT"
                plain_rating = "🟢 GREEN LIGHT: HIGH CONVICTION"
                badge_color = "emerald"

            positive_names = []
            for p in pillars:
                if p["status"] == "positive":
                    if p["pillar"] == "TECHNICAL_STRUCTURE":
                        positive_names.append("technicals")
                    elif p["pillar"] == "FUNDAMENTAL_SOLVENCY":
                        positive_names.append("balance sheet quality")
                    elif p["pillar"] == "SMART_MONEY_FLOW":
                        positive_names.append("smart money flow")
                    elif p["pillar"] == "MACRO_SAFETY_FLOOR":
                        positive_names.append("macro tailwinds")

            if len(positive_names) > 1:
                aligned_str = ", ".join(positive_names[:-1]) + " and " + positive_names[-1]
            elif len(positive_names) == 1:
                aligned_str = positive_names[0]
            else:
                aligned_str = "available modeled factors"

            bottom_line = f"Strong multi-factor alignment ({positives}/4 pillars positive): {aligned_str.capitalize()} are synchronised."
        elif final_score >= 80.0 and verified_pillars_count < 4:
            rating = "SELECTIVE MULTI-FACTOR ALIGNMENT — EVIDENCE INCOMPLETE"
            plain_rating = "SELECTIVE: Additional verified evidence required"
            badge_color = "amber"
            bottom_line = f"Confluence score supported by only {verified_pillars_count}/4 verified pillars. Do not infer institutional high conviction."
        elif final_score <= 48.0 or warns >= 2:
            rating = "DEFENSIVE / CAPITAL PRESERVATION MODE"
            plain_rating = "🔴 RED LIGHT: WAIT FOR DUST TO SETTLE"
            badge_color = "rose"
            bottom_line = f"Technical turbulence or weak balance sheet metrics detected ({warns} warning flags). Preserve cash and wait for a proper accumulation base to form."
        elif final_score < 65.0:
            rating = "SELECTIVE / RANGE-BOUND MOMENTUM"
            plain_rating = "🟡 SELECTIVE ENTRY: WAIT FOR TRIGGER"
            badge_color = "amber"
            bottom_line = f"Mixed signal environment ({positives} positive, {warns} warning). Take half-position sizing and honor stops tightly."
        else:
            rating = "CONSTRUCTIVE ACCUMULATION CONVICTION"
            plain_rating = "💡 SOLID ACCUMULATION SETUP"
            badge_color = "cyan"
            risk_floor_str = f"near ${stop_loss:.2f}" if stop_loss is not None else "pending price discovery"
            bottom_line = f"Disciplined trade structure with {positives}/4 supporting pillars. Favorable risk floor {risk_floor_str}. Execute inside buy zones."

        return {
            "symbol": clean_sym,
            "confluenceScore": final_score,
            "rawConfluenceScore": round(raw_composite, 1),
            "confluenceRating": rating,
            "plainRating": plain_rating,
            "confluenceBadge": confluence_badge,
            "plainBadge": plain_badge,
            "badgeColor": badge_color,
            "bottomLine": bottom_line,
            "pillars": pillars,
            "reasons": [p["detail"] for p in pillars if p["status"] == "positive"] or [p["detail"] for p in pillars],
            "plainReasons": [p["plainDetail"] for p in pillars if p["status"] == "positive"] or [p["plainDetail"] for p in pillars],
            "positivesCount": positives,
            "warningsCount": warns,
            "warnings": warnings,
            "coverageRatio": coverage_ratio,
            "verifiedPillarCount": verified_pillars_count,
            "coverageCap": coverage_cap,
            "incompleteCoverage": incomplete_coverage,
            "evidenceConfidence": "HIGH" if verified_pillars_count == 4 else ("MODERATE" if verified_pillars_count == 3 else "LOW"),
            "fundamentalProvenance": fund_prov or {},
        }

    @staticmethod
    def calculate_position_size(
        account_equity: float,
        risk_pct: float,
        entry_price: float,
        stop_loss: float,
        take_profit_1: float,
        win_rate_est: float = 0.55,
        is_actionable: bool = True,
        can_size_trade: bool = True,
        disqualification_reason: Optional[str] = None,
        execution_hazard: Optional[Any] = None,
        adv_20d: Optional[float] = None,
        currency: str = "USD",
        account_currency: str = "USD",
        fx_conversion_rate: Optional[float] = None,
        fx_rate_envelope: Optional[Dict[str, Any]] = None,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Calculate exact share allocation based on dollar risk constraint, actionability gate, & Fractional Kelly."""
        clean_curr = (currency or "USD").upper().strip()
        clean_acct_curr = (account_currency or "USD").upper().strip()

        # Audit Cross-Currency FX Safety Gate
        effective_fx_rate: Optional[float] = None
        fx_rejection_reason: Optional[str] = None

        if clean_curr != clean_acct_curr:
            # Sizing across differing currencies requires verified FX rate envelope:
            # 1. Currency pair direction (direct "EUR/USD" or inverse "USD/EUR" producing equivalent sizing)
            # 2. Verified source provenance through a trusted institutional adapter boundary
            # 3. Timestamp within 24 hours (86,400s) freshness SLA, strictly rejecting future-dated rates
            # 4. Strictly positive, finite numeric rate
            if fx_rate_envelope and isinstance(fx_rate_envelope, dict):
                rate_val = fx_rate_envelope.get("rate")
                pair = str(fx_rate_envelope.get("pair", "")).upper().strip()
                direct_pair = f"{clean_curr}/{clean_acct_curr}"
                inverse_pair = f"{clean_acct_curr}/{clean_curr}"
                provenance_source = fx_rate_envelope.get("source")
                timestamp_str = fx_rate_envelope.get("timestamp")

                if not provenance_source:
                    fx_rejection_reason = "MISSING_FX_RATE_PROVENANCE"
                elif str(provenance_source).upper().strip() not in TRUSTED_FX_ADAPTER_SOURCES:
                    fx_rejection_reason = f"UNTRUSTED_FX_SOURCE_PROVENANCE: '{provenance_source}' is not a certified institutional FX source"
                elif not timestamp_str:
                    fx_rejection_reason = "MISSING_FX_RATE_TIMESTAMP"
                elif pair not in (direct_pair, inverse_pair):
                    fx_rejection_reason = f"INVALID_FX_PAIR_DIRECTION: expected {direct_pair} or {inverse_pair}, got {pair}"
                else:
                    try:
                        ts = pd.to_datetime(timestamp_str, utc=True)
                        ref_now = now_utc or datetime.now(timezone.utc)
                        age_sec = (ref_now - ts.to_pydatetime()).total_seconds()
                        if age_sec > 86400:
                            fx_rejection_reason = "STALE_FX_RATE (>24h)"
                        elif age_sec < 0:
                            fx_rejection_reason = "FUTURE_DATED_FX_RATE"
                        else:
                            f_rate = float(rate_val) if rate_val is not None else 0.0
                            if not math.isfinite(f_rate) or f_rate <= 0.0:
                                fx_rejection_reason = "NON_FINITE_OR_NON_POSITIVE_FX_RATE"
                            else:
                                if pair == direct_pair:
                                    effective_fx_rate = f_rate
                                else:
                                    effective_fx_rate = 1.0 / f_rate
                    except Exception:
                        fx_rejection_reason = "INVALID_FX_RATE_TIMESTAMP_OR_VALUE"
            elif fx_conversion_rate is not None:
                # Bare unverified float without pair direction or provenance fails closed
                fx_rejection_reason = "UNVERIFIED_BARE_FX_RATE_REJECTED"
            else:
                fx_rejection_reason = "FX_CONVERSION_UNSUPPORTED"

            if effective_fx_rate is None:
                reason_str = fx_rejection_reason or "FX_CONVERSION_UNSUPPORTED"
                return {
                    "error": f"UNAVAILABLE ({reason_str})",
                    "status": "UNAVAILABLE",
                    "reason": reason_str,
                    "shares": 0,
                    "executableShares": 0,
                    "hypotheticalShares": 0,
                    "isExecutable": False,
                    "isHypotheticalOnly": True,
                    "positionValue": 0.0,
                    "actualDollarRisk": 0.0,
                    "portfolioAllocationPct": 0.0,
                    "currency": clean_curr,
                    "accountCurrency": clean_acct_curr,
                    "guidance": (
                        f"Position sizing unavailable: Cross-currency FX conversion between {clean_curr} "
                        f"and {clean_acct_curr} is unsupported or rejected ({reason_str})."
                    ),
                }

        if (
            entry_price <= 0
            or stop_loss <= 0
            or entry_price <= stop_loss
            or math.isnan(entry_price)
            or math.isnan(stop_loss)
            or (take_profit_1 is not None and math.isnan(take_profit_1))
            or account_equity <= 0
            or math.isnan(account_equity)
            or risk_pct <= 0
            or math.isnan(risk_pct)
        ):
            return {
                "error": "Invalid price levels: Entry must be greater than Stop Loss.",
                "shares": 0,
                "executableShares": 0,
                "hypotheticalShares": 0,
                "isExecutable": False,
                "positionValue": 0.0,
                "actualDollarRisk": 0.0,
                "portfolioAllocationPct": 0.0,
            }

        risk_per_share = entry_price - stop_loss
        max_dollar_risk = (account_equity * (risk_pct / 100.0))
        risk_per_share_acct = (risk_per_share * effective_fx_rate) if effective_fx_rate else risk_per_share
        hypothetical_shares = max(0, math.floor(max_dollar_risk / risk_per_share_acct))

        hypothetical_position_value = round(hypothetical_shares * entry_price, 2)
        hypothetical_position_value_acct = round(hypothetical_shares * entry_price * (effective_fx_rate or 1.0), 2)
        portfolio_allocation_pct = round((hypothetical_position_value_acct / max(1.0, account_equity)) * 100, 2)
        actual_dollar_risk = round(hypothetical_shares * risk_per_share_acct, 2)

        # Reward projections
        reward_per_share_tp1 = max(0.01, take_profit_1 - entry_price) if take_profit_1 > entry_price else 0.01
        projected_profit_tp1 = round(hypothetical_shares * reward_per_share_tp1, 2)
        rr_actual = round(reward_per_share_tp1 / risk_per_share, 2)

        # Fractional Kelly (Half-Kelly for drawdown protection)
        b_ratio = max(0.5, reward_per_share_tp1 / risk_per_share)
        p = max(0.1, min(0.9, win_rate_est))
        q = 1.0 - p
        full_kelly = max(0.0, (b_ratio * p - q) / b_ratio)
        half_kelly_pct = round((full_kelly / 2.0) * 100, 2)
        recommended_kelly_allocation = min(25.0, half_kelly_pct)  # Institutional 25% max cap per position

        # Canonical Actionability Gate & Execution Hazard Enforcement (INV-LIQ-004)
        is_cross_currency = bool(effective_fx_rate and clean_curr != clean_acct_curr)
        is_hazard = (execution_hazard is True) or (isinstance(execution_hazard, str) and execution_hazard.upper() == "TRUE")
        is_blocked = (is_actionable is False) or (can_size_trade is False) or is_hazard or is_cross_currency

        # Execution remains blocked (0 executable shares) when cross-currency under HOLD_EXEC_001
        executable_shares = 0 if is_blocked else hypothetical_shares
        is_executable = (not is_blocked) and (executable_shares > 0)
        final_position_value = round(executable_shares * entry_price, 2) if is_executable else 0.0
        final_actual_dollar_risk = round(executable_shares * risk_per_share_acct, 2) if is_executable else 0.0
        final_portfolio_allocation_pct = round((final_position_value / max(1.0, account_equity)) * 100, 2) if is_executable else 0.0
        final_projected_profit_tp1 = round(executable_shares * reward_per_share_tp1, 2) if is_executable else 0.0

        # Advisory Participation Rate Heuristic (INV-LIQ-005: Informational only, non-clamping)
        estimated_participation_rate = None
        if adv_20d and adv_20d > 0 and final_position_value > 0:
            estimated_participation_rate = round(final_position_value / adv_20d, 6)

        actual_risk_pct = round((final_actual_dollar_risk / max(1.0, account_equity)) * 100, 2)
        if is_cross_currency:
            guidance = (
                f"Hypothetical {hypothetical_shares} shares ({clean_curr}) calculated via verified FX rate "
                f"({effective_fx_rate} {clean_curr}/{clean_acct_curr}). Live execution disabled under HOLD_EXEC_001."
            )
        elif is_blocked:
            guidance = f"Execution restricted ({disqualification_reason or 'Severe liquidity hazard / decision block'}). Allocation suppressed."
        elif executable_shares == 0:
            guidance = f"Position sizing suppressed (0 shares): Allowed risk budget (${max_dollar_risk:.2f}) is smaller than modeled risk for 1 share (${risk_per_share:.2f}). Risk per share exceeds approved {risk_pct}% risk allowance."
        else:
            guidance = f"Buy {executable_shares} shares at ${entry_price:.2f}. Modeled Risk to Stop: ${final_actual_dollar_risk:.2f} ({actual_risk_pct}% of portfolio) with hard stop at ${stop_loss:.2f}. Actual losses may exceed this amount due to price gaps or slippage."

        return {
            "accountEquity": account_equity,
            "riskPct": risk_pct,
            "shares": executable_shares,
            "executableShares": executable_shares,
            "hypotheticalShares": hypothetical_shares,
            "isExecutable": is_executable,
            "isHypotheticalOnly": is_blocked or (executable_shares == 0),
            "positionValue": final_position_value,
            "hypotheticalPositionValue": hypothetical_position_value,
            "portfolioAllocationPct": final_portfolio_allocation_pct,
            "actualDollarRisk": final_actual_dollar_risk,
            "hypotheticalActualDollarRisk": actual_dollar_risk,
            "riskPerShare": round(risk_per_share, 2),
            "projectedProfitTp1": final_projected_profit_tp1,
            "riskRewardRatio": rr_actual,
            "recommendedKellyAllocation": recommended_kelly_allocation if is_executable else 0.0,
            "halfKellyOptimalPct": recommended_kelly_allocation if is_executable else 0.0,
            "estimatedParticipationRate": estimated_participation_rate,
            "executionBlockedReason": disqualification_reason or (
                "Cross-currency live order execution is disabled under HOLD_EXEC_001."
                if is_cross_currency
                else (
                    "Liquidity hazard or actionability restriction active; positive order sizing prohibited."
                    if is_blocked
                    else ("Risk budget is smaller than risk per share for 1 whole share." if executable_shares == 0 else None)
                )
            ),
            "guidance": guidance,
            "currency": clean_curr,
            "accountCurrency": clean_acct_curr,
        }
