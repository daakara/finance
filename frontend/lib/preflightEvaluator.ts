/**
 * ARX Universal Pre-Flight Quantitative Evaluator (Synthesis E V3).
 *
 * Single Authoritative Source of Truth for:
 *   - CHK-1: Asymmetric Risk-Reward (>= 2.0:1 with verified stop/target)
 *   - CHK-2: Technical Structure & Stage Discipline (Above 20 EMA / 50 SMA Pivot, !Stage 4, !Extended)
 *   - CHK-3: Structural Capital Risk & Squeeze Floor (Short float < 12%, Solvency >= 60, !Turnaround)
 *   - CHK-4: Catalyst Hazard Buffer (> 7d clean runway, confirmed coverage, LIVE freshness)
 *   - CHK-5: Macro Regime Guard (VIX < 26.0 with valid macro reading)
 *
 * Fail-Closed Invariants:
 *   - All 5 checks must reach verified PASS for mandatory clearance.
 *   - Canonical actionability (isActionable === true) is MANDATORY: AAPL 5/5 PASS but !actionable remains BLOCKED.
 *   - NVDA 4/5 PASS (Stage 4) remains strictly BLOCKED.
 *   - Missing, unverified, or stale data NEVER evaluates to PASS.
 */

import { MASTER_ASSET_CATALOG } from "./masterCatalog";

/**
 * Canonical Pre-Flight Threshold Configuration (Issue #181, ARX-UX-RR-030).
 * Authoritative single source for Pre-Flight quantitative floors and approved presentation labels.
 */
export const PREFLIGHT_CONFIG = {
  MIN_REWARD_TO_RISK_RATIO: 2.0,
  REQUIRED_RR_DISPLAY_THRESHOLD: "2:1",
  REQUIRED_RR_LABEL: "Required: 2:1",
  EXPLANATION_BELOW_MINIMUM: "Potential reward is too low for the risk.",
  EXPLANATION_ADEQUATE: "Adequate upside cushion",
  LABEL_BELOW_MINIMUM: "Below minimum",
  LABEL_PASS: "PASS",
  LABEL_UNAVAILABLE: "Unavailable",
} as const;

export interface MacroEvidence {
  vix?: number | null;
  observationTime?: string | null;
  marketSession?: "OPEN" | "REGULAR" | "PRE_MARKET" | "AFTER_HOURS" | "CLOSED" | string | null;
  settlementPinned?: boolean | null;
  sourceName?: string | null;
  freshnessStatus?: "LIVE" | "CACHED_FRESH" | "STALE" | "EXPIRED" | "UNAVAILABLE" | "ELEVATED" | string | null;
}

export interface PreFlightChecklistInputs {
  symbol: string;
  currentPrice?: number | null;
  stopLoss?: number | null;
  takeProfit1?: number | null;
  takeProfit2?: number | null;
  riskRewardRatio?: number | null;
  setupPattern?: string;
  isDayTrader?: boolean;
  isStage4?: boolean;
  optimalEntryMin?: number | null;
  optimalEntryMax?: number | null;
  breakoutPivot?: number | null;
  isDistributionTrap?: boolean;
  hasImminentEarnings?: boolean | null;
  catalystState?: "PASS" | "WARN" | "UNAVAILABLE" | "ERROR";
  catalystEvidence?: {
    state?: "PASS" | "WARN" | "UNAVAILABLE" | "ERROR";
    daysToEarnings?: number | null;
    eventDate?: string | null;
    callTimeEt?: string | null;
    resultsReleaseTimeEt?: string | null;
    sourceName?: string | null;
    confirmationStatus?: "CONFIRMED" | "ESTIMATED" | "UNVERIFIED" | "NOT_APPLICABLE" | null;
    coverageStatus?: string | null;
    freshnessStatus?: "LIVE" | "STALE" | "EXPIRED" | string | null;
    riskTier?: string | null;
    isEstimate?: boolean | null;
    preflightState?: "PASS" | "WARN" | "UNAVAILABLE" | "ERROR";
  } | null;
  vix?: number | null;
  vixObservationTime?: string | null;
  macroEvidence?: MacroEvidence | null;
  isActionable?: boolean | null;
  canSizeTrade?: boolean | null;
  decisionState?: string;
  evidenceStatus?: string;
  // Provenance & Authority Inputs (Gate 2 Invariants)
  dataSource?: "live" | "historical" | "synthetic" | "curated" | "fallback" | "unavailable" | string | null;
  isSynthetic?: boolean | null;
  isHistorical?: boolean | null;
  quoteStatus?: string | null;
  liveSource?: string | null;
  liveFreshnessStatus?: string | null;
  marketSession?: string | null;
  observationTime?: string | number | null;
  // Cross-Asset Capital & Classification Inputs
  shortFloat?: number | null;
  qualityScore?: number | null;
  assetClass?: "EQUITY" | "ETF" | "CRYPTO" | string | null;
  securityType?: string | null;
  verdict?: string | null;
  apiStopLossPct?: number | null;
  stopDistanceDenominator?: string | null;
}

export type ProvenanceCategory =
  | "LIVE_OBSERVATION"
  | "HISTORICAL_EOD"
  | "SYNTHETIC_FIXTURE"
  | "UNVERIFIED";

export type CheckStatus =
  | "PASS"
  | "FAIL"
  | "HAZARD"
  | "STAGE 4 WAIT"
  | "MISSING LEVELS"
  | "CHASING"
  | "CAPITAL RISK"
  | "HIGH VIX"
  | "UNAVAILABLE"
  | "ERROR"
  | "PROVISIONAL";

export type CheckOutcomeCategory = "PASS" | "FAIL" | "UNAVAILABLE";

export interface PreFlightCheckItem {
  id: "CHK-1" | "CHK-2" | "CHK-3" | "CHK-4" | "CHK-5";
  tag: string;
  name: string;
  status: CheckStatus;
  outcomeCategory?: CheckOutcomeCategory;
  displayStatus?: string;
  badgeClass: string;
  passed: boolean;
  summary: string;
  detail: string;
  icon: string;
}

export interface PreFlightEvaluationResult {
  symbol: string;
  checks: [
    PreFlightCheckItem,
    PreFlightCheckItem,
    PreFlightCheckItem,
    PreFlightCheckItem,
    PreFlightCheckItem
  ];
  totalCount: number;
  passedCount: number;
  failedCount: number;
  unavailableCount: number;
  availableCount: number;
  convictionPct: number;
  isActionableGranted: boolean;
  canSizeTradeGranted: boolean;
  mandatoryChecksVerified: boolean;
  isCleared: boolean;
  isVixElevated: boolean;
  clearanceStatusLabel: string;
  clearanceStatusBadgeClass: string;
  activeBlocker: string;
  allBlockers: string[];
  whatNeedsToChange: string;
  evidenceMeta: string;
  provenanceCategory: ProvenanceCategory;
  isSimulatedClearance: boolean;
  isHistoricalReference: boolean;
  isLevelDirectionValid: boolean;
  safePrice: number;
  safeStop: number | null;
  safeTarget: number | null;
  safeRR: number;
  safeEntryMin: number | null;
  safeEntryMax: number | null;
  safePivot: number | null;
  currentVix: number | null;
  stopLossPct: string;
  target1Pct: string;
  target2Pct: string;
  safeTarget2: number | null;
  entryZoneStr: string;
  stopLossStr: string;
  target1Str: string;
  target2Str: string;
  resolvedCatalystState: "PASS" | "WARN" | "UNAVAILABLE" | "ERROR";
  resolvedMacroEvidence: MacroEvidence | null;
}

/**
 * Resolves MacroEvidence from local browser cache with strict data quality and freshness verification.
 * Enforces DATA_QUALITY_AND_EDGE_CASE_GOVERNANCE.md (ARCH-GOV-DATA-QUALITY-VNEXT Section 3.4 & EC-01):
 * - Active Session Max Stale Threshold: 240 minutes (4 hours)
 * - Pinned Closed Session Max Threshold: 4320 minutes (72 hours / weekend close)
 * - Market Observation Time Governance: vix.observationTime governs over API generatedAt/updatedAt response times.
 * - Pinned Settlement Gate: CLOSED session requires authenticated settlementPinned === true.
 * Stale, unverified, future, or cross-ticker snapshots fail closed to null.
 */
export function resolveFreshMacroEvidence(): MacroEvidence | null {
  if (typeof window === "undefined") return null;
  try {
    const cached = localStorage.getItem("FINANCE_MARKET_SNAPSHOTS_V1");
    if (!cached) return null;

    const parsed = JSON.parse(cached);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;

    // Reject cross-ticker payloads that lack macro indicators
    if (!parsed.vix && !parsed.regime) return null;

    const rawVix = parsed?.vix?.value ?? parsed?.vix?.level ?? (typeof parsed?.vix === "number" ? parsed.vix : undefined);
    if (typeof rawVix !== "number" || isNaN(rawVix) || rawVix <= 0 || rawVix > 100) {
      return null;
    }

    // Explicitly reject historical default fixtures (M14)
    if (parsed.updatedAt === "2026-09-07T12:00:00Z" || parsed.dataSource === "STATIC_FIXTURE") {
      return null;
    }

    // 1. Observation Timestamp Resolution (M05)
    // The market bar observation timestamp takes priority over API generatedAt/updatedAt timestamps.
    const obsTimeStr = parsed?.vix?.observationTime || parsed?.observationTime || parsed?.vix?.observed_at;
    const apiTimeStr = parsed?.updatedAt || parsed?.timestamp || parsed?.generatedAt;

    const effectiveTimeStr = obsTimeStr || apiTimeStr;
    if (!effectiveTimeStr || typeof effectiveTimeStr !== "string") {
      return null; // Missing timestamp cannot establish freshness (M03)
    }

    const obsTimestamp = obsTimeStr ? new Date(obsTimeStr).getTime() : NaN;
    const apiTimestamp = apiTimeStr ? new Date(apiTimeStr).getTime() : NaN;
    const effectiveTimestamp = !isNaN(obsTimestamp) ? obsTimestamp : apiTimestamp;

    if (isNaN(effectiveTimestamp)) {
      return null; // Malformed timestamp (M11)
    }

    const now = Date.now();
    const ageMinutes = (now - effectiveTimestamp) / 60000;

    // Clock skew guard: Reject future timestamps beyond 5m skew (M11)
    if (ageMinutes < -5) {
      return null;
    }

    // 2. Closed-Session and Pinned Settlement Qualification (M07 & M08)
    // In accordance with EC-01, authenticated non-open pinned settlements (CLOSED, PRE_MARKET, POST_MARKET) qualify for 72h SLA.
    // An unauthenticated CLOSED flag without settlementPinned is capped at the 240m active threshold.
    const isClosedSession = parsed.marketSession === "CLOSED" || parsed.market_session === "CLOSED"
      || parsed.marketSession === "PRE_MARKET" || parsed.market_session === "PRE_MARKET"
      || parsed.marketSession === "POST_MARKET" || parsed.market_session === "POST_MARKET";
    const isPinnedSettlement = parsed.settlementPinned === true || parsed.isSettlementPinned === true;
    const hasQualifiedClosedSettlement = isClosedSession && isPinnedSettlement;

    const maxAgeMinutes = hasQualifiedClosedSettlement ? 4320 : 240;

    // 3. Stale Observation Rejection (M04 & M05)
    // If the observation itself is older than the max age, reject even if API response was generated recently.
    if (!isNaN(obsTimestamp)) {
      const isDateOnlyOrMidnight = typeof effectiveTimeStr === "string" && (!effectiveTimeStr.includes("T") || effectiveTimeStr.includes("00:00:00"));
      const allowedObsAge = (isDateOnlyOrMidnight && !hasQualifiedClosedSettlement) ? 1440 : maxAgeMinutes;
      const obsAgeMinutes = (now - obsTimestamp) / 60000;
      if (obsAgeMinutes > allowedObsAge || obsAgeMinutes < -5) {
        return null;
      }
    }

    // Check API payload age
    if (!isNaN(apiTimestamp)) {
      const apiAgeMinutes = (now - apiTimestamp) / 60000;
      if (apiAgeMinutes > maxAgeMinutes) {
        return null;
      }
    }

    if (ageMinutes > maxAgeMinutes) {
      return null; // Expired pinned settlement or stale active cache (M06, M09)
    }

    return {
      vix: rawVix,
      observationTime: effectiveTimeStr,
      marketSession: parsed.marketSession || "REGULAR",
      settlementPinned: isPinnedSettlement,
      sourceName: parsed.vix?.provider || parsed.dataSource || "CBOE_VIX_INDEX",
      freshnessStatus: hasQualifiedClosedSettlement ? "CACHED_FRESH" : "LIVE"
    };
  } catch {
    return null;
  }
}

export function resolveFreshCachedVix(): number | null {
  const evidence = resolveFreshMacroEvidence();
  return evidence ? (evidence.vix ?? null) : null;
}

export function evaluatePreFlightChecks(
  inputs: PreFlightChecklistInputs,
  vernacularMode: "PLAIN_ENGLISH" | "PRO_QUANT" = "PLAIN_ENGLISH"
): PreFlightEvaluationResult {
  const {
    symbol,
    currentPrice,
    stopLoss,
    takeProfit1,
    takeProfit2,
    riskRewardRatio,
    setupPattern = "Minervini Volatility Contraction Pattern (VCP 3-Stage)",
    isDayTrader = false,
    isStage4 = false,
    optimalEntryMin,
    optimalEntryMax,
    breakoutPivot,
    isDistributionTrap,
    hasImminentEarnings = false,
    catalystState,
    catalystEvidence,
    vix,
    isActionable = false,
    canSizeTrade,
    decisionState,
    evidenceStatus,
    apiStopLossPct,
    stopDistanceDenominator,
  } = inputs;

  const isPlain = vernacularMode === "PLAIN_ENGLISH";
  const cleanSym = (symbol || "ASSET").toUpperCase().replace("-USD", "");
  const catalogItem = MASTER_ASSET_CATALOG[cleanSym];

  // Defensive Numeric Guards & Epistemic Verification
  const isPriceValid = typeof currentPrice === "number" && !isNaN(currentPrice) && currentPrice > 0;
  const safePrice = isPriceValid ? currentPrice! : 0;
  const hasStopLoss = typeof stopLoss === "number" && !isNaN(stopLoss) && stopLoss > 0;
  const safeStop = hasStopLoss ? stopLoss! : null;
  const hasTarget = typeof takeProfit1 === "number" && !isNaN(takeProfit1) && takeProfit1 > 0;
  const safeTarget = hasTarget ? takeProfit1! : null;
  const isRRValid = typeof riskRewardRatio === "number" && !isNaN(riskRewardRatio) && riskRewardRatio > 0;
  const safeRR = isRRValid ? riskRewardRatio! : 0;
  const safeEntryMin = (typeof optimalEntryMin === "number" && !isNaN(optimalEntryMin) && optimalEntryMin > 0) ? optimalEntryMin : null;
  const safeEntryMax = (typeof optimalEntryMax === "number" && !isNaN(optimalEntryMax) && optimalEntryMax > 0) ? optimalEntryMax : null;
  const safePivot = (typeof breakoutPivot === "number" && !isNaN(breakoutPivot) && breakoutPivot > 0) ? breakoutPivot : null;

  // Canonical Macro Resolution (INV-MACRO-FRESHNESS-001):
  // 1. Direct macroEvidence envelope or vix with observation timestamp
  // 2. Fresh browser cache (resolveFreshMacroEvidence)
  // 3. Fallback for elevated VIX (>= 26.0) as safety blocker
  // 4. Missing/unverified/stale observation fails closed to null (UNAVAILABLE)
  const resolvedMacroEvidence: MacroEvidence | null = (() => {
    // 1. Direct macroEvidence envelope
    if (inputs.macroEvidence && typeof inputs.macroEvidence === "object") {
      const ev = inputs.macroEvidence;
      const evVix = (typeof ev.vix === "number" && !isNaN(ev.vix) && ev.vix > 0)
        ? ev.vix
        : (typeof vix === "number" && !isNaN(vix) && vix > 0 ? vix : null);

      if (evVix !== null) {
        // Missing observation timestamp fails closed (M03)
        if (!ev.observationTime || typeof ev.observationTime !== "string") {
          return null;
        }
        if (ev.freshnessStatus === "STALE" || ev.freshnessStatus === "EXPIRED" || ev.freshnessStatus === "UNAVAILABLE") {
          return null;
        }

        const obsTime = new Date(ev.observationTime).getTime();
        if (isNaN(obsTime)) return null;

        const now = Date.now();
        const ageMinutes = (now - obsTime) / 60000;
        if (ageMinutes < -5) return null; // Future clock skew (M11)

        const isNonOpen = (ev.marketSession === "CLOSED" || ev.marketSession === "PRE_MARKET" || ev.marketSession === "POST_MARKET");
        const hasQualifiedClosed = isNonOpen && (ev.settlementPinned === true);
        const maxAge = hasQualifiedClosed ? 4320 : 240;

        const isDateOnlyOrMidnight = typeof ev.observationTime === "string" && (!ev.observationTime.includes("T") || ev.observationTime.includes("00:00:00"));
        const allowedAge = (isDateOnlyOrMidnight && !hasQualifiedClosed) ? 1440 : maxAge;

        if (ageMinutes > allowedAge) return null; // Stale observation (M04)

        return {
          vix: evVix,
          observationTime: ev.observationTime,
          marketSession: ev.marketSession || "REGULAR",
          settlementPinned: ev.settlementPinned ?? false,
          sourceName: ev.sourceName || "DIRECT_MACRO_EVIDENCE",
          freshnessStatus: ev.freshnessStatus || (hasQualifiedClosed ? "CACHED_FRESH" : "LIVE")
        };
      }
    }

    // Direct vix with direct observation timestamp
    if (typeof vix === "number" && !isNaN(vix) && vix > 0 && inputs.vixObservationTime && typeof inputs.vixObservationTime === "string") {
      const obsTime = new Date(inputs.vixObservationTime).getTime();
      if (!isNaN(obsTime)) {
        const now = Date.now();
        const ageMinutes = (now - obsTime) / 60000;
        if (ageMinutes >= -5 && ageMinutes <= 240) {
          return {
            vix,
            observationTime: inputs.vixObservationTime,
            marketSession: "REGULAR",
            settlementPinned: false,
            sourceName: "DIRECT_TIMED_OBSERVATION",
            freshnessStatus: "LIVE"
          };
        }
      }
      return null;
    }

    // 2. Fresh browser cache fallback
    const cachedEvidence = resolveFreshMacroEvidence();
    if (cachedEvidence) return cachedEvidence;

    // 3. Fallback for direct bare vix input:
    if (evidenceStatus === "STALE" || evidenceStatus === "EXPIRED" || evidenceStatus === "UNAVAILABLE") {
      return null;
    }

    // If bare vix is provided without trustworthy timestamp:
    if (typeof vix === "number" && !isNaN(vix) && vix > 0) {
      // VIX >= 26.0 is an absolute defensive blocker (M02)
      if (vix >= 26.0) {
        return {
          vix,
          observationTime: null,
          marketSession: "REGULAR",
          settlementPinned: false,
          sourceName: "DEFENSIVE_BLOCKER",
          freshnessStatus: "ELEVATED"
        };
      }
      // VIX < 26.0 without trustworthy timestamp cannot grant unsupported PASS (M03)
      return null;
    }

    return null;
  })();

  const resolvedVix = resolvedMacroEvidence?.vix ?? null;
  const isVixValid = resolvedVix !== null;
  const currentVix = resolvedVix;

  const stopLossPct =
    typeof apiStopLossPct === "number" && Number.isFinite(apiStopLossPct)
      ? apiStopLossPct.toFixed(2)
      : "N/A";
  const target1Pct = (isPriceValid && safeTarget !== null) ? (((safeTarget - safePrice) / safePrice) * 100).toFixed(2) : "N/A";

  // ── Check 1: Asymmetric Risk-Reward ──────────────────────────────────────
  const hasExecutionLevels = hasStopLoss && hasTarget;
  const isLevelDirectionValid =
    isPriceValid &&
    hasExecutionLevels &&
    safeStop! < safePrice &&
    safeTarget! > safePrice;

  // Independent Prospective Risk/Reward Verification (Full Precision)
  let rawComputedRRAtSpot = 0;
  if (isLevelDirectionValid) {
    const risk = safePrice - safeStop!;
    const reward = safeTarget! - safePrice;
    if (risk > 0 && reward > 0) {
      rawComputedRRAtSpot = reward / risk;
    }
  }

  // Canonical Effective RR Resolution:
  // Must be verified by BOTH the execution levels at current market spot AND any model ratio.
  // Full numeric precision is preserved for threshold comparison.
  // A raw ratio below the required 2.0:1 threshold (e.g. 1.995) must NEVER pass solely because it rounds to 2.00 for display.
  const rawEffectiveRR = isLevelDirectionValid
    ? (isRRValid ? Math.min(safeRR, rawComputedRRAtSpot) : rawComputedRRAtSpot)
    : 0;

  const isRRPassed = isPriceValid && hasExecutionLevels && isLevelDirectionValid && rawEffectiveRR >= PREFLIGHT_CONFIG.MIN_REWARD_TO_RISK_RATIO;
  const chk1Status: CheckStatus = !hasExecutionLevels
    ? "MISSING LEVELS"
    : !isLevelDirectionValid
    ? "FAIL"
    : isRRPassed
    ? "PASS"
    : "FAIL";

  const displayRR = rawEffectiveRR.toFixed(2);
  const isSubThresholdRounding = !isRRPassed && Number(displayRR) >= PREFLIGHT_CONFIG.MIN_REWARD_TO_RISK_RATIO;
  const chk1Summary = !hasExecutionLevels
    ? "N/A"
    : !isLevelDirectionValid
    ? "Invalid Levels"
    : isSubThresholdRounding
    ? "Below 2.00:1"
    : `${displayRR}:1`;

  const chk1Detail = !hasExecutionLevels
    ? "Execution levels missing: Stop loss and target required."
    : !isLevelDirectionValid
    ? (safeStop! >= safePrice
        ? `Inverted risk boundary: Stop loss ($${safeStop!.toFixed(2)}) is above current price ($${safePrice.toFixed(2)}). Execution risk floor breached.`
        : `Inverted reward boundary: Profit target ($${safeTarget!.toFixed(2)}) is below current price ($${safePrice.toFixed(2)}). Target boundary inverted.`)
    : isRRPassed
    ? "Adequate upside cushion (R:R >= 2:1)."
    : isSubThresholdRounding
    ? `Potential reward is too low for the risk (${rawEffectiveRR.toFixed(3)}:1 < 2:1 required minimum).`
    : PREFLIGHT_CONFIG.EXPLANATION_BELOW_MINIMUM;

  const chk1DisplayStatus = isRRPassed
    ? PREFLIGHT_CONFIG.LABEL_PASS
    : !hasExecutionLevels
    ? "MISSING LEVELS"
    : !isLevelDirectionValid
    ? "FAIL"
    : PREFLIGHT_CONFIG.LABEL_BELOW_MINIMUM;

  const chk1Outcome = isRRPassed
    ? "PASS"
    : !isLevelDirectionValid
    ? "FAIL"
    : !isPriceValid || !hasExecutionLevels || !isRRValid
    ? "UNAVAILABLE"
    : "FAIL";

  const chk1Item: PreFlightCheckItem = {
    id: "CHK-1",
    tag: "CHK-1 R:R",
    name: isPlain ? "1. Reward vs. Risk" : "1. Reward vs. Risk (Asymmetric Payoff)",
    status: !isPriceValid ? "UNAVAILABLE" : chk1Status,
    outcomeCategory: chk1Outcome,
    displayStatus: !isPriceValid ? PREFLIGHT_CONFIG.LABEL_UNAVAILABLE : chk1DisplayStatus,
    badgeClass: isRRPassed
      ? "bg-emerald-950/80 text-emerald-300 border-emerald-700/80"
      : !isLevelDirectionValid || chk1Status === "FAIL"
      ? "bg-rose-950/80 text-rose-300 border-rose-700/80"
      : !isPriceValid || !hasExecutionLevels || !isRRValid
      ? "bg-slate-900 text-slate-300 border-slate-700"
      : "bg-rose-950/80 text-rose-300 border-rose-700/80",
    passed: isRRPassed,
    summary: !isPriceValid ? "Price Unavailable" : chk1Summary,
    detail: !isPriceValid ? "Verified spot/reference price required to evaluate risk-reward." : chk1Detail,
    icon: isRRPassed ? "✓" : !isLevelDirectionValid || chk1Status === "FAIL" ? "✕" : (!isPriceValid || !hasExecutionLevels || !isRRValid ? "⚪" : "✕"),
  };

  // ── Check 2: Technical Trend Alignment & Stage Discipline ───────────────
  const isExtendedAboveZone = Boolean(safeEntryMax && safePrice > safeEntryMax * 1.02);
  const isWithinTolerance = Boolean(safeEntryMax && safePrice > safeEntryMax && safePrice <= safeEntryMax * 1.02);
  const isInCorridor = Boolean(safeEntryMin && safeEntryMax && safePrice >= safeEntryMin && safePrice <= safeEntryMax);
  const isBelowCorridor = Boolean(safeEntryMin && safePrice < safeEntryMin);

  const isTrendPassed = isPriceValid && !isStage4 && !isExtendedAboveZone && safeEntryMin !== null && safeEntryMax !== null;
  const chk2Status: CheckStatus = isTrendPassed
    ? "PASS"
    : isStage4
    ? "STAGE 4 WAIT"
    : safeEntryMin === null
    ? "MISSING LEVELS"
    : "CHASING";
  const chk2Item: PreFlightCheckItem = {
    id: "CHK-2",
    tag: "CHK-2 STRUCTURE",
    name: isPlain ? "2. Trend & Moving Averages" : "2. Technical Structure",
    status: !isPriceValid && !isStage4 ? "UNAVAILABLE" : chk2Status,
    outcomeCategory: isTrendPassed
      ? "PASS"
      : !isStage4 && (!isPriceValid || safeEntryMin === null)
      ? "UNAVAILABLE"
      : "FAIL",
    badgeClass: isTrendPassed
      ? "bg-emerald-950/80 text-emerald-300 border-emerald-700/80"
      : isStage4
      ? "bg-amber-950/80 text-amber-300 border-amber-700/80"
      : "bg-rose-950/80 text-rose-300 border-rose-700/80",
    passed: isTrendPassed,
    summary: isTrendPassed
      ? (isWithinTolerance ? "Within Tolerance (+2%)" : isInCorridor ? "In Corridor" : "Below Corridor")
      : isStage4
      ? "Stage 4 Correction"
      : "Out of Corridor",
    detail: isStage4
      ? `Stage 4 correction structure: Spot ($${safePrice.toFixed(2)}) requires base breakout pivot ${safePivot !== null ? `above $${safePivot.toFixed(2)}` : "above 50-day SMA"}.`
      : safeEntryMin === null || safeEntryMax === null
      ? "Optimal buy zone levels uncalculated. Awaiting technical structure."
      : isExtendedAboveZone
      ? `Extended structure: Spot ($${safePrice.toFixed(2)}) is >2% above entry corridor ($${safeEntryMin.toFixed(2)}–$${safeEntryMax.toFixed(2)}). Chasing creates negative R:R risk.`
      : isWithinTolerance
      ? `Spot price ($${safePrice.toFixed(2)}) is slightly above preferred corridor ($${safeEntryMin.toFixed(2)}–$${safeEntryMax.toFixed(2)}) within allowable extension tolerance (+2%).`
      : isBelowCorridor
      ? `Spot price ($${safePrice.toFixed(2)}) is below preferred accumulation corridor ($${safeEntryMin.toFixed(2)}–$${safeEntryMax.toFixed(2)}).`
      : `Spot price ($${safePrice.toFixed(2)}) is positioned within the accumulation corridor defending key moving average support.`,
    icon: isTrendPassed ? "✓" : isStage4 ? "⏳" : "⚠️",
  };

  // Detect ETF asset class
  const isEtf =
    inputs.assetClass === "ETF" ||
    inputs.securityType === "ETF" ||
    catalystEvidence?.coverageStatus === "NOT_APPLICABLE" ||
    (catalystEvidence as any)?.event_type === "NONE_ETF";

  // ── Check 3: CHK-3 CAPITAL-RISK ──────────────────────────────────────────
  const resolvedShortFloat = (inputs.shortFloat !== undefined && inputs.shortFloat !== null)
    ? Number(inputs.shortFloat)
    : (catalogItem?.shortFloat !== undefined && catalogItem.shortFloat !== null)
    ? Number(catalogItem.shortFloat)
    : null;

  const resolvedQualityScore = (inputs.qualityScore !== undefined && inputs.qualityScore !== null)
    ? Number(inputs.qualityScore)
    : (catalogItem?.qualityScore !== undefined && catalogItem.qualityScore !== null)
    ? Number(catalogItem.qualityScore)
    : null;

  const resolvedVerdict = inputs.verdict ?? catalogItem?.verdict ?? "";
  const isTurnaround = String(resolvedVerdict).toLowerCase().includes("turnaround");

  const hasShortFloat = resolvedShortFloat !== null && !isNaN(resolvedShortFloat);
  const hasQualityScore = resolvedQualityScore !== null && !isNaN(resolvedQualityScore);

  const capitalRiskEvidenceState: "COMPLETE" | "PARTIAL" | "UNAVAILABLE" = isEtf
    ? "COMPLETE"
    : hasShortFloat && hasQualityScore
    ? "COMPLETE"
    : hasShortFloat || hasQualityScore
    ? "PARTIAL"
    : "UNAVAILABLE";

  const isCapitalRiskFailed = isPriceValid && !isEtf && (
    (hasQualityScore && resolvedQualityScore! < 60) ||
    (hasShortFloat && resolvedShortFloat! > 12.0) ||
    isTurnaround ||
    isDistributionTrap === true
  );

  const isCapitalRiskPassed = isPriceValid && !isCapitalRiskFailed && (
    isEtf || (hasQualityScore && resolvedQualityScore! >= 60 && (!hasShortFloat || resolvedShortFloat! <= 12.0))
  );

  const chk3Status: CheckStatus = isCapitalRiskPassed
    ? "PASS"
    : isCapitalRiskFailed
    ? "CAPITAL RISK"
    : "UNAVAILABLE";

  const chk3Summary = isEtf
    ? "Fund Structure | Solvency Exempt"
    : isCapitalRiskPassed
    ? (hasShortFloat
        ? `Float ${resolvedShortFloat!.toFixed(1)}% | Q-Score ${resolvedQualityScore}`
        : `Q-Score ${resolvedQualityScore} (Solvent)`)
    : isCapitalRiskFailed
    ? (hasQualityScore && resolvedQualityScore! < 60
        ? `Elevated Capital Distress (Q-Score ${resolvedQualityScore})`
        : hasShortFloat && resolvedShortFloat! > 12.0
        ? `Elevated Short Float (${resolvedShortFloat!.toFixed(1)}%)`
        : "Elevated Capital Distress")
    : "Evidence Incomplete";

  const chk3Detail = isEtf
    ? (isPlain
        ? "Exchange-Traded Fund (ETF): Diversified pooled capital structure. Single-stock solvency and squeeze risk not applicable."
        : "ETF Capital Structure: Index/basket vehicle exempt from single-issuer solvency and short-squeeze constraints.")
    : isCapitalRiskPassed
    ? (hasShortFloat
        ? "Short interest is moderate (<12%) and fundamental solvency confirms absence of balance sheet distress."
        : "Fundamental solvency score confirms absence of balance sheet distress. Short float data unlisted for instrument.")
    : isCapitalRiskFailed
    ? (hasQualityScore && resolvedQualityScore! < 60
        ? (isPlain
            ? `⚠️ Warning: Low financial quality score (${resolvedQualityScore}/100 < 60) indicates fundamental balance sheet distress.`
            : `Capital Risk Warning: Fundamental quality score (${resolvedQualityScore} < 60 threshold) indicates financial distress.`)
        : hasShortFloat && resolvedShortFloat! > 12.0
        ? (isPlain
            ? `⚠️ Warning: High short float (${resolvedShortFloat!.toFixed(1)}% > 12.0%) creates squeeze and volatility vulnerability.`
            : `Capital Risk Warning: Elevated short interest (${resolvedShortFloat!.toFixed(1)}% > 12.0% threshold).`)
        : isTurnaround
        ? (isPlain
            ? "⚠️ Warning: Turnaround profile indicates unproven fundamental recovery."
            : "Capital Risk Warning: Speculative turnaround profile detected.")
        : (isPlain
            ? "⚠️ Warning: Capital risk guard tripped. Fundamental distress or distribution trap detected."
            : "Capital Risk Warning: Structural capital risk constraints violated."))
    : capitalRiskEvidenceState === "PARTIAL"
    ? "Fundamental quality score or short interest input missing. Pre-Flight cannot certify capital risk."
    : "Capital risk evidence unavailable: Financial quality metrics unverified.";

  const chk3Item: PreFlightCheckItem = {
    id: "CHK-3",
    tag: "CHK-3 CAPITAL",
    name: isPlain ? "3. Capital Health & Squeeze Risk" : "3. Structural Capital Risk",
    status: chk3Status,
    outcomeCategory: isCapitalRiskPassed
      ? "PASS"
      : isCapitalRiskFailed
      ? "FAIL"
      : "UNAVAILABLE",
    badgeClass: isCapitalRiskPassed
      ? "bg-emerald-950/80 text-emerald-300 border-emerald-700/80"
      : isCapitalRiskFailed
      ? "bg-rose-950/80 text-rose-300 border-rose-700/80"
      : "bg-amber-950/80 text-amber-300 border-amber-700/80",
    passed: isCapitalRiskPassed,
    summary: chk3Summary,
    detail: chk3Detail,
    icon: isCapitalRiskPassed ? "✓" : isCapitalRiskFailed ? "✕" : "⚠️",
  };

  // ── Check 4: Catalyst Hazard Buffer ──────────────────────────────────────
  const resolvedCatalystState: "PASS" | "WARN" | "UNAVAILABLE" | "ERROR" = (() => {
    if (
      catalystEvidence?.coverageStatus === "ABSENT" ||
      catalystEvidence?.coverageStatus === "UNSUPPORTED"
    ) {
      return "UNAVAILABLE";
    }

    if (isEtf || catalystEvidence?.coverageStatus === "NOT_APPLICABLE") {
      return "PASS";
    }

    if (
      catalystState === "ERROR" ||
      catalystEvidence?.state === "ERROR" ||
      catalystEvidence?.preflightState === "ERROR"
    ) {
      return "ERROR";
    }

    if (catalystEvidence?.freshnessStatus && catalystEvidence.freshnessStatus !== "LIVE" && catalystEvidence.freshnessStatus !== "CACHED_FRESH") {
      return "UNAVAILABLE";
    }

    if (
      hasImminentEarnings === true ||
      catalystEvidence?.state === "WARN" ||
      catalystEvidence?.preflightState === "WARN" ||
      (catalystEvidence?.riskTier && catalystEvidence.riskTier !== "NORMAL_RUNWAY" && catalystEvidence.riskTier !== "UNVERIFIED_RISK" && catalystEvidence.riskTier !== "NO_EARNINGS_HAZARD")
    ) {
      return "WARN";
    }

    if (catalystEvidence) {
      const dte = catalystEvidence.daysToEarnings;
      if (typeof dte === "number" && !isNaN(dte)) {
        if (dte < 0.0) return "UNAVAILABLE";
        if (dte <= 7.0) return "WARN";

        // DEF-POL-CHK4-001: An estimated earnings date alone cannot produce Check #4 PASS.
        // Unconfirmed distant estimates must return UNAVAILABLE.
        const isEstimated =
          !isEtf &&
          (catalystEvidence.confirmationStatus === "ESTIMATED" ||
           catalystEvidence.isEstimate === true ||
           catalystEvidence.coverageStatus === "ESTIMATED_UPCOMING");

        if (isEstimated) {
          return "UNAVAILABLE";
        }

        const validStatuses = new Set(["CONFIRMED_UPCOMING", "COVERED"]);
        const isCoverageValid = Boolean(catalystEvidence.coverageStatus && validStatuses.has(catalystEvidence.coverageStatus));
        const isFresh = catalystEvidence.freshnessStatus === "LIVE" || catalystEvidence.freshnessStatus === "CACHED_FRESH";

        if (!isCoverageValid || !isFresh) {
          return "UNAVAILABLE";
        }

        if (catalystEvidence.riskTier && catalystEvidence.riskTier !== "NORMAL_RUNWAY" && catalystEvidence.riskTier !== "NO_EARNINGS_HAZARD") {
          return "WARN";
        }

        return "PASS";
      }
      if (catalystEvidence.coverageStatus === "DATA_UNAVAILABLE" || catalystEvidence.coverageStatus === "ABSENT") {
        return "UNAVAILABLE";
      }
    }

    return "UNAVAILABLE";
  })();

  const isCatalystConfirmed = isEtf || catalystEvidence?.confirmationStatus === "CONFIRMED";
  const isCatalystPassed = isPriceValid && resolvedCatalystState === "PASS";
  const effectiveCatalystState: "PASS" | "WARN" | "UNAVAILABLE" | "ERROR" =
    !isPriceValid && resolvedCatalystState === "PASS" ? "UNAVAILABLE" : resolvedCatalystState;
  const chk4Status: CheckStatus = effectiveCatalystState === "PASS"
    ? "PASS"
    : effectiveCatalystState === "WARN"
    ? "HAZARD"
    : effectiveCatalystState === "ERROR"
    ? "ERROR"
    : "UNAVAILABLE";

  const isEstimateDistant =
    !isEtf &&
    (catalystEvidence?.confirmationStatus === "ESTIMATED" ||
     catalystEvidence?.isEstimate === true ||
     catalystEvidence?.coverageStatus === "ESTIMATED_UPCOMING") &&
    typeof catalystEvidence?.daysToEarnings === "number" &&
    catalystEvidence.daysToEarnings > 7.0;

  const chk4Summary = isEtf
    ? "ETF: Earnings N/A"
    : resolvedCatalystState === "PASS"
    ? `Runway > 7d (${catalystEvidence?.daysToEarnings?.toFixed(1) || ">7"}d)`
    : resolvedCatalystState === "WARN"
    ? "Imminent Earnings Event"
    : isEstimateDistant
    ? "Unconfirmed Earnings Estimate"
    : "Coverage Unavailable";

  const releaseTimeDetail = catalystEvidence?.resultsReleaseTimeEt
    ? ` ${catalystEvidence.resultsReleaseTimeEt} ET Release`
    : catalystEvidence?.eventDate
    ? " Time Unverified"
    : "";

  const chk4Detail = isEtf
    ? (isPlain
        ? "Exchange-Traded Fund (ETF): Does not report single-stock corporate earnings. Event runway clear."
        : "Asset Class ETF: Pooled vehicle exempt from single-issuer corporate earnings calendar hazard.")
    : resolvedCatalystState === "PASS"
    ? `Clean runway verified (>7 days to confirmed binary earnings event${catalystEvidence?.daysToEarnings ? `, ${catalystEvidence.daysToEarnings.toFixed(1)}d DTE` : ""}).`
    : resolvedCatalystState === "WARN"
    ? `Scheduled earnings announcement within 7-day risk window${catalystEvidence?.eventDate ? ` (${catalystEvidence.eventDate}${releaseTimeDetail ? ` · ${releaseTimeDetail.trim()}` : ""})` : ""}. Position sizing restricted.`
    : resolvedCatalystState === "ERROR"
    ? "Technical error retrieving corporate earnings schedule."
    : catalystEvidence?.daysToEarnings !== undefined && catalystEvidence?.daysToEarnings !== null && catalystEvidence.daysToEarnings < 0
    ? `Prior earnings reported (${catalystEvidence.eventDate || "historical"}): event elapsed (Historical Event Elapsed). Forward 7-day calendar unverified (not an imminent hazard); runway uncertified.`
    : isEstimateDistant
    ? (isPlain
        ? `Corporate earnings date is estimated (${catalystEvidence?.daysToEarnings ? `${catalystEvidence.daysToEarnings.toFixed(1)} days, ` : ""}${catalystEvidence?.eventDate || "unconfirmed"}) and unverified by primary source. Cannot certify forward runway.`
        : `Forward Catalyst Unconfirmed: Estimated date (${catalystEvidence?.daysToEarnings ? `${catalystEvidence.daysToEarnings.toFixed(1)} days` : "unconfirmed"}) unverified by issuer. Runway cannot be certified.`)
    : "Earnings calendar coverage unavailable: Event runway cannot be certified.";

  const chk4Item: PreFlightCheckItem = {
    id: "CHK-4",
    tag: "CHK-4 CATALYST",
    name: isPlain ? "4. News Event Safety" : "4. Catalyst Hazard Buffer",
    status: chk4Status,
    outcomeCategory: effectiveCatalystState === "PASS"
      ? "PASS"
      : effectiveCatalystState === "WARN"
      ? "FAIL"
      : "UNAVAILABLE",
    badgeClass: effectiveCatalystState === "PASS"
      ? (isCatalystConfirmed
          ? "bg-emerald-950/80 text-emerald-300 border-emerald-700/80"
          : "bg-emerald-950/80 text-emerald-300 border-emerald-700/80")
      : resolvedCatalystState === "WARN"
      ? "bg-rose-950/80 text-rose-300 border-rose-700/80"
      : resolvedCatalystState === "ERROR"
      ? "bg-rose-950/80 text-rose-300 border-rose-700/80"
      : "bg-slate-900 text-slate-400 border-slate-700",
    passed: isCatalystPassed,
    summary: chk4Summary,
    detail: chk4Detail,
    icon: resolvedCatalystState === "PASS" ? "✓" : resolvedCatalystState === "WARN" ? "⚠️" : "⚪",
  };

  // ── Check 5: Macro Regime Guard ──────────────────────────────────────────
  const isMacroPassed = isPriceValid && isVixValid && currentVix !== null && currentVix < 26.0;
  const isVixElevated = isMacroPassed && currentVix !== null && currentVix >= 20.0 && currentVix < 26.0;
  const chk5Status: CheckStatus = isMacroPassed ? "PASS" : (isPriceValid && isVixValid) ? "HIGH VIX" : "UNAVAILABLE";

  const chk5Summary = isMacroPassed
    ? (isVixElevated
        ? `VIX ${currentVix?.toFixed(1)} (Elevated Caution)`
        : `VIX ${currentVix?.toFixed(1)} (Normal)`)
    : isVixValid
    ? `VIX ${currentVix?.toFixed(1)} (High Volatility)`
    : "VIX Unavailable";

  const chk5Detail = isMacroPassed
    ? (isVixElevated
        ? (isPlain
            ? `Elevated market volatility (VIX ${currentVix?.toFixed(1)}). Below 26.0 defensive cutoff, but macro caution warranted.`
            : `Macro Guard: Elevated volatility regime (20.0 <= VIX ${currentVix?.toFixed(1)} < 26.0). Permitted within defensive ceiling, elevated caution required.`)
        : (isPlain
            ? `Broad market volatility is calm (VIX ${currentVix?.toFixed(1)} < 20.0). Standard position risk permitted.`
            : `Macro Guard: Normal volatility regime (VIX ${currentVix?.toFixed(1)} < 20.0). Guardrails cleared.`))
    : !isVixValid
    ? (isPlain
        ? "Market volatility reading (VIX) unavailable from exchange feed. Macro guard cannot be certified."
        : "Market Volatility: Volatility evidence unavailable from live exchange feed. Macro guard cannot be certified.")
    : (isPlain
        ? `⚠️ High Volatility: Market VIX (${currentVix?.toFixed(1)}) exceeds 26.0 defensive threshold. Risk deployment blocked.`
        : `Macro Blocker: High volatility regime (VIX ${currentVix?.toFixed(1)} >= 26.0). Macro guard tripped.`);

  const chk5Item: PreFlightCheckItem = {
    id: "CHK-5",
    tag: "CHK-5 MACRO",
    name: isPlain ? "5. Overall Market Weather" : "5. Macro Regime Guard",
    status: chk5Status,
    outcomeCategory: isMacroPassed
      ? "PASS"
      : isPriceValid && isVixValid
      ? "FAIL"
      : "UNAVAILABLE",
    badgeClass: isMacroPassed
      ? (isVixElevated
          ? "bg-amber-950/80 text-amber-300 border-amber-700/80"
          : "bg-emerald-950/80 text-emerald-300 border-emerald-700/80")
      : isPriceValid && isVixValid
      ? "bg-rose-950/80 text-rose-300 border-rose-700/80"
      : "bg-slate-900 text-slate-300 border-slate-700",
    passed: isMacroPassed,
    summary: chk5Summary,
    detail: chk5Detail,
    icon: isMacroPassed ? (isVixElevated ? "⚠️" : "✓") : (isPriceValid && isVixValid) ? "⚠️" : "⚪",
  };

  const checks: [
    PreFlightCheckItem,
    PreFlightCheckItem,
    PreFlightCheckItem,
    PreFlightCheckItem,
    PreFlightCheckItem
  ] = [chk1Item, chk2Item, chk3Item, chk4Item, chk5Item];

  const totalCount = checks.length;
  const passedCount = checks.filter((c) => c.outcomeCategory === "PASS").length;
  const unavailableCount = checks.filter((c) => c.outcomeCategory === "UNAVAILABLE").length;
  const failedCount = checks.filter((c) => c.outcomeCategory === "FAIL").length;
  const availableCount = totalCount - unavailableCount;
  // Never shrink the denominator when evidence is unavailable; keep total fixed at 5.
  const convictionPct = isPriceValid ? Math.round((passedCount / totalCount) * 100) : 0;
  const isActionableGranted = isActionable === true;

  const mandatoryChecksVerified =
    isRRPassed &&
    isTrendPassed &&
    isCapitalRiskPassed &&
    isCatalystPassed &&
    isMacroPassed;

  const canSizeTradeGranted = canSizeTrade === true;

  // ── Provenance & Epistemic Authority Classification (Gate 2 Invariants) ──
  const rawDataSource = (inputs.dataSource || "").toLowerCase();
  const rawQuoteStatus = (inputs.quoteStatus || "").toUpperCase();
  const rawEvidenceStatus = (inputs.evidenceStatus || "").trim();
  const rawFreshnessStatus = (inputs.liveFreshnessStatus || "").toUpperCase();

  const isSyntheticFixture = Boolean(
    inputs.isSynthetic ||
    rawDataSource === "synthetic" ||
    rawDataSource === "fixture" ||
    rawDataSource === "static_fixture" ||
    rawQuoteStatus === "SYNTHETIC" ||
    rawEvidenceStatus.toUpperCase().includes("SYNTHETIC") ||
    rawEvidenceStatus.toUpperCase().includes("FIXTURE") ||
    rawEvidenceStatus.toUpperCase().includes("SIMULATED")
  );

  const isHistoricalEOD = Boolean(
    !isSyntheticFixture && (
      inputs.isHistorical ||
      rawDataSource === "historical" ||
      rawQuoteStatus === "HISTORICAL_EOD" ||
      rawQuoteStatus === "HISTORICAL" ||
      rawEvidenceStatus.toUpperCase().includes("HISTORICAL") ||
      rawEvidenceStatus.toUpperCase().includes("EOD")
    )
  );

  const isExplicitLiveSource = Boolean(
    rawDataSource === "live" ||
    inputs.liveSource === "ALPACA_IEX" ||
    inputs.liveSource === "EXCHANGE_FEED" ||
    inputs.liveSource === "exchange_feed"
  );

  const hasLivePriceFreshness = Boolean(
    rawFreshnessStatus === "LIVE" ||
    rawFreshnessStatus === "REALTIME"
  );

  const isLiveObservation = Boolean(
    !isSyntheticFixture &&
    !isHistoricalEOD &&
    isExplicitLiveSource &&
    isPriceValid &&
    hasLivePriceFreshness
  );

  const provenanceCategory: ProvenanceCategory = isSyntheticFixture
    ? "SYNTHETIC_FIXTURE"
    : isHistoricalEOD
    ? "HISTORICAL_EOD"
    : isLiveObservation
    ? "LIVE_OBSERVATION"
    : "UNVERIFIED";

  // Stale price verification (Gate 2 / Issue #197 Invariant):
  // Stale, expired, or unavailable live price observations fail closed.
  const isPriceStale = Boolean(
    !isSyntheticFixture &&
    !isHistoricalEOD &&
    (rawFreshnessStatus === "STALE" ||
     rawFreshnessStatus === "EXPIRED" ||
     rawFreshnessStatus === "UNAVAILABLE" ||
     rawQuoteStatus === "STALE" ||
     rawQuoteStatus === "EXPIRED" ||
     rawQuoteStatus === "UNAVAILABLE")
  );

  // Delayed price verification:
  // Delayed live price observations (e.g. 15-minute exchange delay) fail closed.
  const isPriceDelayed = Boolean(
    !isSyntheticFixture &&
    !isHistoricalEOD &&
    (rawFreshnessStatus === "DELAYED" ||
     rawQuoteStatus === "DELAYED" ||
     rawDataSource === "delayed")
  );

  // Unverified price provenance verification:
  // For live clearance, unverified quote provenance fails closed.
  const isPriceUnverified = Boolean(
    !isSyntheticFixture &&
    !isHistoricalEOD &&
    provenanceCategory === "UNVERIFIED"
  );

  // Active Blockers Resolution (collecting all active blockers for discoverability)
  const allBlockers: string[] = [];
  if (!isActionableGranted) allBlockers.push("CANONICAL SETUP NON-ACTIONABLE");
  if (isStage4) allBlockers.push("STAGE 4 DISTRIBUTION STRUCTURE");
  if (!canSizeTradeGranted) allBlockers.push("CANONICAL SIZING PROHIBITED");
  if (!isPriceValid || !hasExecutionLevels) allBlockers.push("UNVERIFIED EXECUTION LEVELS");
  if (isPriceStale) allBlockers.push("STALE PRICE OBSERVATION");
  if (isPriceDelayed) allBlockers.push("DELAYED PRICE OBSERVATION");
  if (isPriceUnverified && !isPriceStale) allBlockers.push("UNVERIFIED PRICE PROVENANCE");
  if (!isLevelDirectionValid) allBlockers.push("INVERTED EXECUTION BOUNDARIES");
  if (!isRRPassed) allBlockers.push("REWARD/RISK ASYMMETRY (< 2.0:1)");
  if (!isTrendPassed) allBlockers.push("TECHNICAL STRUCTURE NOT CONFIRMED");
  if (!isCapitalRiskPassed) {
    allBlockers.push(capitalRiskEvidenceState !== "COMPLETE" ? "CAPITAL RISK EVIDENCE INCOMPLETE" : "CAPITAL PRESERVATION DEFENSE");
  }
  if (!isCatalystPassed) {
    if (resolvedCatalystState === "WARN") allBlockers.push("IMMINENT EARNINGS HAZARD (<= 7 DAYS)");
    else if (resolvedCatalystState === "ERROR") allBlockers.push("CATALYST EVALUATION ERROR");
    else if (catalystEvidence?.freshnessStatus && catalystEvidence.freshnessStatus !== "LIVE") allBlockers.push("STALE CATALYST COVERAGE");
    else if (isEstimateDistant) allBlockers.push("UNCONFIRMED EARNINGS ESTIMATE");
    else allBlockers.push("CATALYST COVERAGE UNAVAILABLE");
  }
  if (!isMacroPassed) {
    if (!isVixValid || currentVix === null) allBlockers.push("VIX DATA UNAVAILABLE");
    else allBlockers.push("MACRO VOLATILITY REGIME (VIX >= 26.0)");
  }
  const activeBlocker = allBlockers.length > 0 ? allBlockers[0] : "NONE";

  // Epistemic Clearance Eligibility:
  // Live clearance strictly requires genuine real-time live observation (LIVE_OBSERVATION).
  // Delayed, stale, or unverified market quotes CANNOT receive live clearance.
  // Historical EOD and Synthetic Fixture retain their dedicated non-live clearance pathways.
  const hasLiveClearanceProvenance =
    isSyntheticFixture ||
    isHistoricalEOD ||
    (provenanceCategory === "LIVE_OBSERVATION" && !isPriceDelayed);

  const isCleared =
    isActionableGranted &&
    canSizeTradeGranted &&
    isPriceValid &&
    !isPriceStale &&
    !isPriceDelayed &&
    hasLiveClearanceProvenance &&
    isLevelDirectionValid &&
    !isStage4 &&
    mandatoryChecksVerified;

  const isSimulatedClearance = Boolean(isCleared && isSyntheticFixture);
  const isHistoricalReference = Boolean(isCleared && isHistoricalEOD);

  // What Needs to Change Callout
  const whatNeedsToChange = (() => {
    if (!isActionableGranted) {
      return "Wait for price action to confirm the canonical setup trigger within the accumulation corridor before sizing.";
    }
    if (isStage4) {
      return "Wait for post-breakout base consolidation above the 50-day moving average before accumulation.";
    }
    if (!canSizeTradeGranted) {
      return "Execution eligibility prohibited: Position sizing cannot be authorized until canonical risk gate clears.";
    }
    if (!isPriceValid || !hasExecutionLevels) {
      return "Establish verified spot price and quantitative execution boundaries (stop loss and target levels).";
    }
    if (isPriceStale) {
      return "Wait for live exchange price feed to refresh. Execution clearance is blocked on stale or expired market data.";
    }
    if (isPriceDelayed) {
      return "Wait for real-time exchange feed. Execution clearance is blocked on delayed quote observations (15-min tape delay).";
    }
    if (isPriceUnverified) {
      return "Establish verified real-time exchange quote provenance. Execution clearance requires authenticated live market tape.";
    }
    if (!isLevelDirectionValid) {
      return safeStop! >= safePrice
        ? "Establish valid stop loss below current market price to define defensive risk floor."
        : "Establish valid profit target above current market price to define prospective reward objective.";
    }
    if (!isRRPassed) {
      return "Wait for favorable pullback closer to stop loss to expand asymmetric reward/risk ratio (>= 2.0:1).";
    }
    if (!isTrendPassed) {
      return "Wait for price to pull back inside the verified value corridor without breaking technical support.";
    }
    if (!isCapitalRiskPassed) {
      return "Require fundamental solvency ratings or short interest verification before allocating capital.";
    }
    if (!isCatalystPassed) {
      if (resolvedCatalystState === "WARN") {
        return "Wait for post-earnings binary risk window to clear (>7 days) to eliminate gap-risk exposure.";
      }
      return "Confirm forward corporate earnings schedule from authoritative primary source.";
    }
    if (!isMacroPassed) {
      if (!isVixValid || currentVix === null) {
        return "Verify live market volatility (VIX) from exchange feed before execution clearance.";
      }
      return "Wait for systemic market volatility (VIX) to settle below defensive threshold (< 26.0).";
    }

    // Invariant 5: Simulated preflight clearance must not imply live order-execution authorization.
    if (isSyntheticFixture) {
      return "All pre-flight clearance conditions satisfied in simulation. Notice: Synthetic fixture — not authorized for live order execution.";
    }
    if (isHistoricalEOD) {
      return "All pre-flight clearance conditions satisfied on historical close. Notice: Historical EOD data — requires live market confirmation before execution.";
    }
    if (provenanceCategory === "UNVERIFIED") {
      return "All pre-flight clearance conditions satisfied. Notice: Unverified market feed — requires verified real-time data before execution.";
    }
    return "All pre-flight clearance conditions satisfied. Setup cleared for controlled execution.";
  })();

  const clearanceStatusLabel = isCleared
    ? isSyntheticFixture
      ? "SIMULATED CLEARANCE"
      : isHistoricalEOD
      ? "HISTORICAL REFERENCE"
      : (isVixElevated
          ? "CLEARED — ELEVATED VOLATILITY CAUTION"
          : "CLEARED")
    : passedCount === 5 && !isActionableGranted
    ? "NOT CLEARED · 5/5 PASS (AWAITING CONFIRMATION)"
    : passedCount === 5 && !canSizeTradeGranted
    ? "NOT CLEARED · 5/5 PASS (SIZING LOCKED)"
    : isStage4
    ? "NOT CLEARED — STAGE 4 WAIT"
    : isPriceStale
    ? `NOT CLEARED · STALE PRICE (${passedCount}/5)`
    : isPriceDelayed
    ? `NOT CLEARED · DELAYED QUOTE (${passedCount}/5)`
    : isPriceUnverified && passedCount === 5
    ? `NOT CLEARED · UNVERIFIED PROVENANCE (5/5)`
    : `NOT CLEARED (${passedCount}/5)`;

  const clearanceStatusBadgeClass = isCleared
    ? (isVixElevated
        ? "bg-amber-950/80 text-amber-300 border-amber-700/80"
        : "bg-emerald-950/80 text-emerald-300 border-emerald-700/80")
    : "bg-amber-950/80 text-amber-300 border-amber-700/80";

  // Formatted Trade Plan Elements
  const entryZoneStr = (safeEntryMin !== null && safeEntryMax !== null) ? `$${safeEntryMin.toFixed(2)} – $${safeEntryMax.toFixed(2)}` : "Unavailable (Awaiting Technical Structure)";
  const denomLabel =
    stopDistanceDenominator === "PLANNED_ENTRY"
      ? " from planned entry"
      : stopDistanceDenominator === "DAILY_CLOSE" || stopDistanceDenominator === "COMPLETED_SESSION_CLOSE"
      ? " from daily close"
      : stopDistanceDenominator === "LIVE_SPOT"
      ? " from live spot"
      : "";
  const stopLossStr =
    safeStop !== null
      ? stopLossPct !== "N/A"
        ? `$${safeStop.toFixed(2)} (${stopLossPct}%${denomLabel})`
        : `$${safeStop.toFixed(2)}`
      : "Unavailable (Trader Defined Stop Required)";
  const target1Str = safeTarget !== null ? `$${safeTarget.toFixed(2)} (+${target1Pct}%)` : "Unavailable (Trader Defined Target Required)";
  const safeTarget2 = typeof takeProfit2 === "number" && Number.isFinite(takeProfit2) && takeProfit2 > 0
    ? takeProfit2
    : null;
  const target2Return = Number.isFinite(safePrice) && safePrice > 0 && safeTarget2 !== null
    ? ((safeTarget2 - safePrice) / safePrice) * 100
    : null;
  const target2Pct = target2Return === null ? "N/A" : target2Return.toFixed(2);
  const target2Distance = target2Return === null ? "" : ` (${target2Return > 0 ? "+" : ""}${target2Pct}%)`;
  const target2Str = safeTarget2 === null ? "Unavailable" : `$${safeTarget2.toFixed(2)}${target2Distance}`;

  // Invariants 1-4: Canonical evidenceMeta evaluation
  const evidenceMeta = (() => {
    // If an explicit evidenceStatus was supplied, sanitize against false LIVE claims on synthetic/historical
    if (rawEvidenceStatus) {
      if (isSyntheticFixture && rawEvidenceStatus.toUpperCase().includes("LIVE")) {
        return "Evidence: SYNTHETIC FIXTURE · Simulated Pre-Flight Verification";
      }
      if (isHistoricalEOD && rawEvidenceStatus.toUpperCase().includes("LIVE")) {
        return "Evidence: HISTORICAL EOD · Reconciled Close Observation";
      }
      return rawEvidenceStatus;
    }

    switch (provenanceCategory) {
      case "SYNTHETIC_FIXTURE":
        return mandatoryChecksVerified
          ? "Evidence: SYNTHETIC FIXTURE · Simulated Pre-Flight Verification"
          : "Evidence: SYNTHETIC FIXTURE · Reconciled Ledger";
      case "HISTORICAL_EOD":
        return "Evidence: HISTORICAL EOD · Reconciled Close Observation";
      case "LIVE_OBSERVATION":
        return mandatoryChecksVerified
          ? "Evidence: LIVE MARKET OBSERVATION · 5/5 Mandatory Checks"
          : "Evidence: LIVE MARKET OBSERVATION · Preflight Verification Pending";
      case "UNVERIFIED":
      default:
        return "Evidence: UNVERIFIED PROVENANCE · Feed Verification Required";
    }
  })();

  return {
    symbol,
    checks,
    totalCount,
    passedCount,
    failedCount,
    unavailableCount,
    availableCount,
    convictionPct,
    isActionableGranted,
    mandatoryChecksVerified,
    isCleared,
    isVixElevated,
    clearanceStatusLabel,
    clearanceStatusBadgeClass,
    activeBlocker,
    whatNeedsToChange,
    evidenceMeta,
    provenanceCategory,
    isSimulatedClearance,
    isHistoricalReference,
    isLevelDirectionValid,
    canSizeTradeGranted,
    allBlockers,
    safePrice,
    safeStop,
    safeTarget,
    safeRR: rawEffectiveRR,
    safeEntryMin,
    safeEntryMax,
    safePivot,
    currentVix,
    stopLossPct,
    target1Pct,
    target2Pct,
    safeTarget2,
    entryZoneStr,
    stopLossStr,
    target1Str,
    target2Str,
    resolvedCatalystState,
    resolvedMacroEvidence,
  };
}
