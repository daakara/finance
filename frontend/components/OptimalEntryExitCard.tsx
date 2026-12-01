"use client";

import { useState, useEffect } from "react";
import { ShieldCheck, Scale, Bell, Briefcase } from "lucide-react";
import { isUxReviewOnly } from "../lib/uxReviewBoundary";
import { useUxReviewOnly } from "../hooks/useUxReviewOnly";
import { OptimalExecutionPlan } from "../lib/api";
import InsightProvenanceModal from "./InsightProvenanceModal";
import PositionSizerModal from "./PositionSizerModal";
import AlertTriggerModal from "./AlertTriggerModal";
import { addPortfolioPosition } from "../lib/portfolio";
import {
  resolveDecisionReadiness,
  resolveTacticalExecutionHint,
  validateCanonicalActionable,
} from "../lib/decisionReadiness";
import { resolvePresentationState } from "../lib/decisionPresentation";
import { evaluateCorridorLocation } from "../lib/corridorLocation";
import { resolveFreshCachedVix } from "../lib/preflightEvaluator";

interface OptimalEntryExitCardProps {
  symbol: string;
  onOpenPreFlight?: () => void;
  onOpenSizer?: () => void;
  executionPlan?: OptimalExecutionPlan;
  currentPrice?: number | null;
  liveSpotPrice?: number | null;
  analysisReferencePrice?: number | null;
  marketPriceState?: any;
  liveFreshness?: "REALTIME" | "DELAYED" | "UNAVAILABLE" | "STALE" | string;
  marketSession?: string;
  userRole?: "DAY_TRADER" | "LONG_TERM";
  smartMoney?: any;
  macroRegime?: any;
  vix?: number | null;
  isActionable?: boolean | string | null;
  canSizeTrade?: boolean;
  decisionState?: string;
  decisionStateLabel?: string;
  catalystForecast?: any;
  corporateEvent?: any;
  preflightCleared?: boolean;
  activeBlocker?: string | null;
  currency?: string;
}

export default function OptimalEntryExitCard({
  symbol,
  onOpenPreFlight,
  onOpenSizer,
  executionPlan,
  currentPrice,
  liveSpotPrice,
  analysisReferencePrice,
  marketPriceState,
  liveFreshness,
  marketSession,
  userRole = "LONG_TERM",
  smartMoney,
  macroRegime,
  vix,
  isActionable,
  canSizeTrade,
  decisionState,
  decisionStateLabel,
  catalystForecast,
  corporateEvent,
  preflightCleared,
  activeBlocker,
  currency,
}: OptimalEntryExitCardProps) {
  const reviewOnly = useUxReviewOnly();
  const [isSizerOpen, setIsSizerOpen] = useState<boolean>(false);
  const [isAlertOpen, setIsAlertOpen] = useState<boolean>(false);
  const [vernacularMode, setVernacularMode] = useState<"PLAIN_ENGLISH" | "PRO_QUANT">(userRole === "DAY_TRADER" ? "PRO_QUANT" : "PLAIN_ENGLISH");
  const [logStatus, setLogStatus] = useState<string | null>(null);

  const resolvedCurrency = (currency || "").toUpperCase().trim();
  const currencySymbol = resolvedCurrency === "EUR" ? "€" : (resolvedCurrency === "USD" ? "$" : (resolvedCurrency ? `${resolvedCurrency} ` : ""));

  const handleOpenSizer = () => {
    if (onOpenSizer) {
      onOpenSizer();
    } else {
      setIsSizerOpen(true);
    }
  };

  useEffect(() => {
    if (typeof window !== "undefined") {
      const saved = localStorage.getItem("ARX_VERNACULAR_MODE") as "PLAIN_ENGLISH" | "PRO_QUANT" | null;
      if (saved) setVernacularMode(saved);
    }
    const handleVernacular = (e: Event) => {
      const custom = e as CustomEvent<"PLAIN_ENGLISH" | "PRO_QUANT">;
      if (custom.detail) setVernacularMode(custom.detail);
    };
    window.addEventListener("finance:vernacular-change", handleVernacular);
    return () => window.removeEventListener("finance:vernacular-change", handleVernacular);
  }, []);

  const isPlain = vernacularMode === "PLAIN_ENGLISH";

  if (!executionPlan) return null;

  const isDayTrader = userRole === "DAY_TRADER";
  const {
    current_price,
    optimal_entry_min,
    optimal_entry_max,
    stop_loss,
    stop_loss_pct,
    take_profit_1,
    take_profit_1_pct,
    take_profit_2,
    take_profit_2_pct,
    risk_reward_ratio,
    setup_pattern,
    entry_thesis,
    invalidation_condition,
    stage_phase,
    vcp_contraction_status,
  } = executionPlan as {
    [K in keyof OptimalExecutionPlan]: NonNullable<OptimalExecutionPlan[K]>;
  };

  // ── Pre-Flight VIX authority resolution (AC-W3-MACRO-001) ───────────────
  // Resolves strictly through canonical macro ribbon authority.
  // 1. Direct macroRegime prop if it carries vix.value or vix.level or numeric vix
  // 2. localStorage snapshot from MarketCommandRibbon (FINANCE_MARKET_SNAPSHOTS_V1)
  // If unavailable, vix is strictly undefined (no synthetic 28.0/99.0/15.0 fallbacks).
  const resolvedVix = (() => {
    if (typeof vix === "number" && !isNaN(vix) && vix > 0) {
      return vix;
    }
    if (macroRegime?.vix != null) {
      if (typeof macroRegime.vix === "number" && !isNaN(macroRegime.vix) && macroRegime.vix > 0) {
        return macroRegime.vix;
      }
      const val = macroRegime.vix.value ?? macroRegime.vix.level;
      if (typeof val === "number" && !isNaN(val) && val > 0) {
        return val;
      }
    }
    const freshCached = resolveFreshCachedVix();
    return freshCached !== null ? freshCached : undefined;
  })();

  // ── Price Authority Resolution (INV-PRICE-001 through INV-PRICE-010) ────────
  // Canonical Live Spot Price (streamed market observation during active session)
  const canonicalLiveSpot = typeof liveSpotPrice === "number" && Number.isFinite(liveSpotPrice) && liveSpotPrice > 0
    ? liveSpotPrice
    : (typeof executionPlan?.live_spot_price === "number" && Number.isFinite(executionPlan.live_spot_price) && executionPlan.live_spot_price > 0
        ? executionPlan.live_spot_price
        : null);

  // Canonical Analysis Reference Price (completed session close used to anchor technical models & targets)
  const canonicalAnalysisRef = typeof analysisReferencePrice === "number" && Number.isFinite(analysisReferencePrice) && analysisReferencePrice > 0
    ? analysisReferencePrice
    : (typeof executionPlan?.analysis_reference_price === "number" && Number.isFinite(executionPlan.analysis_reference_price) && executionPlan.analysis_reference_price > 0
        ? executionPlan.analysis_reference_price
        : (typeof current_price === "number" && Number.isFinite(current_price) && current_price > 0 ? current_price : null));

  // Resolved Live Freshness status
  const resolvedLiveFreshness = liveFreshness || marketPriceState?.liveFreshness || executionPlan?.live_freshness || "UNAVAILABLE";

  // Canonical Actionability Evaluation Price (mirrors backend OptimalExecutionEngine eval_price)
  const evalPrice = typeof executionPlan?.eval_price === "number" && Number.isFinite(executionPlan.eval_price) && executionPlan.eval_price > 0
    ? executionPlan.eval_price
    : (canonicalLiveSpot !== null
        ? canonicalLiveSpot
        : (canonicalAnalysisRef !== null ? canonicalAnalysisRef : current_price));

  const hasLiveSpot = canonicalLiveSpot !== null;
  const displayMarketPrice = hasLiveSpot ? canonicalLiveSpot : (canonicalAnalysisRef !== null ? canonicalAnalysisRef : current_price);

  // Cost basis resolution (INV-PRICE-005: only asserted when actual position exists)
  const hasUserPosition = typeof (executionPlan as any)?.user_cost_basis === "number" && (executionPlan as any).user_cost_basis > 0;
  const userCostBasis = hasUserPosition ? (executionPlan as any).user_cost_basis : null;

  const costBasisDescriptionPlain = userCostBasis
    ? `your executed purchase price (${currencySymbol}${userCostBasis.toFixed(2)})`
    : `breakeven based on your filled entry price`;

  const costBasisDescriptionQuant = userCostBasis
    ? `actual cost basis (${currencySymbol}${userCostBasis.toFixed(2)})`
    : `filled cost basis upon execution`;

  // Secondary dynamic live return percentages (optional secondary metrics)
  const liveTakeProfit1Pct = hasLiveSpot && displayMarketPrice > 0 && typeof take_profit_1 === "number"
    ? Number((((take_profit_1 - displayMarketPrice) / displayMarketPrice) * 100).toFixed(2))
    : null;
  const liveTakeProfit2Pct = hasLiveSpot && displayMarketPrice > 0 && typeof take_profit_2 === "number"
    ? Number((((take_profit_2 - displayMarketPrice) / displayMarketPrice) * 100).toFixed(2))
    : null;

  if (
    optimal_entry_min == null ||
    optimal_entry_max == null ||
    stop_loss == null ||
    take_profit_1 == null ||
    take_profit_2 == null ||
    risk_reward_ratio == null ||
    current_price <= 0
  ) {
    const unavailableReadiness = resolveDecisionReadiness({
      currentPrice: evalPrice,
      optimalEntryMin: optimal_entry_min,
      optimalEntryMax: optimal_entry_max,
      stagePhase: stage_phase,
      setupPattern: setup_pattern,
      candleCount: (executionPlan as any)?.candle_count ?? 0,
      isConfirmed: false,
      riskRewardRatio: risk_reward_ratio,
      stopLoss: stop_loss,
      takeProfit1: take_profit_1,
      vix: resolvedVix,
      freshnessStatus: resolvedLiveFreshness === "STALE" ? "STALE_HISTORICAL" : resolvedLiveFreshness,
      historicalPointInTimeCertified: (executionPlan as any)?.historicalPointInTimeCertified ?? (executionPlan as any)?.historical_pit_certified ?? null,
    });

    return (
      <div
        data-testid="conditional-trade-plan"
        className="bg-[var(--surface-1)] border border-[var(--border-subtle)] rounded-xl p-5 shadow-xl space-y-4 font-sans text-[var(--text-1)]"
      >
        <div className="flex items-center space-x-2 text-[var(--text-muted)]">
          <span className="w-2 h-2 rounded-full bg-[var(--text-muted)]"></span>
          <h3 className="text-sm font-bold text-[var(--text-1)]">{symbol} Execution Setup Unavailable</h3>
        </div>
        <p className="text-xs text-[var(--text-2)] leading-relaxed">
          {entry_thesis || "Historical candlestick depth is insufficient (< 50 trading sessions) or asset identity is unverified. Under Phase 18 quantitative integrity invariants, the platform strictly refuses to synthesize hypothetical entry ranges, stop-loss levels, or asymmetric profit targets."}
        </p>
        <div className="text-[11px] text-[var(--text-2)] font-mono bg-[var(--surface-2)] p-2.5 rounded border border-[var(--border-subtle)]">
          Status: {executionPlan.execution_status || "INSUFFICIENT_HISTORY"} • Invalidation: {invalidation_condition || "Awaiting verified historical exchange candles"}
        </div>
      </div>
    );
  }

  const isStage4 = Boolean(
    setup_pattern?.includes("Stage 4") ||
    stage_phase?.includes("Stage 4") ||
    setup_pattern?.includes("Correction")
  );

  const entryMin = Math.min(optimal_entry_min, optimal_entry_max);
  const entryMax = Math.max(optimal_entry_min, optimal_entry_max);

  const corridorLoc = evaluateCorridorLocation(evalPrice, optimal_entry_min, optimal_entry_max, 0.02);

  // Authority for inZone: backend market_location / execution_status has priority
  const isBackendInZone = executionPlan.market_location === "IN_BUY_ZONE" ||
    executionPlan.execution_status === "IN_BUY_ZONE" ||
    executionPlan.execution_status === "READY_TO_BUY";

  // Presentation inZone uses evalPrice (live spot / eval_price), NEVER analysis reference price as live
  // An asset above ceiling or below floor is geometrically NEVER inZone
  const isEvalPriceInCorridor = evalPrice >= entryMin && evalPrice <= entryMax;
  const inZone = corridorLoc.isValid && corridorLoc.isInside && isEvalPriceInCorridor && (
    executionPlan.market_location !== undefined
      ? isBackendInZone
      : true
  );

  const zoneWidth = Math.max(0.01, entryMax - entryMin);
  const zonePositionPct = inZone ? ((evalPrice - entryMin) / zoneWidth) * 100 : 50;
  const isStopVisible = executionPlan.execution_stop_visible !== undefined && executionPlan.execution_stop_visible !== null
    ? Boolean(executionPlan.execution_stop_visible)
    : Boolean(isActionable || inZone);

  const hasSmartMoneyConfluence = Boolean(
    (smartMoney?.optionsFlow && smartMoney.optionsFlow.some((f: any) => f.sentiment === "Bullish" || f.type?.includes("CALL"))) ||
    (smartMoney?.congressTrades && smartMoney.congressTrades.some((t: any) => t.tx_type === "Purchase"))
  );

  const isAdverseMacro = Boolean(
    resolvedVix ? resolvedVix > 20 : (macroRegime?.vix && Number(macroRegime.vix) > 20)
  );

  // Canonical Corporate Event & Catalyst State Resolution
  const resolvedCorporateEvent = corporateEvent || executionPlan.corporate_event || (executionPlan as any)?.catalystForecast?.corporate_event;
  const resolvedDaysToEarnings: number | null = (() => {
    if (typeof resolvedCorporateEvent?.days_to_earnings === "number") return resolvedCorporateEvent.days_to_earnings;
    if (typeof executionPlan.days_to_earnings === "number") return executionPlan.days_to_earnings;
    if (typeof (catalystForecast as any)?.days_to_earnings === "number") return (catalystForecast as any).days_to_earnings;
    return null;
  })();

  const resolvedCatalystState: "PASS" | "WARN" | "UNAVAILABLE" | "ERROR" = (() => {
    // 1. Explicit error states
    if (resolvedCorporateEvent?.preflight_state === "ERROR") {
      return "ERROR";
    }

    // 2. Freshness check: Stale or unverified coverage fails closed to UNAVAILABLE
    if (resolvedCorporateEvent?.freshness_status && resolvedCorporateEvent.freshness_status !== "LIVE") {
      return "UNAVAILABLE";
    }

    // 3. Source hazard precedence: Authoritative source hazard takes precedence over forward runway
    if (
      resolvedCorporateEvent?.has_imminent_earnings === true ||
      resolvedCorporateEvent?.preflight_state === "WARN" ||
      (resolvedCorporateEvent?.risk_tier && resolvedCorporateEvent.risk_tier !== "NORMAL_RUNWAY" && resolvedCorporateEvent.risk_tier !== "UNVERIFIED_RISK")
    ) {
      return "WARN";
    }

    // 4. Evidence-backed evaluation with Positive Allowlist
    if (resolvedDaysToEarnings !== null) {
      if (resolvedDaysToEarnings < 0.0) return "UNAVAILABLE"; // Invariant 3: completed historical event alone cannot establish clean forward runway
      if (resolvedDaysToEarnings <= 7.0) return "WARN";

      const validStatuses = ["CONFIRMED_UPCOMING", "ESTIMATED_UPCOMING", "COVERED"];
      const isCoverageValid = Boolean(resolvedCorporateEvent?.coverage_status && validStatuses.includes(resolvedCorporateEvent.coverage_status));
      const isFresh = resolvedCorporateEvent?.freshness_status === "LIVE";

      if (isCoverageValid && isFresh && resolvedCorporateEvent?.preflight_state !== "WARN") {
        return "PASS";
      }
      return "UNAVAILABLE";
    }

    if (resolvedCorporateEvent?.preflight_state === "PASS" && resolvedCorporateEvent?.freshness_status === "LIVE") {
      return "PASS";
    }

    if (resolvedCorporateEvent?.coverage_status === "DATA_UNAVAILABLE" || resolvedCorporateEvent?.coverage_status === "ABSENT") {
      return "UNAVAILABLE";
    }
    return "UNAVAILABLE";
  })();

  const derivedHasImminentEarnings = resolvedCatalystState === "WARN";

  const derivedCatalystEvidence = {
    state: resolvedCatalystState,
    daysToEarnings: resolvedDaysToEarnings,
    eventDate: resolvedCorporateEvent?.event_date_et || (catalystForecast as any)?.event_date_et,
    callTimeEt: resolvedCorporateEvent?.conference_call_time_et,
    resultsReleaseTimeEt: resolvedCorporateEvent?.results_release_time_et,
    sourceName: resolvedCorporateEvent?.source_name,
    confirmationStatus: resolvedCorporateEvent?.confirmation_status,
    coverageStatus: resolvedCorporateEvent?.coverage_status,
    freshnessStatus: resolvedCorporateEvent?.freshness_status,
    riskTier: resolvedCorporateEvent?.risk_tier,
    isEstimate: resolvedCorporateEvent?.is_estimate,
    preflightState: resolvedCorporateEvent?.preflight_state,
  };

  // isDistributionTrap: Deprecated options-flow heuristic; single-asset options flow is unconnected.
  // Pre-Flight Check 3 is canonically scoped to Capital Risk evaluated via MASTER_ASSET_CATALOG.
  const derivedIsDistributionTrap = undefined;

  const handleLogToPortfolio = async () => {
    if (isUxReviewOnly()) return;
    if (!displayMarketPrice || isNaN(displayMarketPrice) || displayMarketPrice <= 0 || risk_reward_ratio == null || risk_reward_ratio <= 0) {
      setLogStatus("❌ Cannot log position: trade plan or spot price is unverified.");
      setTimeout(() => setLogStatus(null), 3000);
      return;
    }
    const userSharesStr = window.prompt(`Enter quantity of ${symbol} shares to add:`, "10");
    if (!userSharesStr) return;
    const parsedShares = parseFloat(userSharesStr);
    if (isNaN(parsedShares) || parsedShares <= 0) {
      setLogStatus("❌ Invalid share quantity. Must be greater than 0.");
      setTimeout(() => setLogStatus(null), 3000);
      return;
    }
    const res = await addPortfolioPosition({
      symbol,
      name: symbol,
      shares: parsedShares,
      entryPrice: displayMarketPrice,
      currentPrice: displayMarketPrice,
      targetPrice: take_profit_1,
      stopLossPrice: stop_loss,
    });
    setLogStatus(res.success ? res.message : `❌ ${res.message}`);
    setTimeout(() => setLogStatus(null), 3500);
  };

  const canonicalActionable = validateCanonicalActionable(isActionable);
  const isTriggerConfirmed = (executionPlan as any).is_trigger_confirmed !== undefined
    ? Boolean((executionPlan as any).is_trigger_confirmed)
    : (executionPlan.execution_status === "READY_TO_BUY" || executionPlan.execution_status === "BREAKOUT_VOLUME_CONFIRMED")
      ? true
      : (executionPlan.execution_status === "IN_BUY_ZONE_AWAITING_TRIGGER" || executionPlan.execution_status === "ABOVE_CORRIDOR_AWAITING_PULLBACK")
      ? false
      : (isActionable !== undefined && isActionable !== null ? canonicalActionable : false);

  const readinessResult = resolveDecisionReadiness({
    currentPrice: evalPrice,
    optimalEntryMin: optimal_entry_min,
    optimalEntryMax: optimal_entry_max,
    stagePhase: stage_phase,
    setupPattern: setup_pattern,
    candleCount: (executionPlan as any)?.candle_count ?? 100,
    isConfirmed: isTriggerConfirmed,
    riskRewardRatio: risk_reward_ratio,
    stopLoss: stop_loss,
    takeProfit1: take_profit_1,
    vix: resolvedVix,
    isActionable: canonicalActionable,
    freshnessStatus: resolvedLiveFreshness === "STALE" ? "STALE_HISTORICAL" : resolvedLiveFreshness,
    historicalPointInTimeCertified: (executionPlan as any)?.historicalPointInTimeCertified ?? (executionPlan as any)?.historical_pit_certified ?? null,
  });

  const presentation = resolvePresentationState({
    decisionState,
    decisionStateLabel,
    executionStatus: executionPlan.execution_status,
    isActionable: canonicalActionable,
    readinessResult,
  });

  // Tactical Execution Guidance (Slice 1: Truthful Corridor Text & Suppressed Contradictory Action Instructions)
  const zoneTacticalHint = resolveTacticalExecutionHint({
    evalPrice,
    entryMin,
    entryMax,
    isStage4,
    corridorLoc,
    inZone,
    zonePositionPct,
    riskRewardRatio: risk_reward_ratio,
    isActionable: canonicalActionable,
    isTriggerConfirmed,
    readinessResult,
  });

  return (
    <div
      data-testid="conditional-trade-plan"
      className={`bg-[var(--surface-1)] border rounded-xl p-2.5 sm:p-5 shadow-xl space-y-2.5 sm:space-y-4 font-sans text-[var(--text-1)] transition-colors min-w-0 overflow-hidden ${
        isDayTrader ? "border-[var(--signal-warn)]/40" : "border-[var(--border-subtle)]"
      }`}
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 sm:gap-3 border-b border-[var(--border-subtle)] pb-1.5 sm:pb-3">
        <div>
          <div className="flex items-center space-x-2">
            <span
              className={`w-2.5 h-2.5 rounded-full ${
                canonicalActionable
                  ? "bg-emerald-400 animate-pulse"
                  : "bg-amber-400"
              }`}
            ></span>
            <h3 className="text-sm sm:text-base font-bold text-[var(--text-1)] tracking-tight flex items-center gap-2">
              <span>{isPlain ? `${symbol} Conditional Trade Plan` : `${symbol} Conditional Execution Ladder`}</span>
            </h3>
          </div>
          <p className="text-xs text-[var(--text-2)] mt-0.5 font-normal hidden sm:block">
            {isPlain
              ? "Calculated price ranges for conditional accumulation, profit milestones, and loss protection."
              : isDayTrader
              ? "Trend Momentum Pullback & Volatility-Protected Stop Ladder"
              : setup_pattern?.includes("Stage 4")
              ? "Stage 4 Correction & Volatility-Constrained Risk Boundaries"
              : "Institutional Accumulation Breakout & Precision Entry Ladder"}
          </p>
          <div className="flex flex-wrap items-center gap-2 mt-1.5 sm:mt-2">
            <span
              data-testid="current-action"
              className={`px-2.5 py-1 rounded-md text-xs font-mono font-bold border ${
                canonicalActionable
                  ? (preflightCleared === true && canSizeTrade !== false)
                    ? "bg-emerald-950/80 text-emerald-300 border-emerald-700/80"
                    : "bg-amber-950/80 text-amber-300 border-amber-700/80"
                  : "bg-amber-950/80 text-amber-300 border-amber-700/80"
              }`}
            >
              {canonicalActionable
                ? (preflightCleared === true && canSizeTrade !== false)
                  ? "CURRENT ACTION: Execute Setup"
                  : "CURRENT ACTION: Setup Actionable — Await Execution Clearance"
                : "CURRENT ACTION: Wait"}
            </span>
            {canonicalActionable && (preflightCleared !== true || canSizeTrade === false) && (
              <span
                data-testid="preflight-blocker-pill"
                className="px-2.5 py-1 rounded-md text-xs font-mono font-bold bg-amber-950/80 text-amber-300 border border-amber-600/80 inline-flex items-center gap-1"
                title="Execution clearance is blocked by mandatory Pre-Flight check failure"
              >
                <span>⚠️ Pre-Flight:</span>
                <span className="text-white">{activeBlocker || (canSizeTrade === false ? "CANONICAL SIZING PROHIBITED" : "NOT CLEARED")}</span>
              </span>
            )}
            <span
              data-testid="plan-status"
              className="px-2.5 py-1 rounded-md text-xs font-mono bg-[var(--surface-2)] text-[var(--text-2)] border border-[var(--border-subtle)]"
            >
              Status: {decisionStateLabel || decisionState || (canonicalActionable ? ((preflightCleared === true && canSizeTrade !== false) ? "CONFIRMED_TRIGGER" : "ACTIONABLE_BLOCKED") : "WAIT_FOR_TRIGGER")}
            </span>
          </div>
          <div className="hidden sm:flex flex-wrap items-center gap-2 mt-1.5 text-[11px] font-medium text-slate-400">
            <span className="px-2 py-0.5 rounded bg-cyan-950/80 text-cyan-400 border border-cyan-800/80 inline-flex items-center gap-1 font-mono text-[10px]">
              <span>📡</span> {isPlain ? "Volatility Math Guard" : "Minervini VCP + 14-ATR"}
            </span>
            {hasSmartMoneyConfluence && (
              <span className="px-2 py-0.5 rounded bg-emerald-950/80 text-emerald-300 border border-emerald-700/80 inline-flex items-center gap-1 font-mono text-[10px]" title="Smart Money Confluence: Institutional call sweeps or congressional purchases detected on this asset.">
                <span>🏛️</span> {isPlain ? "Big Player Buying (+15% Buffer)" : "Smart Money Inflow (+15% Buffer)"}
              </span>
            )}
            {isAdverseMacro && (
              <span className="px-2 py-0.5 rounded bg-amber-950/80 text-amber-300 border border-amber-700/80 inline-flex items-center gap-1 font-mono text-[10px]" title="Elevated macro market volatility (VIX > 20). Defensive sizing active.">
                <span>⚠️</span> {isPlain ? "High Market Swings (Defensive)" : "Macro Buffer Active"}
              </span>
            )}
            {executionPlan.liquidity_defense && (
              <span
                className={`px-2 py-0.5 rounded border inline-flex items-center gap-1 font-mono text-[10px] ${
                  executionPlan.liquidity_defense.badge_color === "rose"
                    ? "bg-rose-950/80 text-rose-300 border-rose-700/80"
                    : executionPlan.liquidity_defense.badge_color === "amber"
                    ? "bg-amber-950/80 text-amber-300 border-amber-700/80"
                    : executionPlan.liquidity_defense.badge_color === "slate"
                    ? "bg-slate-900/80 text-slate-400 border-slate-700/80"
                    : "bg-emerald-950/80 text-emerald-300 border-emerald-700/80"
                }`}
                title={executionPlan.liquidity_defense.pro_summary}
              >
                <span>{executionPlan.liquidity_defense.badge_color === "rose" ? "🛑" : executionPlan.liquidity_defense.badge_color === "amber" ? "⚡" : executionPlan.liquidity_defense.badge_color === "slate" ? "⚪" : "💧"}</span>
                {isPlain ? executionPlan.liquidity_defense.plain_label : executionPlan.liquidity_defense.pro_label}
              </span>
            )}
            {/* Corporate Event / Catalyst Status Badge */}
            {(() => {
              const isElapsedEvent = resolvedDaysToEarnings !== null && resolvedDaysToEarnings < 0;
              const isImminentEvent = resolvedDaysToEarnings !== null && resolvedDaysToEarnings >= 0 && resolvedDaysToEarnings <= 1.0;
              const isUpcomingEvent = resolvedDaysToEarnings !== null && resolvedDaysToEarnings > 1.0;

              if (resolvedCorporateEvent && resolvedCorporateEvent.coverage_status !== "DATA_UNAVAILABLE") {
                return (
                  <span
                    className={`px-2 py-0.5 rounded border inline-flex items-center gap-1 font-mono text-[10px] ${
                      isImminentEvent || resolvedCatalystState === "WARN"
                        ? "bg-rose-950/80 text-rose-300 border-rose-700/80"
                        : isElapsedEvent
                        ? "bg-slate-900/80 text-slate-300 border-slate-700/80"
                        : "bg-emerald-950/80 text-emerald-300 border-emerald-700/80"
                    }`}
                    title={`Source: ${resolvedCorporateEvent.source_name || "Corporate IR"} | Confirmation: ${resolvedCorporateEvent.confirmation_status || "UNVERIFIED"} | Freshness: ${resolvedCorporateEvent.freshness_status || "LIVE"}`}
                  >
                    <span>📅</span>
                    <span>
                      {isPlain
                        ? (isImminentEvent
                            ? `Earnings Imminent (<=${Math.max(1, Math.round(resolvedDaysToEarnings * 24))}h)`
                            : isElapsedEvent
                            ? `Prior Earnings: ${resolvedCorporateEvent.event_date_et || "Elapsed"} (Elapsed)`
                            : `Earnings ${resolvedCorporateEvent.event_date_et || "Scheduled"}`)
                        : (isElapsedEvent
                            ? `Prior Catalyst: ${resolvedCorporateEvent.event_date_et || "Earnings"} (Elapsed · Runway Uncertified)`
                            : `Catalyst: ${resolvedCorporateEvent.event_date_et || "Earnings"}${
                                resolvedCorporateEvent.results_release_time_et
                                  ? ` (${resolvedCorporateEvent.results_release_time_et} ET Release)`
                                  : resolvedCorporateEvent.conference_call_time_et
                                  ? ` (${resolvedCorporateEvent.conference_call_time_et} ET Call)`
                                  : resolvedCorporateEvent.event_date_et
                                  ? " (Time Unverified)"
                                  : ""
                              }`)}
                    </span>
                    <span className="text-[9px] opacity-75 font-sans">
                      ({resolvedCorporateEvent.confirmation_status === "CONFIRMED" ? "IR Confirmed" : "Estimate"})
                    </span>
                  </span>
                );
              }

              return (
                <span
                  className="px-2 py-0.5 rounded bg-slate-900/80 text-slate-400 border border-slate-700/80 inline-flex items-center gap-1 font-mono text-[10px]"
                  title="Corporate event schedule telemetry unavailable from primary exchange source. Pre-Flight event runway uncertified."
                >
                  <span>📅</span>
                  <span>{isPlain ? "Event Runway: Unverified" : "Catalyst: Coverage Unavailable"}</span>
                </span>
              );
            })()}
            <span className="hidden sm:inline text-slate-500">•</span>
            <span className="text-slate-400 text-[11px]">{isPlain ? "Automatic risk boundaries" : "Volatility-anchored risk limits"}</span>
          </div>
        </div>

        {/* Reward-to-Risk Pill */}
        {(() => {
          const effectiveCurrentPrice = typeof currentPrice === "number" && !isNaN(currentPrice) && currentPrice > 0 ? currentPrice : current_price;
          const isSpotBelowFloor = Boolean(
            typeof stop_loss === "number" &&
            typeof effectiveCurrentPrice === "number" &&
            effectiveCurrentPrice <= stop_loss
          );
          return (
            <div className="flex items-center space-x-2">
              <div
                className="bg-[var(--surface-2)] px-3 py-1 rounded-lg border border-[var(--border-subtle)] text-right"
                title={
                  isSpotBelowFloor
                    ? `Planned Reward-to-Risk (${risk_reward_ratio}:1.0) assumes entry at zone floor ($${(optimal_entry_min || stop_loss).toFixed(2)}); trade is currently blocked at spot ($${effectiveCurrentPrice?.toFixed(2)} <= stop loss $${stop_loss.toFixed(2)}).`
                    : isStage4
                    ? "Post-Breakout Pivot Expected Reward-to-Risk Ratio"
                    : "Reward-to-Risk ratio: Potential gain to TP1 relative to maximum risk at Stop Loss"
                }
              >
                <span className="text-[9px] text-[var(--text-muted)] block uppercase font-bold font-mono">
                  {isPlain
                    ? (isSpotBelowFloor ? "Planned R:R (Zone Floor)" : "Profit : Risk")
                    : isSpotBelowFloor
                    ? (isStage4 ? "Planned R:R (Post-Pivot Floor)" : "Planned R:R (Zone Floor)")
                    : isStage4
                    ? "Post-Pivot R:R"
                    : "Reward : Risk"}
                </span>
                <div className="flex items-baseline justify-end gap-1">
                  <span className={`text-sm font-extrabold font-mono tabular-nums ${isSpotBelowFloor ? "text-amber-400" : isStage4 ? "text-amber-400" : "text-emerald-400"}`}>
                    {risk_reward_ratio} : 1.0
                  </span>
                  {isSpotBelowFloor && (
                    <span className="text-[9px] font-mono font-semibold text-amber-400 hidden sm:inline" title="Reference price is at or below invalidation stop loss">
                      (Floor)
                    </span>
                  )}
                </div>
              </div>
            <span
              aria-label={`Active playbook: ${isDayTrader ? "Intraday Scalp Playbook" : "Swing/Growth Playbook"}`}
              title="Trading playbook governed by global Trading Horizon switch"
              className={`text-xs px-2.5 py-1 rounded-md font-semibold border hidden sm:inline-flex ${
                isDayTrader
                  ? "text-amber-400 bg-amber-950/40 border-amber-800/60"
                  : "text-emerald-400 bg-emerald-950/40 border-emerald-800/60"
              }`}
            >
              <span>{isDayTrader ? "⚡ Intraday Playbook" : "🏛️ Swing/Growth Playbook"}</span>
            </span>
          </div>
        );
      })()}
      </div>

      {/* 🛑 Liquidity Defense Alert Banner (Shadow Observation Mode) */}
      {executionPlan.liquidity_defense?.execution_hazard === true && (
        <div className="bg-amber-950/30 border border-amber-800/60 rounded-xl p-3.5 text-xs flex items-start gap-3 shadow-lg">
          <span className="text-xl flex-shrink-0">⚠️</span>
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <span className="font-bold text-amber-300 uppercase tracking-wider text-[11px]">
                {isPlain ? "Estimated Execution Risk" : "Execution Risk: Low Historical Dollar Volume"}
              </span>
              <span className="px-1.5 py-0.5 bg-amber-900/60 text-amber-200 text-[9px] font-mono rounded">
                ADV 20D: {executionPlan.liquidity_defense.adv_20d_usd != null ? `$${executionPlan.liquidity_defense.adv_20d_usd.toLocaleString()}` : "Unavailable"}
                {executionPlan.liquidity_defense.liquidity_trend != null && (
                  <span className="ml-1.5 text-amber-300">
                    • 5D Trend: {executionPlan.liquidity_defense.liquidity_trend}x
                  </span>
                )}
              </span>
            </div>
            <p className="text-slate-300 text-[11px] leading-relaxed">
              {isPlain
                ? executionPlan.liquidity_defense.plain_summary
                : executionPlan.liquidity_defense.pro_summary}
            </p>
            <p className="text-amber-400 font-semibold text-[10px]">
              {isPlain
                ? "💡 Advisory: Estimated execution risk based on historical trading liquidity. Market orders may experience greater slippage; consider using a limit order. Model signal remains active."
                : "💡 Shadow Observation: Model decision unconstrained. Low historical dollar volume may induce execution friction on market orders."}
            </p>
          </div>
        </div>
      )}

      {executionPlan.liquidity_defense?.execution_hazard === "UNKNOWN" && (
        <div className="bg-slate-900/60 border border-slate-700/60 rounded-xl p-3.5 text-xs flex items-start gap-3 shadow-lg">
          <span className="text-xl flex-shrink-0">⚪</span>
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <span className="font-bold text-slate-300 uppercase tracking-wider text-[11px]">
                {isPlain ? "Liquidity Telemetry Unavailable" : "Liquidity Telemetry: Insufficient Historical Volume"}
              </span>
              <span className="px-1.5 py-0.5 bg-slate-800 text-slate-400 text-[9px] font-mono rounded">
                ADV: Unavailable
              </span>
            </div>
            <p className="text-slate-400 text-[11px] leading-relaxed">
              {isPlain
                ? executionPlan.liquidity_defense.plain_summary
                : executionPlan.liquidity_defense.pro_summary}
            </p>
            <p className="text-slate-400 font-semibold text-[10px]">
              💡 Shadow Observation: Historical exchange volume data insufficient (&lt; 3 valid sessions). Execution hazard unverified; model decision unconstrained.
            </p>
          </div>
        </div>
      )}

      {/* ⚡ Conditional Trigger & Corridor Distinction (UX-015, UX-021 through UX-025) */}
      {!isActionable && (
        <div data-testid="conditional-confirmation-block" className="bg-[var(--surface-2)] border border-[var(--border-subtle)] rounded-xl p-3.5 text-xs space-y-2 font-sans">
          <div className="flex items-center gap-2 text-cyan-300 font-bold text-xs uppercase tracking-wide">
            <span>⚡</span>
            <span>IF CONFIRMATION OCCURS:</span>
          </div>
          <p className="text-[var(--text-2)] text-xs leading-relaxed">
            <strong>Wait for confirmation.</strong> Corridor membership alone does not grant actionability. Entry, stop, invalidation and targets are shown together in the price ladder below.
          </p>
          <p className="text-xs text-[var(--text-2)]"><span>1. Spatial Location (Price Corridor):</span> <span>{currencySymbol}{Math.min(optimal_entry_min, optimal_entry_max).toFixed(2)} – {currencySymbol}{Math.max(optimal_entry_min, optimal_entry_max).toFixed(2)}</span>. <span>2. Market Event Trigger:</span> <span>Awaiting volume breakout / confirmation candle</span>.</p>
        </div>
      )}

      {/* Interactive Execution Price Ladder */}
      <details data-testid="extended-plan-levels" className="space-y-2 bg-[var(--surface-2)] p-3.5 rounded-xl border border-[var(--border-subtle)]">
        <summary className="min-h-[44px] cursor-pointer font-semibold text-xs focus-visible:outline focus-visible:outline-2">Extended plan levels · entry, stop and targets</summary>
        <div className="text-[10px] text-[var(--text-muted)] uppercase font-bold tracking-wider flex items-center justify-between">
          <span>{isPlain ? "Recommended Price Ladder" : "Mathematical Execution Ladder"}</span>
          <span className="text-[var(--text-2)]">
            {hasLiveSpot ? `Market observation (${resolvedLiveFreshness}): ${currencySymbol}${displayMarketPrice.toFixed(2)}` : `Reference Close: ${currencySymbol}${displayMarketPrice.toFixed(2)}`}
          </span>
        </div>

        {/* Take Profit 2 */}
        <div className="flex items-center justify-between p-2 rounded-lg bg-emerald-950/30 border border-emerald-800/40 text-xs">
          <div className="flex items-center space-x-2">
            <span className="text-emerald-400 font-bold">{isPlain ? "🟢 PROFIT GOAL 2 (Extended Gains)" : "🟢 TARGET 2 (Extended Runner)"}</span>
            <span className="text-[10px] text-slate-400 hidden sm:inline">{isPlain ? "• Strong Resistance Level" : "• Major Resistance / +3.5x ATR"}</span>
          </div>
          <div className="text-right">
            <strong className="text-emerald-400 text-sm font-bold tabular-nums">
              {currencySymbol}{take_profit_2.toFixed(2)}
            </strong>
            <div className="flex flex-col sm:flex-row sm:items-center sm:gap-1.5 justify-end">
              <span className="text-[10px] text-emerald-400 font-mono tabular-nums font-semibold" title="Return relative to setup reference baseline">
                +{take_profit_2_pct}% from Setup Ref
              </span>
              {hasLiveSpot && liveTakeProfit2Pct !== null && (
                <span className="text-[10px] text-emerald-500/80 font-mono tabular-nums" title="Remaining upside return relative to live spot price">
                  (+{liveTakeProfit2Pct}% from Live)
                </span>
              )}
            </div>
          </div>
        </div>

        {/* Take Profit 1 */}
        <div className="flex items-center justify-between p-2 rounded-lg bg-emerald-950/20 border border-emerald-800/30 text-xs">
          <div className="flex items-center space-x-2">
            <span className="text-emerald-400 font-bold">{isPlain ? "🟢 PROFIT GOAL 1 (Sell Half Here)" : "🟢 TARGET 1 (Take Profit / Scale)"}</span>
            <span className="text-[10px] text-slate-400 hidden sm:inline">{isPlain ? "• First Target / Lock In Profits" : "• Prior Swing High / +2.0x ATR"}</span>
          </div>
          <div className="text-right">
            <strong className="text-emerald-400 text-sm font-bold tabular-nums">
              {currencySymbol}{take_profit_1.toFixed(2)}
            </strong>
            <div className="flex flex-col sm:flex-row sm:items-center sm:gap-1.5 justify-end">
              <span className="text-[10px] text-emerald-400 font-mono tabular-nums font-semibold" title="Return relative to setup reference baseline">
                +{take_profit_1_pct}% from Setup Ref
              </span>
              {hasLiveSpot && liveTakeProfit1Pct !== null && (
                <span className="text-[10px] text-emerald-500/80 font-mono tabular-nums" title="Remaining upside return relative to live spot price">
                  (+{liveTakeProfit1Pct}% from Live)
                </span>
              )}
            </div>
          </div>
        </div>

        {/* CURRENT MARKET PRICE BENCHMARK */}
        <div className="flex items-center justify-between p-2.5 rounded-lg bg-[var(--surface-3)] border border-[var(--brand-accent)]/50 text-xs shadow-inner">
          <div className="flex items-center space-x-2">
            <span className="text-cyan-300 font-extrabold flex items-center gap-1">
              <span>{hasLiveSpot ? "⚡ CURRENT MARKET PRICE" : "🏛️ ANALYSIS REFERENCE PRICE"}</span>
            </span>
            <span
              className={`text-[10px] font-mono font-bold px-1.5 py-0.5 rounded border ${
                hasLiveSpot
                  ? (resolvedLiveFreshness === "REALTIME"
                      ? "bg-emerald-950/80 text-emerald-300 border-emerald-800"
                      : "bg-amber-950/80 text-amber-300 border-amber-800")
                  : "bg-[var(--surface-1)] text-[var(--text-2)] border-[var(--border-subtle)]"
              }`}
            >
              {hasLiveSpot
                ? (resolvedLiveFreshness === "REALTIME" ? "● LIVE SPOT" : resolvedLiveFreshness === "DELAYED" ? "DELAYED OBSERVATION" : resolvedLiveFreshness === "STALE" ? "STALE OBSERVATION" : "OBSERVATION FRESHNESS UNVERIFIED")
                : "PRIOR CLOSE (REF)"}
            </span>
          </div>
          <strong className="text-[var(--text-1)] text-base font-bold tabular-nums">
            {currencySymbol}{displayMarketPrice.toFixed(2)}
          </strong>
        </div>

        {/* SETUP REFERENCE BASELINE (Preserves visibility of frozen setup anchor when live spot is shown) */}
        {hasLiveSpot && canonicalAnalysisRef !== null && (
          <div className="flex items-center justify-between p-2 rounded-lg bg-[var(--surface-1)] border border-[var(--border-subtle)] text-xs">
            <div className="flex items-center space-x-2">
              <span className="text-[var(--text-2)] font-semibold">🏛️ Setup Reference</span>
              <span className="text-[10px] text-[var(--text-muted)] hidden sm:inline">• Prior Close (Model Baseline)</span>
            </div>
            <div className="text-right">
              <span className="text-[var(--text-1)] font-mono text-xs font-bold tabular-nums">
                {currencySymbol}{canonicalAnalysisRef.toFixed(2)}
              </span>
              <span className="text-[10px] text-[var(--text-muted)] ml-1.5 font-mono">
                (Prior Close)
              </span>
            </div>
          </div>
        )}

        {/* Optimal Entry / Prospective Base Range */}
        <div className={`flex items-center justify-between p-2 rounded-lg text-xs transition-colors ${
          isStage4
            ? "bg-[var(--surface-1)] border border-amber-800/60"
            : "bg-cyan-950/30 border border-cyan-800/40"
        }`}>
          <div className="flex items-center space-x-2">
            <span className={isStage4 ? "text-amber-400 font-bold" : "text-cyan-400 font-bold"}>
              {isStage4
                ? (isPlain ? "⏳ WATCHLIST ONLY (WAIT FOR BOUNCE)" : "⏳ PROSPECTIVE BASE CORRIDOR (AWAITING PIVOT)")
                : (isPlain ? "🔵 CONDITIONAL ACCUMULATION CORRIDOR" : "🔵 OPTIMAL ENTRY ACCUMULATION ZONE")}
            </span>
            <span className="text-xs text-slate-400 hidden sm:inline">
              {isStage4 ? "• Needs 50-Day Rebound" : (isPlain ? "• Best Price vs Risk Corridor" : "• 20 EMA & Value Area Pullback")}
            </span>
          </div>
          <strong className={`text-sm font-bold font-mono tabular-nums ${isStage4 ? "text-amber-300" : "text-cyan-300"}`}>
            ${Math.min(optimal_entry_min, optimal_entry_max).toFixed(2)} – ${Math.max(optimal_entry_min, optimal_entry_max).toFixed(2)}
          </strong>
        </div>

        {/* Tactical Relative Position Execution Badge */}
        {zoneTacticalHint && (
          <div data-testid="tactical-execution-hint" className={`p-2 rounded-lg border text-xs flex items-start gap-2 ${zoneTacticalHint.color}`}>
            <span className="font-bold shrink-0">{zoneTacticalHint.label}:</span>
            <span className="text-xs leading-relaxed text-slate-200 font-sans">{zoneTacticalHint.advice}</span>
          </div>
        )}

        {/* Tactical Trade Management & Protected Ratchet Rule */}
        <div className="p-2.5 rounded-lg bg-[var(--surface-1)] border border-cyan-900/50 text-xs space-y-1">
          <div className="flex items-center justify-between text-xs font-bold text-cyan-300">
            <span className="flex items-center gap-1.5">
              <span>🎯</span>
              <span>{isPlain ? "Multi-Stage Profit Rule:" : "Tactical Execution & Ratchet Rule:"}</span>
            </span>
            <span className="text-xs text-emerald-400 font-mono">Protected Trailing Runner</span>
          </div>
          <p className="text-xs text-[var(--text-2)] leading-relaxed font-sans">
            {isPlain
              ? `When Profit Goal 1 ($${take_profit_1.toFixed(2)}) is reached, sell 50% to lock gains and move your Stop Loss to ${costBasisDescriptionPlain} for a protected trailing hold to Goal 2 ($${take_profit_2.toFixed(2)}).`
              : `Scale 0.50x tranche at TP1 ($${take_profit_1.toFixed(2)}). Immediately ratchet hard stop to ${costBasisDescriptionQuant} to lock in net positive expectancy and allow remaining runner to compound to TP2 ($${take_profit_2.toFixed(2)}).`}
          </p>
        </div>

        {/* Stop Loss / Invalidation */}
        <div className={`flex items-center justify-between p-2 rounded-lg text-xs ${
          isStopVisible
            ? "bg-rose-950/30 border border-rose-800/40"
            : "bg-[var(--surface-1)] border border-[var(--border-subtle)]"
        }`}>
          <div className="flex items-center space-x-2">
            <span className={isStopVisible ? "text-rose-400 font-bold" : "text-[var(--text-1)] font-bold"}>
              {isStopVisible
                ? (isPlain ? "🛑 SAFETY EXIT (Cut Loss Price)" : "🛑 HARD STOP-LOSS / INVALIDATION")
                : (isPlain ? "🛑 STRUCTURAL INVALIDATION FLOOR" : "🛑 STRUCTURAL INVALIDATION REFERENCE")}
            </span>
            <span className="text-xs text-[var(--text-muted)] hidden sm:inline">
              {isStopVisible
                ? (isPlain ? "• Exit here to protect account" : "• -1.5x ATR Volatility Cut Floor")
                : (isPlain ? "• Base Invalidation Floor (Wait for Pullback)" : "• Base Invalidation Reference (Non-Active)")}
            </span>
          </div>
          <div className="text-right">
            <strong className={`text-sm font-bold font-mono tabular-nums ${isStopVisible ? "text-rose-400" : "text-[var(--text-1)]"}`}>
              ${stop_loss.toFixed(2)}
            </strong>
            <span className={`text-xs ml-1.5 font-mono tabular-nums ${isStopVisible ? "text-rose-500" : "text-[var(--text-muted)]"}`}>
              ({stop_loss_pct}%{isStopVisible ? "" : " from base"})
            </span>
          </div>
        </div>
      </details>

      {/* Quantitative Context Details */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs font-sans">
        <details className="bg-[var(--surface-2)] p-3 rounded-lg border border-[var(--border-subtle)] space-y-1">
          <summary className="min-h-[44px] cursor-pointer text-xs text-cyan-400 uppercase font-bold font-mono focus-visible:outline focus-visible:outline-2">
            {isPlain ? "Chart Pattern & Setup Analysis" : "Setup Pattern & Stage Analysis"}
          </summary>
          <div className="font-bold text-[var(--text-1)]">{setup_pattern}</div>
          <div className="text-[11px] text-[var(--text-2)]">{entry_thesis}</div>
          {isStage4 && (
            <div className="mt-2 pt-1.5 border-t border-[var(--border-subtle)] flex items-center justify-between text-[11px] text-amber-300">
              <span>🎯 Key Breakout Pivot (50-Day SMA):</span>
              <strong className="font-mono text-amber-400 font-bold">${(executionPlan.breakout_pivot || current_price * 1.072).toFixed(2)}</strong>
            </div>
          )}
        </details>

        <div className="bg-[var(--surface-2)] p-3 rounded-lg border border-[var(--border-subtle)] space-y-1">
          <span className="text-[10px] text-rose-400 block uppercase font-bold font-mono">
            {isPlain ? "Why & When To Exit (Rule)" : "Strict Invalidation & Exit Condition"}
          </span>
          <div className="font-bold text-[var(--text-1)]">{stage_phase}</div>
          <div className="text-[11px] text-[var(--text-2)]">{invalidation_condition}</div>
        </div>
      </div>

      {/* 📜 Deep Dive Provenance, Position Sizer, Pre-Flight, Alerts & Portfolio Triggers */}
      <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[var(--border-subtle)]">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => onOpenPreFlight?.()}
            className="px-3 py-1.5 rounded-lg text-xs font-bold transition-all active:scale-[0.96] border bg-emerald-600/20 hover:bg-emerald-500 hover:text-slate-950 border-emerald-500/60 text-emerald-300 flex items-center gap-1.5 shadow min-h-[44px]"
          >
            <ShieldCheck className="w-3.5 h-3.5 shrink-0" />
            <span>Pre-Flight Checklist</span>
          </button>

          <button
            type="button"
            onClick={handleOpenSizer}
            className="px-3 py-1.5 rounded-lg text-xs font-bold transition-all active:scale-[0.96] border bg-cyan-600/20 hover:bg-cyan-500 hover:text-slate-950 border-cyan-500/50 text-cyan-300 flex items-center gap-1.5 shadow min-h-[44px]"
          >
            <Scale className="w-3.5 h-3.5 shrink-0" />
            <span>Size Position</span>
          </button>

          <button
            type="button"
            onClick={() => setIsAlertOpen(true)}
            className="px-3 py-1.5 rounded-lg text-xs font-bold transition-all active:scale-[0.96] border bg-amber-600/20 hover:bg-amber-500 hover:text-slate-950 border-amber-500/50 text-amber-300 flex items-center gap-1.5 shadow min-h-[44px]"
          >
            <Bell className="w-3.5 h-3.5 shrink-0" />
            <span>Set Trigger Alert</span>
          </button>

          <button
            type="button"
            onClick={handleLogToPortfolio}
            disabled={reviewOnly}
            title={reviewOnly ? "Owner review preview: paper recording is locked while financial authority is unresolved" : undefined}
            className="px-3 py-1.5 rounded-lg text-xs font-bold transition-all active:scale-[0.96] border bg-indigo-600/20 hover:bg-indigo-500 hover:text-slate-950 border-indigo-500/50 text-indigo-300 flex items-center gap-1.5 shadow min-h-[44px]"
          >
            <Briefcase className="w-3.5 h-3.5 shrink-0" />
            <span>{logStatus ? logStatus : (isPlain ? "Add to Paper Portfolio" : "Log Plan to Portfolio")}</span>
          </button>
        </div>

        <InsightProvenanceModal
          symbol={symbol}
          executionPlan={executionPlan}
          userRole={userRole}
        />
      </div>

      {/* Position Sizer Modal (Local fallback when not hosted within AdaptiveTerminal) */}
      {!onOpenSizer && isSizerOpen && (
        <PositionSizerModal
          isOpen={isSizerOpen}
          onClose={() => setIsSizerOpen(false)}
          symbol={symbol}
          entryPrice={displayMarketPrice}
          liveSpotPrice={liveSpotPrice}
          liveFreshness={resolvedLiveFreshness}
          analysisReferencePrice={canonicalAnalysisRef}
          stopLoss={stop_loss}
          takeProfit1={take_profit_1}
          riskRewardRatio={risk_reward_ratio}
          isStage4={isStage4}
          adv20d={executionPlan.liquidity_defense?.adv_20d_usd}
          canSizeTrade={canSizeTrade}
          isActionable={canonicalActionable}
          decisionStateLabel={decisionStateLabel}
        />
      )}

      <AlertTriggerModal
        isOpen={isAlertOpen}
        onClose={() => setIsAlertOpen(false)}
        symbol={symbol}
        currentPrice={current_price}
        optimalEntryMin={optimal_entry_min}
        optimalEntryMax={optimal_entry_max}
        stopLoss={stop_loss}
        takeProfit1={take_profit_1}
        isStage4={isStage4}
        breakoutPivot={executionPlan.breakout_pivot || Number((current_price * 1.072).toFixed(2))}
      />
    </div>
  );
}
