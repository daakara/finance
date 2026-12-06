"use client";

import React, { useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useExperienceMode } from "../context/ExperienceModeContext";
import { generateQuantitativeInsight } from "../lib/insightGenerator";
import { TimeHorizon, OwnershipState, DecisionTrace, FreshnessInfo } from "../types/insight";
import GuidedTerminalView from "./terminal/GuidedTerminalView";
import StandardTerminalView from "./terminal/StandardTerminalView";
import AdvancedTerminalView from "./terminal/AdvancedTerminalView";
import WhyInspectModal from "./WhyInspectModal";
import PositionSizerModal from "./PositionSizerModal";
import EvidenceDomainStatusCard from "./terminal/EvidenceDomainStatusCard";
import { resolveNineEvidenceDomains } from "../lib/evidenceDomains";

import { CandleData, ConfluenceData, OptimalExecutionPlan } from "../lib/api";
import { resolveOverallEvidenceBadge } from "../lib/dataProvenance";

interface AdaptiveTerminalProps {
  symbol: string;
  companyName?: string;
  exchange?: string;
  marketSession?: string;
  currentPrice: number;
  changePct: number;
  setupScore?: number;
  confluence?: ConfluenceData;
  isStage4?: boolean;
  candles?: CandleData[];
  dataSource?: "live" | "historical" | "fallback" | "unavailable";
  decisionTrace?: DecisionTrace;
  optimalExecution?: OptimalExecutionPlan;
  freshness?: FreshnessInfo;
  userRole?: "DAY_TRADER" | "LONG_TERM";
  liveSpotPrice?: number | null;
  liveFreshness?: string;
  analysisReferencePrice?: number | null;
  chartSlot?: React.ReactNode;
  planSlot?: React.ReactNode;
  preflightSlot?: React.ReactNode;
  evidenceSlot?: React.ReactNode;
  isDemo?: boolean;
  preflightCleared?: boolean;
  activeBlocker?: string | null;
  preflightChecksPassed?: number;
  macroData?: any;
  smartMoney?: any;
  assetClass?: string;
  securityType?: string;
  stopDistanceDenominator?: string | null;
}

export default function AdaptiveTerminal({
  symbol,
  companyName = "Asset Intelligence",
  exchange,
  marketSession,
  currentPrice,
  changePct,
  setupScore,
  confluence,
  isStage4,
  candles,
  dataSource,
  decisionTrace,
  optimalExecution,
  freshness,
  userRole = "LONG_TERM",
  liveSpotPrice,
  liveFreshness,
  analysisReferencePrice,
  chartSlot,
  planSlot,
  preflightSlot,
  evidenceSlot,
  isDemo = false,
  preflightCleared,
  activeBlocker,
  preflightChecksPassed,
  macroData,
  smartMoney,
  assetClass,
  securityType,
  stopDistanceDenominator,
}: AdaptiveTerminalProps) {
  const searchParams = useSearchParams();
  const fromGoal = searchParams.get("fromGoal");
  const fromCount = searchParams.get("fromCount");
  const urlOwnership = searchParams.get("ownership")?.toUpperCase();

  const { experienceMode } = useExperienceMode();
  const [isWhyOpen, setIsWhyOpen] = useState(false);
  const [isSizerOpen, setIsSizerOpen] = useState(false);
  const effectiveHorizon: TimeHorizon = userRole === "DAY_TRADER" ? "INTRADAY" : "SWING";

  const initialOwnership: OwnershipState =
    urlOwnership === "OWNED" || urlOwnership === "NOT_OWNED"
      ? (urlOwnership as OwnershipState)
      : "UNKNOWN";

  const [ownership, setOwnershipState] = useState<OwnershipState>(initialOwnership);

  // Sync / reset ownership when symbol or URL parameter updates
  React.useEffect(() => {
    const freshOwnership: OwnershipState =
      urlOwnership === "OWNED" || urlOwnership === "NOT_OWNED"
        ? (urlOwnership as OwnershipState)
        : "UNKNOWN";
    setOwnershipState(freshOwnership);
  }, [symbol, urlOwnership]);

  const handleSetOwnership = (newOwnership: OwnershipState) => {
    setOwnershipState(newOwnership);
    if (typeof window !== "undefined") {
      const url = new URL(window.location.href);
      if (newOwnership === "UNKNOWN") {
        url.searchParams.delete("ownership");
      } else {
        url.searchParams.set("ownership", newOwnership);
      }
      window.history.replaceState({}, "", url.toString());
    }
  };

  const insight = generateQuantitativeInsight(
    symbol,
    companyName,
    currentPrice,
    changePct,
    setupScore,
    isStage4 !== undefined ? (isStage4 ? 4 : 2) : undefined,
    effectiveHorizon,
    ownership,
    "USER_DECLARED",
    candles,
    dataSource,
    confluence,
    decisionTrace,
    optimalExecution,
    freshness
      ? {
          ...freshness,
          status: (freshness.stalenessDays && freshness.stalenessDays > 4) ? "STALE_HISTORICAL" : freshness.status,
        }
      : undefined,
    exchange,
    marketSession,
    stopDistanceDenominator
  );

  if (freshness) {
    insight.freshness = {
      ...freshness,
      status: (freshness.stalenessDays && freshness.stalenessDays > 4) ? "STALE_HISTORICAL" : freshness.status,
    };
  }

  if (exchange) {
    (insight as any).exchange = exchange;
    (insight.advanced as any).exchange = exchange;
  }

  if (marketSession) {
    (insight as any).marketSession = marketSession;
    (insight.advanced as any).marketSession = marketSession;
  }

  const isEtf =
    assetClass?.toUpperCase() === "ETF" ||
    securityType?.toUpperCase() === "ETF" ||
    ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "VTI", "VOO"].includes(symbol.toUpperCase());

  const isCrypto =
    symbol.toUpperCase().includes("-USD") ||
    ["BTC", "ETH", "SOL", "DOGE"].includes(symbol.toUpperCase()) ||
    assetClass?.toUpperCase() === "CRYPTO" ||
    securityType?.toUpperCase() === "CRYPTO";

  const evidenceBadge = resolveOverallEvidenceBadge({
    hasLiveFeed: dataSource === "live",
    candleCount: candles?.length || 0,
    hasSecFilings: Boolean(
      isEtf ||
      isCrypto ||
      confluence?.pillars?.some(
        (p) =>
          (p.pillar === "FUNDAMENTAL_SOLVENCY" ||
            p.pillar.toLowerCase().includes("fund") ||
            p.pillar.toLowerCase().includes("health")) &&
          (p.status === "positive" || p.score > 0)
      )
    ),
    isCataloged: Boolean(confluence),
    price: currentPrice,
  });

  const nineDomains = resolveNineEvidenceDomains({
    symbol,
    assetClass,
    securityType,
    candles,
    confluence,
    optimalExecution,
    smartMoney,
    macroData,
    preflightCleared,
    activeBlocker,
    preflightChecksPassed,
    freshness,
    dataSource,
    decisionTrace,
    isStage4,
    currentPrice,
  });

  return (
    <div className="w-full space-y-3 font-sans">
      {/* 🧭 Dead-End Recovery Breadcrumb (if navigated from Screener) */}
      {fromGoal && (
        <div className="flex items-center justify-between bg-[var(--surface-2)] border border-cyan-800/50 px-3.5 py-2 rounded-xl text-xs font-mono">
          <Link
            href={`/radar/?goal=${encodeURIComponent(fromGoal)}`}
            className="text-cyan-300 hover:text-white font-bold flex items-center gap-1.5 transition-colors"
          >
            <span>←</span>
            <span>Back to &ldquo;{fromGoal.replace(/_/g, " ").toUpperCase()}&rdquo; Candidates {fromCount ? `(${fromCount} saved)` : ""}</span>
          </Link>
          <span className="text-xs text-[var(--text-2)] hidden sm:inline">Context & Filters Preserved</span>
        </div>
      )}

      {/* 🛡️ Consolidated Evidence Domain Status & Provenance (9 Domains) & 3 Presentation Lenses */}
      {(() => {
        const resolvedEvidenceSlot = React.isValidElement(evidenceSlot)
          ? React.cloneElement(evidenceSlot as React.ReactElement<any>, {
              onOpenWhy: () => setIsWhyOpen(true),
            })
          : evidenceSlot;

        return (
          <div className="flex flex-col space-y-4">
            {/* Mobile: Order 2 (subordinated below primary Bottom Line & Chart) | Desktop: Order 1 (context above) */}
            <div className="order-2 lg:order-1">
              <EvidenceDomainStatusCard
                symbol={symbol}
                domains={nineDomains}
                evidenceBadge={evidenceBadge}
                eligibilityNotice={
                  insight.terminalState.overallEligibility !== "ELIGIBLE"
                    ? {
                        overallEligibility: insight.terminalState.overallEligibility,
                        headlineExplanation: insight.terminalState.headlineExplanation,
                      }
                    : undefined
                }
              />
            </div>

            {/* 3 Presentation Lenses — Unblocked Initial Assessment (Order 1 on mobile) */}
            <div className="order-1 lg:order-2">
              {experienceMode === "GUIDED" && (
                <GuidedTerminalView
                  insight={insight}
                  onOpenSizer={() => setIsSizerOpen(true)}
                  onOpenWhy={() => setIsWhyOpen(true)}
                  chartSlot={chartSlot}
                  planSlot={planSlot}
                  preflightSlot={preflightSlot}
                  evidenceSlot={resolvedEvidenceSlot}
                  isDemo={isDemo}
                  isCleared={preflightCleared}
                  activeBlocker={activeBlocker}
                  passedCount={preflightChecksPassed}
                />
              )}

              {experienceMode === "STANDARD" && (
                <StandardTerminalView
                  insight={insight}
                  onOpenSizer={() => setIsSizerOpen(true)}
                  onOpenWhy={() => setIsWhyOpen(true)}
                  chartSlot={chartSlot}
                  planSlot={planSlot}
                  preflightSlot={preflightSlot}
                  evidenceSlot={resolvedEvidenceSlot}
                  isDemo={isDemo}
                  isCleared={preflightCleared}
                  activeBlocker={activeBlocker}
                  passedCount={preflightChecksPassed}
                />
              )}

              {experienceMode === "QUANT" && (
                <AdvancedTerminalView
                  insight={insight}
                  onOpenSizer={() => setIsSizerOpen(true)}
                  onOpenWhy={() => setIsWhyOpen(true)}
                  chartSlot={chartSlot}
                  planSlot={planSlot}
                  preflightSlot={preflightSlot}
                  evidenceSlot={resolvedEvidenceSlot}
                  isDemo={isDemo}
                  isCleared={preflightCleared}
                  activeBlocker={activeBlocker}
                  passedCount={preflightChecksPassed}
                />
              )}
            </div>
          </div>
        );
      })()}

      {/* 💼 Contextual Portfolio Refinement (Non-blocking Progressive Disclosure) */}
      <div className="bg-[var(--surface-1)] border border-[var(--border-subtle)] rounded-xl p-2.5 text-xs text-[var(--text-2)]">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="text-[var(--text-2)] font-medium">Portfolio Relationship:</span>
            <span className="font-mono font-semibold text-cyan-300">
              {ownership === "OWNED" ? "💼 Currently Owned" : ownership === "NOT_OWNED" ? "🔍 Researching / Considering" : "Unspecified"}
            </span>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => handleSetOwnership("NOT_OWNED")}
              className={`min-h-[44px] sm:min-h-[32px] px-2.5 py-1 rounded-lg font-mono text-xs font-semibold transition-colors cursor-pointer flex items-center justify-center ${
                ownership === "NOT_OWNED"
                  ? "bg-cyan-950 text-cyan-300 border border-cyan-700"
                  : "bg-[var(--surface-2)] hover:bg-[var(--surface-2)] text-[var(--text-2)] border border-[var(--border-subtle)]"
              }`}
            >
              Considering
            </button>
            <button
              type="button"
              onClick={() => handleSetOwnership("OWNED")}
              className={`min-h-[44px] sm:min-h-[32px] px-2.5 py-1 rounded-lg font-mono text-xs font-semibold transition-colors cursor-pointer flex items-center justify-center ${
                ownership === "OWNED"
                  ? "bg-emerald-950 text-emerald-300 border border-emerald-700"
                  : "bg-[var(--surface-2)] hover:bg-[var(--surface-2)] text-[var(--text-2)] border border-[var(--border-subtle)]"
              }`}
            >
              I Own It
            </button>
            {ownership !== "UNKNOWN" && (
              <button
                type="button"
                onClick={() => handleSetOwnership("UNKNOWN")}
                className="min-h-[44px] sm:min-h-[32px] px-2 py-1 text-[var(--text-muted)] hover:text-slate-300 text-xs cursor-pointer flex items-center justify-center"
                title="Reset relationship"
              >
                Reset
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Why Score Attribution Modal with Full Provenance */}
      <WhyInspectModal
        isOpen={isWhyOpen}
        onClose={() => setIsWhyOpen(false)}
        symbol={symbol}
        setupScore={confluence?.confluenceScore !== undefined ? Math.round(confluence.confluenceScore) : insight.setupScore}
        terminalState={insight.terminalState}
        items={insight.scoreAttribution.items}
        catalystToIncreaseScore={insight.scoreAttribution.catalystToIncreaseScore}
        whatWouldChangeAssessment={insight.whatWouldChangeAssessment}
        confluence={confluence}
      />

      {/* Institutional Position Sizer Modal */}
      <PositionSizerModal
        isOpen={isSizerOpen}
        onClose={() => setIsSizerOpen(false)}
        symbol={symbol}
        entryPrice={currentPrice}
        liveSpotPrice={liveSpotPrice}
        liveFreshness={liveFreshness}
        analysisReferencePrice={analysisReferencePrice}
        stopLoss={insight.standard.keyLevels.stopLoss}
        takeProfit1={insight.standard.keyLevels.target1}
        riskRewardRatio={insight.standard.keyLevels.profitRiskRatio}
        isStage4={isStage4 || (insight.advanced.vcpStage === undefined && insight.verdict !== "ACTIONABLE_BUY_ZONE")}
        canSizeTrade={insight.terminalState?.canSizeTrade ?? false}
        isActionable={insight.terminalState?.isActionable ?? false}
        decisionStateLabel={insight.terminalState?.uiStateLabel ?? insight.decisionTrace?.stateLabel}
      />
    </div>
  );
}
