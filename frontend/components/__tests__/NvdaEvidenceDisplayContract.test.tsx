import fs from "fs";
import path from "path";
import React from "react";
import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import CompositeConvictionCard from "../CompositeConvictionCard";
import WhyInspectModal from "../WhyInspectModal";
import OptimalEntryExitCard from "../OptimalEntryExitCard";
import {
  AnalyticsResponse,
  formatPriceObservationDate,
  formatSetupBracketStopDistance,
  formatStopDistanceLabel,
} from "../../lib/api";
import { generateQuantitativeInsight } from "../../lib/insightGenerator";
import { resolveRadarCandidateRationale } from "../../lib/radarPresentation";

vi.mock("../../components/InfoTooltip", () => ({
  default: () => <span data-testid="info-tooltip" />,
}));

vi.mock("../../components/ProvenanceBadge", () => ({
  default: () => <span data-testid="provenance-badge" />,
}));

describe("NVDA evidence display contract", () => {
  const buildNvdaAnalytics = (priceBasis = "COMPLETED_SESSION_CLOSE"): AnalyticsResponse =>
    ({
      symbol: "NVDA",
      period: "1y",
      interval: "1d",
      currentPrice: 150.57,
      priceBasis,
      stopDistanceDenominator: "PLANNED_ENTRY",
      priceChangePct24h: -0.5,
      candles: [],
      confluence: {
        symbol: "NVDA",
        confluenceScore: 61.2,
        verifiedPillarCount: 4,
        confluenceRating: "Selective Confluence",
        badgeColor: "amber",
        pillars: [
          {
            pillar: "TECHNICAL_STRUCTURE",
            label: "Technical Structure",
            plainLabel: "Chart Structure",
            score: 30,
            status: "warning",
            detail: "Stage 4 markdown below key moving averages.",
            plainDetail: "Price trend is currently weak.",
            icon: "📈",
            verified: true,
            verificationStatus: "VERIFIED",
          },
          {
            pillar: "FUNDAMENTAL_SOLVENCY",
            label: "Fundamental Solvency",
            plainLabel: "Company Health",
            score: 95,
            status: "positive",
            detail: "Fortress Solvency: Piotroski Unassessed, Quality Factor 95/100.",
            plainDetail: "Strong verified 10-Q balance sheet quality.",
            icon: "🏢",
            verified: true,
            verificationStatus: "VERIFIED",
          },
          {
            pillar: "SMART_MONEY_FLOW",
            label: "Smart Money Flow",
            plainLabel: "Institutional Flow",
            score: 35,
            status: "warning",
            detail:
              "Insider distribution (-$972.1M insider net flow, 37 Form 4 sales across 16 certified filings / 47 parsed transactions).",
            plainDetail:
              "Heavy insider selling: -$972.1M insider net flow across 37 Form 4 sales (16 certified filings, 47 parsed transactions).",
            icon: "🏛️",
            filingsAvailable: true,
            filingsCount: 17,
            cachedFilingsCount: 17,
            certifiedFilingsCount: 16,
            parsedTransactionsCount: 47,
            insiderNetFlowUsd: -972142094.95,
            pointContribution: 8.75,
            certifiedWatermark: "2026-12-05T23:59:59Z",
            verified: true,
            verificationStatus: "VERIFIED",
          },
          {
            pillar: "MACRO_SAFETY_FLOOR",
            label: "Macro Safety Floor",
            plainLabel: "Macro Tailwinds",
            score: 85,
            status: "positive",
            detail: "FRED 10Y-2Y yield curve positive (+0.22%), credit spreads tight (3.48%).",
            plainDetail: "Macro green light.",
            icon: "🛡️",
            verified: true,
            verificationStatus: "VERIFIED",
          },
        ],
      },
    } as unknown as AnalyticsResponse);

  it("renders API-supplied insider net flow label in CompositeConvictionCard (pro and plain)", () => {
    const { rerender } = render(
      <CompositeConvictionCard
        symbol="NVDA"
        data={buildNvdaAnalytics()}
        userRole="LONG_TERM"
      />
    );

    expect(screen.getByText(/-\$972\.1M insider net flow/i)).toBeTruthy();
    expect(screen.getByText(/16 certified filings/i)).toBeTruthy();

    rerender(
      <CompositeConvictionCard
        symbol="NVDA"
        data={buildNvdaAnalytics()}
        userRole="LONG_TERM"
      />
    );
    expect(screen.getByText(/37 Form 4 sales/i)).toBeTruthy();
  });

  it("renders separate certified vs cached filing counts and insider net flow in WhyInspectModal", () => {
    const data = buildNvdaAnalytics("LIVE_SPOT");
    render(
      <WhyInspectModal
        isOpen={true}
        onClose={() => {}}
        symbol="NVDA"
        confluence={data.confluence}
      />
    );

    const modal = screen.getByTestId("pillar-card-smart_money_flow");
    expect(modal.textContent).toContain("-$972.1M insider net flow");
    expect(modal.textContent).toContain("16 certified in-window filings (17 cached)");
    expect(modal.textContent).toContain("47 parsed transactions");
  });

  it("formats API-supplied priceBasis values cleanly and wires priceBasis/snapshotAsOfDate in pages", () => {
    expect(formatPriceObservationDate("2026-12-05", "DAILY_CLOSE")).toBe("Daily Close · Dec 5, 2026");
    expect(formatPriceObservationDate("2026-12-05", "LIVE_SPOT")).toBe("LIVE_SPOT · Dec 5, 2026");
    expect(formatPriceObservationDate("2026-12-05", "COMPLETED_SESSION_CLOSE")).toBe(
      "COMPLETED_SESSION_CLOSE · Dec 5, 2026"
    );

    const radarPageSrc = fs.readFileSync(path.join(process.cwd(), "app/radar/page.tsx"), "utf8");
    const homePageSrc = fs.readFileSync(path.join(process.cwd(), "app/page.tsx"), "utf8");
    expect(radarPageSrc).toContain("data.priceBasis");
    expect(radarPageSrc).toContain("snapshotAsOfDate");
    expect(homePageSrc).toContain("data?.priceBasis");
  });

  it("uses API stop percentage and denominator without unlabeled recomputation", () => {
    expect(formatStopDistanceLabel(-6.5, "PLANNED_ENTRY")).toBe("-6.5% from planned entry");
    expect(formatStopDistanceLabel(-3.0, "DAILY_CLOSE")).toBe("-3.0% from daily close");
    expect(formatStopDistanceLabel(-6.44, "COMPLETED_SESSION_CLOSE")).toBe("-6.44% from daily close");

    const analyticsWithPlannedEntry = {
      ...buildNvdaAnalytics("COMPLETED_SESSION_CLOSE"),
      priceBasis: "COMPLETED_SESSION_CLOSE",
      stopDistanceDenominator: "PLANNED_ENTRY",
      optimalExecution: {
        current_price: 150.57,
        planned_entry: 156.22,
        optimal_entry_min: 154.0,
        optimal_entry_max: 156.22,
        stop_loss: 146.07,
        stop_loss_pct: -6.5,
        take_profit_1: 175.0,
        take_profit_1_pct: 12.0,
        take_profit_2: 190.0,
        take_profit_2_pct: 21.6,
        risk_reward_ratio: 2.2,
        execution_status: "WAITING_PULLBACK",
        setup_pattern: "Consolidation Setup",
        entry_thesis: "Pullback setup",
        invalidation_condition: "Break below $146.07",
        stage_phase: "Stage 4",
        vcp_contraction_status: "None",
      },
    } as unknown as AnalyticsResponse;

    const insight = generateQuantitativeInsight(
      "NVDA",
      "NVIDIA Corporation",
      150.57,
      -0.5,
      61,
      4,
      "SWING",
      "NOT_OWNED",
      "USER_DECLARED",
      [],
      "historical",
      analyticsWithPlannedEntry.confluence,
      undefined,
      analyticsWithPlannedEntry.optimalExecution,
      undefined,
      "NASDAQ",
      "CLOSED",
      "PLANNED_ENTRY"
    );
    expect(insight.standard.keyLevels.stopLossPct).toBe(-6.5);
    expect(insight.standard.keyLevels.stopDistanceDenominator).toBe("PLANNED_ENTRY");

    render(
      <OptimalEntryExitCard
        symbol="NVDA"
        executionPlan={analyticsWithPlannedEntry.optimalExecution}
        currentPrice={150.57}
        stopDistanceDenominator="PLANNED_ENTRY"
      />
    );
    expect(screen.getByText(/\(-6\.5% from planned entry\)/i)).toBeTruthy();

    // Missing API stop_loss_pct must stay null instead of recomputing from currentPrice
    const noRecomputeInsight = generateQuantitativeInsight(
      "NVDA",
      "NVIDIA Corporation",
      150.57,
      -0.5,
      61,
      4,
      "SWING",
      "NOT_OWNED",
      "USER_DECLARED",
      [],
      "historical",
      analyticsWithPlannedEntry.confluence,
      undefined,
      {
        ...analyticsWithPlannedEntry.optimalExecution!,
        stop_loss_pct: undefined,
      },
      undefined,
      "NASDAQ",
      "CLOSED",
      "PLANNED_ENTRY"
    );
    expect(noRecomputeInsight.standard.keyLevels.stopLossPct).toBeNull();
  });

  it("displays FOX positive purchase driver separately from negative aggregate insider net flow", () => {
    const foxAnalytics = {
      ...buildNvdaAnalytics(),
      symbol: "FOX",
      confluence: {
        symbol: "FOX",
        confluenceScore: 65.0,
        verifiedPillarCount: 3,
        confluenceRating: "Selective Confluence",
        badgeColor: "amber",
        pillars: [
          {
            pillar: "SMART_MONEY_FLOW",
            label: "Corporate Insiders & Flow",
            plainLabel: "Smart Money Flow",
            score: 90,
            status: "positive",
            scoreDriver: "C-Suite Executive purchased $10.3M USD on open market.",
            detail:
              "C-Suite Executive purchased $10.3M USD on open market. Aggregate insider net flow: -$0.4M (1 buys, 2 sales across 26 certified filings / 46 parsed transactions).",
            plainDetail:
              "C-Suite Executive purchased $10.3M USD on open market. Aggregate insider net flow is -$0.4M across 26 certified filings (46 parsed transactions).",
            icon: "🏛️",
            filingsCount: 25,
            cachedFilingsCount: 25,
            certifiedFilingsCount: 26,
            parsedTransactionsCount: 46,
            aggregateInsiderNetFlowUsd: -350609.44,
          },
        ],
      },
    } as unknown as AnalyticsResponse;

    render(<CompositeConvictionCard symbol="FOX" data={foxAnalytics} userRole="LONG_TERM" />);
    expect(screen.getByText(/C-Suite Executive purchased \$10\.3M USD on open market/i)).toBeTruthy();
    expect(screen.getByText(/Aggregate insider net flow is -\$0\.4M/i)).toBeTruthy();
  });

  it("never renders -+0.0% on /setups FOX bracket stop and uses API stop metadata", () => {
    expect(formatSetupBracketStopDistance(-6.44, "PLANNED_ENTRY", 0)).toBe("-6.44% from planned entry");
    expect(formatSetupBracketStopDistance(null, null, 0)).toBe("--");
    expect(formatSetupBracketStopDistance(undefined, undefined, 0)).not.toContain("-+0.0%");

    const setupsPageSrc = fs.readFileSync(
      path.resolve(__dirname, "../../app/setups/page.tsx"),
      "utf-8"
    );
    expect(setupsPageSrc).not.toContain("-{formatPct(");
    expect(setupsPageSrc).toContain("formatSetupBracketStopDistance");
  });

  it("traces FOX on-demand Radar Form 4 rationale to verified SEC Form 4 source and cutoff", () => {
    const foxVerified = resolveRadarCandidateRationale({
      ticker: "FOX",
      sector: "Communication Services",
      vcpStage: "Minervini VCP (Volatility Contraction Pattern)",
      categories: ["VCP", "SMART_MONEY"],
      executionStatus: "IN_BUY_ZONE",
      smartMoneyEvidenceState: "VERIFIED",
      smartMoneyEvidenceSource: "SEC Form 4",
      smartMoneyEvidenceCutoff: "2026-12-05T00:12:38Z",
      smartMoneyCertifiedFilingsCount: 26,
      smartMoneyParsedTransactionsCount: 46,
      smartMoneyScoreDriver: "C-Suite Executive purchased $10.3M USD on open market.",
      smartMoneyAggregateNetFlowUsd: -350609.44,
    });
    expect(foxVerified.summary).toContain("SEC Form 4");
    expect(foxVerified.summary).toContain("$10.3M");
    expect(foxVerified.summary).toContain("-$0.4M aggregate insider net flow");
    expect(foxVerified.summary).toContain("26 certified filings / 46 parsed transactions");
    expect(foxVerified.summary).toContain("cutoff 2026-12-05T00:12:38Z");
    expect(foxVerified.summary).not.toContain("Form 4 filing transactions unverified");

    const unverifiedFallback = resolveRadarCandidateRationale({
      ticker: "FOX",
      categories: ["VCP", "SMART_MONEY"],
      executionStatus: "IN_BUY_ZONE",
      smartMoneyEvidenceState: null,
    });
    expect(unverifiedFallback.summary).toContain("Form 4 filing transactions unverified");

    const radarPageSrc = fs.readFileSync(
      path.resolve(__dirname, "../../app/radar/page.tsx"),
      "utf-8"
    );
    expect(radarPageSrc).toContain('rawPriceBasis === "COMPLETED_SESSION_CLOSE"');
    expect(radarPageSrc).toContain("smartMoneyEvidenceCutoff:");
    expect(radarPageSrc).toContain("smartMoneyAggregateNetFlowUsd:");
  });
});
