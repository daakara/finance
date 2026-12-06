import fs from "fs";
import path from "path";
import React from "react";
import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import CompositeConvictionCard from "../CompositeConvictionCard";
import WhyInspectModal from "../WhyInspectModal";
import { AnalyticsResponse, formatPriceObservationDate } from "../../lib/api";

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
});
