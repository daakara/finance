import React from "react";
import { render, screen } from "@testing-library/react";
import { describe, it, expect, vi } from "vitest";
import StandardTerminalView from "../terminal/StandardTerminalView";
import { QuantitativeInsight } from "../../types/insight";

vi.mock("next/link", () => ({
  default: ({ children, href }: { children: React.ReactNode; href: string }) => (
    <a href={href}>{children}</a>
  ),
}));

describe("StandardTerminalView 4-pillar verdict strip", () => {
  it("renders all 4 pillar statuses directly inside the verdict banner", () => {
    const insight = {
      symbol: "NVDA",
      userRole: "LONG_TERM",
      verdictLabel: "Evidence Incomplete — Corporate Operating Company",
      setupScore: 29,
      terminalState: {
        decisionState: "WAITING",
        actionabilityLabel: "NOT ACTIONABLE",
        headlineExplanation: "Unverified fundamental accounting disclosures.",
        nextCondition: "Recovery above $156.22 required to clear setup.",
        factorAgreement: { displayLabel: "1/4 Positive Signals" },
      },
      standard: {
        bottomLine: "Unverified fundamental accounting disclosures.",
        signalsRatio: "1/4 Positive Signals",
        setupSummary: "Stage 4 Markdown",
        confluenceBreakdown: [
          { dimension: "Chart Structure", score: 30, status: "warning" },
          { dimension: "Company Health", score: 0, status: "unverified" },
          { dimension: "Smart Money Flow", score: 0, status: "unavailable" },
          { dimension: "Market Tailwinds & Stop", score: 85, status: "positive" },
        ],
        keyLevels: {
          currentPrice: 150.57,
          watchZone: "Unavailable",
          stopLoss: 146.07,
          stopLossPct: 3.0,
        },
      },
      guided: { walkthroughSteps: [] },
      quant: {},
      dataQuality: {},
    } as unknown as QuantitativeInsight;

    render(
      <StandardTerminalView
        insight={insight}
        onOpenSizer={() => {}}
        onOpenWhy={() => {}}
        isCleared={false}
        activeBlocker="Evidence Incomplete"
        passedCount={3}
      />
    );

    const strip = screen.getByTestId("verdict-pillar-strip");
    expect(strip).toBeTruthy();
    expect(strip.textContent).toContain("Chart Structure");
    expect(strip.textContent).toContain("30/100");
    expect(strip.textContent).toContain("Company Health");
    expect(strip.textContent).toContain("Unverified");
    expect(strip.textContent).toContain("Smart Money Flow");
    expect(strip.textContent).toContain("Unavailable");
    expect(strip.textContent).toContain("Market Tailwinds & Stop");
    expect(strip.textContent).toContain("85/100");
  });

  it("renders Filings available and Not scored when filingsAvailable is true and scoring is held", () => {
    const insight = {
      symbol: "NVDA",
      userRole: "LONG_TERM",
      verdictLabel: "Evidence Incomplete — Corporate Operating Company",
      setupScore: 29,
      terminalState: {
        decisionState: "WAITING",
        actionabilityLabel: "NOT ACTIONABLE",
        headlineExplanation: "Unverified fundamental accounting disclosures.",
        nextCondition: "Recovery above $156.22 required to clear setup.",
        factorAgreement: { displayLabel: "1/4 Positive Signals" },
      },
      standard: {
        bottomLine: "Unverified fundamental accounting disclosures.",
        signalsRatio: "1/4 Positive Signals",
        setupSummary: "Stage 4 Markdown",
        confluenceBreakdown: [
          { dimension: "Chart Structure", score: 30, status: "warning", pillar: "TECHNICAL_STRUCTURE" },
          { dimension: "Company Health", score: 0, status: "unverified", pillar: "FUNDAMENTAL_SOLVENCY" },
          {
            dimension: "Smart Money Flow",
            score: 0,
            status: "unavailable",
            pillar: "SMART_MONEY_FLOW",
            filingsAvailable: true,
            scoringEligibility: "Not assessed — ingestion-only trial.",
          },
          { dimension: "Market Tailwinds & Stop", score: 85, status: "positive", pillar: "MACRO_SAFETY_FLOOR" },
        ],
        keyLevels: {
          currentPrice: 150.57,
          watchZone: "Unavailable",
          stopLoss: 146.07,
          stopLossPct: 3.0,
        },
      },
      guided: { walkthroughSteps: [] },
      quant: {},
      dataQuality: {},
    } as unknown as QuantitativeInsight;

    render(
      <StandardTerminalView
        insight={insight}
        onOpenSizer={() => {}}
        onOpenWhy={() => {}}
        isCleared={false}
        activeBlocker="Evidence Incomplete"
        passedCount={3}
      />
    );

    const strip = screen.getByTestId("verdict-pillar-strip");
    expect(strip.textContent).toContain("Smart Money Flow");
    expect(strip.textContent).toContain("Filings available");
    expect(strip.textContent).toContain("Not scored");
    expect(strip.textContent).not.toContain("Unavailable");
    expect(strip.textContent).toContain("30/100");
    expect(strip.textContent).toContain("Unverified");
    expect(strip.textContent).toContain("85/100");
  });

  it("renders Smart Money score and point contribution when scored", () => {
    const insight = {
      symbol: "NVDA",
      userRole: "LONG_TERM",
      verdictLabel: "Evidence Incomplete — Corporate Operating Company",
      setupScore: 38,
      terminalState: {
        isActionable: false,
        decisionState: "WAITING",
        actionabilityLabel: "NOT ACTIONABLE",
        headlineExplanation: "Unverified fundamental accounting disclosures.",
        nextCondition: "Recovery above $156.22 required to clear setup.",
        factorAgreement: { displayLabel: "1/4 Positive Signals" },
      },
      standard: {
        bottomLine: "Evidence Incomplete",
        signalsRatio: "1/4",
        confluenceBreakdown: [
          { dimension: "Chart Structure", score: 30, status: "warning", pillar: "TECHNICAL_STRUCTURE" },
          { dimension: "Company Health", score: 0, status: "unverified", pillar: "FUNDAMENTAL_SOLVENCY" },
          {
            dimension: "Smart Money Flow",
            score: 35,
            status: "warning",
            pillar: "SMART_MONEY_FLOW",
            pointContribution: 8.75,
            certifiedFilingsCount: 16,
            cachedFilingsCount: 17,
          },
          { dimension: "Market Tailwinds & Stop", score: 85, status: "positive", pillar: "MACRO_SAFETY_FLOOR" },
        ],
        keyLevels: {
          currentPrice: 150.57,
          watchZone: "Unavailable",
          stopLoss: 146.07,
          stopLossPct: 3.0,
        },
      },
      guided: { walkthroughSteps: [] },
      quant: {},
      dataQuality: {},
    } as unknown as QuantitativeInsight;

    render(
      <StandardTerminalView
        insight={insight}
        onOpenSizer={() => {}}
        onOpenWhy={() => {}}
        isCleared={false}
        activeBlocker="Evidence Incomplete"
        passedCount={2}
      />
    );

    const strip = screen.getByTestId("verdict-pillar-strip");
    expect(strip.textContent).toContain("Smart Money Flow");
    expect(strip.textContent).toContain("35/100 (+8.75 pts)");
  });
});
