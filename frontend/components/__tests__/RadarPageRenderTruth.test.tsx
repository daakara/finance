import React from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    push: vi.fn(),
    replace: vi.fn(),
    prefetch: vi.fn(),
    back: vi.fn(),
  }),
  useSearchParams: () => new URLSearchParams(),
  usePathname: () => "/radar",
}));

vi.mock("../../lib/DataSourceContext", () => ({
  useDataSource: () => ({
    source: "LIVE",
    isLive: true,
    toggleSource: vi.fn(),
  }),
}));

vi.mock("../../lib/matomo", () => ({
  trackRadarAssetClick: vi.fn(),
  trackRadarFilterChange: vi.fn(),
}));

vi.mock("../../hooks/usePortfolioContext", () => ({
  usePortfolioContext: () => ({
    holdings: [],
    isPortfolioVerified: true,
    getOwnershipState: () => "NOT_HELD",
    getHolding: () => undefined,
  }),
}));

vi.mock("../../components/terminal/TerminalShell", () => ({
  default: ({ children }: { children: React.ReactNode }) => (
    <div data-testid="mock-terminal-shell">{children}</div>
  ),
}));

vi.mock("../../components/PageIntro", () => ({
  default: ({ title }: { title: string }) => <h1>{title}</h1>,
}));

vi.mock("../../components/synthesis/SynthesisMobileDock", () => ({
  default: () => <div data-testid="mock-mobile-dock" />,
}));

import RadarPage from "../../app/radar/page";

const originalFetch = globalThis.fetch;

function buildSampleCandidate(symbol: string, overrides: Record<string, any> = {}) {
  return {
    ticker: symbol,
    symbol,
    companyName: `${symbol} Corp`,
    currentPrice: 120.5,
    priceBasis: "DAILY_CLOSE",
    priceDate: "2026-11-23",
    gemScore: 82,
    expertArchetype: "Peter Lynch GARP Compounder",
    categories: ["VALUE_GARP"],
    categoryEvidence: { VALUE_GARP: "CRITERIA_MATCHED" },
    executionStatus: "IN_BUY_ZONE",
    screeningStatus: "SCREENING_ZONE",
    screeningGeometry: "WITHIN_TOLERANCE",
    screeningEligible: true,
    confluenceScore: 76.4,
    confluenceRating: "Constructive Setup",
    stageClassification: "STAGE_2",
    decisionState: "VALID_SETUP",
    isActionable: false,
    canSizeTrade: false,
    allowedActions: ["RESEARCH_PROFILE"],
    ...overrides,
  };
}

function mockRadarFetches({
  snapshotPayload,
  runPayload,
  runStatus = 200,
  analyticsPayloads = {},
}: {
  snapshotPayload: any;
  runPayload: any;
  runStatus?: number;
  analyticsPayloads?: Record<string, any>;
}) {
  globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes("/screener/vcp/snapshot")) {
      return new Response(JSON.stringify(snapshotPayload), {
        status: snapshotPayload?.__httpStatus ?? 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    if (url.includes("/screener/run")) {
      return new Response(JSON.stringify(runPayload), {
        status: runStatus,
        headers: { "Content-Type": "application/json" },
      });
    }
    for (const [sym, payload] of Object.entries(analyticsPayloads)) {
      if (url.includes(`/analytics/${sym}`)) {
        return new Response(JSON.stringify(payload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
    }
    return new Response("{}", { status: 404 });
  }) as any;
}

afterEach(() => {
  globalThis.fetch = originalFetch;
  vi.restoreAllMocks();
});

describe("ARX-S4-RADAR-001 UI Desktop & Mobile State Rendering", () => {
  it("keeps ERROR distinct from PIPELINE_PENDING across tabs, VCP/SM scope banners, and desktop/mobile views", async () => {
    mockRadarFetches({
      snapshotPayload: {
        scanner_id: "MINERVINI_VCP",
        status: "ERROR",
        reason: "STORAGE_ERROR",
        recovery_condition: "Restore VCP SQLite snapshot store connectivity.",
      },
      runPayload: {
        status: "SUCCESS",
        scanState: "COMPLETED",
        datasetState: "CANDIDATES_AVAILABLE",
        totalCandidates: 500,
        gemsFound: 1,
        stage2OpportunityCount: 1,
        marketDataAsOf: "2026-11-23",
        population: {
          referenceUniverseCount: 500,
          activeScreeningCount: 500,
          currentOpportunityCount: 1,
          stage2OpportunityCount: 1,
          delistedRecordCount: 0,
          unverifiedRecordCount: 0,
          marketDataAsOf: "2026-11-23",
          displayedDataAsOf: "2026-11-23",
          displayedDataOldestAsOf: "2026-11-23",
          displayedDataMixedDates: false,
        },
        capabilities: {
          VALUE_GARP: {
            status: "AVAILABLE",
            universeScreening: "AVAILABLE",
            singleAssetAnalysis: "AVAILABLE",
            catalogType: "CURATED_REFERENCE_CATALOG",
            countAuthority: "DYNAMIC_CATALOG",
            catalogAssetCount: 43,
            matchedCount: 1,
          },
          VCP: {
            status: "ERROR",
            universeScreening: "ERROR",
            singleAssetAnalysis: "AVAILABLE",
            matchedCount: null,
            reason: "STORAGE_ERROR",
            recoveryCondition: "Restore VCP SQLite snapshot store connectivity.",
          },
          SMART_MONEY: {
            status: "ERROR",
            universeScreening: "ERROR",
            singleAssetAnalysis: "AVAILABLE",
            matchedCount: null,
            reason: "POSTGRES_ERROR",
            recoveryCondition: "Restore Smart Money Postgres connection.",
          },
        },
        candidates: [buildSampleCandidate("LNTH")],
      },
    });

    render(<RadarPage />);

    const vcpTab = await screen.findByRole("tab", { name: /Minervini VCP/i });
    const smTab = screen.getByRole("tab", { name: /Smart Money/i });
    expect(vcpTab.textContent).toContain("Error");
    expect(vcpTab.textContent).not.toContain("Universe Scanner Pending");
    expect(smTab.textContent).toContain("Error");
    expect(smTab.textContent).not.toContain("Universe Scanner Pending");

    fireEvent.click(vcpTab);
    await waitFor(() => {
      expect(screen.getByText(/Scanner Error \(STORAGE_ERROR\)/i)).toBeDefined();
    });
    expect(screen.getByTestId("radar-desktop-empty-state").textContent).toContain("Scanner Snapshot Error");
    expect(screen.getByTestId("radar-desktop-empty-state").textContent).toContain("STORAGE_ERROR");
    expect(screen.getByTestId("radar-mobile-empty-state").textContent).toContain("Scanner Snapshot Error");
    expect(screen.getByTestId("radar-mobile-empty-state").textContent).toContain("Restore VCP SQLite snapshot store connectivity.");

    fireEvent.click(smTab);
    await waitFor(() => {
      expect(screen.getByTestId("smart-money-scope-banner").textContent).toContain("Scanner Error (POSTGRES_ERROR)");
    });
    expect(screen.getByTestId("smart-money-scope-banner").textContent).not.toContain("Historical 10-Issuer Pilot");
    expect(screen.getByTestId("radar-desktop-empty-state").textContent).toContain("Smart Money — Scanner Snapshot Error");
    expect(screen.getByTestId("radar-mobile-empty-state").textContent).toContain("Smart Money — Scanner Snapshot Error");
  });

  it("renders STALE, ROLLBACK, MISSING capability, and GENUINE_ZERO distinctly with null unavailable vs numeric zero", async () => {
    // 1. Stale VCP + Missing SMART_MONEY capability (omitted -> must fail closed to PIPELINE_PENDING, never 0)
    mockRadarFetches({
      snapshotPayload: {
        scanner_id: "MINERVINI_VCP",
        status: "STALE",
        matched_count: 4,
        data_as_of: "2026-10-15",
        universe: { eligible_universe_count: 250, universe_build_id: "UB-250", membership_hash: "h250" },
        coverage: { coverage_status: "COMPLETE", scanned_successfully_count: 250 },
        freshness: { status: "STALE" },
      },
      runPayload: {
        status: "SUCCESS",
        scanState: "COMPLETED",
        datasetState: "CANDIDATES_AVAILABLE",
        totalCandidates: 250,
        gemsFound: 1,
        stage2OpportunityCount: 1,
        population: {
          referenceUniverseCount: 250,
          activeScreeningCount: 250,
          currentOpportunityCount: 1,
          stage2OpportunityCount: 1,
          delistedRecordCount: 0,
          unverifiedRecordCount: 0,
          marketDataAsOf: "2026-11-23",
          displayedDataAsOf: "2026-11-23",
          displayedDataOldestAsOf: "2026-11-23",
          displayedDataMixedDates: false,
        },
        capabilities: {
          VALUE_GARP: {
            status: "AVAILABLE",
            universeScreening: "AVAILABLE",
            singleAssetAnalysis: "AVAILABLE",
            catalogType: "CURATED_REFERENCE_CATALOG",
            countAuthority: "DYNAMIC_CATALOG",
            matchedCount: 1,
          },
          VCP: {
            status: "AVAILABLE",
            universeScreening: "AVAILABLE",
            singleAssetAnalysis: "AVAILABLE",
            matchedCount: 4,
            freshnessStatus: "STALE",
            populationDenominator: 250,
            universeBuildId: "UB-250",
            publicationDigest: "h250",
            dataAsOf: "2026-10-15",
          },
        },
        candidates: [buildSampleCandidate("AAPL", { categories: ["VALUE_GARP"] })],
      },
    });

    const { unmount } = render(<RadarPage />);
    const vcpTab = await screen.findByRole("tab", { name: /Minervini VCP/i });
    const smTab = screen.getByRole("tab", { name: /Smart Money/i });
    expect(vcpTab.textContent).toContain("Universe Scanner Pending");
    expect(vcpTab.textContent).not.toContain("4");
    expect(smTab.textContent).toContain("Universe Scanner Pending");
    expect(smTab.textContent).not.toContain("0");

    fireEvent.click(vcpTab);
    await waitFor(() => {
      expect(screen.getByTestId("radar-desktop-empty-state").textContent).toContain("Historical Snapshot Stale");
    });
    expect(screen.getByTestId("radar-desktop-empty-state").textContent).toContain("STALE_SNAPSHOT");
    expect(screen.getByTestId("radar-mobile-empty-state").textContent).toContain("Historical Snapshot Stale");

    fireEvent.click(smTab);
    await waitFor(() => {
      expect(screen.getByTestId("smart-money-scope-banner").textContent).toContain("Universe Scanner Pending");
    });
    expect(screen.getByTestId("smart-money-scope-banner").textContent).not.toContain("Historical 10-Issuer Pilot");
    unmount();

    // 2. Rollback VCP + Genuine Zero VCP (separate render checks)
    mockRadarFetches({
      snapshotPayload: {
        scanner_id: "MINERVINI_VCP",
        status: "PIPELINE_PENDING",
        is_rollback: true,
        rollback_reason: "INTEGRITY_FAIL",
        universe: { eligible_universe_count: 500, universe_build_id: "UB-RB", membership_hash: "hrb" },
      },
      runPayload: {
        status: "SUCCESS",
        scanState: "COMPLETED",
        datasetState: "CANDIDATES_AVAILABLE",
        totalCandidates: 500,
        gemsFound: 1,
        stage2OpportunityCount: 1,
        population: {
          referenceUniverseCount: 500,
          activeScreeningCount: 500,
          currentOpportunityCount: 1,
          stage2OpportunityCount: 1,
          delistedRecordCount: 0,
          unverifiedRecordCount: 0,
          displayedDataAsOf: "2026-11-23",
        },
        capabilities: {
          VALUE_GARP: {
            status: "AVAILABLE",
            universeScreening: "AVAILABLE",
            singleAssetAnalysis: "AVAILABLE",
            catalogType: "CURATED_REFERENCE_CATALOG",
            countAuthority: "DYNAMIC_CATALOG",
            matchedCount: 1,
          },
          VCP: {
            status: "AVAILABLE",
            universeScreening: "AVAILABLE",
            singleAssetAnalysis: "AVAILABLE",
            matchedCount: 0,
            isRollback: true,
            rollbackReason: "INTEGRITY_FAIL",
            universeBuildId: "UB-RB",
            populationDenominator: 500,
          },
        },
        candidates: [buildSampleCandidate("NVDA", { categories: ["VALUE_GARP"] })],
      },
    });

    const rbRender = render(<RadarPage />);
    fireEvent.click(await screen.findByRole("tab", { name: /Minervini VCP/i }));
    await waitFor(() => {
      expect(screen.getByTestId("radar-desktop-empty-state").textContent).toContain("Publication Rolled Back");
    });
    expect(screen.getByTestId("radar-desktop-empty-state").textContent).toContain("ROLLED_BACK_PUBLICATION_POINTER");
    expect(screen.getByTestId("radar-mobile-empty-state").textContent).toContain("Publication Rolled Back");
    rbRender.unmount();

    // 3. Genuine zero VCP matches keeps count 0
    mockRadarFetches({
      snapshotPayload: {
        scanner_id: "MINERVINI_VCP",
        status: "AVAILABLE",
        snapshot_id: "vcp-zero-ok",
        matched_count: 0,
        data_as_of: "2026-11-23",
        universe: { eligible_universe_count: 500, universe_build_id: "UB-500", membership_hash: "h500" },
        coverage: { coverage_status: "COMPLETE", scanned_successfully_count: 500, stage_2_opportunity_count: 1 },
        freshness: { status: "LIVE", data_as_of: "2026-11-23" },
        publicationIntegrity: "VERIFIED",
        publicationIntegrityVerified: true,
      },
      runPayload: {
        status: "SUCCESS",
        scanState: "COMPLETED",
        datasetState: "CANDIDATES_AVAILABLE",
        totalCandidates: 500,
        gemsFound: 1,
        stage2OpportunityCount: 1,
        population: {
          referenceUniverseCount: 500,
          activeScreeningCount: 500,
          currentOpportunityCount: 1,
          stage2OpportunityCount: 1,
          delistedRecordCount: 0,
          unverifiedRecordCount: 0,
          displayedDataAsOf: "2026-11-23",
        },
        capabilities: {
          VALUE_GARP: {
            status: "AVAILABLE",
            universeScreening: "AVAILABLE",
            singleAssetAnalysis: "AVAILABLE",
            catalogType: "CURATED_REFERENCE_CATALOG",
            countAuthority: "DYNAMIC_CATALOG",
            matchedCount: 1,
          },
          VCP: {
            status: "AVAILABLE",
            universeScreening: "AVAILABLE",
            singleAssetAnalysis: "AVAILABLE",
            matchedCount: 0,
            freshnessStatus: "LIVE",
            populationDenominator: 500,
            universeBuildId: "UB-500",
            publicationDigest: "h500",
            dataAsOf: "2026-11-23",
            publicationIntegrity: "VERIFIED",
            publicationIntegrityVerified: true,
          },
        },
        candidates: [buildSampleCandidate("ONON", { categories: ["VALUE_GARP"] })],
      },
    });

    render(<RadarPage />);
    const zeroVcpTab = await screen.findByRole("tab", { name: /Minervini VCP/i });
    expect(zeroVcpTab.textContent).toContain("0");
    fireEvent.click(zeroVcpTab);
    await waitFor(() => {
      expect(screen.getByTestId("radar-desktop-empty-state").textContent).toContain("Zero Matching Contraction Setups (500 Evaluated)");
    });
    expect(screen.getByTestId("radar-mobile-empty-state").textContent).toContain("Zero Matching Contraction Setups (500 Evaluated)");
  });

  it("renders tape HTTP 500 error without fabricating 0 VALUE_GARP matches in tab tooltip or scope banner", async () => {
    mockRadarFetches({
      snapshotPayload: {
        scanner_id: "MINERVINI_VCP",
        status: "PIPELINE_PENDING",
        reason: "NO_ACTIVE_SNAPSHOT",
        recovery_condition: "Commit an authoritative verified VCP snapshot.",
      },
      runPayload: { error: "Upstream unavailable" },
      runStatus: 500,
    });

    render(<RadarPage />);
    await waitFor(() => {
      expect(screen.getByText(/Radar Tape Connection Error/i)).toBeDefined();
    });

    const vgTab = screen.getByRole("tab", { name: /Value \/ GARP/i });
    expect(vgTab.getAttribute("title") || "").not.toContain("0 Value / GARP matches");
    expect(vgTab.getAttribute("title") || "").toContain("unavailable");
  });

  it("renders populated SMART_MONEY scope banner with PARTIAL coverage badge and 13-issuer denominator", async () => {
    mockRadarFetches({
      snapshotPayload: {
        scanner_id: "MINERVINI_VCP",
        status: "AVAILABLE",
        matched_count: 1,
        data_as_of: "2026-11-30",
        universe: { eligible_universe_count: 13, universe_build_id: "UB-13", membership_hash: "h13" },
        coverage: { coverage_status: "COMPLETE", scanned_successfully_count: 13 },
        freshness: { status: "LIVE" },
      },
      runPayload: {
        status: "SUCCESS",
        scanState: "COMPLETED",
        datasetState: "CANDIDATES_AVAILABLE",
        totalCandidates: 13,
        gemsFound: 9,
        stage2OpportunityCount: 9,
        population: {
          referenceUniverseCount: 13,
          activeScreeningCount: 13,
          currentOpportunityCount: 9,
          stage2OpportunityCount: 9,
          delistedRecordCount: 0,
          unverifiedRecordCount: 0,
          marketDataAsOf: "2026-11-30",
          displayedDataAsOf: "2026-11-30",
          displayedDataOldestAsOf: "2026-11-30",
          displayedDataMixedDates: false,
        },
        capabilities: {
          VALUE_GARP: {
            status: "AVAILABLE",
            universeScreening: "AVAILABLE",
            singleAssetAnalysis: "AVAILABLE",
            catalogType: "CURATED_REFERENCE_CATALOG",
            countAuthority: "DYNAMIC_CATALOG",
            matchedCount: 1,
          },
          VCP: {
            status: "AVAILABLE",
            universeScreening: "AVAILABLE",
            singleAssetAnalysis: "AVAILABLE",
            matchedCount: 1,
            freshnessStatus: "LIVE",
            populationDenominator: 13,
            universeBuildId: "UB-13",
            publicationDigest: "h13",
            dataAsOf: "2026-11-30",
          },
          SMART_MONEY: {
            status: "AVAILABLE",
            universeScreening: "AVAILABLE",
            singleAssetAnalysis: "AVAILABLE",
            matchedCount: 9,
            displayedStage2IntersectionCount: 1,
            populationDenominator: 13,
            coverageStatus: "PARTIAL",
            partialIssuers: ["BRK-B"],
            pendingIssuers: ["TSLA", "ACLS", "LLY", "VRTX"],
            freshnessStatus: "LIVE",
            snapshotId: "SNAP_SM_PREVIEW_NOV30",
            dataAsOf: "2026-11-30T00:00:00Z",
          },
        },
        candidates: [buildSampleCandidate("BRK-B", { categories: ["SMART_MONEY"], smartMoneyCoverageStatus: "PARTIAL" })],
      },
    });

    render(<RadarPage />);
    const smTab = await screen.findByRole("tab", { name: /Smart Money/i });
    fireEvent.click(smTab);
    await waitFor(() => {
      const banner = screen.getByTestId("smart-money-scope-banner").textContent || "";
      expect(banner).toContain("13 Evaluated Issuers");
      expect(banner).toContain("SNAP_SM_PREVIEW_NOV30");
      expect(banner).toContain("Partial Coverage (PARTIAL)");
      expect(banner).toContain("Partial: BRK-B (PARTIAL)");
      expect(banner).toContain("Pending (excluded): TSLA, ACLS, LLY, VRTX (PIPELINE_PENDING)");
    });
    expect(screen.getByTestId("radar-mobile-card-BRK-B").textContent).toContain("PARTIAL");
  });

  it("retains typed on-demand FOX scan in hero and filtered results across filters without URL ?q wipe", async () => {
    mockRadarFetches({
      snapshotPayload: {
        scanner_id: "MINERVINI_VCP",
        status: "AVAILABLE",
        matched_count: 1,
        data_as_of: "2026-12-04",
      },
      runPayload: {
        status: "SUCCESS",
        scanState: "COMPLETED",
        datasetState: "CANDIDATES_AVAILABLE",
        totalCandidates: 1,
        gemsFound: 1,
        stage2OpportunityCount: 1,
        population: {
          referenceUniverseCount: 1,
          activeScreeningCount: 1,
          currentOpportunityCount: 1,
          stage2OpportunityCount: 1,
          delistedRecordCount: 0,
          unverifiedRecordCount: 0,
          marketDataAsOf: "2026-12-04",
        },
        capabilities: {
          VALUE_GARP: { status: "AVAILABLE", universeScreening: "AVAILABLE", singleAssetAnalysis: "AVAILABLE", matchedCount: 1 },
          VCP: { status: "AVAILABLE", universeScreening: "AVAILABLE", singleAssetAnalysis: "AVAILABLE", matchedCount: 1 },
          SMART_MONEY: { status: "AVAILABLE", universeScreening: "AVAILABLE", singleAssetAnalysis: "AVAILABLE", matchedCount: 0 },
        },
        candidates: [buildSampleCandidate("AAPL", { categories: ["VALUE_GARP", "VCP"] })],
      },
      analyticsPayloads: {
        FOX: {
          symbol: "FOX",
          currentPrice: 61.31,
          priceBasis: "COMPLETED_SESSION_CLOSE",
          marketPriceState: {
            analysisReferencePrice: 61.31,
            analysisReferenceDate: "2026-12-04",
            analysisReferenceSource: "COMPLETED_SESSION",
          },
          candles: Array.from({ length: 20 }, (_, i) => ({
            time: `2026-11-${String(i + 1).padStart(2, "0")}`,
            open: 60,
            high: 62,
            low: 59.5,
            close: 61.31,
            volume: 1000000,
          })),
          optimalExecution: {
            execution_status: "EXTENDED_ABOVE_BUY_ZONE",
            setup_pattern: "Minervini Volatility Contraction Pattern (VCP)",
            vcp_contraction_status: "VCP 3-Stage Compression Confirmed",
            stage_phase: "Stage 2",
            risk_reward_ratio: 2.35,
            entry_thesis: "Stage 2 advancing base.",
          },
          decisionTrace: {
            decisionState: "EVIDENCE_INCOMPLETE",
            stateLabel: "Evidence Incomplete",
          },
          confluence: {
            confluenceScore: 65.0,
            verifiedPillarCount: 3,
            badgeColor: "amber",
            pillars: [
              {
                pillar: "SMART_MONEY_FLOW",
                label: "Corporate Insiders & Flow",
                plainLabel: "Smart Money Flow",
                score: 90.0,
                status: "positive",
                verified: true,
                verificationStatus: "VERIFIED",
                verificationReason: "C-Suite Executive purchased $10.3M USD on open market.",
                evidenceCutoff: "2026-12-05T00:12:38Z",
                certifiedFilingsCount: 26,
                parsedTransactionsCount: 46,
                aggregateInsiderNetFlowUsd: -350609.44,
                scoreDriver: "C-Suite Executive purchased $10.3M USD on open market.",
              },
            ],
          },
        },
      },
    });

    render(<RadarPage />);
    const garpTab = await screen.findByRole("tab", { name: /Value \/ GARP/i });
    fireEvent.click(garpTab);

    const searchInput = screen.getByLabelText("Search candidate, ticker, or catalyst") as HTMLInputElement;
    fireEvent.change(searchInput, { target: { value: "FOX" } });

    const scanButtons = await screen.findAllByRole("button", { name: /Run On-Demand Scan|Scan FOX On-Demand/i });
    fireEvent.click(scanButtons[0]);

    await waitFor(() => {
      expect(searchInput.value).toBe("FOX");
      expect(screen.getByText(/Selected Candidate · FOX/i)).toBeTruthy();
      expect(screen.getAllByText(/SEC Form 4/i).length).toBeGreaterThan(0);
      expect(screen.getAllByText(/cutoff 2026-12-05T00:12:38Z/i).length).toBeGreaterThan(0);
      expect(screen.getByTestId("radar-mobile-card-FOX")).toBeTruthy();
    });
    expect(document.body.textContent).not.toContain("Form 4 filing transactions unverified");
  });
});
