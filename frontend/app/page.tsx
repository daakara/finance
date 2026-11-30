"use client";

import { trackAnalysisToSetup } from "../lib/matomo";
import { useDataSource } from "../lib/DataSourceContext";

import { useEffect, useState, useRef, useCallback, useMemo, Suspense } from "react";
import { useSearchParams } from "next/navigation";
import Link from "next/link";
import Navbar from "../components/Navbar";
import WatchlistSidebar from "../components/WatchlistSidebar";
import PriceChart from "../components/PriceChart";
import RiskMetricsCard from "../components/RiskMetricsCard";
import AssetFactorRadar from "../components/AssetFactorRadar";
import TraderArchetypesCard from "../components/TraderArchetypesCard";
import DayTraderPositionSizer from "../components/DayTraderPositionSizer";
import SelfHealingAccuracyCard from "../components/SelfHealingAccuracyCard";
import MarketGraphCard from "../components/MarketGraphCard";
import CatalystForecastCard from "../components/CatalystForecastCard";
import InstitutionalFeeds from "../components/InstitutionalFeeds";
import CompositeConvictionCard from "../components/CompositeConvictionCard";
import { FredMacroData, SecForm4Trade, fetchFredMacroRegime, fetchSecForm4Insiders } from "../lib/institutionalFeeds";
import { buildChartTradeMarkers } from "../lib/tradeMarkers";
import CongressionalTradesCard from "../components/CongressionalTradesCard";
import OptimalEntryExitCard from "../components/OptimalEntryExitCard";
import DataSourceBadge from "../components/DataSourceBadge";
import WeeklyConfluenceSpotlight from "../components/WeeklyConfluenceSpotlight";
import IntentHero from "../components/IntentHero";
import PageIntro from "../components/PageIntro";
import AdaptiveTerminal from "../components/AdaptiveTerminal";
import DiscoveryLandingView from "../components/discovery/DiscoveryLandingView";
import PreFlightReadinessBar from "../components/PreFlightReadinessBar";
import PreFlightChecklistModal from "../components/PreFlightChecklistModal";
import { evaluatePreFlightChecks } from "../lib/preflightEvaluator";
import EtfCostOfOwnershipCard from "../components/EtfCostOfOwnershipCard";
import EtfRiskProfileCard from "../components/EtfRiskProfileCard";
import { fetchAssetAnalytics, AnalyticsResponse, SpotPriceRegistry, AssetNotFoundError, InsufficientHistoryError } from "../lib/api";
import { trackWorkspaceSwitch, trackRoleSwitch, trackSymbolSearch } from "../lib/matomo";
import { resolveAssetAlias } from "../lib/assetRegistry";
import { isETF, resolveCapabilities, type CanonicalInstrumentEnvelope } from "../lib/assetTypeUtils";
import { resolveLimitedHistoryCapabilities, formatLimitedHistoryExplanation } from "../lib/limitedHistoryPresentation";
import { emitEtfIntentAttempt } from "../lib/telemetry/etfIntentClient";
import { MASTER_ASSET_CATALOG } from "../lib/masterCatalog";
import TerminalSsrShell from "../components/TerminalSsrShell";
import SynthesisMobileDock from "../components/synthesis/SynthesisMobileDock";
import { resolveFreshCachedVix, resolveFreshMacroEvidence } from "../lib/preflightEvaluator";
import { validateDecisionContext, resolveDiscoveryHandoff, getAnalysisHubCacheKey } from "../lib/decisionContext";
import {
  isAnalysisCacheEntryFresh,
  formatAnalysisObservationTime,
  resolvePreflightLiveFreshness,
  CachedAnalyticsEntry,
} from "../lib/analysisCache";
import { Target, Landmark, BarChart3, Shield, Search, Activity } from "lucide-react";

type WorkspaceTab = "SMART_MONEY" | "FUNDAMENTALS" | "RISK_CONTAGION";

function TerminalContent() {
  const dataSource = useDataSource();
  const searchParams = useSearchParams();
  const urlSymbol = searchParams.get("symbol") || searchParams.get("ticker");
  const urlTab = searchParams.get("tab")?.toUpperCase();
  const rawContextId = searchParams.get("contextId") || searchParams.get("decisionContextId");

  const [hasExplicitSymbol, setHasExplicitSymbol] = useState<boolean>(Boolean(urlSymbol));
  const [selectedSymbol, setSelectedSymbol] = useState<string>(urlSymbol ? urlSymbol.toUpperCase() : "");

  // Gate 4: Centralized discovery handoff & context validation (Issue #166)
  const activeViewSymbol = selectedSymbol || urlSymbol || "";
  const discoveryHandoff = useMemo(() => {
    return resolveDiscoveryHandoff(rawContextId, activeViewSymbol);
  }, [rawContextId, activeViewSymbol]);

  const [discoveryContextId, setDiscoveryContextId] = useState<string | null>(discoveryHandoff.validation.contextId);
  useEffect(() => {
    setDiscoveryContextId(discoveryHandoff.validation.contextId);
  }, [discoveryHandoff.validation.contextId]);
  const [data, setData] = useState<AnalyticsResponse | null>(null);
  const analysisRequestIdRef = useRef(0);
  const [loading, setLoading] = useState<boolean>(Boolean(urlSymbol));
  const [error, setError] = useState<string | null>(null);
  const [errorInstrument, setErrorInstrument] = useState<CanonicalInstrumentEnvelope | null>(null);
  const [errorCoverage, setErrorCoverage] = useState<{ certified?: boolean | null; status?: string | null } | null>(null);
  const [interval, setInterval] = useState<string>("1y_hist");
  const [userRole, setUserRole] = useState<"DAY_TRADER" | "LONG_TERM">("LONG_TERM");
  const [activeTab, setActiveTab] = useState<WorkspaceTab>(
    (urlTab === "FUNDAMENTALS" || urlTab === "RISK_CONTAGION")
      ? urlTab as WorkspaceTab
      : "SMART_MONEY"
  );
  const [macroData, setMacroData] = useState<FredMacroData | null>(null);
  const [insiderTrades, setInsiderTrades] = useState<SecForm4Trade[]>([]);
  const capabilities = useMemo(() => resolveCapabilities(data, data?.optimalExecution), [data]);
  const tradeMarkers = useMemo(() => buildChartTradeMarkers(data?.smartMoney), [data?.smartMoney]);
  const [lastUpdatedTime, setLastUpdatedTime] = useState<string>("");
  const [isPreflightModalOpen, setIsPreflightModalOpen] = useState<boolean>(false);
  const [isPreflightDrawerExpanded, setIsPreflightDrawerExpanded] = useState<boolean>(false);
  const cacheRef = useRef<Map<string, CachedAnalyticsEntry>>(new Map());

  useEffect(() => {
    if (data) {
      setLastUpdatedTime(formatAnalysisObservationTime(data));
    } else {
      setLastUpdatedTime("");
    }
  }, [data]);

  useEffect(() => {
    let isCurrent = true;
    fetchFredMacroRegime().then((res) => {
      if (isCurrent) setMacroData(res);
    });
    if (selectedSymbol) {
      fetchSecForm4Insiders(selectedSymbol).then((res) => {
        if (isCurrent) setInsiderTrades(res.items ?? []);
      });
    } else {
      setInsiderTrades([]);
    }
    return () => {
      isCurrent = false;
    };
  }, [selectedSymbol]);

  // Sync URL search params when navigated from Screener, Compare, or Smart Money pages
  useEffect(() => {
    if (urlSymbol) {
      setHasExplicitSymbol(true);
      if (urlSymbol.toUpperCase() !== selectedSymbol) {
        setSelectedSymbol(urlSymbol.toUpperCase());
      }
      setDiscoveryContextId(discoveryHandoff.validation.contextId);
    } else {
      setHasExplicitSymbol(false);
      setSelectedSymbol("");
      setData(null);
      setLoading(false);
    }
  }, [urlSymbol, discoveryHandoff.validation.contextId]);

  useEffect(() => {
    if (urlTab) {
      if (urlTab === "EXECUTION" || urlTab === "SMART_MONEY") {
        if (activeTab !== "SMART_MONEY") {
          setActiveTab("SMART_MONEY");
        }
      } else if (urlTab === "FUNDAMENTALS" || urlTab === "RISK_CONTAGION") {
        if (urlTab !== activeTab) {
          setActiveTab(urlTab as WorkspaceTab);
        }
      }
    }
  }, [urlTab, activeTab]);

  const handleTabChange = useCallback((tab: WorkspaceTab, label: string) => {
    setActiveTab(tab);
    trackWorkspaceSwitch(label, selectedSymbol);
    if (typeof window !== "undefined") {
      const url = new URL(window.location.href);
      url.searchParams.set("tab", tab.toLowerCase());
      if (selectedSymbol) url.searchParams.set("symbol", selectedSymbol);
      window.history.replaceState({}, "", url.toString());
    }
  }, [selectedSymbol]);

  useEffect(() => {
    const handleOpenSec = () => {
      setActiveTab("FUNDAMENTALS");
      setTimeout(() => {
        const el = document.getElementById("sec-disclosures-feed") || document.getElementById("institutional-feeds");
        if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 100);
    };
    window.addEventListener("arx:open-sec-disclosures", handleOpenSec);
    return () => window.removeEventListener("arx:open-sec-disclosures", handleOpenSec);
  }, []);

  const workspaceTabs: WorkspaceTab[] = ["SMART_MONEY", "FUNDAMENTALS", "RISK_CONTAGION"];
  const tabButtonRefs = useRef<(HTMLButtonElement | null)[]>([]);

  const handleTabKeyDown = (e: React.KeyboardEvent, index: number) => {
    let nextIndex = index;
    if (e.key === "ArrowRight") {
      e.preventDefault();
      nextIndex = (index + 1) % workspaceTabs.length;
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      nextIndex = (index - 1 + workspaceTabs.length) % workspaceTabs.length;
    } else if (e.key === "Home") {
      e.preventDefault();
      nextIndex = 0;
    } else if (e.key === "End") {
      e.preventDefault();
      nextIndex = workspaceTabs.length - 1;
    } else {
      return;
    }
    const nextTab = workspaceTabs[nextIndex];
    handleTabChange(nextTab, nextTab === "SMART_MONEY" ? "Smart Money" : nextTab === "FUNDAMENTALS" ? "Factors & Macro" : "Risk & Contagion");
    tabButtonRefs.current[nextIndex]?.focus();
  };

  const handleSelectSymbol = useCallback((newSym: string) => {
    const clean = newSym.trim().toUpperCase();
    if (!clean) return;
    setHasExplicitSymbol(true);
    setSelectedSymbol(clean);
    setData(null);
    setError(null);
    setErrorInstrument(null);
    setErrorCoverage(null);
    setLoading(true);
    trackSymbolSearch(clean, "OmniSearch");
    if (isETF(clean)) {
      emitEtfIntentAttempt(clean, "handleSelectSymbol");
    }
    if (typeof window !== "undefined") {
      const url = new URL(window.location.href);
      url.searchParams.set("symbol", clean);
      window.history.pushState({}, "", url.toString());
    }
  }, []);

  // Listen to browser Back/Forward (popstate) navigation to restore Discovery / Cockpit state
  useEffect(() => {
    const handlePopState = () => {
      const params = new URLSearchParams(window.location.search);
      const sym = params.get("symbol");
      if (sym && sym.trim()) {
        const clean = sym.trim().toUpperCase();
        setHasExplicitSymbol(true);
        setSelectedSymbol(clean);
        setData(null);
        setError(null);
        setErrorInstrument(null);
        setErrorCoverage(null);
        setLoading(true);
      } else {
        setHasExplicitSymbol(false);
        setSelectedSymbol("");
        setData(null);
        setError(null);
        setErrorInstrument(null);
        setErrorCoverage(null);
        setLoading(false);
      }
    };

    window.addEventListener("popstate", handlePopState);
    return () => {
      window.removeEventListener("popstate", handlePopState);
    };
  }, []);

  const aliasRecommendation = selectedSymbol ? resolveAssetAlias(selectedSymbol) : null;

  useEffect(() => {
    const saved = localStorage.getItem("FINANCE_USER_ROLE");
    if (saved === "DAY_TRADER" || saved === "LONG_TERM") {
      setUserRole(saved);
      if (saved === "DAY_TRADER") setInterval("5m");
      else setInterval("1y_hist");
    }

    const handleRoleEvent = (e: Event) => {
      const custom = e as CustomEvent<"DAY_TRADER" | "LONG_TERM">;
      if (custom.detail === "DAY_TRADER" || custom.detail === "LONG_TERM") {
        setUserRole(custom.detail);
        if (custom.detail === "DAY_TRADER") setInterval("5m");
        else setInterval("1y_hist");
      }
    };
    window.addEventListener("finance:role-change", handleRoleEvent);
    return () => window.removeEventListener("finance:role-change", handleRoleEvent);
  }, []);

  const handleRoleChange = useCallback((role: "DAY_TRADER" | "LONG_TERM") => {
    trackRoleSwitch(role);
    setUserRole(role);
    if (role === "DAY_TRADER") {
      setInterval("5m");
    } else {
      setInterval("1y_hist");
    }
  }, []);

  useEffect(() => {
    let isMounted = true;
    const abortController = new AbortController();
    async function loadData() {
      const requestId = ++analysisRequestIdRef.current;

      if (!selectedSymbol) {
        setData(null);
        setLoading(false);
        setError(null);
        return;
      }

      const cacheKey = getAnalysisHubCacheKey(selectedSymbol, interval, userRole);
      const cached = cacheRef.current.get(cacheKey);

      // Instant optimistic display from memory cache with authoritative TTL and source observation freshness check (Issue #198 / PREFLIGHT-001)
      if (cached) {
        if (isAnalysisCacheEntryFresh(cached)) {
          setData(cached.data);
          setLoading(false);
          return;
        } else {
          cacheRef.current.delete(cacheKey);
        }
      }

      setLoading(true);
      setError(null);
      setData(null);
      try {
        let period = "1y";
        let apiInterval = "1d";

        // Map Day Trader intervals
        if (interval === "1m") {
          period = "1d";
          apiInterval = "1m";
        } else if (interval === "5m" || interval === "15m") {
          period = "5d";
          apiInterval = interval;
        } else if (interval === "1h") {
          period = "1mo";
          apiInterval = "1h";
        }
        // Map Long-Term Horizons up to 5 Years
        else if (interval === "1m_hist") {
          period = "1mo";
          apiInterval = "1d";
        } else if (interval === "6m_hist") {
          period = "6mo";
          apiInterval = "1d";
        } else if (interval === "1y_hist" || interval === "1d") {
          period = "1y";
          apiInterval = "1d";
        } else if (interval === "3y_hist" || interval === "1wk") {
          period = "3y";
          apiInterval = "1wk";
        } else if (interval === "5y_hist" || interval === "1mo") {
          period = "5y";
          apiInterval = "1mo";
        }

        const knownPrice = (data?.symbol?.toUpperCase() === selectedSymbol.toUpperCase() && data.currentPrice !== null) ? data.currentPrice : undefined;
        const knownChange = data?.symbol?.toUpperCase() === selectedSymbol.toUpperCase() ? data.priceChangePct24h : undefined;

        const res = await fetchAssetAnalytics(selectedSymbol, period, apiInterval, userRole, knownPrice, knownChange, abortController.signal);
        if (isMounted && !abortController.signal.aborted && requestId === analysisRequestIdRef.current) {
          setData(res);
          setError(null);
          cacheRef.current.set(cacheKey, { data: res, cachedAt: Date.now() });
        }
      } catch (err) {
        if (abortController.signal.aborted) return;
        console.error("Failed to load asset analytics:", err);
        if (isMounted && requestId === analysisRequestIdRef.current) {
          setData(null);
          setError(err instanceof Error ? err.message : `Failed to load asset analytics for ${selectedSymbol}`);
          if (err instanceof InsufficientHistoryError) {
            setErrorInstrument(err.instrument || null);
            setErrorCoverage({ certified: err.coverageCertified, status: err.coverageStatus });
          } else {
            setErrorInstrument(null);
            setErrorCoverage(null);
          }
        }
      } finally {
        if (isMounted && !abortController.signal.aborted && requestId === analysisRequestIdRef.current) {
          setLoading(false);
        }
      }
    }

    loadData();

    const handlePurge = () => {
      cacheRef.current.clear();
      loadData();
    };

    window.addEventListener("finance:cache-purge", handlePurge);

    return () => {
      isMounted = false;
      ++analysisRequestIdRef.current;
      abortController.abort();
      window.removeEventListener("finance:cache-purge", handlePurge);
    };
  }, [selectedSymbol, interval, userRole]);

  const canonicalPreflightInputs = useMemo(() => {
    const rawCorporate = (data as any)?.corporateEvent;
    const catalystEvidence = rawCorporate ? {
      state: rawCorporate.preflight_state,
      daysToEarnings: rawCorporate.days_to_earnings,
      eventDate: rawCorporate.event_date_et,
      callTimeEt: rawCorporate.conference_call_time_et,
      resultsReleaseTimeEt: rawCorporate.results_release_time_et,
      sourceName: rawCorporate.source_name,
      confirmationStatus: rawCorporate.confirmation_status,
      coverageStatus: rawCorporate.coverage_status,
      freshnessStatus: rawCorporate.freshness_status,
      riskTier: rawCorporate.risk_tier,
      isEstimate: rawCorporate.is_estimate,
    } : null;

    const fromAnalyticsVix = typeof (data as any)?.vix === "number" && !isNaN((data as any).vix) && (data as any).vix > 0 ? (data as any).vix : undefined;
    const fromMacro = (macroData as any)?.vix?.value ?? (macroData as any)?.vix?.level ?? (typeof (macroData as any)?.vix === "number" ? (macroData as any).vix : undefined);
    const freshMacroEvidence = (data as any)?.macroEvidence || resolveFreshMacroEvidence();
    const resolvedVix = (() => {
      if (fromAnalyticsVix != null) return fromAnalyticsVix;
      if (typeof fromMacro === "number" && !isNaN(fromMacro) && fromMacro > 0) return fromMacro;
      return freshMacroEvidence?.vix ?? undefined;
    })();

    return {
      symbol: selectedSymbol || "UNVERIFIED",
      currentPrice: data?.currentPrice ?? (selectedSymbol ? (SpotPriceRegistry.get(selectedSymbol)?.price || 0) : 0),
      stopLoss: data?.optimalExecution?.stop_loss ?? undefined,
      takeProfit1: data?.optimalExecution?.take_profit_1 ?? undefined,
      takeProfit2: data?.optimalExecution?.take_profit_2 ?? undefined,
      riskRewardRatio: data?.optimalExecution?.risk_reward_ratio ?? undefined,
      setupPattern: data?.optimalExecution?.setup_pattern,
      isDayTrader: userRole === "DAY_TRADER",
      isStage4: Boolean(data?.optimalExecution?.stage_phase?.toLowerCase().includes("stage 4") || (data?.technicals as any)?.is_stage4),
      optimalEntryMin: data?.optimalExecution?.optimal_entry_min ?? undefined,
      optimalEntryMax: data?.optimalExecution?.optimal_entry_max ?? undefined,
      breakoutPivot: data?.optimalExecution?.breakout_pivot ?? undefined,
      vix: typeof resolvedVix === "number" && !isNaN(resolvedVix) && resolvedVix > 0 ? resolvedVix : undefined,
      macroEvidence: freshMacroEvidence,
      hasImminentEarnings: ((rawCorporate?.days_to_earnings != null && rawCorporate?.days_to_earnings <= 7.0 && rawCorporate?.days_to_earnings >= 0) || rawCorporate?.preflight_state === "WARN"),
      catalystState: rawCorporate?.preflight_state,
      catalystEvidence,
      isActionable: data?.decisionTrace?.isActionable ?? (data?.canonicalDecision as any)?.is_actionable,
      canSizeTrade: data?.decisionTrace?.canSizeTrade ?? (data?.canonicalDecision as any)?.can_size_trade,
      decisionState: data?.decisionTrace?.decisionState ?? (data?.canonicalDecision as any)?.decision_state,
      dataSource: data?._dataSource,
      isSynthetic: Boolean((data?._dataSource as string) === 'synthetic' || (data as any)?.isSynthetic),
      isHistorical: Boolean(data?._dataSource === 'historical' || data?.quoteStatus === 'HISTORICAL_EOD'),
      marketSession: data?.marketSession || data?.marketPriceState?.marketSession,
      quoteStatus: data?.quoteStatus,
      liveSource: data?.liveSource,
      liveFreshnessStatus: resolvePreflightLiveFreshness(data),
      observationTime: data?.liveObservedAt || (data?.marketPriceState as any)?.asOfTimestamp || data?.analysisReferenceDate || undefined,
      shortFloat: (data as any)?.shortFloat ?? (data?.optimalExecution as any)?.short_float ?? (data?.factorScores as any)?.shortFloat,
      qualityScore: (data as any)?.qualityScore ?? (data?.factorScores as any)?.qualityScore ?? (data?.dnaScores as any)?.qualityScore,
      assetClass: (data as any)?.assetClass ?? (data?.canonicalInstrument as any)?.asset_class,
      securityType: (data as any)?.securityType ?? (data?.canonicalInstrument as any)?.security_type,
      verdict: (data?.factorScores as any)?.verdict ?? (data?.dnaScores as any)?.verdict,
      factorScores: (data as any)?.factorScores,
      currency: data?.currency,
    };
  }, [selectedSymbol, data, macroData, userRole]);

  const preflightEvaluation = useMemo(() => {
    try {
      return evaluatePreFlightChecks(canonicalPreflightInputs);
    } catch {
      return { isCleared: false, activeBlocker: "EVALUATION_ERROR", passedCount: 0 };
    }
  }, [canonicalPreflightInputs]);

  return (
    <div className="min-h-screen bg-[var(--bg-app)] text-[var(--text-main)] flex flex-col font-sans selection:bg-cyan-500 selection:text-black transition-colors duration-200">
      {/* Skip to Main Content Link for Keyboard Accessibility */}
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:absolute focus:top-2 focus:left-2 focus:z-50 focus:px-4 focus:py-2 focus:bg-cyan-500 focus:text-black focus:font-bold focus:rounded-md focus:shadow-lg"
      >
        Skip to main content
      </a>

      <Navbar
        userRole={userRole}
        onRoleChange={handleRoleChange}
        activeSymbol={urlSymbol ? urlSymbol.toUpperCase() : (hasExplicitSymbol ? selectedSymbol : null)}
      />

      {/* Semantic Main Content Landmark */}
      <main id="main-content" role="main" className="flex-1 max-w-[1750px] w-full mx-auto p-2.5 sm:p-5 grid grid-cols-1 lg:grid-cols-4 gap-3 sm:gap-5 pb-28 sm:pb-5">
        {/* Main Terminal Workspace (Hero on mobile, Right column on desktop) */}
        <section aria-label="Market Workspace and Quantitative Analytics" className="lg:col-span-3 space-y-4 sm:space-y-5 order-1 lg:order-2 min-w-0">
          {!hasExplicitSymbol || !selectedSymbol ? (
            <div className="space-y-6">
              <DiscoveryLandingView
                onSelectSymbol={handleSelectSymbol}
                macroData={macroData}
                userRole={userRole}
                onRoleChange={handleRoleChange}
              />
              {!hasExplicitSymbol && (
                <div className="sr-only">
                  <PageIntro
                    hubId="analysis"
                    title="ARX Terminal · Quantitative Analysis"
                    purpose="Evaluate whether an asset deserves capital based on confluence, technicals, and risk."
                    badge="Active Target"
                    symbol="DISCOVERY"
                    isDemo={false}
                    demoNotice={undefined}
                  />
                </div>
              )}
            </div>
          ) : (
            <>
              {/* Discovery Handoff Disclosure (Issue #166 Gate 4) */}
              {discoveryHandoff.handoffNotice && (
                <div
                  data-testid="discovery-handoff-banner"
                  role="status"
                  aria-live="polite"
                  className={`p-3 sm:p-4 rounded-xl border text-xs flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 ${
                    discoveryHandoff.noticeType === "WARNING"
                      ? "bg-amber-950/40 border-amber-800/60 text-amber-200"
                      : "bg-cyan-950/40 border-cyan-800/60 text-cyan-200"
                  }`}
                >
                  <div className="flex items-start sm:items-center gap-2.5">
                    <span className="text-base select-none">
                      {discoveryHandoff.noticeType === "WARNING" ? "⚠️" : "ℹ️"}
                    </span>
                    <div>
                      <span className="font-bold">Discovery Handoff: </span>
                      <span>{discoveryHandoff.handoffNotice}</span>
                      <span className="text-slate-400 block text-[11px] mt-0.5">
                        Analysis executes an independent single-asset evaluation; discovery snapshot parameters are not reproduced.
                      </span>
                    </div>
                  </div>
                  {discoveryHandoff.validation.contextId && (
                    <span className="font-mono text-[10px] text-slate-400 bg-black/40 px-2 py-0.5 rounded border border-slate-700/50 shrink-0">
                      Ref: {discoveryHandoff.validation.contextId}
                    </span>
                  )}
                </div>
              )}

              {/* Ingestion Failure / Explicit Retry State OR Adaptive Multi-Tier Terminal Engine */}
              {error && !data ? (
                error.toLowerCase().includes("insufficient") ? (
                  <div data-testid="insufficient-history-state" className="p-6 bg-[#0b1019] border border-amber-800/80 rounded-2xl text-slate-200 font-sans space-y-5 animate-fade-in shadow-2xl">
                    <div className="flex items-start gap-3.5">
                      <div className="p-2.5 rounded-xl bg-amber-950 border border-amber-800 text-amber-400 shrink-0">
                        <Activity className="w-5 h-5" aria-hidden="true" />
                      </div>
                      <div className="space-y-1">
                        <div className="inline-flex items-center gap-2 px-2 py-0.5 rounded bg-amber-950/80 border border-amber-700/60 text-[10px] font-mono font-bold text-amber-300">
                          <span>RECOGNIZED ASSET · LIMITED TRADING HISTORY</span>
                        </div>
                        <h2 className="text-base sm:text-lg font-bold text-white">
                          Insufficient History on Record for {selectedSymbol}
                        </h2>
                        <p className="text-xs text-slate-300 leading-relaxed">
                          {formatLimitedHistoryExplanation(selectedSymbol, error)}
                        </p>
                      </div>
                    </div>

                    {/* Breakdown of Analytical Capabilities */}
                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3 font-mono text-xs">
                      {resolveLimitedHistoryCapabilities({
                        symbol: selectedSymbol,
                        error,
                        instrument: errorInstrument,
                        coverageCertified: errorCoverage?.certified,
                        coverageStatus: errorCoverage?.status,
                      }).map((cap) => (
                        <div key={cap.id} className="p-3 bg-[#070a10] border border-[#1b2537] rounded-xl space-y-1">
                          <span className="text-[10px] text-slate-500 uppercase tracking-wider block">{cap.name}</span>
                          <span className={`${cap.statusColor} font-bold block`}>{cap.status}</span>
                          <span className="text-[10px] text-slate-400 block">{cap.requirement}</span>
                        </div>
                      ))}
                    </div>

                    <div className="flex flex-wrap items-center gap-2.5 pt-3 border-t border-[#1b2537]">
                      <button
                        type="button"
                        onClick={() => handleSelectSymbol("NVDA")}
                        className="px-3.5 py-2 bg-[#121927] hover:bg-[#1b2537] border border-[#24334a] text-slate-200 rounded-lg text-xs font-bold transition-all cursor-pointer"
                      >
                        Analyze Benchmark Candidate (NVDA)
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setSelectedSymbol("");
                          setHasExplicitSymbol(false);
                          setData(null);
                          setError(null);
                          setErrorInstrument(null);
                          setErrorCoverage(null);
                          if (typeof window !== "undefined") {
                            const url = new URL(window.location.href);
                            url.searchParams.delete("symbol");
                            window.history.pushState({}, "", url.toString());
                          }
                        }}
                        className="px-3.5 py-2 bg-[#121927] hover:bg-[#1b2537] border border-[#24334a] text-slate-400 hover:text-slate-200 rounded-lg text-xs font-bold transition-all cursor-pointer"
                      >
                        ← Back to Market Discovery
                      </button>
                    </div>
                  </div>
                ) : error.toLowerCase().includes("not found") || error.toLowerCase().includes("unavailable") || error.toLowerCase().includes("no valid price action") ? (
                  <div data-testid="asset-not-found-state" className="p-6 bg-[#0b1019] border border-cyan-800/80 rounded-2xl text-slate-200 font-sans space-y-4 animate-fade-in shadow-2xl">
                    <div className="flex items-start gap-3.5">
                      <div className="p-2.5 rounded-xl bg-cyan-950 border border-cyan-800 text-cyan-400 shrink-0">
                        <Search className="w-5 h-5" aria-hidden="true" />
                      </div>
                      <div className="space-y-1">
                        <div className="inline-flex items-center gap-2 px-2 py-0.5 rounded bg-cyan-950/80 border border-cyan-700/60 text-[10px] font-mono font-bold text-cyan-300">
                          <span>UNTRACKED OR UNLISTED ASSET</span>
                        </div>
                        <h2 className="text-base sm:text-lg font-bold text-white">
                          Asset unavailable or not found: {selectedSymbol}
                        </h2>
                        <p className="text-xs text-slate-300 leading-relaxed">
                          No exchange trade records or market listings were found for &quot;{selectedSymbol}&quot;. This asset may be unlisted, private, delisted, or not recognized by verified market data providers.
                        </p>
                      </div>
                    </div>
                    <div className="flex flex-wrap items-center gap-2.5 pt-3 border-t border-[#1b2537]">
                      <button
                        type="button"
                        onClick={() => {
                          if (typeof window !== "undefined") {
                            window.dispatchEvent(new CustomEvent("arx:open-omni-search"));
                          }
                        }}
                        className="px-4 py-2 bg-cyan-500 hover:bg-cyan-400 text-slate-950 rounded-lg text-xs font-bold transition-all active:scale-95 cursor-pointer shadow flex items-center gap-1.5"
                      >
                        <Search className="w-3.5 h-3.5" />
                        <span>Search Listed Assets (⌘K)</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => handleSelectSymbol("NVDA")}
                        className="px-3.5 py-2 bg-[#121927] hover:bg-[#1b2537] border border-[#24334a] text-slate-200 rounded-lg text-xs font-bold transition-all cursor-pointer"
                      >
                        Analyze NVDA
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setSelectedSymbol("");
                          setHasExplicitSymbol(false);
                          setData(null);
                          setError(null);
                          setErrorInstrument(null);
                          setErrorCoverage(null);
                          if (typeof window !== "undefined") {
                            const url = new URL(window.location.href);
                            url.searchParams.delete("symbol");
                            window.history.pushState({}, "", url.toString());
                          }
                        }}
                        className="px-3.5 py-2 bg-[#121927] hover:bg-[#1b2537] border border-[#24334a] text-slate-400 hover:text-slate-200 rounded-lg text-xs font-bold transition-all cursor-pointer"
                      >
                        ← Back to Market Discovery
                      </button>
                    </div>
                  </div>
                ) : (
                <div className="p-5 bg-rose-950/40 border border-rose-800/60 rounded-2xl text-rose-200 font-sans space-y-3 animate-fade-in shadow-xl">
                  <div className="flex items-center gap-3">
                    <span className="text-2xl">⚠️</span>
                    <div>
                      <h2 className="text-sm sm:text-base font-bold text-white">Market Ingestion Unavailable for {selectedSymbol}</h2>
                      <p className="text-xs text-rose-300/90 leading-relaxed mt-0.5">
                        {error}. Live candle feeds or fundamental disclosures could not be verified.
                      </p>
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-rose-900/40">
                    <button
                      type="button"
                      onClick={() => {
                        const requestId = ++analysisRequestIdRef.current;
                        cacheRef.current.clear();
                        setError(null);
                        setLoading(true);
                        fetchAssetAnalytics(selectedSymbol, "1y", "1d", userRole)
                          .then((res) => {
                            if (requestId !== analysisRequestIdRef.current) return;
                            setData(res);
                            setError(null);
                          })
                          .catch((e) => {
                            if (requestId === analysisRequestIdRef.current) {
                              setData(null);
                              setError(e instanceof Error ? e.message : "Retry failed");
                            }
                          })
                          .finally(() => {
                            if (requestId === analysisRequestIdRef.current) setLoading(false);
                          });
                      }}
                      className="px-3.5 py-1.5 bg-rose-600 hover:bg-rose-500 text-white rounded-lg text-xs font-bold transition-all active:scale-95 cursor-pointer shadow"
                    >
                      🔄 Retry Analysis
                    </button>
                    <button
                      type="button"
                      onClick={() => handleSelectSymbol("NVDA")}
                      className="px-3 py-1.5 bg-[#0e1420] hover:bg-[#182335] border border-[#24334a] text-slate-300 rounded-lg text-xs font-bold transition-all cursor-pointer"
                    >
                      Analyze NVDA
                    </button>
                    <Link
                      href={urlSymbol || hasExplicitSymbol ? `/radar?q=${selectedSymbol}` : "/radar"}
                      className="px-3 py-1.5 bg-[#0e1420] hover:bg-[#182335] border border-[#24334a] text-cyan-400 rounded-lg text-xs font-bold transition-all hover:underline"
                    >
                      Explore Radar Candidates →
                    </Link>
                  </div>
                </div>
              )
              ) : (
            /* 🎯 Adaptive Multi-Tier Terminal Engine (Guided · Standard · Advanced) */
            <AdaptiveTerminal
              key={`${selectedSymbol}_${userRole}`}
              symbol={selectedSymbol}
              companyName={aliasRecommendation?.companyName || selectedSymbol}
              exchange={data?.exchange || data?.instrument?.primary_exchange || (data?.canonicalInstrument as any)?.primary_exchange || (aliasRecommendation as any)?.exchange || MASTER_ASSET_CATALOG[selectedSymbol.toUpperCase().replace("-USD", "")]?.exchange}
              marketSession={data?.marketSession || data?.marketPriceState?.marketSession || (data?._dataSource === "live" ? "Market Open / Live Intraday" : "Regular Trading Hours")}
              currentPrice={data?.currentPrice ?? (SpotPriceRegistry.get(selectedSymbol)?.price || 0)}
              changePct={data?.priceChangePct24h || 0}
              setupScore={data?.confluence?.confluenceScore !== undefined ? Math.round(data.confluence.confluenceScore) : undefined}
              confluence={data?.confluence}
              candles={data?.candles}
              dataSource={data?._dataSource}
              decisionTrace={data?.decisionTrace}
              optimalExecution={data?.optimalExecution}
              freshness={data?.freshness}
              userRole={userRole}
              liveSpotPrice={data?.liveSpotPrice}
              liveFreshness={data?.liveFreshness}
              analysisReferencePrice={data?.analysisReferencePrice}
              isDemo={false}
              preflightCleared={preflightEvaluation.isCleared}
              activeBlocker={preflightEvaluation.activeBlocker}
              preflightChecksPassed={preflightEvaluation.passedCount}
              macroData={macroData}
              smartMoney={data?.smartMoney}
              chartSlot={
                <div id="market-workspace-chart" className="w-full min-h-[380px] sm:min-h-[420px]">
                  {data && (
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-2 px-1 text-xs font-mono">
                      <div className="flex items-center gap-2">
                        <DataSourceBadge source={data._dataSource} />
                        {lastUpdatedTime && (
                          <span className="text-slate-400 hidden sm:inline">
                            Updated: <span className="text-slate-300 font-semibold">{lastUpdatedTime}</span>
                          </span>
                        )}
                      </div>

                      <div className="flex items-center gap-2">
                        {selectedSymbol.toUpperCase().includes("-USD") || ["BTC", "ETH", "SOL"].includes(selectedSymbol.toUpperCase()) ? (
                          <span className="flex items-center gap-1.5 px-2 py-0.5 rounded bg-emerald-950/80 border border-emerald-700/80 text-xs font-mono text-emerald-300 font-semibold">
                            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse"></span>
                            <span>24/7 Digital Asset Market Active</span>
                          </span>
                        ) : (
                          <div className="text-slate-500 flex items-center gap-2">
                            <span className="hidden md:inline">Reference Baseline:</span>
                            <span className="px-1.5 py-0.5 rounded bg-[#162030] text-cyan-300 font-semibold">
                              {data.quoteStatus === "COMPLETED_SESSION" || interval === "1d" || interval.includes("hist")
                                ? "Prior Completed Session"
                                : (data._dataSource === "live" ? "Live Intraday" : "Delayed Intraday")}
                            </span>
                          </div>
                        )}
                      </div>
                    </div>
                  )}

                  <PriceChart
                    symbol={selectedSymbol}
                    candles={data?.symbol?.toUpperCase() === selectedSymbol.toUpperCase() ? (data?.candles || []) : []}
                    currentPrice={data?.symbol?.toUpperCase() === selectedSymbol.toUpperCase() ? data?.currentPrice : undefined}
                    liveSpotPrice={data?.symbol?.toUpperCase() === selectedSymbol.toUpperCase() ? data?.liveSpotPrice : undefined}
                    analysisReferencePrice={data?.symbol?.toUpperCase() === selectedSymbol.toUpperCase() ? data?.analysisReferencePrice : undefined}
                    optimalExecution={data?.symbol?.toUpperCase() === selectedSymbol.toUpperCase() ? data?.optimalExecution : undefined}
                    marketPriceState={data?.symbol?.toUpperCase() === selectedSymbol.toUpperCase() ? data?.marketPriceState : undefined}
                    priceChangePct={data?.symbol?.toUpperCase() === selectedSymbol.toUpperCase() ? data?.priceChangePct24h : undefined}
                    interval={interval}
                    userRole={userRole}
                    onRoleChange={handleRoleChange}
                    onIntervalChange={setInterval}
                    tradeMarkers={tradeMarkers}
                    smartMoneyHeadline={
                      data?.smartMoney?.congressTrades?.[0]
                        ? `${data.smartMoney.congressTrades[0].politician.split(" ")[0]} ${data.smartMoney.congressTrades[0].amount_range}`
                        : data?.smartMoney?.optionsFlow?.[0]
                        ? `${data.smartMoney.optionsFlow[0].type} (${data.smartMoney.optionsFlow[0].premium})`
                        : undefined
                    }
                    catalystHeadline={
                      data?.catalystForecast?.primary_drug_trial
                        ? `${data.catalystForecast.primary_drug_trial} (${data.catalystForecast.trial_phase}) - ${data.catalystForecast.trial_readout_timeline}`
                        : data?.catalystForecast?.efficacy_summary
                        ? data.catalystForecast.efficacy_summary
                        : undefined
                    }
                    loading={loading}
                    technicals={data?.symbol?.toUpperCase() === selectedSymbol.toUpperCase() ? data?.technicals : undefined}
                    currency={data?.currency}
                  />
                </div>
              }
              preflightSlot={
                loading ? (
                  <div className="bg-[#0a0f19] border border-[#1b263b] rounded-xl p-3 text-slate-500 font-mono text-xs flex items-center justify-center space-x-2">
                    <span className="w-2 h-2 rounded-full bg-slate-500 animate-pulse" />
                    <span>Evaluating Pre-Flight Clearance...</span>
                  </div>
                ) : (
                  <PreFlightReadinessBar
                    {...canonicalPreflightInputs}
                    priceContext={(() => {
                      const formatObservedAt = (raw: string | number | undefined | null) => {
                        if (!raw) return "timestamp unavailable";
                        if (typeof raw === "number" || /^\d{12,14}$/.test(String(raw))) {
                          try {
                            const d = new Date(Number(raw));
                            if (!isNaN(d.getTime())) return d.toISOString().replace("T", " ").slice(0, 19) + " UTC";
                          } catch {}
                        }
                        return String(raw);
                      };
                      const sym = data?.currency === "EUR" ? "€" : (data?.currency === "USD" ? "$" : (data?.currency ? `${data.currency} ` : ""));
                      const formattedPrice = canonicalPreflightInputs.currentPrice != null && Number.isFinite(canonicalPreflightInputs.currentPrice) ? `${sym}${canonicalPreflightInputs.currentPrice.toFixed(2)}` : "unavailable";
                      return `Readiness input: ${formattedPrice}. Setup reference: ${data?.analysisReferencePrice ?? "unavailable"} (${data?.analysisReferenceSource ?? "source unavailable"}; ${data?.analysisReferenceDate ?? "timestamp unavailable"}). Market observation: ${data?.liveSpotPrice ?? "unavailable"} (${data?.liveFreshness ?? "unavailable"}; observed ${formatObservedAt(data?.liveObservedAt)}). Plan evaluation: ${data?.optimalExecution?.eval_price ?? "unavailable"}. Prices can have different observation times; no shared snapshot is certified here.`;
                    })()}
                    isDrawerExpanded={isPreflightDrawerExpanded}
                    onToggleDrawer={setIsPreflightDrawerExpanded}
                    onOpenModal={() => setIsPreflightModalOpen(true)}
                  />
                )
              }
              evidenceSlot={
                <CompositeConvictionCard
                  symbol={selectedSymbol}
                  data={data}
                  macro={macroData}
                  insiders={insiderTrades}
                  userRole={userRole}
                  onOpenWhy={() => {
                    setIsPreflightDrawerExpanded(true);
                    if (typeof document !== "undefined") {
                      const el = document.getElementById("preflight-readiness-bar");
                      if (el) el.scrollIntoView({ behavior: "smooth", block: "nearest" });
                    }
                  }}
                />
              }
              planSlot={
                loading ? (
                  <div className="bg-[#111722] border border-[#243044] rounded-xl p-5 shadow-xl text-slate-500 font-mono text-xs flex items-center justify-center space-x-2">
                    <span className="w-2 h-2 rounded-full bg-slate-500 animate-pulse" />
                    <span>Resolving authoritative execution routing...</span>
                  </div>
                ) : capabilities.canUseETFWorkflow ? (
                  <EtfCostOfOwnershipCard symbol={selectedSymbol} />
                ) : capabilities.canRenderStockExecution ? (
                  <OptimalEntryExitCard
                    symbol={selectedSymbol}
                    onOpenPreFlight={() => setIsPreflightModalOpen(true)}
                    executionPlan={data?.optimalExecution}
                    currentPrice={data?.currentPrice}
                    liveSpotPrice={data?.liveSpotPrice}
                    analysisReferencePrice={data?.analysisReferencePrice}
                    marketPriceState={data?.marketPriceState}
                    liveFreshness={data?.marketPriceState?.liveFreshness ?? data?.liveFreshness}
                    marketSession={data?.marketPriceState?.marketSession ?? data?.marketSession}
                    userRole={userRole}
                    smartMoney={data?.smartMoney}
                    macroRegime={macroData}
                    isActionable={data?.decisionTrace?.isActionable ?? (data?.canonicalDecision as any)?.is_actionable}
                    canSizeTrade={data?.decisionTrace?.canSizeTrade ?? (data?.canonicalDecision as any)?.can_size_trade}
                    decisionState={data?.decisionTrace?.decisionState ?? (data?.canonicalDecision as any)?.decision_state}
                    decisionStateLabel={data?.decisionTrace?.stateLabel ?? (data?.canonicalDecision as any)?.decision_state_label}
                    catalystForecast={data?.catalystForecast}
                    corporateEvent={data?.corporateEvent}
                    preflightCleared={preflightEvaluation.isCleared}
                    activeBlocker={preflightEvaluation.activeBlocker}
                    currency={data?.currency}
                  />
                ) : (
                  <div className="bg-[#111722] border border-[#243044] rounded-xl p-5 shadow-xl space-y-2 font-mono text-slate-300">
                    <div className="flex items-center space-x-2 text-slate-400">
                      <span className="w-2 h-2 rounded-full bg-slate-500" />
                      <h3 className="text-sm font-bold text-slate-200">🎯 {selectedSymbol} Execution Unresolved</h3>
                    </div>
                    <p className="text-xs text-slate-400 leading-relaxed font-sans">
                      {capabilities.disqualificationReason ||
                        `Asset classification for "${selectedSymbol}" is unverified. Under ARX Terminal quantitative integrity rules, swing execution ladders are constrained to verified operating equities, and ETF cost analysis is constrained to verified fund instruments.`
                      }
                    </p>
                  </div>
                )
              }
            />
          )}


          {/* ✈️ Pre-Flight Mandatory Clearance Detailed Inspection Modal */}
          <PreFlightChecklistModal
            isOpen={isPreflightModalOpen}
            onClose={() => setIsPreflightModalOpen(false)}
            {...canonicalPreflightInputs}
          />

          {/* Intelligent Did You Mean Ticker Recommendation Banner */}
          {aliasRecommendation && aliasRecommendation.canonicalTicker.toUpperCase() !== selectedSymbol.toUpperCase() && (
            <div className="mb-3 p-3 rounded-xl bg-[#141b29] border-2 border-cyan-500/80 text-xs font-mono text-cyan-200 shadow-xl flex flex-wrap items-center justify-between gap-3 animate-fadeIn">
              <div className="flex items-center gap-2.5">
                <span className="text-xl">💡</span>
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-bold text-white uppercase tracking-wide">Unlisted Search Query: &quot;{selectedSymbol}&quot;</span>
                    <span className="text-[10px] px-2 py-0.5 rounded bg-cyan-950 text-cyan-300 border border-cyan-700/80">Company / Brand Match</span>
                  </div>
                  <p className="text-[11px] text-slate-300 mt-0.5">
                    &quot;{selectedSymbol}&quot; is a company brand, not an official exchange ticker. Did you mean to analyze:
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-2 flex-wrap">
                <button
                  type="button"
                  onClick={() => handleSelectSymbol(aliasRecommendation.canonicalTicker)}
                  className="px-3 py-1.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-black text-xs flex items-center gap-1.5 transition-transform active:scale-95 shadow-md cursor-pointer"
                >
                  <span>🚀 Switch to {aliasRecommendation.canonicalTicker}</span>
                  <span className="hidden sm:inline font-semibold text-slate-900">({aliasRecommendation.companyName})</span>
                  <span>→</span>
                </button>
                {aliasRecommendation.peerSuggestion && (
                  <button
                    type="button"
                    onClick={() => handleSelectSymbol(aliasRecommendation.peerSuggestion!)}
                    className="px-2.5 py-1.5 rounded-lg bg-[#1a2538] hover:bg-[#23324d] text-slate-200 border border-[#2e405e] text-xs font-semibold transition-colors cursor-pointer"
                  >
                    Compare {aliasRecommendation.peerSuggestion}
                  </button>
                )}
              </div>
            </div>
          )}

          {data?._dataSource === 'fallback' && (!aliasRecommendation || aliasRecommendation.canonicalTicker.toUpperCase() === selectedSymbol.toUpperCase()) && (
            <div className="mb-2 p-2 rounded-lg bg-amber-950/30 border border-amber-800/40 text-[11px] font-mono text-amber-300 flex items-center justify-between">
              <span>⚠️ Note: Operating in offline fallback simulation mode — live institutional feeds will auto-resume upon backend handshake.</span>
            </div>
          )}

          {/* Modular Domain Workspace Tabs (Detailed Domain Content) */}
          <div data-testid="detailed-domain-content" className="space-y-4 sm:space-y-5">
            <div role="tablist" aria-label="Quantitative Domain Workspaces" className="bg-[#0c1017] p-1.5 rounded-2xl border border-[#243044] grid grid-cols-1 sm:grid-cols-3 gap-1.5 shadow-xl font-mono text-xs">

              <button
                ref={(el) => { tabButtonRefs.current[0] = el; }}
                type="button"
                role="tab"
                id="tab-domain-smart-money"
                aria-selected={activeTab === "SMART_MONEY"}
                tabIndex={activeTab === "SMART_MONEY" ? 0 : -1}
                onKeyDown={(e) => handleTabKeyDown(e, 0)}
                onClick={() => handleTabChange("SMART_MONEY", "Smart Money")}
                className={`focus-ring flex items-center justify-center space-x-1.5 py-2.5 px-2.5 sm:px-3 rounded-xl font-bold transition-all active:scale-[0.97] text-xs min-h-[44px] cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400 ${
                  activeTab === "SMART_MONEY"
                    ? "bg-cyan-600 text-slate-950 shadow-sm font-black"
                    : "text-slate-400 hover:text-slate-200 hover:bg-[#162030]"
                }`}
              >
                <Landmark className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span className="whitespace-nowrap">Smart Money</span>
              </button>

              <button
                ref={(el) => { tabButtonRefs.current[1] = el; }}
                type="button"
                role="tab"
                id="tab-domain-fundamentals"
                aria-selected={activeTab === "FUNDAMENTALS"}
                tabIndex={activeTab === "FUNDAMENTALS" ? 0 : -1}
                onKeyDown={(e) => handleTabKeyDown(e, 1)}
                onClick={() => handleTabChange("FUNDAMENTALS", "Factors & Macro")}
                className={`focus-ring flex items-center justify-center space-x-1.5 py-2.5 px-2.5 sm:px-3 rounded-xl font-bold transition-all active:scale-[0.97] text-xs min-h-[44px] cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400 ${
                  activeTab === "FUNDAMENTALS"
                    ? "bg-cyan-600 text-slate-950 shadow-sm font-black"
                    : "text-slate-400 hover:text-slate-200 hover:bg-[#162030]"
                }`}
              >
                <BarChart3 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span className="whitespace-nowrap"><span className="sm:hidden">Factors</span><span className="hidden sm:inline">Factors & Macro</span></span>
              </button>

              <button
                ref={(el) => { tabButtonRefs.current[2] = el; }}
                type="button"
                role="tab"
                id="tab-domain-risk-contagion"
                aria-selected={activeTab === "RISK_CONTAGION"}
                tabIndex={activeTab === "RISK_CONTAGION" ? 0 : -1}
                onKeyDown={(e) => handleTabKeyDown(e, 2)}
                onClick={() => handleTabChange("RISK_CONTAGION", "Risk & Contagion")}
                className={`focus-ring flex items-center justify-center space-x-1.5 py-2.5 px-2.5 sm:px-3 rounded-xl font-bold transition-all active:scale-[0.97] text-xs min-h-[44px] cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400 ${
                  activeTab === "RISK_CONTAGION"
                    ? "bg-cyan-600 text-slate-950 shadow-sm font-black"
                    : "text-slate-400 hover:text-slate-200 hover:bg-[#162030]"
                }`}
              >
                <Shield className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span className="whitespace-nowrap"><span className="sm:hidden">Risk</span><span className="hidden sm:inline">Risk & Contagion</span></span>
              </button>
            </div>

            {/* TAB 2: SMART MONEY & INSIDER DISCLOSURES */}
            {activeTab === "SMART_MONEY" && (
              <div className="space-y-4 sm:space-y-5 animate-fadeIn">
                <CongressionalTradesCard
                  symbol={selectedSymbol}
                  congressTrades={data?.smartMoney?.congressTrades}
                  optionsFlow={data?.smartMoney?.optionsFlow}
                  userRole={userRole}
                  onSelectSymbol={setSelectedSymbol}
                  status={data?.smartMoney?.status}
                  notice={data?.smartMoney?.notice}
                />
                {!capabilities.canUseETFWorkflow && (
                  <details className="rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-1)] p-3">
                    <summary className="min-h-[44px] cursor-pointer text-sm font-semibold text-[var(--text-1)] focus-visible:outline focus-visible:outline-2">Strategy alignment · supporting model comparisons</summary>
                    <TraderArchetypesCard
                      symbol={selectedSymbol}
                      traderArchetypes={data?.traderArchetypes}
                    />
                  </details>
                )}
              </div>
            )}

            {/* TAB 3: FUNDAMENTALS & MACRO REGIME */}
            {activeTab === "FUNDAMENTALS" && (
              <div className="space-y-4 sm:space-y-5 animate-fadeIn">
                {capabilities.canRenderStockExecution && (
                  <AssetFactorRadar
                    symbol={selectedSymbol}
                    factorScores={data?.factorScores}
                    macroDifficulty={data?.macroDifficulty}
                    expectedReturn={data?.expectedReturn}
                  />
                )}
                {capabilities.canUseETFWorkflow && (
                  <EtfRiskProfileCard
                    symbol={selectedSymbol}
                  />
                )}
                <InstitutionalFeeds activeSymbol={selectedSymbol} />
                <CatalystForecastCard
                  data={data?.catalystForecast}
                  selectedSymbol={selectedSymbol}
                  loading={loading}
                />
              </div>
            )}

            {/* TAB 4: RISK & CONTAGION */}
            {activeTab === "RISK_CONTAGION" && (
              <div className="space-y-4 sm:space-y-5 animate-fadeIn">
                <MarketGraphCard symbol={selectedSymbol} marketGraph={data?.marketGraph} />
                <SelfHealingAccuracyCard symbol={selectedSymbol} auditData={data?.selfHealingAudit} />
                <RiskMetricsCard analyticsData={data || undefined} userRole={userRole} />
              </div>
            )}
          </div>
            </>
          )}
        </section>

        {/* Watchlist Sidebar (Left column on desktop, Below chart on mobile) */}
        <aside aria-label="Watchlist and Real-Time Feeds" className="lg:col-span-1 h-full order-2 lg:order-1 min-w-0">
          <WatchlistSidebar
            activeSymbol={hasExplicitSymbol && selectedSymbol ? selectedSymbol : null}
            onSelectSymbol={handleSelectSymbol}
            liveCurrentPrice={data?.currentPrice}
            livePriceChangePct={data?.priceChangePct24h}
          />
        </aside>
      </main>
      <SynthesisMobileDock activeSymbol={hasExplicitSymbol && selectedSymbol ? selectedSymbol : null} />
    </div>
  );
}

export default function TerminalPage() {
  return (
    <Suspense fallback={<TerminalSsrShell />}>
      <TerminalContent />
    </Suspense>
  );
}
