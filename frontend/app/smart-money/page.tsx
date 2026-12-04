"use client";

import { useEffect, useState, Suspense } from "react";
import Link from "next/link";
import Navbar from "../../components/Navbar";
import SmartMoneyDetailModal from "../../components/SmartMoneyDetailModal";
import DataSourceBadge from "../../components/DataSourceBadge";
import SmartMoneyDivergenceRadar from "../../components/SmartMoneyDivergenceRadar";
import { getAssetDestinationHref } from "../../lib/canonicalRoutes";
import SmartMoneySsrShell from "../../components/SmartMoneySsrShell";
import {
  fetchSmartMoneyOverview,
  SmartMoneyOverview,
  CongressTradeItem,
  OptionsFlowItem,
  SecInsiderTradeItem,
} from "../../lib/api";
import { trackSmartMoneyAssetClick } from "../../lib/matomo";

type TimeframeOption = "7D" | "30D" | "90D" | "180D" | "1Y" | "ALL";

const isWithinTimeframe = (dateStr?: string, tf: TimeframeOption = "30D"): boolean => {
  if (!dateStr || tf === "ALL") return true;
  const targetDate = new Date(dateStr);
  if (isNaN(targetDate.getTime())) return true;
  // Calculate difference from reference time
  const now = new Date();
  const diffDays = Math.max(0, (now.getTime() - targetDate.getTime()) / (1000 * 60 * 60 * 24));

  if (tf === "7D") return diffDays <= 7;
  if (tf === "30D") return diffDays <= 30;
  if (tf === "90D") return diffDays <= 90;
  if (tf === "180D") return diffDays <= 180;
  if (tf === "1Y") return diffDays <= 365;
  return true;
};

function SmartMoneyContent() {
  const [data, setData] = useState<SmartMoneyOverview | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [dataSource, setDataSource] = useState<"live" | "fallback" | "curated" | "delayed" | "unavailable">("curated");
  const [feedError, setFeedError] = useState<boolean>(false);
  const [userRole, setUserRole] = useState<"DAY_TRADER" | "LONG_TERM">("LONG_TERM");
  const [activeTab, setActiveTab] = useState<"CONGRESS" | "SEC_FORM_4" | "OPTIONS_FLOW">("CONGRESS");
  const [timeframe, setTimeframe] = useState<TimeframeOption>("30D");
  const [filterQuery, setFilterQuery] = useState<string>("");
  const [activeSector, setActiveSector] = useState<string>("ALL");
  const [complianceFilter, setComplianceFilter] = useState<"ALL" | "FRESH" | "LATE_FILER" | "HIGH_ALIGN">("ALL");

  // Interactive Forensic Modal Selection
  const [selectedCongress, setSelectedCongress] = useState<CongressTradeItem | null>(null);
  const [selectedOptions, setSelectedOptions] = useState<OptionsFlowItem | null>(null);

  useEffect(() => {
    const saved = localStorage.getItem("FINANCE_USER_ROLE");
    if (saved === "DAY_TRADER" || saved === "LONG_TERM") {
      setUserRole(saved);
      if (saved === "DAY_TRADER") setActiveTab("OPTIONS_FLOW");
      else setActiveTab("CONGRESS");
    }
  }, []);

  const handleRoleChange = (role: "DAY_TRADER" | "LONG_TERM") => {
    setUserRole(role);
    if (role === "DAY_TRADER") setActiveTab("OPTIONS_FLOW");
    else setActiveTab("CONGRESS");
  };

  useEffect(() => {
    let isMounted = true;
    async function loadData() {
      setLoading(true);
      try {
        const res = await fetchSmartMoneyOverview({ throwOnError: true });
        if (isMounted) {
          if (res._dataSource === "fallback") {
            setData(res);
            setFeedError(true);
            setDataSource("fallback");
          } else if (res._dataSource === "unavailable") {
            setData(res);
            setFeedError(true);
            setDataSource("unavailable");
          } else if (res._dataSource === "live") {
            setData(res);
            setFeedError(false);
            setDataSource("delayed");
          } else {
            setData(res);
            setFeedError(false);
            setDataSource("curated");
          }
        }
      } catch (err) {
        console.error("Failed to load smart money overview:", err);
        if (isMounted) {
          setData(null);
          setFeedError(true);
          setDataSource("unavailable");
        }
      } finally {
        if (isMounted) setLoading(false);
      }
    }
    loadData();
    return () => {
      isMounted = false;
    };
  }, []);

  // Individual section availability guards
  const isCongressAvailable = !feedError && Boolean(data && Array.isArray(data.congress_trades)) && dataSource !== "fallback" && dataSource !== "unavailable";
  const isSecAvailable = !feedError && Boolean(data && Array.isArray(data.sec_insider_trades)) && dataSource !== "fallback" && dataSource !== "unavailable";
  const isOptionsAvailable = !feedError && Boolean(data && Array.isArray(data.options_flow)) && dataSource !== "fallback" && dataSource !== "unavailable";

  // Filter options flow
  const optionsFlow = (isOptionsAvailable ? (data?.options_flow || []) : []).filter((item) => {
    if (filterQuery) {
      const q = filterQuery.toUpperCase();
      const match =
        item.ticker.includes(q) ||
        item.type.toUpperCase().includes(q) ||
        item.order_type.toUpperCase().includes(q) ||
        (item.sentiment && item.sentiment.toUpperCase().includes(q));
      if (!match) return false;
    }
    return true;
  });

  // Filter congressional trades by search, sector, compliance, and horizon timeframe
  const congressTrades = (isCongressAvailable ? (data?.congress_trades || []) : []).filter((item) => {
    if (timeframe !== "ALL") {
      if (!isWithinTimeframe(item.filing_date || item.transaction_date, timeframe)) {
        return false;
      }
    }
    if (filterQuery) {
      const q = filterQuery.toUpperCase();
      const match =
        item.ticker.includes(q) ||
        item.politician.toUpperCase().includes(q) ||
        item.asset_name.toUpperCase().includes(q) ||
        (item.sector && item.sector.toUpperCase().includes(q));
      if (!match) return false;
    }
    if (activeSector !== "ALL") {
      if (!item.sector || !item.sector.toUpperCase().includes(activeSector.toUpperCase())) {
        return false;
      }
    }
    if (complianceFilter === "FRESH") {
      if (item.days_to_filing > 15 && item.staleness_status !== "FRESH") return false;
    } else if (complianceFilter === "LATE_FILER") {
      if (item.days_to_filing <= 45 && item.staleness_status !== "LATE_FILER") return false;
    } else if (complianceFilter === "HIGH_ALIGN") {
      if ((item.legislative_alignment_score || 0) < 80) return false;
    }
    return true;
  });

  // Filter SEC Form 4 insider trades by search and horizon timeframe
  const secInsiders: SecInsiderTradeItem[] = (isSecAvailable ? (data?.sec_insider_trades || []) : []).filter((item) => {
    if (timeframe !== "ALL") {
      if (!isWithinTimeframe(item.filing_date, timeframe)) {
        return false;
      }
    }
    if (filterQuery) {
      const q = filterQuery.toUpperCase();
      const match =
        item.ticker.includes(q) ||
        item.insider_name.toUpperCase().includes(q) ||
        item.company_name.toUpperCase().includes(q) ||
        item.role.toUpperCase().includes(q);
      if (!match) return false;
    }
    return true;
  });

  // Top Actionable Radar Assets (Curated Archive)
  const actionableAssets = (isCongressAvailable ? (data?.congress_trades || []) : []).slice(0, 6).map((item, idx) => {
    const bgMap = [
      { bg: "bg-[#111722]", border: "border-emerald-700/60", badge: "Whale Alert" },
      { bg: "bg-[#111722]", border: "border-cyan-700/60", badge: "Gamma Squeeze" },
      { bg: "bg-[#111722]", border: "border-purple-700/60", badge: "High Momentum" },
      { bg: "bg-[#111722]", border: "border-blue-700/60", badge: "Policy Fit" },
      { bg: "bg-[#111722]", border: "border-indigo-700/60", badge: "Rapid Filing" },
      { bg: "bg-[#111722]", border: "border-amber-700/60", badge: "Whale Tier" },
    ];
    const styling = bgMap[idx % bgMap.length];
    const polName = item.politician.replace(/^(Rep\.|Sen\.)\s*/, "");
    const filingDateStr = item.filing_date || "Aug 2026";
    return {
      ticker: item.ticker,
      name: item.asset_name,
      type: `${polName} · ${item.transaction_type.includes("Call") ? "Calls" : "Equity"}`,
      postTradeAlpha: `${item.performance_since_pct > 0 ? "+" : ""}${item.performance_since_pct}%`,
      amountRange: item.amount_range || "Undisclosed",
      filingDate: filingDateStr,
      sector: item.sector || "Equity",
      badge: styling.badge,
      bg: styling.bg,
      border: styling.border,
    };
  });

  return (
    <div className="min-h-screen bg-[var(--bg-app)] text-[var(--text-main)] flex flex-col font-sans selection:bg-cyan-500 selection:text-black transition-colors duration-200">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:absolute focus:top-2 focus:left-2 focus:z-50 focus:px-4 focus:py-2 focus:bg-cyan-500 focus:text-black focus:font-bold focus:rounded-md focus:shadow-lg"
      >
        Skip to main content
      </a>

      <Navbar userRole={userRole} onRoleChange={handleRoleChange} />

      <main id="main-content" role="main" className="flex-1 max-w-[1750px] w-full mx-auto p-3 sm:p-6 space-y-5 pb-28 sm:pb-6 font-mono">
        {/* Page Header */}
        <div className="bg-[#111722] border border-[#243044] rounded-xl p-4 sm:p-6 shadow-xl flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center space-x-2">
              <span className="w-2.5 h-2.5 rounded-full bg-cyan-500/80 border border-cyan-400/40" title="Curated Research Database"></span>
              <h1 className="text-xl sm:text-2xl font-bold text-white tracking-tight flex items-center gap-2">
                <span>🏛️ Follow The Money: Smart Money & Insider Radar</span>
              </h1>
            </div>
            <p className="text-xs sm:text-sm text-slate-400 max-w-3xl">
              Review public regulatory filings and curated options reference data. Distinguishes corporate insider disclosures (SEC Form 4), congressional reporting (STOCK Act PTRs), and historical options flow samples—each with distinct statutory reporting latencies. Historical disclosures reflect past recorded transactions, not live institutional accumulation or forward-looking predictions.
            </p>
          </div>

          {/* Quick Stats Badges (Dynamically Aggregated by Selected Timeframe) */}
          <div className="flex flex-wrap items-center gap-2.5">
            <DataSourceBadge
              source={dataSource}
              labelCurated="📚 Curated Research (Aug 2026)"
              labelDelayed="⏱️ Regulatory Filings (Delayed)"
              labelUnavailable="⚠️ Feed Offline"
              labelFallback="⚠️ Unverified Demo Fixtures"
            />
            <div className="bg-[#090d14] px-3 py-1.5 rounded-lg border border-[#243044] text-right">
              <span className="text-[10px] text-slate-500 block uppercase">{timeframe === "ALL" ? "All-Time" : timeframe} Disclosures</span>
              <span className="text-base font-bold text-slate-200 tabular-nums">
                {feedError || dataSource === "fallback" || dataSource === "unavailable" || !isCongressAvailable ? (
                  <span className="text-xs text-rose-400 font-mono">Unavailable</span>
                ) : (
                  congressTrades.length
                )}
              </span>
            </div>
            <div className="bg-[#090d14] px-3 py-1.5 rounded-lg border border-[#243044] text-right">
              <span className="text-[10px] text-slate-500 block uppercase">{timeframe === "ALL" ? "All-Time" : timeframe} SEC Insiders</span>
              <span className="text-base font-bold text-cyan-400 tabular-nums">
                {feedError || dataSource === "fallback" || dataSource === "unavailable" || !isSecAvailable ? (
                  <span className="text-xs text-rose-400 font-mono">Unavailable</span>
                ) : (
                  secInsiders.length
                )}
              </span>
            </div>
            <div className="bg-[#090d14] px-3 py-1.5 rounded-lg border border-[#243044] text-right">
              <span className="text-[10px] text-slate-500 block uppercase">Options Benchmark</span>
              <div className="flex items-center justify-end gap-1.5">
                <span className="text-xs sm:text-sm font-semibold text-slate-400 tabular-nums">Unavailable</span>
                <span className="text-[9px] font-mono px-1 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">Historical Reference</span>
              </div>
            </div>
          </div>
        </div>

        {/* Statutory Reporting Lag & Regulatory Disclosures */}
        <div className="bg-[#0b101b] border border-cyan-900/50 rounded-xl p-3.5 text-xs text-slate-300 flex flex-wrap items-center justify-between gap-3 shadow-md">
          <div className="space-y-1.5 max-w-4xl">
            <div className="flex items-center gap-2">
              <span className="text-cyan-400 font-bold flex items-center gap-1.5 font-mono uppercase tracking-wider text-[11px]">
                <span>⚖️</span>
                <span>Statutory Reporting Windows & Feed Disclosures</span>
              </span>
            </div>
            <p className="text-slate-400 text-[11px] leading-relaxed">
              Regulatory disclosures are legally lagged public filings, not low-latency market feeds. 
              <strong> SEC Form 4</strong> corporate insider disclosures generally must be filed within <strong>2 business days</strong> following the transaction date, subject to specific statutory exceptions. 
              <strong> Congressional Periodic Transaction Reports (PTRs)</strong> for covered transactions generally must be filed within <strong>30 days after notification</strong>, and no later than <strong>45 days after the transaction</strong> (STOCK Act, 5 U.S.C. § 13105(l)). 
              Options volume metrics reflect curated historical reference samples; dollar benchmarks are unverified and displayed as unavailable.
              Continuous automated scanner pipelines remain in a held <strong>PIPELINE_PENDING</strong> state. Feeds distinguish historical disclosures, curated static examples, verified observations, and offline states.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-[10px] font-mono">
            <span className="px-2 py-1 rounded bg-slate-800/80 text-cyan-300 border border-slate-700">SEC Form 4: Generally 2 business days</span>
            <span className="px-2 py-1 rounded bg-slate-800/80 text-cyan-300 border border-slate-700">Congressional PTR: 30d from notice / 45d maximum</span>
            <span className="px-2 py-1 rounded bg-amber-950/80 text-amber-300 border border-amber-700/60">Scanner: PIPELINE_PENDING</span>
          </div>
        </div>

        {/* TOP ACTIONABLE SMART MONEY RADAR (Curated Archive) */}
        <section aria-label="Top Smart Money Discoveries" className="space-y-2">
          <div className="flex items-center justify-between text-xs font-bold text-slate-300">
            <div className="flex items-center gap-2">
              <span className="flex items-center gap-1.5">
                <span>📚</span>
                <span>CURATED HISTORICAL SMART MONEY ARCHIVE</span>
              </span>
              <span className="px-2 py-0.5 rounded text-[10px] font-mono font-bold bg-amber-950/80 text-amber-300 border border-amber-700/60">
                ARCHIVED DISCLOSURES (AUG 2026)
              </span>
            </div>
            <span className="text-[10px] text-slate-500 uppercase tracking-wider">Historical Reference — Not Investment Advice</span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-6 gap-3">
            {actionableAssets.map((card, i) => (
              <Link
                key={i}
                href={getAssetDestinationHref(card.ticker)}
                onClick={() => trackSmartMoneyAssetClick(card.ticker, card.badge)}
                className={`${card.bg} border ${card.border} rounded-xl p-3 hover:scale-[1.02] transition-transform shadow-lg group block relative overflow-hidden`}
              >
                <div className="flex items-start justify-between gap-1">
                  <div>
                    <span className="text-base font-black text-white group-hover:text-cyan-400 font-mono tracking-tight">
                      {card.ticker}
                    </span>
                    <div className="text-[10px] text-slate-400">
                      Filed: <span className="text-emerald-400 font-bold">{card.filingDate}</span>
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="text-xs font-black text-emerald-400 tabular-nums">{card.postTradeAlpha}</div>
                    <div className="text-[9px] text-cyan-400/90 font-semibold uppercase tracking-wider">Since Filing</div>
                  </div>
                </div>
                <div className="text-[11px] text-slate-300 font-medium truncate mt-0.5">{card.name}</div>
                <div className="text-[10px] text-slate-400 truncate mt-1">{card.type}</div>
                <div className="mt-2 pt-2 border-t border-white/10 flex items-center justify-between text-[10px]">
                  <span className="text-amber-400/90 font-mono text-[9px] font-bold bg-amber-950/60 px-1.5 py-0.5 rounded border border-amber-800/40">
                    ARCHIVED
                  </span>
                  <span className="text-slate-400 group-hover:text-white">Analyze →</span>
                </div>
              </Link>
            ))}
          </div>
        </section>

        {/* 📡 SMART MONEY VS RETAIL DIVERGENCE RADAR */}
        <section aria-label="Smart Money vs Retail Divergence Radar">
          <SmartMoneyDivergenceRadar />
        </section>

        {/* Unverified Fallback Demo Fixtures Warning Banner */}
        {dataSource === "fallback" && (
          <div className="bg-amber-950/40 border border-amber-600/50 rounded-xl p-3.5 text-xs text-amber-200 flex flex-wrap items-center justify-between gap-3 shadow-md font-sans">
            <div className="space-y-1 max-w-3xl">
              <div className="flex items-center gap-2">
                <span className="text-amber-400 font-bold font-mono uppercase tracking-wider text-[11px] flex items-center gap-1.5">
                  <span>⚠️</span>
                  <span>Static Fallback Demonstration Fixtures</span>
                </span>
                <span className="px-2 py-0.5 rounded text-[10px] font-mono font-bold bg-amber-900/80 text-amber-200 border border-amber-700">
                  UNVERIFIED SAMPLE
                </span>
              </div>
              <p className="text-amber-300/80 text-[11px] leading-relaxed">
                Live regulatory feeds are currently offline. Showing local static demonstration fixtures for UI evaluation only. These sample records are not verified public filings and must not be used for investment decisions.
              </p>
            </div>
            <div className="text-[10px] font-mono text-amber-400 bg-amber-900/60 px-2.5 py-1 rounded border border-amber-800">
              PROVENANCE: STATIC_FALLBACK_FIXTURE
            </div>
          </div>
        )}

        {/* 🎛️ 3-WAY REGULATORY FEED SUB-VIEW SELECTOR */}
        <div className="flex flex-wrap items-center justify-between gap-3 bg-[#0d121c] p-2.5 rounded-xl border border-[#1e293b]">
          <div className="flex items-center space-x-1.5">
            <button
              onClick={() => setActiveTab("CONGRESS")}
              className={`flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-bold transition-colors ${
                activeTab === "CONGRESS"
                  ? "bg-purple-900/80 text-purple-200 border border-purple-600 shadow-md"
                  : "text-slate-400 hover:text-slate-200 hover:bg-[#162030]"
              }`}
            >
              <span>🏛️</span>
              <span>Capitol Hill STOCK Act ({isCongressAvailable ? congressTrades.length : "Unavailable"})</span>
            </button>

            <button
              onClick={() => setActiveTab("SEC_FORM_4")}
              className={`flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-bold transition-colors ${
                activeTab === "SEC_FORM_4"
                  ? "bg-cyan-900/80 text-cyan-200 border border-cyan-600 shadow-md"
                  : "text-slate-400 hover:text-slate-200 hover:bg-[#162030]"
              }`}
            >
              <span>🏢</span>
              <span>Corporate Insiders SEC Form 4 ({isSecAvailable ? secInsiders.length : "Unavailable"})</span>
            </button>

            <button
              onClick={() => setActiveTab("OPTIONS_FLOW")}
              className={`flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-bold transition-colors ${
                activeTab === "OPTIONS_FLOW"
                  ? "bg-amber-900/80 text-amber-200 border border-amber-600 shadow-md"
                  : "text-slate-400 hover:text-slate-200 hover:bg-[#162030]"
              }`}
            >
              <span>⚡</span>
              <span>Options Sweeps & Off-Exchange Intelligence ({isOptionsAvailable ? optionsFlow.length : "Unavailable"})</span>
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Horizon Timeframe Selector */}
            <div role="radiogroup" aria-label="Smart Money Disclosure Window" className="flex items-center bg-[#070a10] p-1 rounded-lg border border-[#243044] overflow-x-auto">
              <span className="text-[10px] text-slate-500 font-bold uppercase px-1.5 hidden sm:inline">Window:</span>
              {[
                { id: "7D", label: "⚡ 7D" },
                { id: "30D", label: "📅 30D" },
                { id: "90D", label: "🏛️ 90D" },
                { id: "180D", label: "📊 180D" },
                { id: "1Y", label: "📈 1Y" },
                { id: "ALL", label: "🌐 All" },
              ].map((tf) => (
                <button
                  key={tf.id}
                  role="radio"
                  aria-checked={timeframe === tf.id}
                  onClick={() => setTimeframe(tf.id as TimeframeOption)}
                  className={`px-2 py-1 text-[10px] sm:text-[11px] font-bold rounded transition-colors ${
                    timeframe === tf.id
                      ? "bg-cyan-500 text-slate-950 font-black shadow-sm"
                      : "text-slate-400 hover:text-slate-200 hover:bg-[#162030]"
                  }`}
                >
                  {tf.label}
                </button>
              ))}
            </div>

            <input
              type="text"
              value={filterQuery}
              onChange={(e) => setFilterQuery(e.target.value)}
              placeholder="Search ticker, politician, CEO..."
              className="bg-[#070a10] border border-[#243044] rounded-md px-3 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-cyan-500 w-36 sm:w-52"
            />
          </div>
        </div>

        {/* Dynamic Sector & Compliance Filter for Congressional Tab */}
        {activeTab === "CONGRESS" && (
          <div className="flex flex-wrap items-center justify-between gap-3 bg-[#111722]/80 p-2.5 rounded-lg border border-[#1e293b] text-xs">
            <div className="flex items-center gap-1.5 overflow-x-auto pb-0.5">
              <span className="text-[11px] text-slate-500 font-bold uppercase mr-1">Sector:</span>
              {["ALL", "Semiconductors", "Healthcare", "AI", "Defense"].map((sec) => (
                <button
                  key={sec}
                  onClick={() => setActiveSector(sec)}
                  className={`px-2.5 py-1 rounded text-[11px] font-bold transition-colors ${
                    activeSector === sec
                      ? "bg-purple-900 text-purple-200 border border-purple-500"
                      : "bg-[#090d14] text-slate-400 hover:text-slate-200 border border-[#1e293b]"
                  }`}
                >
                  {sec}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-1.5 overflow-x-auto pb-0.5">
              <span className="text-[11px] text-slate-500 font-bold uppercase mr-1">STOCK Act Latency:</span>
              {[
                { id: "ALL", label: "All Disclosures" },
                { id: "FRESH", label: "⚡ Fresh (<15d)" },
                { id: "LATE_FILER", label: "🛑 Late Filers (>45d)" },
                { id: "HIGH_ALIGN", label: "⚖️ High Alignment (≥80)" },
              ].map((c) => (
                <button
                  key={c.id}
                  onClick={() => setComplianceFilter(c.id as any)}
                  className={`px-2.5 py-1 rounded text-[11px] font-bold transition-colors ${
                    complianceFilter === c.id
                      ? "bg-cyan-900 text-cyan-200 border border-cyan-500"
                      : "bg-[#090d14] text-slate-400 hover:text-slate-200 border border-[#1e293b]"
                  }`}
                >
                  {c.label}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* TABLE RENDERING BY ACTIVE REGULATORY TAB */}
        {activeTab === "OPTIONS_FLOW" ? (
          /* TAB 1: Institutional Options Sweeps & Dark Pool Blocks */
          <div className="bg-[#111722] border border-amber-900/40 rounded-xl overflow-hidden shadow-xl">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="bg-[#090d14] border-b border-[#243044] text-[11px] text-slate-400 uppercase tracking-wider">
                    <th className="py-3 px-4">Time</th>
                    <th className="py-3 px-4">Ticker</th>
                    <th className="py-3 px-4">Type</th>
                    <th className="py-3 px-4">Strike / Exp</th>
                    <th className="py-3 px-4 text-right">Spot Price</th>
                    <th className="py-3 px-4 text-right">Premium ($)</th>
                    <th className="py-3 px-4 text-right">Vol / OI</th>
                    <th className="py-3 px-4">Conviction Tier</th>
                    <th className="py-3 px-4">Sentiment</th>
                    <th className="py-3 px-4 text-center">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1e293b]">
                  {loading ? (
                    <tr>
                      <td colSpan={10} className="py-8 text-center text-slate-500">
                        Loading curated institutional options flow and off-exchange prints...
                      </td>
                    </tr>
                  ) : (!isOptionsAvailable || feedError) ? (
                    <tr>
                      <td colSpan={10} className="py-8 text-center">
                        <div className="max-w-md mx-auto space-y-2 p-3 rounded-lg bg-[#090d14] border border-rose-900/40 font-mono">
                          <span className="text-xs text-rose-400 font-bold">⚠️ Options Reference Stream Offline</span>
                          <p className="text-[11px] text-slate-400 font-sans">
                            Options reference feed is currently unavailable. Failed feeds are not represented as zero transactions.
                          </p>
                        </div>
                      </td>
                    </tr>
                  ) : optionsFlow.length === 0 ? (
                    <tr>
                      <td colSpan={10} className="py-8 text-center text-slate-500">
                        No options flow records found matching &quot;{filterQuery}&quot;.
                      </td>
                    </tr>
                  ) : (
                    optionsFlow.map((f, idx) => (
                      <tr
                        key={idx}
                        tabIndex={0}
                        role="button"
                        aria-label={`Inspect options flow for ${f.ticker}`}
                        onClick={() => setSelectedOptions(f)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' || e.key === ' ') {
                            e.preventDefault();
                            setSelectedOptions(f);
                          }
                        }}
                        className="hover:bg-[#162030] cursor-pointer transition-colors group focus-visible:ring-1 focus-visible:ring-cyan-400 focus-visible:outline-none"
                      >
                        <td className="py-3 px-4 text-slate-400 tabular-nums">{f.time}</td>
                        <td className="py-3 px-4 font-bold text-white group-hover:text-cyan-400 transition-colors">
                          <span className="bg-[#070a10] px-2 py-0.5 rounded border border-[#243044]">
                            {f.ticker}
                          </span>
                        </td>
                        <td className="py-3 px-4">
                          <span
                            className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                              f.type.includes("CALL")
                                ? "bg-emerald-950 text-emerald-400 border border-emerald-800"
                                : f.type.includes("PUT")
                                ? "bg-rose-950 text-rose-400 border border-rose-800"
                                : "bg-purple-950 text-purple-400 border border-purple-800"
                            }`}
                          >
                            {f.type}
                          </span>
                        </td>
                        <td className="py-3 px-4">
                          <div className="font-semibold text-slate-200">{f.strike}</div>
                          <div className="text-[10px] text-slate-500">{f.expiration}</div>
                        </td>
                        <td className="py-3 px-4 text-right text-slate-300 tabular-nums">${f.spot_price.toFixed(2)}</td>
                        <td className="py-3 px-4 text-right font-bold text-amber-400 tabular-nums">{f.premium}</td>
                        <td className="py-3 px-4 text-right text-slate-300 font-semibold tabular-nums">{f.volume_oi_ratio}x</td>
                        <td className="py-3 px-4">
                          <span className="bg-amber-950 text-amber-300 border border-amber-800 px-2 py-0.5 rounded text-[10px] font-bold">
                            {f.conviction_tier || "⚡ Whale Sweep"}
                          </span>
                        </td>
                        <td className="py-3 px-4">
                          <span className="text-emerald-400 font-bold">{f.sentiment}</span>
                        </td>
                        <td className="py-3 px-4 text-center">
                          <button
                            onClick={(e) => {
                              e.stopPropagation();
                              setSelectedOptions(f);
                            }}
                            className="bg-cyan-950 hover:bg-cyan-900 text-cyan-400 border border-cyan-800 px-2.5 py-1 rounded text-[10px] font-bold transition-transform active:scale-95"
                          >
                            Inspect 🔍
                          </button>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        ) : activeTab === "SEC_FORM_4" ? (
          /* TAB 2: SEC Form 4 Corporate Insider Transactions */
          <div className="bg-[#111722] border border-cyan-900/40 rounded-xl overflow-hidden shadow-xl">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="bg-[#090d14] border-b border-[#243044] text-[11px] text-slate-400 uppercase tracking-wider">
                    <th className="py-3 px-4">Corporate Insider & Role</th>
                    <th className="py-3 px-4">Ticker</th>
                    <th className="py-3 px-4">Company</th>
                    <th className="py-3 px-4">Type</th>
                    <th className="py-3 px-4 text-right">Shares Traded</th>
                    <th className="py-3 px-4 text-right">Total Value ($)</th>
                    <th className="py-3 px-4">Filing Date</th>
                    <th className="py-3 px-4">Ownership</th>
                    <th className="py-3 px-4">Conviction Tier</th>
                    <th className="py-3 px-4 text-center">SEC EDGAR</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1e293b]">
                  {loading ? (
                    <tr>
                      <td colSpan={10} className="py-10 text-center text-slate-500">
                        Loading corporate insider filings...
                      </td>
                    </tr>
                  ) : (!isSecAvailable || feedError) ? (
                    <tr>
                      <td colSpan={10} className="py-10 text-center">
                        <div className="max-w-md mx-auto space-y-3 p-4 rounded-xl bg-[#090d14] border border-rose-900/40 font-mono">
                          <span className="inline-block px-2.5 py-1 rounded text-xs font-bold bg-rose-950 text-rose-300 border border-rose-800">
                            ⚠️ Feed Offline / Connection Failure
                          </span>
                          <p className="text-xs text-slate-300 font-sans leading-relaxed">
                            Unable to retrieve live SEC Form 4 regulatory feed. Failed or unavailable data feeds are not represented as zero verified transactions.
                          </p>
                        </div>
                      </td>
                    </tr>
                  ) : secInsiders.length === 0 ? (
                    <tr>
                      <td colSpan={10} className="py-10 text-center">
                        <div className="max-w-md mx-auto space-y-3 p-4 rounded-xl bg-[#090d14] border border-cyan-900/40 font-mono">
                          <span className="inline-block px-2.5 py-1 rounded text-xs font-bold bg-cyan-950 text-cyan-300 border border-cyan-800">
                            🏢 SEC Form 4 Disclosures
                          </span>
                          <p className="text-xs text-slate-300 font-sans leading-relaxed">
                            Zero insider filings in active {timeframe === "ALL" ? "filter" : `${timeframe} window`}.
                          </p>
                          {timeframe !== "ALL" && (data?.sec_insider_trades || []).length > 0 && (
                            <button
                              onClick={() => setTimeframe("ALL")}
                              className="px-3 py-1.5 rounded text-xs font-bold bg-cyan-900/80 hover:bg-cyan-800 text-cyan-200 border border-cyan-600 transition shadow-sm"
                            >
                              View All SEC Disclosures ({(data?.sec_insider_trades || []).length} Records) →
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  ) : (
                    secInsiders.map((s, idx) => (
                      <tr key={idx} className="hover:bg-[#162030] transition-colors group">
                        <td className="py-3 px-4">
                          <div className="font-bold text-slate-100 group-hover:text-cyan-400 transition-colors">
                            {s.insider_name}
                          </div>
                          <div className="text-[10px] text-slate-400">{s.role}</div>
                        </td>
                        <td className="py-3 px-4 font-bold text-white">
                          <span className="bg-[#070a10] px-2 py-0.5 rounded border border-[#243044]">
                            {s.ticker}
                          </span>
                        </td>
                        <td className="py-3 px-4 text-slate-300">{s.company_name}</td>
                        <td className="py-3 px-4">
                          <span className="bg-emerald-950 text-emerald-400 border border-emerald-800 px-2 py-0.5 rounded text-[10px] font-semibold">
                            {s.transaction_type}
                          </span>
                        </td>
                        <td className="py-3 px-4 text-right text-slate-300 tabular-nums">
                          {s.shares_traded.toLocaleString()}
                        </td>
                        <td className="py-3 px-4 text-right font-bold text-emerald-400 tabular-nums">
                          {s.total_value}
                        </td>
                        <td className="py-3 px-4 text-slate-400 tabular-nums">{s.filing_date}</td>
                        <td className="py-3 px-4 text-cyan-400 font-semibold">{s.direct_ownership_pct}</td>
                        <td className="py-3 px-4">
                          <span className="bg-cyan-950 text-cyan-300 border border-cyan-800 px-2 py-0.5 rounded text-[10px] font-bold">
                            {s.conviction_tier || "👑 C-Suite Buy"}
                          </span>
                        </td>
                        <td className="py-3 px-4 text-center">
                          <Link
                            href={getAssetDestinationHref(s.ticker)}
                            className="bg-cyan-950 hover:bg-cyan-900 text-cyan-300 border border-cyan-800 px-2.5 py-1 rounded text-[10px] font-bold"
                          >
                            Analyze →
                          </Link>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          /* TAB 3: US Congressional STOCK Act Portfolio Disclosures */
          <div className="bg-[#111722] border border-purple-900/40 rounded-xl overflow-hidden shadow-xl">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="bg-[#090d14] border-b border-[#243044] text-[11px] text-slate-400 uppercase tracking-wider">
                    <th className="py-3 px-4">Politician</th>
                    <th className="py-3 px-4">Chamber</th>
                    <th className="py-3 px-4">Ticker</th>
                    <th className="py-3 px-4">Asset Name & Sector</th>
                    <th className="py-3 px-4">Type</th>
                    <th className="py-3 px-4 text-right">Amount ($)</th>
                    <th className="py-3 px-4">Filing Status & Lag</th>
                    <th className="py-3 px-4 text-center">Legislative Alignment</th>
                    <th className="py-3 px-4 text-right">Effective Strength</th>
                    <th className="py-3 px-4 text-right">Return Since</th>
                    <th className="py-3 px-4 text-center">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1e293b]">
                  {loading ? (
                    <tr>
                      <td colSpan={11} className="py-8 text-center text-slate-500">
                        Loading curated STOCK Act disclosure archive...
                      </td>
                    </tr>
                  ) : (!isCongressAvailable || feedError) ? (
                    <tr>
                      <td colSpan={11} className="py-10 text-center">
                        <div className="max-w-md mx-auto space-y-3 p-4 rounded-xl bg-[#090d14] border border-rose-900/40 font-mono">
                          <span className="inline-block px-2.5 py-1 rounded text-xs font-bold bg-rose-950 text-rose-300 border border-rose-800">
                            ⚠️ Feed Offline / Connection Failure
                          </span>
                          <p className="text-xs text-slate-300 font-sans leading-relaxed">
                            Unable to retrieve live Congressional PTR regulatory feed. Failed or unavailable data feeds are not represented as zero verified transactions.
                          </p>
                        </div>
                      </td>
                    </tr>
                  ) : congressTrades.length === 0 ? (
                    <tr>
                      <td colSpan={11} className="py-10 text-center">
                        <div className="max-w-md mx-auto space-y-3 p-4 rounded-xl bg-[#090d14] border border-amber-900/40 font-mono">
                          <span className="inline-block px-2.5 py-1 rounded text-xs font-bold bg-amber-950 text-amber-300 border border-amber-800">
                            📚 Curated Historical Archive (Filing Dates: August 2026)
                          </span>
                          <p className="text-xs text-slate-300 font-sans leading-relaxed">
                            Zero filings in active {timeframe === "ALL" ? "filter" : `${timeframe} window`}. All curated STOCK Act disclosures on file are historical records from August 2026. Under ARX epistemic invariants, event dates are immutable and never rolled forward.
                          </p>
                          {timeframe !== "ALL" && (
                            <button
                              onClick={() => setTimeframe("ALL")}
                              className="px-3 py-1.5 rounded text-xs font-bold bg-purple-900/80 hover:bg-purple-800 text-purple-200 border border-purple-600 transition shadow-sm"
                            >
                              View All Archived Disclosures ({(data?.congress_trades || []).length} Records) →
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  ) : (
                    congressTrades.map((t, idx) => (
                      <tr
                        key={idx}
                        tabIndex={0}
                        role="button"
                        aria-label={`Inspect congressional disclosure for ${t.politician} - ${t.ticker}`}
                        onClick={() => setSelectedCongress(t)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' || e.key === ' ') {
                            e.preventDefault();
                            setSelectedCongress(t);
                          }
                        }}
                        className="hover:bg-[#162030] cursor-pointer transition-colors group focus-visible:ring-1 focus-visible:ring-purple-400 focus-visible:outline-none"
                      >
                        <td className="py-3 px-4 font-bold text-slate-100 group-hover:text-purple-300 transition-colors">
                          <div>{t.politician}</div>
                          {t.staleness_warning && (
                            <div className="text-[10px] text-rose-400 mt-0.5 font-normal flex items-center gap-1">
                              <span>⚠️</span>
                              <span className="truncate max-w-[200px]">{t.staleness_warning}</span>
                            </div>
                          )}
                        </td>
                        <td className="py-3 px-4">
                          <span
                            className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                              t.chamber === "Senate"
                                ? "bg-indigo-950 text-indigo-300 border border-indigo-800"
                                : "bg-purple-950 text-purple-300 border border-purple-800"
                            }`}
                          >
                            {t.chamber}
                          </span>
                        </td>
                        <td className="py-3 px-4 font-bold text-white">
                          <div className="flex items-center gap-1.5">
                            <span className="bg-[#070a10] px-2 py-0.5 rounded border border-[#243044]">
                              {t.ticker}
                            </span>
                            {(dataSource as string) === "fallback" && (
                              <span className="px-1.5 py-0.5 rounded text-[9px] font-mono font-bold bg-amber-950 text-amber-300 border border-amber-800">
                                Demo Fixture
                              </span>
                            )}
                          </div>
                        </td>
                        <td className="py-3 px-4 text-slate-300 max-w-[180px]">
                          <div className="font-semibold truncate">{t.asset_name}</div>
                          {t.sector && <div className="text-[10px] text-cyan-400 truncate">{t.sector}</div>}
                        </td>
                        <td className="py-3 px-4">
                          <span
                            className={`px-2 py-0.5 rounded text-[10px] font-semibold ${
                              t.transaction_type.includes("Purchase")
                                ? "bg-emerald-950 text-emerald-400 border border-emerald-800"
                                : "bg-rose-950 text-rose-400 border border-rose-800"
                            }`}
                          >
                            {t.transaction_type}
                          </span>
                        </td>
                        <td className="py-3 px-4 text-right font-bold text-emerald-400 tabular-nums">{t.amount_range}</td>
                        <td className="py-3 px-4">
                          <div className="tabular-nums text-slate-300 font-semibold">{t.filing_date}</div>
                          <div className="mt-0.5">
                            <span className={`px-1.5 py-0.5 rounded text-[9px] font-bold border ${
                              t.staleness_status === "LATE_FILER"
                                ? "bg-rose-950/80 text-rose-300 border-rose-800"
                                : t.staleness_status === "AGING"
                                ? "bg-amber-950/80 text-amber-300 border-amber-800"
                                : "bg-emerald-950/80 text-emerald-300 border-emerald-800"
                            }`}>
                              {t.staleness_badge || `${t.days_to_filing}d lag`}
                            </span>
                          </div>
                        </td>
                        <td className="py-3 px-4 text-center">
                          <span className={`px-2 py-0.5 rounded text-[10px] font-bold border ${
                            (t.legislative_alignment_score || 50) >= 80
                              ? "bg-purple-950/90 text-purple-300 border-purple-700"
                              : (t.legislative_alignment_score || 50) >= 65
                              ? "bg-cyan-950/90 text-cyan-300 border-cyan-700"
                              : "bg-[#162030] text-slate-400 border-[#243044]"
                          }`}>
                            {t.legislative_alignment_score || 50}/100
                          </span>
                        </td>
                        <td className="py-3 px-4 text-right tabular-nums font-bold text-slate-200">
                          <span className={t.effective_signal_strength && t.effective_signal_strength < 70 ? "text-amber-400" : "text-emerald-400"}>
                            {t.effective_signal_strength ?? t.signal_strength ?? 90}
                          </span>
                          {t.staleness_penalty ? (
                            <span className="text-[10px] text-rose-400 ml-1">(-{t.staleness_penalty})</span>
                          ) : null}
                        </td>
                        <td
                          className={`py-3 px-4 text-right font-bold tabular-nums ${
                            t.performance_since_pct >= 0 ? "text-emerald-400" : "text-rose-400"
                          }`}
                        >
                          {t.performance_since_pct >= 0 ? `+${t.performance_since_pct}%` : `${t.performance_since_pct}%`}
                        </td>
                        <td className="py-3 px-4 text-center">
                          <button
                            onClick={(e) => {
                              e.stopPropagation();
                              setSelectedCongress(t);
                            }}
                            className="bg-purple-950 hover:bg-purple-900 text-purple-300 border border-purple-800 px-2.5 py-1 rounded text-[10px] font-bold transition-transform active:scale-95"
                          >
                            Inspect 🔍
                          </button>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </main>

      {/* Forensic Interactive Detail Drawer Modal */}
      <SmartMoneyDetailModal
        congressItem={selectedCongress}
        optionsItem={selectedOptions}
        onClose={() => {
          setSelectedCongress(null);
          setSelectedOptions(null);
        }}
      />
    </div>
  );
}

export default function SmartMoneyPage() {
  return (
    <Suspense fallback={<SmartMoneySsrShell />}>
      <SmartMoneyContent />
    </Suspense>
  );
}
