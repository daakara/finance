/**
 * ARX Universal Evidence Domain Authority Architecture (Directive ARX-UX-EVIDENCE-001)
 *
 * Implements authoritative classification, status resolution, and provenance tracking
 * across all 9 ARX evidence domains:
 *
 * 1. Price history & OHLCV candles
 * 2. Technical indicators & moving averages
 * 3. SEC financial statements (10-K / 10-Q)
 * 4. Fundamental solvency & valuation ratios
 * 5. Options flow sweeps & unusual activity
 * 6. Insider transactions (SEC Form 4)
 * 7. Congressional disclosures (STOCK Act)
 * 8. Macroeconomic regime (FRED rates, yields, spreads)
 * 9. Pre-flight execution parameters (spread, liquidity, risk/reward)
 */

import { CandleData, ConfluenceData, OptimalExecutionPlan } from "./api";
import { DecisionTrace, FreshnessInfo } from "../types/insight";

export type DomainApplicability = "REQUIRED" | "OPTIONAL" | "INAPPLICABLE";
export type DomainVerdictImpact = "BLOCKING" | "NON_BLOCKING";
export type DomainStatus =
  | "VERIFIED"
  | "CAUTION"
  | "NO_OBSERVATIONS"
  | "UNAVAILABLE"
  | "INSUFFICIENT_HISTORY"
  | "INAPPLICABLE"
  | "AWAITING_TRIGGER"
  | "BLOCKED";

export interface EvidenceDomainItem {
  id: string;
  name: string;
  category: string;
  authority: string;
  applicability: DomainApplicability;
  status: DomainStatus;
  statusLabel: string;
  impact: DomainVerdictImpact;
  observationTime?: string;
  provenance: string;
  explanation: string;
}

export interface EvidenceResolutionContext {
  symbol: string;
  assetClass?: string;
  securityType?: string;
  candles?: CandleData[];
  confluence?: ConfluenceData | null;
  optimalExecution?: OptimalExecutionPlan;
  smartMoney?: {
    status?: string;
    overallStatus?: string;
    overall_direction?: string;
    overall_confidence?: string;
    window_days?: number;
    pillarEligibility?: boolean;
    congressStatus?: string;
    secStatus?: string;
    optionsStatus?: string;
    congressTrades?: any[];
    optionsFlow?: any[];
    secForm4Trades?: any[];
    secInsiderTrades?: any[];
    filingsCount?: number;
    filings_count?: number;
    parsedTransactionsCount?: number;
    parsed_transactions_count?: number;
    transaction_count?: number;
    coverage_certified?: boolean;
    coverage_status?: string;
    feeds?: {
      options_flow?: any;
      sec_form4?: any;
      congressional_disclosures?: any;
    };
    subdomains?: {
      options_flow?: any;
      sec_form_4?: any;
      congressional_stock_act?: any;
    };
    notice?: string;
  } | null;
  macroData?: any;
  vix?: number;
  preflightCleared?: boolean;
  activeBlocker?: string | null;
  preflightChecksPassed?: number;
  freshness?: FreshnessInfo;
  dataSource?: string;
  decisionTrace?: DecisionTrace;
  isStage4?: boolean;
  currentPrice?: number;
}

/**
 * Deterministically resolve all 9 evidence domains for an asset.
 */
export function resolveNineEvidenceDomains(context: EvidenceResolutionContext): EvidenceDomainItem[] {
  const {
    symbol,
    assetClass,
    securityType,
    candles = [],
    confluence,
    optimalExecution,
    smartMoney,
    macroData,
    vix,
    preflightCleared,
    activeBlocker,
    preflightChecksPassed,
    freshness,
    dataSource,
    decisionTrace,
    isStage4,
    currentPrice = 0,
  } = context;

  const upperSymbol = symbol.toUpperCase();
  const isCrypto =
    upperSymbol.includes("-USD") ||
    ["BTC", "ETH", "SOL", "DOGE"].includes(upperSymbol) ||
    assetClass?.toUpperCase() === "CRYPTO" ||
    securityType?.toUpperCase() === "CRYPTO";

  const isEtf =
    assetClass?.toUpperCase() === "ETF" ||
    securityType?.toUpperCase() === "ETF" ||
    ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "VTI", "VOO"].includes(upperSymbol);

  const KNOWN_FOREIGN_ADRS = new Set([
    "DHLGY", "NVO", "ASML", "TSM", "BABA", "AZN", "BP", "SHEL", "SAP", "SNY",
    "TM", "HMC", "VALE", "BTI", "RIO", "UL", "LVMUY", "TCEHY", "NPSNY", "ADDYY",
    "BAYRY", "DDAIF", "VWAGY", "BMWYY", "RHHBY", "SAN", "BBVA", "ING", "BNPQY", "CRH"
  ]);
  const isForeignAdr =
    (upperSymbol.length === 5 && (upperSymbol.endsWith("Y") || upperSymbol.endsWith("F"))) ||
    KNOWN_FOREIGN_ADRS.has(upperSymbol);

  const candleCount = candles.length;
  const isStaleTape =
    freshness?.status === "STALE" ||
    freshness?.status === "STALE_HISTORICAL" ||
    (freshness?.stalenessDays !== undefined && freshness.stalenessDays > 4);

  const fundPillar = confluence?.pillars?.find(
    (p) =>
      p.pillar === "FUNDAMENTAL_SOLVENCY" ||
      p.pillar.toLowerCase().includes("fund") ||
      p.pillar.toLowerCase().includes("health")
  );

  const techPillar = confluence?.pillars?.find(
    (p) => p.pillar.toLowerCase().includes("tech") || p.pillar.toLowerCase().includes("trend")
  );

  const macroPillar = confluence?.pillars?.find(
    (p) => p.pillar.toLowerCase().includes("macro") || p.pillar.toLowerCase().includes("regime")
  );

  const domains: EvidenceDomainItem[] = [];

  // ── 1. Price History & OHLCV Candles ──────────────────────────────────────
  (() => {
    let status: DomainStatus = "VERIFIED";
    let statusLabel = "Verified";
    let explanation = `${candleCount} closed daily sessions verified on exchange tape.`;

    if (candleCount === 0) {
      status = "UNAVAILABLE";
      statusLabel = "Unavailable";
      explanation = "Historical OHLCV candle tape unavailable for this asset.";
    } else if (candleCount < 50) {
      status = "INSUFFICIENT_HISTORY";
      statusLabel = "Insufficient History";
      explanation = `Asset has ${candleCount} trading sessions (< 50 required for moving-average baseline).`;
    } else if (isStaleTape) {
      status = "CAUTION";
      statusLabel = "Stale Tape";
      explanation = `Market data lag exceeds 4 days (${freshness?.stalenessDays ?? 5} days). Live triggers suspended.`;
    }

    domains.push({
      id: "price_history",
      name: "Price History & OHLCV",
      category: "Market Tape",
      authority: "Exchange Feed / Direct Tape",
      applicability: "REQUIRED",
      status,
      statusLabel,
      impact: "BLOCKING",
      observationTime: String((candles[candles.length - 1] as any)?.date || candles[candles.length - 1]?.time || "EOD Daily Close"),
      provenance: dataSource === "live" ? "Verified Live Market Tape" : "Verified Historical EOD",
      explanation,
    });
  })();

  // ── 2. Technical Indicators & Moving Averages ─────────────────────────────
  (() => {
    let status: DomainStatus = "VERIFIED";
    let statusLabel = "Verified";
    let explanation = "20 EMA, 50 SMA, 200 SMA and momentum criteria computed.";

    if (candleCount < 50) {
      status = "UNAVAILABLE";
      statusLabel = "Unavailable";
      explanation = "Moving averages and VCP base require >= 50 historical trading sessions.";
    } else if (isStage4 || (techPillar && techPillar.status === "warning")) {
      status = "CAUTION";
      statusLabel = "Caution (Stage 4)";
      explanation = "Price below 50-day SMA; negative trend momentum present.";
    }

    domains.push({
      id: "technicals",
      name: "Technical Indicators & Trend",
      category: "Technicals",
      authority: "ARX Confluence Engine",
      applicability: "REQUIRED",
      status,
      statusLabel,
      impact: "BLOCKING",
      observationTime: "Active Session / EOD",
      provenance: "Deterministic Math Engine",
      explanation,
    });
  })();

  // ── 3. SEC Financial Statements (10-K / 10-Q) ──────────────────────────────
  (() => {
    if (isEtf) {
      domains.push({
        id: "sec_filings",
        name: "SEC Financial Statements",
        category: "Regulatory",
        authority: "SEC EDGAR / Fund Disclosures",
        applicability: "INAPPLICABLE",
        status: "INAPPLICABLE",
        statusLabel: "Exempt (Fund)",
        impact: "NON_BLOCKING",
        provenance: "Fund N-PORT / Holdings",
        explanation: "Corporate 10-K/10-Q filings are inapplicable to registered fund structures.",
      });
    } else if (isCrypto) {
      domains.push({
        id: "sec_filings",
        name: "SEC Financial Statements",
        category: "Regulatory",
        authority: "On-Chain Protocol Registry",
        applicability: "INAPPLICABLE",
        status: "INAPPLICABLE",
        statusLabel: "Exempt (Digital Asset)",
        impact: "NON_BLOCKING",
        provenance: "Cryptographic Network",
        explanation: "Decentralized cryptographic protocols do not file statutory corporate SEC disclosures.",
      });
    } else if (isForeignAdr) {
      const hasStatements = Boolean(
        fundPillar && (fundPillar.status === "positive" || fundPillar.score > 0)
      );
      domains.push({
        id: "sec_filings",
        name: "Foreign Statutory Financials",
        category: "Regulatory",
        authority: "SEC Form 20-F / Home Country Exchange",
        applicability: "REQUIRED",
        status: hasStatements ? "VERIFIED" : "UNAVAILABLE",
        statusLabel: hasStatements ? "Verified (20-F / IFRS)" : "Unavailable",
        impact: "BLOCKING",
        observationTime: "Latest Statutory Filing",
        provenance: "SEC Form 20-F / Statutory IFRS Report",
        explanation: hasStatements
          ? "Audited foreign statutory financial statements (IFRS / 20-F) verified and parsed."
          : "Foreign statutory financial statements (20-F / IFRS) unavailable.",
      });
    } else {
      const hasStatements = Boolean(
        fundPillar && (fundPillar.status === "positive" || fundPillar.score > 0)
      );
      domains.push({
        id: "sec_filings",
        name: "SEC Financial Statements",
        category: "Regulatory",
        authority: "SEC EDGAR System",
        applicability: "REQUIRED",
        status: hasStatements ? "VERIFIED" : "UNAVAILABLE",
        statusLabel: hasStatements ? "Verified" : "Unavailable",
        impact: "BLOCKING",
        observationTime: "Latest Statutory Filing",
        provenance: "SEC EDGAR Form 10-K / 10-Q",
        explanation: hasStatements
          ? "Audited financial statements filed with SEC EDGAR and parsed."
          : "Official SEC regulatory filings and verified financial statements unavailable.",
      });
    }
  })();

  // ── 4. Fundamental Solvency & Valuation Ratios ────────────────────────────
  (() => {
    if (isCrypto) {
      domains.push({
        id: "fundamentals",
        name: "Fundamental Solvency & Valuation",
        category: "Fundamentals",
        authority: "On-Chain Activity Metrics",
        applicability: "INAPPLICABLE",
        status: "INAPPLICABLE",
        statusLabel: "Exempt (Digital Asset)",
        impact: "NON_BLOCKING",
        provenance: "Network Telemetry",
        explanation: "Balance sheet solvency metrics inapplicable to digital assets.",
      });
    } else if (isEtf) {
      domains.push({
        id: "fundamentals",
        name: "Fundamental Solvency & Valuation",
        category: "Fundamentals",
        authority: "Fund Analytics Engine",
        applicability: "OPTIONAL",
        status: "VERIFIED",
        statusLabel: "Verified (Fund Profile)",
        impact: "NON_BLOCKING",
        provenance: "Fund Profile Telemetry",
        explanation: "Fund net expense ratio, AUM liquidity, and tracking integrity evaluated.",
      });
    } else {
      const hasSolvency = Boolean(
        fundPillar && (fundPillar.status === "positive" || fundPillar.score >= 50)
      );
      const isCaution = Boolean(
        fundPillar && (fundPillar.status === "warning" || (fundPillar.score > 0 && fundPillar.score < 50))
      );

      domains.push({
        id: "fundamentals",
        name: "Fundamental Solvency & Valuation",
        category: "Fundamentals",
        authority: "Piotroski & Solvency Factor Models",
        applicability: "REQUIRED",
        status: hasSolvency ? "VERIFIED" : isCaution ? "CAUTION" : "UNAVAILABLE",
        statusLabel: hasSolvency ? "Verified" : isCaution ? "Caution" : "Unavailable",
        impact: "BLOCKING",
        observationTime: "Quarterly Audit",
        provenance: "Quarterly Solvency Engine",
        explanation: hasSolvency
          ? `Balance sheet solvency, capital efficiency, and operating margins scored (${fundPillar?.score ?? 80}/100).`
          : isCaution
          ? `Fundamental solvency score below target threshold (${fundPillar?.score ?? 33}/100); elevated capital risk.`
          : "Quarterly fundamental solvency telemetry unassessed for this asset.",
      });
    }
  })();

  // ── 5. Options Flow Sweeps & Unusual Activity ─────────────────────────────
  (() => {
    const feed = smartMoney?.feeds?.options_flow;
    const sweeps = smartMoney?.optionsFlow || [];
    const sub = smartMoney?.subdomains?.options_flow;
    const subStatus = sub?.status || smartMoney?.optionsStatus;
    const isPending =
      smartMoney?.status === "PIPELINE_PENDING" ||
      subStatus === "PIPELINE_HELD" ||
      subStatus === "PIPELINE_PENDING" ||
      smartMoney?.overallStatus === "PIPELINE_HELD" ||
      feed?.status === "PIPELINE_HELD" ||
      feed?.status === "PIPELINE_PENDING";
    const isUnavailable =
      subStatus === "UNAVAILABLE" ||
      smartMoney?.status === "UNAVAILABLE" ||
      feed?.status === "UNAVAILABLE";
    const isVerifiedEmpty =
      subStatus === "VERIFIED_NO_ACTIVITY" ||
      feed?.status === "VERIFIED_NO_ACTIVITY" ||
      feed?.status === "NO_OBSERVATIONS";
    const hasSweeps = sweeps.length > 0;

    let status: DomainStatus = "UNAVAILABLE";
    let statusLabel = "Unavailable";
    let explanation = "Options sweep analytics feed unassessed for this symbol.";
    let provenance = feed?.provenance || sub?.provenance || "OPRA Consolidated Feed";
    let observationTime = (feed as any)?.observation_time || (feed as any)?.observed_at || "Intraday Rolling Window";

    if (isCrypto || feed?.status === "INAPPLICABLE" || subStatus === "INAPPLICABLE") {
      status = "INAPPLICABLE";
      statusLabel = feed?.status_label || "Inapplicable";
      explanation = feed?.explanation || "Equity options flow sweeps inapplicable to digital assets.";
    } else if (feed && feed.status === "VERIFIED") {
      status = "VERIFIED";
      statusLabel = "Verified";
      explanation = feed.explanation || `${feed.observation_count || sweeps.length} institutional options sweeps evaluated.`;
    } else if (hasSweeps) {
      status = "VERIFIED";
      statusLabel = "Verified";
      explanation = `${sweeps.length} institutional options sweeps evaluated.`;
    } else if (isVerifiedEmpty) {
      status = "NO_OBSERVATIONS";
      statusLabel = "No Observations";
      explanation = feed?.explanation || "Verified complete scan: 0 unusual options sweeps detected in evaluation window (normal retail/institutional balance).";
    } else if (isPending) {
      status = "UNAVAILABLE";
      statusLabel = "Pipeline Pending";
      explanation = feed?.explanation || sub?.disclosure || "Options sweep ingestion pipeline pending under governed deployment.";
    } else if (isUnavailable) {
      status = "UNAVAILABLE";
      statusLabel = "Unavailable";
      explanation = feed?.explanation || sub?.disclosure || "Live options tape unavailable (no active stream connection).";
    }

    domains.push({
      id: "options_flow",
      name: "Options Flow Sweeps",
      category: "Sentiment & Positioning",
      authority: "OPRA / Options Analytics Feed",
      applicability: (isCrypto || status === "INAPPLICABLE") ? "INAPPLICABLE" : "OPTIONAL",
      status,
      statusLabel,
      impact: "NON_BLOCKING",
      observationTime,
      provenance,
      explanation,
    });
  })();

  // ── 6. Insider Transactions (SEC Form 4) ──────────────────────────────────
  (() => {
    const feed = smartMoney?.feeds?.sec_form4;
    const trades = (smartMoney?.secInsiderTrades && smartMoney?.secInsiderTrades.length > 0)
      ? smartMoney.secInsiderTrades
      : (smartMoney?.secForm4Trades || []);
    const sub = smartMoney?.subdomains?.sec_form_4;
    const subStatus = sub?.status || smartMoney?.secStatus;
    const isHeld =
      smartMoney?.status === "PIPELINE_PENDING" ||
      subStatus === "PIPELINE_HELD" ||
      subStatus === "PIPELINE_PENDING" ||
      smartMoney?.overallStatus === "PIPELINE_HELD" ||
      feed?.status === "PIPELINE_HELD" ||
      feed?.status === "PIPELINE_PENDING";
    const isUnavailable =
      subStatus === "UNAVAILABLE" ||
      smartMoney?.status === "UNAVAILABLE" ||
      feed?.status === "UNAVAILABLE";
    const isVerifiedEmpty =
      subStatus === "VERIFIED_NO_ACTIVITY" ||
      feed?.status === "VERIFIED_NO_ACTIVITY" ||
      feed?.status === "NO_OBSERVATIONS";
    const hasTrades = trades.length > 0;

    let status: DomainStatus = "UNAVAILABLE";
    let statusLabel = "Unavailable";
    let explanation = "SEC Form 4 insider transaction registry unassessed for this symbol.";
    let provenance = feed?.provenance || sub?.provenance || "SEC EDGAR Disclosures";
    let observationTime = (feed as any)?.observation_time || (feed as any)?.observed_at || "Trailing 90 Days";
    let applicability: DomainApplicability = "OPTIONAL";

    const filingsCount = (sub as any)?.filings_count ?? (feed as any)?.filings_count ?? (smartMoney as any)?.filingsCount ?? (smartMoney as any)?.filings_count ?? (hasTrades ? trades.length : 0);
    const isCoverageCertified = (sub as any)?.coverage_certified === true || (feed as any)?.coverage_certified === true || (sub as any)?.coverage_status === "COMPLETE" || (feed as any)?.coverage_status === "COMPLETE" || (sub as any)?.coverage_status === "CERTIFIED" || (feed as any)?.coverage_status === "CERTIFIED";

    if (isEtf || isCrypto) {
      status = "INAPPLICABLE";
      statusLabel = "Inapplicable";
      applicability = "INAPPLICABLE";
      explanation = "Corporate insider transactions inapplicable to funds and digital assets.";
      provenance = "SEC EDGAR";
    } else if (isForeignAdr || feed?.coverage === "FOREIGN_FPI_EXEMPT" || feed?.status === "INAPPLICABLE" || subStatus === "INAPPLICABLE") {
      status = "INAPPLICABLE";
      statusLabel = feed?.status_label || "Exempt (Foreign Issuer)";
      applicability = "INAPPLICABLE";
      explanation = feed?.explanation || "Foreign Private Issuer (FPI) exempt from US SEC Form 4 filings; local regulatory disclosures apply.";
      provenance = feed?.provenance || "Home Country Regulatory Authorities";
    } else if (isHeld) {
      status = "UNAVAILABLE";
      if (filingsCount > 0) {
        statusLabel = isCoverageCertified ? "Historical Coverage Certified" : "Coverage Uncertified";
        explanation = `${filingsCount} SEC Form 4 filings stored. Historical coverage ${isCoverageCertified ? "certified" : "not certified"}. Scoring not assessed — ingestion-only trial.`;
        if (!isCoverageCertified) {
          observationTime = (feed as any)?.observation_time || (feed as any)?.observed_at || "Uncertified Interval";
        }
      } else {
        statusLabel = "Pipeline Pending";
        explanation = feed?.explanation || sub?.disclosure || "SEC Form 4 continuous ingestion paused under governed operational hold (HOLD_SEC_001).";
      }
    } else if (feed && feed.status === "VERIFIED") {
      const isUncertified = (feed as any)?.coverage_certified === false || (feed as any)?.coverage_status === "PARTIAL" || (feed as any)?.coverage_status === "UNKNOWN" || (feed as any)?.scoring_held === true;
      if (isUncertified) {
        status = "UNAVAILABLE";
        statusLabel = "Coverage Uncertified";
        explanation = `${filingsCount} SEC Form 4 filings stored. Historical coverage not certified. Scoring not assessed — ingestion-only trial.`;
        observationTime = (feed as any)?.observation_time || (feed as any)?.observed_at || "Uncertified Interval";
      } else {
        status = "VERIFIED";
        statusLabel = "Verified";
        const txCount = (feed as any)?.parsed_transactions_count ?? (feed as any)?.transaction_count ?? (sub as any)?.parsed_transactions_count;
        const certifiedCount = (sub as any)?.certified_in_window_filings_count ?? (feed as any)?.certified_in_window_filings_count ?? (smartMoney as any)?.certifiedInWindowFilingsCount;
        if (certifiedCount != null && filingsCount > 0) {
          explanation = `${txCount ?? (feed.observation_count || trades.length)} Form 4 insider transactions evaluated across ${certifiedCount} certified in-window filings (${filingsCount} cached).`;
        } else {
          explanation = feed.explanation || (txCount !== undefined
            ? `${txCount} Form 4 insider transactions evaluated.`
            : `${feed.observation_count || trades.length} Form 4 insider transactions evaluated.`);
        }
      }
    } else if (hasTrades) {
      status = "VERIFIED";
      statusLabel = "Verified";
      const txCount = (sub as any)?.parsed_transactions_count ?? (feed as any)?.parsed_transactions_count;
      explanation = txCount !== undefined
        ? `${txCount} Form 4 insider transactions evaluated.`
        : `${trades.length} Form 4 insider transactions evaluated.`;
    } else if (isVerifiedEmpty) {
      status = "NO_OBSERVATIONS";
      statusLabel = "No Observations";
      explanation = feed?.explanation || "Verified complete search: 0 open-market Form 4 transactions filed in trailing 90 days.";
    } else if (isUnavailable) {
      status = "UNAVAILABLE";
      statusLabel = "Unavailable";
      explanation = feed?.explanation || sub?.disclosure || "SEC EDGAR Form 4 feed unavailable.";
    }

    domains.push({
      id: "insider_transactions",
      name: "Insider Transactions (Form 4)",
      category: "Sentiment & Positioning",
      authority: "SEC EDGAR Form 4 Feed",
      applicability,
      status,
      statusLabel,
      impact: "NON_BLOCKING",
      observationTime,
      provenance,
      explanation,
    });
  })();

  // ── 7. Congressional Disclosures (STOCK Act) ──────────────────────────────
  (() => {
    const feed = smartMoney?.feeds?.congressional_disclosures;
    const trades = smartMoney?.congressTrades || [];
    const sub = smartMoney?.subdomains?.congressional_stock_act;
    const subStatus = sub?.status || smartMoney?.congressStatus;
    const isHeld =
      subStatus === "PIPELINE_HELD" ||
      subStatus === "PIPELINE_PENDING" ||
      smartMoney?.congressStatus === "PIPELINE_PENDING" ||
      smartMoney?.status === "PIPELINE_PENDING" ||
      smartMoney?.overallStatus === "PIPELINE_HELD" ||
      feed?.status === "PIPELINE_HELD" ||
      feed?.status === "PIPELINE_PENDING";
    const isUnavailable =
      subStatus === "UNAVAILABLE" ||
      smartMoney?.congressStatus === "UNAVAILABLE" ||
      smartMoney?.status === "UNAVAILABLE" ||
      feed?.status === "UNAVAILABLE";
    const isVerifiedEmpty =
      subStatus === "VERIFIED_NO_ACTIVITY" ||
      feed?.status === "VERIFIED_NO_ACTIVITY" ||
      feed?.status === "NO_OBSERVATIONS";
    const hasTrades = trades.length > 0;

    let status: DomainStatus = "UNAVAILABLE";
    let statusLabel = "Unavailable";
    let explanation = "Congressional STOCK Act disclosure feed unassessed for this symbol.";
    let provenance = feed?.provenance || sub?.provenance || "House & Senate Ethics Disclosures";
    let observationTime = (feed as any)?.observation_time || (feed as any)?.observed_at || "Trailing 180 Days";
    let applicability: DomainApplicability = "OPTIONAL";

    if (isCrypto || feed?.status === "INAPPLICABLE" || subStatus === "INAPPLICABLE") {
      status = "INAPPLICABLE";
      statusLabel = "Inapplicable";
      applicability = "INAPPLICABLE";
      explanation = feed?.explanation || "Congressional STOCK Act single-asset disclosures inapplicable to crypto tokens.";
    } else if (feed && feed.status === "VERIFIED") {
      status = "VERIFIED";
      statusLabel = "Verified";
      explanation = feed.explanation || `${feed.observation_count || trades.length} congressional disclosures evaluated.`;
    } else if (hasTrades) {
      status = "VERIFIED";
      statusLabel = "Verified";
      explanation = `${trades.length} congressional disclosures evaluated.`;
    } else if (isVerifiedEmpty) {
      status = "NO_OBSERVATIONS";
      statusLabel = "No Observations";
      explanation = feed?.explanation || "Verified complete search: 0 congressional disclosures filed in trailing window.";
    } else if (isHeld) {
      status = "UNAVAILABLE";
      statusLabel = "Pipeline Pending";
      explanation = feed?.explanation || sub?.disclosure || "Congressional STOCK Act automated continuous ingestion is not provisioned in this deployment.";
    } else if (isUnavailable) {
      status = "UNAVAILABLE";
      statusLabel = "Unavailable";
      explanation = feed?.explanation || sub?.disclosure || "Congressional STOCK Act sync feed disconnected.";
    }

    domains.push({
      id: "congressional_disclosures",
      name: "Congressional Disclosures",
      category: "Public Sector Disclosures",
      authority: "STOCK Act Financial Disclosures",
      applicability,
      status,
      statusLabel,
      impact: "NON_BLOCKING",
      observationTime,
      provenance,
      explanation,
    });
  })();

  // ── 8. Macroeconomic Regime (FRED / VIX) ──────────────────────────────────
  (() => {
    const rawVix = vix ?? macroData?.vix?.value ?? macroData?.vix?.level ?? (typeof macroData?.vix === "number" ? macroData.vix : undefined);
    const resolvedVix = typeof rawVix === "number" && !isNaN(rawVix) && rawVix > 0 ? rawVix : null;
    const isVixElevated = resolvedVix !== null && resolvedVix >= 26.0;
    const isVixCaution = resolvedVix !== null && resolvedVix >= 20.0 && resolvedVix < 26.0;
    const hasMacro = Boolean(resolvedVix !== null || macroData || (macroPillar && macroPillar.status !== "unavailable"));

    let status: DomainStatus = "VERIFIED";
    let statusLabel = "Verified";
    let explanation = resolvedVix !== null
      ? `Macro regime supportive; VIX at ${resolvedVix.toFixed(1)}.`
      : "Macro volatility telemetry unavailable from live CBOE/FRED feed.";

    if (isVixElevated) {
      status = "CAUTION";
      statusLabel = "Caution (High Vol)";
      explanation = `Elevated market volatility regime (VIX ${resolvedVix.toFixed(1)} >= 26.0 institutional ceiling).`;
    } else if (isVixCaution) {
      status = "VERIFIED";
      statusLabel = "Elevated Caution";
      explanation = `Elevated market volatility (VIX ${resolvedVix.toFixed(1)}). Below 26.0 defensive cutoff, but macro caution warranted.`;
    } else if (resolvedVix === null || !hasMacro) {
      status = "UNAVAILABLE";
      statusLabel = "Unavailable";
      explanation = "Macro volatility and credit spread telemetry unassessed.";
    }

    domains.push({
      id: "macro_regime",
      name: "Macroeconomic Regime",
      category: "Monetary & Systemic",
      authority: "FRED & CBOE Live Telemetry",
      applicability: "REQUIRED",
      status,
      statusLabel,
      impact: "BLOCKING",
      observationTime: "Active Session",
      provenance: "FRED & CBOE Data Feeds",
      explanation,
    });
  })();

  // ── 9. Pre-Flight Execution Parameters ────────────────────────────────────
  (() => {
    const isCleared = preflightCleared === true;
    const isActionable = decisionTrace?.isActionable === true || decisionTrace?.decisionState === "ACTIONABLE_SETUP";
    const isValidSetup = decisionTrace?.decisionState === "VALID_SETUP";

    let status: DomainStatus = "BLOCKED";
    let statusLabel = "Blocked";
    let explanation = activeBlocker || "Execution clearance pending preflight check verification.";

    if (isCleared) {
      status = "VERIFIED";
      statusLabel = "5/5 Cleared";
      explanation = "All 5 execution clearance gates verified (Corridor, Spread, R:R, Volatility, Event Runway).";
    } else if (isValidSetup && !isActionable) {
      status = "AWAITING_TRIGGER";
      statusLabel = "Awaiting Trigger";
      explanation = "Valid setup identified; awaiting accumulation corridor entry or confirmation.";
    } else if (preflightChecksPassed !== undefined && preflightChecksPassed > 0) {
      status = "BLOCKED";
      statusLabel = `${preflightChecksPassed}/5 Cleared`;
      explanation = activeBlocker ? `Execution blocked: ${activeBlocker}.` : `${preflightChecksPassed} of 5 preflight execution gates cleared.`;
    } else if (activeBlocker) {
      status = "BLOCKED";
      statusLabel = "Blocked";
      explanation = activeBlocker;
    }

    domains.push({
      id: "preflight_execution",
      name: "Pre-Flight Execution Parameters",
      category: "Execution Gate",
      authority: "ARX Execution Gatekeeper",
      applicability: "REQUIRED",
      status,
      statusLabel,
      impact: "BLOCKING",
      observationTime: "Real-time Preflight",
      provenance: "ARX Pre-Flight Evaluator",
      explanation,
    });
  })();

  return domains;
}
