"use client";

import { persistMarketSnapshot, getPersistedMarketSnapshot, slicePersistedCandles } from "./marketDatabase";
import { MASTER_ASSET_CATALOG } from "./masterCatalog";
import { DecisionTrace, FreshnessInfo } from "../types/insight";
import type { TradeSetupSpec } from "./simulation/governorSizingEngine";
import type { TradeFillInput, TradeExitInput, TradeCloseInput } from "./tradeLifecycle";
import type { CanonicalInstrumentEnvelope } from "./assetTypeUtils";

export type { CanonicalInstrumentEnvelope };

const DEFAULT_ORIGIN_API_URL = "https://web-production-e370b.up.railway.app/api/v1";
const RAW_API_URL = process.env.NEXT_PUBLIC_API_URL || DEFAULT_ORIGIN_API_URL;

/**
 * Determines whether the current browser host is a verified Cloudflare Pages deployment
 * of ARX Terminal (canonical arxterminal.com, www.arxterminal.com, or the official
 * finance-xp8.pages.dev project domain and its deployment-preview subdomains).
 */
export function isCloudflarePagesHost(hostname: string): boolean {
  if (!hostname) return false;
  if (hostname === "arxterminal.com" || hostname === "www.arxterminal.com") {
    return true;
  }
  if (hostname === "finance-xp8.pages.dev" || hostname.endsWith(".finance-xp8.pages.dev")) {
    return true;
  }
  return false;
}

export function isLocalPreviewHost(hostname?: string | null): boolean {
  if (!hostname) return false;
  return hostname === "localhost" || hostname === "127.0.0.1" || hostname === "0.0.0.0";
}

export function getApiBaseUrl(): string {
  // In Cloudflare-hosted browser environments (canonical domain or official finance-xp8.pages.dev preview deployments),
  // route through same-origin Cloudflare edge proxy (/api/backend) to shield the origin and satisfy Content Security Policy.
  if (typeof window !== "undefined") {
    if (isCloudflarePagesHost(window.location.hostname)) {
      return "/api/backend";
    }
    // Local development and preview environment: route same-origin to local preview backend
    if (isLocalPreviewHost(window.location.hostname)) {
      return "/api/v1";
    }
  }
  return RAW_API_URL.endsWith("/api/v1")
    ? RAW_API_URL
    : `${RAW_API_URL.replace(/\/+$/, "")}/api/v1`;
}

export const API_BASE_URL = RAW_API_URL.endsWith("/api/v1")
  ? RAW_API_URL
  : `${RAW_API_URL.replace(/\/+$/, "")}/api/v1`;

import {
  getObservabilityHeaders,
  type CorrelationOperation,
  createCorrelationOperation,
} from "./observability/correlation";

export type { CorrelationOperation };
export { createCorrelationOperation };

// Shared secure request headers — X-API-Key is injected at build time from env var.
// Observability correlation headers (X-Request-ID, X-Correlation-ID, X-Client-Version)
// are injected dynamically per request.
const ARX_API_KEY = process.env.NEXT_PUBLIC_ARX_API_KEY || "";

export function getArxApiHeaders(
  operationOrId?: CorrelationOperation | string
): Record<string, string> {
  const base: Record<string, string> = { "Content-Type": "application/json" };
  if (ARX_API_KEY) {
    base["X-API-Key"] = ARX_API_KEY;
  }
  return {
    ...base,
    ...getObservabilityHeaders(operationOrId),
  };
}

export const ARX_API_HEADERS: Record<string, string> = new Proxy({} as Record<string, string>, {
  get: (_target, prop: string | symbol) => {
    if (typeof prop === "string") {
      return getArxApiHeaders()[prop];
    }
    return undefined;
  },
  ownKeys: () => Object.keys(getArxApiHeaders()),
  getOwnPropertyDescriptor: (_target, prop: string | symbol) => {
    if (typeof prop === "string") {
      const headers = getArxApiHeaders();
      if (prop in headers) {
        return { value: headers[prop], writable: false, enumerable: true, configurable: true };
      }
    }
    return undefined;
  },
  has: (_target, prop: string | symbol) => {
    if (typeof prop === "string") {
      return prop in getArxApiHeaders();
    }
    return false;
  },
});


export interface CandleData {
  time: string | number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume?: number;
}

export interface TechnicalIndicators {
  vwap?: number | null;
  rsi_14?: number;
  ema_20?: number | null;
  atr_14?: number | null;
}

export interface AssetFactorScores {
  growthScore?: number | null;
  qualityScore?: number | null;
  valuationScore?: number | null;
  momentumScore?: number | null;
  tailRiskScore?: number | null;
  compositeFactorScore?: number | null;
  verdict?: string;
  piotroskiFScore?: number | null;
}

export type AssetDNAScores = AssetFactorScores;

export interface MacroDifficultyRating {
  rating: number;
  regime: string;
  interestRateImpact: string;
  inflationImpact: string;
  yield_curve_spread?: number;
  fed_funds_rate?: number;
  credit_spread_oas?: number;
  cpi_yoy?: number;
}

export interface ExpectedReturnForecast {
  p10Pessimistic: number;
  p50Expected: number;
  p90Optimistic: number;
  annualizedVolatility: number;
  forecastHorizonDays: number;
}

export interface ThematicPrior {
  source: string;
  evidenceType: string;
  isStaticPrior?: boolean;
  isLiveObservation?: boolean;
  description?: string;
  thesis?: string;
  catalyst?: string;
}

export interface FactorEvidenceItem {
  name: string;
  value: number | null;
  evidenceType: string;
  quality: string;
  source: string;
  asOf?: string | null;
  required: boolean;
}

export interface TraderArchetypeItem {
  name: string;
  archetype: string;
  alignmentScore?: number | null;
  evidenceStatus?: string;
  weight?: number;
  stance?: string;
  timeframe?: string;
  core_metric?: string;
  signal_summary?: string;
  status?: string;
  thesis?: string;
  catalyst?: string;
  thematicPrior?: ThematicPrior | null;
  factorEvidence?: Record<string, FactorEvidenceItem>;
}

export interface TraderArchetypeConsensus {
  consensusScore?: number | null;
  verdict?: string;
  dominant_archetype?: string;
  bullish_archetype_count?: number;
  bearish_archetype_count?: number;
  neutral_archetype_count?: number;
  macro_alignment?: string;
  availableCount?: number;
  unavailableCount?: number;
  coverageRatio?: number;
  archetypes: TraderArchetypeItem[];
}

export interface SelfHealingAudit {
  auditStatus: string;
  accuracyScore?: number | null;
  hitRatePct?: number | null;
  rmsePct?: number | null;
  varBreachRatePct?: number | null;
  varBreachStatus?: string;
  autoCalibrationAdjustments?: string;
  confidenceInterval?: string;
}

export interface MarketGraphNode {
  name: string;
  link: string;
  impact: string;
}

export type MarketGraphData = MarketGraphReport;
export interface MarketGraphReport {
  rootNode: string;
  topology: {
    upstream: MarketGraphNode[];
    downstream: MarketGraphNode[];
    macro: MarketGraphNode[];
    peers: MarketGraphNode[];
  };
  systemicContagionRisk: string;
}

export interface CatalystMilestone {
  date: string;
  event: string;
  impact: string;
  source?: string;
  results_release_time_et?: string | null;
  conference_call_time_et?: string | null;
}

export interface MultiYearForecastItem {
  year: number | string;
  revenue_billions: number;
  net_margin_pct: number;
  projected_eps: number;
  implied_target: number;
}

export interface CatalystEvent {
  event: string;
  expectedDate: string;
  category: string;
  confidenceTier: string;
  volatilityImpact: string;
  impliedMovePct: number;
  primaryMetric: string;
}

export type CorporateEventType = 
  | "EARNINGS_ANNOUNCEMENT"
  | "CONFERENCE_CALL"
  | "DIVIDEND_EX_DATE"
  | "STOCK_SPLIT"
  | "SHAREHOLDER_MEETING";

export type EventCoverageStatus = 
  | "CONFIRMED_UPCOMING"
  | "ESTIMATED_UPCOMING"
  | "COVERED"
  | "ELAPSED_RECENT"
  | "DATA_UNAVAILABLE"
  | "UNVERIFIED"
  | "STALE";

export type ConfirmationStatus = "CONFIRMED" | "ESTIMATED" | "UNVERIFIED";

export type EventRiskTier = 
  | "ACUTE_BINARY_GAP_RISK"
  | "HIGH_GAP_RISK"
  | "CAUTION_BUFFER"
  | "NORMAL_RUNWAY"
  | "UNVERIFIED_RISK";

export interface CorporateEventRecord {
  symbol: string;
  event_type: CorporateEventType | string;
  event_timestamp_utc?: number | null;
  event_date_et?: string | null;
  event_time_et?: string | null;
  time_zone: string;
  results_release_time_et?: string | null;
  conference_call_time_et?: string | null;
  days_to_earnings?: number | null;
  has_imminent_earnings: boolean;
  has_exact_time: boolean;
  is_estimate: boolean;
  confirmation_status: ConfirmationStatus;
  coverage_status: EventCoverageStatus;
  freshness_status: "LIVE" | "RECENT" | "STALE" | "UNVERIFIED";
  news_sentiment_status?: "ACTIVE" | "UNAVAILABLE" | "ABSENT";
  risk_tier: EventRiskTier;
  source_name: string;
  source_url?: string | null;
  last_verified_at: string;
  preflight_state: "PASS" | "WARN" | "UNAVAILABLE" | "ERROR";
  preflight_summary: {
    plain_english: string;
    pro_quant: string;
  };
}

export interface CatalystForecastData {
  company_name: string;
  symbol: string;
  sector: string;
  primary_drug_trial?: string;
  trial_phase?: string;
  trial_readout_timeline?: string;
  efficacy_summary: string;
  competitive_edge: string;
  upcoming_milestones: CatalystMilestone[];
  multi_year_forecast: MultiYearForecastItem[];
  macroRegime?: string;
  overallDirection?: string;
  catalysts?: CatalystEvent[];
  days_to_earnings?: number | null;
  has_imminent_earnings?: boolean;
  event_date_et?: string | null;
  corporate_event?: CorporateEventRecord;
}

export interface CongressTradeDetails {
  committee_assignments?: string[];
  jurisdiction_overlap?: string;
  historical_win_rate_pct?: number;
  annualized_tech_alpha_pct?: number;
  legislative_conflict_thesis?: string;
  total_trades_count?: number;
  source_filing_url?: string;
  historical_hit_rate_pct?: number;
  stock_act_compliance?: string;
  key_catalyst?: string;
  execution_urgency?: string;
  strike_distance_pct?: number;
  moneyness?: string;
  delta_est?: number;
  gamma_pin_level?: string;
  open_interest_before?: number;
  volume_today?: number;
  institutional_intent?: string;
  market_maker_hedging_impact?: string;
}

export interface CongressTradeItem {
  id?: string;
  politician: string;
  chamber: string;
  party?: string;
  state?: string;
  ticker: string;
  asset_name: string;
  transaction_type: string;
  amount_range: string;
  filing_date: string;
  transaction_date: string;
  strike_price?: string;
  days_to_filing: number;
  performance_since_pct: number;
  sentiment: string;
  conviction_tier?: string;
  conviction_score?: number;
  signal_strength?: number;
  source_doc_url?: string;
  committee_assignment?: string;
  jurisdiction_relevance?: string;
  sector?: string;
  legislative_alignment_score?: number;
  staleness_status?: "FRESH" | "NORMAL" | "AGING" | "LATE_FILER";
  staleness_badge?: string;
  staleness_warning?: string | null;
  staleness_penalty?: number;
  effective_signal_strength?: number;
  compliance_tier?: string;
  details?: CongressTradeDetails;
}

export interface OptionsFlowDetails {
  implied_move_pct?: number;
  historical_win_rate_pct?: number;
  dark_pool_ats_volume?: number;
  open_interest_prior?: number;
  volume_today?: number;
  institutional_intent?: string;
  market_maker_hedging_impact?: string;
  moneyness?: string;
  delta_est?: number;
  gamma_pin_level?: string;
}

export interface OptionsFlowItem {
  id?: string;
  time: string;
  ticker: string;
  type: string;
  strike: string;
  expiration: string;
  spot_price: number;
  premium: string;
  volume_oi_ratio: number;
  implied_volatility: string;
  order_type: string;
  sentiment: string;
  conviction_tier?: string;
  conviction_score?: number;
  signal_strength?: number;
  details?: OptionsFlowDetails;
}

export interface SecInsiderTradeItem {
  id?: string;
  insider_name: string;
  ticker: string;
  company_name: string;
  role: string;
  transaction_type: string;
  shares_traded: number;
  price_per_share: number;
  total_value: string;
  filing_date: string;
  form_type: string;
  direct_ownership_pct: string;
  sentiment: string;
  conviction_tier?: string;
  conviction_score?: number;
  sec_url?: string;
}

export interface SmartMoneyOverview {
  total_congress_filings_30d?: number | null;
  total_sec_insiders_30d?: number | null;
  net_political_sentiment?: string | null;
  top_congress_bought_sector?: string | null;
  unusual_flow_volume_today?: string | null;
  call_to_put_dollar_ratio?: number | null;
  late_filers_count?: number;
  fresh_trades_count?: number;
  congress_trades?: CongressTradeItem[];
  sec_insider_trades?: SecInsiderTradeItem[];
  options_flow?: OptionsFlowItem[];
  regulatory_sources?: Record<string, string>;
  status?: string;
  disclosure?: string;
  is_live?: boolean;
  available?: boolean;
  dataset_date?: string | null;
  _dataSource?: "live" | "curated" | "mixed" | "fallback" | "unavailable";
}

export interface LiquidityFactorEvidence {
  metric: string;
  value: number | boolean | string | null;
  source: string;
  quality: string;
  evidenceStatus: "AUTHORITATIVE" | "PROVISIONAL" | "UNAVAILABLE" | "UNKNOWN";
  evidenceType: string;
  observedAt?: string | null;
  asOf?: string | null;
}

export interface LiquidityDefenseData {
  liquidity_grade: "HIGH_TRADING_LIQUIDITY" | "MODERATE_TRADING_LIQUIDITY" | "EXECUTION_RISK" | "UNKNOWN_LIQUIDITY" | "DEEP_LIQUIDITY" | "LIMIT_ORDER_REQUIRED" | "INSTITUTIONAL" | "THIN" | "TRAP";
  badge_color: "emerald" | "amber" | "rose" | "slate";
  adv_20d_usd?: number | null;
  adv_5d_usd?: number | null;
  liquidity_trend?: number | null;
  amihud_illiq?: number | null;
  amihud_illiq_scaled?: number | null;
  volume_spike_ratio?: number | null;
  is_volume_spike: boolean;
  float_turnover_pct?: number | null;
  is_float_turnover_anomaly: boolean;
  estimated_participation_rate?: number | null;
  execution_hazard: boolean | "UNKNOWN";
  market_order_warning?: boolean;
  suppress_buy_zone: boolean;
  plain_label: string;
  pro_label: string;
  plain_summary: string;
  pro_summary: string;
  evidenceStatus?: "AUTHORITATIVE" | "PROVISIONAL" | "UNAVAILABLE" | "UNKNOWN";
  evidenceType?: string;
  factorEvidence?: Record<string, LiquidityFactorEvidence>;
}

export interface OptimalExecutionPlan {
  current_price: number; // Legacy alias: semantically represents analysis_reference_price
  analysis_reference_price?: number;
  analysis_reference_type?: string;
  analysis_reference_as_of?: string | null;
  live_spot_price?: number | null;
  live_spot_as_of?: string | null;
  live_freshness?: string | null;
  market_session?: string | null;
  eval_price?: number;
  target_percentage_basis?: string;
  target_1_pct_from_reference?: number | null;
  target_2_pct_from_reference?: number | null;
  target_1_pct_from_live?: number | null;
  target_2_pct_from_live?: number | null;
  user_cost_basis?: number | null;
  optimal_entry_min?: number | null;
  optimal_entry_max?: number | null;
  stop_loss?: number | null;
  stop_loss_pct?: number | null;
  take_profit_1?: number | null;
  take_profit_1_pct?: number | null;
  take_profit_2?: number | null;
  take_profit_2_pct?: number | null;
  risk_reward_ratio?: number | null;
  setup_pattern: string;
  entry_thesis: string;
  invalidation_condition: string;
  stage_phase: string;
  vcp_contraction_status: string;
  execution_status?: string;
  planned_entry?: number | null;
  structural_invalidation?: number | null;
  execution_risk?: number | null;
  market_location?: string | null;
  execution_stop_visible?: boolean | null;
  breakout_pivot?: number;
  atr_14?: number;
  liquidity_defense?: LiquidityDefenseData;
  execution_hazard?: boolean | "UNKNOWN";
  liquidity_warning?: string;
  corporate_event?: CorporateEventRecord;
  days_to_earnings?: number | null;
  has_imminent_earnings?: boolean;
}

export interface Phase26ExecutionObservation {
  observationId: string;
  signalId: string;
  symbol: string;
  signalTimestamp: string;
  referencePrice: number;
  executionTimestamp?: string | null;
  fillPrice?: number | null;
  side: "BUY" | "SELL";
  orderSizeUsd?: number | null;
  adv20dUsd?: number | null;
  adv5dUsd?: number | null;
  liquidityTrend?: number | null;
  amihudIlliqRaw?: number | null;
  amihudIlliqScaled?: number | null;
  liquidityGrade: string;
  participationRate?: number | null;
  slippageBps?: number | null;
  signedSlippageBps?: number | null;
  executionSource: "BROKER_FILL" | "SIMULATED_FILL" | "MANUAL_RECORD" | "UNFILLED";
  isSimulated: boolean;
  specVersion: string;
  recordedAt: string;
}

export interface Phase26CohortFrictionStats {
  sampleSize: number;
  realFills: number;
  simulatedFills: number;
  meanSlippageBps?: number | null;
  medianSlippageBps?: number | null;
  stdDevBps?: number | null;
  standardErrorBps?: number | null;
  ci95?: [number, number] | null;
  status: "EMPTY_COHORT" | "SINGLE_OBSERVATION" | "SUFFICIENT_SAMPLE";
}

export interface Phase26EvidencePartition {
  evidenceType: string;
  sampleCount: number;
  cohorts: Record<string, Phase26CohortFrictionStats>;
  pairwiseComparison: {
    comparison: string;
    evidenceType?: string;
    status: string;
    differenceInMeansBps?: number | null;
    cohensD?: number | null;
    pValue?: number | null;
    statisticallySignificant: boolean;
  };
}

export interface Phase26FrictionReport {
  experiment: string;
  specVersion: string;
  status: string;
  totalObservations: number;
  validFillsCount: number;
  missingFillsCount: number;
  realFillsCount: number;
  simulatedFillsCount: number;
  cohorts: Record<string, Phase26CohortFrictionStats>;
  pairwiseComparison: {
    comparison: string;
    evidenceType?: string;
    status: string;
    differenceInMeansBps?: number | null;
    cohensD?: number | null;
    pValue?: number | null;
    statisticallySignificant: boolean;
  };
  realEvidence?: Phase26EvidencePartition;
  simulatedEvidence?: Phase26EvidencePartition;
  combinedEvidence?: Phase26EvidencePartition;
  formalPromotionEvidence?: Phase26EvidencePartition;
  epistemicClassification: string;
  conclusion: string;
}

export interface Phase26PortfolioEconomics {
  tradeCount: number;
  winCount: number;
  lossCount: number;
  winRatePct: number;
  meanGrossReturnPct: number;
  meanNetReturnPct: number;
  totalGrossReturnPct: number;
  totalNetReturnPct: number;
  profitFactorNet: number;
  sharpeRatioNet?: number | null;
  maxDrawdownPct: number;
}

export interface Phase26CounterfactualReport {
  experiment: string;
  specVersion: string;
  filterCriterion: string;
  status: string;
  totalSignals: number;
  resolvedSignals: number;
  ungatedPortfolio: Phase26PortfolioEconomics;
  gatedPortfolio: Phase26PortfolioEconomics;
  tradeoffAnalysis: {
    filteredTradesCount: number;
    excludedWinnersCount: number;
    avoidedLosersCount: number;
    opportunityCostPct: number;
    lossesAvoidedPct: number;
    frictionSavedPct: number;
    netEconomicBenefitPct: number;
    excludedWinnersList: Array<{
      signalId: string;
      symbol: string;
      grossReturnPct: number;
      netReturnPct: number;
      liquidityGrade: string;
    }>;
    avoidedLosersList: Array<{
      signalId: string;
      symbol: string;
      grossReturnPct: number;
      netReturnPct: number;
      liquidityGrade: string;
    }>;
  };
  counterfactualVerdict: string;
  conclusion: string;
}

export interface Phase26ValidationSummary {
  document: string;
  specVersion: string;
  engineCommit: string;
  engineTag: string;
  executionFrictionExperiment: Phase26FrictionReport;
  economicCounterfactualExperiment: Phase26CounterfactualReport;
  promotionGateReadiness: {
    gate1_non_interference: boolean;
    gate2_prospective_cohort_size_met: boolean;
    gate3_net_economic_value_proven: boolean;
    gate4_microstructure_spread_integrated: boolean;
    gate5_dual_key_governance_signed: boolean;
  };
  overallPromotionVerdict: "PROMOTE_TO_GATE" | "RETAIN_SHADOW_OBSERVATION";
  epistemicSummary: string;
}

export interface ConfluencePillar {
  pillar: string;
  label: string;
  plainLabel: string;
  score: number;
  status: "positive" | "neutral" | "warning" | "unavailable" | "unverified" | "pipeline_held" | "synthetic" | "not_applicable" | string;
  detail: string;
  plainDetail: string;
  icon: string;
  scoringEligibility?: string;
  filingsAvailable?: boolean;
  filingsCount?: number;
  certifiedFilingsCount?: number;
  cachedFilingsCount?: number;
  parsedTransactionsCount?: number;
  insiderNetFlowUsd?: number;
  aggregateInsiderNetFlowUsd?: number;
  scoreDriver?: string | null;
  pointContribution?: number;
  certifiedWatermark?: string | null;
  latestFilingDate?: string | null;
  coverageStatus?: string;
  issuerSupportStatus?: string | null;
  verified?: boolean;
  verificationStatus?: string;
  verificationReason?: string;
  evidenceCutoff?: string | null;
}

export interface ConfluenceData {
  symbol: string;
  confluenceScore: number;
  rawConfluenceScore?: number;
  rawComposite?: number;
  coverageCap?: number;
  verifiedPillarCount?: number;
  coverageRatio?: number;
  incompleteCoverage?: boolean;
  evidenceConfidence?: string;
  confluenceRating: string;
  plainRating: string;
  confluenceBadge: string;
  plainBadge: string;
  badgeColor: string;
  bottomLine: string;
  pillars: ConfluencePillar[];
  positivesCount: number;
  warningsCount: number;
  warnings?: string[];
  reasons?: string[];
  plainReasons?: string[];
}

export type MarketDataSource = "live" | "historical" | "fallback" | "unavailable";

export interface MarketPriceState {
  symbol: string;
  liveSpotPrice: number | null;
  liveObservedAt: number | null;
  liveSource: "ALPACA_IEX" | "YAHOO" | "UNAVAILABLE" | string;
  liveFreshness: "REALTIME" | "DELAYED" | "UNAVAILABLE" | string;
  analysisReferencePrice: number;
  analysisReferenceDate: string;
  analysisReferenceSource: string;
  marketSession: "REGULAR_SESSION" | "PREMARKET" | "AFTER_HOURS" | "CLOSED" | "WEEKEND" | "HOLIDAY" | string;
}

export interface AnalyticsResponse {
  _dataSource?: MarketDataSource;
  degradedMode?: boolean;
  decisionUnavailable?: boolean;
  symbol: string;
  period: string;
  interval: string;
  currentPrice: number | null;
  liveSpotPrice?: number | null;
  liveObservedAt?: number | null;
  liveSource?: string;
  liveFreshness?: string;
  exchange?: string;
  marketSession?: string;
  marketPriceState?: MarketPriceState;
  priceState?: "AVAILABLE" | "DATA_UNAVAILABLE";
  priceBasis?: string | null;
  stopDistanceDenominator?: string | null;
  analysisReferencePrice?: number | null;
  analysisReferenceDate?: string | null;
  analysisReferenceSource?: string;
  quoteStatus?: string;
  priceChangePct24h: number;
  candles: CandleData[];
  observedAt?: number;
  fetchedAt?: number;
  technicals?: TechnicalIndicators;
  factorScores?: AssetFactorScores;
  dnaScores?: AssetFactorScores;
  macroDifficulty?: MacroDifficultyRating;
  expectedReturn?: ExpectedReturnForecast;
  traderArchetypes?: TraderArchetypeConsensus;
  selfHealingAudit?: SelfHealingAudit;
  marketGraph?: MarketGraphReport;
  catalystForecast?: CatalystForecastData;
  corporateEvent?: CorporateEventRecord;
  optimalExecution?: OptimalExecutionPlan;
  liquidityDefense?: LiquidityDefenseData;
  confluence?: ConfluenceData;
  smartMoney?: {
    overallStatus?: string;
    status?: "AVAILABLE" | "VALID_EMPTY" | "PIPELINE_PENDING" | "SOURCE_UNAVAILABLE" | string;
    pillarEligibility?: boolean;
    pillarScore?: number | null;
    reweighted?: boolean;
    directionalBias?: string;
    coverageSummary?: string;
    coverageWindowDays?: Record<string, number>;
    subdomains?: Record<string, any>;
    congressTrades?: CongressTradeItem[];
    optionsFlow?: OptionsFlowItem[];
    secInsiderTrades?: SecInsiderTradeItem[];
    notice?: string;
  };
  freshness?: FreshnessInfo;
  decisionTrace?: DecisionTrace;
  decisionId?: string;
  canonicalDecision?: any;
  instrument?: CanonicalInstrumentEnvelope;
  canonicalInstrument?: CanonicalInstrumentEnvelope;
  executionEligibility?: string;
  securityType?: string;
  assetClass?: string;
  classificationStatus?: string;
  analytics?: {
    advanced_metrics?: {
      VaR_95?: number | null;
      VaR_99?: number | null;
      Modified_VaR_95?: number | null;
      Modified_VaR_99?: number | null;
      Modified_CVaR_95?: number | null;
      Sortino_Ratio?: number | null;
      Calmar_Ratio?: number | null;
      Max_Drawdown?: number | null;
    };
    cornish_fisher?: {
      status: "AVAILABLE" | "UNAVAILABLE";
      reason?: string | null;
      actual_observations?: number;
      required_observations?: number;
      message?: string | null;
    };
  };
}

export type CanonicalRadarCategory = "VALUE_GARP" | "VCP" | "SMART_MONEY";
export type RadarCapabilityStatus = "AVAILABLE" | "PIPELINE_PENDING" | "NOT_IMPLEMENTED" | "ERROR";
export type PublicationIntegrityStatus = "VERIFIED" | "NOT_VERIFIED" | "PENDING" | "ROLLBACK";

export interface RadarCapabilityDetail {
  status: RadarCapabilityStatus;
  universeScreening: RadarCapabilityStatus;
  singleAssetAnalysis: RadarCapabilityStatus;
  rationale?: string;
  reason?: string | null;
  recoveryCondition?: string | null;
  coverageStatus?: string | null;
  partialIssuers?: string[];
  pendingIssuers?: string[];
  catalogType?: "CURATED_REFERENCE_CATALOG" | string | null;
  countAuthority?: "DYNAMIC_CATALOG" | "PUBLICATION_SNAPSHOT" | string | null;
  catalogAssetCount?: number | null;
  sortingSemantics?: string | null;
  matchedCount?: number | null;
  displayedStage2IntersectionCount?: number | null;
  dataAsOf?: string;
  generatedAt?: string;
  snapshotId?: string;
  freshnessStatus?: string;
  subsignal?: string;
  populationDenominator?: number | null;
  universeBuildId?: string | null;
  universeId?: string | null;
  publicationDigest?: string | null;
  isRollback?: boolean;
  rollbackReason?: string | null;
  membershipStatus?: "AVAILABLE" | "PENDING" | "UNAVAILABLE";
  lifecycleState?: string;
  publicationIntegrity?: PublicationIntegrityStatus;
  publicationIntegrityVerified?: boolean;
}

export type RadarCapabilities = Record<CanonicalRadarCategory, RadarCapabilityDetail>;

export const DEFAULT_RADAR_CAPABILITIES: RadarCapabilities = {
  VALUE_GARP: {
    status: "AVAILABLE",
    universeScreening: "AVAILABLE",
    singleAssetAnalysis: "AVAILABLE",
    catalogType: "CURATED_REFERENCE_CATALOG",
    countAuthority: "DYNAMIC_CATALOG",
    sortingSemantics: "CONFLUENCE_TECHNICAL_FLOW",
    rationale: "Authentic multi-factor fundamental screening active across known candidate universe.",
    matchedCount: null,
    populationDenominator: null,
    universeBuildId: null,
    publicationDigest: null,
    publicationIntegrity: "NOT_VERIFIED",
    publicationIntegrityVerified: false,
  },
  VCP: {
    status: "PIPELINE_PENDING",
    universeScreening: "PIPELINE_PENDING",
    singleAssetAnalysis: "AVAILABLE",
    reason: "NO_ACTIVE_SNAPSHOT",
    recoveryCondition: "Commit an authoritative, verified VCP publication snapshot under the active release SHA via an authorized batch scan.",
    rationale: "Single-asset volatility contraction geometry active on /setups and /analytics; universe-level batch scanning pipeline is pending deployment.",
    matchedCount: null,
    populationDenominator: null,
    universeBuildId: null,
    publicationDigest: null,
    publicationIntegrity: "NOT_VERIFIED",
    publicationIntegrityVerified: false,
  },
  SMART_MONEY: {
    status: "PIPELINE_PENDING",
    universeScreening: "PIPELINE_PENDING",
    singleAssetAnalysis: "AVAILABLE",
    reason: "NO_ACTIVE_SMART_MONEY_SNAPSHOT",
    recoveryCondition: "Publish a verified Smart Money Form 4 snapshot once SEC ingestion holds and authorization gates are satisfied.",
    rationale: "Single-asset SEC Form 4 and Congressional STOCK Act disclosures active on /smart-money; universe-level institutional accumulation screener pipeline is pending deployment.",
    matchedCount: null,
    displayedStage2IntersectionCount: null,
    populationDenominator: null,
    universeBuildId: null,
    publicationDigest: null,
    publicationIntegrity: "NOT_VERIFIED",
    publicationIntegrityVerified: false,
  },
};

export function getPublicationIntegrityLabel(cap?: RadarCapabilityDetail | null): string {
  if (!cap) return "Publication Integrity: Not verified";
  if (cap.isRollback || cap.publicationIntegrity === "ROLLBACK") {
    return "Publication Integrity: Rolled back";
  }
  if (cap.publicationIntegrity === "VERIFIED" || cap.publicationIntegrityVerified === true) {
    return "Publication Integrity: Verified";
  }
  if (cap.publicationIntegrity === "PENDING") {
    return "Publication Integrity: Pending";
  }
  return "Publication Integrity: Not verified";
}

export function formatPriceObservationDate(
  dateStr?: string | null,
  priceBasis?: "DAILY_CLOSE" | string | null
): string {
  const isVerifiedDailyClose = priceBasis === "DAILY_CLOSE";
  const hasBasis = Boolean(priceBasis && typeof priceBasis === "string" && priceBasis.trim());
  const basisLabel = isVerifiedDailyClose
    ? "Daily Close"
    : (hasBasis && priceBasis !== "UNKNOWN" ? priceBasis : "Price");

  // Case 1: Date is missing or empty
  if (!dateStr || typeof dateStr !== "string" || !dateStr.trim()) {
    if (isVerifiedDailyClose) {
      return "Daily Close · Date Unverified";
    }
    return "Price · Date & Basis Unverified";
  }

  // Case 2: Date string parsing and calendar validation
  const trimmed = dateStr.trim();
  const parts = trimmed.split("-");
  if (parts.length === 3) {
    const year = parseInt(parts[0], 10);
    const month = parseInt(parts[1], 10) - 1;
    const day = parseInt(parts[2], 10);
    const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

    // Validate calendar components strictly (no fabricated dates, reject invalid dates like Feb 31)
    if (
      !isNaN(year) && year >= 1900 && year <= 2100 &&
      !isNaN(month) && month >= 0 && month < 12 &&
      !isNaN(day) && day >= 1 && day <= 31
    ) {
      // Use Date.UTC to prevent any browser timezone-induced trading-day shifts
      const utcDate = new Date(Date.UTC(year, month, day));
      if (
        utcDate.getUTCFullYear() === year &&
        utcDate.getUTCMonth() === month &&
        utcDate.getUTCDate() === day
      ) {
        const formattedDate = `${months[month]} ${day}, ${year}`;
        if (isVerifiedDailyClose) {
          return `Daily Close · ${formattedDate}`;
        }
        if (hasBasis && priceBasis !== "UNKNOWN") {
          return `${basisLabel} · ${formattedDate}`;
        }
        return `Price · ${formattedDate} (Basis Unverified)`;
      }
    }
    if (isVerifiedDailyClose) {
      return "Daily Close · Invalid Date";
    }
    return "Price · Invalid Date";
  }

  if (isVerifiedDailyClose) {
    return "Daily Close · Invalid Date";
  }
  return "Price · Invalid Date";
}

export function formatStopDistanceDenominator(denominator?: string | null): string {
  const norm = String(denominator || "").toUpperCase().trim();
  if (norm === "PLANNED_ENTRY") return "from planned entry";
  if (norm === "DAILY_CLOSE" || norm === "COMPLETED_SESSION_CLOSE") return "from daily close";
  if (norm === "LIVE_SPOT") return "from live spot";
  return "from reference price";
}

export function formatStopDistanceLabel(
  stopLossPct?: number | string | null,
  denominator?: string | null
): string {
  if (stopLossPct === null || stopLossPct === undefined || stopLossPct === "") {
    return "Stop distance unavailable";
  }
  const num = typeof stopLossPct === "number" ? stopLossPct : Number(String(stopLossPct).replace("%", "").trim());
  const pctStr = Number.isFinite(num)
    ? (Number.isInteger(num) ? `${num.toFixed(1)}%` : `${num}%`)
    : String(stopLossPct);
  const formattedPct = pctStr.endsWith("%") ? pctStr : `${pctStr}%`;
  return `${formattedPct} ${formatStopDistanceDenominator(denominator)}`;
}

export function formatSetupBracketStopDistance(
  apiStopLossPct?: number | null,
  denominator?: string | null,
  sizingStopDistancePct?: number | null
): string {
  if (typeof apiStopLossPct === "number" && Number.isFinite(apiStopLossPct) && apiStopLossPct !== 0) {
    return formatStopDistanceLabel(apiStopLossPct, denominator ?? "PLANNED_ENTRY");
  }
  if (typeof sizingStopDistancePct === "number" && Number.isFinite(sizingStopDistancePct) && sizingStopDistancePct > 0) {
    return `-${sizingStopDistancePct.toFixed(1)}% from planned entry`;
  }
  return "--";
}

export function normalizeRadarCapabilities(
  incoming?: Partial<RadarCapabilities> | null
): RadarCapabilities {
  const result: RadarCapabilities = {
    VALUE_GARP: { ...DEFAULT_RADAR_CAPABILITIES.VALUE_GARP },
    VCP: { ...DEFAULT_RADAR_CAPABILITIES.VCP },
    SMART_MONEY: { ...DEFAULT_RADAR_CAPABILITIES.SMART_MONEY },
  };

  if (!incoming || typeof incoming !== "object") {
    return result;
  }

  const categories: CanonicalRadarCategory[] = ["VALUE_GARP", "VCP", "SMART_MONEY"];
  for (const cat of categories) {
    const raw = incoming[cat];
    if (!raw || typeof raw !== "object") {
      // Missing strategy in incoming payload strictly fails closed to canonical default.
      continue;
    }

    // Rollback protection: rolled-back publication cannot claim operational screening.
    if (raw.isRollback) {
      result[cat] = {
        ...DEFAULT_RADAR_CAPABILITIES[cat],
        status: "PIPELINE_PENDING",
        universeScreening: "PIPELINE_PENDING",
        singleAssetAnalysis: "AVAILABLE",
        catalogType: raw.catalogType || DEFAULT_RADAR_CAPABILITIES[cat].catalogType || null,
        countAuthority: raw.countAuthority || DEFAULT_RADAR_CAPABILITIES[cat].countAuthority || null,
        catalogAssetCount: typeof raw.catalogAssetCount === "number" ? raw.catalogAssetCount : null,
        sortingSemantics: raw.sortingSemantics || DEFAULT_RADAR_CAPABILITIES[cat].sortingSemantics || null,
        matchedCount: null,
        displayedStage2IntersectionCount: null,
        coverageStatus: raw.coverageStatus || "ROLLED_BACK",
        populationDenominator: typeof raw.populationDenominator === "number" ? raw.populationDenominator : null,
        universeBuildId: raw.universeBuildId ?? null,
        universeId: raw.universeId ?? null,
        publicationDigest: raw.publicationDigest ?? null,
        isRollback: true,
        rollbackReason: raw.rollbackReason ?? null,
        membershipStatus: raw.membershipStatus ?? "UNAVAILABLE",
        lifecycleState: raw.lifecycleState ?? "STALE_OR_ROLLED_BACK_PUBLICATION",
        reason: raw.reason ?? "ROLLED_BACK_PUBLICATION_POINTER",
        recoveryCondition:
          raw.recoveryCondition ??
          "Clear the rollback pointer condition and commit a new verified universe publication.",
        rationale: raw.rationale ?? `Publication build '${raw.universeBuildId}' was rolled back. Scanner execution is suspended.`,
        publicationIntegrity: "ROLLBACK",
        publicationIntegrityVerified: false,
      };
      continue;
    }

    // Operational match count validation: authentic non-negative integer
    const hasValidMatchedCount =
      typeof raw.matchedCount === "number" &&
      Number.isInteger(raw.matchedCount) &&
      raw.matchedCount >= 0;

    // Fail closed on explicit malformed count (e.g. negative numbers, boolean, NaN, non-integers)
    const hasMalformedMatchedCount =
      raw.matchedCount !== undefined &&
      raw.matchedCount !== null &&
      !hasValidMatchedCount;

    // Curated dynamic catalog authority is strictly bounded:
    // Only contractually authorized catalog categories (VALUE_GARP) may qualify,
    // and they strictly require BOTH explicit metadata attestations:
    // 1. catalogType === "CURATED_REFERENCE_CATALOG"
    // 2. countAuthority === "DYNAMIC_CATALOG"
    // A hypothetical VCP or Smart Money payload carrying dynamic-catalog metadata
    // must NOT acquire scanner availability unless an explicitly authorized contract permits it.
    const isCuratedCatalogAuthorized = cat === "VALUE_GARP";
    const isCuratedCatalog =
      isCuratedCatalogAuthorized &&
      raw.catalogType === "CURATED_REFERENCE_CATALOG" &&
      raw.countAuthority === "DYNAMIC_CATALOG" &&
      !hasMalformedMatchedCount;

    // Defense in depth: an old count is not current evidence even if a
    // downstream backend mistakenly advertises AVAILABLE.
    const isStaleSnapshot =
      raw.freshnessStatus === "STALE" ||
      (raw.status as string) === "STALE" ||
      (raw.universeScreening as string) === "STALE";
    const isErrorState = raw.status === "ERROR" || raw.universeScreening === "ERROR";
    const isAvailable =
      !isStaleSnapshot &&
      !isErrorState &&
      (raw.universeScreening === "AVAILABLE" || raw.status === "AVAILABLE") &&
      !hasMalformedMatchedCount &&
      (hasValidMatchedCount || isCuratedCatalog);

    // Truthful Publication Integrity evaluation:
    // Verified ONLY when explicit authoritative attestation is present.
    // Never inferred from publicationDigest, buildId, or operational scanner status alone.
    let pubIntegrity: PublicationIntegrityStatus = "NOT_VERIFIED";
    if (raw.publicationIntegrity === "VERIFIED" || raw.publicationIntegrityVerified === true) {
      pubIntegrity = "VERIFIED";
    } else if (raw.publicationIntegrity === "PENDING") {
      pubIntegrity = "PENDING";
    } else if (raw.publicationIntegrity === "ROLLBACK") {
      pubIntegrity = "ROLLBACK";
    }

    const resolvedStatus: RadarCapabilityStatus = isAvailable
      ? "AVAILABLE"
      : isErrorState
      ? "ERROR"
      : isStaleSnapshot || raw.status === "AVAILABLE"
      ? "PIPELINE_PENDING"
      : (raw.status || DEFAULT_RADAR_CAPABILITIES[cat].status);

    const resolvedScreening: RadarCapabilityStatus = isAvailable
      ? "AVAILABLE"
      : isErrorState
      ? "ERROR"
      : isStaleSnapshot || raw.universeScreening === "AVAILABLE"
      ? "PIPELINE_PENDING"
      : (raw.universeScreening || DEFAULT_RADAR_CAPABILITIES[cat].universeScreening);

    const resolvedReason = isStaleSnapshot
      ? (raw.reason && raw.reason !== "NO_ACTIVE_SNAPSHOT" ? raw.reason : "STALE_SNAPSHOT")
      : hasMalformedMatchedCount
      ? (raw.reason ?? "SNAPSHOT_OUTPUT_INCOMPLETE")
      : (raw.reason ?? (resolvedStatus === "PIPELINE_PENDING" ? (cat === "SMART_MONEY" ? "NO_ACTIVE_SMART_MONEY_SNAPSHOT" : "NO_ACTIVE_SNAPSHOT") : null));

    const resolvedRecoveryCondition =
      raw.recoveryCondition ??
      (isStaleSnapshot
        ? "Refresh market OHLCV data and publish a current-session verified scanner snapshot."
        : isErrorState
        ? "Restore scanner snapshot store access and verify snapshot retrieval succeeds."
        : hasMalformedMatchedCount
        ? "Complete scanner evaluation with a valid non-negative integer match count before claiming operational availability."
        : resolvedStatus === "PIPELINE_PENDING"
        ? (cat === "SMART_MONEY"
            ? "Publish a verified Smart Money Form 4 snapshot once SEC ingestion holds and authorization gates are satisfied."
            : "Commit an authoritative, verified VCP publication snapshot under the active release SHA via an authorized batch scan.")
        : null);

    result[cat] = {
      status: resolvedStatus,
      universeScreening: resolvedScreening,
      singleAssetAnalysis: raw.singleAssetAnalysis || DEFAULT_RADAR_CAPABILITIES[cat].singleAssetAnalysis,
      catalogType: raw.catalogType || DEFAULT_RADAR_CAPABILITIES[cat].catalogType || null,
      countAuthority: raw.countAuthority || (isCuratedCatalog ? "DYNAMIC_CATALOG" : "PUBLICATION_SNAPSHOT"),
      catalogAssetCount: typeof raw.catalogAssetCount === "number" ? raw.catalogAssetCount : null,
      sortingSemantics: raw.sortingSemantics || DEFAULT_RADAR_CAPABILITIES[cat].sortingSemantics || null,
      rationale: raw.rationale || DEFAULT_RADAR_CAPABILITIES[cat].rationale,
      reason: resolvedReason,
      recoveryCondition: resolvedRecoveryCondition,
      matchedCount: isStaleSnapshot || isErrorState || !isAvailable ? null : (hasValidMatchedCount ? raw.matchedCount : null),
      displayedStage2IntersectionCount:
        isStaleSnapshot || isErrorState || !isAvailable
          ? null
          : typeof raw.displayedStage2IntersectionCount === "number"
          ? raw.displayedStage2IntersectionCount
          : null,
      coverageStatus: isStaleSnapshot ? "STALE" : (raw.coverageStatus || null),
      partialIssuers: Array.isArray(raw.partialIssuers) ? raw.partialIssuers : [],
      pendingIssuers: Array.isArray(raw.pendingIssuers) ? raw.pendingIssuers : [],
      dataAsOf: raw.dataAsOf,
      generatedAt: raw.generatedAt,
      snapshotId: raw.snapshotId,
      freshnessStatus: isStaleSnapshot ? "STALE" : raw.freshnessStatus,
      subsignal: raw.subsignal,
      populationDenominator: typeof raw.populationDenominator === "number" ? raw.populationDenominator : null,
      universeBuildId: raw.universeBuildId ?? null,
      universeId: raw.universeId ?? null,
      publicationDigest: raw.publicationDigest ?? null,
      isRollback: false,
      rollbackReason: null,
      membershipStatus: raw.membershipStatus ?? "AVAILABLE",
      lifecycleState: isStaleSnapshot ? "STALE_SNAPSHOT" : (isErrorState ? "ERROR" : raw.lifecycleState),
      publicationIntegrity: pubIntegrity,
      publicationIntegrityVerified: pubIntegrity === "VERIFIED",
    };
  }

  return result;
}

export interface GemCandidate {
  ticker: string;
  composite_score: number | null;
  confluenceScore?: number | null;
  gemScore?: number | null;
  companyName?: string | null;
  expert_model: string | null;
  categories: CanonicalRadarCategory[];
  categoryEvidence: Partial<Record<CanonicalRadarCategory, "CRITERIA_MATCHED" | "CRITERIA_UNMET" | "UNASSESSED">>;
  smartMoneyCoverageStatus?: string | null;
  peg_ratio: number;
  roic_pct?: number;
  gross_margin_pct?: number;
  risk_rating: string;
  investment_thesis: string;
  primary_catalyst: string;
  asset_type?: string;
  factor_verdict?: string;
  dna_verdict?: string;
  archetype_alignment?: string;
  rvol?: string | null;
  riskRewardRatio?: number | null;
  current_price?: number | null;
  priceBasis?: "DAILY_CLOSE" | null;
  priceDate?: string | null;
  execution_status?: string;
  screeningStatus?: string;
  screeningGeometry?: string;
  screeningEligible?: boolean;
  decisionState?: string;
  decisionStateLabel?: string;
  isActionable?: boolean;
  canSizeTrade?: boolean;
  allowedActions?: string[];
  disqualificationReason?: string | null;
  decisionContextId?: string;
  opportunityExplanation?: string;
  stageClassification?: string;
  stagePhase?: string;
  vcpStage?: string;
  stageProvenance?: any;
}

export interface CandidatePopulationModel {
  referenceUniverseCount: number;
  activeScreeningCount: number;
  currentOpportunityCount: number;
  diagnosticOpportunityCount?: number;
  delistedRecordCount: number;
  unverifiedRecordCount: number;
  universeScope?: string;
  universeBuildId?: string | null;
  stage2OpportunityCount?: number;
  stage1RecordCount?: number;
  stage3RecordCount?: number;
  stage4RecordCount?: number;
  stageUnresolvedRecordCount?: number;
  marketDataAsOf?: string | null;
  snapshotAsOfDate?: string | null;
  marketDataOldestAsOf?: string | null;
  marketDataDistinctDateCount?: number;
  marketDataMixedDates?: boolean;
  marketDataLatestCount?: number;
  marketDataLaggingCount?: number;
  displayedDataAsOf?: string | null;
  displayedDataOldestAsOf?: string | null;
  displayedDataMixedDates?: boolean;
}

export interface ScreenerResponse {
  total_candidates: number;
  gems_found: number;
  capabilities?: RadarCapabilities;
  population?: CandidatePopulationModel;
  results: GemCandidate[];
  error?: string | null;
  status?: "SUCCESS" | "PARTIAL" | "ERROR" | "TIMEOUT" | "UNPUBLISHED_UNIVERSE_AUTHORITY";
  scanState?: string;
  datasetState?: string;
  partialErrors?: unknown[];
  filterCapabilityStatus?: string | null;
  filterReason?: string | null;
  filterRecoveryCondition?: string | null;
  activeUniverseId?: string;
  universeScope?: string;
  activeUniverseBuildId?: string | null;
  stage2OpportunityCount?: number;
  nonStage2DiagnosticCount?: number;
  totalEvaluated?: number;
  marketDataAsOf?: string | null;
  snapshotAsOfDate?: string | null;
  marketDataOldestAsOf?: string | null;
  marketDataMixedDates?: boolean;
  marketDataTimestamp?: string | null;
  activeView?: string;
}

export interface VCPExplainEvaluationContext {
  asOfDate: string;
  evaluationAsOf: string;
  rulesetVersion: string;
  classifierVersion: string;
  rulesetHash: string;
  snapshotId?: string | null;
}

export interface VCPExplainPrimaryRejection {
  predicateId: string;
  name: string;
  status: string;
  measuredValue: any;
  thresholdApplied: any;
  reasonCodes: string[];
  explanation: string;
}

export interface VCPExplainClassification {
  vcpQualified: boolean;
  vcpClassification: string;
  stageClassification: string;
  passedNormativeCount: number;
  totalNormativeCount: number;
  primaryRejection?: VCPExplainPrimaryRejection | null;
  summary: string;
}

export interface VCPExplainPredicate {
  predicateId: string;
  status: string;
  measuredValue: any;
  thresholdApplied: any;
  reasonCodes: string[];
}

export interface VCPExplainProvenance {
  provenanceType: string;
  evidenceSemantics?: string;
  historicalPointInTimeCertified?: boolean;
  source: string;
  bitemporalCutoffEnforced: boolean;
  evaluationAsOf: string;
  disclaimer: string;
}

export interface VCPExplainResponse {
  symbol: string;
  evaluationContext: VCPExplainEvaluationContext;
  classification: VCPExplainClassification;
  predicates: VCPExplainPredicate[];
  provenance: VCPExplainProvenance;
}

// 🧠 Global Spot Price & Metadata Registry (Enforces 100% price parity across all timeframes)
export const SpotPriceRegistry = new Map<string, {
  price: number;
  changePct: number;
  technicals?: any;
  catalyst?: any;
  smartMoney?: any;
  observedAt?: number;
  fetchedAt?: number;
  lastUpdated?: number;
}>();

export const QUOTE_MAX_AGE_MS = 5 * 60 * 1000; // 5-minute strict live data freshness window

/**
 * Validate quote freshness against provider observation timestamp.
 * Invariant: Requires a finite timestamp and a valid, nonnegative age strictly within QUOTE_MAX_AGE_MS.
 * Future timestamps and invalid numbers are strictly rejected.
 */
export function isQuoteFresh(timestamp?: number): boolean {
  if (!timestamp || typeof timestamp !== "number" || !Number.isFinite(timestamp) || timestamp <= 0) {
    return false;
  }
  const now = Date.now();
  const age = now - timestamp;
  return age >= 0 && age < QUOTE_MAX_AGE_MS;
}

export class AssetNotFoundError extends Error {
  readonly status = 404;
  readonly code = "ASSET_NOT_FOUND";
  constructor(symbol: string, message?: string) {
    super(message || `Asset unavailable or not found: "${symbol}" is not recognized on exchange tape or market data feeds.`);
    this.name = "AssetNotFoundError";
  }
}

export class InsufficientHistoryError extends Error {
  readonly status = 422;
  readonly code = "INSUFFICIENT_HISTORY";
  readonly symbol: string;
  readonly instrument?: CanonicalInstrumentEnvelope | null;
  readonly coverageCertified?: boolean | null;
  readonly coverageStatus?: string | null;

  constructor(
    symbol: string,
    message?: string,
    instrument?: CanonicalInstrumentEnvelope | null,
    coverageStatus?: string | null,
    coverageCertified?: boolean | null
  ) {
    super(message || `Asset "${symbol}" has insufficient trading history on record.`);
    this.name = "InsufficientHistoryError";
    this.symbol = symbol;
    this.instrument = instrument;
    this.coverageStatus = coverageStatus;
    this.coverageCertified = coverageCertified;
  }
}

// High-Fidelity Epistemic Fallback: Refuses to fabricate synthetic candles, fake recommendations, or use cold stored quotes
export function generateFallbackAnalytics(
  symbol: string,
  period: string = "1y",
  interval: string = "1d",
  overridePrice?: number,
  overrideChangePct?: number,
  overrideTimestamp?: number
): AnalyticsResponse {
  const upper = symbol.toUpperCase().replace("-USD", "");
  const catalogEntry = MASTER_ASSET_CATALOG[upper];

  // Zero Fabricated Data Invariant: When upstream providers are unavailable,
  // current-price fields, recommendations, and execution states must remain unavailable.
  // Never substitute stored quotes, unchecked price overrides, or synthetic candles.
  const isVerifiedOverride = Boolean(
    overridePrice &&
    overridePrice > 0 &&
    overrideTimestamp &&
    isQuoteFresh(overrideTimestamp)
  );
  const effectivePrice = isVerifiedOverride ? overridePrice! : null;
  const effectiveChange = isVerifiedOverride && overrideChangePct !== undefined ? overrideChangePct : 0;
  const fetchedTime = Date.now();

  return {
    _dataSource: "unavailable" as const,
    degradedMode: true,
    decisionUnavailable: true,
    symbol: upper,
    period,
    interval,
    currentPrice: effectivePrice,
    priceState: isVerifiedOverride ? "AVAILABLE" : "DATA_UNAVAILABLE",
    analysisReferencePrice: effectivePrice,
    analysisReferenceDate: null,
    quoteStatus: "UNAVAILABLE",
    priceChangePct24h: effectiveChange,
    candles: [],
    observedAt: isVerifiedOverride ? overrideTimestamp : undefined,
    fetchedAt: fetchedTime,
    technicals: undefined,
    factorScores: undefined,
    dnaScores: undefined,
    macroDifficulty: undefined,
    expectedReturn: undefined,
    traderArchetypes: undefined,
    selfHealingAudit: undefined,
    marketGraph: {
      rootNode: upper,
      topology: {
        upstream: [],
        downstream: [],
        macro: [],
        peers: [],
      },
      systemicContagionRisk: "Uncalibrated (Awaiting Network Telemetry)",
    },
    catalystForecast: {
      company_name: catalogEntry?.name || upper,
      symbol: upper,
      sector: catalogEntry?.sector || "Unclassified",
      primary_drug_trial: "Awaiting Corporate Disclosures",
      trial_phase: "Data Unavailable",
      trial_readout_timeline: "Scheduled Calendar Pending",
      efficacy_summary: "No verified corporate filings or operational disclosures available.",
      competitive_edge: "Awaiting verified regulatory filings.",
      upcoming_milestones: [],
      multi_year_forecast: [],
      overallDirection: "Unverified Asset",
    },
    optimalExecution: {
      current_price: overridePrice || 0,
      optimal_entry_min: null as any,
      optimal_entry_max: null as any,
      stop_loss: null as any,
      stop_loss_pct: 0,
      take_profit_1: null as any,
      take_profit_1_pct: 0,
      take_profit_2: null as any,
      take_profit_2_pct: 0,
      risk_reward_ratio: 0,
      execution_status: "UNAVAILABLE",
      setup_pattern: "Live Feed Unavailable",
      entry_thesis: "Live exchange feed unavailable. Under Zero Fabricated Data invariants, the terminal refuses to invent hypothetical prices, trade levels, or execution states.",
      invalidation_condition: "Awaiting verified exchange data feed.",
      stage_phase: "Unverified Asset",
      vcp_contraction_status: "Unverified",
      atr_14: 0,
    },
    smartMoney: {
      status: "SOURCE_UNAVAILABLE",
      congressTrades: [],
      optionsFlow: [],
      notice: "Live exchange feed unavailable: Smart money pipeline offline.",
    },
    freshness: {
      status: "UNAVAILABLE",
      providerSource: "none",
      candleCount: 0,
    },
    decisionTrace: {
      symbol: upper,
      decisionState: "UNVERIFIED",
      stateLabel: "Unverified Asset — Live Tape Required",
      isActionable: false,
      canSizeTrade: false,
      allowedActions: ["RESEARCH_PROFILE"],
      disqualificationReason: "No verified real-time or historical exchange tape on record.",
    },
  };
}

/**
 * Direct Client-Side Yahoo Finance Chart & Quote Fetcher
 * Resolves authentic market prices, OHLCV candles, and volatility metrics directly
 * even when the proxy/backend is cold-starting or unreachable.
 */
export async function fetchDirectYahooFinanceChart(
  symbol: string,
  period: string = "1y",
  interval: string = "1d"
): Promise<AnalyticsResponse | null> {
  // Invariant: Direct Yahoo Finance client fetch is disabled in browser environments
  if (typeof window !== "undefined") {
    return null;
  }
  const upper = symbol.toUpperCase().replace("-USD", "");

  // Map period and interval to Yahoo Finance query parameters
  let rangeParam = "1y";
  let intervalParam = "1d";

  if (interval === "1m") {
    rangeParam = "1d";
    intervalParam = "1m";
  } else if (interval === "5m" || interval === "15m") {
    rangeParam = "5d";
    intervalParam = interval;
  } else if (interval === "1h") {
    rangeParam = "1mo";
    intervalParam = "1h";
  } else if (period === "1mo" || interval === "1m_hist") {
    rangeParam = "1mo";
    intervalParam = "1d";
  } else if (period === "6mo" || interval === "6m_hist") {
    rangeParam = "6mo";
    intervalParam = "1d";
  } else if (period === "1y" || interval === "1y_hist") {
    rangeParam = "1y";
    intervalParam = "1d";
  } else if (period === "3y" || interval === "3y_hist") {
    rangeParam = "3y";
    intervalParam = "1wk";
  } else if (period === "5y" || interval === "5y_hist") {
    rangeParam = "5y";
    intervalParam = "1mo";
  }

  const endpoints = [
    `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(symbol)}?interval=${intervalParam}&range=${rangeParam}`,
    `https://query2.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(symbol)}?interval=${intervalParam}&range=${rangeParam}`,
  ];

  for (const url of endpoints) {
    try {
      const res = await fetch(url, { signal: AbortSignal.timeout(6000) });
      if (!res.ok) continue;
      const data = await res.json();
      const result = data?.chart?.result?.[0];
      if (!result) continue;

      const meta = result.meta || {};
      const timestamps: number[] = result.timestamp || [];
      const quote = result.indicators?.quote?.[0] || {};
      const opens = quote.open || [];
      const highs = quote.high || [];
      const lows = quote.low || [];
      const closes = quote.close || [];
      const volumes = quote.volume || [];

      const isIntraday = interval === "1m" || interval === "5m" || interval === "15m" || interval === "1h";
      const candles: CandleData[] = [];

      for (let i = 0; i < timestamps.length; i++) {
        const o = opens[i];
        const h = highs[i];
        const l = lows[i];
        const c = closes[i];
        const v = volumes[i];

        if (o !== null && c !== null && !isNaN(o) && !isNaN(c) && o > 0 && c > 0) {
          const tVal = isIntraday
            ? timestamps[i]
            : new Date(timestamps[i] * 1000).toISOString().split("T")[0];

          candles.push({
            time: tVal,
            open: Number(o.toFixed(2)),
            high: Number((h ?? Math.max(o, c)).toFixed(2)),
            low: Number((l ?? Math.min(o, c)).toFixed(2)),
            close: Number(c.toFixed(2)),
            volume: v ?? 0,
          });
        }
      }

      // Quality Gate: Require minimum candle bars and non-zero price variance
      const minRequiredBars = isIntraday ? 5 : (period === "1mo" ? 8 : 15);
      if (candles.length < minRequiredBars) continue;

      let minP = Infinity;
      let maxP = -Infinity;
      for (const c of candles) {
        if (c.low < minP) minP = c.low;
        if (c.high > maxP) maxP = c.high;
      }
      // If dataset has virtually 0 price variance across bars, it is an upstream data outage/flatline
      if ((maxP - minP) < 0.01) {
        continue;
      }

      const currentPrice = Number((meta.regularMarketPrice ?? candles[candles.length - 1].close).toFixed(2));
      const prevClose = Number((meta.chartPreviousClose ?? meta.previousClose ?? candles[0].open).toFixed(2));
      const priceChangePct24h = prevClose > 0
        ? Number((((currentPrice - prevClose) / prevClose) * 100).toFixed(2))
        : 0;

      // Calculate real Technical Indicators
      let cumVol = 0;
      let cumVP = 0;
      for (const c of candles) {
        const typical = (c.high + c.low + c.close) / 3;
        const vol = c.volume ?? 0;
        cumVol += vol;
        cumVP += typical * vol;
      }
      const vwap = cumVol > 0 ? Number((cumVP / cumVol).toFixed(2)) : currentPrice;

      // 20-EMA (Canonical recursive exponential smoothing: alpha = 2 / (20 + 1))
      let ema_20: number = currentPrice;
      if (candles.length >= 20) {
        const k = 2 / (20 + 1);
        let currentEma = candles[0].close;
        for (let i = 1; i < candles.length; i++) {
          currentEma = candles[i].close * k + currentEma * (1 - k);
        }
        ema_20 = Number(currentEma.toFixed(2));
      }

      // 14-ATR
      const slice14 = candles.slice(-14);
      const trs = slice14.map(c => c.high - c.low);
      const atr_14 = trs.length > 0
        ? Number((trs.reduce((a, b) => a + b, 0) / trs.length).toFixed(2))
        : Number((currentPrice * 0.02).toFixed(2));

      // 14-RSI approximation
      let gains = 0;
      let losses = 0;
      for (let i = Math.max(1, candles.length - 14); i < candles.length; i++) {
        const diff = candles[i].close - candles[i - 1].close;
        if (diff > 0) gains += diff;
        else losses += Math.abs(diff);
      }
      const rs = losses === 0 ? 100 : gains / losses;
      const rsi_14 = Number((100 - (100 / (1 + rs))).toFixed(1));

      const technicals: TechnicalIndicators = {
        vwap,
        ema_20,
        atr_14,
        rsi_14: isNaN(rsi_14) ? 55.0 : Math.max(10, Math.min(90, rsi_14)),
      };

      const isCataloged = Boolean(MASTER_ASSET_CATALOG[upper]);
      const hasSufficientHistory = candles.length >= 50;

      // Fail-Closed Invariant: Direct Yahoo client fetching is strictly DISPLAY_ONLY_MARKET_DATA.
      // DIRECT_YAHOO_CLIENT_DECISION_AUTHORITY = NONE.
      // The client must NEVER synthesize entry corridors, stop losses, profit targets, or declare IN_BUY_ZONE.
      const optimalExecution: OptimalExecutionPlan = {
        current_price: currentPrice,
        optimal_entry_min: null as any,
        optimal_entry_max: null as any,
        stop_loss: null as any,
        stop_loss_pct: 0,
        take_profit_1: null as any,
        take_profit_1_pct: 0,
        take_profit_2: null as any,
        take_profit_2_pct: 0,
        risk_reward_ratio: null as any,
        execution_status: "UNVERIFIED_ASSET",
        setup_pattern: "Degraded Market Tape (Display Only)",
        entry_thesis: "Direct client market data tape. Decision engine unreachable. Platform refuses to synthesize hypothetical trade execution parameters.",
        invalidation_condition: "Awaiting authoritative backend decision engine.",
        stage_phase: "Unverified Asset",
        vcp_contraction_status: "Unverified",
        atr_14,
      };

      const regularMarketTime = meta.regularMarketTime;
      // Invariant: Never infer quote timestamp from daily candle date or daily timestamps.
      // A market quote observation must come strictly from the provider's quote timestamp (regularMarketTime).
      const observationSec = (typeof regularMarketTime === "number" && Number.isFinite(regularMarketTime) && regularMarketTime > 0)
        ? regularMarketTime
        : 0;
      const observationTime = observationSec > 0 ? (observationSec < 1e11 ? observationSec * 1000 : observationSec) : 0;
      const isObservationFresh = observationTime > 0 && isQuoteFresh(observationTime);
      const fetchedTime = Date.now();

      const responsePayload: AnalyticsResponse = {
        _dataSource: isObservationFresh ? ("live" as const) : ("historical" as const),
        degradedMode: true,
        decisionUnavailable: true,
        symbol: upper,
        period,
        interval,
        currentPrice,
        priceState: (typeof currentPrice === "number" && Number.isFinite(currentPrice) && currentPrice > 0) ? "AVAILABLE" : "DATA_UNAVAILABLE",
        analysisReferencePrice: currentPrice,
        analysisReferenceDate: candles.length > 0 ? String(candles[candles.length - 1].time) : null,
        quoteStatus: interval === "1d" ? "COMPLETED_SESSION" : "LIVE_INTRADAY",
        priceChangePct24h,
        candles,
        observedAt: observationTime > 0 ? observationTime : undefined,
        fetchedAt: fetchedTime,
        technicals,
        factorScores: undefined,
        macroDifficulty: undefined,
        expectedReturn: undefined,
        selfHealingAudit: undefined,
        marketGraph: {
          rootNode: upper,
          topology: {
            upstream: [{ name: "Sector Supply Chain & Production", link: "Operating inputs", impact: "High" }],
            downstream: [{ name: "Institutional Commercial End-Markets", link: "Revenue sources", impact: "High" }],
            macro: [{ name: "FRED 10Y-2Y Yield Curve", link: "Capital cost sensitivity", impact: "High" }],
            peers: [{ name: "Sector Industry Peers", link: "Multiple contagion", impact: "Medium" }],
          },
          systemicContagionRisk: "Uncalibrated (Awaiting Network Telemetry)",
        },
        catalystForecast: {
          company_name: meta.shortName || meta.longName || upper,
          symbol: upper,
          sector: isCataloged ? (MASTER_ASSET_CATALOG[upper]?.sector || "Public Equities") : "Unclassified",
          primary_drug_trial: "Awaiting Corporate Disclosures",
          trial_phase: "Corporate Disclosure Pending",
          trial_readout_timeline: "Scheduled Calendar Pending",
          efficacy_summary: "Awaiting verified corporate filings and operational disclosures.",
          competitive_edge: "Moat metrics unverified without regulatory filings.",
          upcoming_milestones: [],
          multi_year_forecast: [],
          overallDirection: "Unverified (Directional Model Required)",
        },
        optimalExecution,
        smartMoney: {
          status: "PIPELINE_PENDING",
          congressTrades: [],
          optionsFlow: [],
          notice: "Single-asset smart money tracking is pending ingestion for this symbol.",
        },
        freshness: {
          status: isObservationFresh ? "LIVE" : "END_OF_DAY",
          providerSource: "yahoo_finance_direct",
          lastTradeDate: observationTime > 0 ? new Date(observationTime).toISOString().split("T")[0] : undefined,
          stalenessDays: isObservationFresh ? 0 : (observationTime > 0 ? Math.max(0, Math.floor((Date.now() - observationTime) / 86400000)) : 999),
          candleCount: candles.length,
          observedAt: observationTime > 0 ? observationTime : undefined,
          fetchedAt: fetchedTime,
        },
        decisionTrace: {
          symbol: upper,
          decisionState: "UNVERIFIED",
          stateLabel: "Degraded Market Tape — Decision Engine Unreachable",
          isActionable: false,
          canSizeTrade: false,
          allowedActions: ["RESEARCH_PROFILE"],
          disqualificationReason: "Direct client Yahoo fallback. Analytical backend decision authority unavailable.",
        },
      };

      // Save to memory registry strictly preserving provider observation timestamp
      if (observationTime > 0) {
        SpotPriceRegistry.set(upper, {
          price: currentPrice,
          changePct: priceChangePct24h,
          technicals,
          catalyst: responsePayload.catalystForecast,
          smartMoney: responsePayload.smartMoney,
          observedAt: observationTime,
          fetchedAt: fetchedTime,
          lastUpdated: observationTime,
        });
      }
      persistMarketSnapshot(upper, responsePayload);

      return responsePayload;
    } catch (err) {
      // Continue to next endpoint
    }
  }

  return null;
}


// Comprehensive Live Asset Analytics Engine with Persistent Database Storage & Direct Yahoo Finance Integration

/**
 * Fast Multi-Ticker Live Quote Batch Fetcher
 * Queries live prices and 24h changes for an array of symbols in parallel.
 */
export async function fetchBatchQuotes(
  symbols: string[]
): Promise<Record<string, { price: number; changePct: number; lastUpdated: number }>> {
  const results: Record<string, { price: number; changePct: number; lastUpdated: number }> = {};
  if (!symbols || symbols.length === 0) return results;

  const promises = symbols.map(async (sym) => {
    const cleanSym = sym.toUpperCase().replace("-USD", "");
    try {
      // 1. Try Direct Yahoo Finance client fetch
      const yfRes = await fetchDirectYahooFinanceChart(cleanSym, "1mo", "1d");
      if (yfRes && typeof yfRes.currentPrice === "number" && yfRes.currentPrice > 0) {
        const reg = SpotPriceRegistry.get(cleanSym);
        const observedAt = reg?.observedAt || (reg?.lastUpdated && isQuoteFresh(reg.lastUpdated) ? reg.lastUpdated : 0);
        if (observedAt > 0 && isQuoteFresh(observedAt)) {
          results[cleanSym] = {
            price: yfRes.currentPrice,
            changePct: yfRes.priceChangePct24h,
            lastUpdated: observedAt,
          };
          return;
        }
      }
    } catch {}

    // 2. Check fresh persisted snapshot (strict observation freshness, never storage time)
    const snap = getPersistedMarketSnapshot(cleanSym, false);
    const snapObservedAt = snap?.observedAt;
    if (snap && typeof snap.currentPrice === "number" && snap.currentPrice > 0 && !snap.isStale && snapObservedAt && isQuoteFresh(snapObservedAt)) {
      results[cleanSym] = {
        price: snap.currentPrice,
        changePct: snap.priceChangePct24h,
        lastUpdated: snapObservedAt,
      };
    }
  });

  await Promise.allSettled(promises);
  return results;
}

export async function fetchAssetAnalytics(
  symbol: string,
  period: string = "1y",
  interval: string = "1d",
  userRole: string = "LONG_TERM",
  overridePrice?: number,
  overrideChangePct?: number,
  signal?: AbortSignal
): Promise<AnalyticsResponse> {
  const upper = symbol.toUpperCase().replace("-USD", "");

  // 1. Fetch live production API with 4000ms timeout
  let isNotFound = false;
  let isInsufficient = false;
  let notFoundDetail = "";
  let insufficientDetail = "";

  try {
    const baseUrl = getApiBaseUrl();
    const cleanRole = userRole === "DAY_TRADER" ? "DAY_TRADER" : "LONG_TERM";
    const fetchSignal = signal
      ? (typeof AbortSignal.any === "function" ? AbortSignal.any([signal, AbortSignal.timeout(6000)]) : signal)
      : AbortSignal.timeout(6000);
    const res = await fetch(`${baseUrl}/analytics/${encodeURIComponent(symbol)}?period=${period}&interval=${interval}&user_role=${cleanRole}`, {
      headers: ARX_API_HEADERS,
      signal: fetchSignal,
    });
    if (res.ok) {
      const data = await res.json();
      if (data && data.candles && data.candles.length >= 10) {
        let minP = Infinity;
        let maxP = -Infinity;
        for (const c of data.candles) {
          if (c.low < minP) minP = c.low;
          if (c.high > maxP) maxP = c.high;
        }
        const isHealthy = (maxP - minP) >= 0.01;

        if (isHealthy) {
          // Reject STALE_HISTORICAL, UNAVAILABLE, or COMPLETED_SESSION backend data from being labeled live
          const freshnessStatus = data.freshness?.status;
          const isBackendCompletedSession = data.quoteStatus === "COMPLETED_SESSION" || data.freshness?.priceSemantic === "COMPLETED_SESSION" || freshnessStatus === "COMPLETED_SESSION" || interval === "1d" || interval.includes("hist");
          const isBackendStale = freshnessStatus === "STALE_HISTORICAL" || freshnessStatus === "UNAVAILABLE" || Boolean(data.freshness?.stalenessDays && data.freshness.stalenessDays > 4);

          // Extract authentic observation timestamp strictly from provider metadata.
          // Invariant: Never infer quote freshness from a daily candle date (YYYY-MM-DD) or lastTradeDate.
          let observationTime = 0;
          if (typeof data.observedAt === "number" && Number.isFinite(data.observedAt) && data.observedAt > 0) {
            observationTime = data.observedAt;
          } else if (typeof data.freshness?.observedAt === "number" && Number.isFinite(data.freshness.observedAt) && data.freshness.observedAt > 0) {
            observationTime = data.freshness.observedAt;
          }

          // Invariant: Completed daily session data must never be marked live.
          const isRealtime = Boolean(data.freshness?.isRealtime ?? (!isBackendCompletedSession && interval !== "1d"));
          const isObservationFresh = isRealtime && !isBackendStale && observationTime > 0 && isQuoteFresh(observationTime);
          const fetchedTime = Date.now();

          const validPrice = (typeof data.currentPrice === "number" && Number.isFinite(data.currentPrice) && data.currentPrice > 0)
            ? data.currentPrice
            : null;
          const priceState: "AVAILABLE" | "DATA_UNAVAILABLE" = validPrice !== null ? "AVAILABLE" : "DATA_UNAVAILABLE";

          // Save price and observation metadata to in-memory registry strictly using authentic observation timestamp
          if (observationTime > 0 && validPrice !== null) {
            SpotPriceRegistry.set(upper, {
              price: validPrice,
              changePct: data.priceChangePct24h,
              technicals: data.technicals,
              catalyst: data.catalystForecast,
              smartMoney: data.smartMoney,
              observedAt: observationTime,
              fetchedAt: fetchedTime,
              lastUpdated: observationTime,
            });
          }

          const analyticsPayload: AnalyticsResponse = {
            ...data,
            currentPrice: validPrice,
            priceState: data.priceState || priceState,
            analysisReferencePrice: data.analysisReferencePrice !== undefined ? data.analysisReferencePrice : validPrice,
            analysisReferenceDate: data.analysisReferenceDate !== undefined ? data.analysisReferenceDate : (data.candles?.length ? String(data.candles[data.candles.length - 1].time) : null),
            quoteStatus: data.quoteStatus || (interval === "1d" ? "COMPLETED_SESSION" : "LIVE_INTRADAY"),
            observedAt: observationTime > 0 ? observationTime : undefined,
            fetchedAt: fetchedTime,
            _dataSource: isObservationFresh ? ("live" as const) : ("historical" as const),
            freshness: data.freshness ? {
              ...data.freshness,
              status: isBackendStale
                ? (freshnessStatus === "UNAVAILABLE" ? "UNAVAILABLE" : "STALE_HISTORICAL")
                : (isBackendCompletedSession ? "COMPLETED_SESSION" : (data.freshness.status || "RECENT")),
              isRealtime: !isBackendStale && !isBackendCompletedSession && isObservationFresh,
              priceSemantic: isBackendStale
                ? "STALE_HISTORICAL"
                : (isBackendCompletedSession ? "COMPLETED_SESSION" : (data.freshness.priceSemantic || "LIVE_INTRADAY")),
            } : undefined,
            factorScores: data.factorScores || data.dnaScores,
          };

          // Persist full market snapshot to client-side database storage
          persistMarketSnapshot(upper, analyticsPayload);

          return analyticsPayload;
        }
      }
    } else {
      if (res.status === 404) {
        isNotFound = true;
        try {
          const body = await res.json();
          if (body?.detail) notFoundDetail = body.detail;
        } catch {}
      } else if (res.status === 422) {
        isInsufficient = true;
        try {
          const body = await res.json();
          if (body?.detail) insufficientDetail = body.detail;
        } catch {}
        throw new InsufficientHistoryError(upper, insufficientDetail || `Asset "${upper}" has insufficient trading history on record (minimum 15 daily sessions required).`);
      }
    }
  } catch (err) {
    if (err instanceof InsufficientHistoryError) throw err;
    // Backend unavailable or timed out; emit telemetry and proceed to Direct Yahoo Finance Client Fetcher
    if (typeof window !== "undefined" && (window as any)._paq) {
      (window as any)._paq.push(["trackEvent", "Terminal Interaction", "Backend API Failover", upper]);
    }
  }

  // 2. Direct Live Yahoo Finance Client Fetcher (Resolves authentic prices & OHLCV candles directly)
  try {
    const yfLive = await fetchDirectYahooFinanceChart(symbol, period, interval);
    if (yfLive && yfLive.candles && yfLive.candles.length > 0) {
      return yfLive;
    }
  } catch (err) {
    // Yahoo query failed; emit telemetry and proceed to safe fallback
    if (typeof window !== "undefined" && (window as any)._paq) {
      (window as any)._paq.push(["trackEvent", "Terminal Interaction", "Direct Yahoo Failover", upper]);
    }
  }

  // If backend explicitly returned 404 and direct lookup found no candles, check security master before declaring unknown
  if (isNotFound) {
    try {
      const canonical = await fetchCanonicalInstrument(upper);
      if (canonical && canonical.listing_status === "ACTIVE" && canonical.classification_status === "VERIFIED") {
        throw new InsufficientHistoryError(
          upper,
          `Asset "${upper}" is a recognized ${canonical.primary_exchange || "exchange-listed"} ${canonical.security_type || "security"}, but has insufficient completed daily trading sessions on record (minimum 15 daily sessions required for multi-factor analytics).`,
          canonical
        );
      }
    } catch (e) {
      if (e instanceof InsufficientHistoryError) throw e;
    }

    const message = notFoundDetail && notFoundDetail.toLowerCase().includes("not found")
      ? notFoundDetail
      : `Asset unavailable or not found: ${notFoundDetail || `"${upper}" is not recognized on exchange tape or market data feeds.`}`;
    throw new AssetNotFoundError(upper, message);
  }

  // 3. Fallback when providers are unavailable: current-price fields MUST remain unavailable
  if (typeof window !== "undefined" && (window as any)._paq) {
    (window as any)._paq.push(["trackEvent", "Terminal Interaction", "Fallback Generator Engaged", upper]);
  }
  return generateFallbackAnalytics(symbol, period, interval);
}

/**
 * Fetches canonical instrument classification and execution eligibility from the Security Master API.
 * Authoritative endpoint: GET /api/v1/market/instruments/{symbol}
 */
export async function fetchCanonicalInstrument(
  symbol: string
): Promise<CanonicalInstrumentEnvelope | null> {
  const clean = symbol.trim().toUpperCase();
  if (!clean) return null;
  try {
    const baseUrl = getApiBaseUrl();
    const res = await fetch(`${baseUrl}/market/instruments/${encodeURIComponent(clean)}`, {
      headers: ARX_API_HEADERS,
      signal: AbortSignal.timeout(3000),
    });
    if (!res.ok) return null;
    const body = await res.json();
    return body?.instrument || (body?.symbol ? body : null);
  } catch {
    return null;
  }
}

/**
 * Authoritative Candidate Eligibility Resolution (ARX-036-D11R-FINAL Gate 3)
 *
 * Removes unjustified eligibility inference. Missing eligibility strictly evaluates to false.
 * Delisted and unverified candidates are strictly ineligible (screeningEligible = false).
 */
export function resolveCandidateEligibility(r: any): {
  screeningEligible: boolean;
  screeningStatus: string;
  screeningGeometry: string;
  diagnosticClass?: string;
} {
  const isDelisted =
    r.executionStatus === "DELISTED_SECURITY" ||
    r.execution_status === "DELISTED_SECURITY" ||
    r.isDelisted === true ||
    r.status === "DELISTED";

  const isUnverified =
    r.executionStatus === "UNVERIFIED_ASSET" ||
    r.execution_status === "UNVERIFIED_ASSET" ||
    r.status === "UNVERIFIED_ASSET";

  // Invariant 1: Delisted or Unverified securities can NEVER be screeningEligible
  if (isDelisted) {
    return {
      screeningEligible: false,
      screeningStatus: "DELISTED",
      screeningGeometry: "INACTIVE",
    };
  }

  if (isUnverified) {
    return {
      screeningEligible: false,
      screeningStatus: "UNVERIFIED",
      screeningGeometry: "OUTSIDE_TOLERANCE",
    };
  }

  // Invariant 2 (ARX-036-D11R-CLOSE Gate B / F-01):
  // screeningEligible === true strictly requires executionStatus === "IN_BUY_ZONE"
  // AND explicit backend eligibility value of true. All other combinations are noneligible.
  const rawStatus = typeof r.executionStatus === "string" && r.executionStatus.trim().length > 0
    ? r.executionStatus.trim()
    : (typeof r.execution_status === "string" ? r.execution_status.trim() : "UNKNOWN");

  const isInBuyZone = rawStatus === "IN_BUY_ZONE";
  const hasAuthoritativeTrue = r.screeningEligible === true;
  const resolvedEligible = isInBuyZone && hasAuthoritativeTrue;

  // Bounded diagnostic classification for contradictory or unverified states:
  let diagnosticClass: string | undefined = undefined;
  if (!isInBuyZone && r.screeningEligible === true) {
    diagnosticClass = "CONTRADICTORY_ELIGIBILITY_STATUS_MISMATCH";
  } else if (isInBuyZone && r.screeningEligible === false) {
    diagnosticClass = "CONTRADICTORY_BUY_ZONE_INELIGIBLE";
  } else if (isInBuyZone && typeof r.screeningEligible !== "boolean") {
    diagnosticClass = "MISSING_ELIGIBILITY_AUTHORITY";
  }

  const authoritativeStatus = typeof r.screeningStatus === "string" && r.screeningStatus.trim().length > 0
    ? r.screeningStatus.trim()
    : rawStatus;

  const authoritativeGeometry = typeof r.screeningGeometry === "string" && r.screeningGeometry.trim().length > 0
    ? r.screeningGeometry.trim()
    : (isInBuyZone ? "WITHIN_TOLERANCE" : "UNKNOWN");

  return {
    screeningEligible: resolvedEligible,
    screeningStatus: authoritativeStatus,
    screeningGeometry: authoritativeGeometry,
    ...(diagnosticClass ? { diagnosticClass } : {}),
  };
}

export type CanonicalRadarStatus = "SUCCESS" | "PARTIAL" | "ERROR" | "TIMEOUT";

/**
 * Strict Fail-Closed Radar Envelope Normalization (ARX-036-D11R-FINAL Gate 2)
 *
 * Canonical expected states:
 * - SUCCESS / COMPLETED / CANDIDATES_AVAILABLE
 * - SUCCESS / COMPLETED / GENUINELY_EMPTY
 * - PARTIAL / PARTIAL / CANDIDATES_AVAILABLE
 * - PARTIAL / PARTIAL / GENUINELY_EMPTY
 * - ERROR / FAILED / SCAN_FAILED
 *
 * Unknown, contradictory, or malformed state combinations FAIL CLOSED to ERROR.
 * Verified legacy Sprint 3 contracts are recognized only when demonstrated safety criteria are met.
 */
export function normalizeRadarEnvelopeState(data: any): {
  normalizedStatus: CanonicalRadarStatus;
  normalizedError: string | null;
  scanState: string | undefined;
  datasetState: string | undefined;
} {
  if (data?.status === "TIMEOUT") {
    return {
      normalizedStatus: "TIMEOUT",
      normalizedError: typeof data.error === "string" ? data.error : "Radar request timed out",
      scanState: typeof data?.scanState === "string" ? data.scanState : "FAILED",
      datasetState: typeof data?.datasetState === "string" ? data.datasetState : "SCAN_FAILED",
    };
  }

  const rawStatus = typeof data?.status === "string" ? data.status.trim() : undefined;
  const rawScanState = typeof data?.scanState === "string" ? data.scanState.trim() : undefined;
  const rawDatasetState = typeof data?.datasetState === "string" ? data.datasetState.trim() : undefined;
  const rawError = typeof data?.error === "string" && data.error.trim().length > 0 ? data.error.trim() : null;

  const hasModernFields = rawStatus !== undefined || rawScanState !== undefined || rawDatasetState !== undefined;

  if (hasModernFields) {
    // 1. Explicit Error / Failure states
    if (
      (rawStatus === "ERROR" && rawScanState === "FAILED" && rawDatasetState === "SCAN_FAILED") ||
      rawDatasetState === "SCAN_FAILED" ||
      rawScanState === "FAILED" ||
      rawStatus === "ERROR"
    ) {
      return {
        normalizedStatus: "ERROR",
        normalizedError: rawError ?? "Radar scan failed at dataset evaluation layer",
        scanState: rawScanState ?? "FAILED",
        datasetState: rawDatasetState ?? "SCAN_FAILED",
      };
    }

    // 2. Canonical PARTIAL tuples
    if (
      rawStatus === "PARTIAL" &&
      rawScanState === "PARTIAL" &&
      (rawDatasetState === "CANDIDATES_AVAILABLE" ||
        rawDatasetState === "GENUINELY_EMPTY" ||
        rawDatasetState === "PIPELINE_PENDING")
    ) {
      return {
        normalizedStatus: "PARTIAL",
        normalizedError: rawError,
        scanState: "PARTIAL",
        datasetState: rawDatasetState,
      };
    }

    // 3. Canonical SUCCESS tuples (Must NOT have error payload)
    if (
      rawStatus === "SUCCESS" &&
      rawScanState === "COMPLETED" &&
      (rawDatasetState === "CANDIDATES_AVAILABLE" ||
        rawDatasetState === "GENUINELY_EMPTY" ||
        rawDatasetState === "PIPELINE_PENDING") &&
      !rawError
    ) {
      return {
        normalizedStatus: "SUCCESS",
        normalizedError: null,
        scanState: "COMPLETED",
        datasetState: rawDatasetState,
      };
    }

    // 4. Contradictory, unknown, or malformed modern envelope FAILS CLOSED to ERROR
    return {
      normalizedStatus: "ERROR",
      normalizedError: rawError ?? `Unrecognized or contradictory Radar scan state tuple: [status=${rawStatus}, scanState=${rawScanState}, datasetState=${rawDatasetState}]`,
      scanState: rawScanState ?? "FAILED",
      datasetState: rawDatasetState ?? "SCAN_FAILED",
    };
  }

  // 5. Ambiguous Legacy Envelope lacking modern scan-state contracts (ARX-036-D11R-CLOSE Gate C / F-02: Option B)
  // Fail closed for ambiguous legacy envelopes lacking status/scanState/datasetState.
  // Legacy producer shapes cannot be discriminated reliably between completed and partial/timed-out scans.
  return {
    normalizedStatus: "ERROR",
    normalizedError: rawError ?? "Legacy API response lacks modern scan-state fields (status, scanState, datasetState). Cannot safely verify scan completion. Deployment requires modern backend contracts.",
    scanState: "FAILED",
    datasetState: "SCAN_FAILED",
  };
}

/**
 * Governed timeout for full-universe Radar screener candidate evaluation.
 * Measured production p95 is ~7.8s uncached, ~5ms cached; boundary enforced: [6250, 30000] ms.
 * Defaults to 15000 ms matching TACTICAL_SETUPS_TIMEOUT_MS and cold P95 execution budget.
 */
export const SCREENER_TIMEOUT_MS: number = (() => {
  const envVal = process.env.NEXT_PUBLIC_SCREENER_TIMEOUT_MS;
  if (envVal) {
    const parsed = parseInt(envVal, 10);
    if (!isNaN(parsed) && parsed >= 6250 && parsed <= 30000) {
      return parsed;
    }
  }
  return 15000;
})();

/**
 * Creates an AbortSignal tied to a timer with explicit cleanup.
 * Guarantees referenced timer retention across browser and Node.js environments.
 */
export function createTimeoutSignal(timeoutMs: number): { signal: AbortSignal; cleanup: () => void } {
  const controller = new AbortController();
  const timer = setTimeout(() => {
    const err = new Error(`The operation was aborted due to timeout (${timeoutMs}ms exceeded)`);
    err.name = "TimeoutError";
    controller.abort(err);
  }, timeoutMs);
  return {
    signal: controller.signal,
    cleanup: () => clearTimeout(timer),
  };
}

/**
 * Combines multiple AbortSignal instances into a single signal that aborts
 * when any of the input signals aborts. Falls back gracefully when AbortSignal.any is unavailable.
 */
export function combineAbortSignals(signals: (AbortSignal | undefined | null)[]): AbortSignal {
  const validSignals = signals.filter((s): s is AbortSignal => Boolean(s));
  if (validSignals.length === 0) {
    return new AbortController().signal;
  }
  if (validSignals.length === 1) {
    return validSignals[0];
  }
  if (typeof AbortSignal !== "undefined" && typeof (AbortSignal as any).any === "function") {
    return (AbortSignal as any).any(validSignals);
  }
  const controller = new AbortController();
  for (const sig of validSignals) {
    if (sig.aborted) {
      controller.abort(sig.reason);
      return controller.signal;
    }
    sig.addEventListener("abort", () => controller.abort(sig.reason), { once: true });
  }
  return controller.signal;
}

/**
 * Determines whether a screener failure is transient (timeout, network drop, 499/502/503/504),
 * rendering it eligible for bounded exponential-backoff retry.
 */
export function isTransientScreenerError(error: any, status?: string): boolean {
  if (status === "TIMEOUT") return true;
  if (!error) return false;
  const msg = typeof error === "string" ? error : (error?.message || "");
  const lower = msg.toLowerCase();
  return (
    lower.includes("timeout") ||
    lower.includes("deadline") ||
    lower.includes("abort") ||
    lower.includes("network") ||
    lower.includes("econnrefused") ||
    lower.includes("fetch failed") ||
    lower.includes("502") ||
    lower.includes("503") ||
    lower.includes("504") ||
    lower.includes("499")
  );
}

export interface RadarSnapshotSummary {
  scannerId: string;
  status: RadarCapabilityStatus;
  snapshotId: string;
  matchedCount: number | null;
  dataAsOf: string;
  generatedAt: string;
  populationDenominator: number | null;
  universeBuildId: string;
  universeId: string;
  scannedSuccessfullyCount: number | null;
  stage2OpportunityCount?: number;
  coverageStatus: string;
  freshnessStatus: string;
  reason?: string | null;
  recoveryCondition?: string | null;
  detail?: string | null;
  isRollback?: boolean;
  rollbackReason?: string | null;
  lifecycleState?: string;
  publicationDigest?: string | null;
  publicationIntegrity?: PublicationIntegrityStatus;
  publicationIntegrityVerified?: boolean;
  raw?: any;
}

/**
 * Fast, authoritative published-snapshot read for initial Radar display (<300ms).
 * Reuses active snapshot metadata (universe size, Stage 2 opportunities, market data freshness,
 * and provenance) without waiting for full 500-candidate multi-factor evaluation.
 * Never fabricates 500, 0, COMPLETE, or LIVE when snapshot state is pending/error/stale.
 */
export async function fetchRadarSnapshot(options?: {
  signal?: AbortSignal;
  timeoutMs?: number;
}): Promise<RadarSnapshotSummary | null> {
  const effectiveTimeout = options?.timeoutMs ?? 4000;
  const { signal: timeoutSignal, cleanup: cleanupTimeout } = createTimeoutSignal(effectiveTimeout);
  const fetchSignal = combineAbortSignals([options?.signal, timeoutSignal]);

  try {
    const baseUrl = getApiBaseUrl();
    const res = await fetch(`${baseUrl}/screener/vcp/snapshot`, {
      headers: ARX_API_HEADERS,
      signal: fetchSignal,
    });
    if (!res.ok) {
      console.warn(`VCP snapshot fetch failed: HTTP ${res.status}`);
      return null;
    }
    const data = await res.json();
    if (!data || typeof data !== "object") return null;

    const snapshotId = data.snapshot_id || data.snapshot?.snapshot_id || "";
    const isRollback = Boolean(data.is_rollback || data.isRollback);
    const freshnessRaw = typeof data.freshness?.status === "string" ? data.freshness.status : undefined;
    const isStale = data.status === "STALE" || freshnessRaw === "STALE";
    const isError = data.status === "ERROR";

    const rawPopDenom =
      typeof data.coverage?.scanned_successfully_count === "number" && data.coverage.scanned_successfully_count > 0
        ? data.coverage.scanned_successfully_count
        : typeof data.universe?.eligible_universe_count === "number" && data.universe.eligible_universe_count > 0
        ? data.universe.eligible_universe_count
        : typeof data.universe?.source_population_count === "number" && data.universe.source_population_count > 0
        ? data.universe.source_population_count
        : typeof data.snapshot?.universe_size === "number" && !isError && data.status === "AVAILABLE"
        ? data.snapshot.universe_size
        : null;

    const rawMatched =
      typeof data.matched_count === "number" &&
      Number.isInteger(data.matched_count) &&
      data.matched_count >= 0
        ? data.matched_count
        : null;

    const status: RadarCapabilityStatus = isError
      ? "ERROR"
      : isRollback || isStale || data.status !== "AVAILABLE" || rawMatched === null
      ? "PIPELINE_PENDING"
      : "AVAILABLE";

    const buildId =
      data.universe?.universe_build_id ||
      data.provenance?.universe_metadata?.universe_build_id ||
      "";
    const univId =
      data.provenance?.universe_metadata?.display_name ||
      data.universe?.scope_class ||
      "ARX_US_EQUITIES";
    const stage2Count =
      status === "AVAILABLE" && typeof data.coverage?.stage_2_opportunity_count === "number"
        ? data.coverage.stage_2_opportunity_count
        : undefined;

    const rawScanned =
      typeof data.coverage?.scanned_successfully_count === "number"
        ? data.coverage.scanned_successfully_count
        : status === "AVAILABLE"
        ? rawPopDenom
        : 0;

    const coverageStatus =
      typeof data.coverage?.coverage_status === "string" && data.coverage.coverage_status
        ? data.coverage.coverage_status
        : isRollback
        ? "ROLLED_BACK"
        : isError
        ? "UNAVAILABLE"
        : isStale
        ? "STALE"
        : status === "AVAILABLE"
        ? "COMPLETE"
        : "PENDING";

    const freshnessStatus = isStale
      ? "STALE"
      : freshnessRaw || (status === "AVAILABLE" ? "LIVE" : "UNKNOWN");

    let publicationIntegrity: PublicationIntegrityStatus =
      status === "PIPELINE_PENDING" ? "PENDING" : "NOT_VERIFIED";
    if (isRollback || data.publication_integrity === "ROLLBACK" || data.publicationIntegrity === "ROLLBACK") {
      publicationIntegrity = "ROLLBACK";
    } else if (
      status === "AVAILABLE" &&
      !isStale &&
      (data.publicationIntegrity === "VERIFIED" || data.publication_integrity === "VERIFIED") &&
      (data.publicationIntegrityVerified === true || data.publication_integrity_verified === true)
    ) {
      publicationIntegrity = "VERIFIED";
    } else if (data.publication_integrity === "PENDING" || data.publicationIntegrity === "PENDING") {
      publicationIntegrity = "PENDING";
    }

    return {
      scannerId: data.scanner_id || "MINERVINI_VCP",
      status,
      snapshotId,
      matchedCount: status === "AVAILABLE" ? rawMatched : null,
      dataAsOf: data.data_as_of || data.freshness?.data_as_of || "",
      generatedAt: data.generated_at || data.freshness?.generated_at || "",
      populationDenominator: rawPopDenom,
      universeBuildId: buildId,
      universeId: univId,
      scannedSuccessfullyCount: rawScanned,
      stage2OpportunityCount: stage2Count,
      coverageStatus,
      freshnessStatus,
      reason: isStale ? "STALE_SNAPSHOT" : (data.reason ?? data.coverage?.failure_reason ?? null),
      recoveryCondition: data.recovery_condition ?? data.recoveryCondition ?? null,
      detail: data.detail ?? data.freshness?.rationale ?? null,
      isRollback,
      rollbackReason: data.rollback_reason ?? data.rollbackReason ?? null,
      lifecycleState: data.lifecycle_state ?? data.lifecycleState ?? (isStale ? "STALE_SNAPSHOT" : undefined),
      publicationDigest: data.universe?.membership_hash ?? data.publication_digest ?? null,
      publicationIntegrity,
      publicationIntegrityVerified: publicationIntegrity === "VERIFIED",
      raw: data,
    };
  } catch (err) {
    console.warn("fetchRadarSnapshot error:", err);
    return null;
  } finally {
    cleanupTimeout();
  }
}

export async function fetchScreenerGems(
  model: string = "all",
  universe?: string,
  options?: { signal?: AbortSignal; timeoutMs?: number }
): Promise<ScreenerResponse> {
  const effectiveTimeout = options?.timeoutMs ?? SCREENER_TIMEOUT_MS;
  const { signal: timeoutSignal, cleanup: cleanupTimeout } = createTimeoutSignal(effectiveTimeout);
  const combinedSignal = combineAbortSignals([options?.signal, timeoutSignal]);

  try {
    const baseUrl = getApiBaseUrl();
    const univParam = universe ? `&universe=${encodeURIComponent(universe)}` : "";
    const res = await fetch(`${baseUrl}/screener/run?filter_type=${encodeURIComponent(model)}${univParam}`, {
      headers: ARX_API_HEADERS,
      signal: combinedSignal,
    });
    if (res.ok) {
      const data = await res.json();
      const rawCandidates = Array.isArray(data?.candidates)
        ? data.candidates
        : Array.isArray(data?.results)
        ? data.results
        : [];
      const capabilities: RadarCapabilities | undefined =
        data &&
        typeof data === "object" &&
        data.capabilities &&
        typeof data.capabilities === "object" &&
        !Array.isArray(data.capabilities) &&
        Object.keys(data.capabilities).length > 0
          ? normalizeRadarCapabilities(data.capabilities as Partial<RadarCapabilities>)
          : undefined;

      const candidates: GemCandidate[] = rawCandidates.map((r: any) => {
        const confluenceVal = typeof r.confluenceScore === "number" && Number.isFinite(r.confluenceScore)
          ? Math.round(r.confluenceScore)
          : null;
        const gemVal = typeof r.gemScore === "number" && Number.isFinite(r.gemScore)
          ? Math.round(r.gemScore)
          : null;
        const eligibility = resolveCandidateEligibility(r);

        return {
          ticker: r.ticker || r.symbol || r.companyName || "UNKNOWN",
          composite_score: confluenceVal,
          confluenceScore: confluenceVal,
          gemScore: gemVal,
          companyName: r.companyName || r.name || null,
          expert_model: r.expertArchetype || null,
          categories: Array.isArray(r.categories)
            ? (r.categories.filter((c: any) => ["VALUE_GARP", "VCP", "SMART_MONEY"].includes(c)) as CanonicalRadarCategory[])
            : [],
          categoryEvidence: (r.categoryEvidence && typeof r.categoryEvidence === "object") ? r.categoryEvidence : {},
          smartMoneyCoverageStatus: r.smartMoneyCoverageStatus ?? null,
          peg_ratio: r.peg_ratio,
          roic_pct: r.roic_pct,
          gross_margin_pct: r.gross_margin_pct,
          risk_rating: r.confluenceRating || "Medium",
          investment_thesis: r.entryThesis || "",
          primary_catalyst: r.catalyst || "",
          factor_verdict: r.executionStatus || "WAITING_PULLBACK",
          dna_verdict: r.confluenceRating || "",
          current_price: (typeof (r.currentPrice ?? r.current_price) === "number" && Number.isFinite(r.currentPrice ?? r.current_price) && (r.currentPrice ?? r.current_price) > 0)
            ? Number((r.currentPrice ?? r.current_price).toFixed(2))
            : null,
          priceBasis: r.priceBasis ?? null,
          priceDate: r.priceDate ?? null,
          execution_status: r.executionStatus || r.execution_status,
          screeningStatus: eligibility.screeningStatus,
          screeningGeometry: eligibility.screeningGeometry,
          screeningEligible: eligibility.screeningEligible,
          rvol: typeof r.rvol === "string" ? r.rvol : null,
          riskRewardRatio: typeof r.riskRewardRatio === "number" ? r.riskRewardRatio : null,
          decisionState: r.decisionState || "UNVERIFIED_SETUP",
          decisionStateLabel: r.decisionStateLabel || (r.decisionState === "ACTIONABLE_SETUP" ? "Discovery Candidate — Analyze for Trigger" : "Unverified Setup"),
          // Invariant: Screener output is discovery-only. Canonical actionability strictly requires Single-Asset DecisionTrace.
          isActionable: false,
          canSizeTrade: false,
          allowedActions: Array.isArray(r.allowedActions)
            ? r.allowedActions
            : (Array.isArray(r.allowed_actions) ? r.allowed_actions : []),
          disqualificationReason: r.disqualificationReason ?? "Discovery candidate: Open in Analysis hub to evaluate canonical DecisionTrace.",
          decisionContextId: r.decisionContextId,
          opportunityExplanation: r.opportunityExplanation || r.entryThesis || r.investment_thesis || "",
          stageClassification: r.stageClassification,
          stagePhase: r.stagePhase,
          vcpStage: r.vcpStage,
          stageProvenance: r.stageProvenance,
        };
      });

      const stateNorm = normalizeRadarEnvelopeState(data);

      return {
        total_candidates: candidates.length,
        gems_found: candidates.length,
        ...(capabilities ? { capabilities } : {}),
        population: (data as any)?.population || undefined,
        results: candidates,
        status: stateNorm.normalizedStatus,
        scanState: stateNorm.scanState,
        datasetState: stateNorm.datasetState,
        partialErrors: Array.isArray(data.partialErrors) ? data.partialErrors : undefined,
        filterCapabilityStatus: (data as any)?.filterCapabilityStatus ?? null,
        filterReason: (data as any)?.filterReason ?? null,
        filterRecoveryCondition: (data as any)?.filterRecoveryCondition ?? null,
        error: stateNorm.normalizedError,
        activeUniverseId: (data as any)?.activeUniverseId,
        universeScope: (data as any)?.universeScope,
        activeUniverseBuildId: (data as any)?.activeUniverseBuildId,
        stage2OpportunityCount: (data as any)?.stage2OpportunityCount,
        nonStage2DiagnosticCount: (data as any)?.nonStage2DiagnosticCount,
        totalEvaluated: (data as any)?.totalEvaluated,
        marketDataAsOf: (data as any)?.marketDataAsOf,
        marketDataOldestAsOf: (data as any)?.marketDataOldestAsOf,
        marketDataMixedDates: (data as any)?.marketDataMixedDates,
        marketDataTimestamp: (data as any)?.marketDataTimestamp,
        activeView: (data as any)?.activeView,
      };
    } else {
      console.warn(`Screener API HTTP error: ${res.status} ${res.statusText}`);
      return {
        total_candidates: 0,
        gems_found: 0,
        results: [],
        status: "ERROR",
        error: `HTTP ${res.status}: ${res.statusText || "Screener service error"}`,
      };
    }
  } catch (err: any) {
    const isCallerAborted = Boolean(options?.signal?.aborted);
    const isTimeout =
      !isCallerAborted &&
      (timeoutSignal.aborted ||
        err?.name === "AbortError" ||
        (err instanceof Error && err.name === "AbortError") ||
        (typeof err?.message === "string" && err.message.toLowerCase().includes("timeout")));
    const errMsg = isCallerAborted
      ? "Screener request cancelled"
      : isTimeout
      ? `Screener API request timed out (deadline ${effectiveTimeout}ms exceeded)`
      : (err instanceof Error ? err.message : "Failed to connect to screener service");
    console.warn("Screener API error:", errMsg);
    return {
      total_candidates: 0,
      gems_found: 0,
      results: [],
      status: isTimeout ? "TIMEOUT" : "ERROR",
      error: errMsg,
    };
  } finally {
    cleanupTimeout();
  }

  // Epistemic Invariant: Zero synthetic fallback catalog data
  return {
    total_candidates: 0,
    gems_found: 0,
    results: [],
    status: "ERROR",
    error: "Screener API unavailable",
  };
}

/**
 * Fetches deterministic VCP classification explainability for a symbol based on
 * the active production snapshot evaluation context.
 * Strict read-only diagnostic reconstruction with bitemporal cutoff enforcement.
 */
export async function fetchVCPExplain(symbol: string): Promise<VCPExplainResponse | null> {
  const clean = symbol.trim().toUpperCase();
  if (!clean) return null;
  try {
    const baseUrl = getApiBaseUrl();
    const res = await fetch(`${baseUrl}/screener/vcp/explain/${encodeURIComponent(clean)}`, {
      headers: ARX_API_HEADERS,
      signal: AbortSignal.timeout(6000),
    });
    if (res.ok) {
      return await res.json();
    }
    return null;
  } catch (err) {
    console.warn(`VCP explain fetch failed for ${clean}:`, err);
    return null;
  }
}

/**
 * Governed timeout for full-universe tactical setups calculation across candidate assets.
 * Aligned with cold P95 execution budget and approved client reliability headroom (>= 5000 * 1.25, <= 30000ms).
 */
export const TACTICAL_SETUPS_TIMEOUT_MS = 15000;

export async function fetchTacticalSetups(tickers?: string[], userRole: string = "LONG_TERM"): Promise<TradeSetupSpec[]> {
  const baseUrl = getApiBaseUrl();
  const tickerParam = tickers && tickers.length > 0 ? `&tickers=${encodeURIComponent(tickers.join(","))}` : "";
  const res = await fetch(`${baseUrl}/analytics/setups?user_role=${encodeURIComponent(userRole)}${tickerParam}`, {
    headers: ARX_API_HEADERS,
    signal: AbortSignal.timeout(TACTICAL_SETUPS_TIMEOUT_MS),
  });

  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    throw new Error(`Failed to fetch tactical setups (${res.status}): ${errText || res.statusText}`);
  }

  const data = await res.json();
  if (data && Array.isArray(data.setups)) {
    return data.setups;
  }
  throw new Error("Malformed tactical setups response from API");
}

export async function fetchTacticalSetupForTicker(ticker: string, userRole: string = "LONG_TERM"): Promise<TradeSetupSpec | null> {
  const upper = ticker.trim().toUpperCase();
  if (!upper) return null;
  const baseUrl = getApiBaseUrl();

  const res = await fetch(`${baseUrl}/analytics/setups/${encodeURIComponent(upper)}?user_role=${encodeURIComponent(userRole)}`, {
    headers: ARX_API_HEADERS,
    signal: AbortSignal.timeout(6000),
  });

  if (res.status === 404) {
    return null;
  }

  const rawText = await res.text().catch(() => "");
  let data: any = null;
  if (rawText) {
    try {
      data = JSON.parse(rawText);
    } catch {
      // Body is plain text or non-JSON
    }
  }

  if (res.ok) {
    if (data && typeof data === "object" && data.ticker) {
      return data as TradeSetupSpec;
    }
    throw new Error(`Malformed tactical setup response for ${upper}: missing ticker field`);
  }

  const errorDetail = (data && data.detail) ? data.detail : (rawText || res.statusText);
  throw new Error(`Failed to fetch tactical setup for ${upper} (${res.status}): ${errorDetail}`);
}

export async function fetchMacroRibbon(): Promise<any> {
  try {
    const baseUrl = getApiBaseUrl();
    const res = await fetch(`${baseUrl}/macro/ribbon`, {
      headers: ARX_API_HEADERS,
      signal: AbortSignal.timeout(4000),
    });
    if (res.ok) {
      return await res.json();
    }
  } catch (err) {
    console.warn("Macro ribbon API fetch failed:", err);
  }
  return null;
}

export async function fetchUnifiedCockpitStateFromApi(): Promise<any> {
  try {
    const baseUrl = getApiBaseUrl();
    const res = await fetch(`${baseUrl}/cockpit/state`, {
      headers: ARX_API_HEADERS,
      signal: AbortSignal.timeout(4000),
    });
    if (res.ok) {
      return await res.json();
    }
  } catch (err) {
    console.warn("Unified cockpit state API fetch failed:", err);
  }
  return null;
}

export interface SmartMoneyFetchOptions {
  /** If true, network errors, timeouts, HTTP non-2xx, and malformed JSON throw instead of returning fallback. */
  throwOnError?: boolean;
  /** If false, fallback fixtures will not be returned on error. Defaults to true for backwards compatibility. */
  allowFallback?: boolean;
}

/**
 * Validates that an API response adheres to the runtime shape of SmartMoneyOverview.
 * Enforces that feed sections (congress_trades, sec_insider_trades, options_flow), if present,
 * must be valid arrays and not corrupt types.
 * Requires at least one recognized feed array or overview property.
 */
export function isValidSmartMoneyPayload(data: unknown): data is SmartMoneyOverview {
  if (!data || typeof data !== "object" || Array.isArray(data)) {
    return false;
  }

  const record = data as Record<string, unknown>;

  // If congress_trades is defined and non-null, it MUST be an Array
  if ("congress_trades" in record && record.congress_trades !== null && record.congress_trades !== undefined) {
    if (!Array.isArray(record.congress_trades)) {
      return false;
    }
  }

  // If sec_insider_trades is defined and non-null, it MUST be an Array
  if ("sec_insider_trades" in record && record.sec_insider_trades !== null && record.sec_insider_trades !== undefined) {
    if (!Array.isArray(record.sec_insider_trades)) {
      return false;
    }
  }

  // If options_flow is defined and non-null, it MUST be an Array
  if ("options_flow" in record && record.options_flow !== null && record.options_flow !== undefined) {
    if (!Array.isArray(record.options_flow)) {
      return false;
    }
  }

  // A valid payload must contain at least one recognized feed array or recognized overview field
  const hasRecognizedFeed =
    Array.isArray(record.congress_trades) ||
    Array.isArray(record.sec_insider_trades) ||
    Array.isArray(record.options_flow);

  const hasOverviewField =
    "total_congress_filings_30d" in record ||
    "net_political_sentiment" in record ||
    "status" in record ||
    "regulatory_sources" in record;

  return hasRecognizedFeed || hasOverviewField;
}

/**
 * Classifies the source provenance of a Smart Money API response or raw payload.
 *
 * Epistemic Rules:
 * 1. An explicit unavailable status ("UNAVAILABLE", "OFFLINE", "DISCONNECTED", "PIPELINE_PENDING")
 *    or available === false fails closed to "unavailable".
 * 2. Mixed feeds ("MIXED") return "mixed".
 * 3. Verified curated datasets ("CURATED", is_live === false, or disclosure citing Curated)
 *    return "curated".
 * 4. Verified live feeds MUST be accompanied by usable observation arrays (congress_trades,
 *    sec_insider_trades, or options_flow). A status-only or metadata-only payload
 *    (e.g., status: "LIVE" with only regulatory_sources) NEVER proves live connectivity
 *    and fails closed to "unavailable".
 * 5. If observation arrays are present but the payload lacks verified live markers (unannotated
 *    legacy archive), it is treated as "curated" and NEVER promoted to live.
 * 6. Default fails closed to "unavailable".
 */
export function classifySmartMoneyProvenance(
  data: unknown
): "live" | "curated" | "mixed" | "fallback" | "unavailable" {
  if (!data || typeof data !== "object" || Array.isArray(data)) {
    return "unavailable";
  }

  const record = data as Record<string, unknown>;

  if (record._dataSource === "fallback") {
    return "fallback";
  }
  if (record._dataSource === "unavailable") {
    return "unavailable";
  }

  // Unavailable markers fail closed
  if (record.available === false) {
    return "unavailable";
  }

  const rawStatus = typeof record.status === "string" ? record.status.trim().toUpperCase() : "";
  if (
    rawStatus === "UNAVAILABLE" ||
    rawStatus === "OFFLINE" ||
    rawStatus === "DISCONNECTED" ||
    rawStatus === "PIPELINE_PENDING"
  ) {
    return "unavailable";
  }

  if (rawStatus === "MIXED") {
    return "mixed";
  }

  // Explicit curated status
  if (rawStatus === "CURATED") {
    return "curated";
  }

  // Explicit non-live flag
  if (record.is_live === false) {
    return "curated";
  }

  // Curated disclosure text
  if (typeof record.disclosure === "string" && record.disclosure.toLowerCase().includes("curated")) {
    return "curated";
  }

  // Check for presence of observation arrays
  const hasObservationArrays =
    Array.isArray(record.congress_trades) ||
    Array.isArray(record.sec_insider_trades) ||
    Array.isArray(record.options_flow);

  // Status-only / metadata-only responses without observations fail closed
  if (!hasObservationArrays) {
    return "unavailable";
  }

  // Explicit verified live source with observations
  if (rawStatus === "LIVE" || record.is_live === true) {
    return "live";
  }

  // Unannotated observation payload (legacy archive without status) defaults to curated, never live
  return "curated";
}

export async function fetchSmartMoneyOverview(options?: SmartMoneyFetchOptions): Promise<SmartMoneyOverview> {
  const shouldThrow = Boolean(options?.throwOnError || options?.allowFallback === false);
  try {
    const baseUrl = getApiBaseUrl();
    const res = await fetch(`${baseUrl}/smart-money/overview?include_curated=true`, {
      headers: ARX_API_HEADERS,
      signal: AbortSignal.timeout(8000),
    });
    if (res.ok) {
      const data = await res.json();
      if (isValidSmartMoneyPayload(data)) {
        const provenance = classifySmartMoneyProvenance(data);
        return {
          ...data,
          _dataSource: provenance,
        };
      }
      if (shouldThrow) {
        throw new Error("Smart money overview response failed runtime shape validation");
      }
    } else {
      if (shouldThrow) {
        throw new Error(`Smart money overview fetch failed with HTTP status ${res.status}`);
      }
    }
  } catch (err) {
    if (shouldThrow) {
      throw err;
    }
    console.warn("Smart money overview API fallback:", err);
  }

  return {
    _dataSource: "fallback" as const,
    "total_congress_filings_30d": 14,
  "total_sec_insiders_30d": 5,
  "net_political_sentiment": "Bullish (91.7% Purchases)",
  "top_congress_bought_sector": "AI Infrastructure, Semis & GLP-1",
  "unusual_flow_volume_today": null,
  "call_to_put_dollar_ratio": null,
  "late_filers_count": 2,
  "fresh_trades_count": 22,
  "congress_trades": [
    {
      "id": "cong-pltr-1",
      "politician": "Dan Crenshaw (R-TX)",
      "chamber": "House",
      "ticker": "PLTR",
      "asset_name": "Palantir Technologies",
      "sector": "Defense & Enterprise AI",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$50,000 - $100,000",
      "filing_date": "2026-08-27",
      "transaction_date": "2026-08-15",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 12,
      "performance_since_pct": 12.1,
      "sentiment": "Strong Bullish",
      "signal_strength": 95,
      "details": {
        "committee_assignments": [
          "Energy & Commerce",
          "House Permanent Select Committee on Intelligence"
        ],
        "legislative_conflict_thesis": "Direct oversight of intelligence community software procurement and defense AI telemetry systems.",
        "historical_win_rate_pct": 74.0,
        "annualized_tech_alpha_pct": 29.4,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Rapid filing within 12 days of execution.",
        "key_catalyst": "AIP platform commercial bootcamps conversion and US Army TITAN contract ramp."
      },
      "legislative_alignment_score": 87,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 95,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-late-nvda",
      "politician": "Tommy Tuberville (R-AL)",
      "chamber": "Senate",
      "ticker": "NVDA",
      "asset_name": "NVIDIA Corporation",
      "sector": "Semiconductors & AI Hardware",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$250,000 - $500,000",
      "filing_date": "2026-08-26",
      "transaction_date": "2026-06-29",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 58,
      "performance_since_pct": 21.4,
      "sentiment": "Strong Bullish",
      "signal_strength": 92,
      "details": {
        "committee_assignments": [
          "Senate Armed Services"
        ],
        "legislative_conflict_thesis": "Late disclosure past 45-day statutory STOCK Act deadline following NDAA high-performance computing appropriations vote.",
        "historical_win_rate_pct": 64.5,
        "annualized_tech_alpha_pct": 18.4,
        "source_filing_url": "https://efdsearch.senate.gov",
        "stock_act_compliance": "Non-compliant (58 days latency vs 45-day statutory limit).",
        "key_catalyst": "Blackwell enterprise deployment and DoD classified AI cluster orders."
      },
      "legislative_alignment_score": 88,
      "staleness_status": "LATE_FILER",
      "staleness_badge": "\ud83d\uded1 Late Filer (58d Lag)",
      "staleness_warning": "Filed 58 days late (exceeds statutory 45d window) \u2014 high risk of priced-in mean reversion.",
      "staleness_penalty": 32,
      "effective_signal_strength": 60,
      "compliance_tier": "Non-Compliant (>45 Days Late)"
    },
    {
      "id": "cong-late-tsla",
      "politician": "Ro Khanna (D-CA)",
      "chamber": "House",
      "ticker": "TSLA",
      "asset_name": "Tesla Inc.",
      "sector": "Autonomous Mobility & AI Compute",
      "transaction_type": "Sale (Partial)",
      "amount_range": "$100,000 - $250,000",
      "filing_date": "2026-08-25",
      "transaction_date": "2026-07-07",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 49,
      "performance_since_pct": -4.2,
      "sentiment": "Bearish / Trimming",
      "signal_strength": 80,
      "details": {
        "committee_assignments": [
          "Armed Services (Cyber & Innovative Technologies)",
          "Oversight & Accountability"
        ],
        "legislative_conflict_thesis": "Late filing exceeding statutory window ahead of federal autonomous vehicle regulatory hearings.",
        "historical_win_rate_pct": 69.2,
        "annualized_tech_alpha_pct": 21.5,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Non-compliant (49 days latency vs 45-day statutory limit).",
        "key_catalyst": "FSD V13 regulatory approval timeline and Robotaxi autonomous permit reviews."
      },
      "legislative_alignment_score": 89,
      "staleness_status": "LATE_FILER",
      "staleness_badge": "\ud83d\uded1 Late Filer (49d Lag)",
      "staleness_warning": "Filed 49 days late (exceeds statutory 45d window) \u2014 high risk of priced-in mean reversion.",
      "staleness_penalty": 32,
      "effective_signal_strength": 48,
      "compliance_tier": "Non-Compliant (>45 Days Late)"
    },
    {
      "id": "cong-crwd-1",
      "politician": "John Curtis (R-UT)",
      "chamber": "House",
      "ticker": "CRWD",
      "asset_name": "CrowdStrike Holdings",
      "sector": "Cybersecurity",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$100,000 - $250,000",
      "filing_date": "2026-08-24",
      "transaction_date": "2026-08-11",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 13,
      "performance_since_pct": 16.5,
      "sentiment": "Strong Bullish",
      "signal_strength": 93,
      "details": {
        "committee_assignments": [
          "Energy & Commerce",
          "Communications & Technology"
        ],
        "legislative_conflict_thesis": "CISA and SEC mandatory 4-day cyber incident reporting requirements expanding enterprise Falcon platform lock-in.",
        "historical_win_rate_pct": 72.4,
        "annualized_tech_alpha_pct": 24.8,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Prompt filing.",
        "key_catalyst": "Resilient multi-module ARR expansion and cloud security platform consolidation."
      },
      "legislative_alignment_score": 90,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 93,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-vrt-1",
      "politician": "Tommy Tuberville (R-AL)",
      "chamber": "Senate",
      "ticker": "VRT",
      "asset_name": "Vertiv Holdings Co",
      "sector": "AI Datacenter Power & Liquid Cooling",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$250,000 - $500,000",
      "filing_date": "2026-08-23",
      "transaction_date": "2026-08-08",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 15,
      "performance_since_pct": 18.2,
      "sentiment": "Strong Bullish",
      "signal_strength": 97,
      "details": {
        "committee_assignments": [
          "Senate Armed Services",
          "Veterans' Affairs"
        ],
        "legislative_conflict_thesis": "Federal power grid resilience initiatives and high-density liquid cooling standards for sovereign compute facilities.",
        "historical_win_rate_pct": 68.0,
        "annualized_tech_alpha_pct": 28.6,
        "source_filing_url": "https://efdsearch.senate.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "Direct-to-chip liquid cooling backlog expansion supporting NVIDIA Blackwell & Rubin clusters."
      },
      "legislative_alignment_score": 92,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 97,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-lly-1",
      "politician": "Tommy Tuberville (R-AL)",
      "chamber": "Senate",
      "ticker": "LLY",
      "asset_name": "Eli Lilly & Co.",
      "sector": "Healthcare / GLP-1",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$100,000 - $250,000",
      "filing_date": "2026-08-22",
      "transaction_date": "2026-08-07",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 15,
      "performance_since_pct": 5.2,
      "sentiment": "Bullish",
      "signal_strength": 88,
      "details": {
        "committee_assignments": [
          "Senate Armed Services",
          "Agriculture, Nutrition & Forestry",
          "Veterans' Affairs"
        ],
        "legislative_conflict_thesis": "VA healthcare system drug formulary inclusion and domestic pharmaceutical manufacturing tax incentives.",
        "historical_win_rate_pct": 64.5,
        "annualized_tech_alpha_pct": 18.4,
        "source_filing_url": "https://efdsearch.senate.gov",
        "stock_act_compliance": "Filed within statutory 45-day window (15 days lag).",
        "key_catalyst": "Retatrutide Phase 3 triple-hormone agonist weight loss trial readouts."
      },
      "legislative_alignment_score": 69,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 88,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-tsm-1",
      "politician": "Mark Green (R-TN)",
      "chamber": "House",
      "ticker": "TSM",
      "asset_name": "Taiwan Semiconductor Mfg",
      "sector": "Semiconductors / Foundry",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$500,000 - $1,000,000",
      "filing_date": "2026-08-19",
      "transaction_date": "2026-08-04",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 15,
      "performance_since_pct": 9.3,
      "sentiment": "Strong Bullish",
      "signal_strength": 91,
      "details": {
        "committee_assignments": [
          "Homeland Security (Chairman)",
          "Foreign Affairs"
        ],
        "legislative_conflict_thesis": "Critical oversight on Pacific supply chains and domestic CHIPS Act Arizona fab direct grant disbursements.",
        "historical_win_rate_pct": 73.2,
        "annualized_tech_alpha_pct": 25.1,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Timely compliance within standard window.",
        "key_catalyst": "2nm gate-all-around high volume manufacturing ramp and Arizona Fab 1 full production certification."
      },
      "legislative_alignment_score": 93,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 91,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-nvo-1",
      "politician": "Michael McCaul (R-TX)",
      "chamber": "House",
      "ticker": "NVO",
      "asset_name": "Novo Nordisk A/S",
      "sector": "Healthcare / GLP-1",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$250,000 - $500,000",
      "filing_date": "2026-08-18",
      "transaction_date": "2026-08-02",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 16,
      "performance_since_pct": 6.4,
      "sentiment": "Strong Bullish",
      "signal_strength": 92,
      "details": {
        "committee_assignments": [
          "Foreign Affairs Committee (Chairman)",
          "Homeland Security"
        ],
        "legislative_conflict_thesis": "Transatlantic pharmaceutical supply chain discussions and federal healthcare Medicare GLP-1 reimbursement expansion deliberations.",
        "historical_win_rate_pct": 71.0,
        "annualized_tech_alpha_pct": 22.8,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Filed within statutory 45-day window (16 days lag).",
        "key_catalyst": "Phase 3 Amycretin oral pill clinical readout and Catalent fill-finish manufacturing expansion."
      },
      "legislative_alignment_score": 63,
      "staleness_status": "NORMAL",
      "staleness_badge": "\u23f3 Standard Lag (16-30d)",
      "staleness_warning": null,
      "staleness_penalty": 5,
      "effective_signal_strength": 87,
      "compliance_tier": "Compliant (Within 30 Days)"
    },
    {
      "id": "cong-ge-1",
      "politician": "Michael McCaul (R-TX)",
      "chamber": "House",
      "ticker": "GE",
      "asset_name": "GE Aerospace",
      "sector": "Aerospace & Defense Propulsion",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$100,000 - $250,000",
      "filing_date": "2026-08-18",
      "transaction_date": "2026-08-02",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 16,
      "performance_since_pct": 8.1,
      "sentiment": "Strong Bullish",
      "signal_strength": 90,
      "details": {
        "committee_assignments": [
          "Foreign Affairs (Chairman)"
        ],
        "legislative_conflict_thesis": "Foreign military sales approvals (FMS) for F-35/F-15 engine programs and commercial widebody aftermarket cycles.",
        "historical_win_rate_pct": 71.0,
        "annualized_tech_alpha_pct": 22.8,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Standard statutory window.",
        "key_catalyst": "High-margin commercial aftermarket LEAP shop visits and next-gen adaptive military engine contracts."
      },
      "legislative_alignment_score": 86,
      "staleness_status": "NORMAL",
      "staleness_badge": "\u23f3 Standard Lag (16-30d)",
      "staleness_warning": null,
      "staleness_penalty": 5,
      "effective_signal_strength": 85,
      "compliance_tier": "Compliant (Within 30 Days)"
    },
    {
      "id": "cong-msft-1",
      "politician": "Ro Khanna (D-CA)",
      "chamber": "House",
      "ticker": "MSFT",
      "asset_name": "Microsoft Corp.",
      "sector": "Enterprise Cloud & AI",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$500,000 - $1,000,000",
      "filing_date": "2026-08-15",
      "transaction_date": "2026-07-30",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 16,
      "performance_since_pct": 3.8,
      "sentiment": "Bullish",
      "signal_strength": 86,
      "details": {
        "committee_assignments": [
          "Armed Services (Cyber & Innovative Technologies)",
          "Oversight & Accountability"
        ],
        "legislative_conflict_thesis": "Federal Department of Defense enterprise cloud modernization and cybersecurity contract renewal cycles.",
        "historical_win_rate_pct": 69.2,
        "annualized_tech_alpha_pct": 21.5,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Filed within statutory 45-day window (16 days lag).",
        "key_catalyst": "Azure OpenAI enterprise copilot ARR expansion and Pentagon multi-cloud contract deployments."
      },
      "legislative_alignment_score": 96,
      "staleness_status": "NORMAL",
      "staleness_badge": "\u23f3 Standard Lag (16-30d)",
      "staleness_warning": null,
      "staleness_penalty": 5,
      "effective_signal_strength": 81,
      "compliance_tier": "Compliant (Within 30 Days)"
    },
    {
      "id": "cong-amd-1",
      "politician": "Ro Khanna (D-CA)",
      "chamber": "House",
      "ticker": "AMD",
      "asset_name": "Advanced Micro Devices",
      "sector": "Semiconductors / AI Accelerators",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$250,000 - $500,000",
      "filing_date": "2026-08-15",
      "transaction_date": "2026-07-30",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 16,
      "performance_since_pct": 7.9,
      "sentiment": "Bullish",
      "signal_strength": 89,
      "details": {
        "committee_assignments": [
          "Armed Services (Cyber & Innovative Technologies)"
        ],
        "legislative_conflict_thesis": "Open-source ROCm AI software ecosystem promotion and Department of Energy supercomputing grants.",
        "historical_win_rate_pct": 69.2,
        "annualized_tech_alpha_pct": 21.5,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Standard filing window.",
        "key_catalyst": "MI350X & MI400 accelerator deliveries to major Tier-2 cloud and hyperscaler accounts."
      },
      "legislative_alignment_score": 92,
      "staleness_status": "NORMAL",
      "staleness_badge": "\u23f3 Standard Lag (16-30d)",
      "staleness_warning": null,
      "staleness_penalty": 5,
      "effective_signal_strength": 84,
      "compliance_tier": "Compliant (Within 30 Days)"
    },
    {
      "id": "cong-nvda-1",
      "politician": "Nancy Pelosi (D-CA)",
      "chamber": "House",
      "ticker": "NVDA",
      "asset_name": "NVIDIA Corporation",
      "sector": "Semiconductors / AI",
      "transaction_type": "Purchase (Call Options)",
      "amount_range": "$1,000,000 - $5,000,000",
      "filing_date": "2026-08-14",
      "transaction_date": "2026-07-28",
      "strike_price": "$180 Calls",
      "days_to_filing": 17,
      "performance_since_pct": 14.8,
      "sentiment": "Strong Bullish",
      "signal_strength": 98,
      "details": {
        "committee_assignments": [
          "Former Speaker",
          "House Democratic Leadership",
          "Appropriations (Prior)"
        ],
        "legislative_conflict_thesis": "Strategic timing ahead of federal AI compute export rule revisions and next-generation datacenter infrastructure appropriations.",
        "historical_win_rate_pct": 78.5,
        "annualized_tech_alpha_pct": 34.2,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Filed within statutory 45-day window (17 days lag).",
        "key_catalyst": "Massive sovereign AI datacenter orders and enterprise Rubin GPU ramp."
      },
      "legislative_alignment_score": 70,
      "staleness_status": "NORMAL",
      "staleness_badge": "\u23f3 Standard Lag (16-30d)",
      "staleness_warning": null,
      "staleness_penalty": 5,
      "effective_signal_strength": 93,
      "compliance_tier": "Compliant (Within 30 Days)"
    },
    {
      "id": "cong-avgo-1",
      "politician": "Nancy Pelosi (D-CA)",
      "chamber": "House",
      "ticker": "AVGO",
      "asset_name": "Broadcom Inc.",
      "sector": "Semiconductors & Custom ASIC",
      "transaction_type": "Purchase (Call Options)",
      "amount_range": "$1,000,000 - $5,000,000",
      "filing_date": "2026-08-14",
      "transaction_date": "2026-07-28",
      "strike_price": "$200 Calls",
      "days_to_filing": 17,
      "performance_since_pct": 11.4,
      "sentiment": "Strong Bullish",
      "signal_strength": 96,
      "details": {
        "committee_assignments": [
          "Former Speaker",
          "Democratic Leadership"
        ],
        "legislative_conflict_thesis": "Custom hyperscaler AI silicon buildouts for OpenAI, Meta, and Google under federal connectivity mandates.",
        "historical_win_rate_pct": 78.5,
        "annualized_tech_alpha_pct": 34.2,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Routine disclosure.",
        "key_catalyst": "3nm custom XPU ASIC deployment for Tier-1 hyperscalers and VMware cloud recurring synergies."
      },
      "legislative_alignment_score": 70,
      "staleness_status": "NORMAL",
      "staleness_badge": "\u23f3 Standard Lag (16-30d)",
      "staleness_warning": null,
      "staleness_penalty": 5,
      "effective_signal_strength": 91,
      "compliance_tier": "Compliant (Within 30 Days)"
    },
    {
      "id": "cong-aapl-1",
      "politician": "Josh Gottheimer (D-NJ)",
      "chamber": "House",
      "ticker": "AAPL",
      "asset_name": "Apple Inc.",
      "sector": "Consumer Tech & Services",
      "transaction_type": "Sale (Partial)",
      "amount_range": "$100,000 - $250,000",
      "filing_date": "2026-08-10",
      "transaction_date": "2026-07-25",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 16,
      "performance_since_pct": -1.2,
      "sentiment": "Neutral / Profit Take",
      "signal_strength": 65,
      "details": {
        "committee_assignments": [
          "Financial Services (Capital Markets)",
          "House Permanent Select Committee on Intelligence"
        ],
        "legislative_conflict_thesis": "Rebalancing portfolio risk ahead of antitrust deliberations on mobile app store fee structures.",
        "historical_win_rate_pct": 66.8,
        "annualized_tech_alpha_pct": 16.2,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Standard filing window.",
        "key_catalyst": "Apple Intelligence subscription ramp vs consumer upgrade replacement duration."
      },
      "legislative_alignment_score": 57,
      "staleness_status": "NORMAL",
      "staleness_badge": "\u23f3 Standard Lag (16-30d)",
      "staleness_warning": null,
      "staleness_penalty": 5,
      "effective_signal_strength": 60,
      "compliance_tier": "Compliant (Within 30 Days)"
    },
    {
      "id": "cong-90d-nvda-2",
      "politician": "Nancy Pelosi (D-CA)",
      "chamber": "House",
      "ticker": "NVDA",
      "asset_name": "NVIDIA Corporation",
      "sector": "Semiconductors / AI",
      "transaction_type": "Purchase (Call Options)",
      "amount_range": "$2,000,000 - $5,000,000",
      "filing_date": "2026-07-15",
      "transaction_date": "2026-06-28",
      "strike_price": "$140 Calls",
      "days_to_filing": 17,
      "performance_since_pct": 28.5,
      "sentiment": "Strong Bullish",
      "signal_strength": 98,
      "details": {
        "committee_assignments": [
          "Democratic Leadership"
        ],
        "legislative_conflict_thesis": "Anticipation of domestic datacenter energy grid interconnection expedited permits.",
        "historical_win_rate_pct": 78.5,
        "annualized_tech_alpha_pct": 34.2,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Punctual filing.",
        "key_catalyst": "Blackwell GB200 NVL72 rack production acceleration."
      },
      "legislative_alignment_score": 70,
      "staleness_status": "NORMAL",
      "staleness_badge": "\u23f3 Standard Lag (16-30d)",
      "staleness_warning": null,
      "staleness_penalty": 5,
      "effective_signal_strength": 93,
      "compliance_tier": "Compliant (Within 30 Days)"
    },
    {
      "id": "cong-90d-pltr-2",
      "politician": "Dan Crenshaw (R-TX)",
      "chamber": "House",
      "ticker": "PLTR",
      "asset_name": "Palantir Technologies",
      "sector": "Defense & Enterprise AI",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$100,000 - $250,000",
      "filing_date": "2026-07-08",
      "transaction_date": "2026-06-22",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 16,
      "performance_since_pct": 24.2,
      "sentiment": "Strong Bullish",
      "signal_strength": 94,
      "details": {
        "committee_assignments": [
          "Intelligence",
          "Energy & Commerce"
        ],
        "legislative_conflict_thesis": "DoD CJADC2 interoperability mandate integration.",
        "historical_win_rate_pct": 74.0,
        "annualized_tech_alpha_pct": 29.4,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "TITAN next-generation sensor-to-shooter ground station expansion."
      },
      "legislative_alignment_score": 92,
      "staleness_status": "NORMAL",
      "staleness_badge": "\u23f3 Standard Lag (16-30d)",
      "staleness_warning": null,
      "staleness_penalty": 5,
      "effective_signal_strength": 89,
      "compliance_tier": "Compliant (Within 30 Days)"
    },
    {
      "id": "cong-90d-lly-2",
      "politician": "Tommy Tuberville (R-AL)",
      "chamber": "Senate",
      "ticker": "LLY",
      "asset_name": "Eli Lilly & Co.",
      "sector": "Healthcare / GLP-1",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$250,000 - $500,000",
      "filing_date": "2026-06-25",
      "transaction_date": "2026-06-10",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 15,
      "performance_since_pct": 14.8,
      "sentiment": "Strong Bullish",
      "signal_strength": 90,
      "details": {
        "committee_assignments": [
          "Armed Services",
          "Veterans' Affairs"
        ],
        "legislative_conflict_thesis": "Medicare Treat and Reduce Obesity Act legislative markups.",
        "historical_win_rate_pct": 64.5,
        "annualized_tech_alpha_pct": 18.4,
        "source_filing_url": "https://efdsearch.senate.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "Zepbound cardiovascular risk reduction label expansion."
      },
      "legislative_alignment_score": 72,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 90,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-90d-vrt-2",
      "politician": "Tommy Tuberville (R-AL)",
      "chamber": "Senate",
      "ticker": "VRT",
      "asset_name": "Vertiv Holdings Co",
      "sector": "AI Datacenter Power & Liquid Cooling",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$100,000 - $250,000",
      "filing_date": "2026-06-18",
      "transaction_date": "2026-06-04",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 14,
      "performance_since_pct": 32.1,
      "sentiment": "Strong Bullish",
      "signal_strength": 96,
      "details": {
        "committee_assignments": [
          "Armed Services"
        ],
        "legislative_conflict_thesis": "Federal standards for critical compute infrastructure power efficiency.",
        "historical_win_rate_pct": 68.0,
        "annualized_tech_alpha_pct": 28.6,
        "source_filing_url": "https://efdsearch.senate.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "Liquid cooling CDU order book growth exceeding 80% YoY."
      },
      "legislative_alignment_score": 89,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 96,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-90d-msft-2",
      "politician": "Josh Gottheimer (D-NJ)",
      "chamber": "House",
      "ticker": "MSFT",
      "asset_name": "Microsoft Corp.",
      "sector": "Enterprise Cloud & AI",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$250,000 - $500,000",
      "filing_date": "2026-06-12",
      "transaction_date": "2026-05-28",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 15,
      "performance_since_pct": 8.5,
      "sentiment": "Bullish",
      "signal_strength": 88,
      "details": {
        "committee_assignments": [
          "Financial Services"
        ],
        "legislative_conflict_thesis": "Enterprise security architecture guidelines and OpenAI partnership review.",
        "historical_win_rate_pct": 66.8,
        "annualized_tech_alpha_pct": 16.2,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "Copilot studio enterprise deployment conversion rates."
      },
      "legislative_alignment_score": 60,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 88,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-90d-crwd-2",
      "politician": "Ro Khanna (D-CA)",
      "chamber": "House",
      "ticker": "CRWD",
      "asset_name": "CrowdStrike Holdings",
      "sector": "Cybersecurity",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$100,000 - $250,000",
      "filing_date": "2026-06-05",
      "transaction_date": "2026-05-21",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 15,
      "performance_since_pct": 22.4,
      "sentiment": "Strong Bullish",
      "signal_strength": 94,
      "details": {
        "committee_assignments": [
          "Armed Services (Cyber)"
        ],
        "legislative_conflict_thesis": "Federal zero-trust architecture transition deadlines.",
        "historical_win_rate_pct": 69.2,
        "annualized_tech_alpha_pct": 21.5,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "Charlotte AI security analyst ARR milestone."
      },
      "legislative_alignment_score": 89,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 94,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-90d-tsm-2",
      "politician": "Michael McCaul (R-TX)",
      "chamber": "House",
      "ticker": "TSM",
      "asset_name": "Taiwan Semiconductor Mfg",
      "sector": "Semiconductors / Foundry",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$250,000 - $500,000",
      "filing_date": "2026-05-30",
      "transaction_date": "2026-05-15",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 15,
      "performance_since_pct": 18.1,
      "sentiment": "Strong Bullish",
      "signal_strength": 93,
      "details": {
        "committee_assignments": [
          "Foreign Affairs"
        ],
        "legislative_conflict_thesis": "Pacific maritime security deterrence and semiconductor supply chain continuity.",
        "historical_win_rate_pct": 71.0,
        "annualized_tech_alpha_pct": 22.8,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "N2 wafer pricing premium locked in with Tier-1 customers."
      },
      "legislative_alignment_score": 89,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 93,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-90d-avgo-2",
      "politician": "John Curtis (R-UT)",
      "chamber": "House",
      "ticker": "AVGO",
      "asset_name": "Broadcom Inc.",
      "sector": "Semiconductors & Custom ASIC",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$100,000 - $250,000",
      "filing_date": "2026-05-25",
      "transaction_date": "2026-05-10",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 15,
      "performance_since_pct": 19.3,
      "sentiment": "Strong Bullish",
      "signal_strength": 95,
      "details": {
        "committee_assignments": [
          "Energy & Commerce"
        ],
        "legislative_conflict_thesis": "Optical interconnect and Tomahawk 6 networking standards for gigawatt datacenter parks.",
        "historical_win_rate_pct": 72.4,
        "annualized_tech_alpha_pct": 24.8,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "Next-generation 100T co-packaged optics switch volume shipment."
      },
      "legislative_alignment_score": 90,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 95,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-90d-nvo-2",
      "politician": "Tommy Tuberville (R-AL)",
      "chamber": "Senate",
      "ticker": "NVO",
      "asset_name": "Novo Nordisk A/S",
      "sector": "Healthcare / GLP-1",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$100,000 - $250,000",
      "filing_date": "2026-05-20",
      "transaction_date": "2026-05-05",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 15,
      "performance_since_pct": 11.2,
      "sentiment": "Bullish",
      "signal_strength": 89,
      "details": {
        "committee_assignments": [
          "Armed Services"
        ],
        "legislative_conflict_thesis": "TRICARE preventive health coverage evaluation for metabolic therapies.",
        "historical_win_rate_pct": 64.5,
        "annualized_tech_alpha_pct": 18.4,
        "source_filing_url": "https://efdsearch.senate.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "Wegovy supply expansion in European and Asian markets."
      },
      "legislative_alignment_score": 53,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 89,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-90d-ge-2",
      "politician": "Mark Green (R-TN)",
      "chamber": "House",
      "ticker": "GE",
      "asset_name": "GE Aerospace",
      "sector": "Aerospace & Defense Propulsion",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$100,000 - $250,000",
      "filing_date": "2026-05-18",
      "transaction_date": "2026-05-02",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 16,
      "performance_since_pct": 13.4,
      "sentiment": "Strong Bullish",
      "signal_strength": 91,
      "details": {
        "committee_assignments": [
          "Homeland Security"
        ],
        "legislative_conflict_thesis": "Next-generation combat aircraft propulsion R&D funding.",
        "historical_win_rate_pct": 73.2,
        "annualized_tech_alpha_pct": 25.1,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "Commercial jet engine aftermarket price realizations."
      },
      "legislative_alignment_score": 86,
      "staleness_status": "NORMAL",
      "staleness_badge": "\u23f3 Standard Lag (16-30d)",
      "staleness_warning": null,
      "staleness_penalty": 5,
      "effective_signal_strength": 86,
      "compliance_tier": "Compliant (Within 30 Days)"
    },
    {
      "id": "cong-90d-amd-2",
      "politician": "Josh Gottheimer (D-NJ)",
      "chamber": "House",
      "ticker": "AMD",
      "asset_name": "Advanced Micro Devices",
      "sector": "Semiconductors / AI Accelerators",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$100,000 - $250,000",
      "filing_date": "2026-05-14",
      "transaction_date": "2026-04-29",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 15,
      "performance_since_pct": 15.6,
      "sentiment": "Bullish",
      "signal_strength": 87,
      "details": {
        "committee_assignments": [
          "Financial Services"
        ],
        "legislative_conflict_thesis": "Hyperscaler multi-vendor compute resilience standards.",
        "historical_win_rate_pct": 66.8,
        "annualized_tech_alpha_pct": 16.2,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "EPYC Turin server CPU share gains in enterprise datacenters."
      },
      "legislative_alignment_score": 57,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 87,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-90d-nvda-3",
      "politician": "Ro Khanna (D-CA)",
      "chamber": "House",
      "ticker": "NVDA",
      "asset_name": "NVIDIA Corporation",
      "sector": "Semiconductors / AI",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$250,000 - $500,000",
      "filing_date": "2026-05-10",
      "transaction_date": "2026-04-25",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 15,
      "performance_since_pct": 34.8,
      "sentiment": "Strong Bullish",
      "signal_strength": 95,
      "details": {
        "committee_assignments": [
          "Armed Services"
        ],
        "legislative_conflict_thesis": "National semiconductor strategy and AI workforce training programs.",
        "historical_win_rate_pct": 69.2,
        "annualized_tech_alpha_pct": 21.5,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "CUDA ecosystem enterprise software licensing inflection."
      },
      "legislative_alignment_score": 92,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 95,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-90d-pltr-3",
      "politician": "Tommy Tuberville (R-AL)",
      "chamber": "Senate",
      "ticker": "PLTR",
      "asset_name": "Palantir Technologies",
      "sector": "Defense & Enterprise AI",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$100,000 - $250,000",
      "filing_date": "2026-05-05",
      "transaction_date": "2026-04-20",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 15,
      "performance_since_pct": 39.2,
      "sentiment": "Strong Bullish",
      "signal_strength": 93,
      "details": {
        "committee_assignments": [
          "Armed Services"
        ],
        "legislative_conflict_thesis": "Defense intelligence software integration and battlefield situational awareness.",
        "historical_win_rate_pct": 64.5,
        "annualized_tech_alpha_pct": 18.4,
        "source_filing_url": "https://efdsearch.senate.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "Maven Smart System operational deployment across all combatant commands."
      },
      "legislative_alignment_score": 85,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 93,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-90d-lly-3",
      "politician": "Dan Crenshaw (R-TX)",
      "chamber": "House",
      "ticker": "LLY",
      "asset_name": "Eli Lilly & Co.",
      "sector": "Healthcare / GLP-1",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$50,000 - $100,000",
      "filing_date": "2026-05-02",
      "transaction_date": "2026-04-18",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 14,
      "performance_since_pct": 19.8,
      "sentiment": "Strong Bullish",
      "signal_strength": 92,
      "details": {
        "committee_assignments": [
          "Energy & Commerce (Health Sub-committee)"
        ],
        "legislative_conflict_thesis": "FDA accelerated approval pathway reforms for Alzheimer's and metabolic drugs.",
        "historical_win_rate_pct": 74.0,
        "annualized_tech_alpha_pct": 29.4,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "Donanemab global regulatory approvals."
      },
      "legislative_alignment_score": 57,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 92,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-180d-nvda-1",
      "politician": "Nancy Pelosi (D-CA)",
      "chamber": "House",
      "ticker": "NVDA",
      "asset_name": "NVIDIA Corporation",
      "sector": "Semiconductors / AI",
      "transaction_type": "Purchase (Call Options)",
      "amount_range": "$1,000,000 - $5,000,000",
      "filing_date": "2026-04-20",
      "transaction_date": "2026-04-02",
      "strike_price": "$120 Calls",
      "days_to_filing": 18,
      "performance_since_pct": 48.2,
      "sentiment": "Strong Bullish",
      "signal_strength": 99,
      "details": {
        "committee_assignments": [
          "Democratic Leadership"
        ],
        "legislative_conflict_thesis": "Major sovereign AI initiatives in Asia & Middle East with US technology clearance.",
        "historical_win_rate_pct": 78.5,
        "annualized_tech_alpha_pct": 34.2,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "GTC Blackwell architecture reveal and enterprise preorder surge."
      },
      "legislative_alignment_score": 70,
      "staleness_status": "NORMAL",
      "staleness_badge": "\u23f3 Standard Lag (16-30d)",
      "staleness_warning": null,
      "staleness_penalty": 5,
      "effective_signal_strength": 94,
      "compliance_tier": "Compliant (Within 30 Days)"
    },
    {
      "id": "cong-180d-tsm-1",
      "politician": "Mark Green (R-TN)",
      "chamber": "House",
      "ticker": "TSM",
      "asset_name": "Taiwan Semiconductor Mfg",
      "sector": "Semiconductors / Foundry",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$500,000 - $1,000,000",
      "filing_date": "2026-04-15",
      "transaction_date": "2026-03-30",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 16,
      "performance_since_pct": 31.4,
      "sentiment": "Strong Bullish",
      "signal_strength": 93,
      "details": {
        "committee_assignments": [
          "Homeland Security"
        ],
        "legislative_conflict_thesis": "CHIPS Act funding execution and Japanese Kumamoto Fab 2 expansion.",
        "historical_win_rate_pct": 73.2,
        "annualized_tech_alpha_pct": 25.1,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "Full 3nm wafer capacity utilization driven by Apple and AI accelerators."
      },
      "legislative_alignment_score": 93,
      "staleness_status": "NORMAL",
      "staleness_badge": "\u23f3 Standard Lag (16-30d)",
      "staleness_warning": null,
      "staleness_penalty": 5,
      "effective_signal_strength": 88,
      "compliance_tier": "Compliant (Within 30 Days)"
    },
    {
      "id": "cong-180d-vrt-1",
      "politician": "Tommy Tuberville (R-AL)",
      "chamber": "Senate",
      "ticker": "VRT",
      "asset_name": "Vertiv Holdings Co",
      "sector": "AI Datacenter Power & Liquid Cooling",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$250,000 - $500,000",
      "filing_date": "2026-04-08",
      "transaction_date": "2026-03-24",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 15,
      "performance_since_pct": 52.0,
      "sentiment": "Strong Bullish",
      "signal_strength": 97,
      "details": {
        "committee_assignments": [
          "Armed Services"
        ],
        "legislative_conflict_thesis": "Grid capacity constraints and thermal management requirements for tier-4 datacenters.",
        "historical_win_rate_pct": 68.0,
        "annualized_tech_alpha_pct": 28.6,
        "source_filing_url": "https://efdsearch.senate.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "Hyperscaler long-term supply agreement for liquid cooling modules."
      },
      "legislative_alignment_score": 92,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 97,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-180d-msft-1",
      "politician": "Ro Khanna (D-CA)",
      "chamber": "House",
      "ticker": "MSFT",
      "asset_name": "Microsoft Corp.",
      "sector": "Enterprise Cloud & AI",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$250,000 - $500,000",
      "filing_date": "2026-03-28",
      "transaction_date": "2026-03-12",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 16,
      "performance_since_pct": 12.6,
      "sentiment": "Bullish",
      "signal_strength": 89,
      "details": {
        "committee_assignments": [
          "Armed Services"
        ],
        "legislative_conflict_thesis": "Federal cloud security standards and civilian agency modernization mandates.",
        "historical_win_rate_pct": 69.2,
        "annualized_tech_alpha_pct": 21.5,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "Azure cloud acceleration exceeding consensus estimates."
      },
      "legislative_alignment_score": 92,
      "staleness_status": "NORMAL",
      "staleness_badge": "\u23f3 Standard Lag (16-30d)",
      "staleness_warning": null,
      "staleness_penalty": 5,
      "effective_signal_strength": 84,
      "compliance_tier": "Compliant (Within 30 Days)"
    },
    {
      "id": "cong-180d-crwd-1",
      "politician": "John Curtis (R-UT)",
      "chamber": "House",
      "ticker": "CRWD",
      "asset_name": "CrowdStrike Holdings",
      "sector": "Cybersecurity",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$100,000 - $250,000",
      "filing_date": "2026-03-20",
      "transaction_date": "2026-03-05",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 15,
      "performance_since_pct": 34.0,
      "sentiment": "Strong Bullish",
      "signal_strength": 94,
      "details": {
        "committee_assignments": [
          "Energy & Commerce"
        ],
        "legislative_conflict_thesis": "Critical infrastructure cyber hardening legislation.",
        "historical_win_rate_pct": 72.4,
        "annualized_tech_alpha_pct": 24.8,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "Falcon platform subscription gross margins reaching record 80%."
      },
      "legislative_alignment_score": 90,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 94,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-180d-avgo-1",
      "politician": "Nancy Pelosi (D-CA)",
      "chamber": "House",
      "ticker": "AVGO",
      "asset_name": "Broadcom Inc.",
      "sector": "Semiconductors & Custom ASIC",
      "transaction_type": "Purchase (Call Options)",
      "amount_range": "$1,000,000 - $5,000,000",
      "filing_date": "2026-03-15",
      "transaction_date": "2026-02-28",
      "strike_price": "$160 Calls",
      "days_to_filing": 16,
      "performance_since_pct": 38.5,
      "sentiment": "Strong Bullish",
      "signal_strength": 97,
      "details": {
        "committee_assignments": [
          "Democratic Leadership"
        ],
        "legislative_conflict_thesis": "Hyperscaler custom ASIC engagement disclosures under SEC material contract guidelines.",
        "historical_win_rate_pct": 78.5,
        "annualized_tech_alpha_pct": 34.2,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "Fourth custom ASIC hyperscaler customer contract win."
      },
      "legislative_alignment_score": 70,
      "staleness_status": "NORMAL",
      "staleness_badge": "\u23f3 Standard Lag (16-30d)",
      "staleness_warning": null,
      "staleness_penalty": 5,
      "effective_signal_strength": 92,
      "compliance_tier": "Compliant (Within 30 Days)"
    },
    {
      "id": "cong-180d-ge-1",
      "politician": "Michael McCaul (R-TX)",
      "chamber": "House",
      "ticker": "GE",
      "asset_name": "GE Aerospace",
      "sector": "Aerospace & Defense Propulsion",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$250,000 - $500,000",
      "filing_date": "2026-03-10",
      "transaction_date": "2026-02-24",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 15,
      "performance_since_pct": 26.8,
      "sentiment": "Strong Bullish",
      "signal_strength": 92,
      "details": {
        "committee_assignments": [
          "Foreign Affairs"
        ],
        "legislative_conflict_thesis": "Global defense export authorizations and commercial aviation parts certification.",
        "historical_win_rate_pct": 71.0,
        "annualized_tech_alpha_pct": 22.8,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "Standalone GE Aerospace spin-off capital return program and dividend boost."
      },
      "legislative_alignment_score": 89,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 92,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-180d-nvo-1",
      "politician": "Michael McCaul (R-TX)",
      "chamber": "House",
      "ticker": "NVO",
      "asset_name": "Novo Nordisk A/S",
      "sector": "Healthcare / GLP-1",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$250,000 - $500,000",
      "filing_date": "2026-03-05",
      "transaction_date": "2026-02-18",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 16,
      "performance_since_pct": 21.0,
      "sentiment": "Strong Bullish",
      "signal_strength": 91,
      "details": {
        "committee_assignments": [
          "Foreign Affairs"
        ],
        "legislative_conflict_thesis": "European pharmaceutical manufacturing trade agreements.",
        "historical_win_rate_pct": 71.0,
        "annualized_tech_alpha_pct": 22.8,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "CagriSema Phase 3 head-to-head trial initiation."
      },
      "legislative_alignment_score": 63,
      "staleness_status": "NORMAL",
      "staleness_badge": "\u23f3 Standard Lag (16-30d)",
      "staleness_warning": null,
      "staleness_penalty": 5,
      "effective_signal_strength": 86,
      "compliance_tier": "Compliant (Within 30 Days)"
    },
    {
      "id": "cong-1y-nvda-1",
      "politician": "Nancy Pelosi (D-CA)",
      "chamber": "House",
      "ticker": "NVDA",
      "asset_name": "NVIDIA Corporation",
      "sector": "Semiconductors / AI",
      "transaction_type": "Purchase (Call Options)",
      "amount_range": "$1,000,000 - $5,000,000",
      "filing_date": "2026-01-15",
      "transaction_date": "2025-12-28",
      "strike_price": "$90 Calls",
      "days_to_filing": 18,
      "performance_since_pct": 78.4,
      "sentiment": "Strong Bullish",
      "signal_strength": 99,
      "details": {
        "committee_assignments": [
          "Democratic Leadership"
        ],
        "legislative_conflict_thesis": "National AI Research Resource (NAIRR) federal pilot rollout and enterprise tax incentives.",
        "historical_win_rate_pct": 78.5,
        "annualized_tech_alpha_pct": 34.2,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "Datacenter revenue exceeding $25B quarterly run rate."
      },
      "legislative_alignment_score": 70,
      "staleness_status": "NORMAL",
      "staleness_badge": "\u23f3 Standard Lag (16-30d)",
      "staleness_warning": null,
      "staleness_penalty": 5,
      "effective_signal_strength": 94,
      "compliance_tier": "Compliant (Within 30 Days)"
    },
    {
      "id": "cong-1y-pltr-1",
      "politician": "Dan Crenshaw (R-TX)",
      "chamber": "House",
      "ticker": "PLTR",
      "asset_name": "Palantir Technologies",
      "sector": "Defense & Enterprise AI",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$50,000 - $100,000",
      "filing_date": "2025-12-18",
      "transaction_date": "2025-12-04",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 14,
      "performance_since_pct": 68.2,
      "sentiment": "Strong Bullish",
      "signal_strength": 95,
      "details": {
        "committee_assignments": [
          "Intelligence"
        ],
        "legislative_conflict_thesis": "Special Operations Command software delivery mandate.",
        "historical_win_rate_pct": 74.0,
        "annualized_tech_alpha_pct": 29.4,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "S&P 500 inclusion anticipation and commercial GAAP profitability."
      },
      "legislative_alignment_score": 89,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 95,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-1y-lly-1",
      "politician": "Tommy Tuberville (R-AL)",
      "chamber": "Senate",
      "ticker": "LLY",
      "asset_name": "Eli Lilly & Co.",
      "sector": "Healthcare / GLP-1",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$100,000 - $250,000",
      "filing_date": "2025-11-20",
      "transaction_date": "2025-11-05",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 15,
      "performance_since_pct": 42.6,
      "sentiment": "Strong Bullish",
      "signal_strength": 90,
      "details": {
        "committee_assignments": [
          "Armed Services"
        ],
        "legislative_conflict_thesis": "Federal Medicare drug price negotiation timeline discussions.",
        "historical_win_rate_pct": 64.5,
        "annualized_tech_alpha_pct": 18.4,
        "source_filing_url": "https://efdsearch.senate.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "Mounjaro & Zepbound multi-billion supply manufacturing investments."
      },
      "legislative_alignment_score": 53,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 90,
      "compliance_tier": "Punctual (Under 15 Days)"
    },
    {
      "id": "cong-1y-tsm-1",
      "politician": "Mark Green (R-TN)",
      "chamber": "House",
      "ticker": "TSM",
      "asset_name": "Taiwan Semiconductor Mfg",
      "sector": "Semiconductors / Foundry",
      "transaction_type": "Purchase (Common Stock)",
      "amount_range": "$250,000 - $500,000",
      "filing_date": "2025-10-15",
      "transaction_date": "2025-09-30",
      "strike_price": "N/A (Equity)",
      "days_to_filing": 15,
      "performance_since_pct": 54.0,
      "sentiment": "Strong Bullish",
      "signal_strength": 92,
      "details": {
        "committee_assignments": [
          "Homeland Security"
        ],
        "legislative_conflict_thesis": "Global advanced packaging subsidy allocations.",
        "historical_win_rate_pct": 73.2,
        "annualized_tech_alpha_pct": 25.1,
        "source_filing_url": "https://disclosures-clerk.house.gov",
        "stock_act_compliance": "Compliant.",
        "key_catalyst": "CoWoS packaging capacity expansion 150% YoY."
      },
      "legislative_alignment_score": 89,
      "staleness_status": "FRESH",
      "staleness_badge": "\u26a1 Fresh Filing (<15d)",
      "staleness_warning": null,
      "staleness_penalty": 0,
      "effective_signal_strength": 92,
      "compliance_tier": "Punctual (Under 15 Days)"
    }
  ],
  "sec_insider_trades": [
    {
      "id": "sec-pltr-1",
      "insider_name": "Alexander Karp (CEO)",
      "ticker": "PLTR",
      "company_name": "Palantir Technologies",
      "role": "Chief Executive Officer / Director",
      "transaction_type": "Purchase (Direct Open Market)",
      "shares_traded": 85000,
      "price_per_share": 180.2,
      "total_value": "$15,317,000",
      "filing_date": "2026-08-27",
      "form_type": "SEC Form 4",
      "direct_ownership_pct": "5.1%",
      "sentiment": "Strong Bullish",
      "conviction_tier": "\ud83d\udc51 Open Market Buy ($15.3M)",
      "conviction_score": 98,
      "sec_url": "https://www.sec.gov/edgar/searchedgar/companysearch"
    },
    {
      "id": "sec-crwd-1",
      "insider_name": "George Kurtz (CEO)",
      "ticker": "CRWD",
      "company_name": "CrowdStrike Holdings",
      "role": "Chief Executive Officer & Founder",
      "transaction_type": "Purchase (Direct Open Market)",
      "shares_traded": 25000,
      "price_per_share": 395.0,
      "total_value": "$9,875,000",
      "filing_date": "2026-08-25",
      "form_type": "SEC Form 4",
      "direct_ownership_pct": "4.2%",
      "sentiment": "Strong Bullish",
      "conviction_tier": "\ud83d\udc51 Founder Buy ($9.8M)",
      "conviction_score": 97,
      "sec_url": "https://www.sec.gov/edgar/searchedgar/companysearch"
    },
    {
      "id": "sec-nvda-1",
      "insider_name": "Jensen Huang (CEO & President)",
      "ticker": "NVDA",
      "company_name": "NVIDIA Corporation",
      "role": "Chief Executive Officer / Director",
      "transaction_type": "Purchase (Grant / Long Hold)",
      "shares_traded": 120000,
      "price_per_share": 210.5,
      "total_value": "$25,260,000",
      "filing_date": "2026-08-20",
      "form_type": "SEC Form 4",
      "direct_ownership_pct": "3.8%",
      "sentiment": "Strong Bullish",
      "conviction_tier": "\ud83d\udc51 Executive Conviction ($25.2M)",
      "conviction_score": 99,
      "sec_url": "https://www.sec.gov/edgar/searchedgar/companysearch"
    },
    {
      "id": "sec-vrt-1",
      "insider_name": "Giordano Albertazzi (CEO)",
      "ticker": "VRT",
      "company_name": "Vertiv Holdings Co",
      "role": "Chief Executive Officer",
      "transaction_type": "Purchase (Open Market)",
      "shares_traded": 40000,
      "price_per_share": 146.8,
      "total_value": "$5,872,000",
      "filing_date": "2026-08-19",
      "form_type": "SEC Form 4",
      "direct_ownership_pct": "1.4%",
      "sentiment": "Strong Bullish",
      "conviction_tier": "\ud83d\udc51 C-Suite Buy ($5.8M)",
      "conviction_score": 95,
      "sec_url": "https://www.sec.gov/edgar/searchedgar/companysearch"
    },
    {
      "id": "sec-nvo-1",
      "insider_name": "Lars Fruergaard Jorgensen (CEO)",
      "ticker": "NVO",
      "company_name": "Novo Nordisk A/S",
      "role": "President & CEO",
      "transaction_type": "Purchase (Executive Incentive Plan)",
      "shares_traded": 30000,
      "price_per_share": 136.4,
      "total_value": "$4,092,000",
      "filing_date": "2026-08-18",
      "form_type": "SEC Form 6-K / Form 4",
      "direct_ownership_pct": "0.9%",
      "sentiment": "Strong Bullish",
      "conviction_tier": "\ud83d\udc51 Executive Accumulation ($4.1M)",
      "conviction_score": 93,
      "sec_url": "https://www.sec.gov/edgar/searchedgar/companysearch"
    },
    {
      "id": "sec-90d-msft-1",
      "insider_name": "Satya Nadella (CEO)",
      "ticker": "MSFT",
      "company_name": "Microsoft Corp.",
      "role": "Chairman & CEO",
      "transaction_type": "Purchase (Direct Open Market)",
      "shares_traded": 35000,
      "price_per_share": 445.2,
      "total_value": "$15,582,000",
      "filing_date": "2026-07-22",
      "form_type": "SEC Form 4",
      "direct_ownership_pct": "1.8%",
      "sentiment": "Strong Bullish",
      "conviction_tier": "\ud83d\udc51 CEO Conviction ($15.5M)",
      "conviction_score": 98,
      "sec_url": "https://www.sec.gov/edgar/searchedgar/companysearch"
    },
    {
      "id": "sec-90d-avgo-1",
      "insider_name": "Hock Tan (President & CEO)",
      "ticker": "AVGO",
      "company_name": "Broadcom Inc.",
      "role": "President, CEO & Director",
      "transaction_type": "Purchase (Grant / Open Market)",
      "shares_traded": 45000,
      "price_per_share": 260.4,
      "total_value": "$11,718,000",
      "filing_date": "2026-07-14",
      "form_type": "SEC Form 4",
      "direct_ownership_pct": "2.6%",
      "sentiment": "Strong Bullish",
      "conviction_tier": "\ud83d\udc51 Founder Tier ($11.7M)",
      "conviction_score": 97,
      "sec_url": "https://www.sec.gov/edgar/searchedgar/companysearch"
    },
    {
      "id": "sec-90d-lly-1",
      "insider_name": "David A. Ricks (Chair & CEO)",
      "ticker": "LLY",
      "company_name": "Eli Lilly & Co.",
      "role": "Chairman & CEO",
      "transaction_type": "Purchase (Direct Holding)",
      "shares_traded": 15000,
      "price_per_share": 880.0,
      "total_value": "$13,200,000",
      "filing_date": "2026-06-28",
      "form_type": "SEC Form 4",
      "direct_ownership_pct": "1.2%",
      "sentiment": "Strong Bullish",
      "conviction_tier": "\ud83d\udc51 C-Suite Buy ($13.2M)",
      "conviction_score": 96,
      "sec_url": "https://www.sec.gov/edgar/searchedgar/companysearch"
    },
    {
      "id": "sec-90d-amd-1",
      "insider_name": "Lisa Su (Chair & CEO)",
      "ticker": "AMD",
      "company_name": "Advanced Micro Devices",
      "role": "Chair, President & CEO",
      "transaction_type": "Purchase (Open Market)",
      "shares_traded": 50000,
      "price_per_share": 162.5,
      "total_value": "$8,125,000",
      "filing_date": "2026-06-19",
      "form_type": "SEC Form 4",
      "direct_ownership_pct": "3.1%",
      "sentiment": "Strong Bullish",
      "conviction_tier": "\ud83d\udc51 Executive Buy ($8.1M)",
      "conviction_score": 96,
      "sec_url": "https://www.sec.gov/edgar/searchedgar/companysearch"
    },
    {
      "id": "sec-90d-ge-1",
      "insider_name": "H. Lawrence Culp Jr. (CEO)",
      "ticker": "GE",
      "company_name": "GE Aerospace",
      "role": "Chairman and CEO",
      "transaction_type": "Purchase (Open Market)",
      "shares_traded": 40000,
      "price_per_share": 168.0,
      "total_value": "$6,720,000",
      "filing_date": "2026-06-10",
      "form_type": "SEC Form 4",
      "direct_ownership_pct": "1.9%",
      "sentiment": "Strong Bullish",
      "conviction_tier": "\ud83d\udc51 CEO Buy ($6.7M)",
      "conviction_score": 94,
      "sec_url": "https://www.sec.gov/edgar/searchedgar/companysearch"
    },
    {
      "id": "sec-90d-tsm-1",
      "insider_name": "C.C. Wei (Chairman & CEO)",
      "ticker": "TSM",
      "company_name": "Taiwan Semiconductor Mfg",
      "role": "Chairman & Chief Executive Officer",
      "transaction_type": "Purchase (ADR Open Market)",
      "shares_traded": 30000,
      "price_per_share": 175.4,
      "total_value": "$5,262,000",
      "filing_date": "2026-06-04",
      "form_type": "SEC Form 6-K",
      "direct_ownership_pct": "0.8%",
      "sentiment": "Strong Bullish",
      "conviction_tier": "\ud83d\udc51 Executive ADR Buy ($5.3M)",
      "conviction_score": 95,
      "sec_url": "https://www.sec.gov/edgar/searchedgar/companysearch"
    },
    {
      "id": "sec-90d-vrt-2",
      "insider_name": "David M. Cote (Executive Chairman)",
      "ticker": "VRT",
      "company_name": "Vertiv Holdings Co",
      "role": "Executive Chairman",
      "transaction_type": "Purchase (Direct Open Market)",
      "shares_traded": 60000,
      "price_per_share": 118.5,
      "total_value": "$7,110,000",
      "filing_date": "2026-05-31",
      "form_type": "SEC Form 4",
      "direct_ownership_pct": "3.4%",
      "sentiment": "Strong Bullish",
      "conviction_tier": "\ud83d\udc51 Chairman Buy ($7.1M)",
      "conviction_score": 96,
      "sec_url": "https://www.sec.gov/edgar/searchedgar/companysearch"
    },
    {
      "id": "sec-180d-nvda-1",
      "insider_name": "Colette Kress (EVP & CFO)",
      "ticker": "NVDA",
      "company_name": "NVIDIA Corporation",
      "role": "Chief Financial Officer",
      "transaction_type": "Purchase (Direct Holding)",
      "shares_traded": 50000,
      "price_per_share": 125.0,
      "total_value": "$6,250,000",
      "filing_date": "2026-04-18",
      "form_type": "SEC Form 4",
      "direct_ownership_pct": "0.6%",
      "sentiment": "Strong Bullish",
      "conviction_tier": "\ud83d\udc51 CFO Conviction ($6.2M)",
      "conviction_score": 94,
      "sec_url": "https://www.sec.gov/edgar/searchedgar/companysearch"
    },
    {
      "id": "sec-180d-pltr-1",
      "insider_name": "Peter Thiel (Chairman)",
      "ticker": "PLTR",
      "company_name": "Palantir Technologies",
      "role": "Chairman of the Board / Co-Founder",
      "transaction_type": "Purchase (Long Term Vehicle)",
      "shares_traded": 100000,
      "price_per_share": 122.0,
      "total_value": "$12,200,000",
      "filing_date": "2026-04-05",
      "form_type": "SEC Form 4",
      "direct_ownership_pct": "6.8%",
      "sentiment": "Strong Bullish",
      "conviction_tier": "\ud83d\udc51 Founder Anchor ($12.2M)",
      "conviction_score": 99,
      "sec_url": "https://www.sec.gov/edgar/searchedgar/companysearch"
    },
    {
      "id": "sec-180d-crwd-1",
      "insider_name": "Burt Podbere (CFO)",
      "ticker": "CRWD",
      "company_name": "CrowdStrike Holdings",
      "role": "Chief Financial Officer",
      "transaction_type": "Purchase (Open Market)",
      "shares_traded": 15000,
      "price_per_share": 310.0,
      "total_value": "$4,650,000",
      "filing_date": "2026-03-24",
      "form_type": "SEC Form 4",
      "direct_ownership_pct": "0.8%",
      "sentiment": "Strong Bullish",
      "conviction_tier": "\ud83d\udc51 C-Suite Buy ($4.6M)",
      "conviction_score": 92,
      "sec_url": "https://www.sec.gov/edgar/searchedgar/companysearch"
    },
    {
      "id": "sec-180d-msft-2",
      "insider_name": "Amy Hood (EVP & CFO)",
      "ticker": "MSFT",
      "company_name": "Microsoft Corp.",
      "role": "Chief Financial Officer",
      "transaction_type": "Purchase (Direct Open Market)",
      "shares_traded": 20000,
      "price_per_share": 415.0,
      "total_value": "$8,300,000",
      "filing_date": "2026-03-15",
      "form_type": "SEC Form 4",
      "direct_ownership_pct": "0.7%",
      "sentiment": "Strong Bullish",
      "conviction_tier": "\ud83d\udc51 CFO Buy ($8.3M)",
      "conviction_score": 95,
      "sec_url": "https://www.sec.gov/edgar/searchedgar/companysearch"
    },
    {
      "id": "sec-1y-nvda-1",
      "insider_name": "Jensen Huang (CEO & President)",
      "ticker": "NVDA",
      "company_name": "NVIDIA Corporation",
      "role": "Chief Executive Officer / Director",
      "transaction_type": "Purchase (Long Term Direct)",
      "shares_traded": 200000,
      "price_per_share": 98.4,
      "total_value": "$19,680,000",
      "filing_date": "2026-01-10",
      "form_type": "SEC Form 4",
      "direct_ownership_pct": "3.9%",
      "sentiment": "Strong Bullish",
      "conviction_tier": "\ud83d\udc51 CEO Buy ($19.7M)",
      "conviction_score": 99,
      "sec_url": "https://www.sec.gov/edgar/searchedgar/companysearch"
    },
    {
      "id": "sec-1y-lly-1",
      "insider_name": "David A. Ricks (Chair & CEO)",
      "ticker": "LLY",
      "company_name": "Eli Lilly & Co.",
      "role": "Chairman & CEO",
      "transaction_type": "Purchase (Direct Holding)",
      "shares_traded": 20000,
      "price_per_share": 720.0,
      "total_value": "$14,400,000",
      "filing_date": "2025-11-12",
      "form_type": "SEC Form 4",
      "direct_ownership_pct": "1.3%",
      "sentiment": "Strong Bullish",
      "conviction_tier": "\ud83d\udc51 CEO Buy ($14.4M)",
      "conviction_score": 97,
      "sec_url": "https://www.sec.gov/edgar/searchedgar/companysearch"
    }
  ],
  "options_flow": [
    {
      "id": "opt-nvda-1",
      "time": "10:42:15",
      "date": "2026-08-28",
      "ticker": "NVDA",
      "type": "CALL SWEEP",
      "strike": "$220.00",
      "expiration": "2026-09-18",
      "spot_price": 213.05,
      "premium": "$3,450,000",
      "volume_oi_ratio": 4.85,
      "implied_volatility": "44.2%",
      "order_type": "Ask (Aggressive Buying)",
      "sentiment": "Strong Bullish",
      "signal_strength": 98,
      "details": {
        "execution_urgency": "High (Executed across 6 options exchanges simultaneously)",
        "strike_distance_pct": 3.26,
        "moneyness": "Out-of-the-Money (OTM)",
        "delta_est": 0.42,
        "gamma_pin_level": "$220.00 strike concentration",
        "open_interest_before": 1240,
        "volume_today": 6014,
        "institutional_intent": "Speculative breakout positioning ahead of institutional tech conference and forward guidance revisions.",
        "market_maker_hedging_impact": "Positive Gamma forcing market makers to buy underlying shares on upward momentum."
      }
    },
    {
      "id": "opt-nvo-1",
      "time": "10:38:40",
      "date": "2026-08-28",
      "ticker": "NVO",
      "type": "CALL BLOCK",
      "strike": "$145.00",
      "expiration": "2026-10-16",
      "spot_price": 138.5,
      "premium": "$1,820,000",
      "volume_oi_ratio": 3.42,
      "implied_volatility": "32.8%",
      "order_type": "Above Ask (High Urgency)",
      "sentiment": "Strong Bullish",
      "signal_strength": 94,
      "details": {
        "execution_urgency": "Extreme (Buyer paid above prevailing ask price to guarantee single-print fill)",
        "strike_distance_pct": 4.69,
        "moneyness": "Out-of-the-Money (OTM)",
        "delta_est": 0.38,
        "gamma_pin_level": "$145.00 major resistance magnet",
        "open_interest_before": 2100,
        "volume_today": 7182,
        "institutional_intent": "High-conviction positioning on Phase 3 oral GLP-1 readout milestones.",
        "market_maker_hedging_impact": "Accelerating delta hedging required if spot crosses $140 threshold."
      }
    },
    {
      "id": "opt-pltr-1",
      "time": "10:35:12",
      "date": "2026-08-27",
      "ticker": "PLTR",
      "type": "CALL SWEEP",
      "strike": "$190.00",
      "expiration": "2026-09-18",
      "spot_price": 182.4,
      "premium": "$2,890,000",
      "volume_oi_ratio": 6.2,
      "implied_volatility": "52.1%",
      "order_type": "Above Ask (High Urgency)",
      "sentiment": "Strong Bullish",
      "signal_strength": 97,
      "details": {
        "execution_urgency": "Extreme (Multi-exchange sweep lifting ask offers across all venues)",
        "strike_distance_pct": 4.17,
        "moneyness": "Out-of-the-Money (OTM)",
        "delta_est": 0.45,
        "gamma_pin_level": "$190.00 gamma squeeze strike",
        "open_interest_before": 2800,
        "volume_today": 17360,
        "institutional_intent": "Commercial AIP customer expansion and S&P 500 institutional reweighting inflows.",
        "market_maker_hedging_impact": "Dealer short gamma driving violent squeeze dynamics above $185."
      }
    },
    {
      "id": "opt-tsla-1",
      "time": "10:31:05",
      "date": "2026-08-27",
      "ticker": "TSLA",
      "type": "PUT SWEEP",
      "strike": "$330.00",
      "expiration": "2026-08-28",
      "spot_price": 350.25,
      "premium": "$2,150,000",
      "volume_oi_ratio": 5.12,
      "implied_volatility": "58.4%",
      "order_type": "Bid (Aggressive Hedging)",
      "sentiment": "Bearish / Tail Hedge",
      "signal_strength": 88,
      "details": {
        "execution_urgency": "High (Rapid multi-exchange liquidity sweep)",
        "strike_distance_pct": -5.78,
        "moneyness": "Out-of-the-Money (OTM)",
        "delta_est": -0.31,
        "gamma_pin_level": "$330.00 downside support floor",
        "open_interest_before": 3400,
        "volume_today": 17400,
        "institutional_intent": "Short-term downside protection or volatility arbitrage against delivery figures.",
        "market_maker_hedging_impact": "Negative gamma zone accelerating selling if $345 support breaks."
      }
    },
    {
      "id": "opt-vrt-1",
      "time": "10:28:18",
      "date": "2026-08-26",
      "ticker": "VRT",
      "type": "CALL SWEEP",
      "strike": "$160.00",
      "expiration": "2026-10-16",
      "spot_price": 149.2,
      "premium": "$4,250,000",
      "volume_oi_ratio": 7.4,
      "implied_volatility": "49.0%",
      "order_type": "Above Ask (High Urgency)",
      "sentiment": "Strong Bullish",
      "signal_strength": 96,
      "details": {
        "execution_urgency": "High (Massive out-of-the-money liquid cooling call buying)",
        "strike_distance_pct": 7.24,
        "moneyness": "Out-of-the-Money (OTM)",
        "delta_est": 0.36,
        "gamma_pin_level": "$160.00 gamma magnet",
        "open_interest_before": 950,
        "volume_today": 7030,
        "institutional_intent": "Datacenter direct-to-chip liquid cooling supply contract expansion.",
        "market_maker_hedging_impact": "Dealer buying underlying shares on any pullbacks to $145."
      }
    },
    {
      "id": "opt-avgo-1",
      "time": "10:20:10",
      "date": "2026-08-25",
      "ticker": "AVGO",
      "type": "CALL SWEEP",
      "strike": "$310.00",
      "expiration": "2026-09-18",
      "spot_price": 296.8,
      "premium": "$3,840,000",
      "volume_oi_ratio": 4.15,
      "implied_volatility": "39.5%",
      "order_type": "Ask (Aggressive)",
      "sentiment": "Strong Bullish",
      "signal_strength": 95,
      "details": {
        "execution_urgency": "High (Custom ASIC hyperscaler order flow)",
        "strike_distance_pct": 4.45,
        "moneyness": "Out-of-the-Money (OTM)",
        "delta_est": 0.41,
        "gamma_pin_level": "$310.00 resistance pivot",
        "open_interest_before": 1400,
        "volume_today": 5810,
        "institutional_intent": "Custom silicon TPU/XPU datacenter revenue inflection.",
        "market_maker_hedging_impact": "Positive gamma ramp above $300."
      }
    },
    {
      "id": "opt-lly-1",
      "time": "10:15:22",
      "date": "2026-08-15",
      "ticker": "LLY",
      "type": "CALL SWEEP",
      "strike": "$950.00",
      "expiration": "2026-11-20",
      "spot_price": 920.4,
      "premium": "$5,640,000",
      "volume_oi_ratio": 3.9,
      "implied_volatility": "28.5%",
      "order_type": "Ask (Aggressive)",
      "sentiment": "Strong Bullish",
      "signal_strength": 92,
      "details": {
        "execution_urgency": "High (Multi-month LEAP accumulation)",
        "strike_distance_pct": 3.22,
        "moneyness": "Out-of-the-Money (OTM)",
        "delta_est": 0.44,
        "gamma_pin_level": "$950.00 institutional magnet",
        "open_interest_before": 1850,
        "volume_today": 7215,
        "institutional_intent": "Long-term institutional accumulation betting on sustained gross margin expansion.",
        "market_maker_hedging_impact": "Steady upward pressure as spot converges toward $950 strike."
      }
    },
    {
      "id": "opt-crwd-1",
      "time": "10:11:45",
      "date": "2026-08-12",
      "ticker": "CRWD",
      "type": "CALL SWEEP",
      "strike": "$420.00",
      "expiration": "2026-10-16",
      "spot_price": 398.5,
      "premium": "$4,410,000",
      "volume_oi_ratio": 5.8,
      "implied_volatility": "46.7%",
      "order_type": "Above Ask (High Urgency)",
      "sentiment": "Strong Bullish",
      "signal_strength": 94,
      "details": {
        "execution_urgency": "High (Out-of-the-money cloud cybersecurity call sweep)",
        "strike_distance_pct": 5.4,
        "moneyness": "Out-of-the-Money (OTM)",
        "delta_est": 0.37,
        "gamma_pin_level": "$420.00 breakout target",
        "open_interest_before": 1120,
        "volume_today": 6500,
        "institutional_intent": "Betting on accelerated ARR growth and platform module adoption.",
        "market_maker_hedging_impact": "Dealer buying supporting $390 floor."
      }
    },
    {
      "id": "opt-tsm-1",
      "time": "10:02:18",
      "date": "2026-08-08",
      "ticker": "TSM",
      "type": "CALL SWEEP",
      "strike": "$210.00",
      "expiration": "2026-10-16",
      "spot_price": 196.3,
      "premium": "$6,620,000",
      "volume_oi_ratio": 4.6,
      "implied_volatility": "37.4%",
      "order_type": "Ask (Aggressive)",
      "sentiment": "Strong Bullish",
      "signal_strength": 93,
      "details": {
        "execution_urgency": "High (Multi-venue ADR sweep)",
        "strike_distance_pct": 6.98,
        "moneyness": "Out-of-the-Money (OTM)",
        "delta_est": 0.39,
        "gamma_pin_level": "$210.00 institutional magnet",
        "open_interest_before": 3100,
        "volume_today": 14260,
        "institutional_intent": "Leading foundry pricing power and CoWoS advanced packaging capacity double.",
        "market_maker_hedging_impact": "Delta ramp supporting upward continuation."
      }
    },
    {
      "id": "opt-amd-1",
      "time": "10:07:30",
      "date": "2026-08-04",
      "ticker": "AMD",
      "type": "CALL BLOCK",
      "strike": "$185.00",
      "expiration": "2026-09-18",
      "spot_price": 174.6,
      "premium": "$4,780,000",
      "volume_oi_ratio": 3.75,
      "implied_volatility": "42.0%",
      "order_type": "Ask (Aggressive)",
      "sentiment": "Bullish",
      "signal_strength": 89,
      "details": {
        "execution_urgency": "Moderate-High (Single institutional block print)",
        "strike_distance_pct": 5.95,
        "moneyness": "Out-of-the-Money (OTM)",
        "delta_est": 0.35,
        "gamma_pin_level": "$185.00 resistance pivot",
        "open_interest_before": 2400,
        "volume_today": 9000,
        "institutional_intent": "Positioning ahead of MI350 server deployment benchmarks.",
        "market_maker_hedging_impact": "Hedging active above $175."
      }
    },
    {
      "id": "opt-spy-30d",
      "time": "09:45:10",
      "date": "2026-08-01",
      "ticker": "SPY",
      "type": "DARK POOL BLOCK",
      "strike": "Spot Equity",
      "expiration": "N/A",
      "spot_price": 762.1,
      "premium": "$3,000,000",
      "volume_oi_ratio": 2.1,
      "implied_volatility": "14.5%",
      "order_type": "Cross Trade (Off-Exchange OTC)",
      "sentiment": "Institutional Inflow",
      "signal_strength": 91,
      "details": {
        "execution_urgency": "Institutional Rebalancing",
        "strike_distance_pct": 0.0,
        "moneyness": "At-the-Market",
        "delta_est": 1.0,
        "gamma_pin_level": "$760.00 pivot floor",
        "open_interest_before": 0,
        "volume_today": 35000,
        "institutional_intent": "Systematic month-start liquidity inflow.",
        "market_maker_hedging_impact": "Neutralizing delta."
      }
    },
    {
      "id": "opt-90d-nvda-1",
      "time": "11:15:30",
      "date": "2026-07-20",
      "ticker": "NVDA",
      "type": "CALL SWEEP",
      "strike": "$190.00",
      "expiration": "2026-12-18",
      "spot_price": 178.5,
      "premium": "$12,500,000",
      "volume_oi_ratio": 5.4,
      "implied_volatility": "46.2%",
      "order_type": "Above Ask",
      "sentiment": "Strong Bullish",
      "signal_strength": 99,
      "details": {
        "execution_urgency": "Whale Order ($12.5M LEAP Sweep)",
        "strike_distance_pct": 6.44,
        "moneyness": "Out-of-the-Money (OTM)",
        "delta_est": 0.46,
        "gamma_pin_level": "$190.00 magnet",
        "open_interest_before": 3100,
        "volume_today": 16200,
        "institutional_intent": "Long-term hyperscaler compute buildout thesis.",
        "market_maker_hedging_impact": "Persistent dealer buy pressure."
      }
    },
    {
      "id": "opt-90d-pltr-1",
      "time": "10:50:18",
      "date": "2026-07-12",
      "ticker": "PLTR",
      "type": "CALL SWEEP",
      "strike": "$160.00",
      "expiration": "2026-11-20",
      "spot_price": 148.2,
      "premium": "$8,900,000",
      "volume_oi_ratio": 6.8,
      "implied_volatility": "54.0%",
      "order_type": "Ask (Aggressive)",
      "sentiment": "Strong Bullish",
      "signal_strength": 96,
      "details": {
        "execution_urgency": "Extreme ($8.9M multi-exchange print)",
        "strike_distance_pct": 7.96,
        "moneyness": "Out-of-the-Money (OTM)",
        "delta_est": 0.41,
        "gamma_pin_level": "$160.00 pin",
        "open_interest_before": 1900,
        "volume_today": 18400,
        "institutional_intent": "Government AI telemetry expansion.",
        "market_maker_hedging_impact": "Delta squeeze active."
      }
    },
    {
      "id": "opt-90d-qqq-1",
      "time": "09:58:05",
      "date": "2026-06-25",
      "ticker": "QQQ",
      "type": "DARK POOL BLOCK",
      "strike": "Spot Equity",
      "expiration": "N/A",
      "spot_price": 542.1,
      "premium": "$30,000,000",
      "volume_oi_ratio": 2.45,
      "implied_volatility": "18.2%",
      "order_type": "Cross Trade (Off-Exchange OTC)",
      "sentiment": "Institutional Inflow",
      "signal_strength": 92,
      "details": {
        "execution_urgency": "Institutional Print ($30.0M block size)",
        "strike_distance_pct": 0.0,
        "moneyness": "At-the-Market",
        "delta_est": 1.0,
        "gamma_pin_level": "$540.00 pivot floor",
        "open_interest_before": 0,
        "volume_today": 48200,
        "institutional_intent": "Tech sector core allocation by quantitative liquidity providers.",
        "market_maker_hedging_impact": "Neutralizing off-exchange volatility."
      }
    },
    {
      "id": "opt-180d-spy-1",
      "time": "10:24:50",
      "date": "2026-04-18",
      "ticker": "SPY",
      "type": "DARK POOL BLOCK",
      "strike": "Spot Equity",
      "expiration": "N/A",
      "spot_price": 745.2,
      "premium": "$48,200,000",
      "volume_oi_ratio": 2.1,
      "implied_volatility": "14.5%",
      "order_type": "Cross Trade (Off-Exchange OTC)",
      "sentiment": "Institutional Inflow",
      "signal_strength": 91,
      "details": {
        "execution_urgency": "Institutional Sizing ($48.2M single dark pool print)",
        "strike_distance_pct": 0.0,
        "moneyness": "At-the-Market",
        "delta_est": 1.0,
        "gamma_pin_level": "$745.00 broad index pivot",
        "open_interest_before": 0,
        "volume_today": 62900,
        "institutional_intent": "Passive benchmark rebalancing and systematic sovereign fund liquidity allocation.",
        "market_maker_hedging_impact": "Neutralizing off-exchange volatility."
      }
    },
    {
      "id": "opt-180d-nvda-1",
      "time": "11:05:10",
      "date": "2026-03-22",
      "ticker": "NVDA",
      "type": "CALL SWEEP",
      "strike": "$150.00",
      "expiration": "2026-10-16",
      "spot_price": 135.4,
      "premium": "$26,100,000",
      "volume_oi_ratio": 6.1,
      "implied_volatility": "42.0%",
      "order_type": "Above Ask",
      "sentiment": "Strong Bullish",
      "signal_strength": 99,
      "details": {
        "execution_urgency": "Mega Whale ($26.1M Call Sweep)",
        "strike_distance_pct": 10.78,
        "moneyness": "Out-of-the-Money (OTM)",
        "delta_est": 0.44,
        "gamma_pin_level": "$150.00 strike target",
        "open_interest_before": 4200,
        "volume_today": 34000,
        "institutional_intent": "Massive post-GTC compute expansion positioning.",
        "market_maker_hedging_impact": "Dealer buying supporting structural trend."
      }
    },
    {
      "id": "opt-1y-spy-1",
      "time": "14:10:05",
      "date": "2025-11-15",
      "ticker": "SPY",
      "type": "DARK POOL BLOCK",
      "strike": "Spot Equity",
      "expiration": "N/A",
      "spot_price": 685.4,
      "premium": "$65,000,000",
      "volume_oi_ratio": 3.1,
      "implied_volatility": "13.2%",
      "order_type": "Cross Trade (Off-Exchange OTC)",
      "sentiment": "Institutional Inflow",
      "signal_strength": 95,
      "details": {
        "execution_urgency": "Sovereign Wealth Fund Rebalance ($65M print)",
        "strike_distance_pct": 0.0,
        "moneyness": "At-the-Market",
        "delta_est": 1.0,
        "gamma_pin_level": "$685.00 index support",
        "open_interest_before": 0,
        "volume_today": 94000,
        "institutional_intent": "Strategic annual benchmark allocation.",
        "market_maker_hedging_impact": "Neutralizing broad volatility."
      }
    },
    {
      "id": "opt-1y-qqq-1",
      "time": "13:40:20",
      "date": "2025-10-22",
      "ticker": "QQQ",
      "type": "DARK POOL BLOCK",
      "strike": "Spot Equity",
      "expiration": "N/A",
      "spot_price": 495.2,
      "premium": "$51,500,000",
      "volume_oi_ratio": 2.8,
      "implied_volatility": "16.8%",
      "order_type": "Cross Trade (Off-Exchange OTC)",
      "sentiment": "Institutional Inflow",
      "signal_strength": 93,
      "details": {
        "execution_urgency": "Major Institutional Print ($51.5M)",
        "strike_distance_pct": 0.0,
        "moneyness": "At-the-Market",
        "delta_est": 1.0,
        "gamma_pin_level": "$495.00 anchor",
        "open_interest_before": 0,
        "volume_today": 78000,
        "institutional_intent": "Tech sector systematic accumulation.",
        "market_maker_hedging_impact": "Neutralizing delta."
      }
    }
  ]
} as unknown as SmartMoneyOverview;
}

/**
 * Strict Smart Money Overview fetcher that throws on network failure, timeout,
 * HTTP 5xx, or malformed payloads, preventing silent fallback promotion.
 */
export async function fetchSmartMoneyOverviewStrict(): Promise<SmartMoneyOverview> {
  return fetchSmartMoneyOverview({ throwOnError: true, allowFallback: false });
}

const PREFETCH_CACHE = new Set<string>();

/**
 * High-speed background prefetcher with deduplication for hover triggers.
 */
export function prefetchAssetAnalytics(symbol: string, period: string = "1y", interval: string = "1d", userRole: string = "LONG_TERM"): void {
  if (typeof window === "undefined" || !symbol) return;
  const upper = symbol.toUpperCase().replace("-USD", "");
  const cacheKey = `${upper}_${period}_${interval}_${userRole}`;
  if (PREFETCH_CACHE.has(cacheKey)) return;
  PREFETCH_CACHE.add(cacheKey);

  // Background non-blocking prefetch
  fetchAssetAnalytics(symbol, period, interval, userRole).catch(() => {});
}

export interface UserRiskTelemetry {
  available: boolean;
  userId: string;
  accountEquity: number | null;
  consecutiveLossStreak: number;
  dailyDrawdownPct: number;
  ruleAdherencePct: number | null;
  brierScore: number | null;
  totalTrades: number;
  isCalibrated: boolean;
  source: string;
}

export interface JournalTradeRecord {
  id: string;
  ticker?: string | null;
  symbol?: string | null;
  setup?: string | null;
  setupName?: string | null;
  entryPrice: number;
  exitPrice?: number | null;
  shares: number;
  remainingShares?: number | null;
  rAchieved?: number | null;
  followedRules?: boolean | null;
  confidence?: number | null;
  pnl?: string | null;
  pnlRaw?: number | null;
  status: string;
  date?: string | null;
  entryDate?: string | null;
  exitDate?: string | null;
  closedAt?: string | null;
  parentTradeId?: string | null;
  executionRole?: string | null;
  notes?: string | null;
  target1?: number | null;
  stopLoss?: number | null;
  idempotencyKey?: string | null;
  createdAt?: string | null;
}

/**
 * Fetch authoritative behavioral risk telemetry derived directly from persistent database records.
 */
export async function fetchUserRiskTelemetry(userId?: string): Promise<UserRiskTelemetry | null> {
  try {
    const url = `${getApiBaseUrl()}/journal/telemetry`;
    const headers: Record<string, string> = { ...(ARX_API_HEADERS as Record<string, string>) };
    if (userId) {
      headers["X-User-Id"] = userId;
    }
    const res = await fetch(url, { headers, credentials: "omit" });
    if (!res.ok) {
      return null;
    }
    return await res.json();
  } catch (err) {
    console.warn("Failed to fetch user risk telemetry from API:", err);
    return null;
  }
}

/**
 * Fetch chronological trade execution journal from persistent database.
 */
export async function fetchJournalTrades(limit: number = 50, userId?: string): Promise<JournalTradeRecord[]> {
  try {
    const url = `${getApiBaseUrl()}/journal/trades?limit=${Math.min(Math.max(1, limit), 500)}`;
    const headers: Record<string, string> = { ...(ARX_API_HEADERS as Record<string, string>) };
    if (userId) {
      headers["X-User-Id"] = userId;
    }
    const res = await fetch(url, { headers, credentials: "omit" });
    if (!res.ok) {
      return [];
    }
    const data = await res.json();
    return Array.isArray(data) ? data : [];
  } catch (err) {
    console.warn("Failed to fetch journal trades from API:", err);
    return [];
  }
}

/**
 * Record a completed trade execution or authorized trade plan in the persistent journal.
 */
export async function saveJournalTrade(
  trade: {
    symbol: string;
    setupName?: string;
    entryPrice: number;
    exitPrice?: number;
    shares: number;
    rAchieved?: number;
    followedRules?: boolean;
    confidence?: number;
    pnl?: number;
    status: string;
    entryDate?: string;
    exitDate?: string;
  },
  userId?: string
): Promise<JournalTradeRecord | null> {
  try {
    const url = `${getApiBaseUrl()}/journal/trades`;
    const headers: Record<string, string> = { ...(ARX_API_HEADERS as Record<string, string>) };
    if (userId) {
      headers["X-User-Id"] = userId;
    }
    const res = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify(trade),
      credentials: "omit",
    });
    if (!res.ok) {
      return null;
    }
    return await res.json();
  } catch (err) {
    console.warn("Failed to save journal trade to API:", err);
    return null;
  }
}

/**
 * Record an actual broker execution fill in the persistent journal and sync active portfolio holding.
 */
export async function recordBrokerFill(
  fill: TradeFillInput,
  userId?: string
): Promise<JournalTradeRecord | null> {
  try {
    const url = `${getApiBaseUrl()}/journal/fill`;
    const headers: Record<string, string> = { ...(ARX_API_HEADERS as Record<string, string>) };
    if (userId) {
      headers["X-User-Id"] = userId;
    }
    const res = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify(fill),
      credentials: "omit",
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      console.warn("Failed to record broker fill:", errData.detail || res.statusText);
      return null;
    }
    return await res.json();
  } catch (err) {
    console.warn("Network error recording broker fill:", err);
    return null;
  }
}

/**
 * Safe error message extractor for API operations.
 * Preserves safe 4xx validation detail while ensuring unknown 5xx errors retain a generic safe fallback.
 */
export function extractSafeApiError(status: number, errData: any): string {
  if (status >= 400 && status < 500 && errData && typeof errData.detail === "string") {
    const detail = errData.detail.trim();
    if (detail && !detail.includes("Traceback") && !detail.includes("Internal") && detail.length <= 300) {
      return detail;
    }
  }
  return "Failed to record exit. Server rejected or returned an error.";
}

/**
 * Record a partial scale-out or complete exit on an active open trade.
 */
export async function recordTradeExit(
  exitReq: TradeExitInput,
  userId?: string
): Promise<JournalTradeRecord | null> {
  try {
    const url = `${getApiBaseUrl()}/journal/exit`;
    const headers: Record<string, string> = { ...(ARX_API_HEADERS as Record<string, string>) };
    if (userId) {
      headers["X-User-Id"] = userId;
    }
    const res = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify(exitReq),
      credentials: "omit",
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      const safeMsg = extractSafeApiError(res.status, errData);
      console.warn("Failed to record trade exit:", safeMsg);
      throw new Error(safeMsg);
    }
    return await res.json();
  } catch (err: any) {
    if (err?.message && err.message !== "Failed to fetch") {
      throw err;
    }
    console.warn("Network error recording trade exit:", err);
    throw new Error("Network error recording trade exit. Please try again.");
  }
}

/**
 * Convenience method to close 100% of an active holding.
 */
export async function recordTradeClose(
  closeReq: TradeCloseInput,
  userId?: string
): Promise<JournalTradeRecord | null> {
  try {
    const url = `${getApiBaseUrl()}/journal/close`;
    const headers: Record<string, string> = { ...(ARX_API_HEADERS as Record<string, string>) };
    if (userId) {
      headers["X-User-Id"] = userId;
    }
    const res = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify(closeReq),
      credentials: "omit",
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      const safeMsg = extractSafeApiError(res.status, errData);
      console.warn("Failed to close trade position:", safeMsg);
      throw new Error(safeMsg);
    }
    return await res.json();
  } catch (err: any) {
    if (err?.message && err.message !== "Failed to fetch") {
      throw err;
    }
    console.warn("Network error closing trade position:", err);
    throw new Error("Network error closing trade position. Please try again.");
  }
}

// =====================================================================
// Phase P2: ETF Institutional Risk Profile & Dynamic Sector Contracts
// =====================================================================

export interface EtfVarDetail {
  confidence: number;
  method: string;
  daily_var: number;
  daily_var_pct: number;
  unit: string;
  sign_convention: string;
  z_gaussian: number;
  z_cornish_fisher: number;
  skewness: number;
  excess_kurtosis: number;
  observations: number;
}

export interface EtfSectorAllocation {
  sector: string;
  weightPct: number;
  raw_sector_key?: string;
}

export interface EtfRiskProfileData {
  symbol: string;
  as_of: string;
  history_start?: string | null;
  history_end?: string | null;
  period: string;
  observation_count: number;
  quality: {
    state: "ESTABLISHED" | "PARTIAL" | "INSUFFICIENT_HISTORY" | "NOT_AVAILABLE";
    warnings: string[];
  };
  drawdown: {
    maximum: number | null;
    maximum_pct: number | null;
    current: number | null;
    current_pct: number | null;
    peak_date: string | null;
    trough_date: string | null;
    recovery_date: string | null;
    recovery_days: number | null;
    recovery_state: "RECOVERED" | "UNRECOVERED" | "INSUFFICIENT_DATA";
  };
  risk_adjusted_returns: {
    sharpe: number | null;
    sortino: number | null;
    calmar: number | null;
  };
  value_at_risk: {
    var_95: EtfVarDetail | null;
    var_99: EtfVarDetail | null;
    horizon: string;
    method: string;
    unit: string;
  };
  volatility: {
    realized_annualized_pct: number | null;
    regime: "LOW" | "MODERATE" | "HIGH" | "UNKNOWN";
    history_200d: number[];
  };
  max_drawdown_pct: number | null;
  max_drawdown_date: string | null;
  recovery_days: number | null;
  current_drawdown_pct: number | null;
  sharpe_ratio: number | null;
  sortino_ratio: number | null;
  calmar_ratio: number | null;
  var_95_daily_pct: number | null;
  var_99_daily_pct: number | null;
  annualized_volatility_pct: number | null;
  volatility_regime: "LOW" | "MODERATE" | "HIGH" | "UNKNOWN";
  vol_history_200d: number[];
  sectors: EtfSectorAllocation[];
  source_provenance: string;
}

export interface EtfSectorDecompositionData {
  symbol: string;
  as_of: string;
  source: string;
  conservation_policy: string;
  total_weight_pct: number;
  sectors: EtfSectorAllocation[];
  is_dynamic: boolean;
}

/**
 * Fetch institutional risk profile and fund-native metrics for an ETF.
 * Returns null if the symbol is not an ETF or if network error occurs.
 */
export async function fetchEtfProfile(
  symbol: string,
  period: string = "1y"
): Promise<EtfRiskProfileData | null> {
  if (!symbol) return null;
  try {
    const cleanSym = encodeURIComponent(symbol.trim().toUpperCase().replace("-USD", ""));
    const url = `${getApiBaseUrl()}/etf/profile/${cleanSym}?period=${period}`;
    const res = await fetch(url, {
      method: "GET",
      headers: { ...(ARX_API_HEADERS as Record<string, string>) },
      credentials: "omit",
    });
    if (!res.ok) {
      if (res.status === 400) {
        return null;
      }
      console.warn(`Failed to fetch ETF profile for ${symbol}: HTTP ${res.status}`);
      return null;
    }
    return (await res.json()) as EtfRiskProfileData;
  } catch (err) {
    console.warn(`Network error fetching ETF profile for ${symbol}:`, err);
    return null;
  }
}

/**
 * Fetch dynamic sector weight allocations for an ETF.
 */
export async function fetchEtfSectors(
  symbol: string
): Promise<EtfSectorDecompositionData | null> {
  if (!symbol) return null;
  try {
    const cleanSym = encodeURIComponent(symbol.trim().toUpperCase().replace("-USD", ""));
    const url = `${getApiBaseUrl()}/etf/sectors/${cleanSym}`;
    const res = await fetch(url, {
      method: "GET",
      headers: { ...(ARX_API_HEADERS as Record<string, string>) },
      credentials: "omit",
    });
    if (!res.ok) {
      return null;
    }
    return (await res.json()) as EtfSectorDecompositionData;
  } catch (err) {
    console.warn(`Network error fetching ETF sectors for ${symbol}:`, err);
    return null;
  }
}
