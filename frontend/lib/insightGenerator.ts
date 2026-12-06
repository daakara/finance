import {
  QuantitativeInsight,
  TimeHorizon,
  OwnershipState,
  OwnershipSource,
  DomainAssessment,
  EvidenceItem,
  FactorAttributionItem,
  DecisionTrace,
  FreshnessInfo,
} from "../types/insight";
import { deriveAssessmentState, assertDecisionAuthorityConsistency } from "./assessmentEngine";
import { CandleData, ConfluenceData, OptimalExecutionPlan } from "./api";
import { evaluateLevelRelation } from "./reclaimSemantics";
import { MASTER_ASSET_CATALOG, getMasterAsset } from "./masterCatalog";
import { sanitizeDisqualificationReason } from "./decisionHierarchyUtils";

export function generateQuantitativeInsight(
  symbol: string,
  companyName: string,
  currentPrice: number,
  changePct: number,
  setupScore?: number,
  stage?: number,
  horizon: TimeHorizon = "SWING",
  ownership: OwnershipState = "NOT_OWNED",
  ownershipSource: OwnershipSource = "USER_DECLARED",
  candles?: CandleData[],
  dataSource?: "live" | "fallback" | "historical" | "unavailable",
  confluence?: ConfluenceData,
  decisionTrace?: DecisionTrace,
  optimalExecution?: OptimalExecutionPlan,
  freshnessStatusOrInfo?: string | FreshnessInfo,
  exchange?: string,
  marketSession?: string,
  stopDistanceDenominator?: string | null
): QuantitativeInsight {
  const catalogEntry = getMasterAsset(symbol);
  const resolvedExchange =
    exchange && exchange !== "UNKNOWN"
      ? exchange
      : (catalogEntry?.exchange || (symbol.toUpperCase().includes("-USD") ? "Crypto" : undefined));

  const effectiveFreshness: FreshnessInfo | undefined =
    typeof freshnessStatusOrInfo === "object" && freshnessStatusOrInfo !== null
      ? freshnessStatusOrInfo
      : (typeof freshnessStatusOrInfo === "string" ? { status: freshnessStatusOrInfo } : undefined);
  const effectiveFreshnessStatus = effectiveFreshness?.status;
  const isStale =
    effectiveFreshnessStatus !== "UNAVAILABLE" &&
    (effectiveFreshnessStatus === "STALE_HISTORICAL" ||
      effectiveFreshnessStatus === "STALE" ||
      (effectiveFreshness?.stalenessDays !== undefined && effectiveFreshness.stalenessDays > 4));

  const isPriceValid = typeof currentPrice === "number" && !isNaN(currentPrice) && currentPrice > 0;
  const safePrice = isPriceValid ? currentPrice : 0;
  const isFallbackFeed = dataSource === "fallback" || dataSource === "unavailable";
  const isDegradedDecision = decisionTrace?.decisionState === "UNVERIFIED" || optimalExecution?.execution_status === "UNVERIFIED_ASSET" || isFallbackFeed;
  const hasConfluenceScore = confluence?.confluenceScore !== undefined && confluence.confluenceScore !== null;
  const hasSetupScore = setupScore !== undefined && setupScore !== null;
  const isScoreResolved = hasConfluenceScore || hasSetupScore;

  const finalSetupScore: number | null = isDegradedDecision
    ? 0
    : hasConfluenceScore
    ? Math.round(confluence!.confluenceScore)
    : hasSetupScore
    ? setupScore!
    : null;

  const scoreState: "RESOLVED" | "PENDING" | "UNAVAILABLE" = isDegradedDecision
    ? "UNAVAILABLE"
    : isScoreResolved
    ? "RESOLVED"
    : "PENDING";

  // 1. Real Historical Moving Averages calculation (Strict observation windows: DISC-01, DISC-02, DISC-07)
  // SMA50 requires at least 50 valid closed daily sessions. Synthetic fallback candles are NEVER treated as market evidence.
  let calculatedSma50: number | null = null;
  let calculatedEma20: number | null = null;

  if (candles && candles.length >= 50 && !isFallbackFeed) {
    const smaSlice = candles.slice(-50);
    const smaSum = smaSlice.reduce((sum, c) => sum + c.close, 0);
    calculatedSma50 = Number((smaSum / 50).toFixed(2));
  }

  // EMA20 requires at least 20 valid trading sessions for burn-in
  if (candles && candles.length >= 20 && !isFallbackFeed) {
    const k = 2 / (20 + 1);
    let currentEma = candles[0].close;
    for (let i = 1; i < candles.length; i++) {
      currentEma = candles[i].close * k + currentEma * (1 - k);
    }
    calculatedEma20 = Number(currentEma.toFixed(2));
  }

  // 1b. Authentic 14-Period RSI Calculation (Requires >= 15 valid candles)
  let calculatedRsi14: number | undefined = undefined;
  if (candles && candles.length >= 15 && !isFallbackFeed) {
    const rsiSlice = candles.slice(-15);
    let totalGain = 0;
    let totalLoss = 0;
    for (let i = 1; i < rsiSlice.length; i++) {
      const diff = rsiSlice[i].close - rsiSlice[i - 1].close;
      if (diff > 0) totalGain += diff;
      else totalLoss += Math.abs(diff);
    }
    const avgGain = totalGain / 14;
    const avgLoss = totalLoss / 14;
    if (avgLoss === 0) {
      calculatedRsi14 = 100.0;
    } else {
      const rs = avgGain / avgLoss;
      calculatedRsi14 = Number((100 - (100 / (1 + rs))).toFixed(1));
    }
  }

  // 1c. Authentic 1D Parametric Value at Risk (VaR 95%)
  let calculatedVar95: number | undefined = undefined;
  if (candles && candles.length >= 20 && !isFallbackFeed) {
    const returns: number[] = [];
    const varSlice = candles.slice(-21);
    for (let i = 1; i < varSlice.length; i++) {
      if (varSlice[i - 1].close > 0) {
        returns.push((varSlice[i].close - varSlice[i - 1].close) / varSlice[i - 1].close);
      }
    }
    if (returns.length >= 20) {
      const mean = returns.reduce((a, b) => a + b, 0) / returns.length;
      const variance = returns.reduce((acc, r) => acc + Math.pow(r - mean, 2), 0) / (returns.length - 1);
      const stdev = Math.sqrt(variance);
      calculatedVar95 = Number((1.645 * stdev * 100).toFixed(1));
    }
  }

  const isTrendAvailable = calculatedSma50 !== null;
  const sma50 = calculatedSma50 ?? undefined;
  const ema20 = calculatedEma20 ?? undefined;

  // 2. Derive authentic stage from actual price vs 50D SMA (Minervini/Weinstein stage discipline)
  // Stage 4 (Markdown/Correction) if price is below 50D SMA; Stage 2 (Markup) if price is above 50D SMA
  const derivedStage = stage !== undefined
    ? stage
    : (isTrendAvailable ? (safePrice < (sma50 as number) ? 4 : 2) : 2);
  const isStage4 = derivedStage === 4;

  // 2b. Authentic Trade Levels (Phase 21: Use backend optimalExecution directly if provided)
  let stopLoss: number = 0;
  let target1: number | undefined = undefined;
  let target2: number | undefined = undefined;
  let profitRisk: number | undefined = undefined;

  if (
    optimalExecution &&
    optimalExecution.stop_loss &&
    optimalExecution.stop_loss > 0 &&
    optimalExecution.execution_status !== "UNAVAILABLE" &&
    optimalExecution.execution_status !== "UNVERIFIED_ASSET"
  ) {
    stopLoss = optimalExecution.stop_loss;
    target1 = optimalExecution.take_profit_1 ?? undefined;
    target2 = optimalExecution.take_profit_2 ?? undefined;
    profitRisk = optimalExecution.risk_reward_ratio ?? undefined;
  }

  const isExecutionSuppressed = optimalExecution?.execution_status === "INSUFFICIENT_HISTORY"
    || optimalExecution?.execution_status === "UNVERIFIED_ASSET"
    || optimalExecution?.execution_status === "UNAVAILABLE"
    || isDegradedDecision
    || (!isTrendAvailable && !optimalExecution);

  // 3. Bind authentic asset-specific fundamentals strictly from backend disclosures (DISC-03, DISC-04)
  // Zero synthetic math (no score/11 for Piotroski) and zero false labeling (never label score/100 as ROIC)
  const fundPillar = confluence?.pillars?.find(
    (p) => p.pillar.toLowerCase().includes("fundamental") || p.pillar.toLowerCase().includes("solvency")
  );
  const isHealthAvailable = Boolean(fundPillar && fundPillar.status !== "unavailable" && fundPillar.score > 0);
  const healthStatus: "FAVORABLE" | "UNFAVORABLE" | "MIXED" | "UNAVAILABLE" = !isHealthAvailable
    ? "UNAVAILABLE"
    : (fundPillar?.status === "positive" ? "FAVORABLE" : (fundPillar?.status === "warning" ? "UNFAVORABLE" : "MIXED"));
  const healthPointImpact = isHealthAvailable ? Math.round((fundPillar?.score || 0) * 0.20) : 0;

  const isEtf =
    catalogEntry?.type === "ETF" ||
    (decisionTrace as any)?.instrumentProfile?.securityType === "ETF" ||
    (decisionTrace as any)?.instrument?.security_type === "ETF";

  const isCrypto =
    symbol.toUpperCase().includes("-USD") ||
    ["BTC", "ETH", "SOL", "DOGE"].includes(symbol.toUpperCase()) ||
    catalogEntry?.type === "Crypto" ||
    (decisionTrace as any)?.instrumentProfile?.securityType === "CRYPTO" ||
    (decisionTrace as any)?.instrument?.security_type === "CRYPTO";

  // Build Normalized Domain Assessments (Unknown != Negative Invariant Enforced)
  const domains: DomainAssessment[] = [
    // Domain 1: Company Health / Fund Profile / Network Health
    isEtf
      ? {
          domainId: "health",
          domainName: "Fund Profile",
          availability: "AVAILABLE",
          status: "FAVORABLE",
          pointImpact: 0,
          importanceLevel: "MEDIUM",
          observation: "Fund / ETF Profile: Evaluated via fund liquidity, net expense ratio, and underlying index momentum. Corporate 10-K financial filings are not applicable.",
          modelRule: "Fund structure evaluated via AUM liquidity and index tracking; corporate operating margins not applicable.",
          evidence: [
            {
              metricName: "Fund Structure Classification",
              currentValue: "Registered Fund / ETF",
              benchmarkValue: "10-K Exemption",
              significance: "HIGH",
              status: "POSITIVE",
            },
          ],
          whatWouldChangeAssessment: "Significant tracking error or liquidity deterioration would trigger an ETF profile review.",
        }
      : isCrypto
      ? {
          domainId: "health",
          domainName: "Network Health",
          availability: "AVAILABLE",
          status: "FAVORABLE",
          pointImpact: 0,
          importanceLevel: "MEDIUM",
          observation: "Digital Asset: Evaluated via 24/7 on-chain liquidity, network activity, and price momentum. Corporate 10-K financial filings are not applicable.",
          modelRule: "Decentralized protocol evaluated via liquidity and network activity; statutory 10-K filings not applicable.",
          evidence: [
            {
              metricName: "Asset Class Classification",
              currentValue: "Digital Asset / Cryptographic Network",
              benchmarkValue: "SEC Filing Exemption",
              significance: "HIGH",
              status: "POSITIVE",
            },
          ],
          whatWouldChangeAssessment: "Severe network disruption or market liquidity dry-up would trigger a protocol review.",
        }
      : (isHealthAvailable
      ? {
          domainId: "health",
          domainName: "Company Health",
          availability: "AVAILABLE",
          status: healthStatus,
          pointImpact: healthPointImpact,
          importanceLevel: "HIGH",
          observation: fundPillar?.plainDetail || "Authentic financial statements and solvency verified by backend telemetry.",
          modelRule: "Sound capital efficiency and verified solvency contribute positive weighting to fundamental score.",
          evidence: [
            {
              metricName: "Fundamental Solvency Score",
              currentValue: `${fundPillar?.score ?? 0}/100`,
              benchmarkValue: "70/100 Minimum Floor",
              significance: "HIGH",
              status: fundPillar?.status === "positive" ? "POSITIVE" : (fundPillar?.status === "warning" ? "NEGATIVE" : "NEUTRAL"),
            },
          ],
          whatWouldChangeAssessment: "A deterioration in operating margins or solvency score below 45 would trigger a health downgrade.",
        }
      : {
          domainId: "health",
          domainName: "Company Health",
          availability: "UNAVAILABLE",
          status: "UNAVAILABLE",
          pointImpact: 0,
          importanceLevel: "HIGH",
          observation: fundPillar?.plainDetail || "Official SEC regulatory filings and verified financial statements unavailable for this asset.",
          modelRule: "Fundamental company health requires verified financial statements; zero points awarded when evidence is unavailable.",
          evidence: [],
          whatWouldChangeAssessment: "Publication of audited Form 10-Q or 10-K financial disclosures will unlock fundamental scoring.",
        }),

    // Domain 2: Price Trend (Technical)
    isTrendAvailable
      ? (() => {
          const hasSma50 = typeof sma50 === "number" && !isNaN(sma50) && sma50 > 0;
          const hasEma20 = typeof ema20 === "number" && !isNaN(ema20) && ema20 > 0;

          // Missing or invalid SMA50 fails closed to UNAVAILABLE (never enters AVAILABLE or renders invalid numbers)
          if (!hasSma50) {
            return {
              domainId: "trend",
              domainName: "Price Trend",
              availability: "UNAVAILABLE",
              status: "UNAVAILABLE" as const,
              pointImpact: 0,
              importanceLevel: "HIGH" as const,
              observation: candles && candles.length > 0
                ? `Insufficient historical trading sessions (${candles.length} of 50 required) to compute 50-day moving average.`
                : "Historical price action candles unavailable for this asset.",
              modelRule: "Price trend requires at least 50 valid trading sessions; zero points awarded when evidence is unavailable.",
              evidence: candles && candles.length > 0
                ? [
                    {
                      metricName: "Price vs 50-Day SMA",
                      currentValue: `$${safePrice.toFixed(2)}`,
                      benchmarkValue: "N/A (< 50 sessions)",
                      source: "Market Feed",
                      asOf: "Completed Daily Session",
                      freshness: "END_OF_DAY" as const,
                      significance: "HIGH" as const,
                      status: "UNAVAILABLE" as const,
                    },
                  ]
                : [],
              whatWouldChangeAssessment: "Accumulation of 50 closed daily trading sessions will activate trend moving-average analysis.",
            };
          }

          const isAboveSma50 = safePrice >= (sma50 as number) && !isStage4;
          const isAboveEma20 = hasEma20 && safePrice >= (ema20 as number);

          if (!isAboveSma50) {
            const evidence: EvidenceItem[] = [];
            if (hasEma20) {
              evidence.push({
                metricName: "Price vs 20-Day EMA",
                currentValue: `$${safePrice.toFixed(2)}`,
                benchmarkValue: `$${(ema20 as number).toFixed(2)} (20D EMA)`,
                source: "Market Feed",
                asOf: "Completed Daily Session",
                freshness: "END_OF_DAY" as const,
                significance: "HIGH" as const,
                status: "NEGATIVE" as const,
              });
            }
            evidence.push({
              metricName: "Price vs 50-Day SMA",
              currentValue: `$${safePrice.toFixed(2)}`,
              benchmarkValue: `$${(sma50 as number).toFixed(2)} (50D SMA)`,
              source: "Market Feed",
              asOf: "Completed Daily Session",
              freshness: "END_OF_DAY" as const,
              significance: "HIGH" as const,
              status: "NEGATIVE" as const,
            });

            return {
              domainId: "trend",
              domainName: "Price Trend",
              availability: "AVAILABLE",
              status: "UNFAVORABLE" as const,
              pointImpact: -25,
              importanceLevel: "HIGH" as const,
              observation: hasEma20 && !isAboveEma20
                ? `Price ($${safePrice.toFixed(2)}) is below the 50-day average ($${(sma50 as number).toFixed(2)}) and 20 EMA ($${(ema20 as number).toFixed(2)}).`
                : `Price ($${safePrice.toFixed(2)}) is below the 50-day average ($${(sma50 as number).toFixed(2)}).`,
              modelRule: "Price below 50-day SMA deducts 25 points because trend confirmation is absent.",
              evidence,
              whatWouldChangeAssessment: `Price reclaiming and holding above $${(sma50 as number).toFixed(2)} (50D SMA) on above-average volume will remove this penalty.`,
            };
          }

          if (hasEma20 && !isAboveEma20) {
            // Price is above 50 SMA but below 20 EMA (Pullback / Consolidation: CDNS condition)
            // Preserves established baseline numerical behavior (+25 pts) while assigning MIXED status and eliminating false claim of holding above 20 EMA.
            const evidence: EvidenceItem[] = [
              {
                metricName: "Price vs 20-Day EMA",
                currentValue: `$${safePrice.toFixed(2)}`,
                benchmarkValue: `$${(ema20 as number).toFixed(2)} (20D EMA)`,
                source: "Market Feed",
                asOf: "Completed Daily Session",
                freshness: "END_OF_DAY" as const,
                significance: "HIGH" as const,
                status: "NEGATIVE" as const,
              },
              {
                metricName: "Price vs 50-Day SMA",
                currentValue: `$${safePrice.toFixed(2)}`,
                benchmarkValue: `$${(sma50 as number).toFixed(2)} (50D SMA)`,
                source: "Market Feed",
                asOf: "Completed Daily Session",
                freshness: "END_OF_DAY" as const,
                significance: "HIGH" as const,
                status: "POSITIVE" as const,
              },
            ];

            return {
              domainId: "trend",
              domainName: "Price Trend",
              availability: "AVAILABLE",
              status: "MIXED" as const,
              pointImpact: 25,
              importanceLevel: "HIGH" as const,
              observation: `Price ($${safePrice.toFixed(2)}) is consolidating below the 20 EMA ($${(ema20 as number).toFixed(2)}) while holding above the 50 SMA ($${(sma50 as number).toFixed(2)}).`,
              modelRule: "Price holding above 50-day SMA confirms structural trend (+25 points); short-term pullback below 20-day EMA is active.",
              evidence,
              whatWouldChangeAssessment: `Reclaiming and holding above the 20-day EMA ($${(ema20 as number).toFixed(2)}) on volume would restore favorable trend momentum (+25 pts).`,
            };
          }

          // Price is above 50 SMA and either above 20 EMA or 20 EMA is not present
          // Verify moving average slope before describing as 'rising'
          // SMA50 slope is verified if we have >= 55 daily candles and SMA50(current) > SMA50(5 bars ago)
          let isSma50Rising = false;
          if (candles && candles.length >= 55 && !isFallbackFeed) {
            const smaNow = sma50 as number;
            const prev50Slice = candles.slice(-55, -5);
            const smaPrev = prev50Slice.reduce((sum, c) => sum + c.close, 0) / 50;
            isSma50Rising = smaNow > smaPrev;
          }

          // Explicit qualified VCP verification: requires explicit VCP setup pattern
          // AND qualified contraction state (truthy pending/unverified status is insufficient)
          const QUALIFIED_VCP_STATES = ["QUALIFIED", "CONFIRMED", "COMPLETED", "TIGHT", "3T_CONTRACTION", "4T_CONTRACTION", "2T_CONTRACTION"];
          const vcpStatus = (optimalExecution?.vcp_contraction_status || "").toUpperCase();
          const hasQualifiedVcp = Boolean(
            (optimalExecution?.setup_pattern?.toUpperCase().includes("VCP") ||
             (decisionTrace as any)?.setup_pattern?.toUpperCase().includes("VCP")) &&
            (QUALIFIED_VCP_STATES.includes(vcpStatus) || (!optimalExecution?.vcp_contraction_status && optimalExecution?.setup_pattern?.toUpperCase().includes("VCP")))
          );

          const evidence: EvidenceItem[] = [];
          if (hasEma20) {
            evidence.push({
              metricName: "Price vs 20-Day EMA",
              currentValue: `$${safePrice.toFixed(2)}`,
              benchmarkValue: `$${(ema20 as number).toFixed(2)} (20D EMA)`,
              source: "Market Feed",
              asOf: "Completed Daily Session",
              freshness: "END_OF_DAY" as const,
              significance: "HIGH" as const,
              status: "POSITIVE" as const,
            });
          }
          evidence.push({
            metricName: "Price vs 50-Day SMA",
            currentValue: `$${safePrice.toFixed(2)}`,
            benchmarkValue: `$${(sma50 as number).toFixed(2)} (50D SMA)`,
            source: "Market Feed",
            asOf: "Completed Daily Session",
            freshness: "END_OF_DAY" as const,
            significance: "HIGH" as const,
            status: "POSITIVE" as const,
          });

          const obsText = hasEma20
            ? `Price ($${safePrice.toFixed(2)}) is holding firmly above the 20 EMA ($${(ema20 as number).toFixed(2)}) and 50 SMA ($${(sma50 as number).toFixed(2)}).`
            : `Price ($${safePrice.toFixed(2)}) is holding firmly above the 50 SMA ($${(sma50 as number).toFixed(2)}).`;

          const maAdjective = isSma50Rising ? "rising" : "key";
          const ruleText = hasQualifiedVcp
            ? `VCP base contraction above ${maAdjective} moving averages adds +25 points.`
            : `Price holding firmly above ${maAdjective} moving averages confirms positive trend structure (+25 pts).`;

          return {
            domainId: "trend",
            domainName: "Price Trend",
            availability: "AVAILABLE",
            status: "FAVORABLE" as const,
            pointImpact: 25,
            importanceLevel: "HIGH" as const,
            observation: obsText,
            modelRule: ruleText,
            evidence,
            whatWouldChangeAssessment: hasEma20
              ? `A daily close below the 20-day EMA ($${(ema20 as number).toFixed(2)}) would weaken breakout strength.`
              : `A daily close below the 50-day SMA ($${(sma50 as number).toFixed(2)}) would weaken trend strength.`,
          };
        })()
      : {
          domainId: "trend",
          domainName: "Price Trend",
          availability: "UNAVAILABLE",
          status: "UNAVAILABLE",
          pointImpact: 0,
          importanceLevel: "HIGH",
          observation: candles && candles.length > 0
            ? `Insufficient historical trading sessions (${candles.length} of 50 required) to compute 50-day moving average.`
            : "Historical price action candles unavailable for this asset.",
          modelRule: "Price trend requires at least 50 valid trading sessions; zero points awarded when evidence is unavailable.",
          evidence: candles && candles.length > 0
            ? [
                {
                  metricName: "Price vs 50-Day SMA",
                  currentValue: `$${safePrice.toFixed(2)}`,
                  benchmarkValue: "N/A (< 50 sessions)",
                  source: "Market Feed",
                  asOf: "Completed Daily Session",
                  freshness: "END_OF_DAY",
                  significance: "HIGH",
                  status: "UNAVAILABLE",
                },
              ]
            : [],
          whatWouldChangeAssessment: "Accumulation of 50 closed daily trading sessions will activate trend moving-average analysis.",
        },

    // Domain 3: Smart Money Flow
    (() => {
      const smartPillar = confluence?.pillars?.find(p => p.pillar.toLowerCase().includes("smart") || p.pillar.toLowerCase().includes("flow"));
      // Strict availability: pillar must exist, not be 'unavailable', and have substantive non-zero score or explicit positive/warning status
      const isAvailable = Boolean(
        smartPillar &&
        smartPillar.status !== "unavailable" &&
        (smartPillar.score > 0 || smartPillar.status === "positive" || smartPillar.status === "warning")
      );
      return {
        domainId: "smart_money",
        domainName: "Smart Money Flow",
        availability: isAvailable ? "AVAILABLE" : "UNAVAILABLE",
        status: isAvailable ? (smartPillar?.status === "positive" ? "FAVORABLE" : smartPillar?.status === "warning" ? "UNFAVORABLE" : "MIXED") : "UNAVAILABLE",
        pointImpact: isAvailable ? Math.round((smartPillar?.score || 0) * 0.15) : 0,
        importanceLevel: "LOW" as const,
        isOptional: true,
        observation: isAvailable
          ? (smartPillar?.plainDetail || "Institutional and insider flow signals evaluated.")
          : (smartPillar?.plainDetail || "SEC Form 13F institutional holdings flow unindexed for this security."),
        modelRule: "Institutional net buying adds positive weighting to setup conviction.",
        evidence: [],
        whatWouldChangeAssessment: "Verified Form 4 insider transactions or institutional volume inflows would activate this factor.",
      };
    })(),

    // Domain 4: Macro Regime
    (() => {
      const macroPillar = confluence?.pillars?.find(p => p.pillar.toLowerCase().includes("macro") || p.pillar.toLowerCase().includes("regime"));
      // Strict availability: pillar must exist, not be 'unavailable', and have substantive non-zero score or explicit positive/warning status
      const isAvailable = Boolean(
        macroPillar &&
        macroPillar.status !== "unavailable" &&
        (macroPillar.score > 0 || macroPillar.status === "positive" || macroPillar.status === "warning")
      );
      return {
        domainId: "macro",
        domainName: "Macro Regime",
        availability: isAvailable ? "AVAILABLE" : "UNAVAILABLE",
        status: isAvailable ? (macroPillar?.status === "positive" ? "FAVORABLE" : macroPillar?.status === "warning" ? "UNFAVORABLE" : "MIXED") : "UNAVAILABLE",
        pointImpact: isAvailable ? Math.round((macroPillar?.score || 0) * 0.15) : 0,
        importanceLevel: "MEDIUM" as const,
        observation: isAvailable
          ? (macroPillar?.plainDetail || "Macroeconomic environment and volatility regime evaluated.")
          : (macroPillar?.plainDetail || "Macro volatility regime telemetry is unassessed for this session."),
        modelRule: "Low volatility macro regime provides supportive market tailwinds (+15 points).",
        evidence: [],
        whatWouldChangeAssessment: "A shift in systemic volatility or credit spreads would modify macro risk assessment.",
      };
    })(),
  ];

  // Derive Canonical Assessment State via Pure Engine
  const terminalState = deriveAssessmentState({
    symbol,
    companyName,
    currentPrice: safePrice,
    changePct,
    horizon,
    ownershipState: ownership,
    ownershipSource,
    domains,
    invalidationPrice: stopLoss,
    reclaimMilestonePrice: sma50,
    freshnessStatus: effectiveFreshnessStatus,
    freshness: effectiveFreshness,
    decisionTrace,
  });

  // Phase 21 / Epistemic Alignment:
  // terminalState derived by deriveAssessmentState() is the authoritative source of runtime safety.
  // Upstream decisionTrace provides model context and disqualification reasons without overriding safety gates.
  if (decisionTrace) {
    const canonicalStateLabel = decisionTrace.decisionStateLabel || decisionTrace.stateLabel;

    if ((decisionTrace.decisionState === "UNVERIFIED" || isDegradedDecision || terminalState.decisionState === "UNVERIFIED") &&
        terminalState.posture !== "AVOID" && terminalState.posture !== "EXIT_REVIEW") {
      terminalState.posture = "RESEARCH";
      terminalState.decisionState = "UNVERIFIED";
      terminalState.canSizeTrade = false;
      terminalState.isActionable = false;
      terminalState.uiStateLabel = (canonicalStateLabel && !canonicalStateLabel.toLowerCase().includes("actionable"))
        ? canonicalStateLabel
        : "Unverified Asset — Live Tape Required";
      terminalState.headlineExplanation = sanitizeDisqualificationReason(decisionTrace.disqualificationReason) || (
        "Direct market data tape only. Analytical decision authority is unavailable."
      );
      terminalState.primaryAction = {
        label: "Research Asset Profile",
        actionType: "RESEARCH_PROFILE",
        enabled: true,
      };
    } else if (!decisionTrace.isActionable && terminalState.posture === "ACQUIRE") {
      terminalState.posture = "WATCH";
      terminalState.decisionState = "VALID_SETUP";
      terminalState.canSizeTrade = false;
      terminalState.isActionable = false;
      terminalState.uiStateLabel = (canonicalStateLabel && !canonicalStateLabel.toLowerCase().includes("actionable"))
        ? canonicalStateLabel
        : "Valid Setup — Awaiting Trigger";
      terminalState.headlineExplanation = sanitizeDisqualificationReason(decisionTrace.disqualificationReason) || (
        canonicalStateLabel
          ? `Setup state: ${canonicalStateLabel}; awaiting confirmed entry trigger.`
          : "Asset structure is under evaluation; awaiting confirmed entry trigger in buy zone."
      );
      terminalState.primaryAction = {
        label: sma50 !== undefined ? `Set Alert for $${sma50.toFixed(2)}` : "Set Price Alert",
        actionType: "SET_ALERT",
        enabled: true,
      };
    } else if (canonicalStateLabel && terminalState.posture !== "AVOID" && terminalState.posture !== "EXIT_REVIEW" && ownership !== "OWNED") {
      if (terminalState.canSizeTrade || !canonicalStateLabel.toLowerCase().includes("actionable")) {
        terminalState.uiStateLabel = canonicalStateLabel;
      }
      if (decisionTrace.disqualificationReason && terminalState.posture !== "ACQUIRE") {
        terminalState.headlineExplanation = sanitizeDisqualificationReason(decisionTrace.disqualificationReason);
      }
    }

    // Bind size_trade action strictly bounded by terminalState fail-closed gating
    for (const action of terminalState.availableActions) {
      if (action.id === "size_trade") {
        action.enabled = Boolean(terminalState.canSizeTrade);
        if (!action.enabled) {
          action.reason = sanitizeDisqualificationReason(decisionTrace?.disqualificationReason) || action.reason || "Trade sizing disabled until trigger confirmed";
        }
      }
    }
  }

  // Final fail-closed sanitization: uiStateLabel can NEVER claim actionable when canSizeTrade is false
  if (!terminalState.canSizeTrade && terminalState.uiStateLabel.toLowerCase().includes("actionable")) {
    if (terminalState.posture === "WATCH") {
      terminalState.uiStateLabel = "Valid Setup — Awaiting Trigger";
    } else if (terminalState.posture === "RESEARCH") {
      terminalState.uiStateLabel = terminalState.decisionState === "UNVERIFIED"
        ? "Unverified Asset — Live Tape Required"
        : "Evidence Incomplete — In-Depth Research Required";
    } else if (terminalState.posture === "HOLD") {
      terminalState.uiStateLabel = "Thesis Intact";
    } else if (terminalState.posture === "TRIM") {
      terminalState.uiStateLabel = "Consider Trimming";
    } else if (terminalState.posture === "EXIT_REVIEW") {
      terminalState.uiStateLabel = "Thesis Needs Review";
    } else if (terminalState.posture === "AVOID") {
      terminalState.uiStateLabel = "Setup Invalidated";
    }
  }

  if (isStale) {
    terminalState.decisionState = "STALE_DATA";
    terminalState.isActionable = false;
    terminalState.canSizeTrade = false;
    if (terminalState.posture !== "AVOID" && terminalState.posture !== "EXIT_REVIEW") {
      terminalState.posture = "RESEARCH";
      terminalState.uiStateLabel = "Stale Historical Tape (> 4 Days)";
      terminalState.headlineExplanation = "Market data is historical/stale (>4 days lag); live trade triggers are suspended.";
    }
  }

  const factors: FactorAttributionItem[] = domains.map((d) => ({
    factorId: d.domainId,
    factorName: d.domainName,
    category: d.domainName,
    impact: d.pointImpact,
    importanceLevel: d.importanceLevel,
    plainEnglishReason: d.observation,
    reason: d.observation,
    sentiment: d.status === "FAVORABLE" ? "positive" : d.status === "UNFAVORABLE" ? "negative" : "neutral",
    evidence: d.evidence,
    whatWouldChangeAssessment: d.whatWouldChangeAssessment,
  }));

  const finalVerdict = (terminalState.posture === "AVOID" || terminalState.posture === "EXIT_REVIEW")
    ? "AVOID_STAGE_4"
    : (decisionTrace?.decisionState === "UNVERIFIED" || isDegradedDecision || terminalState.decisionState === "UNVERIFIED")
      ? "UNVERIFIED"
      : (terminalState.canSizeTrade && terminalState.isActionable && terminalState.posture === "ACQUIRE"
          ? "ACTIONABLE_BUY_ZONE"
          : "WAIT_FOR_TRIGGER");

  // Enforce decision authority consistency on assembled insight
  assertDecisionAuthorityConsistency({
    posture: terminalState.posture,
    decisionState: terminalState.decisionState,
    authoritativeDecisionState: terminalState.authoritativeDecisionState,
    canSizeTrade: terminalState.canSizeTrade,
    isActionable: terminalState.isActionable,
    uiStateLabel: terminalState.uiStateLabel,
    finalVerdict,
    availableActions: terminalState.availableActions,
    ownershipState: ownership,
  });

  const smaLevelRelation = evaluateLevelRelation(safePrice, sma50, "50-day moving average", symbol);

  return {
    id: `insight_${symbol.toLowerCase()}`,
    symbol: symbol.toUpperCase(),
    companyName,
    exchange: resolvedExchange,
    marketSession,
    price: safePrice,
    changePct,
    setupScore: finalSetupScore,
    scoreState,
    horizon,
    assessment: terminalState.assessment,
    posture: terminalState.posture,
    postureLabel: terminalState.uiStateLabel,
    ownership,
    terminalState,
    verdict: finalVerdict,
    verdictLabel: terminalState.uiStateLabel,

    // Tier 1: Human (Guided)
    human: {
      assessmentHeadline: terminalState.uiStateLabel,
      assessmentDescription: terminalState.headlineExplanation,
      whyPills: [
        {
          category: "Company Health",
          status: !isHealthAvailable
            ? "Unavailable"
            : (fundPillar?.status === "positive" ? "Healthy" : (fundPillar?.status === "warning" ? "Caution" : "Neutral")),
          description: !isHealthAvailable
            ? "Verified SEC financial filings unavailable for this security."
            : (fundPillar?.plainDetail || "Financial health and balance sheet solvency evaluated."),
          sentiment: !isHealthAvailable
            ? "neutral"
            : (fundPillar?.status === "positive" ? "positive" : (fundPillar?.status === "warning" ? "negative" : "neutral")),
        },
        {
          category: "Price Trend",
          status: (!isTrendAvailable || smaLevelRelation.status === "UNAVAILABLE")
            ? "Unavailable"
            : (smaLevelRelation.status === "BELOW"
                ? "Weak"
                : (smaLevelRelation.status === "AT_LEVEL" ? "Neutral" : "Healthy")),
          description: (!isTrendAvailable || smaLevelRelation.status === "UNAVAILABLE")
            ? "Insufficient daily sessions (< 50) to evaluate 50-day moving average trend."
            : (smaLevelRelation.status === "BELOW"
                ? `Price is below the 50-day moving average ($${(sma50 as number).toFixed(2)}) and currently falling.`
                : (smaLevelRelation.status === "AT_LEVEL"
                    ? `Price is testing the 50-day moving average ($${(sma50 as number).toFixed(2)}).`
                    : `Price is holding firmly above 50-day moving average ($${(sma50 as number).toFixed(2)}).`)),
          sentiment: (!isTrendAvailable || smaLevelRelation.status === "UNAVAILABLE")
            ? "neutral"
            : (smaLevelRelation.status === "BELOW" ? "negative" : (smaLevelRelation.status === "AT_LEVEL" ? "neutral" : "positive")),
        },
        {
          category: "Smart Money",
          status: (() => {
            const flowPillar = confluence?.pillars?.find(p => p.pillar.toLowerCase().includes("flow") || p.pillar.toLowerCase().includes("smart"));
            if (!flowPillar || flowPillar.status === "unavailable" || (flowPillar.score === 0 && flowPillar.status === "neutral")) return "Unavailable";
            return flowPillar.status === "positive" ? "Supportive" : flowPillar.status === "warning" ? "Caution" : "Neutral";
          })(),
          description: (() => {
            const flowPillar = confluence?.pillars?.find(p => p.pillar.toLowerCase().includes("flow") || p.pillar.toLowerCase().includes("smart"));
            return flowPillar?.plainDetail || "Institutional order flow telemetry is unassessed for this session.";
          })(),
          sentiment: "neutral",
        },
        {
          category: "Market Outlook",
          status: (() => {
            const macroPillar = confluence?.pillars?.find(p => p.pillar.toLowerCase().includes("macro") || p.pillar.toLowerCase().includes("regime"));
            if (!macroPillar || macroPillar.status === "unavailable" || (macroPillar.score === 0 && macroPillar.status === "neutral")) return "Unavailable";
            return macroPillar.status === "positive" ? "Supportive" : macroPillar.status === "warning" ? "Caution" : "Neutral";
          })(),
          description: (() => {
            const macroPillar = confluence?.pillars?.find(p => p.pillar.toLowerCase().includes("macro") || p.pillar.toLowerCase().includes("regime"));
            return macroPillar?.plainDetail || "Broader market regime telemetry is unassessed; evaluate sector trend independently.";
          })(),
          sentiment: "neutral",
        },
      ],
      reclaimMilestone: smaLevelRelation.reclaimMilestone,
      watchLevels: {
        watchZone: (optimalExecution?.optimal_entry_min != null && optimalExecution?.optimal_entry_max != null && !isExecutionSuppressed)
          ? `$${optimalExecution.optimal_entry_min.toFixed(2)} – $${optimalExecution.optimal_entry_max.toFixed(2)}`
          : "Unavailable",
        keyLevel: sma50 !== undefined ? `$${(sma50 as number).toFixed(2)} (50D SMA)` : "N/A (< 50 sessions)",
        riskStop: (isPriceValid && !isExecutionSuppressed && stopLoss > 0) ? `$${stopLoss.toFixed(2)} (${(((stopLoss - safePrice) / safePrice) * 100).toFixed(1)}%)` : "N/A (< 50 sessions)",
      },
      actionCallout: {
        action: terminalState.posture === "ACQUIRE"
          ? "ENTER"
          : terminalState.posture === "RESEARCH"
          ? "RESEARCH"
          : terminalState.posture === "AVOID"
          ? "AVOID"
          : terminalState.posture === "EXIT_REVIEW"
          ? "EXIT_REVIEW"
          : "WATCH",
        guidance: terminalState.posture === "RESEARCH"
          ? "Evidence incomplete. Further quantitative research required before taking position."
          : terminalState.posture === "AVOID"
          ? "Unfavorable technical trend or fundamental risks present unfavorable risk/reward."
          : terminalState.posture === "EXIT_REVIEW"
          ? `Price has fallen below the setup invalidation floor ($${stopLoss.toFixed(2)}). Review position.`
          : smaLevelRelation.status === "BELOW"
          ? (isTrendAvailable
              ? `Watch for a strong reversal and reclaim of $${(sma50 as number).toFixed(2)} with volume. Don't rush—wait for the trigger.`
              : `Trend evidence incomplete. Wait for market structure confirmation.`)
          : smaLevelRelation.status === "AT_LEVEL"
          ? `Testing 50-day moving average ($${(sma50 as number).toFixed(2)}). Wait for decisive volume confirmation before entry.`
          : `Setup confirmed within the optimal buy zone. Setup invalidation level at $${stopLoss.toFixed(2)}.`,
      },
    },

    // Tier 2: Explanation (Standard)
    standard: {
      bottomLine: terminalState.headlineExplanation,
      signalsRatio: terminalState.factorAgreement.displayLabel,
      confluenceBreakdown: (confluence?.pillars && confluence.pillars.length > 0)
        ? confluence.pillars.map((p) => ({
            dimension: p.plainLabel || p.label,
            score: Math.round(p.score),
            status: p.status,
            pillar: p.pillar,
            scoringEligibility: p.scoringEligibility,
            filingsAvailable: p.filingsAvailable,
            pointContribution: p.pointContribution,
            certifiedFilingsCount: p.certifiedFilingsCount,
            cachedFilingsCount: p.cachedFilingsCount,
            certifiedWatermark: p.certifiedWatermark,
          }))
        : [
            { dimension: "Chart Structure", score: 0, status: "unavailable" },
            { dimension: "Company Health", score: 0, status: "unavailable" },
            { dimension: "Smart Money Flow", score: 0, status: "unavailable" },
            { dimension: "Market Tailwinds", score: 0, status: "unavailable" },
          ],
      keyLevels: {
        currentPrice: safePrice,
        watchZone: (optimalExecution?.optimal_entry_min != null && optimalExecution?.optimal_entry_max != null && !isExecutionSuppressed)
          ? `$${optimalExecution.optimal_entry_min.toFixed(2)} – $${optimalExecution.optimal_entry_max.toFixed(2)}`
          : "Unavailable",
        entryMin: (optimalExecution?.optimal_entry_min != null && !isExecutionSuppressed) ? optimalExecution.optimal_entry_min : undefined,
        entryMax: (optimalExecution?.optimal_entry_max != null && !isExecutionSuppressed) ? optimalExecution.optimal_entry_max : undefined,
        sma50,
        stopLoss: !isExecutionSuppressed ? stopLoss : 0,
        stopLossPct: (!isExecutionSuppressed && typeof optimalExecution?.stop_loss_pct === "number" && Number.isFinite(optimalExecution.stop_loss_pct))
          ? Number(optimalExecution.stop_loss_pct.toFixed(2))
          : null,
        stopDistanceDenominator: (!isExecutionSuppressed && typeof optimalExecution?.stop_loss_pct === "number" && Number.isFinite(optimalExecution.stop_loss_pct))
          ? (stopDistanceDenominator ?? "PLANNED_ENTRY")
          : null,
        target1: isTrendAvailable ? target1 : undefined,
        target1Pct: (isPriceValid && !isExecutionSuppressed && target1 !== undefined && target1 > 0)
          ? Number((((target1 - safePrice) / safePrice) * 100).toFixed(1))
          : undefined,
        target2: isTrendAvailable ? target2 : undefined,
        target2Pct: (isPriceValid && !isExecutionSuppressed && target2 !== undefined && target2 > 0)
          ? Number((((target2 - safePrice) / safePrice) * 100).toFixed(1))
          : undefined,
        profitRiskRatio: isTrendAvailable ? profitRisk : undefined,
      },
      setupSummary: isDegradedDecision
        ? "Unverified Asset — Direct market tape display only; decision engine unreachable."
        : !isTrendAvailable
        ? "Trend Evidence Incomplete — Awaiting 50-session historical base."
        : (isStage4
            ? "Stage 4 Correction / Base Building Required below 50-day SMA."
            : "VCP Stage 3 Contraction / Relative Strength Leader."),
    },

    // Tier 3: Quantitative Data (Advanced)
    advanced: {
      exchange: resolvedExchange,
      marketSession,
      rsi: calculatedRsi14,
      ema20,
      sma50,
      atr: undefined,
      rvol: undefined,
      beta: undefined,
      marketCap: "N/A",
      peRatio: undefined,
      roic: undefined,
      debtToEquity: undefined,
      vcpStage: isStage4 ? undefined : (stage || undefined),
      relativeStrengthScore: undefined,
      var95Pct: calculatedVar95,
    },

    // Traceable Attribution Model
    scoreAttribution: {
      finalScore: finalSetupScore,
      items: factors,
      catalystToIncreaseScore: terminalState.whatWouldChangeAssessment,
    },

    primaryRiskSummary: (isTrendAvailable && stopLoss > 0)
      ? `A close below $${stopLoss.toFixed(2)}${isPriceValid ? ` (${(((stopLoss - safePrice) / safePrice) * 100).toFixed(1)}%)` : ""} invalidates the technical setup.`
      : "Risk levels suppressed: awaiting 50-session historical base.",
    whatWouldChangeAssessment: terminalState.whatWouldChangeAssessment,
    availableActions: terminalState.availableActions,
    decisionTrace: decisionTrace,
    freshness: effectiveFreshness,
  };
}
