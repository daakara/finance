"use client";

import React, { useState, useEffect, useMemo, Suspense } from 'react';
import Link from 'next/link';
import { useSearchParams } from 'next/navigation';
import TerminalShell from '../../components/terminal/TerminalShell';
import PageIntro from '../../components/PageIntro';
import { getAssetDestinationHref } from '../../lib/canonicalRoutes';
import {
  fetchScreenerGems,
  fetchRadarSnapshot,
  fetchAssetAnalytics,
  fetchVCPExplain,
  VCPExplainResponse,
  CanonicalRadarCategory,
  RadarCapabilities,
  RadarCapabilityStatus,
  CandidatePopulationModel,
  DEFAULT_RADAR_CAPABILITIES,
  normalizeRadarCapabilities,
  getPublicationIntegrityLabel,
  formatPriceObservationDate,
  isTransientScreenerError,
  RadarSnapshotSummary,
} from '../../lib/api';
import { trackRadarAssetClick } from '../../lib/matomo';
import { MASTER_ASSET_CATALOG } from '../../lib/masterCatalog';
import { usePortfolioContext, OwnershipFilter } from '../../hooks/usePortfolioContext';
import { RadarPortfolioBadge } from '../../components/radar/RadarPortfolioBadge';
import { ExecutionStatus } from '../../types/decisionContract';
import SynthesisMobileDock from '../../components/synthesis/SynthesisMobileDock';
import { isCanonicalSecurityIdentifier, resolveCanonicalSecurity } from '../../lib/assetRegistry';
import {
  formatRadarExecutionStatus,
  resolveRadarScorePresentation,
  resolveRadarCandidateRationale,
  resolveRadarEmptyStateCopy,
  RadarScoreTier,
  RadarScorePresentation,
} from '../../lib/radarPresentation';
import {
  RadarAsset,
  compareRadarAssets,
  mapRadarCandidate,
  parseCanonicalExecutionStatus,
} from '../../lib/radarRanking';

type CategoryFilter = 'ALL' | CanonicalRadarCategory;

interface RadarContentProps {
  onActiveAssetChange?: (asset: string | null) => void;
  onHeroAssetChange?: (hero: { ticker: string; decisionContextId?: string } | null) => void;
}

function RadarContent({ onActiveAssetChange, onHeroAssetChange }: RadarContentProps = {}) {
  const searchParams = useSearchParams();
  const initialQ = searchParams?.get('q') || searchParams?.get('symbol') || searchParams?.get('ticker') || '';
  const [activeFilter, setActiveFilter] = useState<CategoryFilter>('ALL');
  const [ownershipFilter, setOwnershipFilter] = useState<OwnershipFilter>('ALL');
  const [searchQuery, setSearchQuery] = useState(initialQ);
  const [sortBy, setSortBy] = useState<'SCORE' | 'RVOL' | 'PRICE'>('SCORE');
  const [allAssets, setAllAssets] = useState<RadarAsset[]>([]);
  const [selectedAssetTicker, setSelectedAssetTicker] = useState<string | null>(() => {
    const sym = searchParams?.get('symbol') || searchParams?.get('ticker');
    return resolveCanonicalSecurity(sym);
  });
  const [capabilities, setCapabilities] = useState<RadarCapabilities>(DEFAULT_RADAR_CAPABILITIES);
  const [population, setPopulation] = useState<CandidatePopulationModel | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [fetchError, setFetchError] = useState<string | null>(null);
  const [hasPartialResults, setHasPartialResults] = useState(false);
  const [isOnDemandLoading, setIsOnDemandLoading] = useState(false);
  const [onDemandError, setOnDemandError] = useState<string | null>(null);
  const [vcpExplanation, setVcpExplanation] = useState<VCPExplainResponse | null | 'LOADING' | 'UNAVAILABLE'>(null);
  const [refreshNonce, setRefreshNonce] = useState(0);
  const [initialSnapshot, setInitialSnapshot] = useState<RadarSnapshotSummary | null>(null);
  const [retainedVerifiedSnapshot, setRetainedVerifiedSnapshot] = useState<{
    snapshotId: string;
    dataAsOf: string;
    timestamp: string;
    assets: RadarAsset[];
    population: CandidatePopulationModel | null;
    capabilities: RadarCapabilities;
  } | null>(null);
  const [autoRetryNotice, setAutoRetryNotice] = useState<string | null>(null);
  const [snapshotAsOfDate, setSnapshotAsOfDate] = useState<string | null>(null);
  const abortControllerRef = React.useRef<AbortController | null>(null);
  const retainedVerifiedSnapshotRef = React.useRef<{
    snapshotId: string;
    dataAsOf: string;
    timestamp: string;
    assets: RadarAsset[];
    population: CandidatePopulationModel | null;
    capabilities: RadarCapabilities;
  } | null>(null);
  const latestRequestIdRef = React.useRef(0);
  const onDemandAssetsRef = React.useRef<Map<string, RadarAsset>>(new Map());
  const urlQueryParam = (searchParams?.get('q') || searchParams?.get('symbol') || searchParams?.get('ticker') || '').trim().toUpperCase();
  const urlSymbolParam = (searchParams?.get('symbol') || searchParams?.get('ticker') || '').trim().toUpperCase();
  const prevUrlParamsRef = React.useRef<{ q: string; sym: string }>({
    q: urlQueryParam,
    sym: urlSymbolParam,
  });

  useEffect(() => {
    if (typeof window !== 'undefined') {
      (window as any).__arxTriggerRadarScan = () => setRefreshNonce((n) => n + 1);
    }
    return () => {
      if (typeof window !== 'undefined') {
        delete (window as any).__arxTriggerRadarScan;
      }
    };
  }, []);

  const {
    isVerified: isPortfolioVerified,
    isDegraded: isPortfolioDegraded,
    getOwnershipState,
    getHolding,
  } = usePortfolioContext();

  // Synchronize searchQuery when URL search params change while component remains mounted (clears when query is removed)
  const handleOwnershipFilterSelect = (filter: OwnershipFilter, buttonId: string) => {
    setOwnershipFilter(filter);
    if (typeof document !== 'undefined') {
      const btn = document.getElementById(buttonId);
      if (btn && typeof btn.scrollIntoView === 'function') {
        btn.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: 'smooth' });
      }
    }
  };

  const handleCategoryFilterSelect = (filter: CategoryFilter, buttonId: string) => {
    setActiveFilter(filter);
    if (typeof document !== 'undefined') {
      const btn = document.getElementById(buttonId);
      if (btn && typeof btn.scrollIntoView === 'function') {
        btn.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: 'smooth' });
      }
    }
  };

  // Synchronize URL query/symbol params without wiping user-typed search or on-demand assets when allAssets updates.
  useEffect(() => {
    const prev = prevUrlParamsRef.current;
    const urlChanged = prev.q !== urlQueryParam || prev.sym !== urlSymbolParam;
    prevUrlParamsRef.current = { q: urlQueryParam, sym: urlSymbolParam };

    if (urlQueryParam) {
      setSearchQuery((curr) => (curr.trim().toUpperCase() !== urlQueryParam ? urlQueryParam : curr));
    } else if (urlChanged) {
      setSearchQuery('');
      setSelectedAssetTicker(null);
    }
  }, [urlQueryParam, urlSymbolParam]);

  useEffect(() => {
    const rawTarget = urlSymbolParam || urlQueryParam;
    if (!rawTarget) return;
    const resolved = resolveCanonicalSecurity(rawTarget, allAssets);
    if (resolved) {
      setSelectedAssetTicker(resolved);
    }
  }, [urlQueryParam, urlSymbolParam, allAssets]);

  useEffect(() => {
    let isMounted = true;
    const reqId = ++latestRequestIdRef.current;
    setIsLoading(true);
    setAutoRetryNotice(null);

    // Cancel any previous in-flight requests
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
    const abortController = new AbortController();
    abortControllerRef.current = abortController;

    // Requirement 3: Prefer a fast, authoritative published-snapshot read for initial display (<300ms)
    fetchRadarSnapshot({ signal: abortController.signal, timeoutMs: 4000 })
      .then((snap) => {
        if (!isMounted || reqId !== latestRequestIdRef.current || !snap) return;
        setInitialSnapshot(snap);
        setCapabilities((prev) => {
          if (prev.VCP.status === "AVAILABLE" && prev.VCP.matchedCount !== null && prev.VCP.publicationIntegrity === "VERIFIED") return prev;
          const raw = snap.raw;
          const normalized = normalizeRadarCapabilities({
            VCP: {
              status: snap.status,
              universeScreening: snap.status,
              singleAssetAnalysis: "AVAILABLE",
              matchedCount: snap.matchedCount,
              populationDenominator: snap.populationDenominator,
              universeBuildId: snap.universeBuildId || null,
              universeId: snap.universeId || null,
              publicationDigest: snap.publicationDigest ?? null,
              dataAsOf: snap.dataAsOf || undefined,
              generatedAt: snap.generatedAt || undefined,
              snapshotId: snap.snapshotId || undefined,
              coverageStatus: snap.coverageStatus,
              freshnessStatus: snap.freshnessStatus,
              reason: snap.reason ?? null,
              recoveryCondition: snap.recoveryCondition ?? null,
              lifecycleState: snap.lifecycleState,
              isRollback: snap.isRollback,
              rollbackReason: snap.rollbackReason ?? null,
              rationale: snap.detail ?? undefined,
              publicationIntegrity: snap.publicationIntegrity ?? (raw?.publicationIntegrity || raw?.publication_integrity),
              publicationIntegrityVerified:
                snap.publicationIntegrityVerified ?? (raw?.publicationIntegrityVerified === true || raw?.publication_integrity_verified === true),
            },
          });
          return {
            ...prev,
            VCP: normalized.VCP,
          };
        });
      })
      .catch(() => {
        // Non-blocking: full screener candidate evaluation proceeds in parallel
      });

    const MAX_AUTO_RETRIES = 2;

    async function loadCandidates(attempt: number = 0): Promise<void> {
      try {
        const res = await fetchScreenerGems("all", undefined, { signal: abortController.signal });
        if (!isMounted || reqId !== latestRequestIdRef.current) return;

        const isScanFailure =
          res.status === "ERROR" ||
          res.status === "TIMEOUT" ||
          res.status === "UNPUBLISHED_UNIVERSE_AUTHORITY" ||
          res.datasetState === "UNAVAILABLE" ||
          res.datasetState === "SCAN_FAILED" ||
          res.datasetState === "UNIVERSE_UNAVAILABLE" ||
          res.datasetState === "UNIVERSE_MEMBERSHIP_EMPTY" ||
          res.scanState === "FAILED" ||
          (Boolean(res.error) && res.status !== "PARTIAL");

        if (isScanFailure) {
          // Bounded automatic retry for transient failures with exponential backoff
          if (attempt < MAX_AUTO_RETRIES && isTransientScreenerError(res.error, res.status) && !abortController.signal.aborted) {
            const delayMs = attempt === 0 ? 1000 : 2500;
            setAutoRetryNotice(`Screener connection timeout. Retrying (${attempt + 1}/${MAX_AUTO_RETRIES})...`);
            await new Promise((r) => setTimeout(r, delayMs));
            if (!isMounted || reqId !== latestRequestIdRef.current || abortController.signal.aborted) return;
            return loadCandidates(attempt + 1);
          }

          setAutoRetryNotice(null);
          setFetchError(res.error || "Unable to reach the Radar screening service");
          // Requirement 7: Keep last verified snapshot only when explicitly labeled with freshness and authority
          if (retainedVerifiedSnapshotRef.current && retainedVerifiedSnapshotRef.current.assets.length > 0) {
            setAllAssets(retainedVerifiedSnapshotRef.current.assets);
            setPopulation(retainedVerifiedSnapshotRef.current.population);
            setCapabilities(retainedVerifiedSnapshotRef.current.capabilities);
          } else {
            setCapabilities(DEFAULT_RADAR_CAPABILITIES);
            setPopulation(null);
            setAllAssets([]);
          }
          setIsLoading(false);
          return;
        }

        setAutoRetryNotice(null);
        setFetchError(null);
        setHasPartialResults(res.status === "PARTIAL");
        const normCaps = normalizeRadarCapabilities(res.capabilities);
        setCapabilities(normCaps);
        setPopulation(res.population || null);
        setSnapshotAsOfDate((res as any).snapshotAsOfDate || res.marketDataAsOf || normCaps.VCP?.dataAsOf || null);

        const mapped: RadarAsset[] = (res.results || []).map((gem: any) => mapRadarCandidate(gem));
        const onDemandExtras = Array.from(onDemandAssetsRef.current.values()).filter(
          (extra) => !mapped.some((m) => m.ticker === extra.ticker)
        );
        const mergedAssets = [...onDemandExtras, ...mapped];

        setAllAssets(mergedAssets);
        setSelectedAssetTicker((prev) => {
          if (!prev) return null;
          return mergedAssets.some((a) => a.ticker === prev) ? prev : null;
        });

        // Retain verified snapshot for resilient recovery
        if (res.status === "SUCCESS" && mapped.length > 0) {
          const verifiedRecord = {
            snapshotId: normCaps.VCP?.snapshotId || res.activeUniverseBuildId || "verified-prod",
            dataAsOf: normCaps.VCP?.dataAsOf || res.marketDataAsOf || "latest",
            timestamp: new Date().toISOString(),
            assets: mapped,
            population: res.population || null,
            capabilities: normCaps,
          };
          setRetainedVerifiedSnapshot(verifiedRecord);
          retainedVerifiedSnapshotRef.current = verifiedRecord;
        }
        setIsLoading(false);
      } catch (err: any) {
        if (!isMounted || reqId !== latestRequestIdRef.current) return;
        if (abortController.signal.aborted) return;

        if (attempt < MAX_AUTO_RETRIES && isTransientScreenerError(err) && !abortController.signal.aborted) {
          const delayMs = attempt === 0 ? 1000 : 2500;
          setAutoRetryNotice(`Screener connection timeout. Retrying (${attempt + 1}/${MAX_AUTO_RETRIES})...`);
          await new Promise((r) => setTimeout(r, delayMs));
          if (!isMounted || reqId !== latestRequestIdRef.current || abortController.signal.aborted) return;
          return loadCandidates(attempt + 1);
        }

        setAutoRetryNotice(null);
        setFetchError(err instanceof Error ? err.message : "Failed to load screener candidates");
        if (retainedVerifiedSnapshotRef.current && retainedVerifiedSnapshotRef.current.assets.length > 0) {
          setAllAssets(retainedVerifiedSnapshotRef.current.assets);
          setPopulation(retainedVerifiedSnapshotRef.current.population);
          setCapabilities(retainedVerifiedSnapshotRef.current.capabilities);
        } else {
          setCapabilities(DEFAULT_RADAR_CAPABILITIES);
          setPopulation(null);
          setAllAssets([]);
          setSelectedAssetTicker(null);
        }
        setIsLoading(false);
      }
    }

    loadCandidates(0);

    return () => {
      isMounted = false;
      abortController.abort();
    };
  }, [refreshNonce]);

  // Category Counts & Invariant Enforcement
  // Zero Semantics Invariant: Numerical count (including 0) is permitted ONLY when
  // capability is AVAILABLE. For PIPELINE_PENDING or NOT_IMPLEMENTED, return null.
  // Missing API connectivity is not represented as zero qualifying candidates.
  const categoryMeta = useMemo(() => {
    const isAvailable = (cat: CanonicalRadarCategory) =>
      !fetchError && capabilities[cat]?.universeScreening === 'AVAILABLE';

    return {
      ALL: {
        count: fetchError ? null : allAssets.length,
        badge: fetchError ? '—' : `${allAssets.length}`,
        status: (fetchError ? 'ERROR' : 'AVAILABLE') as RadarCapabilityStatus,
      },
      VALUE_GARP: {
        count: isAvailable('VALUE_GARP')
          ? (typeof capabilities.VALUE_GARP?.matchedCount === 'number'
              ? capabilities.VALUE_GARP.matchedCount
              : allAssets.filter((a) => a.categories.includes('VALUE_GARP')).length)
          : null,
        badge: fetchError
          ? '—'
          : capabilities.VALUE_GARP?.status === 'ERROR'
          ? 'Error'
          : isAvailable('VALUE_GARP')
          ? `${typeof capabilities.VALUE_GARP?.matchedCount === 'number'
              ? capabilities.VALUE_GARP.matchedCount
              : allAssets.filter((a) => a.categories.includes('VALUE_GARP')).length}`
          : 'Pending',
        status: (fetchError ? 'ERROR' : (capabilities.VALUE_GARP?.status || 'AVAILABLE')) as RadarCapabilityStatus,
      },
      VCP: {
        count: isAvailable('VCP')
          ? (typeof capabilities.VCP?.matchedCount === 'number' ? capabilities.VCP.matchedCount : allAssets.filter((a) => a.categories.includes('VCP')).length)
          : null,
        badge: fetchError
          ? '—'
          : capabilities.VCP?.status === 'ERROR'
          ? 'Error'
          : isAvailable('VCP')
          ? `${typeof capabilities.VCP?.matchedCount === 'number' ? capabilities.VCP.matchedCount : allAssets.filter((a) => a.categories.includes('VCP')).length}`
          : 'Universe Scanner Pending',
        status: (fetchError ? 'ERROR' : (capabilities.VCP?.status || 'PIPELINE_PENDING')) as RadarCapabilityStatus,
      },
      SMART_MONEY: {
        count: isAvailable('SMART_MONEY') ? allAssets.filter((a) => a.categories.includes('SMART_MONEY')).length : null,
        badge: fetchError
          ? '—'
          : capabilities.SMART_MONEY?.status === 'ERROR'
          ? 'Error'
          : isAvailable('SMART_MONEY')
          ? `${allAssets.filter((a) => a.categories.includes('SMART_MONEY')).length}`
          : 'Universe Scanner Pending',
        status: (fetchError ? 'ERROR' : (capabilities.SMART_MONEY?.status || 'PIPELINE_PENDING')) as RadarCapabilityStatus,
      },
    };
  }, [allAssets, capabilities, fetchError]);

  // Candidate Population Model: Helper to determine if an asset is eligible for active opportunity metrics
  const isCandidateEligibleOpportunity = (asset: RadarAsset): boolean => {
    if (asset.executionStatus === 'DELISTED_SECURITY') return false;
    if (asset.executionStatus === 'UNVERIFIED_ASSET') return false;
    if (asset.executionStatus === 'UNKNOWN') return false;
    return Boolean(asset.screeningEligible);
  };

  // Ownership & Opportunity Counts (Derived dynamically from candidate eligibility contract)
  const ownershipCounts = useMemo(() => {
    let held = 0;
    let notHeld = 0;
    let delistedCount = 0;
    let unverifiedCount = 0;

    for (const asset of allAssets) {
      const isEligible = isCandidateEligibleOpportunity(asset);
      if (asset.executionStatus === 'DELISTED_SECURITY') {
        delistedCount++;
      } else if (asset.executionStatus === 'UNVERIFIED_ASSET') {
        unverifiedCount++;
      }

      const st = getOwnershipState(asset.ticker);
      if (st === 'HELD') {
        held++;
      } else if (st === 'NOT_HELD' && isEligible) {
        // Delisted and unverified securities CANNOT inflate New Opportunities!
        notHeld++;
      }
    }
    const totalActive = allAssets.filter(isCandidateEligibleOpportunity).length;
    return {
      held,
      notHeld,
      total: allAssets.length,
      totalActive,
      delistedCount,
      unverifiedCount,
    };
  }, [allAssets, getOwnershipState]);

  // Filtered & Sorted Assets (Canonical sort order strictly preserved per INV-RADAR-PORTFOLIO-04)
  const filteredAssets = useMemo(() => {
    return allAssets
      .filter((asset) => {
        const matchesCategory =
          activeFilter === 'ALL' ? true : asset.categories.includes(activeFilter);
        const q = searchQuery.trim().toLowerCase();
        const matchesQuery =
          q === ''
            ? true
            : asset.ticker.toLowerCase().includes(q) ||
              asset.name.toLowerCase().includes(q) ||
              asset.catalyst.toLowerCase().includes(q) ||
              asset.categories.some((c) => c.toLowerCase().includes(q));

        const ownState = getOwnershipState(asset.ticker);
        const matchesOwnership =
          ownershipFilter === 'ALL'
            ? true
            : (ownershipFilter === 'NEW_OPPORTUNITIES' || (ownershipFilter as any) === 'NOT_HELD')
            ? ownState === 'NOT_HELD' && isCandidateEligibleOpportunity(asset)
            : ownershipFilter === 'MY_HOLDINGS' || (ownershipFilter as any) === 'HELD'
            ? ownState === 'HELD'
            : true;

        return matchesCategory && matchesQuery && matchesOwnership;
      })
      .sort((a, b) => compareRadarAssets(a, b, sortBy));
  }, [allAssets, activeFilter, searchQuery, sortBy, ownershipFilter, getOwnershipState]);

  const cleanQ = searchQuery.trim().toUpperCase();
  const isSearching = searchQuery.trim().length > 0;
  const isTickerQuery = /^[A-Z0-9\.\-]{1,6}$/i.test(searchQuery.trim());

  useEffect(() => {
    let isMounted = true;
    if (!cleanQ || !isTickerQuery) {
      setVcpExplanation(null);
      return;
    }

    setVcpExplanation('LOADING');
    fetchVCPExplain(cleanQ)
      .then((data) => {
        if (!isMounted) return;
        if (data) {
          setVcpExplanation(data);
        } else {
          setVcpExplanation('UNAVAILABLE');
        }
      })
      .catch(() => {
        if (!isMounted) return;
        setVcpExplanation('UNAVAILABLE');
      });

    return () => {
      isMounted = false;
    };
  }, [cleanQ, isTickerQuery]);

  const activeCanonicalAsset = useMemo(() => {
    // 1. If an active ticker query is being typed (e.g. 'TSLA'), that query supersedes prior selection
    if (cleanQ && isCanonicalSecurityIdentifier(cleanQ, allAssets)) {
      return resolveCanonicalSecurity(cleanQ, allAssets);
    }

    // 2. If a search query is active (e.g. keyword 'ENERGY' or company name),
    // a prior selection cannot remain active unless it matches the query
    // or was explicitly clicked within the active filtered results
    if (cleanQ && selectedAssetTicker) {
      if (cleanQ === selectedAssetTicker || (filteredAssets.length > 0 && filteredAssets.some((a) => a.ticker === selectedAssetTicker))) {
        return resolveCanonicalSecurity(selectedAssetTicker, allAssets);
      }
      return null;
    }

    // 3. When no search query is active, explicit candidate row selection is authoritative
    if (!cleanQ && selectedAssetTicker && isCanonicalSecurityIdentifier(selectedAssetTicker, allAssets)) {
      const isVisibleInFilter = allAssets.length === 0 || filteredAssets.some((a) => a.ticker === selectedAssetTicker);
      if (isVisibleInFilter) {
        return resolveCanonicalSecurity(selectedAssetTicker, allAssets);
      }
    }

    // 4. Fallback to URL query parameter if no search query is active
    if (!cleanQ) {
      const symParam = searchParams?.get('symbol') || searchParams?.get('ticker');
      if (symParam && isCanonicalSecurityIdentifier(symParam, allAssets)) {
        return resolveCanonicalSecurity(symParam, allAssets);
      }
    }

    return null;
  }, [selectedAssetTicker, cleanQ, filteredAssets, searchParams, allAssets]);

  const emptyStateCopy = useMemo(
    () =>
      resolveRadarEmptyStateCopy({
        activeFilter,
        searchQuery,
        isTickerQuery,
        cleanQ,
        ownershipFilter,
        isPortfolioVerified,
        allAssetsCount: allAssets.length,
        universeScopeLabel: population?.universeScope,
        referenceUniverseCount: population?.referenceUniverseCount ?? null,
        capabilities,
        vcpStatus: categoryMeta.VCP.status,
        vcpCount: categoryMeta.VCP.count,
        smStatus: categoryMeta.SMART_MONEY.status,
        smCount: categoryMeta.SMART_MONEY.count,
      }),
    [
      activeFilter,
      searchQuery,
      isTickerQuery,
      cleanQ,
      ownershipFilter,
      isPortfolioVerified,
      allAssets.length,
      population?.universeScope,
      population?.referenceUniverseCount,
      capabilities,
      categoryMeta.VCP.status,
      categoryMeta.VCP.count,
      categoryMeta.SMART_MONEY.status,
      categoryMeta.SMART_MONEY.count,
    ]
  );

  const handleOnDemandScan = async (tickerOverride?: string) => {
    const raw = tickerOverride || searchQuery;
    const clean = raw.trim().toUpperCase();
    if (!clean) return;

    // Fast-path: Check if already in allAssets
    const existing = allAssets.find((a) => a.ticker === clean);
    if (existing) {
      setSearchQuery(clean);
      setSelectedAssetTicker(clean);
      setOnDemandError(null);
      return;
    }

    setIsOnDemandLoading(true);
    setOnDemandError(null);
    try {
      const data = await fetchAssetAnalytics(clean, "1y", "1d", "SWING_TRADER");
      if (!data || !data.currentPrice || data.currentPrice <= 0) {
        setOnDemandError(`Asset "${clean}" is not recognized on the exchange tape or has zero trading history.`);
        return;
      }

      const opt = data.optimalExecution;
      const rawStatus = (opt?.execution_status || "").toUpperCase();
      const executionStatus = parseCanonicalExecutionStatus(rawStatus);

      const cat: CanonicalRadarCategory[] = [];
      // On-demand asset is evaluated across single-asset execution and confluence engines.
      // If single-asset setup is verified VCP pattern:
      if (opt?.vcp_contraction_status === "VCP 3-Stage Compression Confirmed" || opt?.setup_pattern === "Minervini Volatility Contraction Pattern (VCP)") {
        cat.push("VCP");
      }
      const smartPillar = data.confluence?.pillars?.find((p) => p.pillar.toLowerCase().includes("smart") || p.pillar.toLowerCase().includes("flow"));
      if (smartPillar && smartPillar.status === "positive") {
        cat.push("SMART_MONEY");
      }
      const isSmartMoneyVerified = Boolean(
        smartPillar?.verified === true &&
        String(smartPillar?.verificationStatus || "").toUpperCase() === "VERIFIED"
      );
      const rawPriceBasis = String(data.priceBasis || "").toUpperCase();
      const normalizedPriceBasis: "DAILY_CLOSE" | null =
        rawPriceBasis === "DAILY_CLOSE" ||
        rawPriceBasis === "COMPLETED_SESSION_CLOSE" ||
        data.marketPriceState?.analysisReferenceSource?.includes("COMPLETED_SESSION") ||
        data.marketPriceState?.analysisReferenceSource?.includes("DAILY")
          ? "DAILY_CLOSE"
          : null;
      const fundPillar = data.confluence?.pillars?.find((p) => p.pillar.toLowerCase().includes("fundamental") || p.pillar.toLowerCase().includes("solvency"));
      if (fundPillar && fundPillar.status === "positive") {
        cat.push("VALUE_GARP");
      }

      const rrVal = typeof opt?.risk_reward_ratio === 'number' ? opt.risk_reward_ratio : null;
      const stageStr = opt?.setup_pattern || (opt?.stage_phase ? `Stage ${opt.stage_phase} Base` : 'Base Under Evaluation');

      const dec = data.decisionTrace;

      const rawPillars = typeof data.confluence?.verifiedPillarCount === 'number'
        ? data.confluence.verifiedPillarCount
        : null;
      const validPillars = (rawPillars !== null && Number.isInteger(rawPillars) && rawPillars >= 0 && rawPillars <= 4)
        ? rawPillars
        : null;

      const validOppExplanation = (typeof (data as any)?.opportunityExplanation === 'string' && (data as any).opportunityExplanation.trim().length > 0)
        ? (data as any).opportunityExplanation.trim()
        : null;

      const resolvedSector = (data as any)?.sector || MASTER_ASSET_CATALOG[clean]?.sector || null;

      const newAsset: RadarAsset = {
        ticker: clean,
        name: clean,
        price: typeof data.currentPrice === 'number' && Number.isFinite(data.currentPrice) && data.currentPrice > 0
          ? Number(data.currentPrice.toFixed(2))
          : null,
        rvol: null,
        riskRewardRatio: rrVal,
        vcpStage: stageStr,
        volumeDryUpPct: null,
        confluenceScore: (data.confluence?.confluenceScore != null && Number.isFinite(data.confluence.confluenceScore))
          ? data.confluence.confluenceScore
          : null,
        confluenceBadgeColor: data.confluence?.badgeColor || null,
        gemScore: null,
        verifiedPillarCount: validPillars,
        smartMoneyEvidenceState: isSmartMoneyVerified
          ? "VERIFIED"
          : (smartPillar?.verificationStatus ?? null),
        smartMoneyCoverageStatus: smartPillar?.coverageStatus ?? null,
        smartMoneyEvidenceSource: isSmartMoneyVerified ? "SEC Form 4" : null,
        smartMoneyEvidenceCutoff: smartPillar?.evidenceCutoff ?? smartPillar?.certifiedWatermark ?? null,
        smartMoneyCertifiedFilingsCount: typeof smartPillar?.certifiedFilingsCount === "number"
          ? smartPillar.certifiedFilingsCount
          : null,
        smartMoneyParsedTransactionsCount: typeof smartPillar?.parsedTransactionsCount === "number"
          ? smartPillar.parsedTransactionsCount
          : null,
        smartMoneyScoreDriver: smartPillar?.scoreDriver ?? smartPillar?.verificationReason ?? null,
        smartMoneyAggregateNetFlowUsd: typeof smartPillar?.aggregateInsiderNetFlowUsd === "number"
          ? smartPillar.aggregateInsiderNetFlowUsd
          : (typeof smartPillar?.insiderNetFlowUsd === "number" ? smartPillar.insiderNetFlowUsd : null),
        catalyst: opt?.entry_thesis || "Catalyst disclosures unavailable.",
        categories: cat,
        sector: resolvedSector,
        executionStatus,
        screeningStatus: executionStatus === 'DELISTED_SECURITY' ? 'DELISTED' : (executionStatus === 'UNVERIFIED_ASSET' ? 'UNVERIFIED' : (executionStatus || 'UNKNOWN')),
        screeningGeometry: executionStatus === 'DELISTED_SECURITY' ? 'INACTIVE' : 'UNKNOWN',
        decisionState: dec?.decisionState || "UNVERIFIED_SETUP",
        decisionStateLabel: dec?.stateLabel || "Discovery Candidate — Analyze for Trigger",
        isActionable: false, // Invariant: Radar is a discovery scanner; canonical actionability reserved for DecisionTrace
        canSizeTrade: false,
        disqualificationReason: dec?.disqualificationReason || null,
        decisionContextId: data.decisionId,
        allowedActions: executionStatus === 'DELISTED_SECURITY' ? [] : ["RESEARCH_PROFILE", "ADD_WATCHLIST", "SET_ALERT"],
        screeningEligible: false, // On-demand lookup does not confer universe screening eligibility
        priceBasis: normalizedPriceBasis,
        priceDate: data.marketPriceState?.analysisReferenceDate || (data as any)?.tradeDate || null,
        opportunityExplanation: validOppExplanation,
        stageClassification: opt?.stage_phase ? `Stage ${opt.stage_phase}` : undefined,
      };

      onDemandAssetsRef.current.set(clean, newAsset);
      setAllAssets((prev) => [newAsset, ...prev.filter((a) => a.ticker !== clean)]);
      if (activeFilter !== 'ALL' && !cat.includes(activeFilter)) {
        setActiveFilter('ALL');
      }
      if (ownershipFilter !== 'ALL') {
        setOwnershipFilter('ALL');
      }
      setSearchQuery(clean);
      setSelectedAssetTicker(clean);
      setOnDemandError(null);
    } catch (err: any) {
      setOnDemandError(`Asset "${clean}" is not recognized on the exchange tape: ${err.message || 'Data unavailable'}.`);
    } finally {
      setIsOnDemandLoading(false);
    }
  };

  const handleFilterKeyDown = (e: React.KeyboardEvent, current: CategoryFilter) => {
    const filters: CategoryFilter[] = ['ALL', 'VALUE_GARP', 'VCP', 'SMART_MONEY'];
    const idx = filters.indexOf(current);
    if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {
      e.preventDefault();
      const next = filters[(idx + 1) % filters.length];
      const buttonId = `tab-radar-filter-${next.toLowerCase()}`;
      handleCategoryFilterSelect(next, buttonId);
      document.getElementById(buttonId)?.focus();
    } else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {
      e.preventDefault();
      const prev = filters[(idx - 1 + filters.length) % filters.length];
      const buttonId = `tab-radar-filter-${prev.toLowerCase()}`;
      handleCategoryFilterSelect(prev, buttonId);
      document.getElementById(buttonId)?.focus();
    } else if (e.key === 'Home') {
      e.preventDefault();
      const first = filters[0];
      const buttonId = `tab-radar-filter-${first.toLowerCase()}`;
      handleCategoryFilterSelect(first, buttonId);
      document.getElementById(buttonId)?.focus();
    } else if (e.key === 'End') {
      e.preventDefault();
      const last = filters[filters.length - 1];
      const buttonId = `tab-radar-filter-${last.toLowerCase()}`;
      handleCategoryFilterSelect(last, buttonId);
      document.getElementById(buttonId)?.focus();
    }
  };

  // Active selected candidate asset from user selection (table row click, search, or query param)
  const selectedAsset = useMemo(() => {
    if (!activeCanonicalAsset) return null;
    return allAssets.find((a) => a.ticker === activeCanonicalAsset) || null;
  }, [activeCanonicalAsset, allAssets]);

  // The hero asset reflects the explicit user selection, or when an active search query matches a candidate
  const heroAsset = selectedAsset || (isSearching && filteredAssets.length > 0 ? filteredAssets[0] : null);

  useEffect(() => {
    onActiveAssetChange?.(activeCanonicalAsset);
  }, [activeCanonicalAsset, onActiveAssetChange]);

  useEffect(() => {
    onHeroAssetChange?.(heroAsset ? { ticker: heroAsset.ticker, decisionContextId: heroAsset.decisionContextId } : null);
  }, [heroAsset, onHeroAssetChange]);

  return (
    <>


        {/* Loading Indicator */}
        {isLoading && (
          <div className="p-8 text-center text-[var(--text-2)] font-mono text-xs">
            {initialSnapshot && initialSnapshot.status === 'AVAILABLE' && typeof initialSnapshot.populationDenominator === 'number' ? (
              <div className="space-y-2">
                <div className="inline-flex items-center gap-2 px-3 py-1 rounded-lg bg-cyan-500/10 border border-cyan-500/30 text-cyan-400 font-bold">
                  <span className="w-2 h-2 rounded-full bg-cyan-400 animate-ping"></span>
                  <span>⚡ Universe Snapshot Verified</span>
                </div>
                <div className="text-[var(--text-muted)] text-[11px]">
                  {initialSnapshot.populationDenominator} assets
                  {typeof initialSnapshot.stage2OpportunityCount === 'number'
                    ? ` · ${initialSnapshot.stage2OpportunityCount} Stage 2 opportunities`
                    : ''}
                  {initialSnapshot.dataAsOf ? ` as of ${initialSnapshot.dataAsOf}` : ''}.
                  {' '}Enriching multi-factor tape and trade levels...
                </div>
              </div>
            ) : initialSnapshot ? (
              <div className="space-y-2">
                <div className={`inline-flex items-center gap-2 px-3 py-1 rounded-lg border font-bold ${
                  initialSnapshot.status === 'ERROR'
                    ? 'bg-rose-500/10 border-rose-500/30 text-rose-300'
                    : 'bg-amber-500/10 border-amber-500/30 text-amber-300'
                }`}>
                  <span>{initialSnapshot.status === 'ERROR' ? '⚠️ Snapshot Error' : '⏳ Scanner Snapshot Pending'}</span>
                  {initialSnapshot.reason && <span className="text-[10px] opacity-80">({initialSnapshot.reason})</span>}
                </div>
                <div className="text-[var(--text-muted)] text-[11px] max-w-lg mx-auto">
                  {initialSnapshot.recoveryCondition || initialSnapshot.detail || 'Evaluating primary universe candidates...'}
                </div>
              </div>
            ) : (
              <div className="animate-pulse">
                ⏳ Scanning multi-factor equity tape and quantitative confluence filters...
              </div>
            )}
          </div>
        )}

        {/* Transient Auto-Retry Notice */}
        {autoRetryNotice && !fetchError && (
          <aside role="status" className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs font-mono text-amber-300 flex items-center justify-between gap-2">
            <span className="flex items-center gap-2">
              <span className="animate-spin inline-block">↻</span>
              <span>{autoRetryNotice}</span>
            </span>
            <span className="text-[10px] text-amber-400/80">Non-blocking background retry</span>
          </aside>
        )}

        {!isLoading && hasPartialResults && !fetchError && <aside role="status" data-testid="radar-partial-results" className="rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-2)] p-4 text-sm text-[var(--text-2)]">Radar results are incomplete. Available candidates remain research-only; failed evaluations are not counted as successful or as zero candidates. <button type="button" onClick={() => setRefreshNonce(n => n + 1)} className="min-h-[44px] min-w-[44px] px-3 underline focus-visible:outline focus-visible:outline-2">Retry incomplete scan</button></aside>}

        {/* Retained Verified Snapshot Recovery State */}
        {!isLoading && fetchError && retainedVerifiedSnapshot && allAssets.length > 0 && (
          <aside role="status" className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 font-mono text-xs text-amber-200 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 shadow-md">
            <div className="space-y-1">
              <div className="font-bold text-amber-300 flex items-center gap-2">
                <span>🛡️ Retained Verified Snapshot Active</span>
                <span className="text-[10px] px-2 py-0.5 rounded bg-amber-500/20 text-amber-200 border border-amber-500/30">
                  Data as of {retainedVerifiedSnapshot.dataAsOf} ({retainedVerifiedSnapshot.snapshotId})
                </span>
              </div>
              <p className="text-[var(--text-2)] font-sans">
                Live tape refresh failed: {fetchError}. Displaying previously verified snapshot. Missing API connectivity is not represented as zero qualifying candidates.
              </p>
            </div>
            <button
              type="button"
              onClick={() => setRefreshNonce((n) => n + 1)}
              className="px-3.5 py-2 min-h-[44px] shrink-0 rounded-lg bg-amber-600 hover:bg-amber-500 text-white font-medium text-xs transition-colors focus:outline-none focus:ring-2 focus:ring-amber-400 cursor-pointer"
            >
              ↻ Retry Refresh
            </button>
          </aside>
        )}

        {/* Explicit Connection Error State */}
        {!isLoading && fetchError && (!retainedVerifiedSnapshot || allAssets.length === 0) && (
          <div className="p-12 rounded-2xl border border-rose-900/60 bg-rose-950/20 text-center space-y-4 font-mono text-xs text-[var(--text-2)]">
            <span className="text-3xl">⚠️</span>
            <div className="space-y-1">
              <div className="text-rose-400 font-bold text-sm">Radar Tape Connection Error</div>
              <p className="text-[var(--text-2)] max-w-lg mx-auto font-sans">
                Unable to load live screening data: {fetchError}. Missing API connectivity is not represented as zero qualifying candidates (DATA UNAVAILABLE).
              </p>
              {initialSnapshot && initialSnapshot.status === 'AVAILABLE' && typeof initialSnapshot.populationDenominator === 'number' && typeof initialSnapshot.stage2OpportunityCount === 'number' && (
                <p className="text-cyan-400/90 text-[11px] pt-1">
                  Authoritative snapshot {initialSnapshot.snapshotId} confirms {initialSnapshot.populationDenominator} evaluated assets and {initialSnapshot.stage2OpportunityCount} Stage 2 opportunities{initialSnapshot.dataAsOf ? ` as of ${initialSnapshot.dataAsOf}` : ''}.
                </p>
              )}
            </div>
            <div className="flex items-center justify-center gap-3 pt-2">
              <button
                type="button"
                onClick={() => setRefreshNonce((n) => n + 1)}
                className="px-4 py-2.5 min-h-[44px] min-w-[44px] inline-flex items-center justify-center rounded-xl bg-rose-600 hover:bg-rose-500 text-white font-medium text-xs transition-colors shadow-lg shadow-rose-950/40 focus:outline-none focus:ring-2 focus:ring-rose-400 cursor-pointer"
              >
                ↻ Retry Connection
              </button>
            </div>
          </div>
        )}

        {/* Actionable Empty State */}
        {!isLoading && !fetchError && !hasPartialResults && allAssets.length === 0 && (
          <div className="p-12 rounded-2xl border border-[var(--border-subtle)] bg-[var(--surface-1)] text-center space-y-4 font-mono text-xs text-[var(--text-2)]">
            <span className="text-3xl">📡</span>
            <div className="space-y-1">
              <div className="text-[var(--text-1)] font-bold text-sm">No Active Confluence Candidates</div>
              <p className="text-[var(--text-2)] max-w-lg mx-auto font-sans">
                No market assets currently meet the active multi-factor confluence, valuation, or execution trigger thresholds. This is normal during market pullbacks or broad consolidation regimes.
              </p>
            </div>
            <div className="flex items-center justify-center gap-3 pt-2">
              <Link
                href="/"
                className="px-4 py-2 bg-cyan-600 hover:bg-cyan-500 text-slate-950 font-black rounded-xl text-xs font-sans transition-transform active:scale-95"
              >
                Analyze Any Ticker →
              </Link>
              <Link
                href="/setups"
                className="px-4 py-2 bg-[var(--surface-2)] hover:bg-[var(--surface-hover)] text-[var(--text-2)] font-bold rounded-xl text-xs font-sans transition-colors"
              >
                Review Active Setups →
              </Link>
            </div>
          </div>
        )}

        {/* Search Discovery / Empty Status Banner when filteredAssets is 0 */}
        {!isLoading && isSearching && !heroAsset && (
          <div className="space-y-4">
                        <div className="p-5 md:p-6 rounded-2xl border border-[var(--border-subtle)] bg-[var(--surface-2)] backdrop-blur-md space-y-3 font-mono text-xs">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div className="flex items-center gap-3">
                  <span className="text-2xl">🔍</span>
                  <div>
                    <div className="text-[var(--text-1)] font-bold text-sm">
                      Searching for &quot;{cleanQ}&quot; · {filteredAssets.length} matching candidates in published universe
                    </div>
                    <div className="text-[var(--text-2)] text-[11px] mt-0.5 font-sans">
                      {isTickerQuery
                        ? `Asset "${cleanQ}" is not in the active published universe (${allAssets.length > 0 ? `${allAssets.length} assets evaluated` : "ARX_US_EQUITIES"}). You can evaluate it live across the exchange tape.`
                        : `No radar candidates matched your keyword or catalyst filter.`}
                    </div>
                  </div>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  {isTickerQuery && (
                    <button
                      onClick={() => handleOnDemandScan(cleanQ)}
                      disabled={isOnDemandLoading}
                      className="px-3.5 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white font-bold text-xs flex items-center gap-1.5 transition-all shadow-md shadow-cyan-950/50 disabled:opacity-50 cursor-pointer"
                    >
                      <span>{isOnDemandLoading ? "⏳ Scanning..." : "⚡ Run On-Demand Scan"}</span>
                    </button>
                  )}
                  <button
                    onClick={() => {
                      setSearchQuery('');
                      setSelectedAssetTicker(null);
                      setOnDemandError(null);
                    }}
                    className="px-3 py-2 rounded-xl bg-[var(--surface-2)] hover:bg-[var(--surface-hover)] text-[var(--text-2)] font-bold text-xs transition-all border border-[var(--border-subtle)] cursor-pointer"
                  >
                    Clear Filter
                  </button>
                </div>
              </div>

              {onDemandError && (
                <div className="p-3 rounded-xl bg-rose-950/40 border border-rose-800/80 text-rose-300 text-xs flex items-center gap-2">
                  <span>⚠️</span>
                  <span>{onDemandError}</span>
                </div>
              )}
            </div>
          </div>
        )}

        {/* Attention Candidate Hero Card */}
        {!isLoading && heroAsset && (
          <div className="rounded-2xl border border-emerald-500/40 bg-gradient-to-br from-emerald-950/40 via-slate-900 to-slate-950 p-4 sm:p-5 md:p-6 shadow-2xl space-y-4">
            {/* Top Flow Header: Ribbon & Context Badge in Normal Document Flow (Zero Overlap on Mobile) */}
            <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-emerald-500/20">
              <div className="inline-flex items-center gap-2 px-2.5 py-1 bg-emerald-500/15 border border-emerald-500/30 text-[10px] sm:text-xs font-mono uppercase tracking-widest text-emerald-300 font-bold rounded-lg">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                {selectedAsset ? `Selected Candidate · ${heroAsset.ticker}` : `Active Candidate · ${heroAsset.ticker}`}
              </div>
              <div
                className="inline-flex items-center gap-1.5 text-[10px] sm:text-[11px] font-mono text-[var(--text-2)] bg-[var(--surface-1)] px-2 py-0.5 rounded border border-[var(--border-subtle)]"
                title="Radar displays pre-calculated batch screening snapshot. Individual asset live indicators are calculated in Analysis hub."
              >
                <span>📡</span>
                <span>Screening Snapshot</span>
                <span className="text-[var(--text-muted)]">|</span>
                <span className="text-cyan-400 font-bold">{population?.universeScope || capabilities?.VCP?.universeId || 'ARX_US_EQUITIES'}</span>
              </div>
            </div>

            <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-6">
              <div className="space-y-3 max-w-3xl">
                <div className="flex flex-wrap items-center gap-2.5">
                  <span className="text-2xl md:text-3xl font-black font-mono tracking-tight text-[var(--text-1)]">
                    {heroAsset.ticker}
                  </span>
                  {heroAsset.name && heroAsset.name !== heroAsset.ticker && (
                    <span className="text-sm md:text-base text-[var(--text-2)] font-medium">
                      {heroAsset.name}
                    </span>
                  )}
                  <span className="text-xs font-mono font-bold px-2 py-0.5 rounded bg-cyan-950/80 text-cyan-300 border border-cyan-800">
                    ATTENTION CANDIDATE
                  </span>
                  <RadarPortfolioBadge
                    ownershipState={heroAsset ? getOwnershipState(heroAsset.ticker) : 'UNKNOWN'}
                    shares={heroAsset ? getHolding(heroAsset.ticker)?.shares : undefined}
                  />
                  <span className={`text-xs font-mono font-bold px-2.5 py-0.5 rounded-full border ${
                    heroAsset.executionStatus === 'IN_BUY_ZONE' || heroAsset.executionStatus === 'READY_TO_BUY'
                      ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/50'
                      : heroAsset.executionStatus === 'IN_BUY_ZONE_AWAITING_TRIGGER'
                      ? 'bg-amber-500/20 text-amber-300 border-amber-500/50'
                      : 'bg-[var(--surface-2)] text-[var(--text-2)] border-[var(--border-strong)]'
                  }`}>
                    {formatRadarExecutionStatus(heroAsset.executionStatus)}
                  </span>
                  <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-[var(--surface-1)] border border-[var(--border-strong)] text-[var(--text-2)]">
                    Posture: Analyze for Trigger
                  </span>
                  {heroAsset.vcpStage && (
                    <span className="text-xs font-mono px-2 py-0.5 rounded bg-[var(--surface-2)] text-[var(--text-2)]">
                      {heroAsset.vcpStage}
                    </span>
                  )}
                </div>

                {(() => {
                  const heroRationale = resolveRadarCandidateRationale({
                    ticker: heroAsset.ticker,
                    name: heroAsset.name,
                    sector: heroAsset.sector,
                    vcpStage: heroAsset.vcpStage,
                    volumeDryUpPct: heroAsset.volumeDryUpPct,
                    rvol: heroAsset.rvol,
                    confluenceScore: heroAsset.confluenceScore,
                    categories: heroAsset.categories,
                    executionStatus: heroAsset.executionStatus,
                    opportunityExplanation: heroAsset.opportunityExplanation,
                    catalyst: heroAsset.catalyst,
                    riskRewardRatio: heroAsset.riskRewardRatio,
                    verifiedPillarCount: heroAsset.verifiedPillarCount,
                    smartMoneyEvidenceState: heroAsset.smartMoneyEvidenceState,
                    smartMoneyEvidenceSource: heroAsset.smartMoneyEvidenceSource,
                    smartMoneyEvidenceCutoff: heroAsset.smartMoneyEvidenceCutoff,
                    smartMoneyCertifiedFilingsCount: heroAsset.smartMoneyCertifiedFilingsCount,
                    smartMoneyParsedTransactionsCount: heroAsset.smartMoneyParsedTransactionsCount,
                    smartMoneyScoreDriver: heroAsset.smartMoneyScoreDriver,
                    smartMoneyAggregateNetFlowUsd: heroAsset.smartMoneyAggregateNetFlowUsd,
                  });
                  return (
                    <div className="space-y-2">
                      <p className="text-xs md:text-sm text-[var(--text-1)] font-sans leading-relaxed">
                        <strong className="text-cyan-400 font-semibold">Opportunity Rationale: </strong>
                        <span>{heroRationale.summary}</span>{' '}
                        <span className="text-[var(--text-2)]">{heroRationale.technicalContext}</span>
                      </p>
                      <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                        <span className="text-[10px] px-1.5 py-0.5 rounded font-mono border bg-[var(--surface-2)] text-[var(--text-muted)] border-[var(--border-subtle)]" title="Pillar verification coverage">
                          {heroRationale.coverageText}
                        </span>
                        <span className="text-[10px] text-[var(--text-muted)] uppercase tracking-wider font-semibold mr-0.5">
                          Learn Hub:
                        </span>
                        {heroRationale.learnLinks.map((link, idx) => (
                          <a
                            key={idx}
                            href={link.href}
                            target="_blank"
                            rel="noopener noreferrer"
                            title={link.tooltip}
                            className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-mono font-medium transition-colors border bg-cyan-950/30 text-cyan-300 border-cyan-800/40 hover:bg-cyan-900/50 hover:border-cyan-700 hover:text-cyan-200"
                          >
                            <span>📖</span>
                            <span>{link.label}</span>
                          </a>
                        ))}
                      </div>
                    </div>
                  );
                })()}

                {heroAsset && getOwnershipState(heroAsset.ticker) === 'HELD' && (
                  <div className="p-2.5 rounded-lg bg-indigo-950/40 border border-indigo-700/60 text-indigo-200 text-xs font-mono flex items-center gap-2">
                    <span className="text-sm">💼</span>
                    <span>
                      <strong>Existing Portfolio Holding:</strong> {getHolding(heroAsset.ticker)?.shares ?? 0} shares held. Aligns with top scanner confluence.
                    </span>
                  </div>
                )}

                <div className="flex flex-wrap items-center gap-4 text-xs font-mono pt-1">
                  <div
                    className="flex items-center gap-1.5"
                    title={
                      heroAsset.executionStatus === 'DELISTED_SECURITY'
                        ? "Historical final price. Ceased public trading."
                        : heroAsset.priceBasis === 'DAILY_CLOSE' && heroAsset.priceDate
                        ? `Daily Close · ${heroAsset.priceDate}. Live spot quotes active in Analysis hub.`
                        : "Observation date and/or price basis unverified. Live spot quotes active in Analysis hub."
                    }
                  >
                    <span className="text-[var(--text-2)]">Screen Price:</span>
                    <span className="text-[var(--text-1)] font-bold">
                      {heroAsset.price && heroAsset.price > 0 ? `$${heroAsset.price.toFixed(2)}` : <span className="text-amber-400">Price Unavailable</span>}
                    </span>
                    <span className={`text-[10px] font-sans ${!heroAsset.priceDate || heroAsset.priceBasis !== 'DAILY_CLOSE' ? 'text-amber-400 font-medium' : 'text-[var(--text-2)]'}`}>
                      · {heroAsset.executionStatus === 'DELISTED_SECURITY'
                        ? "Historical Final Price (Ceased Trading)"
                        : formatPriceObservationDate(heroAsset.priceDate, heroAsset.priceBasis)}
                    </span>
                  </div>
                  <span className="text-slate-700">•</span>
                  {(() => {
                    const heroScorePres = resolveRadarScorePresentation(
                      heroAsset.confluenceScore,
                      heroAsset.executionStatus === 'DELISTED_SECURITY',
                      heroAsset.confluenceBadgeColor
                    );
                    return (
                      <div className="flex items-center gap-1.5" title="Authoritative multi-factor confluence conviction score (0-100) from published universe pipeline · Relative discovery ranking — not an actionable buy recommendation">
                        <span className="text-[var(--text-2)]">Screen Confluence:</span>
                        <span className={`font-bold ${heroScorePres.colorClass}`}>
                          {heroAsset.confluenceScore !== null ? `${heroScorePres.label}/100` : "Unavailable"}
                        </span>
                      </div>
                    );
                  })()}
                  {heroAsset.rvol && (
                    <>
                      <span className="text-slate-700">•</span>
                      <div className="flex items-center gap-1.5">
                        <span className="text-[var(--text-2)]">RVOL:</span>
                        <span className="text-cyan-300 font-bold">{heroAsset.rvol}</span>
                      </div>
                    </>
                  )}
                  {heroAsset.riskRewardRatio !== null && heroAsset.riskRewardRatio !== undefined && (
                    <>
                      <span className="text-slate-700">•</span>
                      <div className="flex items-center gap-1.5">
                        <span className="text-[var(--text-2)]">Risk:Reward:</span>
                        <span className="text-emerald-400 font-bold">{heroAsset.riskRewardRatio.toFixed(1)}:1</span>
                      </div>
                    </>
                  )}
                  {typeof heroAsset.volumeDryUpPct === 'number' && (
                    <>
                      <span className="text-slate-700">•</span>
                      <div className="flex items-center gap-1.5">
                        <span className="text-[var(--text-2)]">Vol Dry-Up:</span>
                        <span className="text-emerald-400 font-bold">{heroAsset.volumeDryUpPct}%</span>
                      </div>
                    </>
                  )}
                </div>
              </div>

              <div className="flex flex-col sm:flex-row lg:flex-col gap-2.5 shrink-0">
                {(() => {
                  const allowed = Array.isArray(heroAsset.allowedActions) ? heroAsset.allowedActions : [];
                  const isDelisted = heroAsset.executionStatus === 'DELISTED_SECURITY';
                  const isUnverified = heroAsset.executionStatus === 'UNVERIFIED_ASSET';
                  const isHeroHeld = getOwnershipState(heroAsset.ticker) === 'HELD';

                  // Gate C: Prevent false Analyze affordance on delisted or prohibited securities
                  if (isDelisted || allowed.length === 0) {
                    return (
                      <span
                        className="px-5 py-2.5 min-h-[44px] min-w-[44px] rounded-xl text-xs font-mono font-bold border border-zinc-800 bg-zinc-900/80 text-zinc-500 inline-flex items-center justify-center cursor-not-allowed select-none"
                        title={
                          isDelisted
                            ? "Security ceased public trading pursuant to confirmed corporate action. Trade execution and technical triggers disabled."
                            : "Actionability unavailable: No authorized actions permitted for this security."
                        }
                      >
                        {isDelisted ? "Delisted / Inactive" : "Action Unavailable"}
                      </span>
                    );
                  }

                  if (isUnverified) {
                    if (allowed.includes("RESEARCH_PROFILE")) {
                      return (
                        <Link
                          href={`/?symbol=${heroAsset.ticker}${heroAsset.decisionContextId ? `&contextId=${encodeURIComponent(heroAsset.decisionContextId)}` : ""}`}
                          onClick={() => trackRadarAssetClick(heroAsset.ticker, 1)}
                          className="px-5 py-2.5 min-h-[44px] min-w-[44px] rounded-xl text-xs font-mono font-bold transition-all border bg-amber-950/60 hover:bg-amber-900/80 text-amber-200 border-amber-700 inline-flex items-center justify-center gap-2"
                          title="Open research profile in Analysis hub. Market data and execution clearance unverified."
                        >
                          <span>Research {heroAsset.ticker} Profile</span>
                          <span>→</span>
                        </Link>
                      );
                    }
                    return (
                      <span
                        className="px-5 py-2.5 min-h-[44px] min-w-[44px] rounded-xl text-xs font-mono font-bold border border-zinc-800 bg-zinc-900/80 text-zinc-500 inline-flex items-center justify-center cursor-not-allowed select-none"
                        title="Market data unverified. Analysis unavailable."
                      >
                        Unverified Asset
                      </span>
                    );
                  }

                  return (
                    <>
                      <Link
                        href={`/?symbol=${heroAsset.ticker}${heroAsset.decisionContextId ? `&contextId=${encodeURIComponent(heroAsset.decisionContextId)}` : ""}`}
                        onClick={() => trackRadarAssetClick(heroAsset.ticker, 1)}
                        className={`px-5 py-2.5 min-h-[44px] min-w-[44px] rounded-xl text-xs font-mono font-black tracking-tight transition-all shadow-lg flex items-center justify-center gap-2 hover:scale-[1.02] active:scale-[0.98] ${
                          isHeroHeld
                            ? 'bg-indigo-600 hover:bg-indigo-500 text-white shadow-indigo-950/50'
                            : 'bg-cyan-500 hover:bg-cyan-400 text-slate-950 shadow-cyan-950/50'
                        }`}
                        title={isHeroHeld ? "Review existing position in Analysis hub" : `Inspect ${heroAsset.ticker} setup and structure in Analysis hub`}
                      >
                        <span>{isHeroHeld ? `Review ${heroAsset.ticker} Position` : `Analyze ${heroAsset.ticker}`}</span>
                        <span>→</span>
                      </Link>
                      <Link
                        href={`/setups?symbol=${heroAsset.ticker}`}
                        onClick={() => trackRadarAssetClick(heroAsset.ticker, 1)}
                        className="px-4 py-2.5 min-h-[44px] min-w-[44px] rounded-xl bg-[var(--surface-2)] hover:bg-[var(--surface-hover)] text-[var(--text-1)] text-xs font-mono font-bold transition-all border border-[var(--border-strong)] flex items-center justify-center gap-1.5 hover:border-[var(--border-strong)] active:scale-95"
                      >
                        <span>Inspect Setup in /setups</span>
                        <span>→</span>
                      </Link>
                    </>
                  );
                })()}
                <div className="text-[10px] font-mono text-[var(--text-2)] text-center">
                  Discovery Candidate · Relative discovery ranking — not an actionable buy recommendation
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Search & Filter Toolbar */}
        <div className="space-y-3 border-b border-[var(--border-subtle)] pb-4">
          {/* Authoritative Published Universe & Discovery Policy Header */}
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 sm:gap-3 p-2.5 bg-[var(--surface-1)] border border-[var(--border-subtle)] rounded-xl text-xs font-mono">
            {/* Authoritative Universe Metadata */}
            <div className="flex flex-wrap items-center gap-2 min-w-0">
              <span className="inline-flex items-center gap-1.5 max-w-full break-all px-2 py-0.5 rounded bg-cyan-500/10 text-cyan-400 border border-cyan-500/30 text-[11px] font-bold">
                <span className="w-1.5 h-1.5 rounded-full bg-cyan-400"></span>
                <span>Universe: {population?.universeScope || capabilities.VCP?.universeId || initialSnapshot?.universeId || 'ARX_US_EQUITIES'}</span>
              </span>
              {(population?.universeBuildId || capabilities.VCP?.universeBuildId || initialSnapshot?.universeBuildId) && (
                <span className="text-[11px] text-[var(--text-2)] bg-[var(--surface-2)] px-2 py-0.5 rounded border border-[var(--border-subtle)] max-w-full break-all" title="Authoritative published universe build identifier">
                  Build: <span className="text-[var(--text-1)] font-semibold">{population?.universeBuildId || capabilities.VCP?.universeBuildId || initialSnapshot?.universeBuildId}</span>
                </span>
              )}
              <span className="text-[11px] text-[var(--text-2)] bg-[var(--surface-2)] px-2 py-0.5 rounded border border-[var(--border-subtle)]" title="Total evaluated membership in active published universe">
                Evaluated: <span className="text-[var(--text-1)] font-semibold">
                  {fetchError && allAssets.length === 0 && !initialSnapshot
                    ? "DATA UNAVAILABLE"
                    : `${
                        population?.referenceUniverseCount ??
                        capabilities.VCP?.populationDenominator ??
                        initialSnapshot?.populationDenominator ??
                        (allAssets.length > 0 ? allAssets.length : null) ??
                        "DATA UNAVAILABLE"
                      } Assets${retainedVerifiedSnapshot && fetchError ? " (Retained Snapshot)" : ""}`}
                </span>
              </span>
              {(capabilities.VCP?.dataAsOf || initialSnapshot?.dataAsOf) && (
                <span className="text-[11px] text-[var(--text-2)] bg-[var(--surface-2)] px-2 py-0.5 rounded border border-[var(--border-subtle)]" title="Authoritative VCP batch snapshot evaluation date">
                  VCP snapshot: <span className="text-[var(--text-1)] font-semibold">{capabilities.VCP?.dataAsOf || initialSnapshot?.dataAsOf}</span>
                </span>
              )}
              {(() => {
                const tapeLatest = population?.displayedDataAsOf ?? population?.marketDataAsOf ?? allAssets[0]?.priceDate;
                const tapeOldest = population?.displayedDataOldestAsOf ?? population?.marketDataOldestAsOf;
                const tapeMixed = population?.displayedDataMixedDates ?? population?.marketDataMixedDates;
                if (!tapeLatest) return null;
                return (
                  <span
                    className="text-[11px] text-[var(--text-2)] bg-[var(--surface-2)] px-2 py-0.5 rounded border border-[var(--border-subtle)]"
                    title={
                      tapeMixed
                        ? `Served daily closes span ${tapeOldest} through ${tapeLatest} (${population?.marketDataLatestCount ?? '?'} on latest close, ${population?.marketDataLaggingCount ?? '?'} on prior sessions).`
                        : 'Latest served daily close observation across displayed candidates'
                    }
                  >
                    Tape obs:{' '}
                    <span className="text-[var(--text-1)] font-semibold">
                      {tapeMixed && tapeOldest ? `${tapeOldest}..${tapeLatest}` : tapeLatest}
                    </span>
                  </span>
                );
              })()}
            </div>

            {/* Discovery Policy Badge */}
            <div className="flex items-center gap-2 text-xs">
              <span className="inline-flex items-center gap-1.5 max-w-full px-2.5 py-1 rounded-lg bg-emerald-500/10 text-emerald-400 border border-emerald-500/30 text-[11px] font-bold" title="Stage 2 growth uptrend template is the sole authoritative eligibility gate for primary discovery">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-400"></span>
                <span>
                  Stage 2 Primary Discovery (
                  {fetchError && allAssets.length === 0 && !initialSnapshot?.stage2OpportunityCount
                    ? "DATA UNAVAILABLE"
                    : `${
                        population?.stage2OpportunityCount ??
                        initialSnapshot?.stage2OpportunityCount ??
                        "DATA UNAVAILABLE"
                      } Opportunities${retainedVerifiedSnapshot && fetchError ? " · Retained" : ""}`}
                  )
                </span>
              </span>
            </div>
          </div>

          <div className="flex flex-col md:flex-row items-stretch md:items-center justify-between gap-3 md:gap-4 min-w-0">
            {/* Category Filter Tabs (WAI-ARIA Tablist) */}
            <div
              className="w-full min-w-0 max-w-full md:w-auto overflow-x-auto overflow-y-hidden overscroll-x-contain touch-pan-x pb-1 md:pb-0"
              style={{ WebkitOverflowScrolling: 'touch' }}
            >
              <div
                role="tablist"
                aria-label="Radar Confluence Categories"
                className="flex items-center gap-1.5 min-w-max"
              >
                <button
                  type="button"
                  role="tab"
                  id="tab-radar-filter-all"
                  aria-selected={activeFilter === 'ALL'}
                  aria-controls="panel-radar-candidates"
                  tabIndex={activeFilter === 'ALL' ? 0 : -1}
                  onKeyDown={(e) => handleFilterKeyDown(e, 'ALL')}
                  onClick={() => handleCategoryFilterSelect('ALL', 'tab-radar-filter-all')}
                  className={`focus-ring px-3.5 py-2 min-h-[44px] shrink-0 rounded-lg text-xs font-mono font-semibold transition-all flex items-center gap-1.5 cursor-pointer ${
                    activeFilter === 'ALL'
                      ? 'bg-cyan-500/20 text-cyan-400 border border-cyan-500/50 shadow-sm'
                      : 'text-[var(--text-2)] hover:text-[var(--text-1)] hover:bg-[var(--surface-hover)] border border-transparent'
                  }`}
                >
                  <span>All Confluences</span>
                  <span className="text-[10px] px-1.5 py-0.5 rounded-full bg-[var(--surface-2)] text-[var(--text-2)] font-mono">
                    {categoryMeta.ALL.badge}
                  </span>
                </button>

                <button
                  type="button"
                  role="tab"
                  id="tab-radar-filter-value_garp"
                  aria-selected={activeFilter === 'VALUE_GARP'}
                  aria-controls="panel-radar-candidates"
                  tabIndex={activeFilter === 'VALUE_GARP' ? 0 : -1}
                  onKeyDown={(e) => handleFilterKeyDown(e, 'VALUE_GARP')}
                  onClick={() => handleCategoryFilterSelect('VALUE_GARP', 'tab-radar-filter-value_garp')}
                  title={
                    categoryMeta.VALUE_GARP.count === null
                      ? 'Value / GARP screening count unavailable while market tape is unreachable.'
                      : `${categoryMeta.VALUE_GARP.count} Value / GARP matches from ${capabilities.VALUE_GARP?.catalogAssetCount ?? 43}-asset curated reference catalog evaluated across ${population?.referenceUniverseCount ?? allAssets.length} universe assets.`
                  }
                  className={`focus-ring px-3.5 py-2 min-h-[44px] shrink-0 rounded-lg text-xs font-mono font-semibold transition-all flex items-center gap-1.5 cursor-pointer ${
                    activeFilter === 'VALUE_GARP'
                      ? 'bg-cyan-500/20 text-cyan-400 border border-cyan-500/50 shadow-sm'
                      : 'text-[var(--text-2)] hover:text-[var(--text-1)] hover:bg-[var(--surface-hover)] border border-transparent'
                  }`}
                >
                  <span>💎 Value / GARP</span>
                  <span className="text-[10px] px-1.5 py-0.5 rounded-full bg-[var(--surface-2)] text-[var(--text-2)] font-mono">
                    {categoryMeta.VALUE_GARP.badge}
                  </span>
                </button>

                <button
                  type="button"
                  role="tab"
                  id="tab-radar-filter-vcp"
                  aria-selected={activeFilter === 'VCP'}
                  aria-controls="panel-radar-candidates"
                  tabIndex={activeFilter === 'VCP' ? 0 : -1}
                  onKeyDown={(e) => handleFilterKeyDown(e, 'VCP')}
                  onClick={() => handleCategoryFilterSelect('VCP', 'tab-radar-filter-vcp')}
                  title={categoryMeta.VCP.status === 'PIPELINE_PENDING' ? "Automated market-wide volatility contraction screening is not active yet. Single-asset VCP geometry is still available in the Analysis (/) and Setups (/setups) hubs." : undefined}
                  className={`focus-ring px-3.5 py-2 min-h-[44px] shrink-0 rounded-lg text-xs font-mono font-semibold transition-all flex items-center gap-1.5 cursor-pointer ${
                    activeFilter === 'VCP'
                      ? 'bg-cyan-500/20 text-cyan-400 border border-cyan-500/50 shadow-sm'
                      : 'text-[var(--text-2)] hover:text-[var(--text-1)] hover:bg-[var(--surface-hover)] border border-transparent'
                  }`}
                >
                  <span>⚡ Minervini VCP</span>
                  <span className={`text-[10px] px-1.5 py-0.5 rounded-full font-mono ${
                    categoryMeta.VCP.status === 'ERROR'
                      ? 'bg-amber-950/80 text-amber-300 border border-amber-800/80'
                      : categoryMeta.VCP.status === 'PIPELINE_PENDING'
                      ? 'bg-amber-950/60 text-amber-300 border border-amber-800/60'
                      : 'bg-[var(--surface-2)] text-[var(--text-2)]'
                  }`}>
                    {categoryMeta.VCP.badge}
                  </span>
                </button>

                <button
                  type="button"
                  role="tab"
                  id="tab-radar-filter-smart_money"
                  aria-selected={activeFilter === 'SMART_MONEY'}
                  aria-controls="panel-radar-candidates"
                  tabIndex={activeFilter === 'SMART_MONEY' ? 0 : -1}
                  onKeyDown={(e) => handleFilterKeyDown(e, 'SMART_MONEY')}
                  onClick={() => handleCategoryFilterSelect('SMART_MONEY', 'tab-radar-filter-smart_money')}
                  title={categoryMeta.SMART_MONEY.status === 'PIPELINE_PENDING'
                    ? "Automated market-wide institutional-flow screening is not active yet. Single-asset insider and congressional filing analysis is still available for individual symbols on /smart-money."
                    : (capabilities.SMART_MONEY?.rationale || "5 Stage 2 matches from historical 10-issuer pilot · October 25, 2026 · Ingestion held")}
                  className={`focus-ring px-3.5 py-2 min-h-[44px] shrink-0 rounded-lg text-xs font-mono font-semibold transition-all flex items-center gap-1.5 cursor-pointer ${
                    activeFilter === 'SMART_MONEY'
                      ? 'bg-cyan-500/20 text-cyan-400 border border-cyan-500/50 shadow-sm'
                      : 'text-[var(--text-2)] hover:text-[var(--text-1)] hover:bg-[var(--surface-hover)] border border-transparent'
                  }`}
                >
                  <span>🐋 Smart Money</span>
                  {categoryMeta.SMART_MONEY.status !== 'PIPELINE_PENDING' && (
                    <span className="text-slate-500 font-normal">·</span>
                  )}
                  <span className={`text-[10px] px-1.5 py-0.5 rounded-full font-mono ${
                    categoryMeta.SMART_MONEY.status === 'ERROR'
                      ? 'bg-rose-950/80 text-rose-300 border border-rose-800/80'
                      : categoryMeta.SMART_MONEY.status === 'PIPELINE_PENDING'
                      ? 'bg-amber-950/60 text-amber-300 border border-amber-800/60'
                      : 'bg-[var(--surface-2)] text-[var(--text-2)]'
                  }`}>
                    {categoryMeta.SMART_MONEY.badge}
                  </span>
                </button>
              </div>
            </div>

            {/* Search Input & Sort Controls: stack at narrow widths so search is never compressed by sorting. */}
            <div className="flex flex-col sm:flex-row sm:flex-wrap sm:items-center gap-2.5 w-full min-w-0">
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  if (filteredAssets.length === 0 && isTickerQuery) {
                    handleOnDemandScan(cleanQ);
                  }
                }}
                className="relative flex-1 w-full sm:w-72 min-w-0"
              >
                <input
                  type="text"
                  aria-label="Search candidate, ticker, or catalyst"
                  placeholder="Search assets or tickers"
                  value={searchQuery}
                  onChange={(e) => {
                    const nextQ = e.target.value;
                    setSearchQuery(nextQ);
                    setOnDemandError(null);
                    if (selectedAssetTicker && nextQ.trim().toUpperCase() !== selectedAssetTicker) {
                      setSelectedAssetTicker(null);
                    }
                  }}
                  className="focus-ring w-full bg-[var(--surface-1)] border border-[var(--border-subtle)] rounded-lg pl-3 pr-20 py-2.5 min-h-[44px] text-xs text-[var(--text-1)] placeholder-[var(--text-muted)] focus:outline-none focus:border-cyan-500 font-mono"
                />
                <div className="absolute right-2 top-1/2 -translate-y-1/2 flex items-center gap-1">
                  {searchQuery && (
                    <button
                      type="button"
                      onClick={() => {
                        setSearchQuery('');
                        setSelectedAssetTicker(null);
                        setOnDemandError(null);
                      }}
                      className="focus-ring text-xs text-[var(--text-muted)] hover:text-[var(--text-1)] font-mono px-2 min-h-[36px] min-w-[36px] flex items-center justify-center rounded cursor-pointer"
                      title="Clear filter"
                      aria-label="Clear search"
                    >
                      ✕
                    </button>
                  )}
                  {isTickerQuery && filteredAssets.length === 0 && (
                    <button
                      type="submit"
                      disabled={isOnDemandLoading}
                      className="focus-ring text-[10px] bg-cyan-900/80 hover:bg-cyan-800 text-cyan-300 px-2 py-1 min-h-[36px] min-w-[44px] flex items-center justify-center rounded font-mono font-bold border border-cyan-700 cursor-pointer disabled:opacity-50"
                      title="Scan on-demand"
                    >
                      {isOnDemandLoading ? "..." : "Scan ↵"}
                    </button>
                  )}
                </div>
              </form>

              {searchQuery && (
                <span className="text-[11px] font-mono text-[var(--text-2)] shrink-0">
                  {filteredAssets.length} of {allAssets.length}
                </span>
              )}

              <div className="flex flex-wrap items-center gap-1 bg-[var(--surface-1)] border border-[var(--border-subtle)] rounded-lg p-1 text-xs font-mono w-full sm:w-auto max-w-full">
                <span className="text-[10px] text-[var(--text-muted)] px-1.5 uppercase">Sort:</span>
                <button
                  type="button"
                  onClick={() => setSortBy('SCORE')}
                  title="Sort by Confluence Score (Technical execution setup, RSI momentum, and smart money flow — not intrinsic valuation discount)"
                  className={`focus-ring px-2.5 py-2 min-h-[44px] inline-flex items-center justify-center rounded ${sortBy === 'SCORE' ? 'bg-[var(--surface-2)] text-[var(--text-1)] font-bold' : 'text-[var(--text-2)] hover:text-[var(--text-1)]'}`}
                >
                  Score<span className="hidden sm:inline"> (Confluence)</span>
                </button>
                <button
                  type="button"
                  onClick={() => setSortBy('RVOL')}
                  className={`focus-ring px-2.5 py-2 min-h-[44px] min-w-[44px] inline-flex items-center justify-center rounded ${sortBy === 'RVOL' ? 'bg-[var(--surface-2)] text-[var(--text-1)] font-bold' : 'text-[var(--text-2)] hover:text-[var(--text-1)]'}`}
                >
                  RVOL
                </button>
                <button
                  type="button"
                  onClick={() => setSortBy('PRICE')}
                  className={`focus-ring px-2.5 py-2 min-h-[44px] min-w-[44px] inline-flex items-center justify-center rounded ${sortBy === 'PRICE' ? 'bg-[var(--surface-2)] text-[var(--text-1)] font-bold' : 'text-[var(--text-2)] hover:text-[var(--text-1)]'}`}
                >
                  Price
                </button>
              </div>
            </div>
          </div>

          {/* Secondary Row: Portfolio Ownership Filter Chips & Degraded Status */}
          <p className="sm:hidden text-[11px] text-[var(--text-muted)] font-mono" aria-hidden="true">Swipe sideways to view more filters →</p>
          <div className="flex flex-wrap items-center justify-between gap-2 pt-1 border-t border-[var(--border-subtle)]">
            <div
              className="w-full min-w-0 max-w-full sm:w-auto overflow-x-auto overflow-y-hidden overscroll-x-contain touch-pan-x pb-1 sm:pb-0"
              style={{ WebkitOverflowScrolling: 'touch' }}
            >
              <div className="flex items-center gap-1.5 min-w-max" role="group" aria-label="Portfolio Ownership Filter">
                <span className="text-[10px] uppercase font-mono text-[var(--text-muted)] mr-1 shrink-0">Portfolio:</span>
                <button
                  type="button"
                  id="btn-ownership-filter-all"
                  aria-pressed={ownershipFilter === 'ALL'}
                  onClick={() => handleOwnershipFilterSelect('ALL', 'btn-ownership-filter-all')}
                  className={`focus-ring px-2.5 py-1 min-h-[44px] shrink-0 rounded-lg text-xs font-mono transition-all flex items-center gap-1.5 cursor-pointer ${
                    ownershipFilter === 'ALL'
                      ? 'bg-[var(--surface-2)] text-[var(--text-1)] font-bold border border-[var(--border-strong)]'
                      : 'text-[var(--text-2)] hover:text-[var(--text-1)] hover:bg-[var(--surface-hover)] border border-transparent'
                  }`}
                >
                  <span>All Candidates</span>
                  <span className="text-[10px] px-1.5 py-0.2 rounded-full bg-[var(--surface-2)] text-[var(--text-2)] font-mono">
                    {ownershipCounts.total}
                  </span>
                </button>

                <button
                  type="button"
                  id="btn-ownership-filter-new"
                  aria-pressed={ownershipFilter === 'NEW_OPPORTUNITIES'}
                  onClick={() => handleOwnershipFilterSelect('NEW_OPPORTUNITIES', 'btn-ownership-filter-new')}
                  className={`focus-ring px-2.5 py-1 min-h-[44px] shrink-0 rounded-lg text-xs font-mono transition-all flex items-center gap-1.5 cursor-pointer ${
                    ownershipFilter === 'NEW_OPPORTUNITIES'
                      ? 'bg-emerald-950/80 text-emerald-300 font-bold border border-emerald-700/70 shadow-sm'
                      : 'text-[var(--text-2)] hover:text-[var(--text-1)] hover:bg-[var(--surface-hover)] border border-transparent'
                  }`}
                >
                  <span>Unheld Candidates</span>
                  <span className="text-[10px] px-1.5 py-0.2 rounded-full bg-[var(--surface-2)] text-[var(--text-2)] font-mono">
                    {isPortfolioVerified ? ownershipCounts.notHeld : '—'}
                  </span>
                </button>

                <button
                  type="button"
                  id="btn-ownership-filter-holdings"
                  aria-pressed={ownershipFilter === 'MY_HOLDINGS'}
                  onClick={() => handleOwnershipFilterSelect('MY_HOLDINGS', 'btn-ownership-filter-holdings')}
                  className={`focus-ring px-2.5 py-1 min-h-[44px] shrink-0 rounded-lg text-xs font-mono transition-all flex items-center gap-1.5 cursor-pointer ${
                    ownershipFilter === 'MY_HOLDINGS'
                      ? 'bg-indigo-950/80 text-indigo-300 font-bold border border-indigo-700/70 shadow-sm'
                      : 'text-[var(--text-2)] hover:text-[var(--text-1)] hover:bg-[var(--surface-hover)] border border-transparent'
                  }`}
                >
                  <span>My Holdings</span>
                  <span className={`text-[10px] px-1.5 py-0.2 rounded-full font-mono ${
                    ownershipCounts.held > 0 ? 'bg-indigo-900/60 text-indigo-200 font-bold' : 'bg-[var(--surface-2)] text-[var(--text-muted)]'
                  }`}>
                    {isPortfolioVerified ? ownershipCounts.held : '—'}
                  </span>
                </button>

                {typeof population?.currentOpportunityCount === 'number' && (
                  <div
                    className="flex items-center gap-1.5 text-[11px] font-mono text-emerald-400 bg-emerald-950/40 border border-emerald-800/50 px-2.5 py-1 min-h-[44px] rounded-lg shrink-0 ml-1"
                    title="Authoritative count of candidates currently meeting active buy zone screening criteria (IN_BUY_ZONE)"
                  >
                    <span className="text-[var(--text-2)]">Current Opportunities:</span>
                    <span className="font-bold text-emerald-300">{population.currentOpportunityCount}</span>
                  </div>
                )}
              </div>
            </div>

            {/* Degraded State Indicator */}
            {isPortfolioDegraded && (
              <div className="flex items-center gap-1.5 text-[11px] font-mono text-amber-400/90 bg-amber-950/30 border border-amber-800/40 px-2 py-0.5 rounded">
                <span>⚠️</span>
                <span>Portfolio sync unavailable — ownership state UNKNOWN</span>
              </div>
            )}
          </div>
        </div>

        {/* Scope and Coverage Disclosure Banner */}
        {activeFilter === 'VALUE_GARP' && (
          <div className="flex flex-wrap items-center justify-between gap-2 p-3 rounded-xl bg-[var(--surface-2)] border border-[var(--border-subtle)] text-xs font-mono">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-bold text-cyan-400">💎 Value / GARP</span>
              <span className="text-slate-600">•</span>
              <span className="text-[var(--text-2)]">
                Scope: <strong className="text-white">{population?.universeScope || 'ARX_US_EQUITIES'}</strong>
              </span>
              <span className="text-slate-600">•</span>
              <span className="text-[var(--text-2)]">
                Sorted by: {sortBy === 'SCORE' ? (
                  <>
                    <strong className="text-cyan-300">Technical Confluence</strong> (Confluence Score descending), <span className="text-amber-300/90 font-medium">relative discovery ranking — not an actionable buy recommendation</span>
                  </>
                ) : sortBy === 'RVOL' ? (
                  <>
                    <strong className="text-cyan-300">Relative Volume</strong> (RVOL descending), <span className="text-amber-300/90 font-medium">relative discovery ranking — not an actionable buy recommendation</span>
                  </>
                ) : (
                  <>
                    <strong className="text-cyan-300">Share Price</strong> (Nominal price descending), <span className="text-amber-300/90 font-medium">relative discovery ranking — not an actionable buy recommendation</span>
                  </>
                )}
              </span>
              <span className="text-slate-600">•</span>
              <span className="text-[var(--text-2)]">
                {fetchError && allAssets.length === 0
                  ? 'Value / GARP Data Unavailable · Market Tape Error'
                  : `${filteredAssets.length} Value / GARP Matches · ${capabilities.VALUE_GARP?.catalogAssetCount ?? 43}-Asset Reference Catalog across ${population?.referenceUniverseCount ?? allAssets.length} Universe Assets`}
              </span>
            </div>
            <div className="flex items-center gap-2">
              <span
                className="px-2 py-0.5 rounded text-[10px] bg-[var(--surface-2)] text-[var(--text-2)] border border-[var(--border-strong)]"
                title="Curated Value/GARP model criteria cover cataloged assets; remaining universe equities report UNASSESSED_INSUFFICIENT_EVIDENCE until full fundamental ingestion is authorized."
              >
                {fetchError && allAssets.length === 0
                  ? 'STAGE 2 POOL · DATA UNAVAILABLE'
                  : `STAGE 2 POOL (${allAssets.length} STAGE 2 / ${population?.referenceUniverseCount ?? allAssets.length} UNIVERSE)`}
              </span>
            </div>
          </div>
        )}

        {activeFilter === 'VCP' && (
          <div className="flex flex-wrap items-center justify-between gap-2 p-3 rounded-xl bg-[var(--surface-2)] border border-[var(--border-subtle)] text-xs font-mono">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-bold text-cyan-400">⚡ Minervini VCP</span>
              <span className="text-slate-600">•</span>
              <span className="text-[var(--text-2)]">
                Scope: <strong className="text-white">{capabilities.VCP?.universeId || 'ARX-eligible US equities'}</strong>
              </span>
              <span className="text-slate-600">•</span>
              <span className="text-[var(--text-2)]">
                {(() => {
                  const hasValidProvenance = Boolean(
                    typeof capabilities.VCP?.populationDenominator === 'number' &&
                    capabilities.VCP.populationDenominator > 0 &&
                    capabilities.VCP?.universeBuildId &&
                    capabilities.VCP?.publicationDigest
                  );
                  const coverageText = hasValidProvenance
                    ? `${capabilities.VCP?.populationDenominator} scannable population`
                    : 'Coverage Pending';

                  const authMatches = typeof capabilities.VCP?.matchedCount === 'number' && !capabilities.VCP?.isRollback
                    ? capabilities.VCP.matchedCount
                    : null;

                  if (fetchError || categoryMeta.VCP.status === 'ERROR') {
                    return (
                      <span className="text-rose-300">
                        Scanner Error ({fetchError ? 'TAPE_FETCH_ERROR' : (capabilities.VCP?.reason || 'STORAGE_ERROR')}) · Coverage Unavailable
                      </span>
                    );
                  }

                  if (capabilities.VCP?.universeScreening === 'AVAILABLE' && authMatches !== null) {
                    if (filteredAssets.length !== authMatches) {
                      return (
                        <>
                          Showing <strong className="text-white">{filteredAssets.length}</strong> of <strong className="text-white">{authMatches}</strong> scanner matches · {coverageText}
                        </>
                      );
                    }
                    return (
                      <>
                        <strong className="text-white">{authMatches}</strong> scanner matches · {coverageText}
                        {authMatches === 0 && (
                          <span className="text-[var(--text-muted)] font-normal ml-1">· Stage 2 qualification does not imply confirmed VCP geometry</span>
                        )}
                      </>
                    );
                  }

                  return (
                    <>
                      Scanner Pending · {coverageText}
                    </>
                  );
                })()}
              </span>
              {capabilities.VCP?.universeBuildId && (
                <>
                  <span className="text-slate-600">•</span>
                  <span className="text-[var(--text-2)]" title={capabilities.VCP?.publicationDigest ? `Digest: ${capabilities.VCP.publicationDigest}` : undefined}>
                    Build: <strong className="text-[var(--text-1)]">{capabilities.VCP.universeBuildId}</strong>
                    {capabilities.VCP?.isRollback && <span className="ml-1 text-amber-400 font-bold">(Rollback)</span>}
                  </span>
                </>
              )}
              {(capabilities.VCP?.dataAsOf || snapshotAsOfDate) && (
                <>
                  <span className="text-slate-600">•</span>
                  <span className="text-[var(--text-2)]" data-testid="radar-snapshot-as-of">
                    Snapshot As Of: <strong className="text-[var(--text-1)]">{capabilities.VCP?.dataAsOf || snapshotAsOfDate}</strong>
                  </span>
                </>
              )}
            </div>
            <div className="flex items-center gap-2">
              {(() => {
                const asOfStr = capabilities.VCP?.dataAsOf;
                if (!asOfStr) return null;
                const asOfDate = new Date(asOfStr + 'T00:00:00Z');
                const now = new Date();
                const diffDays = Math.floor((now.getTime() - asOfDate.getTime()) / (1000 * 60 * 60 * 24));
                if (diffDays > 3) {
                  return (
                    <span
                      className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-medium bg-amber-500/10 text-amber-400 border border-amber-500/20"
                      title={`VCP batch evaluation based on market data as of ${asOfStr}; table prices reflect latest Daily Close observations.`}
                    >
                      ⚠️ Prior Evaluation: {asOfStr} · Daily Close Tape
                    </span>
                  );
                }
                return null;
              })()}
              {(() => {
                const cap = capabilities.VCP;
                const label = getPublicationIntegrityLabel(cap);
                if (cap?.isRollback || cap?.publicationIntegrity === 'ROLLBACK') {
                  return (
                    <div className="text-[11px] text-amber-400/90 font-mono flex items-center gap-1.5" data-testid="publication-integrity-badge">
                      <span className="w-1.5 h-1.5 rounded-full bg-amber-400"></span>
                      {label}
                    </div>
                  );
                }
                if (cap?.publicationIntegrity === 'VERIFIED' || cap?.publicationIntegrityVerified === true) {
                  return (
                    <div className="text-[11px] text-emerald-400 font-mono flex items-center gap-1.5" data-testid="publication-integrity-badge">
                      <span className="w-1.5 h-1.5 rounded-full bg-emerald-400"></span>
                      {label}
                    </div>
                  );
                }
                return (
                  <div className="text-[11px] text-[var(--text-muted)] font-mono flex items-center gap-1.5" data-testid="publication-integrity-badge">
                    <span className="w-1.5 h-1.5 rounded-full bg-[var(--text-muted)]"></span>
                    {label}
                  </div>
                );
              })()}
            </div>
          </div>
        )}

        {activeFilter === 'SMART_MONEY' && (
          <div className="flex flex-wrap items-center justify-between gap-2 p-3 rounded-xl bg-[var(--surface-2)] border border-[var(--border-subtle)] text-xs font-mono" data-testid="smart-money-scope-banner">
            {categoryMeta.SMART_MONEY.status === 'ERROR' ? (
              <>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-bold text-rose-400">🐋 Smart Money</span>
                  <span className="text-slate-600">•</span>
                  <span className="text-rose-300">
                    Scanner Error ({capabilities.SMART_MONEY?.reason || 'STORAGE_ERROR'})
                  </span>
                  {capabilities.SMART_MONEY?.recoveryCondition && (
                    <>
                      <span className="text-slate-600">•</span>
                      <span className="text-[var(--text-2)]">{capabilities.SMART_MONEY.recoveryCondition}</span>
                    </>
                  )}
                </div>
                <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-medium bg-rose-500/10 text-rose-300 border border-rose-500/30">
                  ⚠️ Snapshot Read Error
                </span>
              </>
            ) : categoryMeta.SMART_MONEY.status === 'PIPELINE_PENDING' ? (
              <>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-bold text-amber-400">🐋 Smart Money</span>
                  <span className="text-slate-600">•</span>
                  <span className="text-amber-300">
                    Universe Scanner Pending ({capabilities.SMART_MONEY?.reason || 'NO_ACTIVE_SMART_MONEY_SNAPSHOT'})
                  </span>
                  {capabilities.SMART_MONEY?.recoveryCondition && (
                    <>
                      <span className="text-slate-600">•</span>
                      <span className="text-[var(--text-2)]">{capabilities.SMART_MONEY.recoveryCondition}</span>
                    </>
                  )}
                </div>
                <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-medium bg-amber-500/10 text-amber-300 border border-amber-500/30">
                  ⏳ {capabilities.SMART_MONEY?.freshnessStatus === 'STALE' ? 'Stale Snapshot' : 'Pending Activation'}
                </span>
              </>
            ) : (capabilities.SMART_MONEY?.populationDenominator === 10 || capabilities.SMART_MONEY?.coverageStatus === 'PILOT_HELD') ? (
              <>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-bold text-cyan-400">🐋 Smart Money</span>
                  <span className="text-slate-600">•</span>
                  <span className="text-[var(--text-2)]">
                    Scope: <strong className="text-white">Historical 10-Issuer Pilot</strong>
                  </span>
                  <span className="text-slate-600">•</span>
                  <span className="text-[var(--text-2)]">
                    <strong className="text-white">{capabilities.SMART_MONEY?.displayedStage2IntersectionCount ?? categoryMeta.SMART_MONEY.count ?? 5}</strong> Stage 2 matches from 10 pilot issuers · October 25, 2026 · Ingestion held
                  </span>
                  {capabilities.SMART_MONEY?.snapshotId && (
                    <>
                      <span className="text-slate-600">•</span>
                      <span className="text-[var(--text-2)]">
                        Snapshot: <strong className="text-[var(--text-1)]">{capabilities.SMART_MONEY.snapshotId}</strong>
                      </span>
                    </>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-medium bg-amber-500/10 text-amber-400 border border-amber-500/20" title="Historical pilot evidence; broad market SEC ingestion held under HOLD_SEC_001.">
                    ⚠️ Historical Pilot · Ingestion Held (HOLD_SEC_001)
                  </span>
                </div>
              </>
            ) : (
              <>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-bold text-cyan-400">🐋 Smart Money</span>
                  <span className="text-slate-600">•</span>
                  <span className="text-[var(--text-2)]">
                    Scope:{' '}
                    <strong className="text-white">
                      {typeof capabilities.SMART_MONEY?.populationDenominator === 'number'
                        ? `${capabilities.SMART_MONEY.populationDenominator} Evaluated Issuers`
                        : 'Evaluated Scope Pending'}
                    </strong>
                  </span>
                  <span className="text-slate-600">•</span>
                  <span className="text-[var(--text-2)]">
                    <strong className="text-white">
                      {typeof capabilities.SMART_MONEY?.displayedStage2IntersectionCount === 'number'
                        ? capabilities.SMART_MONEY.displayedStage2IntersectionCount
                        : typeof categoryMeta.SMART_MONEY.count === 'number'
                        ? categoryMeta.SMART_MONEY.count
                        : 'Unavailable'}
                    </strong>{' '}
                    Stage 2 matches (
                    {typeof capabilities.SMART_MONEY?.matchedCount === 'number'
                      ? `${capabilities.SMART_MONEY.matchedCount} raw snapshot matches`
                      : 'raw count unavailable'}
                    )
                  </span>
                  {capabilities.SMART_MONEY?.snapshotId && (
                    <>
                      <span className="text-slate-600">•</span>
                      <span className="text-[var(--text-2)]">
                        Snapshot: <strong className="text-[var(--text-1)]">{capabilities.SMART_MONEY.snapshotId}</strong>
                      </span>
                    </>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  {capabilities.SMART_MONEY?.coverageStatus === 'PARTIAL' && (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-medium bg-amber-500/10 text-amber-300 border border-amber-500/30">
                      ⚠️ Partial Coverage (PARTIAL)
                    </span>
                  )}
                  {(capabilities.SMART_MONEY?.partialIssuers?.length ?? 0) > 0 && (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-medium bg-amber-500/10 text-amber-300 border border-amber-500/30">
                      Partial: {capabilities.SMART_MONEY?.partialIssuers?.join(', ')} (PARTIAL)
                    </span>
                  )}
                  {(capabilities.SMART_MONEY?.pendingIssuers?.length ?? 0) > 0 && (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-medium bg-slate-800/80 text-slate-300 border border-slate-700">
                      Pending (excluded): {capabilities.SMART_MONEY?.pendingIssuers?.join(', ')} (PIPELINE_PENDING)
                    </span>
                  )}
                  {capabilities.SMART_MONEY?.dataAsOf && (
                    <span className="text-[var(--text-2)]">
                      Data As Of: <strong className="text-[var(--text-1)]">{capabilities.SMART_MONEY.dataAsOf}</strong>
                    </span>
                  )}
                </div>
              </>
            )}
          </div>
        )}

        {/* Level 1: Dense Confluence Stream Table (Tabpanel) */}
        {(!fetchError || (Boolean(retainedVerifiedSnapshot) && allAssets.length > 0)) && (
          <div
            role="tabpanel"
            id="panel-radar-candidates"
            aria-label="Radar Confluence Candidates"
            tabIndex={0}
            className="rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-1)] overflow-hidden shadow-xl focus-ring"
          >
            {/* Desktop Table: Multi-Column Candidate Stream (>= sm) */}
            <div className="hidden sm:block overflow-x-auto overscroll-x-contain touch-pan-x" role="region" aria-label="Radar candidate results, horizontally scrollable" tabIndex={0} style={{ WebkitOverflowScrolling: "touch" }}>
              <table className="w-full text-left font-mono text-xs" id="radar-candidates-table">
                <thead className="bg-[var(--bg-app)] border-b border-[var(--border-subtle)] text-[var(--text-2)] text-[10px] uppercase tracking-wider">
                <tr>
                  <th className="p-3 sticky left-0 bg-[var(--bg-app)] z-10 min-w-[130px]">Asset</th>
                  <th className="p-3 min-w-[140px]">Screening Status</th>
                  <th
                    className="p-3 min-w-[100px]"
                    title="Batch screening reference price from daily session close. Live spot quotes active in Analysis hub."
                  >
                    Screen Price <span className="text-[9px] font-normal text-[var(--text-muted)] normal-case">· Daily Close</span>
                  </th>
                  <th className="p-3 text-center min-w-[70px]" title="Screening Snapshot Confluence Conviction Score">Screen Score</th>
                  <th className="p-3 text-center min-w-[70px]">RVOL</th>
                  <th className="p-3 min-w-[120px]">VCP / Base Setup</th>
                  <th className="p-3 text-center min-w-[80px]">R:R Ratio</th>
                  <th className="p-3 min-w-[200px]">Catalyst Rationale</th>
                  <th className="p-3 text-right min-w-[90px]">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {filteredAssets.length === 0 ? (
                  <tr>
                    <td colSpan={9} className="p-8 text-center text-[var(--text-2)] space-y-4 font-mono">
                      <div className="max-w-md mx-auto space-y-3">
                        <span className="text-3xl block">🔍</span>
                        <div className="space-y-1.5" data-testid="radar-desktop-empty-state">
                          <p className="text-sm font-bold text-[var(--text-1)]">
                            {emptyStateCopy.title}
                          </p>
                          <p className="text-xs text-[var(--text-2)] font-sans leading-relaxed">
                            {emptyStateCopy.description}
                          </p>
                          {(emptyStateCopy.reasonCode || emptyStateCopy.recoveryCondition) && (
                            <div className="mt-2 pt-2 border-t border-[var(--border-subtle)] text-[11px] font-sans text-[var(--text-muted)] space-y-1">
                              {emptyStateCopy.reasonCode && (
                                <div>
                                  Reason: <code className="font-mono text-[var(--text-2)]">{emptyStateCopy.reasonCode}</code>
                                </div>
                              )}
                              {emptyStateCopy.recoveryCondition && (
                                <div>
                                  Recovery: <span>{emptyStateCopy.recoveryCondition}</span>
                                </div>
                              )}
                            </div>
                          )}
                        </div>

                        {/* VCP Explainability Diagnostic Box (Read-Only Reconstructed Evidence) */}
                        {isTickerQuery && (
                          <div className="my-4 mx-auto max-w-lg text-left p-4 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-2)] shadow-sm space-y-2 font-mono" data-testid="vcp-explain-card">
                            {vcpExplanation === 'LOADING' ? (
                              <div className="text-xs text-[var(--text-2)] py-2 text-center animate-pulse">
                                Reconstructing historical VCP evidence for {cleanQ}...
                              </div>
                            ) : vcpExplanation && vcpExplanation !== 'UNAVAILABLE' ? (
                              <div className="space-y-2">
                                <div className="flex items-center justify-between pb-1 border-b border-[var(--border-subtle)]">
                                  <span className="text-sm font-bold text-amber-400">
                                    {cleanQ} — {vcpExplanation.classification.vcpQualified ? "VCP Qualified" : "VCP Not Qualified"}
                                  </span>
                                  <span className="text-[10px] uppercase tracking-wider px-2 py-0.5 rounded bg-slate-800 text-slate-400 border border-slate-700">
                                    Advisory Only
                                  </span>
                                </div>
                                <div className="text-xs text-[var(--text-1)]">
                                  {vcpExplanation.classification.passedNormativeCount} of {vcpExplanation.classification.totalNormativeCount} normative predicates passed.
                                </div>
                                {vcpExplanation.classification.primaryRejection && (
                                  <div className="text-xs text-rose-300 bg-rose-950/30 p-2.5 rounded-lg border border-rose-900/40">
                                    {vcpExplanation.classification.primaryRejection.explanation}
                                  </div>
                                )}
                                <div className="pt-1 text-[11px] text-[var(--text-3)] flex flex-wrap items-center justify-between gap-1">
                                  <span>Historical reconstructed evidence — {vcpExplanation.evaluationContext.asOfDate ? (new Date(vcpExplanation.evaluationContext.asOfDate + "T12:00:00Z").toLocaleDateString("en-US", { month: "long", day: "numeric", year: "numeric", timeZone: "UTC" })) : "As-of Date Unverified"}.</span>
                                </div>
                                <div className="text-[10px] text-slate-500 italic">
                                  Not an executable trade signal.
                                </div>
                              </div>
                            ) : (
                              <div className="space-y-1 py-1">
                                <div className="text-xs font-bold text-[var(--text-2)]">
                                  {cleanQ} — VCP Evidence Unavailable
                                </div>
                                <div className="text-[11px] text-[var(--text-3)]">
                                  Historical candle depth or evaluation context unavailable for this symbol.
                                </div>
                                <div className="text-[10px] text-slate-500 italic pt-1">
                                  Not an executable trade signal.
                                </div>
                              </div>
                            )}
                          </div>
                        )}

                        {onDemandError && (
                          <div className="p-3 rounded-lg bg-rose-950/40 border border-rose-800 text-rose-300 text-xs">
                            {onDemandError}
                          </div>
                        )}

                        <div className="flex flex-wrap items-center justify-center gap-2 pt-2">
                          {isTickerQuery && (
                            <button
                              type="button"
                              onClick={() => handleOnDemandScan(cleanQ)}
                              disabled={isOnDemandLoading}
                              className="px-4 py-2.5 min-h-[44px] rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-bold font-mono transition-transform active:scale-95 shadow-lg shadow-cyan-950/50 inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
                            >
                              <span>{isOnDemandLoading ? "⏳ Scanning Tape..." : "⚡ Scan " + cleanQ + " On-Demand"}</span>
                            </button>
                          )}

                          {isTickerQuery && (
                            <Link
                              href={`/setups?ticker=${cleanQ}`}
                              className="px-3.5 py-2.5 min-h-[44px] rounded-xl bg-[var(--surface-2)] hover:bg-[var(--surface-hover)] text-cyan-300 text-xs font-bold font-mono border border-[var(--border-strong)] inline-flex items-center justify-center"
                            >
                              Inspect in /setups →
                            </Link>
                          )}

                          {isTickerQuery && (
                            <Link
                              href={getAssetDestinationHref(cleanQ)}
                              className="px-3.5 py-2.5 min-h-[44px] rounded-xl bg-[var(--surface-2)] hover:bg-[var(--surface-hover)] text-[var(--text-2)] text-xs font-bold font-mono border border-[var(--border-strong)] inline-flex items-center justify-center"
                            >
                              Open in Terminal →
                            </Link>
                          )}

                          <button
                            type="button"
                            onClick={() => {
                              setSearchQuery('');
                              setSelectedAssetTicker(null);
                              setOnDemandError(null);
                            }}
                            className="px-3.5 py-2.5 min-h-[44px] rounded-xl bg-[var(--surface-2)] hover:bg-[var(--surface-hover)] text-[var(--text-2)] hover:text-[var(--text-1)] text-xs font-bold font-mono border border-[var(--border-strong)] inline-flex items-center justify-center cursor-pointer"
                          >
                            ✕ Clear Filter (Show All {allAssets.length})
                          </button>
                        </div>
                      </div>
                    </td>
                  </tr>
                ) : (
                  filteredAssets.map((asset) => {
                    const isNearZone = asset.executionStatus === 'IN_BUY_ZONE' || asset.executionStatus === 'READY_TO_BUY';
                    const isTarget = asset.executionStatus === 'APPROACHING_TARGET';
                    const screeningLabel = formatRadarExecutionStatus(asset.executionStatus);

                    return (
                      <tr
                        key={asset.ticker}
                        onClick={() => setSelectedAssetTicker(asset.ticker)}
                        aria-selected={activeCanonicalAsset === asset.ticker}
                        className={`hover:bg-[var(--surface-hover)] transition-colors group cursor-pointer ${
                          activeCanonicalAsset === asset.ticker ? 'bg-[var(--surface-2)]' : ''
                        }`}
                      >
                        <td className="p-3 sticky left-0 bg-[var(--surface-1)] z-10">
                          <div className="flex items-center gap-1.5">
                            <Link
                              href={`/?symbol=${asset.ticker}${asset.decisionContextId ? `&contextId=${encodeURIComponent(asset.decisionContextId)}` : ""}`}
                              onClick={() => trackRadarAssetClick(asset.ticker)}
                              className="font-black text-[var(--text-1)] text-sm tracking-tight hover:text-cyan-400 transition-colors inline-flex items-center min-h-[44px] focus-visible:ring-2 focus-visible:ring-cyan-400 focus-visible:outline-none rounded"
                            >
                              {asset.ticker}
                            </Link>
                            <RadarPortfolioBadge
                              ownershipState={getOwnershipState(asset.ticker)}
                              shares={getHolding(asset.ticker)?.shares}
                            />
                            {asset.smartMoneyCoverageStatus === 'PARTIAL' && (
                              <span className="px-1.5 py-0.5 rounded text-[10px] font-bold bg-amber-500/10 text-amber-300 border border-amber-500/30">
                                PARTIAL
                              </span>
                            )}
                          </div>
                          {asset.name && asset.name !== asset.ticker && (
                            <div className="text-[10px] text-[var(--text-2)] font-sans truncate max-w-[130px]" title={asset.name}>{asset.name}</div>
                          )}
                        </td>
                        <td className="p-3 whitespace-nowrap">
                          <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                            asset.executionStatus === 'DELISTED_SECURITY'
                              ? 'bg-rose-950/80 text-rose-300 border border-rose-700/80'
                              : isNearZone
                              ? 'bg-emerald-950/70 text-emerald-300 border border-emerald-700/60'
                              : asset.executionStatus === 'IN_BUY_ZONE_AWAITING_TRIGGER'
                              ? 'bg-amber-950 text-amber-300 border border-amber-800'
                              : isTarget
                              ? 'bg-blue-950 text-blue-300 border border-blue-800'
                              : 'bg-[var(--surface-2)] text-[var(--text-2)] border border-[var(--border-subtle)]'
                          }`}>
                            {screeningLabel}
                          </span>
                        </td>
                        <td
                          className="p-3 font-mono text-xs font-bold text-[var(--text-1)] whitespace-nowrap"
                          title={
                            asset.executionStatus === 'DELISTED_SECURITY'
                              ? "Historical final price. Ceased public trading."
                              : asset.priceBasis === 'DAILY_CLOSE'
                              ? (asset.priceDate ? `Daily Close · ${asset.priceDate}. Open Analysis hub for live tape.` : "Daily Close · Date Unverified.")
                              : (asset.priceDate ? `Price · ${asset.priceDate} (Basis Unverified).` : "Observation date & price basis unverified.")
                          }
                        >
                          <div>
                            {asset.executionStatus === 'DELISTED_SECURITY' ? (
                              <span className="text-[var(--text-2)] font-mono text-xs">
                                {asset.price && asset.price > 0 ? `$${asset.price.toFixed(2)}` : 'Price Unavailable'}
                              </span>
                            ) : asset.price && asset.price > 0 ? (
                              `$${asset.price.toFixed(2)}`
                            ) : (
                              <span className="text-amber-400 font-normal text-xs">Price Unavailable</span>
                            )}
                          </div>
                          {asset.executionStatus === 'DELISTED_SECURITY' ? (
                            <div className="text-[9px] font-normal text-rose-400/90 font-mono" title="Ceased public trading">
                              Historical Close
                            </div>
                          ) : asset.priceBasis === 'DAILY_CLOSE' && asset.priceDate ? (
                            <div className="text-[9px] font-normal text-[var(--text-muted)] font-mono">
                              {asset.priceDate}
                            </div>
                          ) : asset.priceDate ? (
                            <div className="text-[9px] font-normal text-[var(--text-muted)] font-mono" title="Price basis unverified">
                              {asset.priceDate} (Unverified Basis)
                            </div>
                          ) : (
                            <div className="text-[9px] font-medium text-amber-400 font-mono" title="Price observation date and basis unverified">
                              Date & Basis Unverified
                            </div>
                          )}
                        </td>
                        <td className="p-3 text-center whitespace-nowrap">
                          {(() => {
                            const scorePres = resolveRadarScorePresentation(
                              asset.confluenceScore,
                              asset.executionStatus === 'DELISTED_SECURITY',
                              asset.confluenceBadgeColor
                            );
                            return (
                              <span className={`font-bold px-1.5 py-0.5 rounded ${scorePres.badgeClass}`} title={scorePres.tooltip}>
                                {scorePres.label}
                              </span>
                            );
                          })()}
                        </td>
                        <td className="p-3 text-center font-bold text-cyan-300 whitespace-nowrap">
                          {asset.rvol ? asset.rvol : <span className="text-[var(--text-muted)] font-normal">—</span>}
                        </td>
                        <td className="p-3 text-[var(--text-2)] text-[11px] whitespace-nowrap">{asset.vcpStage}</td>
                        <td className="p-3 text-center font-bold text-emerald-400 whitespace-nowrap">
                          {asset.riskRewardRatio !== null && asset.riskRewardRatio !== undefined ? `${asset.riskRewardRatio.toFixed(1)}:1` : <span className="text-[var(--text-muted)] font-normal">—</span>}
                        </td>
                        <td className="p-3 text-[var(--text-2)] text-[11px] font-sans max-w-sm">
                          {(() => {
                            const rowRationale = resolveRadarCandidateRationale({
                              ticker: asset.ticker,
                              name: asset.name,
                              sector: asset.sector,
                              vcpStage: asset.vcpStage,
                              volumeDryUpPct: asset.volumeDryUpPct,
                              rvol: asset.rvol,
                              confluenceScore: asset.confluenceScore,
                              categories: asset.categories,
                              executionStatus: asset.executionStatus,
                              opportunityExplanation: asset.opportunityExplanation,
                              catalyst: asset.catalyst,
                              riskRewardRatio: asset.riskRewardRatio,
                              verifiedPillarCount: asset.verifiedPillarCount,
                              smartMoneyEvidenceState: asset.smartMoneyEvidenceState,
                              smartMoneyEvidenceSource: asset.smartMoneyEvidenceSource,
                              smartMoneyEvidenceCutoff: asset.smartMoneyEvidenceCutoff,
                              smartMoneyCertifiedFilingsCount: asset.smartMoneyCertifiedFilingsCount,
                              smartMoneyParsedTransactionsCount: asset.smartMoneyParsedTransactionsCount,
                              smartMoneyScoreDriver: asset.smartMoneyScoreDriver,
                              smartMoneyAggregateNetFlowUsd: asset.smartMoneyAggregateNetFlowUsd,
                            });
                            return (
                              <div className="space-y-1">
                                <div className="truncate font-medium text-[var(--text-1)]" title={`${rowRationale.summary} ${rowRationale.technicalContext}`}>
                                  {rowRationale.summary}
                                </div>
                                <div className="flex flex-wrap items-center gap-1">
                                  <span className="text-[9px] px-1.5 py-0.5 rounded font-mono border bg-[var(--surface-2)] text-[var(--text-muted)] border-[var(--border-subtle)]" title="Pillar verification coverage">
                                    {rowRationale.coverageText}
                                  </span>
                                  {rowRationale.learnLinks.slice(0, 2).map((link, idx) => (
                                    <a
                                      key={idx}
                                      href={link.href}
                                      target="_blank"
                                      rel="noopener noreferrer"
                                      title={link.tooltip}
                                      className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded text-[9px] font-mono transition-colors border bg-cyan-950/40 text-cyan-300 border-cyan-800/50 hover:bg-cyan-900/60 hover:text-cyan-100"
                                    >
                                      <span>📖</span>
                                      <span>{link.label}</span>
                                    </a>
                                  ))}
                                </div>
                              </div>
                            );
                          })()}
                        </td>
                        <td className="p-3 text-right whitespace-nowrap">
                          {(() => {
                            const isAssetHeld = getOwnershipState(asset.ticker) === 'HELD';
                            const allowed = Array.isArray(asset.allowedActions) ? asset.allowedActions : [];
                            const isDelisted = asset.executionStatus === 'DELISTED_SECURITY';
                            const isUnverified = asset.executionStatus === 'UNVERIFIED_ASSET';

                            // Gate C: Prevent false Analyze affordance on delisted or prohibited securities
                            if (isDelisted || allowed.length === 0) {
                              return (
                                <span
                                  className="px-3 py-2 min-h-[44px] min-w-[44px] rounded text-[11px] font-mono text-zinc-500 bg-zinc-900/80 border border-zinc-800 inline-flex items-center justify-center cursor-not-allowed select-none"
                                  title={
                                    isDelisted
                                      ? "Security ceased public trading pursuant to confirmed corporate action. Live technical triggers and trade execution are disabled."
                                      : "Actionability unavailable: No authorized actions permitted for this security."
                                  }
                                >
                                  {isDelisted ? "Delisted / Inactive" : "Unavailable"}
                                </span>
                              );
                            }

                            if (isUnverified) {
                              if (allowed.includes("RESEARCH_PROFILE")) {
                                return (
                                  <Link
                                    href={`/?symbol=${asset.ticker}${asset.decisionContextId ? `&contextId=${encodeURIComponent(asset.decisionContextId)}` : ""}`}
                                    onClick={() => trackRadarAssetClick(asset.ticker)}
                                    className="px-3 py-2 min-h-[44px] min-w-[44px] rounded text-[11px] font-bold font-mono transition-colors inline-flex items-center justify-center focus-visible:ring-2 focus-visible:ring-amber-400 focus-visible:outline-none border bg-amber-950/40 hover:bg-amber-900/50 text-amber-300 border-amber-800/60"
                                    title="Open research profile in Analysis hub. Market data and execution clearance unverified."
                                  >
                                    Research Profile →
                                  </Link>
                                );
                              }
                              return (
                                <span
                                  className="px-3 py-2 min-h-[44px] min-w-[44px] rounded text-[11px] font-mono text-zinc-500 bg-zinc-900/80 border border-zinc-800 inline-flex items-center justify-center cursor-not-allowed select-none"
                                  title="Market data unverified. Analysis unavailable."
                                >
                                  Unverified
                                </span>
                              );
                            }

                            return (
                              <Link
                                href={`/?symbol=${asset.ticker}${asset.decisionContextId ? `&contextId=${encodeURIComponent(asset.decisionContextId)}` : ""}`}
                                onClick={() => trackRadarAssetClick(asset.ticker)}
                                className={`px-3 py-2 min-h-[44px] min-w-[44px] rounded text-[11px] font-bold font-mono transition-colors inline-flex items-center justify-center focus-visible:ring-2 focus-visible:ring-cyan-400 focus-visible:outline-none border ${
                                  isAssetHeld
                                    ? 'bg-indigo-950/80 hover:bg-indigo-600 text-indigo-200 hover:text-white border-indigo-700/80 hover:border-indigo-500'
                                    : 'bg-[var(--surface-2)] hover:bg-cyan-600 hover:text-white text-cyan-300 border-[var(--border-strong)] hover:border-cyan-500'
                                }`}
                                title={
                                  isAssetHeld
                                    ? `Review existing ${asset.ticker} position in Analysis hub`
                                    : `Inspect ${asset.ticker} setup and technical structure in Analysis hub`
                                }
                              >
                                {isAssetHeld ? "Review Position →" : "Analyze →"}
                              </Link>
                            );
                          })()}
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>

          {/* Mobile Cards View (< sm): Touch-Friendly, Responsive Cards */}
          <div className="sm:hidden" data-testid="radar-mobile-cards">
            {filteredAssets.length === 0 ? (
              <div className="p-6 text-center text-[var(--text-2)] space-y-3 font-mono" data-testid="radar-mobile-empty-state">
                <span className="text-3xl block">🔍</span>
                <p className="text-sm font-bold text-[var(--text-1)]">
                  {emptyStateCopy.title}
                </p>
                <p className="text-xs text-[var(--text-muted)] font-sans leading-relaxed">
                  {emptyStateCopy.description}
                </p>
                {(emptyStateCopy.reasonCode || emptyStateCopy.recoveryCondition) && (
                  <div className="pt-2 border-t border-[var(--border-subtle)] text-[11px] font-sans text-[var(--text-muted)] space-y-1">
                    {emptyStateCopy.reasonCode && (
                      <div>
                        Reason: <code className="font-mono text-[var(--text-2)]">{emptyStateCopy.reasonCode}</code>
                      </div>
                    )}
                    {emptyStateCopy.recoveryCondition && (
                      <div>
                        Recovery: <span>{emptyStateCopy.recoveryCondition}</span>
                      </div>
                    )}
                  </div>
                )}
              </div>
            ) : (
              <div className="divide-y divide-[var(--border-subtle)]" role="feed" aria-label="Radar Confluence Candidate Cards">
                {filteredAssets.map((asset) => {
                  const isNearZone = asset.executionStatus === 'IN_BUY_ZONE' || asset.executionStatus === 'READY_TO_BUY';
                  const isTarget = asset.executionStatus === 'APPROACHING_TARGET';
                  const screeningLabel = formatRadarExecutionStatus(asset.executionStatus);
                  const isAssetHeld = getOwnershipState(asset.ticker) === 'HELD';
                  const allowed = Array.isArray(asset.allowedActions) ? asset.allowedActions : [];
                  const isDelisted = asset.executionStatus === 'DELISTED_SECURITY';
                  const isUnverified = asset.executionStatus === 'UNVERIFIED_ASSET';

                  return (
                    <article
                      key={`radar-mobile-${asset.ticker}`}
                      onClick={() => setSelectedAssetTicker(asset.ticker)}
                      aria-selected={activeCanonicalAsset === asset.ticker}
                      data-testid={`radar-mobile-card-${asset.ticker}`}
                      className={`p-3.5 space-y-3 transition-colors ${
                        activeCanonicalAsset === asset.ticker ? 'bg-[var(--surface-2)]' : 'hover:bg-[var(--surface-hover)]'
                      }`}
                    >
                      {/* Header: Symbol, Name, Badges */}
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="flex items-center gap-1.5 flex-wrap">
                            <Link
                              href={`/?symbol=${asset.ticker}${asset.decisionContextId ? `&contextId=${encodeURIComponent(asset.decisionContextId)}` : ""}`}
                              onClick={() => trackRadarAssetClick(asset.ticker)}
                              className="font-black text-[var(--text-1)] text-base tracking-tight hover:text-cyan-400 transition-colors inline-flex items-center min-h-[44px] focus-visible:ring-2 focus-visible:ring-cyan-400 focus-visible:outline-none rounded"
                            >
                              {asset.ticker}
                            </Link>
                            <RadarPortfolioBadge
                              ownershipState={getOwnershipState(asset.ticker)}
                              shares={getHolding(asset.ticker)?.shares}
                            />
                            {asset.smartMoneyCoverageStatus === 'PARTIAL' && (
                              <span className="px-1.5 py-0.5 rounded text-[10px] font-bold bg-amber-500/10 text-amber-300 border border-amber-500/30">
                                PARTIAL
                              </span>
                            )}
                          </div>
                          {asset.name && asset.name !== asset.ticker && (
                            <div className="text-[11px] text-[var(--text-2)] font-sans truncate max-w-[200px]" title={asset.name}>
                              {asset.name}
                            </div>
                          )}
                        </div>
                        <div className="shrink-0 text-right pt-1">
                          <span className={`px-2 py-0.5 rounded text-[10px] font-bold inline-block ${
                            asset.executionStatus === 'DELISTED_SECURITY'
                              ? 'bg-rose-950/80 text-rose-300 border border-rose-700/80'
                              : isNearZone
                              ? 'bg-emerald-950/70 text-emerald-300 border border-emerald-700/60'
                              : asset.executionStatus === 'IN_BUY_ZONE_AWAITING_TRIGGER'
                              ? 'bg-amber-950 text-amber-300 border border-amber-800'
                              : isTarget
                              ? 'bg-blue-950 text-blue-300 border border-blue-800'
                              : 'bg-[var(--surface-2)] text-[var(--text-2)] border border-[var(--border-subtle)]'
                          }`}>
                            {screeningLabel}
                          </span>
                        </div>
                      </div>

                      {/* Metrics 3-Column Grid */}
                      <div className="grid grid-cols-3 gap-2 p-2.5 rounded-xl bg-[var(--surface-2)]/60 border border-[var(--border-subtle)] text-xs font-mono">
                        <div>
                          <div className="text-[9px] text-[var(--text-muted)] uppercase tracking-wider">Screen Price</div>
                          <div className="font-bold text-[var(--text-1)] text-xs">
                            {asset.executionStatus === 'DELISTED_SECURITY' ? (
                              <span className="text-[var(--text-2)]">
                                {asset.price && asset.price > 0 ? `$${asset.price.toFixed(2)}` : 'Unavailable'}
                              </span>
                            ) : asset.price && asset.price > 0 ? (
                              `$${asset.price.toFixed(2)}`
                            ) : (
                              <span className="text-amber-400 font-normal">Unavailable</span>
                            )}
                          </div>
                          <div className="text-[9px] text-[var(--text-muted)] truncate">
                            {formatPriceObservationDate(asset.priceDate, asset.priceBasis)}
                          </div>
                        </div>

                        <div className="text-center">
                          <div className="text-[9px] text-[var(--text-muted)] uppercase tracking-wider">Score</div>
                          <div>
                            {(() => {
                              const scorePres = resolveRadarScorePresentation(
                                asset.confluenceScore,
                                asset.executionStatus === 'DELISTED_SECURITY',
                                asset.confluenceBadgeColor
                              );
                              return (
                                <span className={`font-bold px-1.5 py-0.5 rounded text-xs inline-block ${scorePres.badgeClass}`} title={scorePres.tooltip}>
                                  {scorePres.label}
                                </span>
                              );
                            })()}
                          </div>
                          <div className="text-[9px] text-[var(--text-muted)]">
                            RVOL: <span className="text-cyan-300 font-bold">{asset.rvol || '—'}</span>
                          </div>
                        </div>

                        <div className="text-right">
                          <div className="text-[9px] text-[var(--text-muted)] uppercase tracking-wider">R:R Ratio</div>
                          <div className="font-bold text-emerald-400 text-xs">
                            {asset.riskRewardRatio !== null && asset.riskRewardRatio !== undefined ? `${asset.riskRewardRatio.toFixed(1)}:1` : '—'}
                          </div>
                          <div className="text-[9px] text-[var(--text-2)] truncate" title={asset.vcpStage}>
                            {asset.vcpStage || 'Base Building'}
                          </div>
                        </div>
                      </div>

                      {/* Catalyst Rationale & Learn Hub Links */}
                      {(() => {
                        const cardRationale = resolveRadarCandidateRationale({
                          ticker: asset.ticker,
                          name: asset.name,
                          sector: asset.sector,
                          vcpStage: asset.vcpStage,
                          volumeDryUpPct: asset.volumeDryUpPct,
                          rvol: asset.rvol,
                          confluenceScore: asset.confluenceScore,
                          categories: asset.categories,
                          executionStatus: asset.executionStatus,
                          opportunityExplanation: asset.opportunityExplanation,
                          catalyst: asset.catalyst,
                          riskRewardRatio: asset.riskRewardRatio,
                          verifiedPillarCount: asset.verifiedPillarCount,
                          smartMoneyEvidenceState: asset.smartMoneyEvidenceState,
                          smartMoneyEvidenceSource: asset.smartMoneyEvidenceSource,
                          smartMoneyEvidenceCutoff: asset.smartMoneyEvidenceCutoff,
                          smartMoneyCertifiedFilingsCount: asset.smartMoneyCertifiedFilingsCount,
                          smartMoneyParsedTransactionsCount: asset.smartMoneyParsedTransactionsCount,
                          smartMoneyScoreDriver: asset.smartMoneyScoreDriver,
                          smartMoneyAggregateNetFlowUsd: asset.smartMoneyAggregateNetFlowUsd,
                        });
                        return (
                          <div className="space-y-1.5 pt-1">
                            <p className="text-[11px] text-[var(--text-2)] font-sans leading-relaxed line-clamp-2" title={`${cardRationale.summary} ${cardRationale.technicalContext}`}>
                              {cardRationale.summary}
                            </p>
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="text-[9px] px-1.5 py-0.5 rounded font-mono border bg-[var(--surface-2)] text-[var(--text-muted)] border-[var(--border-subtle)]" title="Pillar verification coverage">
                                {cardRationale.coverageText}
                              </span>
                              {cardRationale.learnLinks.slice(0, 2).map((link, idx) => (
                                <a
                                  key={idx}
                                  href={link.href}
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  title={link.tooltip}
                                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-mono border bg-cyan-950/30 text-cyan-300 border-cyan-800/40 hover:bg-cyan-900/50 hover:text-cyan-200"
                                >
                                  <span>📖</span>
                                  <span>{link.label}</span>
                                </a>
                              ))}
                            </div>
                          </div>
                        );
                      })()}

                      {/* Touch-Friendly Action Row (>= 44px tap targets) */}
                      <div className="flex items-center gap-2 pt-1">
                        {(() => {
                          if (isDelisted || allowed.length === 0) {
                            return (
                              <span className="w-full px-3 py-2.5 min-h-[44px] rounded-xl text-xs font-mono text-zinc-500 bg-zinc-900/80 border border-zinc-800 inline-flex items-center justify-center cursor-not-allowed select-none">
                                {isDelisted ? "Delisted / Inactive" : "Action Unavailable"}
                              </span>
                            );
                          }

                          if (isUnverified) {
                            if (allowed.includes("RESEARCH_PROFILE")) {
                              return (
                                <Link
                                  href={`/?symbol=${asset.ticker}${asset.decisionContextId ? `&contextId=${encodeURIComponent(asset.decisionContextId)}` : ""}`}
                                  onClick={() => trackRadarAssetClick(asset.ticker)}
                                  className="w-full px-3 py-2.5 min-h-[44px] rounded-xl text-xs font-bold font-mono transition-colors inline-flex items-center justify-center border bg-amber-950/40 hover:bg-amber-900/50 text-amber-300 border-amber-800/60"
                                >
                                  Research Profile →
                                </Link>
                              );
                            }
                            return (
                              <span className="w-full px-3 py-2.5 min-h-[44px] rounded-xl text-xs font-mono text-zinc-500 bg-zinc-900/80 border border-zinc-800 inline-flex items-center justify-center cursor-not-allowed select-none">
                                Market Data Unverified
                              </span>
                            );
                          }

                          return (
                            <>
                              <Link
                                href={`/?symbol=${asset.ticker}${asset.decisionContextId ? `&contextId=${encodeURIComponent(asset.decisionContextId)}` : ""}`}
                                onClick={() => trackRadarAssetClick(asset.ticker)}
                                className={`flex-1 px-3 py-2.5 min-h-[44px] rounded-xl text-xs font-bold font-mono transition-colors inline-flex items-center justify-center focus-visible:ring-2 focus-visible:ring-cyan-400 focus-visible:outline-none border ${
                                  isAssetHeld
                                    ? 'bg-indigo-950/80 hover:bg-indigo-600 text-indigo-200 hover:text-white border-indigo-700/80'
                                    : 'bg-[var(--surface-2)] hover:bg-cyan-600 hover:text-white text-cyan-300 border-[var(--border-strong)]'
                                }`}
                              >
                                {isAssetHeld ? "Review Position →" : "Analyze →"}
                              </Link>
                              <Link
                                href={`/setups?ticker=${asset.ticker}`}
                                className="px-3.5 py-2.5 min-h-[44px] rounded-xl bg-[var(--surface-2)] hover:bg-[var(--surface-hover)] text-slate-300 text-xs font-mono font-medium border border-[var(--border-subtle)] inline-flex items-center justify-center shrink-0"
                              >
                                View Plan →
                              </Link>
                            </>
                          );
                        })()}
                      </div>
                    </article>
                  );
                })}
              </div>
            )}
          </div>
        </div>
        )}
      <SynthesisMobileDock activeSymbol={activeCanonicalAsset} />
    </>
  );
}

export default function RadarPage() {
  const [activeCanonicalAsset, setActiveCanonicalAsset] = useState<string | null>(null);
  const [heroAsset, setHeroAsset] = useState<{ ticker: string; decisionContextId?: string } | null>(null);

  return (
    <TerminalShell
      activeHub="radar"
      activeSymbol={activeCanonicalAsset}
    >
      <div className="space-y-4 sm:space-y-6 min-w-0">
        <PageIntro
          hubId="radar"
          title="Market Opportunity Radar"
          purpose="Scan and filter the market universe for momentum and breakout candidates that warrant further analysis."
          badge="Market Discovery"
          symbol={activeCanonicalAsset}
          primaryAction={{
            label: heroAsset ? `Analyze ${heroAsset.ticker} →` : "Explore Radar Assets →",
            href: heroAsset
              ? `/?symbol=${heroAsset.ticker}${heroAsset.decisionContextId ? `&contextId=${encodeURIComponent(heroAsset.decisionContextId)}` : ""}`
              : "#radar-candidates-table",
          }}
          secondaryAction={{
            label: heroAsset ? `Review ${heroAsset.ticker} Setup →` : "Review All Setups →",
            href: heroAsset ? `/setups?symbol=${heroAsset.ticker}` : "/setups",
          }}
        />

        <Suspense fallback={
          <div className="p-8 text-center text-[var(--text-2)] font-mono text-xs animate-pulse">
            ⏳ Scanning multi-factor equity tape and quantitative confluence filters...
          </div>
        }>
          <RadarContent
            onActiveAssetChange={setActiveCanonicalAsset}
            onHeroAssetChange={setHeroAsset}
          />
        </Suspense>
      </div>
    </TerminalShell>
  );
}
