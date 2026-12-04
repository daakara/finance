import { getAllMasterTickers } from "./masterCatalog";
import { SHARED_WATCHLIST_ITEMS } from "./constants";
import { ODP05_COHORT_SYMBOLS, PUBLISHED_WATCH_SYMBOLS } from "./opportunityDossiers";

let cachedCanonicalTickers: Set<string> | null = null;

/**
 * Returns the set of uppercase ticker symbols that have a static canonical /stock/{ticker}/ page.
 */
export function getCanonicalStockTickers(): Set<string> {
  if (cachedCanonicalTickers) return cachedCanonicalTickers;
  const tickers = new Set<string>();
  for (const t of getAllMasterTickers()) tickers.add(t.toUpperCase());
  for (const item of SHARED_WATCHLIST_ITEMS) tickers.add(item.symbol.toUpperCase());
  for (const s of ODP05_COHORT_SYMBOLS) tickers.add(s.toUpperCase());
  for (const s of PUBLISHED_WATCH_SYMBOLS) tickers.add(s.toUpperCase());
  cachedCanonicalTickers = tickers;
  return tickers;
}

/**
 * Returns the canonical /stock/{ticker}/ path for assets with static pages when no
 * terminal-only query context (such as ownership=OWNED or decisionContextId) is needed.
 */
export function getAssetDestinationHref(symbol: string, querySuffix?: string): string {
  const clean = (symbol || "").trim().toUpperCase();
  if (!clean) return "/";
  if (!querySuffix && getCanonicalStockTickers().has(clean)) {
    return `/stock/${encodeURIComponent(clean.toLowerCase())}/`;
  }
  return `/?symbol=${encodeURIComponent(clean)}${querySuffix ? `&${querySuffix}` : ""}`;
}
