import fs from "node:fs";
import path from "node:path";
import { describe, it, expect } from "vitest";
import { getAssetDestinationHref, getCanonicalStockTickers } from "../canonicalRoutes";
import { onRequest as edgeSeoMiddleware } from "../../functions/_middleware";

describe("Technical SEO Redirects, Canonical Routing & Indexing Policy", () => {
  it("redirects /screener and /screener/ directly to /radar/ with 301 (no 2-hop chain)", () => {
    const redirectsPath = path.resolve(process.cwd(), "public/_redirects");
    const content = fs.readFileSync(redirectsPath, "utf8");
    expect(content).toMatch(/^\/screener\s+\/radar\/\s+301$/m);
    expect(content).toMatch(/^\/screener\/\s+\/radar\/\s+301$/m);
  });

  it("routes canonical catalog tickers to /stock/{ticker}/ and preserves intentional deep links", () => {
    const tickers = getCanonicalStockTickers();
    expect(tickers.has("AAPL")).toBe(true);
    expect(tickers.has("NVDA")).toBe(true);

    expect(getAssetDestinationHref("AAPL")).toBe("/stock/aapl/");
    expect(getAssetDestinationHref("nvda")).toBe("/stock/nvda/");
    expect(getAssetDestinationHref("AAPL", "ownership=OWNED")).toBe("/?symbol=AAPL&ownership=OWNED");
    expect(getAssetDestinationHref("UNKNOWN_TICKER_XYZ")).toBe("/?symbol=UNKNOWN_TICKER_XYZ");
  });

  it("does not apply a blanket query-string disallow in robots.txt and keeps private routes blocked", () => {
    const robotsPath = path.resolve(process.cwd(), "public/robots.txt");
    const content = fs.readFileSync(robotsPath, "utf8");
    expect(content).not.toMatch(/^Disallow:\s*\/?\*\?/m);
    expect(content).toMatch(/^Disallow:\s*\/api\/$/m);
    expect(content).toMatch(/^Disallow:\s*\/workbench\/$/m);
    expect(content).toMatch(/^Disallow:\s*\/me$/m);
  });

  it("emits edge X-Robots-Tag: noindex, follow only on non-mode parameterized hub URLs", async () => {
    const next = async () => new Response("ok", { status: 200 });

    const cleanRes = await edgeSeoMiddleware({
      request: new Request("https://www.arxterminal.com/radar/"),
      next,
    });
    expect(cleanRes.headers.get("X-Robots-Tag")).toBeNull();

    const modeOnlyRes = await edgeSeoMiddleware({
      request: new Request("https://www.arxterminal.com/radar/?mode=standard"),
      next,
    });
    expect(modeOnlyRes.headers.get("X-Robots-Tag")).toBeNull();

    const paramRadarRes = await edgeSeoMiddleware({
      request: new Request("https://www.arxterminal.com/radar/?q=ARM"),
      next,
    });
    expect(paramRadarRes.headers.get("X-Robots-Tag")).toBe("noindex, follow");

    const paramHomeRes = await edgeSeoMiddleware({
      request: new Request("https://www.arxterminal.com/?symbol=AAPL&ownership=OWNED"),
      next,
    });
    expect(paramHomeRes.headers.get("X-Robots-Tag")).toBe("noindex, follow");
  });
});
