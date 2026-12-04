const PARAMETERIZED_HUB_PATHS = new Set([
  "/",
  "/radar/",
  "/radar",
  "/compare/",
  "/compare",
  "/setups/",
  "/setups",
  "/portfolio/",
  "/portfolio",
]);

/**
 * Emits crawlable `X-Robots-Tag: noindex, follow` at the Cloudflare Pages edge
 * for parameterized hub URLs (ignoring UI-only `?mode=...` params) so non-JS
 * crawlers also observe the directive before client hydration.
 */
export const onRequest = async (context: {
  request: Request;
  next: () => Promise<Response>;
}): Promise<Response> => {
  const response = await context.next();
  const method = context.request.method.toUpperCase();
  if (method !== "GET" && method !== "HEAD") return response;

  const url = new URL(context.request.url);
  if (!PARAMETERIZED_HUB_PATHS.has(url.pathname)) return response;

  const hasNonModeQuery = Array.from(url.searchParams.keys()).some(
    (k) => k.toLowerCase() !== "mode"
  );
  if (!hasNonModeQuery || response.status !== 200) return response;

  const headers = new Headers(response.headers);
  headers.set("X-Robots-Tag", "noindex, follow");
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
};
