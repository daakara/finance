"use client";

import { useEffect } from "react";
import { usePathname, useSearchParams } from "next/navigation";

const PARAMETERIZED_HUB_PATHS = new Set(["/", "/radar/", "/radar", "/compare/", "/compare", "/setups/", "/setups", "/portfolio/", "/portfolio"]);

/**
 * Marks parameterized hub views (e.g. /?symbol=..., /radar/?q=..., /compare/?a=...)
 * as crawlable noindex, follow while leaving canonical static routes indexable.
 */
export function ParameterizedNoindexGuard() {
  const pathname = usePathname() || "/";
  const searchParams = useSearchParams();
  // Ignore UI-only experience mode param (?mode=standard) appended on hydration
  const hasQuery = Boolean(
    searchParams && Array.from(searchParams.keys()).some((k) => k.toLowerCase() !== "mode")
  );

  useEffect(() => {
    if (typeof document === "undefined") return;
    if (!PARAMETERIZED_HUB_PATHS.has(pathname)) return;

    const existing = document.querySelector('meta[name="robots"][data-arx-param-guard="1"]');
    if (hasQuery) {
      if (!existing) {
        const meta = document.createElement("meta");
        meta.name = "robots";
        meta.content = "noindex, follow";
        meta.setAttribute("data-arx-param-guard", "1");
        document.head.appendChild(meta);
      }
    } else if (existing) {
      existing.remove();
    }
  }, [pathname, hasQuery]);

  return null;
}
