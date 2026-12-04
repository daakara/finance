"use client";
import { useEffect, Suspense } from "react";
import { useRouter, useSearchParams } from "next/navigation";

function ScreenerRedirect() {
  const router = useRouter();
  const searchParams = useSearchParams();

  useEffect(() => {
    const params = new URLSearchParams();
    const q = searchParams.get("q") || searchParams.get("ticker") || searchParams.get("symbol");
    const goal = searchParams.get("goal");
    const universe = searchParams.get("universe");
    if (q && q.trim()) params.set("q", q.trim().toUpperCase());
    if (goal && goal.trim()) params.set("goal", goal.trim());
    if (universe && universe.trim()) params.set("universe", universe.trim());
    const qs = params.toString();
    router.replace(qs ? `/radar/?${qs}` : "/radar/");
  }, [router, searchParams]);

  return (
    <div className="min-h-screen bg-[#0a0e17] flex items-center justify-center text-slate-400 font-mono text-sm">
      <p>Redirecting to Radar…</p>
    </div>
  );
}

export default function RedirectPage() {
  return (
    <Suspense fallback={<div className="min-h-screen bg-[#0a0e17]" />}>
      <ScreenerRedirect />
    </Suspense>
  );
}
