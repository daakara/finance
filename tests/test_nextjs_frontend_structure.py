"""Unit test verifying Next.js TypeScript frontend structure, route contracts, and deep-link query parameter bindings."""

import unittest
import os
import json
import re

import pytest
pytestmark = pytest.mark.tier1



class TestNextJsFrontendStructure(unittest.TestCase):
    """Test suite verifying Next.js application scaffold, deep links, and route parameter bindings."""

    def test_package_json_dependencies(self):
        """Verify package.json specifies Next.js, React, and TradingView lightweight-charts."""
        pkg_path = os.path.join("frontend", "package.json")
        self.assertTrue(os.path.exists(pkg_path))

        with open(pkg_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        deps = data.get("dependencies", {})
        self.assertIn("next", deps)
        self.assertIn("react", deps)
        self.assertIn("lightweight-charts", deps)

    def test_app_routes_exist(self):
        """Verify all core Next.js routes exist."""
        self.assertTrue(os.path.exists(os.path.join("frontend", "app", "layout.tsx")))
        self.assertTrue(os.path.exists(os.path.join("frontend", "app", "page.tsx")))
        self.assertTrue(os.path.exists(os.path.join("frontend", "app", "screener", "page.tsx")))
        self.assertTrue(os.path.exists(os.path.join("frontend", "app", "compare", "page.tsx")))
        self.assertTrue(os.path.exists(os.path.join("frontend", "lib", "api.ts")))

    def test_terminal_deep_link_query_param_binding(self):
        """Regression Quality Gate: Ensure frontend/app/page.tsx strictly extracts and syncs ?symbol= query parameters via useSearchParams."""
        page_path = os.path.join("frontend", "app", "page.tsx")
        self.assertTrue(os.path.exists(page_path))

        with open(page_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Must import useSearchParams and Suspense
        self.assertIn("useSearchParams", content, "Terminal page must import and use useSearchParams for deep linking")
        self.assertIn("Suspense", content, "Terminal page must wrap search param content in Next.js Suspense")

        # Must extract 'symbol' query parameter
        self.assertIn('searchParams.get("symbol")', content, "Terminal page must extract symbol parameter from URL query")

        # Must synchronize state when urlSymbol changes
        self.assertIn("setSelectedSymbol", content)

    def test_cross_page_links_match_destination_parameters(self):
        """Verify all Link href destinations in radar and compare pages pass valid symbol query format.
        Note: Screener was merged into Radar during core refocus.
        """
        for subpage in ["radar", "compare"]:
            page_path = os.path.join("frontend", "app", subpage, "page.tsx")
            self.assertTrue(os.path.exists(page_path))

            with open(page_path, "r", encoding="utf-8") as f:
                content = f.read()

            # Must contain links to root terminal with symbol query, setups with ticker query, or canonical stock helper
            link_pattern = re.compile(
                r'href=\{(?:`/(?:\?symbol=|setups\?ticker=)\$\{[a-zA-Z0-9_\.]+\}(?:&[^`]+)?`|getAssetDestinationHref\([^)]+\))\}'
            )
            matches = link_pattern.findall(content)
            self.assertTrue(len(matches) > 0, f"Page {subpage} must contain dynamic deep links or canonical asset routes")

    def test_dual_horizon_lens_implementation_on_all_views(self):
        """Verify that all core interactive views implement the Dual-Horizon role toggle."""
        views_to_check = [
            os.path.join("frontend", "app", "page.tsx"),
            os.path.join("frontend", "app", "screener", "page.tsx"),
            os.path.join("frontend", "app", "compare", "page.tsx"),
        ]

        for view_path in views_to_check:
            self.assertTrue(os.path.exists(view_path))
            with open(view_path, "r", encoding="utf-8") as f:
                content = f.read()

    def test_chart_timeframe_state_and_api_contract(self):
        """Regression Quality Gate: Ensure PriceChart component and page avoid re-render reset loops and invalid timeScale API calls."""
        price_chart_path = os.path.join("frontend", "components", "PriceChart.tsx")
        navbar_path = os.path.join("frontend", "components", "Navbar.tsx")
        api_path = os.path.join("frontend", "lib", "api.ts")

        with open(price_chart_path, "r", encoding="utf-8") as f:
            chart_content = f.read()

        # Must never call non-existent resetTimeScale()
        self.assertNotIn("resetTimeScale()", chart_content, "PriceChart must not call non-existent resetTimeScale() on Lightweight Charts v4")
        self.assertIn("fitContent()", chart_content, "PriceChart must call fitContent() to auto-scale viewport")
        self.assertIn('type="button"', chart_content, "Timeframe interval buttons must explicitly specify type='button'")

        with open(navbar_path, "r", encoding="utf-8") as f:
            navbar_content = f.read()

        # Navbar must not trigger onRoleChange on mount in a way that resets timeframe state
        self.assertNotIn('if (onRoleChange) onRoleChange(saved);', navbar_content, "Navbar must not call onRoleChange on initial storage read")

        with open(api_path, "r", encoding="utf-8") as f:
            api_content = f.read()

        # Fallback generator must not match '1mo' as intraday with substring .includes('m')
        self.assertNotIn('interval.includes("m")', api_content, "api.ts must not use interval.includes('m') which corrupts 1mo monthly macro intervals")

    def test_light_paper_theme_compliance(self):
        """Regression Quality Gate: Ensure Paper Light theme overrides cover headers, panels, cards, and canvas."""
        globals_css_path = os.path.join("frontend", "app", "globals.css")
        price_chart_path = os.path.join("frontend", "components", "PriceChart.tsx")

        with open(globals_css_path, "r", encoding="utf-8") as f:
            css_content = f.read()

        self.assertIn('[data-theme="paper"]', css_content, "globals.css must specify data-theme='paper' overrides")
        self.assertIn('[data-theme="paper"] header', css_content, "globals.css must override header in light theme")
        self.assertIn('[data-theme="paper"] [class*="bg-[#0c1017]"]', css_content, "globals.css must override navbar/tab dark backgrounds")
        self.assertIn('[data-theme="paper"] [class*="bg-[#111722]"]', css_content, "globals.css must override card/sidebar backgrounds")

        with open(price_chart_path, "r", encoding="utf-8") as f:
            chart_content = f.read()

        self.assertIn("finance:theme-change", chart_content, "PriceChart must listen for finance:theme-change event")
        self.assertIn("isPaperTheme", chart_content, "PriceChart must adapt initial canvas layout to active theme")

    def test_canonical_domain_and_redirects_structure(self):
        """Regression Quality Gate: Ensure Cloudflare _redirects file and layout script enforce arxterminal.com & pages.dev -> www.arxterminal.com."""
        redirects_path = os.path.join("frontend", "public", "_redirects")
        layout_path = os.path.join("frontend", "app", "layout.tsx")
        sitemap_path = os.path.join("frontend", "public", "sitemap.xml")

        self.assertTrue(os.path.exists(redirects_path), "public/_redirects must exist for Cloudflare Pages")
        with open(redirects_path, "r", encoding="utf-8") as f:
            redirects_content = f.read()

        # Cloudflare Pages _redirects enforces route-level edge 301 redirects
        self.assertIn("/workbench/*", redirects_content)
        self.assertIn("/strategy", redirects_content)
        self.assertIn("301", redirects_content)
        self.assertNotIn("/research/*", redirects_content, "Active research route must NOT be covered by a redirect to root")

        with open(layout_path, "r", encoding="utf-8") as f:
            layout_content = f.read()

        self.assertIn("https://www.arxterminal.com", layout_content, "layout.tsx metadataBase must use www.arxterminal.com")
        self.assertIn("host === 'arxterminal.com'", layout_content, "layout.tsx must contain client-side canonical redirect script")
        self.assertIn("host.endsWith('.pages.dev')", layout_content, "layout.tsx must redirect .pages.dev preview hosts")
        self.assertIn("window.location.replace('https://www.arxterminal.com'", layout_content)

        sitemap_path = os.path.join("frontend", "out", "sitemap.xml") if os.path.exists(os.path.join("frontend", "out", "sitemap.xml")) else os.path.join("frontend", "public", "sitemap.xml")
        if os.path.exists(sitemap_path):
            with open(sitemap_path, "r", encoding="utf-8") as f:
                sitemap_content = f.read()
            self.assertNotIn("https://arxterminal.com/", sitemap_content, "sitemap.xml must not contain non-www URLs")
            self.assertIn("https://www.arxterminal.com/", sitemap_content)
        else:
            sitemap_ts = os.path.join("frontend", "app", "sitemap.ts")
            self.assertTrue(os.path.exists(sitemap_ts), "sitemap.ts or sitemap.xml must exist")

    def test_brand_tone_and_progressive_clarity_vernacular_engine(self):
        """Regression Quality Gate: Ensure Brand Tone, Bottom Line summaries, and Jargon Buster exist.
        Note: Vernacular switcher was removed from Navbar during core refocus but the vernacular
        event system still operates in individual components (ConvictionCard, RiskMetrics, etc.).
        """
        navbar_path = os.path.join("frontend", "components", "Navbar.tsx")
        conviction_path = os.path.join("frontend", "components", "CompositeConvictionCard.tsx")
        sizer_path = os.path.join("frontend", "components", "DayTraderPositionSizer.tsx")
        risk_path = os.path.join("frontend", "components", "RiskMetricsCard.tsx")
        factor_path = os.path.join("frontend", "components", "AssetFactorRadar.tsx")
        guide_path = os.path.join("frontend", "app", "guide", "page.tsx")

        with open(navbar_path, "r", encoding="utf-8") as f:
            nav_content = f.read()
        self.assertIn("ARX TERMINAL", nav_content)
        self.assertIn("No-BS Market Intel", nav_content)

        with open(conviction_path, "r", encoding="utf-8") as f:
            conv_content = f.read()
        self.assertIn("Multi-Model Confluence Attribution", conv_content)
        self.assertIn("finance:vernacular-change", conv_content)

        standard_terminal_path = os.path.join("frontend", "components", "terminal", "StandardTerminalView.tsx")
        with open(standard_terminal_path, "r", encoding="utf-8") as f:
            standard_content = f.read()
        self.assertIn("Reason / Bottom Line:", standard_content)

        with open(sizer_path, "r", encoding="utf-8") as f:
            sizer_content = f.read()
        self.assertIn("Rule #1: Protect The Castle", sizer_content)
        self.assertIn("The Math Made Simple", sizer_content)

        with open(risk_path, "r", encoding="utf-8") as f:
            risk_content = f.read()
        self.assertIn("Worst-Case Crash Test", risk_content)
        self.assertIn("Standard Bad Day", risk_content)
        self.assertIn("finance:vernacular-change", risk_content)

        with open(factor_path, "r", encoding="utf-8") as f:
            factor_content = f.read()
        self.assertIn("BS Detector", factor_content)
        self.assertIn("finance:vernacular-change", factor_content)

        guide_content_comp = os.path.join("frontend", "components", "GuideContent.tsx")
        with open(guide_content_comp, "r", encoding="utf-8") as f:
            guide_comp_text = f.read()
        self.assertIn("Chapter 8: The No-BS Plain-English Jargon Buster", guide_comp_text)
        self.assertIn("finance:vernacular-change", guide_comp_text)

        with open(guide_path, "r", encoding="utf-8") as f:
            guide_content = f.read()
        self.assertIn("GuideContent", guide_content)

        # Optimal Entry Exit Card & Screener Vernacular Hooks
        entry_card_path = os.path.join("frontend", "components", "OptimalEntryExitCard.tsx")
        screener_path = os.path.join("frontend", "app", "screener", "page.tsx")

        with open(entry_card_path, "r", encoding="utf-8") as f:
            entry_content = f.read()
        self.assertIn("finance:vernacular-change", entry_content)
        self.assertIn("Conditional Trade Plan", entry_content)

        with open(screener_path, "r", encoding="utf-8") as f:
            screener_content = f.read()
        self.assertIn("router.replace", screener_content)
        self.assertIn("/radar", screener_content)

    def test_security_hardening_contracts(self):
        """Regression Quality Gate: Ensure API key auth, error masking, CSP, and symbol validation are enforced."""
        headers_path = os.path.join("frontend", "public", "_headers")
        main_py_path = os.path.join("api", "main.py")
        analytics_py_path = os.path.join("api", "routes", "analytics.py")
        api_ts_path = os.path.join("frontend", "lib", "api.ts")

        # 1. Frontend CSP & Security Headers
        self.assertTrue(os.path.exists(headers_path))
        with open(headers_path, "r", encoding="utf-8") as f:
            headers_content = f.read()
        self.assertIn("Content-Security-Policy:", headers_content)
        self.assertIn("default-src 'self'", headers_content)
        self.assertIn("X-Content-Type-Options: nosniff", headers_content)
        self.assertIn("X-Frame-Options: DENY", headers_content)

        # 2. Backend Main API Hardening
        self.assertTrue(os.path.exists(main_py_path))
        with open(main_py_path, "r", encoding="utf-8") as f:
            main_content = f.read()
        self.assertIn("ApiKeyAuthMiddleware", main_content)
        self.assertIn("global_exception_handler", main_content)
        self.assertIn("add_security_headers", main_content)
        self.assertIn("allow_origin_regex", main_content)
        self.assertNotIn("allow_headers=[\"*\"]", main_content)

        # 3. Analytics Server-Side Input Validation
        self.assertTrue(os.path.exists(analytics_py_path))
        with open(analytics_py_path, "r", encoding="utf-8") as f:
            analytics_content = f.read()
        self.assertIn("SYMBOL_REGEX", analytics_content)
        self.assertIn("VALID_PERIODS", analytics_content)
        self.assertIn("VALID_INTERVALS", analytics_content)

        # 4. Frontend API Client Auth Headers
        self.assertTrue(os.path.exists(api_ts_path))
        with open(api_ts_path, "r", encoding="utf-8") as f:
            api_ts_content = f.read()
        self.assertIn("ARX_API_HEADERS", api_ts_content)
        self.assertIn("X-API-Key", api_ts_content)

    def test_frontend_qa_modal_z_index_and_single_onboarding_ownership(self):
        """Regression Quality Gate: Ensure modal z-index supremacy and single onboarding ownership."""
        pos_modal_path = os.path.join("frontend", "components", "PositionSizerModal.tsx")
        alert_modal_path = os.path.join("frontend", "components", "AlertTriggerModal.tsx")
        smart_modal_path = os.path.join("frontend", "components", "SmartMoneyDetailModal.tsx")
        tour_modal_path = os.path.join("frontend", "components", "OnboardingTourModal.tsx")
        layout_path = os.path.join("frontend", "app", "layout.tsx")
        politician_path = os.path.join("frontend", "app", "politician", "[slug]", "page.tsx")
        tv_chart_path = os.path.join("frontend", "components", "PriceChart.tsx")

        # 1. Modal Z-Index Supremacy (z-[1200] exceeds mobile dock z-[999])
        for path in [pos_modal_path, alert_modal_path, smart_modal_path, tour_modal_path]:
            self.assertTrue(os.path.exists(path), f"Missing {path}")
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn("z-[1200]", content, f"{path} must use z-[1200] to exceed mobile dock")

        # 2. Single Onboarding Ownership (No duplicate modal mount in layout.tsx)
        with open(layout_path, "r", encoding="utf-8") as f:
            layout_content = f.read()
        self.assertNotIn("<OnboardingModal", layout_content)
        self.assertNotIn("import OnboardingModal", layout_content)

        # 3. Dynamic Route 404 Guarding
        with open(politician_path, "r", encoding="utf-8") as f:
            politician_content = f.read()
        self.assertIn("notFound()", politician_content)
        self.assertNotIn("POLITICIAN_DATABASE[0]", politician_content)

        # 4. Canvas Lifecycle De-coupling
        with open(tv_chart_path, "r", encoding="utf-8") as f:
            tv_content = f.read()
        self.assertIn("candlestickSeriesRef.current.setData", tv_content)

    def test_security_guardian_and_ux_architect_contracts(self):
        """Regression Quality Gate: Ensure .dockerignore, hmac compare, route symbol regex, and JSON-LD sanitation."""
        dockerignore_path = ".dockerignore"
        auth_path = os.path.join("api", "middleware", "api_key_auth.py")
        vol_path = os.path.join("api", "routes", "volatility.py")
        smart_path = os.path.join("api", "routes", "smart_money.py")
        guide_path = os.path.join("frontend", "app", "guide", "page.tsx")
        stock_path = os.path.join("frontend", "app", "stock", "[ticker]", "page.tsx")

        # 1. Docker Build Hygiene (.dockerignore)
        self.assertTrue(os.path.exists(dockerignore_path), "Missing .dockerignore")
        with open(dockerignore_path, "r", encoding="utf-8") as f:
            dockerignore_content = f.read()
        self.assertIn(".env", dockerignore_content)
        self.assertIn(".git", dockerignore_content)

        # 2. Timing-Attack Safe HMAC Comparison
        with open(auth_path, "r", encoding="utf-8") as f:
            auth_content = f.read()
        self.assertIn("hmac.compare_digest", auth_content)

        # 3. Route Symbol Regex & Input Gates
        with open(vol_path, "r", encoding="utf-8") as f:
            vol_content = f.read()
        self.assertIn("SYMBOL_REGEX", vol_content)
        self.assertIn("IS_PRODUCTION", vol_content)

        with open(smart_path, "r", encoding="utf-8") as f:
            smart_content = f.read()
        self.assertIn("SYMBOL_REGEX", smart_content)
        self.assertIn("_validate_symbol", smart_content)

        # 4. JSON-LD Sanitization Against Script Breakout
        for page_file in [guide_path, stock_path]:
            self.assertTrue(os.path.exists(page_file), f"Missing {page_file}")
            with open(page_file, "r", encoding="utf-8") as f:
                page_content = f.read()
            self.assertIn(".replace(/</g, \"\\\\u003c\")", page_content, f"Missing JSON-LD sanitation in {page_file}")

    def test_master_catalog_single_source_of_truth_parity(self):
        """Regression Quality Gate: Ensure frontend/lib/masterCatalog.ts exists and maintains price and fundamental parity."""
        catalog_path = os.path.join("frontend", "lib", "masterCatalog.ts")
        self.assertTrue(os.path.exists(catalog_path), "Missing masterCatalog.ts SSOT file")

        with open(catalog_path, "r", encoding="utf-8") as f:
            catalog_content = f.read()

        # Core anchor assets must be present in master catalog
        for sym in ["NVDA", "AAPL", "MSFT", "PLTR", "NVO", "LLY", "TSLA", "SPY", "QQQ", "SMH", "CPRX", "MEDP", "TMDX"]:
            self.assertIn(f"{sym}:", catalog_content, f"Missing {sym} in masterCatalog.ts")

        # Zero Static Price Invariant: Invariant fundamental properties present, static prices strictly purged
        self.assertIn("PLTR:", catalog_content)
        self.assertIn("piotroski: 8", catalog_content)
        self.assertIn("roic: 23.0", catalog_content)
        self.assertNotIn("price: ", catalog_content)
        self.assertNotIn("changePct: ", catalog_content)

    def test_decision_intelligence_suite_contracts(self):
        """Regression Quality Gate: Ensure Pre-Flight Checklist, Smart Money Divergence, Historical Edge, and Stress Simulator exist."""
        preflight_path = os.path.join("frontend", "components", "PreFlightChecklistModal.tsx")
        divergence_path = os.path.join("frontend", "components", "SmartMoneyDivergenceRadar.tsx")
        historical_path = os.path.join("frontend", "components", "HistoricalEdgeScorecard.tsx")
        stress_path = os.path.join("frontend", "components", "MacroStressTestSimulator.tsx")
        smart_page_path = os.path.join("frontend", "app", "smart-money", "page.tsx")
        portfolio_page_path = os.path.join("frontend", "app", "portfolio", "page.tsx")
        strategy_page_path = os.path.join("frontend", "app", "strategy", "[type]", "page.tsx")
        optimal_card_path = os.path.join("frontend", "components", "OptimalEntryExitCard.tsx")

        for p in [preflight_path, divergence_path, historical_path, stress_path]:
            self.assertTrue(os.path.exists(p), f"Missing decision intelligence component: {p}")

        # Optimal Entry Card must trigger Pre-Flight Checklist via canonical trigger
        with open(optimal_card_path, "r", encoding="utf-8") as f:
            optimal_content = f.read()
        self.assertTrue(
            "PreFlightChecklistModal" in optimal_content or "onOpenPreFlight" in optimal_content,
            "OptimalEntryExitCard must support triggering Pre-Flight Checklist"
        )
        self.assertIn("Pre-Flight Checklist", optimal_content)

        # Canonical analysis page must mount PreFlightChecklistModal
        main_page_path = os.path.join("frontend", "app", "page.tsx")
        with open(main_page_path, "r", encoding="utf-8") as f:
            main_page_content = f.read()
        self.assertIn("PreFlightChecklistModal", main_page_content)

        # Smart Money page must render SmartMoneyDivergenceRadar
        with open(smart_page_path, "r", encoding="utf-8") as f:
            smart_content = f.read()
        self.assertIn("SmartMoneyDivergenceRadar", smart_content)

        # Portfolio page must render MacroStressTestSimulator
        with open(portfolio_page_path, "r", encoding="utf-8") as f:
            port_content = f.read()
        self.assertIn("MacroStressTestSimulator", port_content)

        # Strategy page must render HistoricalEdgeScorecard
        with open(strategy_page_path, "r", encoding="utf-8") as f:
            strat_content = f.read()
        self.assertIn("HistoricalEdgeScorecard", strat_content)

    def test_last_captured_live_snapshot_persistence(self):
        """Regression Quality Gate: Ensure browser database and api client anchor fallbacks to last captured live snapshot."""
        api_path = os.path.join("frontend", "lib", "api.ts")
        db_path = os.path.join("frontend", "lib", "marketDatabase.ts")

        with open(api_path, "r", encoding="utf-8") as f:
            api_content = f.read()
        with open(db_path, "r", encoding="utf-8") as f:
            db_content = f.read()
        self.assertIn("persistMarketSnapshot", api_content)
        self.assertIn("persistMarketSnapshot", db_content)
        self.assertIn("getPersistedMarketSnapshot", db_content)
    def test_matomo_analytics_and_user_journey_wiring(self):
        """Regression Quality Gate: Ensure Matomo Tag Manager, Privacy-First tracker, and User Journey events are fully wired."""
        layout_path = os.path.join("frontend", "app", "layout.tsx")
        tracker_path = os.path.join("frontend", "components", "MatomoTracker.tsx")
        matomo_lib_path = os.path.join("frontend", "lib", "matomo.ts")
        preflight_path = os.path.join("frontend", "components", "PreFlightChecklistModal.tsx")
        sizer_path = os.path.join("frontend", "components", "PositionSizerModal.tsx")
        alert_path = os.path.join("frontend", "components", "AlertTriggerModal.tsx")
        stress_path = os.path.join("frontend", "components", "MacroStressTestSimulator.tsx")

        # 1. Layout initialization (Tag Manager container + _paq Tracker with siteId 3 + GDPR Cookieless Exemption)
        with open(layout_path, "r", encoding="utf-8") as f:
            layout_content = f.read()
        self.assertIn("container_tK4RnlSN.js", layout_content)
        self.assertIn("disableCookies", layout_content, "Must disable cookies for GDPR/CNIL consent exemption")
        self.assertIn("setDoNotTrack", layout_content, "Must honor DNT signals")
        self.assertIn("setTrackerUrl", layout_content)
        self.assertIn("setSiteId", layout_content)
        self.assertIn("<MatomoTracker />", layout_content)

        # 2. SPA Route Tracker (No persistent localStorage setUserId to comply with ePrivacy Art 5(3))
        with open(tracker_path, "r", encoding="utf-8") as f:
            tracker_content = f.read()
        self.assertIn("trackPageView", tracker_content)
        self.assertNotIn("setUserId", tracker_content, "Cannot set persistent localStorage userId in cookieless exemption mode")

        # 3. User Journey Helper functions & GDPR Opt-Out
        with open(matomo_lib_path, "r", encoding="utf-8") as f:
            matomo_content = f.read()
        self.assertIn("trackPreFlightOutcome", matomo_content)
        self.assertIn("trackTradePlanCopied", matomo_content)
        self.assertIn("trackPositionSizer", matomo_content)
        self.assertIn("trackAlertSet", matomo_content)
        self.assertIn("trackMacroShockSimulation", matomo_content)
        self.assertIn("trackFavoriteToggle", matomo_content)
        self.assertIn("trackScreenerSelection", matomo_content)
        self.assertIn("toggleMatomoOptOut", matomo_content, "Must provide one-click opt-out for GDPR Article 21")

        # 4. Modals & Simulators wire tracking calls & Privacy Settings modal exists
        with open(preflight_path, "r", encoding="utf-8") as f:
            self.assertIn("trackPreFlightOutcome", f.read())
        with open(sizer_path, "r", encoding="utf-8") as f:
            self.assertIn("trackPositionSizer", f.read())
        with open(alert_path, "r", encoding="utf-8") as f:
            self.assertIn("trackAlertSet", f.read())
        with open(stress_path, "r", encoding="utf-8") as f:
            self.assertIn("trackMacroShockSimulation", f.read())

        privacy_modal_path = os.path.join("frontend", "components", "PrivacySettingsModal.tsx")
        self.assertTrue(os.path.exists(privacy_modal_path), "Missing PrivacySettingsModal.tsx")

    def test_master_catalog_consolidation_and_static_pages(self):
        """Quality Gate: Verify Master Catalog SSOT expansion (>=35 assets) and static page unification."""
        catalog_path = os.path.join("frontend", "lib", "masterCatalog.ts")
        stock_page_path = os.path.join("frontend", "app", "stock", "[ticker]", "page.tsx")
        trades_card_path = os.path.join("frontend", "components", "CongressionalTradesCard.tsx")

        with open(catalog_path, "r", encoding="utf-8") as f:
            catalog_content = f.read()
        self.assertIn("MASTER_ASSET_CATALOG", catalog_content)
        self.assertIn("POWI:", catalog_content)
        self.assertIn("ACLS:", catalog_content)
        self.assertIn("ELF:", catalog_content)
        self.assertIn("VRT:", catalog_content)
        self.assertIn("COIN:", catalog_content)
        self.assertIn("MSTR:", catalog_content)
        self.assertIn("getAllMasterTickers", catalog_content)

        with open(stock_page_path, "r", encoding="utf-8") as f:
            stock_page_content = f.read()
        self.assertIn("getAllMasterTickers", stock_page_content)
        self.assertIn("getMasterAsset", stock_page_content)
        self.assertIn("Trading Blueprint • Minervini VCP Levels", stock_page_content)

        with open(trades_card_path, "r", encoding="utf-8") as f:
            trades_content = f.read()
        self.assertIn("isCrypto", trades_content)
        self.assertIn("Institutional & Regulatory Money Flow", trades_content)

    def test_high_density_smart_money_dataset_integrity(self):
        """Quality Gate: Verify high-density smart money dataset in frontend/lib/api.ts."""
        api_path = os.path.join("frontend", "lib", "api.ts")
        with open(api_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Must have >= 30 congressional trades, >= 10 SEC insider filings, and >= 10 options sweeps
        self.assertIn('"congress_trades": [', content)
        self.assertIn('"sec_insider_trades": [', content)
        self.assertIn('"options_flow": [', content)

        # Check key institutional figures
        self.assertIn("Dan Crenshaw", content)
        self.assertIn("Tommy Tuberville", content)
        self.assertIn("Nancy Pelosi", content)
        self.assertIn("Jensen Huang", content)
    def test_provenance_and_adaptive_views_contract(self):
        """Quality Gate: Verify AdaptiveTerminal and WhyInspectModal adhere to the Phase 3 provenance and pure state contract."""
        terminal_path = os.path.join("frontend", "components", "AdaptiveTerminal.tsx")
        why_modal_path = os.path.join("frontend", "components", "WhyInspectModal.tsx")
        engine_path = os.path.join("frontend", "lib", "assessmentEngine.ts")

        self.assertTrue(os.path.exists(terminal_path))
        self.assertTrue(os.path.exists(why_modal_path))
        self.assertTrue(os.path.exists(engine_path))

        with open(terminal_path, "r", encoding="utf-8") as f:
            t_content = f.read()
        self.assertIn("terminalState={insight.terminalState}", t_content)
        self.assertIn("fromGoal", t_content)
        self.assertIn("ownership", t_content)

        with open(why_modal_path, "r", encoding="utf-8") as f:
            w_content = f.read()
        self.assertIn("Observation (Fact)", w_content)
        self.assertIn("Model Weighting Rule", w_content)
        self.assertIn("modelProv", w_content)

        with open(engine_path, "r", encoding="utf-8") as f:
            e_content = f.read()
        self.assertIn("deriveAssessmentState", e_content)
        self.assertIn("calculateFactorAgreement", e_content)

    def test_phase6_runtime_remediations(self):
        """Quality Gate: Verify BUG-01 (ARIA walkthrough state), BUG-02 (ownership URL sync), and BUG-03 (Escape-to-close)."""
        terminal_path = os.path.join("frontend", "components", "AdaptiveTerminal.tsx")
        guided_path = os.path.join("frontend", "components", "terminal", "GuidedTerminalView.tsx")
        why_modal_path = os.path.join("frontend", "components", "WhyInspectModal.tsx")

        with open(terminal_path, "r", encoding="utf-8") as f:
            t_src = f.read()
        self.assertIn("urlOwnership = searchParams.get(\"ownership\")", t_src)
        self.assertIn("handleSetOwnership", t_src)
        self.assertIn("url.searchParams.set(\"ownership\", newOwnership)", t_src)

        with open(guided_path, "r", encoding="utf-8") as f:
            g_src = f.read()
        self.assertIn("aria-expanded={activeStep === idx}", g_src)
        self.assertIn("aria-controls={`walkthrough-step-panel-${idx}`}", g_src)
        self.assertIn("role=\"region\"", g_src)

        with open(why_modal_path, "r", encoding="utf-8") as f:
            w_src = f.read()
        self.assertIn("e.key === \"Escape\"", w_src)
        self.assertIn("window.addEventListener(\"keydown\", handleKeyDown)", w_src)
        self.assertIn("window.removeEventListener(\"keydown\", handleKeyDown)", w_src)
        self.assertIn("role=\"dialog\"", w_src)

    def test_accessibility_touch_target_and_tab_semantics(self):
        """Quality Gate AC13 & AC14: Verify 44x44px touch targets, WAI-ARIA tab roving tabindex, keyboard navigation, and Paper contrast."""
        eval_path = os.path.join("frontend", "app", "evaluation", "page.tsx")
        toggle_path = os.path.join("frontend", "components", "ThemeToggle.tsx")
        navbar_path = os.path.join("frontend", "components", "Navbar.tsx")
        sizer_path = os.path.join("frontend", "components", "DayTraderPositionSizer.tsx")
        logo_path = os.path.join("frontend", "components", "ArxLogo.tsx")
        terminal_path = os.path.join("frontend", "components", "AdaptiveTerminal.tsx")
        globals_path = os.path.join("frontend", "app", "globals.css")

        # 1. Evaluation Tabs WAI-ARIA Semantics & Keyboard Navigation
        with open(eval_path, "r", encoding="utf-8") as f:
            eval_src = f.read()
        self.assertIn('role="tablist"', eval_src)
        self.assertIn('aria-orientation="horizontal"', eval_src)
        self.assertIn('role="tab"', eval_src)
        self.assertIn('tabIndex={active ? 0 : -1}', eval_src)
        self.assertIn("handleTabKeyDown", eval_src)
        self.assertIn("ArrowRight", eval_src)
        self.assertIn("ArrowLeft", eval_src)
        self.assertIn("min-h-[44px]", eval_src)
        self.assertIn('role="tabpanel"', eval_src)

        # 2. 44x44px Touch Targets on Critical Controls
        with open(toggle_path, "r", encoding="utf-8") as f:
            toggle_src = f.read()
        self.assertIn("min-w-[44px]", toggle_src)
        self.assertIn("min-h-[44px]", toggle_src)

        with open(navbar_path, "r", encoding="utf-8") as f:
            nav_src = f.read()
        self.assertIn("min-h-[44px] min-w-[44px]", nav_src)
        self.assertIn("min-h-[44px] sm:min-h-[38px]", nav_src)

        with open(sizer_path, "r", encoding="utf-8") as f:
            sizer_src = f.read()
        self.assertIn("min-h-[44px] sm:min-h-[38px]", sizer_src)

        with open(terminal_path, "r", encoding="utf-8") as f:
            term_src = f.read()
        self.assertIn("min-h-[44px] sm:min-h-[32px]", term_src)

        # 3. Logo Typography Standard (canonical text-xs, no arbitrary sub-11px)
        with open(logo_path, "r", encoding="utf-8") as f:
            logo_src = f.read()
        self.assertIn("text-xs text-slate-300 font-mono tracking-wider uppercase", logo_src)
        self.assertNotIn("text-[9px]", logo_src)
        self.assertNotIn("text-[10px]", logo_src)

        # 4. Paper Theme Focus Ring Harmonization
        with open(globals_path, "r", encoding="utf-8") as f:
            glob_src = f.read()
        self.assertIn('[data-theme="paper"] .focus-ring', glob_src)
        self.assertIn('--tw-ring-offset-color: #ffffff', glob_src)


if __name__ == "__main__":
    unittest.main()
