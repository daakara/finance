# ARX Terminal — German-Market Expansion: Technical Assessment & Smallest Delivery Plan

**Document ID:** `PLN-EXP-GERMAN-XETRA-001`  
**Effective Date:** 2026-11-30  
**Classification:** Research Architecture & Delivery Specification  
**Governing Issue Ownership:** [Issue #230](https://github.com/daakara/finance/issues/230) (*Radar discovery truth and coverage quality*), [Issue #166](https://github.com/daakara/finance/issues/166) (*Radar Full Production Activation Master Tracker*), Canonical Backlog Task `ARX-S4-RADAR-001`  
**Parent Scoping Specification:** [docs/research/multi-asset-coverage/EXPANDED_COVERAGE_SCOPE.md](file:///Users/iDavid/Projects/finance-docs-german-expansion/docs/research/multi-asset-coverage/EXPANDED_COVERAGE_SCOPE.md) (`DEC-EXP-01`)  
**Active Work Register:** [docs/planning/ARX_ACTIVE_WORK_REGISTER_2026_11_24.md](file:///Users/iDavid/Projects/finance-docs-german-expansion/docs/planning/ARX_ACTIVE_WORK_REGISTER_2026_11_24.md)  
**Lifecycle Status:** `ASSESSMENT_COMPLETED_AND_DELIVERY_PLAN_PROPOSED`  

---

## 1. Executive Summary & Governance Boundaries

This document establishes the technical feasibility, architectural gap analysis, and smallest evidence-supported delivery plan for expanding ARX Terminal into German-listed equities and exchange-traded funds (ETFs) on Deutsche Börse Xetra (`XETR`).

### 1.1 Scope & Purpose
- **Objective:** Evaluate the existing ARX software stack (Asset Discovery, Security Master, Market Data, Session Guard, Risk Engine, and Pre-Flight Cockpit) to determine what works today, identify first demonstrated blockers, and execute a surgical four-listing research pilot.
- **Active Research Pilot Scope (Strictly Bounded):** Four contrasting Xetra listings only:
  1. `SAP.DE` — ISIN `DE0007164600` (Ordinary Share)
  2. `VOW3.DE` — ISIN `DE0007664039` (Preferred Share / Dual-class)
  3. `EUNL.DE` — ISIN `IE00B4L5Y983` (Accumulating UCITS ETF)
  4. `EXSA.DE` — ISIN `DE0002635307` (Distributing UCITS ETF)
  *(Expansion to DAX 40 plus 10 ETFs is explicitly deferred until licensing clearance).*
- **Research Preparation Only:** This work prepares interactive research capabilities. It does **not** activate automated scanning, production data acquisition, quantitative scoring publication, live execution routing, or Smart Money continuous ingestion.

### 1.2 Non-Authorization & Governance Invariants
- **Non-Authorization Notice:** Recording this assessment and pilot implementation does **NOT** authorize production data acquisition, automated background scanning, quantitative scoring publication, live order execution, or the lifting of any of ARX's six active operational holds (`HOLD_SEC_001`, `HOLD_SCAN_001`, `HOLD_EXEC_001`, `PHASE_3_HOLD`, `ARX_CONFLUENCE_INTEGRITY_HOLD`, `PHASE_A3_UX_HOLD`).
- **Market Data Rights Precondition:** Technical access via yfinance daily bars is confirmed for offline research. However, contractual redistribution and display rights from Deutsche Börse AG are unresolved. Production publication on live Web/Cloudflare is strictly **`BLOCKED (DEUTSCHE_BOERSE_DATA_RIGHTS_UNRESOLVED)`**.
- **SEC Form 4 Independence:** SEC Form 4 insider ingestion (`ARX-TRIAL-10-ISSUER-001` / Issue #165) applies strictly to US 1934 Act Section 16 reporting companies. German domestic insider transactions are governed separately under MAR Article 19 (BaFin Managers' Transactions). German insider and fundamental coverage is classified as a distinct future research track and is **not an extension of the SEC Form 4 grant**.
- **Immutable Evidence Protection:** All existing production databases, historical lookback receipts, and paper-trading cohort fixtures remain completely untouched.

---

## 2. Multi-Asset Taxonomy & Listing Architecture

A European instrument cannot be represented by a single US-style ticker. In accordance with Section 3.2.3 of `EXPANDED_COVERAGE_SCOPE.md`, the architecture enforces explicit separation across three distinct legal and structural dimensions:

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                        ARX THREE-TIER ASSET TAXONOMY                            │
├────────────────────────┬───────────────────────────────┬────────────────────────┤
│     Listing Venue      │        Issuer Domicile        │  Underlying Exposure   │
│  (Execution Exchange)  │    (Legal Country of Fund)    │     (Asset Basket)     │
├────────────────────────┼───────────────────────────────┼────────────────────────┤
│ Xetra (MIC: XETR)      │ Germany (DE)                  │ Global Developed (MSCI)│
│ Frankfurt Floor (XFRA) │ Ireland (IE)                  │ European Large (STOXX) │
│ Tradegate (XGAT)       │ Luxembourg (LU)               │ German Large (DAX 40)  │
│ NYSE / NASDAQ (US)     │ United States (US)            │ Single Corporate Ops   │
└────────────────────────┴───────────────────────────────┴────────────────────────┘
```

1. **Listing Venue (Market Identifier Code — MIC):** The specific regulated exchange where the quote line trades and executes (e.g., Deutsche Börse Xetra, Segment MIC: `XETR`, Operating MIC: `XFRA`).
2. **Issuer Domicile:** The sovereign jurisdiction where the corporate issuer or fund umbrella is incorporated (e.g., `DE` for SAP SE and Volkswagen AG; `IE` for iShares III plc; `LU` for Xtrackers UCITS ETF). Domicile dictates regulatory filings (BaFin vs. Central Bank of Ireland vs. CSSF).
3. **Underlying Investment Exposure:** The geographic, sector, or index composition of the instrument's cash flows (e.g., MSCI World tracks 23 developed nations; STOXX Europe 600 tracks 17 European nations; SAP SE derives revenue globally).

### 2.1 Permitted Scope vs. Explicit Exclusions

| Asset Category | In-Scope Initial Delivery | Explicit Exclusions & Deferred Scope | Rationale / Governing Decision |
| :--- | :--- | :--- | :--- |
| **German Common Equities** | Xetra-listed German operating common shares (`COMMON_STOCK`, e.g. `SAP`). | OTC / Freiverkehr regional lines; unlisted German private firms. | High liquidity; institutional benchmark representation. |
| **German Preferred Equities** | Xetra-listed non-voting preferred shares (`PREFERRED`, e.g. `VOW3`). | Dual-class voting arbitrations; illiquid preferreds on floor. | DAX benchmark constituent; exposes dual-class symbol disambiguation. |
| **UCITS ETFs (Accumulating)** | Xetra-listed accumulating funds (Thesaurierend, e.g. `EUNL`). | Synthetic / swap-based funds lacking collateral transparency. | Reinvests dividends directly into fund NAV; UCITS Directive 2009/65/EC. |
| **UCITS ETFs (Distributing)** | Xetra-listed distributing funds (Ausschüttend, e.g. `EXSA`). | Complex multi-currency currency-hedged share class overlays. | Pays cash distributions; requires dividend-event decoupling. |
| **Commodity Notes (ETCs/ETNs)** | **EXCLUDED** from ETF track. | Xetra-Gold (`4GLD`), commodity certificates, crypto ETNs. | **Debt certificates** (Inhaberschuldverschreibungen), NOT UCITS funds. Governed by pending `DEC-EXP-02`. |
| **Leveraged / Inverse ETPs** | **EXCLUDED** from initial delivery. | $2\times$, $3\times$, $-1\times$ geared funds. | Volatility decay hazard; governed by pending `DEC-EXP-03`. |
| **Non-Xetra German Venues** | **EXCLUDED** from initial delivery. | Börse Frankfurt floor (`XFRA`), Tradegate (`XGAT`), gettex (`XMUN`), Stuttgart (`XSTU`). | Preserves focus on Xetra continuous electronic market; regional spreads differ. |

---

## 3. Four Contrasting Listings: Authoritative Identity & Empirical Findings

To stress-test ARX's existing stack, four contrasting instruments were audited using authoritative exchange reference directories (Deutsche Börse Cash Market / BaFin) and empirically probed across public data adapters.

```
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                              FOUR CONTRASTING GERMAN TEST LISTINGS                                     │
├──────┬──────────────────────┬──────────────┬────────┬───────┬──────────┬──────────────┬────────────────┤
│ ID   │ Name                 │ ISIN         │ WKN    │ MIC   │ Currency │ Subtype      │ Provider Ticker│
├──────┼──────────────────────┼──────────────┼────────┼───────┼──────────┼──────────────┼────────────────┤
│ DE-1 │ SAP SE               │ DE0007164600 │ 716460 │ XETR  │ EUR      │ COMMON_STOCK │ SAP.DE / SAP GY│
│ DE-2 │ Volkswagen AG (Vz)   │ DE0007664039 │ 766403 │ XETR  │ EUR      │ PREFERRED    │ VOW3.DE/VOW3 GY│
│ DE-3 │ iShares MSCI World   │ IE00B4L5Y983 │ A0RPWH │ XETR  │ EUR      │ ETF (Acc)    │ EUNL.DE/EUNL GY│
│ DE-4 │ iShares STOXX E600   │ DE0002635307 │ 263530 │ XETR  │ EUR      │ ETF (Dist)   │ EXSA.DE/EXSA GY│
└──────┴──────────────────────┴──────────────┴────────┴───────┴──────────┴──────────────┴────────────────┘
```

### 3.1 Detailed Instrument Profiles

#### 1. Ordinary German Share: SAP SE
- **Issuer / Domicile:** SAP SE / Walldorf, Germany (`DE`).
- **Share Class / Type:** Inhaberaktien o.N. (Ordinary Bearer Shares without par value).
- **Authoritative Identity:** ISIN `DE0007164600`, German WKN `716460`, Segment MIC `XETR`, Operating MIC `XFRA`.
- **Trading Currency:** `EUR`.
- **Primary Source Evidence:** Deutsche Börse Xetra Master Directory; BaFin Database ID `10103134`.
- **Empirical Diagnostics:**
  - *OpenFIGI v3 (`exchCode="GY"`):* Composite FIGI `BBG000BG7DY8`, Share Class FIGI `BBG001S6RK27`, Security Type `Common Stock`.
  - *yfinance (`SAP.DE`):* Currency `EUR`, Exchange `GER`, Last Spot `195.64 EUR`, 5/5 valid daily bars with `Europe/Berlin` timestamps (`2026-11-27 00:00:00+01:00`).
  - *Symbol Ambiguity / Collision:* Querying bare symbol `SAP` in the existing ARX stack resolves to the NYSE-listed ADR (`SAP US`, CIK `0001000180`) in `USD` ($213.65), completely bypassing the German ordinary share.

#### 2. Preferred Share with Dual-Class Ambiguity: Volkswagen AG (Vorzugsaktie)
- **Issuer / Domicile:** Volkswagen AG / Wolfsburg, Germany (`DE`).
- **Share Class / Type:** Vorzugsaktien ohne Stimmrecht (Non-voting Preferred Shares).
- **Authoritative Identity:** ISIN `DE0007664039`, German WKN `766403`, Segment MIC `XETR`.
- **Trading Currency:** `EUR`.
- **Primary Source Evidence:** Deutsche Börse Xetra Master Directory; BaFin Database ID `10100780`.
- **Empirical Diagnostics:**
  - *OpenFIGI v3 (`exchCode="GY"`):* Composite FIGI `BBG000BFCPY7`, Share Class FIGI `BBG001S6MP58`, Security Type `Preference`.
  - *yfinance (`VOW3.DE`):* Currency `EUR`, Exchange `GER`, Last Spot `68.60 EUR`, 5/5 valid daily bars.
  - *Dual-Class & ADR Ambiguity:*
    - Volkswagen AG has two share classes on Xetra: Ordinary (`VOW`, ISIN `DE0007664005`, with voting rights) and Preferred (`VOW3`, ISIN `DE0007664039`, non-voting, higher dividend preference). The **DAX index includes `VOW3` (preferred)**, not `VOW`.
    - In the US, OTC ADRs trade as `VWAGY` (ordinary ratio 1:10) and `VWAPY` / `VLKPF` (preferred ratio 1:10).
    - In the current ARX stack, querying `VOW3` yields an immediate `404 Not Found` (Alpaca directory has zero record of non-US securities).
  - *Subtype Normalization Bug Discovered:* OpenFIGI returns raw string `"Preference"`. ARX's `MAPPING_TABLE` in `openfigi_adapter.py` checks `"preference shares"`. Because substring matching checks if the dictionary key is in the raw string (`k in t1`), `"preference shares" in "preference"` evaluates to `False`, causing OpenFIGI preferred shares to fail closed to `UNKNOWN`!

#### 3. Accumulating UCITS ETF: iShares Core MSCI World UCITS ETF USD (Acc)
- **Fund Umbrella / Domicile:** iShares III Public Limited Company / Dublin, Ireland (`IE`).
- **Sub-Fund / Share Class:** iShares Core MSCI World UCITS ETF / USD Accumulating Class (trading on Xetra in EUR).
- **Authoritative Identity:** ISIN `IE00B4L5Y983`, German WKN `A0RPWH`, Segment MIC `XETR`.
- **Trading Currency:** `EUR` (Fund base denomination is USD; Xetra trading line currency is EUR).
- **Regulatory Status:** European UCITS IV / Directive 2009/65/EC Open-Ended Investment Company.
- **Primary Source Evidence:** Central Bank of Ireland UCITS Register (Ref: `C33522`); Deutsche Börse Xetra ETF Master.
- **Empirical Diagnostics:**
  - *OpenFIGI v3 (`idType="ID_ISIN"`):* Composite FIGI `BBG000P71PV5`, Share Class FIGI `BBG001T5K109`, Security Type `ETP`, Security Type 2 `Mutual Fund`.
  - *yfinance (`EUNL.DE`):* Currency `EUR`, Exchange `GER`, Last Spot `127.20 EUR`, 5/5 valid daily bars.
  - *Ticker Cross-Listing Ambiguity:* The same share class (`IE00B4L5Y983`) trades under ticker `EUNL` on Xetra in EUR, `IWDA` on Euronext Amsterdam in EUR, and `SWDA` on LSE in GBP and USD. Ticker alone without venue/ISIN is ambiguous.

#### 4. Distributing UCITS ETF: iShares Core STOXX Europe 600 UCITS ETF (DE) EUR (Dist)
- **Fund Umbrella / Domicile:** iShares (DE) I Investmentaktiengesellschaft mit Teilgesellschaftsvermögen / Munich, Germany (`DE`).
- **Sub-Fund / Share Class:** iShares Core STOXX Europe 600 UCITS ETF (DE) / EUR Distributing Class.
- **Authoritative Identity:** ISIN `DE0002635307`, German WKN `263530`, Segment MIC `XETR`.
- **Trading Currency:** `EUR`.
- **Regulatory Status:** German KAGB (Kapitalanlagegesetzbuch) / UCITS Investmentaktiengesellschaft.
- **Primary Source Evidence:** BaFin Investment Fund Database (ID: `80004975`); Deutsche Börse Xetra ETF Master.
- **Empirical Diagnostics:**
  - *OpenFIGI v3 (`idType="ID_ISIN"`):* Composite FIGI `BBG000JNRV73`, Share Class FIGI `BBG001SJ8480`, Security Type `ETP`, Security Type 2 `Mutual Fund`.
  - *yfinance (`EXSA.DE`):* Currency `EUR`, Exchange `GER`, Last Spot `63.95 EUR`, 5/5 valid daily bars.
  - *ETC Distinction:* Unlike Xetra-Gold (`DE000A0S9GB0`), which is legally a debt note issued by Deutsche Börse Commodities GmbH, `EXSA` is an authentic UCITS fund holding physical equity shares.

---

## 4. End-to-End Pipeline Capability Trace & Demonstrated Gaps

The end-to-end dataflow from user input through Cockpit presentation was traced against current production code in branch `docs/reconcile-pr327-pr328-closure-20231127` (`c7f2d6c1`):

```
User Input ──► Asset Discovery ──► Security Master ──► Market Data ──► Session Guard ──► Risk Engine ──► Pre-Flight
```

### 4.1 Step-by-Step Capability Matrix

| Pipeline Stage | What Already Works | First Demonstrated Blocker | Standalone Capabilities | Required `UNAVAILABLE` Fallback |
| :--- | :--- | :--- | :--- | :--- |
| **1. Input & Search** | Frontend search accepts strings up to 80 chars; edge proxy `/api/assets/search` handles autocomplete. | `asset_discovery.py:29` hardcodes `asset_class=us_equity` and queries Alpaca US broker directory. | Manual ticker entry with `.DE` suffix passes frontend query validation. | German asset directory search returns empty; custom ticker entry permitted. |
| **2. Identity Resolution** | `CanonicalInstrument` schema supports `AssetClass.ETF`, `SecurityType.PREFERRED`, and arbitrary exchanges. | `openfigi_adapter.py:193` hardcodes `exchCode="US"`; Alpaca adapter rejects non-US listings. | Offline manual seed records can populate `SecurityMasterRepository`. | Classification status resolves to `UNVERIFIED`; execution eligibility resolves to `FAIL_CLOSED`. |
| **3. Retained & Provider Prices** | `yfinance` fetches historical daily OHLCV for `.DE` tickers with accurate EUR quotes and Berlin dates. | `eodhd_fetcher.py:27,51` unconditionally appends `.US`; `alpaca_fetcher.py` is US IEX-only. | Daily bar history, OHLC indicators, EMAs, and ATR ladders calculate correctly for `.DE` tickers. | Real-time IEX tape quote returns `UNAVAILABLE`; falls back to completed daily bar reference price. |
| **4. Session & Freshness** | `exchange_calendars` package natively contains `XETR` calendar with `Europe/Berlin` and 09:00–17:30 bounds. | `market_price_state.py:46` and `analytics.py:1116` hardcode default to `XNYS` (NYSE). | Historical session derivation functions if explicitly passed `exchange="XETR"`. | During 17:30–22:00 CET, completed German daily bars are erroneously pruned as `CURRENT_OPEN_SESSION`. |
| **5. Technical Chart** | Candlestick rendering, volume bars, trend indicators, and ATR bands display correctly in EUR. | Chart headers display `$` dollar symbols; options chain widget assumes US equity options. | Candlestick visualization, moving averages, support/resistance corridors operate normally. | Options volatility overlay returns `UNAVAILABLE (NO_US_OPTIONS_CHAIN)`. |
| **6. Advanced Risk Engine** | Cornish-Fisher VaR, Semi-Variance, and Kurtosis calculate valid metrics when $N \ge 30$ bars exist. | `advanced_risk_analyzer.py:18` lacks `XETR` in `SUPPORTED_EXCHANGE_MAP`, returning calendar errors. | Mathematical statistical calculations operate on raw price return distributions. | Risk calendar metadata returns `UNVERIFIED`; position sizing in USD risks currency cross-contamination. |
| **7. Pre-Flight Cockpit** | Checklist architecture displays decoupled evidence chips and checklist blocks. | SEC Form 4 insider scoring, quarterly earnings, and FINRA short interest fail or report false gaps. | Decision surface integrity, trend checks, liquidity thresholds operate reliably. | Insider Alignment, Earnings Risk, Short Interest, and US Macro Multipliers must display `UNAVAILABLE`. |

---

### 4.2 In-Depth Analysis of Eight Key Technical Dimensions

#### 1. US-Only Discovery & Identity Assumptions
- **Current Behavior:** In `analyst_dashboard/data/asset_discovery.py:29`, `_fetch_catalog()` requests `https://paper-api.alpaca.markets/v2/assets?status=active&asset_class=us_equity`.
- **Consequence:** German equities and UCITS ETFs are completely absent from autocomplete. Furthermore, common German tickers collide with US tickers (e.g. typing `SAP` matches the NYSE ADR; typing `VOW3` yields zero results).
- **Remediation:** Parameterize asset directory by market segment, or allow explicit exchange-qualified ticker inputs (e.g., `SAP.DE` or `XETR:SAP`).

#### 2. Venue-Specific Calendar Mapping & XNYS Defaults
- **Current Behavior:** In `api/routes/analytics.py:1116`, `validate_and_prune_daily_history` invokes `get_daily_bar_session_state(last_idx, now_utc=now_utc, is_crypto=is_crypto)` without passing the instrument's primary exchange, defaulting to `exchange="XNYS"`.
- **Consequence:** A completed Xetra daily bar evaluated between 17:30 CET (Xetra close) and 22:00 CET (NYSE close) is classified as `CURRENT_OPEN_SESSION` under NYSE rules, causing the system to **prune and discard the completed daily bar**!
- **Underlying Capability:** The installed `exchange_calendars` library already contains `XETRExchangeCalendar` with authoritative `Europe/Berlin` timezone and 09:00:00–17:30:00 session bounds. Binding `exchange="XETR"` resolves the calendar defect immediately without new libraries.

#### 3. Timezone, Daylight Saving (DST) Divergence & Holidays
- **Transatlantic DST Gap:** North American DST transitions occur on the second Sunday of March and first Sunday of November. European summer time (CEST) transitions occur on the last Sunday of March and last Sunday of October. For 2 to 3 weeks twice each year, the time difference between New York and Berlin shrinks or expands by 1 hour.
- **Holiday Mismatches:**
  - *German Holidays / US Open:* German Unity Day (Oct 3), Whit Monday (Pfingstmontag), and Ascension Day (Christi Himmelfahrt) are closed on Xetra but open on NYSE.
  - *US Holidays / German Open:* Martin Luther King Jr. Day, Washington's Birthday, Juneteenth, Independence Day, and Thanksgiving are closed on NYSE but **fully open on Xetra**.
- **Requirement:** Schedulers and session guards must query `exchange_calendars.get_calendar("XETR")` rather than using US holiday rulebooks (`_is_rule_based_us_holiday`).

#### 4. Main-Session vs. Extended-Session Daily Bar Definitions
- **Xetra Session Structure:** Continuous electronic trading runs 09:00:00–17:30:00 CET, followed by the closing auction (17:30:00–~17:35:00 CET). The official daily bar close is the closing auction price.
- **Extended Off-Exchange Contamination:** Regional retail venues (Tradegate, Lang & Schwarz, gettex) trade from 07:30 to 23:00 CET. Price aggregators that blend off-exchange prints produce daily bars with spurious highs, lows, and illiquid volume spikes.
- **Requirement:** Daily OHLCV bars must be strictly bounded to Xetra continuous trading and closing auction (`MIC: XETR`).

#### 5. Raw, Split & Dividend Adjustment Consistency
- **Corporate Dividends:** German equities pay annual dividends post-Annual General Meeting (Hauptversammlung) in April–June, unlike quarterly US dividends. A €5 dividend on a €100 stock produces a single 5% price drop.
- **UCITS ETF Distribution Policy:**
  - *Accumulating (`Thesaurierend`):* Fund automatically reinvests underlying dividends into portfolio NAV. Historical price return mirrors total return.
  - *Distributing (`Ausschüttend`):* Fund pays periodic cash dividends to shareholders. Price drops on ex-dividend dates.
- **Requirement:** Technical pattern recognition (e.g. Stage 2 breakouts, ATR corridors) must use split-adjusted prices. For distributing ETFs, distribution events must be recorded to prevent classifying ex-dividend price drops as technical support breakdowns.

#### 6. EUR Presentation Separately from FX-Dependent Account Sizing
- **Native Currency Representation:** German securities trade natively in `EUR`. The Cockpit and chart interfaces must format prices with `€` or `EUR` tokens rather than hardcoded `$` symbols.
- **FX Contamination Hazard in Position Sizing:**
  - In `confluence_engine.py:582`, position sizing divides dollar risk budget (`max_dollar_risk`) by share risk (`entry_price - stop_loss`).
  - If a user enters an account size in USD ($100,000) and attempts to size a EUR-denominated trade (€200 entry with €190 stop), dividing USD by EUR implicitly assumes a 1.00 USD/EUR parity, severely miscalculating allocated capital and risk.
- **Requirement:** Sizing must operate natively in the quote currency (`EUR`), or require an authoritative real-time FX conversion rate (`EUR/USD`). In the absence of certified FX conversion, position sizing must return `UNAVAILABLE (FX_CONVERSION_UNSUPPORTED)`.

#### 7. ETF Classification & Exemption from Minervini VCP Scoring
- **UCITS vs. Debt ETPs (ETCs/ETNs):** Under European regulation (UCITS Directive 2009/65/EC), an investment fund cannot hold a single commodity. Products like Xetra-Gold (`4GLD`) are legally debt certificates (Inhaberschuldverschreibungen), not funds. They must be classified as ETCs/ETNs and excluded from the ETF track.
- **Strategy Gating:** Minervini Volatility Contraction Pattern (`VCP`) and Stage 2 Analysis were formulated strictly for high-growth operating company equities. Applying VCP to broad-market index ETFs (e.g. `EUNL`, `EXSA`) violates quantitative financial semantics.
- **Requirement:** In accordance with PO decision `DEC-EXP-01`, ETFs must be explicitly exempt from equity VCP scoring and receive dedicated ETF technical and asset-allocation cards.

#### 8. Earnings, Fundamentals, Short Interest & Macro Applicability
- **Earnings Reporting:** German corporations report under IFRS/HGB with semi-annual or quarterly financial reports and ad-hoc announcements (Article 17 MAR). SEC Form 10-Q and 8-K do not exist. US quarterly earnings calendar lookups return empty.
- **Short Interest:** FINRA consolidated short interest covers US venues only. In Germany, net short positions $\ge 0.5\%$ are reported to BaFin under EU Regulation No 236/2012 and published in the Bundesanzeiger (Federal Gazette). FINRA short-interest endpoints must return `UNAVAILABLE`.
- **Macro Telemetry:** The current ARX macro ribbon fetches US FRED data (10Y-2Y Treasury yield curve, High Yield credit spread, VIX). While global risk sentiment affects European assets, German-specific macro factors (German Bund yields, ECB Euribor rates, VDAX-NEW) are unverified. FRED macro multipliers must not arbitrarily clamp German risk sizing without certified European series.

---

## 5. Infrastructure Requirements & Provider Feasibility

### 5.1 Challenging Infrastructure Assumptions
The assessment challenged whether a German research release requires expanding external infrastructure:

```
┌──────────────────────────────────────┬────────────────────────────────────────────────────────┐
│      Proposed Heavy Requirement      │               Assessment Finding & Verdict             │
├──────────────────────────────────────┼────────────────────────────────────────────────────────┤
│ New Dedicated German Market Provider │ REJECTED: Existing yfinance and EODHD cover Xetra      │
│ Broad Directory Ingestion (15k+ lines)│ REJECTED: Bounded pilot cohort avoids directory bloat  │
│ Multi-Currency Portfolio Subsystem   │ REJECTED: Decouple research analytics from order FX   │
│ BaFin Form 4-Style Ingestion Pipeline│ REJECTED: Out of scope; separate future capability    │
└──────────────────────────────────────┴────────────────────────────────────────────────────────┘
```

1. **No New Market Data Provider Required:**
   - Empirical testing demonstrated that `yfinance` natively retrieves complete, high-integrity daily OHLCV series for Xetra instruments using the `.DE` suffix.
   - `EODHDMarketFetcher` already exists in ARX; removing its hardcoded `.US` suffix enables EODHD Xetra coverage (`.XETRA`).
   - `OpenFIGI` natively resolves structural subtypes, Composite FIGIs, and Share Class FIGIs for German assets when `exchCode="GY"` is passed or queries use `ID_ISIN`.
2. **Market Data Rights: `BLOCKED (DEUTSCHE_BOERSE_DATA_RIGHTS_UNRESOLVED)`:**
   - While technical retrieval of daily OHLCV bars for Xetra symbols via `yfinance` is functional for offline research, commercial redistribution and public display rights from Deutsche Börse AG have **not been established**.
   - Public production publication on live Web/Cloudflare is therefore strictly **`BLOCKED (DEUTSCHE_BOERSE_DATA_RIGHTS_UNRESOLVED)`** until contractual licensing or explicit safe-harbor terms are established. Research implementation remains isolated offline.
3. **Official Xetra Session Boundaries & Daily-Bar Completion Rule:**
   - Official Xetra continuous electronic trading operates from 09:00:00 to 17:30:00 CET.
   - The closing auction (`Schlussauktion`) begins at 17:30:00 CET and concludes with a randomized end between 17:35:00 and 17:35:30 CET.
   - Authoritative daily-bar completion is explicitly governed by **17:35:00 Europe/Berlin** (17:30 + 5-minute auction buffer). Daily bars must not be considered complete at raw 17:30:00, and must not be pruned while US markets remain open after 17:35 CET.
4. **No Broad Directory Ingestion Required:**
   - Ingesting all 15,000+ instruments listed on Deutsche Börse would cause directory bloat and maintainability issues.
   - The bounded 4-listing research pilot (`SAP.DE`, `VOW3.DE`, `EUNL.DE`, `EXSA.DE`) satisfies institutional capability proof with zero directory bloat. Broader DAX 40 + 10 ETFs coverage is deferred to future phases.
5. **No Multi-Currency Portfolio Engine Required:**
   - Research workstation charting, technical analysis, and volatility scoring operate on relative price movements (%) and native currency units (`EUR`).
   - Sizing on USD accounts fails closed to `UNAVAILABLE (FX_CONVERSION_UNSUPPORTED)` with 0 executable shares, avoiding unverified FX parity assumptions.

---

## 6. Smallest Useful First Delivery Plan (Phased Roadmap)

### 6.1 Definition of Smallest Useful First Delivery
The smallest useful delivery is the **"Four-Listing Xetra Research Pilot"**:
- **Target Universe:** Bounded 4-listing research cohort:
  1. `SAP.DE` — ISIN `DE0007164600` (Ordinary Share)
  2. `VOW3.DE` — ISIN `DE0007664039` (Preferred Share / Dual-class)
  3. `EUNL.DE` — ISIN `IE00B4L5Y983` (Accumulating UCITS ETF)
  4. `EXSA.DE` — ISIN `DE0002635307` (Distributing UCITS ETF)
- **Functionality:** Full technical charting, moving averages, Stage Analysis, daily bar indicators, and Cornish-Fisher risk analysis in native `EUR`.
- **Fail-Closed Enforcements:** SEC Form 4 insider flow, FINRA short interest, US earnings dates, and FX-dependent account sizing return explicit `UNAVAILABLE` states with honest explanations. Production publication remains `BLOCKED`.

---

### 6.2 Dependency-Ordered Implementation Sequence

```mermaid
flowchart TD
    Step1["Step 1: Security Master & OpenFIGI Adapter<br/>Parameterize venue context, add 'preference' mapping, prevent ADR/ordinary collisions"] --> Step2["Step 2: Exchange Calendar Binding<br/>Map XETR to Europe/Berlin; enforce 17:35 CET bar completion"]
    Step2 --> Step3["Step 3: Price Fetcher Suffix Handling<br/>Preserve .DE / .XETRA in yfinance & EODHD without .US override"]
    Step3 --> Step4["Step 4: Pruning Guard Calendar Alignment<br/>Pass XETR exchange to validate_and_prune_daily_history; preserve 30-obs VaR floor"]
    Step4 --> Step5["Step 5: Analytical & FX Safety Gating<br/>Fail closed on cross-currency sizing; mark SEC/FINRA UNAVAILABLE"]
    Step5 --> Step6["Step 6: Offline Qualification Suite<br/>Execute tests/test_german_market_pilot.py (15/15 PASSED)"]
```

#### Step 1: Security Master & OpenFIGI Adapter Normalization (`IMPLEMENTED`)
- Parameterize `OpenFIGISubtypeAdapter.fetch_subtype_evidence` with venue context (`exch_code`, `mic_code`, `id_type`), distinguish composite vs venue FIGI, and treat ambiguous multi-venue matches as `UNVERIFIED`.
- Add `"preference": SecurityType.PREFERRED` to `MAPPING_TABLE` in `analyst_dashboard/security_master/openfigi_adapter.py`.
- In `normalization.py`, retain `isin`, `mic`, `share_class`, `currency`, `exchange_timezone`, `country_of_listing`. Prevent `SAP.DE` from colliding with US ADR `SAP` and `VOW3.DE` from colliding with ordinary `VOW`.

#### Step 2: Exchange Calendar Routing & 17:35 CET Session Completion (`IMPLEMENTED`)
- Add `XETR` and `XETRA` to `SUPPORTED_EXCHANGE_MAP` in `analyst_dashboard/analyzers/advanced_risk_analyzer.py` mapping to `("XETR", "Europe/Berlin")`.
- Enforce the 17:35 CET closing auction completion rule in `get_daily_bar_session_state`.

#### Step 3: Market Data Fetcher Suffix Routing (`IMPLEMENTED`)
- In `analyst_dashboard/data/eodhd_fetcher.py`, preserve `.XETRA` and `.DE` without appending `.US`.
- In `analyst_dashboard/data/asset_discovery.py`, add bounded `GERMAN_PILOT_CATALOG` searchable by ticker, ISIN, WKN, or company name.

#### Step 4: Daily History Pruning Calendar Alignment (`IMPLEMENTED`)
- In `api/routes/analytics.py`, pass resolved `exchange="XETR"` to `validate_and_prune_daily_history`, preventing completed German bars from being pruned while US markets remain open.
- Preserve 30-observation floor for Cornish-Fisher VaR on Xetra assets.

#### Step 5: Analytical Gating & Cross-Currency FX Safety (`IMPLEMENTED`)
- In `confluence_engine.py` and `screener.py`, cross-currency position sizing for EUR assets on USD accounts returns `UNAVAILABLE (FX_CONVERSION_UNSUPPORTED)` and 0 executable shares.
- Return explicit `UNAVAILABLE` status for US SEC Form 4 and FINRA ATS transparency.

#### Step 6: Bounded Qualification Suite (`PASSED`)
- Automated test suite `tests/test_german_market_pilot.py` (15/15 tests passing) covers identity, collision prevention, discovery, calendar session timing, EODHD formatting, FX safety, and independent gating.

---

### 6.3 Lifecycle State Transition Matrix

In accordance with ARX Terminal governance, the five independent lifecycle states are recorded as follows:

| Subsystem / Capability | Assessment | Implementation | Qualification | Deployment | Operational Activation |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **4-Listing Pilot Universe** | **`COMPLETED`** | **`IMPLEMENTED_OFFLINE`** | **`QUALIFIED`** (15/15) | **`BLOCKED`** (Rights) | **`HELD`** (`HOLD_SCAN_001`) |
| **OpenFIGI & Subtype Mapping** | **`COMPLETED`** | **`IMPLEMENTED_OFFLINE`** | **`QUALIFIED`** | **`BLOCKED`** (Rights) | **`HELD`** |
| **XETR 17:35 CET Calendar** | **`COMPLETED`** | **`IMPLEMENTED_OFFLINE`** | **`QUALIFIED`** | **`BLOCKED`** (Rights) | **`HELD`** |
| **Cross-Currency FX Guard** | **`COMPLETED`** | **`IMPLEMENTED_OFFLINE`** | **`QUALIFIED`** | **`BLOCKED`** (Rights) | **`HELD`** |
| **Production Publication** | **`COMPLETED`** | `DEFERRED` | `DEFERRED` | **`BLOCKED`** (Rights) | **`HELD`** |
| **DAX 40 + 10 ETFs Expansion** | **`ASSESSED`** | `DEFERRED` | `DEFERRED` | `DEFERRED` | **`HELD`** |
| **BaFin MAR 19 Ingestion** | **`OUT_OF_SCOPE`** | `EXCLUDED` | `EXCLUDED` | `EXCLUDED` | **`HELD`** (`HOLD_SEC_001`) |
| **Live Order Execution** | **`OUT_OF_SCOPE`** | `EXCLUDED` | `EXCLUDED` | `EXCLUDED` | **`HELD`** (`HOLD_EXEC_001`) |

---

### 6.4 Acceptance Criteria & Issue Ownership

All work is governed under existing ownership in **Issue #230** (*Radar discovery truth and coverage quality*), **Issue #166** (*Radar Master Tracker*), and canonical backlog item **`ARX-S4-RADAR-001`**:

1. **AC-GER-01 (Identity & Collision Prevention):** Security Master resolves `SAP.DE`, `VOW3.DE`, `EUNL.DE`, and `EXSA.DE` with ISIN, MIC, share class, currency (`EUR`), and exchange timezone (`Europe/Berlin`), preventing `SAP.DE` from colliding with US ADR `SAP` and `VOW3.DE` from colliding with ordinary `VOW`.
2. **AC-GER-02 (Calendar Accuracy & Session Close):** `get_daily_bar_session_state` uses `XETR` calendar with 17:35 CET close; completed bars are never pruned while US markets are open.
3. **AC-GER-03 (FX Sizing Safety):** Position sizing for EUR assets on USD accounts fails closed to `UNAVAILABLE (FX_CONVERSION_UNSUPPORTED)` with 0 executable shares.
4. **AC-GER-04 (Epistemic Honesty):** Unsupported US-only metrics (SEC Form 4, FINRA short interest, US earnings dates) display explicit `UNAVAILABLE` state chips without breaking the UI.
5. **AC-GER-05 (Zero Side Effects):** No changes to production databases, scheduler states, or SEC Form 4 pilot permissions. Production publication remains strictly `BLOCKED (DEUTSCHE_BOERSE_DATA_RIGHTS_UNRESOLVED)`.
