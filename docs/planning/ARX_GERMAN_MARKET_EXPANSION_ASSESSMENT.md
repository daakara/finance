# ARX Terminal — German-Market Expansion: Technical Assessment & Smallest Delivery Plan

**Document ID:** `PLN-EXP-GERMAN-XETRA-001`  
**Effective Date:** 2026-11-30  
**Classification:** Research Architecture & Delivery Specification  
**Governing Issue Ownership:** [Issue #230](https://github.com/daakara/finance/issues/230) (*Radar discovery truth and coverage quality*), [Issue #166](https://github.com/daakara/finance/issues/166) (*Radar Full Production Activation Master Tracker*), Canonical Backlog Task `ARX-S4-RADAR-001`  
**Parent Scoping Specification:** [docs/research/multi-asset-coverage/EXPANDED_COVERAGE_SCOPE.md](file:///Users/iDavid/Projects/finance-docs-german-expansion/docs/research/multi-asset-coverage/EXPANDED_COVERAGE_SCOPE.md) (`DEC-EXP-01`)  
**Active Work Register:** [docs/planning/ARX_ACTIVE_WORK_REGISTER_2026_11_24.md](file:///Users/iDavid/Projects/finance-docs-german-expansion/docs/planning/ARX_ACTIVE_WORK_REGISTER_2026_11_24.md)  
**Lifecycle Status:** `OFFLINE_TESTED — RELEASE_QUALIFIED`  
**Implementation Source Revision:** [PR #337](https://github.com/daakara/finance/pull/337) at commit [`59075def`](https://github.com/daakara/finance/commit/59075def10b23d4412d01d82c51ae1bb35d21cc9) (prior baselines [`4e5ec2fb`](https://github.com/daakara/finance/commit/4e5ec2fb), [`fd0dedcb`](https://github.com/daakara/finance/commit/fd0dedcb); frozen engine baseline preserved at [`73fa5987`](https://github.com/daakara/finance/commit/73fa5987))  

### Canonical Release Identity & Deployment Verification Table

| Environment / Artifact Entity | Role / Governance Scope | Verified Commit SHA | Provider Run / Deployment ID | Serving URL / Qualification Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Combined Candidate (Hosted CI Baseline)** | Governed Full Cumulative Candidate (Run 46472994462 Baseline) | Source: [`ff751986`](https://github.com/daakara/finance/commit/ff751986470081d6d45e45a23075c3f83fdc0f16)<br>Manifest: [`f7049d05`](https://github.com/daakara/finance/commit/f7049d056ae38ba1b7e452a80693a61ec27b4097)<br>Execution: [`f1b3f3ed`](https://github.com/daakara/finance/commit/f1b3f3ed8ece7c4aadf97b9105cc56257f6251b2)<br>Receipt: [`2cf60c8b`](https://github.com/daakara/finance/commit/2cf60c8b320d32152862c824c96570c6518a4a50) | GitHub Actions Hosted Run [`46472994462`](https://github.com/daakara/finance/actions/runs/46472994462) | **`PASS (RELEASE_QUALIFIED)`**<br>(12/12 Controls PASS: 390 backend / 31 German tests) |
| **Combined Candidate (Updated Finality Fix)** | Governed Full Cumulative Candidate (Next Session Finality Fix) | Source: [`d2a85e22`](https://github.com/daakara/finance/commit/d2a85e22fc3d5a1712f04645c89017f67cf0dc8b)<br>Manifest: [`78780c89`](https://github.com/daakara/finance/commit/78780c897f26d6a2f7c2a71f00b95eb5d6480746)<br>Execution: [`0bba2862`](https://github.com/daakara/finance/commit/0bba28628b1df3ec8cdba9c6a5e589e556da5859)<br>Receipt: [`1eae07a4`](https://github.com/daakara/finance/commit/1eae07a4c0eb6e737c3761765103fa72bb3a7bcf) | GitHub Actions Hosted Run [`46503920848`](https://github.com/daakara/finance/actions/runs/46503920848) | **`PASS (RELEASE_QUALIFIED)`**<br>(12/12 Controls PASS: 390 backend / 32 German tests) |
| **Combined Candidate (Publication Guard & Session Finality)** | Governed Full Cumulative Candidate (Backend Publication Guard & Next-Session Finality) | Source: [`db609128`](https://github.com/daakara/finance/commit/db6091288ada6833fbef3cc3d41303ce26f62dad)<br>Manifest: [`0dd86456`](https://github.com/daakara/finance/commit/0dd864563c02588f4c3a2534d8dbf285b97e97dd)<br>Execution: [`f650269f`](https://github.com/daakara/finance/commit/f650269f02fa7f30725955de8e836da4807f0f66) | GitHub Actions Hosted Run [`46513574519`](https://github.com/daakara/finance/actions/runs/46513574519) | **`PASS (RELEASE_QUALIFIED)`**<br>(12/12 Controls PASS: 390 backend / 34 German tests) |
| **Feature Preview Deployment** | Feature Branch Ephemeral Build ([PR #337](https://github.com/daakara/finance/pull/337)) | [`59075def`](https://github.com/daakara/finance/commit/59075def10b23d4412d01d82c51ae1bb35d21cc9) (prior previews [`4e5ec2fb`](https://github.com/daakara/finance/commit/4e5ec2fb11d4d38581e289ec0a0cf83ec0e36391), [`fd0dedcb`](https://github.com/daakara/finance/commit/fd0dedcb1c1ebf651da1de0718a5ded8dc1c19f9)) | Cloudflare Pages Preview Build | [`feat-german-market-research.finance-xp8.pages.dev`](https://feat-german-market-research.finance-xp8.pages.dev)<br>*(DO NOT EQUATE WITH COMBINED QUALIFIED CANDIDATE)* |
| **Deployed Web API Backend** | Active Production Backend Service ([PR #334](https://github.com/daakara/finance/pull/334)) | [`b5065863`](https://github.com/daakara/finance/commit/b5065863365d19d1317ef900d5147d10783eeedb) | Railway `web` deployment `07caa13d-fb10-46f7-8e2b-61a794e7e207` | [`web-production-470560.up.railway.app`](https://web-production-470560.up.railway.app)<br>*Reconciliation:* `ab0c9845` was pre-PR #334 commit superseded on Nov 29 |
| **Deployed Frontend Application** | Active Production Frontend UI ([PR #335](https://github.com/daakara/finance/pull/335)) | [`1e438b24`](https://github.com/daakara/finance/commit/1e438b247b46a4b31686abc88a591a4126cdbab7) | Cloudflare Pages Production | [`arx.itadakimasucapital.com`](https://arx.itadakimasucapital.com) / `finance-xp8.pages.dev` |  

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
- **Authoritative Xetra Session Structure:** In accordance with official Deutsche Börse documentation (*Cash Market Trading Architecture Xetra T7*, Release 12.0 / Trading Hours & Phases):
  - *Continuous Trading:* 09:00:00 to 17:30:00 Europe/Berlin (CET = UTC+1 in winter, CEST = UTC+2 in summer daylight saving).
  - *Closing Auction (`Schlussauktion`):* Begins at 17:30:00 Europe/Berlin and concludes with a randomized uncrossing end between 17:35:00 and 17:35:30 Europe/Berlin.
  - *Post-Trading (`Nachhandel`):* 17:35:30 to 20:00:00 Europe/Berlin. During post-trading, order maintenance, trade inquiry, and off-book trade reporting are permitted, but no continuous order execution or matching occurs.
- **Daily Bar Finalization Policy:** The official exchange daily close is established by the closing auction. Claims that 17:35 is universally authoritative are refined: 17:35 Europe/Berlin represents the closing auction completion boundary (+5 minute buffer from continuous trading close). Daily bars must not be evaluated as complete prior to 17:35 Europe/Berlin.
- **Extended Off-Exchange Contamination:** Regional retail venues (Tradegate, Lang & Schwarz, gettex) trade from 07:30 to 23:00 CET. Price aggregators that blend off-exchange prints produce daily bars with spurious highs, lows, and illiquid volume spikes.
- **Requirement:** Daily OHLCV bars must be strictly bounded to Xetra continuous trading and closing auction (`MIC: XETR`), ignoring off-exchange retail prints.

#### 5. Raw, Split & Dividend Adjustment Consistency
- **Corporate Dividends:** German equities pay annual dividends post-Annual General Meeting (Hauptversammlung) in April–June, unlike quarterly US dividends. A €5 dividend on a €100 stock produces a single 5% price drop.
- **UCITS ETF Distribution Policy:**
  - *Accumulating (`Thesaurierend`, e.g. `EUNL.DE`, ISIN `IE00B4L5Y983`):* Fund automatically reinvests underlying dividends into portfolio NAV. Historical price return mirrors total return.
  - *Distributing (`Ausschüttend`, e.g. `EXSA.DE`, ISIN `DE0002635307`):* Fund pays periodic cash dividends to shareholders. Price drops on ex-dividend dates.
- **Requirement:** Technical pattern recognition (e.g. Stage 2 breakouts, ATR corridors) must use split-adjusted prices. For distributing ETFs, distribution events must be recorded to prevent classifying ex-dividend price drops as technical support breakdowns.

#### 6. EUR Presentation Separately from FX-Dependent Account Sizing
- **Native Currency Representation:** German securities trade natively in `EUR`. The Cockpit, chart interfaces, entry/exit ladders, and pre-flight modals format prices with `€` tokens dynamically rather than hardcoded `$` symbols (passing `currency="EUR"` through `PriceChart`, `OptimalEntryExitCard`, and `PreFlightChecklistModal`).
- **Hardened FX Rate Envelope Audit:**
  - In `confluence_engine.py`, cross-currency position sizing enforces an explicit four-part audit on any external FX quote envelope:
    1. *Direction Check:* Currency pair must strictly match `EUR/USD` (or inverted `USD/EUR`).
    2. *Provenance Verification:* Must cite an explicit, verifiable provider/source.
    3. *Freshness Window:* FX quote timestamp must be $\le 24$ hours ($\le 86,400$ seconds) old; stale rates are rejected.
    4. *Mathematical Finiteness:* Rate must be strictly positive, non-zero, non-NaN, and finite.
- **Fail-Closed Execution & Sizing Boundaries:**
  - In the absence of a certified FX rate envelope, position sizing returns `UNAVAILABLE (FX_CONVERSION_UNSUPPORTED)` with 0 executable shares.
  - Even when a verified FX rate envelope is present to calculate hypothetical share allocations for research visualization, live broker execution remains fail-closed with `executableShares = 0` and `isExecutable = False` under `HOLD_EXEC_001`.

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
   - `EODHDMarketFetcher` already exists in ARX; explicit per-provider mapping (`GERMAN_PILOT_PROVIDER_SYMBOL_MAP`) maps `.DE` to `.XETRA` for EODHD. `.DE` is strictly forbidden from being sent as raw `.DE` to EODHD.
   - EODHD configuration contract is unified via `resolve_eodhd_credential()`, giving precedence to `EODHD_API_KEY` and falling back to `EODHD_API_TOKEN` alias without leaking secrets. When unconfigured, fetchers cleanly return `None` without network activity or crashes.
   - **EODHD Environment & Entitlement Audit:** Auditing the local repository environment, Railway configuration variables, and production deployment contracts confirms that **EODHD is currently completely UNCONFIGURED and UNSUBSCRIBED (`is_configured() == False`)**. No active license, paid subscription tier, API key, or registered token exists in ARX runtime environments. EODHD is maintained strictly as an optional, dormant code adapter, not an active or compliant licensed data source.
   - `OpenFIGI` natively resolves structural subtypes, Composite FIGIs, and Share Class FIGIs for German assets when `exchCode="GY"` is passed or queries use `ID_ISIN`.
2. **Primary-Source Market Data Rights Matrix & Publication Status:**
   - **Active Data Provider Path:** Price data for German listings is currently retrieved via the `yfinance` open-source library querying Yahoo Finance web endpoints. `EODHDMarketFetcher` is implemented as an optional adapter but is unconfigured.
   - **Audited Primary Terms:** Yahoo Terms of Service (US & Global, updated November 30, 2026, accessible at `https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html`), specifically §7 ("Conduct") and §13 ("Commercial Use"), in conjunction with exchange-mandated data terms.
   - **Provider Entitlements & Permissions Matrix:**

| Usage Dimension | Provider Policy / Governing Contract Clause | Permission Verdict | Operational Impact on ARX Terminal |
| :--- | :--- | :---: | :--- |
| **1. Programmatic Acquisition** | **Yahoo TOS §7 ("Conduct"):** Expressly prohibits any robot, spider, scraper, deep link, or automated tool, program, or methodology to access, acquire, copy, monitor, or retrieve content without Yahoo's express written permission. Internal development or research does not create an exception to provider terms. | **`PROHIBITED`** | Automated backend fetching via `yfinance` lacks contractual authorization from Yahoo. Operates strictly in offline non-production research environments. |
| **2. Local Research & Retention** | **Yahoo TOS §7:** Prohibits systematic caching, compiling collections, databases, or directories of market data without express written permission. Personal manual lookups permitted; programmatic batch persistence is restricted. | **`PROHIBITED`** | Local caching in SQLite is restricted to bounded developer workstations for offline model calibration. Mass data harvesting is strictly avoided. |
| **3. Public Chart Display** | **Yahoo TOS §13 ("Commercial Use"):** Prohibits reproducing, duplicating, copying, selling, trading, reselling, or exploiting for any commercial purpose any portion of the Services or display of content. Exchange rules further prohibit redistribution of raw or visual pricing without an appropriate commercial agreement. | **`PROHIBITED`** | **Public interactive chart rendering on live web applications (Cloudflare Pages / `*.pages.dev`) is STRICTLY PROHIBITED.** Publication remains **`BLOCKED`**. |
| **4. Derived Analytics** | Proprietary mathematical transformations (e.g. Cornish-Fisher VaR, ATR volatility, Piotroski F-score, Stage Analysis). While calculated derived metrics are proprietary works of ARX, input market data lacks commercial redistribution terms. | **`UNRESOLVED`** | Status of derived indicators computed from non-contractually acquired public feeds is legally unsettled without explicit vendor safe-harbor terms, partner agreements, or commercial licenses. |
| **5. Redistribution & Raw API** | **Yahoo TOS §7 & §13; Deutsche Börse Xetra Redistribution Policy:** Retransmitting raw OHLCV bars, JSON API endpoints, or CSV downloads to third parties or end-users without a market data distributor agreement is strictly prohibited. | **`PROHIBITED`** | External data relaying, public API proxies, and raw quote dissemination are strictly excluded from the codebase and architecture. |

   - **EODHD Configuration Status in Inspected Environments:**
     - Auditing local repository configurations, Railway production environment variables, and hosted CI environments confirms that **`EODHD_API_KEY` and `EODHD_API_TOKEN` are unconfigured (`is_configured() == False`)**.
     - *Governance Note:* Missing credentials establish that EODHD is **"unconfigured in inspected environments"**, not that no account, subscription, or corporate agreement exists.
     - *Licensing Resolution Alternatives:* ARX does **not** assume that a bespoke direct Deutsche Börse exchange license is the sole viable path. Commercial resolution options include vendor redistribution tiers (e.g. EODHD commercial/extended plan with exchange licensing addendum), partner API agreements, or scoping public features to exclude real-time/delayed raw exchange quotes. When credentials are provided, `resolve_eodhd_credential()` respects canonical precedence (`EODHD_API_KEY` over `EODHD_API_TOKEN`) and maps symbols to `*.XETRA`.

3. **Public Preview Exposure Analysis & Authoritative Backend Publication Guard (Gate 3 Trace):**
   - **Evidence Distinction — Traced vs. Observed:**
     - *Source-Code Request Tracing:* Inspecting route definitions and authentication middleware established that unauthenticated requests to `/api/v1/analytics/{symbol}` would trace to `yf.Ticker(symbol).history(...)` on Railway.
     - *Zero Live Exposure Observed:* No live HTTP 200 was recorded or observed live against production Railway. Code tracing demonstrated the open route path, establishing the necessity of fail-closed enforcement before deployment.
   - **User / Browser Access Path:**
     - Users navigating to the public feature-branch preview (`https://feat-german-market-research.finance-xp8.pages.dev`) or commit previews interact with a client-side Next.js static export.
     - Frontend networking (`frontend/lib/api.ts`, `getApiBaseUrl()`) detects Cloudflare Pages hosting via `isCloudflarePagesHost(window.location.hostname)` and routes all API requests through the same-origin edge proxy `/api/backend/*`.
   - **Edge Proxy Function (`frontend/functions/api/backend/[[path]].ts`):**
     - Cloudflare Pages transparently forwards all `/api/backend/*` requests directly to `https://web-production-e370b.up.railway.app/api/v1/*`.
     - Forwarded requests attach incoming browser query parameters and forward to the active Railway production backend.
   - **Destination Backend Exposure Without Guard:**
     - On the deployed Railway production backend (`b5065863`), `api/middleware/api_key_auth.py` categorizes `GET /api/v1/analytics/{symbol}` and `GET /api/v1/analytics/setups/{symbol}` under `PUBLIC_RESEARCH_SPECS` (intentionally public research operations; no API key required).
     - In `api/routes/analytics.py`, `SYMBOL_REGEX = re.compile(r"^[A-Z0-9.\-_]{1,16}$")` admits `.DE` tickers.
     - Prior to the backend publication guard, source-code request tracing showed that a direct query to Railway would bypass authentication and invoke `yf.Ticker("SAP.DE").history(...)`.
     - Responses emit `Cache-Control: public, s-maxage=60` and `Cloudflare-CDN-Cache-Control: max-age=60`, instructing Cloudflare edge CDN to cache and publicly serve the data.
   - **Access Control Fallacies Rejected:**
     - US calendar defaults, absence of German tickers in autocomplete search, missing bundled fixtures, `noindex` robots headers, and operational holds (`HOLD_EXEC_001`, `HOLD_SCAN_001`, `HOLD_SEC_001`) do **NOT** act as network access controls against direct or manually entered queries.
     - Edge proxy substring filters (e.g. Cloudflare Functions) leave the public Railway API directly reachable and can be bypassed by URL-encoding (`%2E`) or path variations.
   - **Authoritative Shared Backend Publication Guard (`api/publication_guard.py`):**
     - *Authoritative Boundary:* Implemented as a small, shared backend guard executed at the ingress of all protected routes before provider acquisition or cached-data return (`/api/v1/analytics/{symbol}`, `/api/v1/analytics/setups/{symbol}`, `/api/v1/analytics/setups?tickers=...`, `/api/v1/volatility/{symbol}`, `/api/v1/etf/profile/{symbol}`, `/api/v1/etf/sectors/{symbol}`, `/api/v1/regimes/{symbol}`).
     - *Hostile-Input Safe Symbol Parsing:* Normalizes input using `analyst_dashboard/security_master/source_governance_policy.py:normalize_symbol_string` (strips whitespace/control characters, maps unicode lookalikes, normalizes delimiters `[/-]` to `.`, and handles URL-decoding). Arbitrary URL substring scanning is prohibited.
     - *Rejection Contract:* Querying any German pilot listing (`SAP.DE`, `VOW3.DE`, `EUNL.DE`, `EXSA.DE`) or exchange alias (`.XETRA`, `.FRA`, `.F`, `.GER`) or unique standalone ticker (`VOW3`, `EUNL`, `EXSA`) immediately raises `HTTP 403 Forbidden` with response headers `Cache-Control: no-store, no-cache, must-revalidate`.
     - *US Listing & ADR Invariance:* US ordinary listings (`AAPL`, `NVDA`, `SPY`, `BRK.B`) and US-listed ADRs (e.g. `SAP` on NYSE) are completely unaffected and pass without regression.
     - *Isolated Offline Research Override:* An explicit environment flag `ARX_ENABLE_OFFLINE_GERMAN_RESEARCH=1` allows offline test harnesses and model qualification suites to execute without raising HTTP 403.
     - *Edge Guards as Defense-in-Depth:* Edge proxy filtering in Cloudflare Pages is treated as an optional secondary layer, not the authoritative boundary.

4. **Official Xetra Session Boundaries & Daily-Bar Finality Semantics (Gate 4 Verification):**
   - **Authoritative Session Boundaries:** In accordance with official Deutsche Börse documentation (*Cash Market Trading Architecture Xetra T7*, Release 12.0):
     - *Continuous Trading:* 09:00:00 to 17:30:00 Europe/Berlin (CET/CEST).
     - *Closing Auction (`Schlussauktion`):* Begins at 17:30:00 with price determination starting at 17:35:00 and concluding with a randomized uncrossing end (*Zufallsendung*) of up to 30 seconds (17:35:00–17:35:30 Europe/Berlin).
     - *Post-Trading (`Nachhandel`):* 17:35:30 to 20:00:00 Europe/Berlin (order maintenance and trade inquiry; continuous order matching closed).
   - **Three-Tier Completion vs. Finalization Architecture:**
     1. *Calendar Close (17:30:00 Europe/Berlin):* Continuous electronic trading concludes.
     2. *Exchange Auction Completion (17:35:30 Europe/Berlin):* Randomized uncrossing window concludes (`ARX_XETRA_AUCTION_BUFFER = 5m 30s`). Daily bars evaluated prior to 17:35:30 remain `CURRENT_OPEN_SESSION`.
     3. *Provider Finalization & Next-Session Invariant:*
        - Auction uncrossing at 17:35:30 CET confirms matching completion, but downstream market data providers (`yfinance`, `EODHD`) do not provide instantaneous finality guarantees. Retrieval time, quote timestamps, and calendar rollover do not establish provider finality.
        - **Next Trading Session Invariant:** Without documented provider finality evidence, a daily bar remains excluded until the next scheduled exchange trading session opens: `now_utc >= cal.session_open(cal.next_session(date_str))`.
        - **Monday Session:** Monday's unverified bar remains excluded (`CURRENT_OPEN_SESSION`, `False, "CONSERVATIVELY_EXCLUDED_UNTIL_NEXT_TRADING_SESSION"`) overnight and across UTC midnight until Tuesday's session opens at 08:00 UTC (09:00 CET).
        - **Friday Session:** Friday's unverified bar remains excluded through Friday night, Saturday, Sunday, and exchange holidays until Monday's session opens at 08:00 UTC (09:00 CET).
        - **Verified Provider Timestamps:** When an authentic post-auction provider timestamp is verified (`p_ts >= session_close`), `PROVIDER_TIMESTAMP_POST_AUCTION_VERIFIED` is honored and the bar is completed immediately.
        - **Scheduled Non-Trading Closures:** Weekends (Saturdays/Sundays) and exchange holidays (e.g. Labour Day / Tag der Arbeit `2026-05-01`) return `INVALID_SESSION`, distinctly separated from missing expected sessions without synthetic interpolation.
   - **Downstream Pruning Across Indicators and Risk Engines (`api/routes/analytics.py`):**
     - In `validate_and_prune_daily_history`, `require_provider_finalization=True` is enforced across all daily bar evaluation paths.
     - **Unverified current-session daily bars are trimmed back to the last completed session and cannot enter technical indicators, moving averages, or Cornish-Fisher risk calculations.**

5. **No Broad Directory Ingestion Required:**
   - Ingesting all 15,000+ instruments listed on Deutsche Börse would cause directory bloat and maintainability issues.
   - The bounded 4-listing research pilot (`SAP.DE`, `VOW3.DE`, `EUNL.DE`, `EXSA.DE`) satisfies institutional capability proof with zero directory bloat. Broader DAX 40 + 10 ETFs coverage is deferred to future phases.
   - Seeded catalog metadata provides configuration defaults but defaults to `ClassificationStatus.UNVERIFIED` and `UNVERIFIED_REGISTRY_EVIDENCE` until verified against live OpenFIGI or official registry evidence.

6. **No Multi-Currency Portfolio Engine Required:**
   - Research workstation charting, technical analysis, and volatility scoring operate on relative price movements (%) and native currency units (`EUR`).
   - Sizing on USD accounts verifies direct (`EUR/USD`) and inverse (`USD/EUR`) quotes via trusted adapter provenance, enforcing timestamp freshness (<= 24h, non-future-dated) and mathematical finiteness.
   - In absence of a verified FX rate envelope, sizing fails closed to `UNAVAILABLE (FX_CONVERSION_UNSUPPORTED)` with 0 executable shares. Under `HOLD_EXEC_001`, executable shares remain strictly 0 even with valid research sizing.

7. **Baseline Compatibility with Deployed Production Backend (PR #334, `b5065863`):**
   - Deployed production backend incorporates PR #334 (`b5065863`).
   - PR #334 changes are strictly isolated to API key authentication and security routing (`api/middleware/api_key_auth.py`, `scripts/release/`, and `tests/test_api_key_auth_routing_security.py`).
   - PR #337 changes touch security master, analytics routes, confluence engine, asset discovery, EODHD fetcher, and frontend currency formatting.
   - Fully combined candidate branch `candidate/pr334-pr337-combined` was verified: zero file collisions, clean integration with deployed PR #334 and PR #335, all 34 German pilot unit and behavioral tests passed, and all 390 core backend regression tests passed.

---

## 6. Smallest Useful First Delivery Plan (Phased Roadmap)

### 6.1 Definition of Smallest Useful First Delivery
The smallest useful delivery is the **"Four-Listing Xetra Research Pilot"**:
- **Target Universe:** Bounded 4-listing research cohort:
  1. `SAP.DE` — ISIN `DE0007164600` (Ordinary Share)
  2. `VOW3.DE` — ISIN `DE0007664039` (Preferred Share / Dual-class)
  3. `EUNL.DE` — ISIN `IE00B4L5Y983` (Accumulating UCITS ETF)
  4. `EXSA.DE` — ISIN `DE0002635307` (Distributing UCITS ETF)
- **Functionality:** Full technical charting, moving averages, Stage Analysis, daily bar indicators, and Cornish-Fisher risk analysis in native `EUR` with `€` UI formatting.
- **Fail-Closed Enforcements:** SEC Form 4 insider flow, FINRA short interest, US earnings dates, and FX-dependent account sizing return explicit `UNAVAILABLE` states with honest explanations. Production publication remains `BLOCKED`.

---

### 6.2 Dependency-Ordered Implementation Sequence

```mermaid
flowchart TD
    Step1["Step 1: Security Master & OpenFIGI Adapter<br/>Parameterize venue context, add 'preference' mapping, prevent ADR/ordinary collisions"] --> Step2["Step 2: Exchange Calendar Binding & Caching<br/>Map XETR to Europe/Berlin; enforce 17:35:30 CET bar completion; isolate calendar cache"]
    Step2 --> Step3["Step 3: Price Fetcher Suffix Routing<br/>Explicit per-provider mapping (.DE vs .XETRA); optional EODHD guard & unified key contract"]
    Step3 --> Step4["Step 4: Pruning Guard Calendar Alignment<br/>Pass XETR exchange to validate_and_prune_daily_history; preserve 30-obs VaR floor"]
    Step4 --> Step5["Step 5: Analytical & FX Safety Gating<br/>Hardened FX envelope audit (direct & inverse); seed catalog isolation; zero-shares fail-closed"]
    Step5 --> Step6["Step 6: Frontend & Backend Qualification<br/>Execute tests/test_german_market_pilot.py (28/28 PASSED); candidate release CI suite verified"]
```

#### Step 1: Security Master & OpenFIGI Adapter Normalization (`IMPLEMENTED`)
- Parameterize `OpenFIGISubtypeAdapter.fetch_subtype_evidence` with venue context (`exch_code`, `mic_code`, `id_type`), distinguish composite vs venue FIGI, and treat ambiguous multi-venue matches as `UNVERIFIED`.
- Add `"preference": SecurityType.PREFERRED` to `MAPPING_TABLE` in `analyst_dashboard/security_master/openfigi_adapter.py`.
- In `normalization.py`, retain `isin`, `mic`, `share_class`, `currency`, `exchange_timezone`, `country_of_listing`. Prevent `SAP.DE` from colliding with US ADR `SAP` and `VOW3.DE` from colliding with ordinary `VOW`.

#### Step 2: Exchange Calendar Routing, Caching & 17:35:30 CET Session Completion (`IMPLEMENTED`)
- Add `XETR` and `XETRA` to `SUPPORTED_EXCHANGE_MAP` in `analyst_dashboard/analyzers/advanced_risk_analyzer.py` mapping to `("XETR", "Europe/Berlin")`.
- Enforce the 17:35:30 CET closing auction finalization rule in `get_daily_bar_session_state` (`ARX_XETRA_AUCTION_BUFFER = pd.Timedelta(minutes=5, seconds=30)`). In accordance with official *Deutsche Börse Cash Market Trading Architecture (Xetra T7 Release 12.0)*, price determination begins at 17:35:00 with up to 30 seconds randomized end (*Zufallsendung*). Bars evaluated before 17:35:30 (e.g. at 17:35:00 or 17:35:29) remain `CURRENT_OPEN_SESSION`.
- Fix multi-exchange calendar caching bug in `get_exchange_calendar` (`api/routes/analytics.py`) by replacing single `_XNYS_CALENDAR` with dictionary cache `_EXCHANGE_CALENDARS: Dict[str, Any] = {}`, preventing cache pollution between NYSE and Xetra.

#### Step 3: Market Data Fetcher Suffix Routing & Optional EODHD (`IMPLEMENTED`)
- In `analyst_dashboard/data/eodhd_fetcher.py`, establish explicit `GERMAN_PILOT_PROVIDER_SYMBOL_MAP` routing `.DE` to `.XETRA` for EODHD. Raw `.DE` is strictly forbidden from being sent to EODHD.
- Add `resolve_eodhd_credential()` giving precedence to `EODHD_API_KEY` and falling back to `EODHD_API_TOKEN` alias without leaking secrets. Add `is_configured()` guard ensuring EODHD is treated as optional: returns `None` without network activity or crashes when unconfigured.
- In `analyst_dashboard/data/asset_discovery.py`, add bounded `GERMAN_PILOT_CATALOG` searchable by ticker, ISIN, WKN, or company name.

#### Step 4: Daily History Pruning Calendar Alignment & Conservative Provider Finalization (`IMPLEMENTED`)
- In `api/routes/analytics.py`, pass resolved `exchange="XETR"` and enforce `require_provider_finalization=True` at all analytics call sites (`validate_and_prune_daily_history`).
- Prevents completed German bars from being pruned while US markets remain open after German close.
- Enforces conservative provider-finalization policy: unverified same-day daily bars without documented provider settlement guarantee (`provider_finalized=True`) are conservatively pruned back to the prior completed session. Unverified current-session bars cannot enter indicators or risk calculations.
- Preserve 30-observation floor for Cornish-Fisher VaR on Xetra assets.

#### Step 5: Analytical Gating, Boundary FX Envelope Audit & Seed Catalog Isolation (`IMPLEMENTED`)
- Cross-currency position sizing is audited and orchestrated at the API boundary (`api/routes/screener.py`), keeping `analyst_dashboard/analyzers/confluence_engine.py` restored byte-for-byte to its frozen baseline `73fa5987` (SHA-256: `544851fadf3e8c5e0ae3a4390cb7c94ef223c1d4aacf9e7c735ee1eda8404ce2`) to satisfy `FROZEN_ENGINE_MANIFEST_V2_5_3.json` without bypasses or weakening.
- The API boundary enforces an explicit audit on external FX quote envelopes: quote direction (`EUR/USD` direct or `USD/EUR` inverse via $1/r$ conversion), trusted institutional adapter provenance (`TRUSTED_FX_ADAPTER_SOURCES`: ECB, FED, EODHD, Interactive Brokers, Refinitiv, Bloomberg), freshness ($\le 24$ hours, non-future-dated), and mathematical finiteness.
- In absence of a verified envelope, returns `UNAVAILABLE (FX_CONVERSION_UNSUPPORTED)` with 0 executable shares.
- With a verified envelope, calculates hypothetical sizing for research visualization, while holding `executableShares = 0` and `isExecutable = False` under `HOLD_EXEC_001`.
- For same-currency trades (`currency == account_currency`), delegates directly to the frozen `ConfluenceEngine.calculate_position_size`.
- In `normalization.py`, seeded catalog records default to `ClassificationStatus.UNVERIFIED` and `UNVERIFIED_REGISTRY_EVIDENCE` without independent OpenFIGI evidence.
- Return explicit `UNAVAILABLE` status for US SEC Form 4 and FINRA ATS transparency.

#### Step 6: Bounded Qualification Suite, Release CI Runner & Frontend Verification (`PASSED`)
- **German Pilot Unit Test Suite (`tests/test_german_market_pilot.py`):** Expanded to **34/34 tests passing** (duration: 11.2s). Covers:
  1. Identity & collision prevention (`SAP.DE` vs US `SAP`, `VOW3.DE` vs `VOW`).
  2. Bounded discovery catalog queries.
  3. Calendar session state transitions (CET winter, CEST summer, Labour Day holiday, open US market hours, boundary seconds 17:35:00 vs 17:35:30).
  4. Daily-bar provider finalization semantics (distinguishing exchange uncrossing from downstream EOD settlement; conservative same-day exclusion at call sites).
  5. Unverified current-session bar exclusion from technical indicators and Cornish-Fisher risk calculations.
  6. Scheduled closures (weekends, German holidays) tested separately from missing expected exchange sessions without synthetic interpolation.
  7. Explicit provider symbol mapping (`.DE` -> `.XETRA`) and optional unconfigured EODHD.
  8. FX envelope safety audit: direct (`EUR/USD`) and inverse (`USD/EUR`) equivalence, untrusted source rejection, stale quote rejection, future-dated quote rejection, zero/negative rate rejection.
  9. 30-observation Cornish-Fisher sufficiency floor and unbridged session gaps.
  10. Corporate action integrity: 2:1 stock split (`SAP.DE`) raw vs adjusted return integrity, double-adjustment prevention, cash distribution vs accumulating NAV separation (`EXSA.DE`).
  11. SQLite persistence roundtrip.
  12. Downstream trailing unverified bar pruning overnight and across weekends/holidays until next scheduled exchange trading session opens.
  13. Authoritative backend publication guard across all protected routes (`analytics`, `tactical setups`, `volatility`, `ETF profile/sectors`, `regimes`) with hostile-input normalization, HTTP 403 Forbidden, and `Cache-Control: no-store` response headers.
- **Combined Candidate Lineage & Verification (`candidate/pr334-pr337-combined`):**
  - **Source Candidate Commit:** `db6091288ada6833fbef3cc3d41303ce26f62dad` (incorporating backend publication guard `api/publication_guard.py` and next-session finality enforcement `59075def10b23d4412d01d82c51ae1bb35d21cc9`)
  - **Manifest-Binding Commit:** `0dd864563c02588f4c3a2534d8dbf285b97e97dd` (117 manifest files bound)
  - **Verified Execution SHA:** `f650269f02fa7f30725955de8e836da4807f0f66`
  - **Receipt Commit:** `226e4f999cfb98ebb2d2e380eea14af8f8bfbc68`
  - **Feature-Branch Preview:** Cloudflare Pages preview at commit `59075def` (`https://feat-german-market-research.finance-xp8.pages.dev`) *(DO NOT EQUATE WITH COMBINED QUALIFIED CANDIDATE)*
  - **Hosted CI Release Qualification Run [46513574519](https://github.com/daakara/finance/actions/runs/46513574519):** **`PASS (RELEASE QUALIFIED)`**.
  - Release Qualification Suite Controls Summary:
    - **RQ-01 (Candidate Identity & Lineage):** `PASS` (lineage to base anchor `2eccc64a` verified).
    - **RQ-02 (Release Diff Integrity):** `PASS` (all 144 changed files match release manifest, 11/11 adversarial falsification controls passed, 12/12 Gate H attacks passed).
    - **RQ-03 (Backend Regression Suite):** `PASS` (**390 passed**, 1 warning across 25 regression test modules, including all 34 German pilot tests).
    - **RQ-SEC-EVIDENCE (SEC Evidence Integrity Suite):** `PASS` (**72 passed**).
    - **RQ-SEC-CANARY (NVDA Canary Executor Suite):** `PASS` (**150 passed**).
    - **RQ-04 (Frontend Regression & Parity):** `PASS` (Governor sizing engine: 17 passed; `tsc --noEmit` clean with 0 type errors; Spotlight: 6 passed; CDNS parity: 9 passed; SEC Form 4: 6 passed; Risk metrics: 8 passed; Radar operational truth & render: 10 passed; Radar category integrity: 5 passed; Pre-flight copy: 3 passed; Mobile chart truth: 8 passed).
    - **RQ-05 (Cross-Engine Invariants):** `PASS` (sizing floor, confluence truthfulness, risk copy).
    - **RQ-06 (Governance Invariants):** `PASS` (canonical backlog schema and multi-gate invariants verified).
    - **RQ-07 (Deployment Safety):** `PASS` (zero plaintext credentials in diff).
    - **RQ-08 (Artifact Provenance):** `PASS` (cryptographic tree and execution SHA binding verified).
    - **RQ-09 (Four-Way Cross-Platform Compatibility):** `PASS` (all 4 deployment combinations C1..C4 + 13 adversarial scenarios verified).
    - **RQ-10 (Configuration Integrity):** `PASS` (ratified production engine manifest `FROZEN_ENGINE_MANIFEST_V2_5_3.json` verified byte-for-byte).
    - **RQ-11 (Rollback Readiness):** `PASS` (0-DDL verified, rollback targets bound).
    - **RQ-13 (Financial Evidence & Decision Integrity):** `PASS` (transaction codes, coverage caps, synthetic suppression).
    - **RQ-12 (Final Qualification Aggregation):** `PASS (RELEASE QUALIFIED)`.

---

### 6.3 Lifecycle State Transition Matrix

In accordance with ARX Terminal governance, the five independent lifecycle states are recorded as follows:

| Subsystem / Capability | Assessment | Implementation | Qualification | Deployment | Operational Activation |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **4-Listing Pilot Universe** | **`COMPLETED`** | **`IMPLEMENTED_OFFLINE`** | **`OFFLINE_TESTED — RELEASE_QUALIFIED`** (34/34) | **`BLOCKED`** (Rights) | **`DISARMED / HELD`** (`HOLD_SCAN_001` ACTIVE) |
| **OpenFIGI & Subtype Mapping** | **`COMPLETED`** | **`IMPLEMENTED_OFFLINE`** | **`OFFLINE_TESTED — RELEASE_QUALIFIED`** | **`BLOCKED`** (Rights) | **`DISARMED / HELD`** |
| **XETR Calendar & Finalization** | **`COMPLETED`** | **`IMPLEMENTED_OFFLINE`** | **`OFFLINE_TESTED — RELEASE_QUALIFIED`** | **`BLOCKED`** (Rights) | **`DISARMED / HELD`** |
| **Cross-Currency FX Guard** | **`COMPLETED`** | **`IMPLEMENTED_OFFLINE`** | **`OFFLINE_TESTED — RELEASE_QUALIFIED`** | **`BLOCKED`** (Rights) | **`DISARMED / HELD`** |
| **Frontend Currency (`€`)** | **`COMPLETED`** | **`IMPLEMENTED_OFFLINE`** | **`OFFLINE_TESTED — RELEASE_QUALIFIED`** | **`BLOCKED`** (Rights) | **`DISARMED / HELD`** |
| **Production Publication** | **`COMPLETED`** | `DEFERRED` | `DEFERRED` | **`BLOCKED`** (Rights) | **`DISARMED / HELD`** |
| **DAX 40 + 10 ETFs Expansion** | **`ASSESSED`** | `DEFERRED` | `DEFERRED` | `DEFERRED` | **`DISARMED / HELD`** |
| **BaFin MAR 19 Ingestion** | **`OUT_OF_SCOPE`** | `EXCLUDED` | `EXCLUDED` | `EXCLUDED` | **`DISARMED / HELD`** (`HOLD_SEC_001` ACTIVE) |
| **Live Order Execution** | **`OUT_OF_SCOPE`** | `EXCLUDED` | `EXCLUDED` | `EXCLUDED` | **`DISARMED / HELD`** (`HOLD_EXEC_001` ACTIVE) |

---

### 6.4 Acceptance Criteria & Issue Ownership

All work is governed under existing ownership in **Issue #230** (*Radar discovery truth and coverage quality*), **Issue #166** (*Radar Master Tracker*), and canonical backlog item **`ARX-S4-RADAR-001`**:

1. **AC-GER-01 (Identity & Collision Prevention):** Security Master resolves `SAP.DE`, `VOW3.DE`, `EUNL.DE`, and `EXSA.DE` with ISIN, MIC, share class, currency (`EUR`), and exchange timezone (`Europe/Berlin`), preventing `SAP.DE` from colliding with US ADR `SAP` and `VOW3.DE` from colliding with ordinary `VOW`.
2. **AC-GER-02 (Calendar & Provider Finality):** Resolve the `XETR` calendar in `Europe/Berlin`, including DST and scheduled closures. The 17:35:30 auction buffer is an ARX eligibility policy, not a universal provider finality guarantee. Without documented provider finality evidence, exclude the bar until the next scheduled trading session opens; prevent NYSE calendar state from discarding otherwise eligible German bars.
3. **AC-GER-03 (FX Sizing Safety):** Position sizing for EUR assets on USD accounts fails closed to `UNAVAILABLE (FX_CONVERSION_UNSUPPORTED)` with 0 executable shares in absence of verified FX rate envelope.
4. **AC-GER-04 (Epistemic Honesty):** Unsupported US-only metrics (SEC Form 4, FINRA short interest, US earnings dates) display explicit `UNAVAILABLE` state chips without breaking the UI.
5. **AC-GER-05 (Zero Side Effects):** No changes to production databases, scheduler states, or SEC Form 4 pilot permissions. Production publication remains strictly `BLOCKED (MARKET_DATA_REDISTRIBUTION_RIGHTS_UNRESOLVED)`.
6. **AC-GER-06 (Baseline Compatibility with PR #334):** Confirmed zero-conflict compatibility with deployed production backend revision `b5065863`.



## 7. Resumption Plan — 2026-12-01

### 7.1 Verified scope and evidence

GitHub metadata was read on 2026-12-01 and reconciled on `docs/german-market-expansion-assessment` at commit `a635431596b0038e2642cdb2a4160113641f365a` (preserving SEC closeout and paper-capture records).

- **Hosted Release Qualification (`f80ff319` EODHD wiring):** PR #337 was updated to `f80ff319048cb6b0005675453959ca3f8580f7f0` (wiring `EODHDMarketFetcher.fetch_historical_candles()` for the 4 Xetra listings offline and removing the `yfinance` fallback). Hosted release qualification run [46629810066](https://github.com/daakara/finance/actions/runs/46629810066) passed (`RELEASE_QUALIFIED`, RQ-01..13) on combined execution SHA `6ff790a0b85fba27ebdf9027be16612b55f5401c` (manifest-bound source SHA `7ed47691e0e7d4568c9a211096bc6ff17b6db1f4`). Earlier hosted baseline run [46513574519](https://github.com/daakara/finance/actions/runs/46513574519) (`f650269f02fa7f30725955de8e836da4807f0f66`) is superseded for this candidate.
- **Local 7-Suite & Baseline Non-Regression Proof (Separate from Hosted CI):** Because `rq03_backend_regression.py` does not include `tests/test_german_market_pilot.py` or 6 analytics/security-master suites, those 7 suites were run locally on `6ff790a0b85fba27ebdf9027be16612b55f5401c` in a clean `.venv` (`117 passed, 4 failed, 0 skipped, 0 collection errors`, including `38 passed` in `tests/test_german_market_pilot.py`). PR #337 [comment 7309400845](https://github.com/daakara/finance/pull/337#issuecomment-7309400845) confirms all 4 local failures (`test_21_epoch2_manifest_and_denominator_accounting`, `test_08`, `test_09`, `test_10`) reproduced identically on pre-EODHD baseline `f650269f02fa7f30725955de8e836da4807f0f66`.
- **One-Time Private 4-Listing Provider Check:** PR #337 [comment 7310976112](https://github.com/daakara/finance/pull/337#issuecomment-7310976112) records a one-time private, single-user EODHD check on `6ff790a0b85fba27ebdf9027be16612b55f5401c` for `SAP.DE`→`SAP.XETRA`, `VOW3.DE`→`VOW3.XETRA`, `EUNL.DE`→`EUNL.XETRA`, and `EXSA.DE`→`EXSA.XETRA` (eligible `XETR` session `2026-11-30`, `EUR`, 253 bars, zero `yfinance` calls for German listings, fixture unfinished-bar exclusion `PASS`, and public `HTTP 403` `Cache-Control: no-store` guard `PASS` on cache hit). Credentials and raw OHLCV values are excluded.
- **Public Exposure Posture:** Public charts and derived metrics remain **BLOCKED** (`HTTP 403`) pending written EODHD commercial terms and confirmation of Deutsche Börse / Xetra rights.

Production entries elsewhere in this assessment are historical deployment observations. They have not been refreshed during this documentation-only resumption. Integration must compare against the then-serving frontend and backend; ancestry and a previously successful run do not establish current deployment compatibility.

### 7.2 Existing adapter & credential audit (2026-12-01)

- **Existing adapters:**
  - `EODHDMarketFetcher` (`analyst_dashboard/data/eodhd_fetcher.py`): Implemented and dormant. Explicitly maps the four pilot listings (`GERMAN_PILOT_PROVIDER_SYMBOL_MAP`: `SAP.XETRA`, `VOW3.XETRA`, `EUNL.XETRA`, `EXSA.XETRA`) and resolves credentials via `resolve_eodhd_credential()` (`EODHD_API_KEY` > `EODHD_API_TOKEN`). Instantiated in `api/routes/analytics.py`, though historical daily-bar fetches still invoke `yf.Ticker(...)`.
  - `yfinance` (`api/routes/analytics.py`): Active historical/analytics path for `.DE` in offline tests; blocked on public routes by `api/publication_guard.py`.
  - `AlpacaMarketFetcher` (`analyst_dashboard/data/alpaca_fetcher.py`): US equities IEX feed only; no Xetra coverage.
  - `OpenFIGI` (`analyst_dashboard/security_master/openfigi_adapter.py`): Reference identity/FIGI/ISIN/MIC resolution only; no OHLCV price history.
- **Credential presence (no secrets printed):** Local environment inspection confirmed `EODHD_API_KEY`, `EODHD_API_TOKEN`, `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY`, `POLYGON_API_KEY`, `OPENFIGI_API_KEY`, `FRED_API_KEY`, `FINNHUB_API_KEY`, `TWELVE_DATA_API_KEY`, `ALPHA_VANTAGE_API_KEY`, `TIINGO_API_KEY`, and `DATABENTO_API_KEY` are all `UNSET`. Only `.env.example` is present in inspected worktrees.

### 7.3 Provider comparison & permissions matrix (EOD-only, 4 Xetra listings)

Three options were evaluated against current primary provider documentation on 2026-12-01:

1. **Option A — EODHD (`EODHDMarketFetcher`, existing adapter):**
   - **Coverage & cost:** Covers all four Xetra listings (`SAP.XETRA`, `VOW3.XETRA`, `EUNL.XETRA`, `EXSA.XETRA`) with 30+ years EOD history. Self-serve *EOD Historical All-World* is **$19.99/mo** ($199.00/yr; $16.58/mo annual promo), 100,000 calls/day, 1,000 req/min (`https://eodhd.com/pricing`).
   - **Licensing split:** Self-serve pricing packages are strictly **Non-Professional / Personal Use** (`Terms and Conditions`, modified 2026-09-04, `https://eodhd.com/financial-apis/terms-conditions`). Commercial or external/public display requires a separate **Commercial License** quote via `sales@eodhistoricaldata.com` and exchange reporting where applicable (`Commercial vs Personal license use`, modified 2024-04-24, `https://eodhd.com/financial-apis/commercial-vs-personal-license-use`).
2. **Option B — Twelve Data (new adapter required):**
   - **Coverage & cost:** Covers Xetra (`XETR:SAP`, `XETR:VOW3`, `XETR:EUNL`, `XETR:EXSA`). Commercial *Venture* plan starts at **$149/mo** (610 API credits/min; $124/mo annual) and includes *External display data access* (`https://twelvedata.com/pricing-business`).
   - **Licensing caveats:** `Terms of Use` (Last updated 2026-11-28, `https://twelvedata.com/terms`) §2.2(c) permits non-reverse-engineerable derived data and §2.3(g) limits caching to documentation timeframes, while §3.1–3.3 make the customer solely responsible for third-party/exchange (Deutsche Börse) approvals, fees, and subscriber reporting. Requires building a new adapter.
3. **Option C — Yahoo Finance / `yfinance` (existing active path):**
   - **Licensing:** `Yahoo Terms of Service` (Last updated 2026-11-01, `https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html`) prohibits automated access/scraping without written permission and prohibits commercial reuse/display. Not viable for authorized or public delivery.

| Required use (4 listings, EOD) | EODHD Personal (*All-World*, $19.99/mo) | EODHD Commercial (Custom Quote) | Twelve Data Business (*Venture*, $149/mo+) | Yahoo / `yfinance` |
| :--- | :---: | :---: | :---: | :---: |
| **Automated EOD acquisition** | **`VERIFIED_PERMITTED`** *(if Non-Professional; currently no active key/account)* | **`UNRESOLVED`** *(requires written commercial quote)* | **`UNRESOLVED`** *(plan permits API; §3.1–3.3 Xetra clearance customer-borne)* | **`VERIFIED_RESTRICTED`** *(Yahoo TOS, 2026-11-01)* |
| **Storage, caching & backups** | **`VERIFIED_PERMITTED`** *(private non-commercial only; EODHD T&C 2026-09-04)* | **`UNRESOLVED`** *(retention/backup/deletion terms require contract)* | **`UNRESOLVED`** *(§2.3(g) limits caching to doc timeframes)* | **`VERIFIED_RESTRICTED`** *(Yahoo TOS, 2026-11-01)* |
| **Public historical charts** | **`VERIFIED_RESTRICTED`** *(EODHD T&C 2026-09-04 bans external display)* | **`UNRESOLVED`** *(requires commercial quote + Xetra display clearance)* | **`UNRESOLVED`** *(Venture allows external display, §3.1–3.3 Xetra rules apply)* | **`VERIFIED_RESTRICTED`** *(Yahoo TOS, 2026-11-01)* |
| **Public derived indicators & risk** | **`VERIFIED_RESTRICTED`** *(external sharing/display banned; private use permitted)* | **`UNRESOLVED`** *(must confirm non-reconstructability & Xetra rules)* | **`UNRESOLVED`** *(§2.2(c) allows non-reverse-engineerable derived data; §3.1–3.3 apply)* | **`VERIFIED_RESTRICTED`** *(Yahoo TOS, 2026-11-01)* |
| **Attribution, delay & cost** | 1 individual only; $19.99/mo ($199/yr) | **`UNRESOLVED`** *(custom quote, delay, attribution, Xetra reporting)* | $149/mo+ ($124/mo annual); attribution & Xetra terms per §2.2(e)/§3 | N/A (`PROHIBITED`) |

*Governing sources:* EODHD Terms and Conditions (modified 2026-09-04); EODHD Commercial vs Personal License Use (modified 2024-04-24); EODHD Pricing (`eodhd.com/pricing`); Twelve Data Terms of Use (updated 2026-11-28) & Business Pricing (`twelvedata.com/pricing-business`); Yahoo Terms of Service (updated 2026-11-01). Note: Deutsche Börse Market Data + Services delayed-data policy (`mds.deutsche-boerse.com`) waives fees for internal non-commercial use of 15-min delayed data, but commercial onward dissemination or fee-liable value-added services require a Market Data Dissemination Agreement (MDDA) unless cleared by the upstream vendor.

### 7.4 Recommended provider, unresolved questions & smallest next action

- **Recommended path:** **EODHD (`EODHDMarketFetcher`)**, EOD-only (`period=d`), bounded to `SAP.DE`, `VOW3.DE`, `EUNL.DE`, `EXSA.DE`, keeping `api/publication_guard.py` (`HTTP 403`) active on public routes until permissions are resolved. Reuses existing dormant adapter; no new provider/platform required.
- **Owner decision gate:**
  - *Path 1 (Private internal research only):* If used strictly by one Non-Professional individual for private research (no public web display), EODHD *EOD Historical All-World* ($19.99/mo) is `VERIFIED_PERMITTED`.
  - *Path 2 (Public web charts & derived indicators on `arx.itadakimasucapital.com`):* Must request a written EODHD Commercial License quote (`sales@eodhistoricaldata.com`) before enabling public German routes.
- **Exact unresolved questions for EODHD confirmation (do not contact or purchase yet):**
  1. Does an EODHD Commercial License cover **public web display** of EOD-only (`1d` post-close) historical charts for `SAP.XETRA`, `VOW3.XETRA`, `EUNL.XETRA`, and `EXSA.XETRA` on a free/public research site, and what is the exact monthly/annual fee?
  2. Does that commercial license include **Deutsche Börse / Xetra** EOD display and onward dissemination clearance, or are a separate Deutsche Börse MDDA, exchange fee, or user-inventory reporting required?
  3. Are **publicly displayed derived indicators and risk metrics** (Cornish-Fisher VaR, ATR, moving averages, Stage classification) — without raw OHLCV downloads — permitted, and what non-reconstructability or attribution requirements apply?
  4. What **server-side caching, database retention (SQLite/Postgres), and backup/deletion** obligations apply during and after subscription?
  5. What **post-close delay** (relative to Xetra `17:35:30 CET` uncrossing) and **attribution text** are mandated for public EOD chart display?
- **Smallest next implementation step (completed offline on PR #337 `f80ff319`):** `EODHDMarketFetcher.fetch_historical_candles()` is wired as the exclusive historical OHLCV source for the 4 German pilot symbols in `api/routes/analytics.py` (`yfinance` fallback removed), while `api/publication_guard.py` keeps public German routes `HTTP 403` blocked until written EODHD commercial terms and Deutsche Börse / Xetra rights are confirmed.

### 7.5 Quality gates and acceptance criteria

1. **Documentation integration:** PR #336 preserves `a635431596b0038e2642cdb2a4160113641f365a` and SEC closeout / paper-capture records, with diff limited to German-market assessment Section 7.
2. **Provider decision:** Account entitlement, agreement/version, permitted acquisition/storage/display/derived uses, restrictions, and incremental cost are recorded; missing commercial terms remain `UNRESOLVED`.
3. **End-to-end qualification after permissions:** Only after acquisition is authorized, run a bounded four-listing check through actual acquisition, normalization, API response, and UI using the selected provider (`EODHD`). Reuse existing 390/34 qualification evidence for unchanged code.
4. **Public-route guard:** `api/publication_guard.py` remains enforced (`HTTP 403`) on all public German acquisition/publication routes and `ARX_ENABLE_OFFLINE_GERMAN_RESEARCH` remains unset in public production/previews until commercial display permissions and E2E checks pass.

**Current disposition:** OFFLINE_EODHD_QUALIFIED_AND_PRIVATE_VERIFIED; PUBLIC_DISPLAY_BLOCKED (pending written EODHD commercial terms and Deutsche Börse / Xetra rights). No production deployment, vendor outreach, purchase, scheduled ingestion, universe expansion, SEC grant change, scanner activation, or trading authorization is created by this update.
