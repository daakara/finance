# ARX Issue #165 Recurring Form 4 Cohort Pilot Preparation & Qualification Receipt

**Target Pilot:** Bounded Ten-Issuer Recurring SEC Form 4 Pilot (`RECURRING_10_ISSUER_FORM4_PILOT`)  
**Trial Identifier:** `ARX-TRIAL-10-ISSUER-001`  
**Governed Universe:** `UB-US-EQUITIES-20261025-001` (10 Issuers: NVDA, AAPL, MSFT, AMZN, GOOGL, META, TSLA, BRK-B, JPM, V)  
**Candidate Release Commit:** `1063a10fed1ed312feadeb671980a642e757e601`  
**Candidate Branch:** `codex/sec-recurring-cohort-pilot`  
**Runbook Document:** [docs/reports/SEC_RECURRING_COHORT_PILOT_165.md](file:///Users/iDavid/Projects/finance-cohort-pilot-165/docs/reports/SEC_RECURRING_COHORT_PILOT_165.md)  
**Audit Timestamp:** `2026-11-25T15:35:00Z` (Preparation) | `2026-11-30T17:15:00Z` (Slot 1 `MISSED`) | `2026-12-01T06:21:23Z` (Slot 3 Reconciled Closeout)  
**Overall Readiness & Closeout Verdict:** **`SLOT_3_COMPLETED — DISARMED_STANDBY_WITH_RECORDED_EXCEPTIONS`** (Preparation gates passed; Slot 1 `c5986d3f` remained `MISSED_FAIL_CLOSED`; separate evening grant `c71e8432` executed Slot 3 `COMPLETED` cleanly on `2026-11-30T21:30:03–21:30:09Z` with `0` new filings, warmup exception `~12.5m < 15m` recorded, request pacing `UNVERIFIED` from persisted bounds, R2 manifest restore status `PENDING_VERIFICATION` vs pre-arming session transcript restore at `20:52:53Z` reconciled, cumulative trial charge `40 / 120`, and worker restored to `DISABLED` standby at `21:31:08Z`)

---

## 1. Executive Summary & Gate Verification Matrix

In accordance with [SEC_RECURRING_COHORT_PILOT_165.md](file:///Users/iDavid/Projects/finance-cohort-pilot-165/docs/reports/SEC_RECURRING_COHORT_PILOT_165.md) and candidate commit `1063a10fed1ed312feadeb671980a642e757e601`, all four gates were audited against live production infrastructure (Railway project `a339a92a-7236-4ac0-9a3a-d7ad440f9690`, PostgreSQL 16 service `467bc533-e76f-45b5-b4ce-117554ce2e3b`, Cloudflare R2 bucket `arx-smart-money-backups`, and live public API endpoints).

| Gate | Category | Evaluation Criteria | Verification Evidence & Method | Status |
| :--- | :--- | :--- | :--- | :---: |
| **GATE 1** | Worker & Production Authority State | Dedicated worker deployment, release SHA, SEC role DISABLED, unheld canonical advisory lock, non-owner Web API, frozen snapshot, operational holds intact. | Authenticated read-only SQL: `pg_locks` = 0 held advisory locks; Railway Worker `380acddd` with `ARX_SEC_EGRESS_ROLE=DISABLED`; Web `56e38249` with `ARX_SEC_EGRESS_ROLE=DISABLED`; Snapshot = `SNAP_SM_1792939989_48f30db6`; all operational holds active. | **`PASS`** |
| **GATE 2** | Dual-Database & Backup Isolation | Isolated PostgreSQL 16 DB `finance_smart_money_cohort_001` exists; schema V2 applied; roles configured; off-host backup prefix `cohort-pilot/ARX-TRIAL-10-ISSUER-001` configured; initial backup written and verified restorable. | Authenticated SQL: `finance_smart_money_cohort_001` provisioned with 12 tables and 4 triggers; 10 issuers seeded; `smart_money_ingestion` least-privilege verified. Initial backup `sm-backup-20261125T152454Z-024657a3` (30,085 B, SHA `523ffd72...`) uploaded to R2 and verified via `BackupRestoreVerifier` into disposable target `finance_cohort_restore_test` (`VERIFIED_RECOVERABLE`). Ephemeral target cleaned up. Canonical DB and Web API completely untouched. | **`PASS`** |
| **GATE 3** | Candidate Qualification & Disabled Rehearsal | Candidate `1063a10f` qualified offline; deployed to Railway `smart-money-worker` in disabled mode; running SHA, dual-DB routing, zero SEC transmissions, and disabled recovery path verified. | Deployed candidate `1063a10fed1ed312feadeb671980a642e757e601` via deployment `c929361d-11b4-4cf2-b624-7304a88528f0` (`SUCCESS`). Worker entered `STANDBY` loop cleanly without crash looping. Dual DB configuration: canonical `finance_smart_money` for advisory lock, `finance_smart_money_cohort_001` for evidence. Authenticated SQL confirmed 0 advisory locks held and 0 SEC transmissions (`count = 0`). Safe disabled recovery demonstrated. | **`PASS`** |
| **GATE 4** | Draft Owner Authorization | 1 SEC dissemination day (provisional Monday, 30 Nov 2026), 3 Berlin/UTC windows, 10 governed issuers, 4 req/issuer/slot cap, 40/slot cap, 120 total, $\le 5$ req/s limiter, cryptographic release binding. | Complete drafted Owner Authorization decree reconfirmed for provisional Monday, 30 November 2026, specifying UTC/Berlin windows, rate limits, 10 CIK mappings, stop protocol, failure taxonomy, and cryptographic parameter bindings. | **`READY`** |

---

## 2. Gate 1 — Worker & Production Authority State (VERIFIED `PASS`)

1. **Dedicated Railway Worker Service:**
   - Service ID: `380acddd-8f0b-49cf-99db-59ecbf1a7aae` (`smart-money-worker`)
   - Project ID: `a339a92a-7236-4ac0-9a3a-d7ad440f9690` (`tranquil-radiance`)
   - Environment ID: `11cad5e1-358e-430e-84fc-189953cff48a` (`production`)
   - Deployed Release SHA: Bound to `1063a10fed1ed312feadeb671980a642e757e601` (`codex/sec-recurring-cohort-pilot`).
   - Effective SEC Role: `ARX_SEC_EGRESS_ROLE=DISABLED`, `ARX_CONTINUOUS_INGESTION_AUTHORIZED=false`.
   - Previous Trial Lease: `ARX-TRIAL-2026-NVDA-AAPL-001` grant `e515fb281d84233aef39af809f769a7d` expired at `2026-11-25T02:35:00Z`. Worker is strictly **DISABLED**.

2. **Canonical PostgreSQL Advisory Lock:**
   - Authenticated SQL query:
     ```sql
     SELECT pid, mode, granted, classid, objid FROM pg_locks WHERE locktype = 'advisory';
     ```
   - Result: Exactly `0` advisory locks held across all sessions (`[]`).
   - Canonical `SEC_EGRESS_OWNER` lock (`401007311509093371`) is **completely unheld**.
   - Queue table `sm_run_requests` (in canonical DB): `0` pending, `0` running, `0` retry-eligible items.

3. **Web API Service Non-Owner Role:**
   - Service ID: `56e38249-b78c-4a60-80d7-303ce7451bd8` (`web`)
   - Environment variables: `ARX_SEC_EGRESS_ROLE=DISABLED`, `SMART_MONEY_DATABASE_ROLE=smart_money_web`.
   - Web API is strictly a read-only non-owner client.

4. **Active Serving Snapshot & Operational Holds:**
   - Table `scanner_active_snapshots`: Exactly 1 row:
     - `scan_type`: `SMART_MONEY`
     - `active_snapshot_id`: `SNAP_SM_1792939989_48f30db6`
     - `published_at`: `2026-10-25 14:53:08.944349+00:00`
     - `published_by`: `RUN_SM_1792939989_bb71ef`
   - Operational Holds in effect: `HOLD_SEC_001` (continuous ingestion held), `HOLD_SCAN_001` (`VCP_NATURAL_SCHEDULER_ENABLED=0`), `HOLD_EXEC_001` (trading prohibited), `PHASE_3_HOLD`, `ARX_CONFLUENCE_INTEGRITY_HOLD`, `PHASE_A3_UX_HOLD`. All holds remain strictly active.

---

## 3. Gate 2 — Dual-Database & Backup Isolation (VERIFIED `PASS`)

1. **Database Provisioning (`finance_smart_money_cohort_001`):**
   - Provisioned on Railway PostgreSQL 16 service `467bc533-e76f-45b5-b4ce-117554ce2e3b`.
   - Applied Smart Money schema V2 via `initialize_postgres_schema(release_sha="1063a10fed1ed312feadeb671980a642e757e601")`.
   - Created all 12 core tables: `form4_parsed_transactions`, `form4_raw_filings`, `governed_issuers`, `scanner_active_snapshots`, `scanner_snapshots`, `sm_amendments`, `sm_audit_events`, `sm_reconciliation_receipts`, `sm_run_requests`, `sm_schema_migrations`, `sm_source_availability_ledger`, `sm_source_gaps`.
   - Created all 4 immutability triggers: `trg_raw_filings_immutable`, `trg_receipts_append_only`, `trg_snapshots_append_only`, `trg_audit_append_only`.
   - Role permissions applied via `postgres_roles.sql`: granted least-privilege access to `smart_money_ingestion`.

2. **Cohort Issuers Seeded:**
   - Exact 10 governed cohort issuers copied from canonical `governed_issuers`: NVDA, AAPL, MSFT, AMZN, GOOGL, META, TSLA, BRK-B, JPM, V.
   - Universe ID: `UB-US-EQUITIES-20261025-001`.

3. **In-Code Isolation Fencing Verification:**
   - `verify_cohort_database(conn_cohort, evidence=True)`: **`PASS`**
   - `verify_cohort_database(conn_cohort, evidence=False)`: **`PASS`** (Correctly raised `COHORT_PILOT_DATABASE_ISOLATION_REQUIRED`, confirming that the isolated pilot database is strictly rejected as an owner-lock target).

4. **Off-Host Backup Creation to Cloudflare R2:**
   - Storage destination: Cloudflare R2 bucket `arx-smart-money-backups` under prefix `cohort-pilot/ARX-TRIAL-10-ISSUER-001`.
   - `verify_cohort_backup_destination(adapter)`: **`PASS`**.
   - Backup creation receipt:
     - `backup_id`: `sm-backup-20261125T152454Z-024657a3`
     - `artifact_sha256`: `523ffd726a0270c993831b9b122a9166f46e4b6b5a933cab44a966b74c7a7f8c`
     - `artifact_size_bytes`: 30,085 bytes
     - Status: `SUCCESS`, uploaded and cryptographically verified.

5. **Disposable Target Restore & Integrity Verification:**
   - Created ephemeral PostgreSQL database `finance_cohort_restore_test` on Railway PostgreSQL 16.
   - Executed `BackupRestoreVerifier.verify_backup()`:
     - Verification Scope: `ISOLATED_RESTORE_STRUCTURE_AND_APPLICATION_READ`
     - Status: **`VERIFIED_RECOVERABLE`**
     - Restored Tables: Exactly 12 / 12 verified.
     - Restored Triggers: Exactly 4 / 4 immutability triggers verified.
     - Row counts verified: `governed_issuers` = 10, `sm_schema_migrations` = 2, `sm_audit_events` = 3, all queue/filing tables = 0.
     - Verified at: `2026-11-25T15:25:50Z`
   - Ephemeral database `finance_cohort_restore_test` safely dropped and cleaned up.

6. **Public API Isolation & Canonical DB Preserved:**
   - Canonical database `finance_smart_money` remains completely untouched (17 filings, active snapshot `SNAP_SM_1792939989_48f30db6`).
   - Web API service `56e38249` connects strictly to `finance_smart_money` via role `smart_money_web` and has zero routing to `finance_smart_money_cohort_001`.

---

## 4. Gate 3 — Candidate Qualification & Disabled Rehearsal (VERIFIED `PASS`)

1. **Exact Candidate Release Commit:**
   - Commit SHA: `1063a10fed1ed312feadeb671980a642e757e601`
   - Branch: `codex/sec-recurring-cohort-pilot`
   - Reused verified qualification evidence of 153 passing offline tests.

2. **Railway Worker Deployment Rehearsal:**
   - Service: `smart-money-worker` (`380acddd-8f0b-49cf-99db-59ecbf1a7aae`)
   - Source: connected to `daakara/finance@codex/sec-recurring-cohort-pilot`.
   - Deployment ID: `c929361d-11b4-4cf2-b624-7304a88528f0`
   - Deployment Status: **`SUCCESS`**
   - Configured Environment Variables on Worker:
     - `ARX_RELEASE_SHA`: `1063a10fed1ed312feadeb671980a642e757e601`
     - `ARX_SEC_EGRESS_ROLE`: `DISABLED`
     - `ARX_CONTINUOUS_INGESTION_AUTHORIZED`: `false`
     - `ARX_CONTINUOUS_AUTH_SCOPE`: `RECURRING_10_ISSUER_FORM4_PILOT`
     - `ARX_TRIAL_ID`: `ARX-TRIAL-10-ISSUER-001`
     - `ARX_BACKUP_PREFIX`: `cohort-pilot/ARX-TRIAL-10-ISSUER-001`
     - `SMART_MONEY_DATABASE_URL`: `postgresql://smart_money_ingestion:...@postgres.railway.internal:5432/finance_smart_money` (Canonical owner lock target)
     - `SMART_MONEY_COHORT_PILOT_DATABASE_URL`: `postgresql://smart_money_ingestion:...@postgres.railway.internal:5432/finance_smart_money_cohort_001` (Isolated evidence target)

3. **Demonstrated Disabled Recovery Path & Container Health:**
   - Container startup logs from deployment `c929361d-11b4-4cf2-b624-7304a88528f0`:
     ```
     Starting Container
     2026-11-25 15:31:57,197 [INFO] smart_money.worker: Worker Sentry telemetry initialized with subsystem=smart_money.
     2026-11-25 15:31:57,197 [INFO] smart_money.worker: Worker worker-1-1795620716 operating in STANDBY mode: ARX_SEC_EGRESS_ROLE is not OWNER (UNAUTHORIZED_WORKER_ROLE: Worker requires ARX_SEC_EGRESS_ROLE=OWNER. Active role is 'DISABLED'.).
     2026-11-25 15:31:57,197 [INFO] smart_money.worker: Worker worker-1-1795620716 entered STANDBY loop (status=STANDBY).
     ```
   - **Stability Verified:** Container operates stably in the `STANDBY` loop without crashing or restart looping, demonstrating the safe disabled recovery path and resolving the historical crash condition of `bba68cfb`.

4. **Zero Live SEC Wire Transmissions:**
   - Authenticated SQL verification across both canonical and cohort databases:
     - Canonical `form4_raw_filings`: exactly 17 rows (unchanged).
     - Cohort `form4_raw_filings`: exactly 0 rows (`count = 0`).
   - Outbound SEC egress: **`0 requests sent`**.

5. **In-Code Request/Slot Failure Semantics vs. Operator Pilot Stop:**
   - **In-Code Request/Slot Failure:**
     SEC HTTP 429, corrupt catalog JSON, or XML structural failure marks the active slot as `FAILED`, retains the 40-request upfront reservation charge in the quota ledger, leaves raw filings unmodified, and avoids advancing checkpoints. It does **not** stop subsequent scheduled slots in code.
   - **Operator Emergency Stop:**
     An observed HTTP 429 response or catalog discrepancy requires the operator to execute the Emergency Stop command to halt subsequent slots.

6. **Demonstrated Rollback Target:**
   - Re-deploy release `2eccc64a2cb3c649ad4d584a942285a6406d1ce0` (deployment `bba68cfb` or branch `release/production`) with `ARX_SEC_EGRESS_ROLE=DISABLED`.

---

## 5. Gate 4 — Reconfirmed Draft Owner Authorization Decree

The proposed pilot window remains provisional for **Monday, 30 November 2026** (an upcoming standard trading day and SEC EDGAR dissemination day).

```markdown
# ARX Owner Authorization Decree — Issue #165 SEC Recurring Cohort Pilot

## 1. Pilot Identification & Scope Binding
- Pilot Scope: RECURRING_10_ISSUER_FORM4_PILOT
- Trial Identifier: ARX-TRIAL-10-ISSUER-001
- Universe Identifier: UB-US-EQUITIES-20261025-001
- Bound Release Commit SHA: 1063a10fed1ed312feadeb671980a642e757e601
- Target Worker Service: 380acddd-8f0b-49cf-99db-59ecbf1a7aae (smart-money-worker)
- Running Rehearsal Deployment: c929361d-11b4-4cf2-b624-7304a88528f0
- Rollback Anchor: bba68cfb-f3cd-4d2d-afb0-05415999fe56 (Release SHA 2eccc64a)

## 2. Governed Ten-Issuer Cohort (Ticker & SEC CIK Pairs)
1. NVDA   | CIK: 0001045810
2. AAPL   | CIK: 0000320193
3. MSFT   | CIK: 0000789019
4. AMZN   | CIK: 0001018724
5. GOOGL  | CIK: 0001652044
6. META   | CIK: 0001326801
7. TSLA   | CIK: 0001318605
8. BRK-B  | CIK: 0001067983
9. JPM    | CIK: 0000019617
10. V     | CIK: 0001403161

## 3. Dissemination Windows (Provisional: Monday, 30 November 2026)
| Event | Europe/Berlin (CET = UTC+1) | America/New_York (EST = UTC-5) | UTC |
| :--- | :--- | :--- | :--- |
| Grant Effective | 15:00:00 CET | 09:00:00 EST | 14:00:00 UTC |
| Slot 1 Dissemination | 15:15:00 – 15:25:00 CET | 09:15:00 – 09:25:00 EST | 14:15:00 – 14:25:00 UTC |
| Slot 2 Dissemination | 19:00:00 – 19:10:00 CET | 13:00:00 – 13:10:00 EST | 18:00:00 – 18:10:00 UTC |
| Slot 3 Dissemination | 22:30:00 – 22:40:00 CET | 16:30:00 – 16:40:00 EST | 21:30:00 – 21:40:00 UTC |
| Grant Expiry | 22:41:00 CET | 16:41:00 EST | 21:41:00 UTC |

## 4. Transmission Quotas & Rate Bounds
- Attempts per Slot: Exactly 1 durable attempt (no automatic retry advancement on failure).
- Processing Deadline per Slot: 60 seconds.
- Slot Request Reservation: 40 requests charged up front per slot (never refunded).
- Transmissions per Issuer per Slot: Max 4 transmissions.
- Transmissions per Slot: Max 40 transmissions.
- Total Pilot Transmissions: Max 120 transmissions across all 3 slots.
- Egress Rate Limiter: Shared max 5.0 requests/second.
- Transmission Accounting: All HTTP wire transmissions counted (including redirects, fallbacks, and 4xx/5xx responses).
- Ingestion Boundary: Form 4 and Form 4/A only, ingested strictly into isolated DB finance_smart_money_cohort_001.
- Exclusions: No historical back-traversal, no scoring calculation, no public snapshot publication, no scanner trigger, no trading.

## 5. Emergency Stop & Rollback Procedure
1. Operator Emergency Stop Trigger:
   Set `ARX_CONTINUOUS_INGESTION_AUTHORIZED=false` and `ARX_SEC_EGRESS_ROLE=DISABLED` via Railway CLI:
   ```bash
   railway variable set ARX_CONTINUOUS_INGESTION_AUTHORIZED=false ARX_SEC_EGRESS_ROLE=DISABLED \
     -p a339a92a-7236-4ac0-9a3a-d7ad440f9690 -e 11cad5e1-358e-430e-84fc-189953cff48a -s 380acddd-8f0b-49cf-99db-59ecbf1a7aae
   ```
2. Automated Fail-Closed Conditions:
   The worker immediately aborts and releases its owner lock upon:
   - Loss of PostgreSQL advisory lock (401007311509093371)
   - Pre- or post-slot backup verification failure
   - Corrupt or unverifiable catalog checksum
   - Expiration or modification of grant ID / timestamp
   - Missing or misconfigured database isolation
3. Operator-Initiated Stop for 429 or Discrepancies:
   Because HTTP 429 marks an individual slot as FAILED in code without automatically canceling subsequent slots, observing a 429 requires the operator to immediately execute the Emergency Stop Trigger above.
4. Rollback Procedure:
   Redeploy release 2eccc64a2cb3c649ad4d584a942285a6406d1ce0 with `ARX_SEC_EGRESS_ROLE=DISABLED`.
```

---

## 6. Final Status & Conclusion

- **Gate 1:** **`PASS`** (Worker non-owner state, unheld advisory lock, API non-owner role, holds intact)
- **Gate 2:** **`PASS`** (Isolated DB `finance_smart_money_cohort_001` provisioned, V2 schema and roles applied, initial backup created to R2 and verified restorable)
- **Gate 3:** **`PASS`** (Candidate `1063a10fed1ed312feadeb671980a642e757e601` deployed to Railway worker via `c929361d-11b4-4cf2-b624-7304a88528f0`; stable STANDBY loop verified; zero SEC transmissions; dual-DB routing verified)
- **Gate 4:** **`READY`** (Draft Owner Authorization decree reconfirmed for provisional Monday, 30 November 2026)

**Final Verdict:** **`READY FOR OWNER AUTHORIZATION`**  
*(Execution stopped before applying any live grant or enabling SEC egress. Exactly ZERO live SEC requests sent.)*

---

## 7. Authorization Record Reconciliation

1. **Reconciliation of Commits `cacc5acd` and `7218334d`:**
   - **Authoritative Owner Approval:** The original owner approval covered strictly preparation (Gate 2 provisioning) and rehearsal (Gate 3 disabled candidate deployment) with the mandatory instruction: *"Stop before applying any grant or enabling SEC egress. Return READY FOR OWNER AUTHORIZATION only if both gates pass. Keep 30 November provisional."*
   - **Discrepancy in `7218334d`:** The claim in commit `7218334d` that an operational owner grant (`b84f3c990264b3017a123f81e0129cd4`) was granted and that 30 November was confirmed authorized was unconfirmed and premature.
   - **Reconciled Status:** Retracted unissued grant reference and reconciled active work register to `HOLD (READY FOR OWNER AUTHORIZATION)` at `39805309`.

---

## 8. Owner Authorization Decree & Pre-Arming Settlement (Monday, 30 November 2026)

On 2026-11-28, the Owner formally updated and issued the binding operational authorization decree for ARX Issue #165 (`ARX-TRIAL-10-ISSUER-001`), moving the pilot from Tuesday, 1 December 2026 to Monday, 30 November 2026 (superseding Tuesday's reservation; Tuesday is strictly NOT authorized; both dates must not be left authorized) and authorizing **one supervised natural slot only**.

### 1. Authoritative Decree Parameters & Deterministic Grant ID
- **Assigned Grant Identifier:** `c5986d3f8980fed2ef2f153306536b21` (32-hex format `^[a-f0-9]{32}$`)
- **Pilot Scope:** `RECURRING_10_ISSUER_FORM4_PILOT`
- **Trial Identifier:** `ARX-TRIAL-10-ISSUER-001`
- **Governed Universe:** `UB-US-EQUITIES-20261025-001`
- **Bound Release Commit SHA:** `1063a10fed1ed312feadeb671980a642e757e601` (`codex/sec-recurring-cohort-pilot`)
- **Governed Cohort (10 Issuers):**
  1. NVDA (CIK: `0001045810`)
  2. AAPL (CIK: `0000320193`)
  3. MSFT (CIK: `0000789019`)
  4. AMZN (CIK: `0001018724`)
  5. GOOGL (CIK: `0001652044`)
  6. META (CIK: `0001326801`)
  7. TSLA (CIK: `0001318605`)
  8. BRK-B (CIK: `0001067983`)
  9. JPM (CIK: `0000019617`)
  10. V (CIK: `0001403161`)

### 2. Operational Validity Window & Single Natural Slot Schedule
The grant is valid strictly on **Monday, 30 November 2026** for one natural slot only (Tuesday, 1 December is superseded and not authorized):
- **Full Validity Window:** 15:00:00 to 15:35:00 CET (14:00:00 to 14:35:00 UTC) — 2,100 seconds total window ($\le 86,400\text{ s}$, single NY business day).
- **Single Natural Slot Window (1 Attempt Only):**
  - **Natural Slot:** 15:15:00 – 15:25:00 CET (14:15:00 – 14:25:00 UTC / 09:15:00 – 09:25:00 EST)
  - Slots 2 and 3 are removed and not authorized.

### 3. Rate Limits & Evidence Containment
- **Transmission Quotas:** Max 4 transmissions/issuer/slot; 40 transmissions upfront reservation charge; 40 total transmissions max across pilot.
- **Wire Rate Limiting:** Shared rate limiter $\le 5.0$ requests/second.
- **Evidence Storage:** Ingestion strictly into isolated PostgreSQL 16 DB `finance_smart_money_cohort_001`.
- **Coordination Lock:** Canonical DB `finance_smart_money` used strictly for session advisory lock `401007311509093371`.
- **Dedicated Backup Prefix:** `cohort-pilot/ARX-TRIAL-10-ISSUER-001` in Cloudflare R2 bucket `arx-smart-money-backups`.

### 4. Continuous Standby Invariant & Pre-Arming Protocol
- **Current Standby State:**
  - Railway worker `smart-money-worker` (`380acddd`) remains in deployment `c929361d-11b4-4cf2-b624-7304a88528f0` running candidate `1063a10fed1ed312feadeb671980a642e757e601`.
  - Worker environment remains strictly:
    `ARX_SEC_EGRESS_ROLE=DISABLED`
    `ARX_CONTINUOUS_INGESTION_AUTHORIZED=false`
  - Canonical PostgreSQL advisory locks = 0.
  - Zero live SEC transmissions (`count = 0`).
  - Frozen snapshot `SNAP_SM_1792939989_48f30db6` and all operational holds (`HOLD_SEC_001`, `HOLD_SCAN_001`, `HOLD_EXEC_001`, `PHASE_3_HOLD`, `ARX_CONFLUENCE_INTEGRITY_HOLD`, `PHASE_A3_UX_HOLD`) remain intact.
- **Pre-Arming Execution Sequence (Monday, 30 November 2026):**
  1. **Clock Verification:** Ensure wall-clock time $\ge$ 15:00:00 CET (14:00:00 UTC). Prior to this timestamp, `continuous_authorization.py` raises `CONTINUOUS_AUTH_NOT_YET_VALID`.
  2. **Fresh Scoped Off-Host Backup ($\le 12\text{ h}$ old):** Create and verify a fresh baseline backup in R2 under `cohort-pilot/ARX-TRIAL-10-ISSUER-001` with verified disposable restore rehearsal no older than 12 hours prior to arming.
  3. **Same-Day Preflight Gates:** Verify qualified deployed SHA (`1063a10f`), database isolation (`finance_smart_money_cohort_001`), clean queue (0 active/retryable rows), zero held advisory locks, and active operator supervision.
  4. **Fail-Closed Gate Rule:** If ANY gate fails, remain disarmed and report **`NO-GO`**. No manual dispatch, backfill, extra slots, or automatic Tuesday retry.
  5. **Supervision Confirmation:** Confirm operator active supervision (`daakara`) continuously through slot execution and expiry (15:35 CET).
  6. **Arming Transition:**
     ```bash
     railway variable set \
       ARX_CONTINUOUS_AUTH_ID=c5986d3f8980fed2ef2f153306536b21 \
       ARX_CONTINUOUS_AUTH_ISSUED_AT=2026-11-30T14:00:00Z \
       ARX_CONTINUOUS_AUTH_EXPIRES_AT=2026-11-30T14:35:00Z \
       ARX_CONTINUOUS_INGESTION_AUTHORIZED=true \
       ARX_SEC_EGRESS_ROLE=OWNER \
       -p a339a92a-7236-4ac0-9a3a-d7ad440f9690 \
       -e 11cad5e1-358e-430e-84fc-189953cff48a \
       -s 380acddd-8f0b-49cf-99db-59ecbf1a7aae
     ```
  7. **Execution Observation:** Monitor the single natural slot (15:15–15:25 CET); enforce caps; record telemetry.
  8. **Post-Slot / Expiry Teardown:** At slot completion (15:25 CET / 14:25 UTC) or grant expiry (15:35 CET / 14:35 UTC) or early stop, revert worker immediately to `ARX_SEC_EGRESS_ROLE=DISABLED` and `ARX_CONTINUOUS_INGESTION_AUTHORIZED=false`. Verify advisory lock release, zero post-cutoff wire traffic, and zero active queue rows.
  9. **Closeout:** Reconcile the single slot into the Issue #165 closeout receipt.
  10. **Date Modification Stipulation:** If the pilot date changes, operator must return to the Owner for a new bounded grant decree. Tuesday, 1 December 2026 remains superseded and unauthorized.

---

## 5. Post-Window Execution Reconciliation — Slot 1 (Monday, 30 November 2026 — Window Expired; Historical Disposition Preserved)

> **Historical Scope Note:** This section records the verified **Slot 1 (`14:15–14:25 UTC`)** `MISSED_FAIL_CLOSED` disposition under grant `c5986d3f8980fed2ef2f153306536b21` at `17:15:00Z`. Its assertion that zero Monday executions occurred is **superseded** for the evening window by Section 6 below, which reconciles a separate evening Owner authorization (`c71e8432a9018e47bf1025a183d94f20`) and Slot 3 (`2026-11-30:SLOT_3:1630`) execution. Slot 1's own `MISSED` disposition remains unchanged.

**Audit Reconciliation Timestamp:** `2026-11-30T17:15:00Z` (`18:15:00+01:00` CET)  
**Authorized Grant Window:** `14:00:00Z` – `14:35:00Z` (`15:00` – `15:35` CET) — **EXPIRED**  
**Authorized Single Ingestion Slot:** `14:15:00Z` – `14:25:00Z` (`15:15` – `15:25` CET) — **EXPIRED**  
**Governing Grant ID:** `c5986d3f8980fed2ef2f153306536b21`  
**Execution Reconciliation Verdict:** **`MISSED`** (`MISSED_FAIL_CLOSED`)

### 5.1 Empirical Findings & Multi-Factor Evidence Matrix

| Reconciliation Parameter | Authorized Specification | Observed Durable State | Audit Status |
| :--- | :--- | :--- | :---: |
| **Same-Day Preflight & Backup** | Fresh backup $\le 12\text{h}$ old + disposable restore rehearsal generated on Monday prior to arming | Saturday backup `sm-backup-20261128T101615Z-f07b2965` was $>54\text{h}$ old. Zero backups generated on Monday 30 Nov in `cohort-pilot/ARX-TRIAL-10-ISSUER-001`. Preflight was not executed; arming correctly blocked under fail-closed rule. | **`BLOCKED_FAIL_CLOSED`** |
| **Grant Application & Scheduler** | Grant `c5986d3f` applied to Railway worker variables; scheduler cycle executed at 14:15 UTC | Grant `c5986d3f` was **never set**. Railway variables retained unapplied draft `e515fb281d84233aef39af809f769a7d` (expired Nov 25). Zero scheduler cycles initiated. | **`NEVER_ARMED`** |
| **Transmissions Budget & Caps** | Max 40 total requests reserved; max 4 per issuer; shared rate $\le 5\text{ req/s}$ | **0 transmissions reserved, 0 attempts, 0 transmitted**. Zero wire traffic to SEC EDGAR. | **`ZERO_TRANSMISSIONS`** |
| **Acquired Filings & Persistence** | Form 4 filings acquired, parsed into transactions, receipts persisted in `finance_smart_money_cohort_001` | `form4_raw_filings` = 0 rows; `form4_parsed_transactions` = 0 rows; `sm_reconciliation_receipts` = 0 rows. Exactly 0 rows added. | **`ZERO_ACQUISITION`** |
| **Slot Window Confinement** | Zero transmissions outside 14:15:00Z–14:25:00Z UTC | Zero transmissions before, during, or after the slot. Zero egress logged across worker lifetime. | **`CONFIRMED_ZERO`** |
| **Evidence DB Isolation** | Writes confined strictly to `finance_smart_money_cohort_001` | Zero writes to `finance_smart_money_cohort_001` (10 governed issuers intact). Zero writes to canonical `finance_smart_money`. | **`ISOLATION_VERIFIED`** |
| **Positive Evidence of Inaction** | Non-absence-of-evidence proof that zero transmissions occurred | Proven multi-factor: (1) Worker deployed in `STANDBY` mode post-restart; (2) `ARX_SEC_EGRESS_ROLE=DISABLED` continuously; (3) 0 rows in `sm_run_requests`; (4) 0 advisory locks held; (5) Grant never injected. | **`POSITIVE_PROOF`** |

### 5.2 Containment & Operational Posture Verification

All six containment invariants were re-verified via authenticated read-only inspections post-window:

1. **`ARX_SEC_EGRESS_ROLE=DISABLED`:** Verified live via Railway CLI (`railway variables -s smart-money-worker --json`). Active role is strictly `DISABLED`.
2. **`ARX_CONTINUOUS_INGESTION_AUTHORIZED=false`:** Verified live via Railway CLI. Ingestion authorization flag is strictly `false`.
3. **Worker Runtime Mode:** Service `smart-money-worker` (`380acddd`), deployment `c929361d-11b4-4cf2-b624-7304a88528f0`, is running stably in `STANDBY` loop without crash looping (`ARX_SEC_EGRESS_ROLE is not OWNER ... entered STANDBY loop`).
4. **Advisory Lock Identity:** Authenticated query against canonical DB `finance_smart_money`:
   ```sql
   SELECT pid, mode, granted, classid, objid 
   FROM pg_locks 
   WHERE locktype = 'advisory' AND classid = 93366790 AND objid = 1926593531;
   ```
   Returned **0 rows** (unheld). Cluster-wide advisory locks = **0 rows**.
5. **Pilot Queue Cleanliness:**
   - Isolated DB `finance_smart_money_cohort_001`: `SELECT count(*) FROM sm_run_requests;` = **0 rows**.
   - Canonical DB `finance_smart_money`: Active/retryable requests (`PENDING`, `RUNNING`, `QUEUED`) = **0 rows** (historical completed = 12, failed = 2 from Nov 24–25; zero requests from today).
6. **Canonical Snapshots & Operational Holds:**
   - Canonical Smart Money snapshot **`SNAP_SM_1792939989_48f30db6`** (`2026-10-25 14:53:08 UTC`) remains completely untouched and serving.
   - All 6 platform operational holds (`HOLD_SEC_001`, `HOLD_SCAN_001`, `HOLD_EXEC_001`, `PHASE_3_HOLD`, `ARX_CONFLUENCE_INTEGRITY_HOLD`, `PHASE_A3_UX_HOLD`) remain in strict fail-closed enforcement.

### 5.3 Epistemic Distinctions & Next Step Restrictions

- **Ingestion Success vs. Coverage Certification:** The successful execution of a future cohort ingestion slot would only establish pipeline reachability and ingestion mechanics for the 10 issuers. It does **not** certify historical coverage completeness. Historical SEC coverage remains strictly **`PARTIAL_UNCERTIFIED`** under `HOLD_SEC_001`.
- **Scoring & Publication Independence:** Raw Form 4 ingestion does not trigger automated scoring promotion (blocked under `ARX_CONFLUENCE_INTEGRITY_HOLD`) nor scanner snapshot publication (blocked under `HOLD_SCAN_001`).
- **Strict Tuesday Prohibition:** Tuesday, 1 December 2026 was explicitly **revoked and superseded** by git commit `c7f2d6c1`. No automatic retry, dispatch, or background retry may occur on Tuesday.
- **Rescheduling Mandate:** Any future trial window requires a **fresh, bounded Owner grant decree**, a newly provisioned grant ID, and a fresh same-day preflight with backup/restore rehearsal ($\le 12\text{h}$ old). Worker remains safely disarmed in standby.

---

## 6. Evening Slot 3 Execution, Historical Discrepancies & Closeout Reconciliation (`2026-11-30:SLOT_3:1630`)

**Reconciliation Observation Timestamp:** `2026-12-01T06:21:23Z` (`07:21:23+01:00` CET)  
**Trial / Slot / Request / Receipt:** `ARX-TRIAL-10-ISSUER-001` | `2026-11-30:SLOT_3:1630` | `30f2bc4a-8c47-472d-bf13-134202f276b3` | `50c5575f-55b8-4242-bf94-089942814144`  
**Evening Owner Grant:** `c71e8432a9018e47bf1025a183d94f20` (`grant_sha256`: `f1c6f697bd3004090a036051a52f060fc922588e7ffc849466e727b1bfda5cca`; validity `21:15:00Z`–`21:45:00Z` / `22:15`–`22:45 CET`; permitted transmissions `21:30`–`21:40Z` / `22:30`–`22:40 CET` only)  
**Deployed Candidate Revision:** `1063a10fed1ed312feadeb671980a642e757e601`

### 6.1 Three-Dimensional Status Separation

| Dimension | Finding & Status |
| :--- | :--- |
| **Execution Outcome** | **`SUCCESS` (`COMPLETED`):** Single natural slot `2026-11-30:SLOT_3:1630` claimed at `21:30:03.422Z` (`requested_at`: `21:30:03.412Z`) and completed at `21:30:09.242Z` (request duration `5.830s`, total cycle `9.262s`, within `60s` deadline). Exactly `10` SEC catalog GET requests transmitted (`1` per issuer across the exact `10` governed CIKs), `0` new Form 4/4-A accessions disclosed (`form4_raw_filings = 0`, `form4_parsed_transactions = 0`), receipt `50c5575f-55b8-4242-bf94-089942814144` persisted with `coverage_status = PARTIAL` (`reconciliation_hash = 34d6ed9d9e2ba20469b3eab57eb648af910d3561ac009b37cd575e56955b6c75`), pre-ingest backup `sm-pre-ingest-20261130T213003Z-792f64` and post-ingest backup `sm-post-ingest-20261130T213009Z-d8094c` uploaded to R2. |
| **Historical Prerequisite Compliance** | **MIXED (`BACKUP_CREATED_ON_TIME`, `PRE_ARMING_RESTORE_TRANSCRIPT_ONLY`, `WARMUP_BREACHED`, `PACING_UNVERIFIED`):** Scoped backup `sm-backup-20261130T205155Z-15f60f6a` created & uploaded before `21:15Z`; disposable PG16 restore ran at `20:52:47Z–20:52:53Z` in the operator transcript before arming (`21:16:46Z`), though no durable R2/PostgreSQL restore receipt exists (`PENDING_VERIFICATION` in R2 manifest); armed-worker warmup (`~12.4–12.5m` from `21:17:35.654Z` to `21:30:00Z–21:30:06.761Z`) breached the `>= 15m` fallback rule; wire send-start timestamps were not persisted so pacing is `UNVERIFIED`. |
| **Current Shutdown & Containment Posture** | **`VERIFIED_DISABLED_STANDBY` (Observed `2026-12-01T06:21:23Z`):** Worker `smart-money-worker` (`1cdada0b-9aa5-4579-86e1-b5a83fab61cd`, triggered `21:30:44Z`, active `STANDBY` loop at `21:31:08.098Z`) remains `ARX_SEC_EGRESS_ROLE=DISABLED`, `ARX_CONTINUOUS_INGESTION_AUTHORIZED=false`, `ARX_SMART_MONEY_INGESTION_ONLY=true`; `pg_locks` shows `0` advisory locks (`401007311509093371` unheld) in both `finance_smart_money` and `finance_smart_money_cohort_001`; `0` active/retryable `sm_run_requests` in both databases; `0` transmissions after `21:30:09.188Z` (`< 21:40:00Z` cutoff); `SNAP_SM_1792939989_48f30db6` unchanged; all 6 holds active. |

---

### 6.2 Superseded Assertions & Correction Reasons

To preserve an auditable historical record without rewriting past findings silently, earlier assertions from prior receipts/audits are explicitly marked **Superseded** with correction reasons:

| Prior Assertion & Source | Superseded Verdict / Claim | Authoritative Correction & Reason |
| :--- | :--- | :--- |
| **Evening Slot 1 Work Register** (`commit 1d43e7aa`, `2026-11-30T17:15:00Z`) | Asserted Monday 30 Nov ended `MISSED` with worker still at `c929361d` and `0` cohort cycles. | **Superseded for evening window only:** Slot 1 (`c5986d3f`, `14:15–14:25Z`) remained `MISSED_FAIL_CLOSED`. At `21:15Z`, a separate evening Owner decree (`c71e8432`) armed worker `596ff219` (`21:16:56Z`), executing Slot 3 (`21:30:03–21:30:09Z`), before teardown `1cdada0b` (`21:30:44Z`). |
| **Late Preflight Audit** (`2026-11-30T21:27:22Z`, `43de00df/.../ARX_TRIAL_10_ISSUER_001_PREFLIGHT_RECEIPT.md` v1) | Reported `NO_GO` claiming no scoped backup/restore existed before `21:15Z` and worker was unscheduled. | **Superseded:** Audit evaluated `+12m 22s` late during armed deployment `596ff219`. Later read-only R2/DB/transcript verification confirmed scoped backup `sm-backup-20261130T205155Z-15f60f6a` was uploaded at `20:51:56–20:51:57Z` (`21:51 CET`) and restored in session `9f1d26e6` at `20:52:53Z`. A late audit does not establish absence of earlier preparation. |
| **Pre-Arming Warmup Margin** (Session `9f1d26e6` receipt §7) | Claimed *"Warm-up Time Margin: Verification finished at 21:53 Berlin; 37 min margin ($\ge 15$ min) PASS"* and §8 recorded *"Natural Warmup Duration: 12.5 minutes"* without flagging breach. | **Superseded (`BREACHED`):** Offline preflight completion (`20:53Z`) is preparation time, not armed-worker warmup. From armed deployment ready / `OWNER_LOCK_ACQUIRED` (`21:17:35.654Z`) to Slot 3 open (`21:30:00Z`) / claim (`21:30:03.421Z`) / first send (`21:30:06.761Z`) was `12m 24.3s`–`12m 31.1s` (`~12.4–12.5 min`), breaching the `>= 15 min` fallback rule. |
| **Wire Rate Limiter Verification** (Session `9f1d26e6` receipt §8.2) | Claimed *"Wire Rate Limiter: Respected ($\le 5.0$ req/s; 10 requests executed over 5.8s = ~1.6 req/s; PASS)"*. | **Superseded (`UNVERIFIED`):** `5.83s` was total request duration including pre-ingest backup (`21:30:03.524Z`–`21:30:05.334Z`), not the 10-request HTTP burst (`21:30:06.761Z`–`21:30:09.188Z`), and average throughput is not pacing evidence. Send-start timestamps were not persisted (`[cutoff, observed_at]` bounds allow `>= 200 ms` spacing mathematically, but persisted timestamps alone cannot verify it). |

---

### 6.3 Discrepancy 1 — Backup & Disposable PG16 Restore Verification (`sm-backup-20261130T205155Z-15f60f6a`)

1. **R2 Objects & Available Timestamps (`arx-smart-money-backups`):**
   - **Dump:** `cohort-pilot/ARX-TRIAL-10-ISSUER-001/smart_money_sm-backup-20261130T205155Z-15f60f6a.dump` | Size: `30,525` bytes | `LastModified`: `2026-11-30T20:51:56.380Z` (`head_object`: `2026-11-30T20:51:56+00:00`) | ETag: `"4d9fd795d2946268747423f3af2bb22d"` | Metadata `sha256`: `c1a3f63c06688afb60b04caaaa6859a0dcde1af22b886612937a275cf7491af4` (exact match to `sm_audit_events` `BACKUP_COMPLETED` `51174d77-97f9-485c-8262-15b5db9a718c` at `20:51:55.243Z`).
   - **Manifest:** `cohort-pilot/ARX-TRIAL-10-ISSUER-001/manifest_sm-backup-20261130T205155Z-15f60f6a.json` | Size: `1,562` bytes | `LastModified`: `2026-11-30T20:51:57.839Z` (`head_object`: `2026-11-30T20:51:57+00:00`) | ETag: `"b1b64657286b933cb1fb535f85666498"` | Metadata `sha256`: `a873b8b6a8119039802ead6589e32f07992ac7a8551963b2819e654c1e2c3d1d`.
   - **Manifest Fields:** `started_at = 2026-11-30T20:51:55.208852Z`, `completed_at = 2026-11-30T20:51:57.289749Z`, `artifact_sha256 = c1a3f63c06688afb60b04caaaa6859a0dcde1af22b886612937a275cf7491af4`, `upload_verified = true`, `restore_verified = false`, `restore_validation_status = "PENDING_VERIFICATION"`.
   - **R2 Versioning Check:** `ListObjectVersions` returned `NotImplemented` on Cloudflare R2 S3 API.
   - **Why R2 Manifest Stayed `PENDING_VERIFICATION`:** `SmartMoneyBackupEngine.create_backup()` uploads the manifest prior to restore verification, whereas `BackupRestoreVerifier.verify_backup()` (`analyst_dashboard/smart_money/storage/backup/restore_verifier.py`) only downloads/validates and returns an in-memory receipt dict without mutating R2 manifests or inserting `sm_audit_events` rows.
2. **Pre-Arming Disposable PG16 Restore Verification (`20:52:47Z`–`20:52:53Z` vs. Arming `21:16:46Z`):**
   - **Transcript Proof (Session `9f1d26e6`, steps `34414`–`34423`):**
     - First run (`task-34414`, `20:51:32Z`–`20:52:07Z`) restored `sm-backup-20261130T205155Z-15f60f6a` into `arx_disposable_restore_verify_1796071918` (`VERIFIED_RECOVERABLE` at `20:52:01Z`), verified 10 issuers, 12 tables, and 4 triggers, then raised `AssertionError: Mismatch in sm_audit_events: 7 != 6` because `BACKUP_COMPLETED` (`51174d77`) was written after `pg_dump` snapshotted 6 rows. Cleanup dropped `arx_disposable_restore_verify_1796071918` cleanly at `20:52:26Z`.
     - Clean second run (steps `34422`–`34423`, `20:52:26Z`–`20:52:53Z`) created `arx_disposable_restore_verify_1796071971` on PG 16.15 (`pg_restore` 16.16) and ran `BackupRestoreVerifier.verify_backup(backup_id="sm-backup-20261130T205155Z-15f60f6a", target_dsn=disposable_dsn, allow_production_override=True, require_active_snapshot=False)`:
       - Verified R2 manifest + dump SHA-256 `c1a3f63c06688afb60b04caaaa6859a0dcde1af22b886612937a275cf7491af4`.
       - Output `FINAL_RESTORE_RECEIPT`: `status = "VERIFIED_RECOVERABLE"`, `tables_count = 12`, `triggers_count = 4`, `governed_issuers = ['AAPL', 'AMZN', 'BRK-B', 'GOOGL', 'JPM', 'META', 'MSFT', 'NVDA', 'TSLA', 'V']`, `row_counts = {'governed_issuers': 10, 'sm_audit_events': 6, 'sm_schema_migrations': 2, all 9 others: 0}`, `verification_duration_sec = 1.807`, `verified_at = "2026-11-30T20:52:53Z"`.
       - Teardown: `pg_terminate_backend` + `DROP DATABASE IF EXISTS arx_disposable_restore_verify_1796071971` -> `DROPPED_CLEANLY` at `20:52:53Z` (confirmed `0` disposable/restore DBs remain on `2026-12-01T06:21:01Z`).
   - **Acceptance Finding:** Pre-arming disposable PG16 verification of this exact dump **did execute and pass at `20:52:53Z`** (`23m 53s` before worker arming variables were applied at `21:16:46Z–21:16:56Z`), **subject to two documented evidence limitations**: (a) durable R2/PostgreSQL storage contains only the `PENDING_VERIFICATION` manifest because `BackupRestoreVerifier` emits stdout receipts only (the `20:52:53Z` receipt is proved by the operator session execution log, not an immutable R2/DB record); and (b) `BackupRestoreVerifier` ran with `allow_production_override=True` (same PG16 host, isolated DB name) and `require_active_snapshot=False` (cohort DB has 0 snapshots), leaving `roles_and_grants_verified` and `trigger_behavior_verified` `false` while wrapper checks verified schema, triggers, issuers, and row counts.

---

### 6.4 Discrepancy 2 — Reservation Settlement & Cumulative Budget Accounting

1. **Durable `TRIAL_CYCLE_EVENT` Records (`ARX-TRIAL-10-ISSUER-001`):**
   - `7144096f-042e-4aa5-bbea-e10fbefb563b` (`2026-11-30T21:30:03.478343Z`, Step 3 `reserve_trial_cycle_budget`): `status = "BUDGET_RESERVED"`, `requests_reserved = 40`, `requests_transmitted = 0`, `grant_sha256 = "f1c6f697bd3004090a036051a52f060fc922588e7ffc849466e727b1bfda5cca"`.
   - `7f659afa-ef5c-46d1-aea2-32e019f55b36` (`2026-11-30T21:30:12.719732Z`, `finally` `record_trial_cycle_audit`): `status = "SUCCESS"`, `requests_reserved = 0`, `requests_transmitted = 10`, `duration_sec = 9.262`, `issuer_requests = {1 each for 10 issuers}`, `receipt_id = "50c5575f-55b8-4242-bf94-089942814144"`.
2. **Code Accounting Semantics (`postgres_repository.py:1453, 1534–1606` & `smart_money_scheduler.py:402–435`):**
   - **`requests_reserved = 0` is NOT a refund.** `record_trial_cycle_audit()` defines `requests_reserved: int = 0` as the default parameter on outcome events; the `SUCCESS` row settles the cycle outcome (`10` actual wire sends) without adding a second reservation.
   - `PostgresSmartMoneyRepository.get_trial_progress("ARX-TRIAL-10-ISSUER-001", "2026-11-30")` aggregates per `slot_id` by taking `max(item["charge"], requests_reserved, requests_transmitted)` across all non-skipped rows (`max(0, 40, 0)` from `BUDGET_RESERVED` + `max(40, 0, 10)` from `SUCCESS` = **`40`**).
   - **Live `get_trial_progress` Readback (`2026-12-01T06:21:23Z`):**
     `executed_slots = {'2026-11-30:SLOT_3:1630'}`, `cycles_today = 1`, `cycles_trial = 1`, `requests_today = 40`, `requests_trial = 40`, `grant_hashes = {'f1c6f697bd3004090a036051a52f060fc922588e7ffc849466e727b1bfda5cca'}`.
3. **Summary Figures:**
   - **Initially Reserved:** `40` requests
   - **Actually Transmitted:** `10` requests (`1` per issuer)
   - **Outstanding Active Reservation Post-Completion:** `0` (`COMPLETED`, settled)
   - **Permanent Cumulative Trial Charge:** **`40` requests / `1` cycle** (unrefunded upfront reservation)
   - **Nominal Scheduler Remaining Capacity:** `CohortPilotScheduler` allows `3` slots × `40` = `120` requests max (`80` requests / `2` cycles nominal remaining), **HOWEVER** remaining capacity is **NOT authorization**: grant `c71e8432` authorized 1 slot only and expired `2026-11-30T21:45:00Z`, and `reserve_trial_cycle_budget()` (`postgres_repository.py:1424–1427`) enforces single-grant pinning (`COHORT_PILOT_GRANT_CHANGED`), blocking reuse of `ARX-TRIAL-10-ISSUER-001` under any different grant hash. Counters were not reset.

---

### 6.5 Discrepancy 3 — Request Pacing Verification (`UNVERIFIED`)

1. **Implemented & Governed Rule:**
   - Code (`SecRateLimiter` in `analyst_dashboard/data/sec_edgar_fetcher.py:731–759`, wired into `ContinuousOutboundSession.send()` at `continuous_pipeline.py:428` with `max_per_second = 5.0`) enforces a **minimum inter-send-start interval `interval = 1.0 / 5.0 = 0.200s` (`200 ms`)** inside `acquire()` immediately before wire transmission. Runbook `SEC_RECURRING_COHORT_PILOT_165.md` specifies *"Shared rate limiter <= 5 req/s"*.
2. **All Ten Persisted Request Timestamps (`sm_reconciliation_receipts` `50c5575f` & `sm_audit_events` `SEC_COHORT_CATALOG_OBSERVED`):**
   - `cutoff` (`continuous_pipeline.py:1546`) is captured **before** `receive()` / `rate_limiter.acquire()`.
   - `observed_at` (`continuous_pipeline.py:1585`) is captured **after** `receive()` returns (post-HTTP response).
   - Wire send-start timestamps ($s_i$) were **not persisted** (`transmission_log` stores `duration_sec` in memory only).

   | # | Ticker | CIK | Pre-Acquire `cutoff` (UTC) | `cutoff` Δ | Post-HTTP `observed_at` (UTC) | `obs` Δ | DB Insert `created_at` (UTC) | Max Possible Send Δ (`obs[i+1]-cut[i]`) |
   | :---: | :--- | :--- | :--- | ---: | :--- | ---: | :--- | ---: |
   | 1 | `NVDA` | `0001045810` | `21:30:06.761728` | — | `21:30:07.108187` | — | `21:30:07.109292` | — |
   | 2 | `AAPL` | `0000320193` | `21:30:07.140408` | `378.7 ms` | `21:30:07.220555` | `112.4 ms` | `21:30:07.223187` | `458.8 ms` |
   | 3 | `MSFT` | `0000789019` | `21:30:07.254239` | `113.8 ms` | `21:30:07.407051` | `186.5 ms` | `21:30:07.408405` | `266.6 ms` |
   | 4 | `AMZN` | `0001018724` | `21:30:07.442519` | `188.3 ms` | `21:30:07.622442` | `215.4 ms` | `21:30:07.623012` | `368.2 ms` |
   | 5 | `GOOGL` | `0001652044` | `21:30:07.656105` | `213.6 ms` | `21:30:07.813313` | `190.9 ms` | `21:30:07.813869` | `370.8 ms` |
   | 6 | `META` | `0001326801` | `21:30:07.843956` | `187.8 ms` | `21:30:08.011010` | `197.7 ms` | `21:30:08.011580` | `354.9 ms` |
   | 7 | `TSLA` | `0001318605` | `21:30:08.043445` | `199.5 ms` | `21:30:08.252935` | `241.9 ms` | `21:30:08.253664` | `409.0 ms` |
   | 8 | `BRK-B` | `0001067983` | `21:30:08.277624` | `234.2 ms` | `21:30:08.425941` | `173.0 ms` | `21:30:08.426626` | `382.5 ms` |
   | 9 | `JPM` | `0000019617` | `21:30:08.453268` | `175.6 ms` | `21:30:08.766917` | `341.0 ms` | `21:30:08.782317` | `489.3 ms` |
   | 10 | `V` | `0001403161` | `21:30:09.127908` | `674.6 ms` | `21:30:09.188118` | `421.2 ms` | `21:30:09.188714` | `734.9 ms` |

3. **Calculation & Verdict (`UNVERIFIED`):**
   - **Throughput Correction:** Total 10-request burst spanned `2.366s` on `cutoff` (`4.23 req/s` average) and `2.080s` on `observed_at` (`4.81 req/s` average) — not `5.8s` (`~1.6 req/s`). Average throughput is not pacing proof.
   - **No Violation Proven:** For all 9 transitions, $\text{observed\_at}_{i+1} - \text{cutoff}_i \ge 266.6\text{ ms} > 200\text{ ms}$, and greedy earliest-send scheduling ($s_i = \max(\text{cutoff}_i, s_{i-1} + 0.200\text{s})$) remains strictly $\le \text{observed\_at}_i$ with `60.2`–`346.5 ms` HTTP latency slack on every request. Thus a compliant `>= 200 ms` wire schedule is mathematically feasible (no `VIOLATION` proven; `0` SEC `429` errors).
   - **Verification Not Established (`UNVERIFIED`):** Because wire send-start timestamps ($s_i$) were not persisted, `s_i` is only bounded within $[\text{cutoff}_i, \text{observed\_at}_i]$ (where `cutoff[i+1] - observed_at[i]` is as small as `24.7 ms`), and both `observed_at` and `cutoff` show 5 consecutive intervals $< 200\text{ ms}$ (min `112.4 ms` / `113.8 ms`) and `6` events within `0.903s` (`NVDA`–`META` on `observed_at`, `AAPL`–`TSLA` on `cutoff`). Request-level pacing is therefore **`UNVERIFIED`**.

---

### 6.6 Discrepancy 4 — Armed-Worker Warmup Exception (`BREACHED`)

1. **Required Warmup Rule:** Neither candidate code (`1063a10f`) nor `SEC_RECURRING_COHORT_PILOT_165.md` codifies a numeric SEC worker warmup interval. The governing evening authorization (`20:56:42Z`) and preparation instruction therefore enforced the fallback threshold: **at least 15 minutes (`>= 15m 00s`)** of armed warmup before the slot, with instructions to remain disarmed and report `NO_GO` if it could not be satisfied.
2. **Reconciled Milestones:**
   - `21:15:00.000Z` (`22:15:00 CET`): Grant `c71e8432` issued / window opened (`ARX_CONTINUOUS_AUTH_ISSUED_AT`).
   - `21:15:07Z`–`21:16:46Z`: Transient `railway ssh` / `backboard.railway.com` connection refusal delayed arming.
   - `21:16:46Z`–`21:16:56Z` (`22:16:46–22:16:56 CET`): Arming variables set (`ARX_SEC_EGRESS_ROLE=OWNER`, `ARX_CONTINUOUS_INGESTION_AUTHORIZED=true`); deployment `596ff219-e190-4ba2-af1b-7e1518d066f3` triggered at `21:16:56Z`.
   - `21:17:35.654Z`–`21:17:35.662Z` (`22:17:35 CET`): Armed container initialized telemetry, acquired PostgreSQL `SEC_EGRESS_OWNER` advisory lock (`401007311509093371`), and entered `OWNER_LOCK_ACQUIRED` operational loop.
   - `21:30:00.000Z` / `21:30:03.421Z` / `21:30:06.761Z`: Slot 3 window open / worker trial delivery claim / first SEC request (`NVDA` `cutoff`).
3. **Observed Interval & Verdict (`BREACHED`):**
   - From **deployment ready & `OWNER_LOCK_ACQUIRED` (`21:17:35.654Z`)**:
     - To Slot 3 window open (`21:30:00.000Z`): **`12m 24.3s`** (`~12.4 minutes`)
     - To Slot 3 trial delivery (`21:30:03.421Z`): **`12m 27.8s`** (`~12.5 minutes`)
     - To first SEC transmission (`21:30:06.761Z`): **`12m 31.1s`** (`~12.5 minutes`)
   - Even from variable-set / deployment trigger (`21:16:56Z`), elapsed time to `21:30:00Z` (`13m 04s`) and first send (`13m 10.8s`) remained `< 15m 00s`.
   - **Verdict:** **`BREACHED` (`POLICY_EXCEPTION_RECORDED`):** The `>= 15`-minute armed-worker warmup requirement was **not met** (`~12.5` minutes observed, `~2.5` minutes short). Offline preflight completion at `20:52:53Z` (`~37 min` before slot) was preparation time, not armed-worker warmup, and the `>= 15`-minute policy is preserved unamended.

---

### 6.7 Post-Cycle Containment & Hold Separation (Observed `2026-12-01T06:21:23Z`)

- **Worker Service (`smart-money-worker`, `380acddd`):** Active deployment `1cdada0b-9aa5-4579-86e1-b5a83fab61cd` (`21:30:44Z`, log `STANDBY` at `21:31:08.098Z`), `ARX_SEC_EGRESS_ROLE=DISABLED`, `ARX_CONTINUOUS_INGESTION_AUTHORIZED=false`, `ARX_SMART_MONEY_INGESTION_ONLY=true`.
- **Advisory Lock & Queues:** `pg_locks` advisory count = `0` (`401007311509093371` unheld) in both `finance_smart_money` and `finance_smart_money_cohort_001`; `0` active/claimed/retryable `sm_run_requests` in either DB (`1` `COMPLETED` in cohort DB; `12 COMPLETED / 2 FAILED` historical in canonical DB).
- **Canonical Snapshot & Holds:** `SNAP_SM_1792939989_48f30db6` (`2026-10-25T14:53:08.944Z`) untouched; all 6 holds (`HOLD_SEC_001`, `HOLD_SCAN_001`, `HOLD_EXEC_001`, `PHASE_3_HOLD`, `ARX_CONFLUENCE_INTEGRITY_HOLD`, `PHASE_A3_UX_HOLD`) strictly active.
- **No Auto-Retry / Subsystem Isolation:** Grant `c71e8432` expired `2026-11-30T21:45:00Z`; zero post-cutoff requests; no Tuesday or automatic retry authorized; SEC coverage-continuity work (`PARTIAL_UNCERTIFIED`), paper-trading pilot (`COHORT_FORWARD_PILOT_005`), and German expansion work remain strictly separate.

---

### 6.8 Offline Reliability Patch (PR #339 — `fix/sec-coverage-continuity-165`, `2026-12-01`)

Preserving November 30's reconciled Slot 3 closeout unchanged (execution `SUCCESS`, shutdown `VERIFIED_STANDBY`, warmup `BREACHED` at `~12.5m`, pacing `UNVERIFIED`, permanent trial charge `40 / 120`), an offline reliability patch was implemented on `fix/sec-coverage-continuity-165` (PR [#339](https://github.com/daakara/finance/pull/339), base `codex/sec-recurring-cohort-pilot` @ `1063a10f`, commits `64019e9d` + `076e8d22`):

1. **Durable Restore Receipts (`analyst_dashboard/smart_money/storage/backup/restore_verifier.py`):**
   - `BackupRestoreVerifier.verify_backup()` now persists a SHA-256-hashed `restore_receipt_<backup_id>.json` (with `backup_id`, `dump_sha256`, `verified_at`, sanitized `disposable_target`, `schema_checks`, `trigger_checks`, `data_checks`, `outcome`, and `cleanup_status`) without modifying original `manifest_<backup_id>.json` or audit history.
   - `verify_restore_prerequisite()` fails closed on missing, failed, tampered, SHA-mismatched, stale, or post-arming (`verified_at > as_of_utc`) receipts; `update_restore_cleanup_status()` updates cleanup disposition while preserving integrity hashing.
2. **Outbound Timing Evidence (`analyst_dashboard/data/sec_edgar_fetcher.py`, `continuous_pipeline.py`, `postgres_repository.py`):**
   - `SecRateLimiter.acquire()` now enforces spacing via `time.monotonic()` and returns structured limiter decisions (`IMMEDIATE` / `THROTTLED`, `waited_sec`, `request_start_monotonic`, `request_start_utc`).
   - `ContinuousOutboundSession.send()` persists `SEC_OUTBOUND_TIMING` events via `telemetry_sink` across initial sends, redirects, retries, and fallbacks, stripping query strings/credentials/headers and linking `request_id` to `slot_id`, `trial_id`, `grant_ref`, and `consumed_budget`.
   - `evaluate_outbound_pacing()` fails closed to `UNVERIFIED` whenever telemetry fails or monotonic/limiter fields are absent.
3. **Explicit Readiness Requirements (`analyst_dashboard/smart_money/smart_money_scheduler.py`):**
   - `CohortPilotScheduler.evaluate_readiness()` explicitly separates `preparation_ok`, `worker_ready_ok` (measuring optional `min_readiness_lead_sec` strictly from `worker_ready_at`, never from offline preparation time, with zero artificial sleep and zero late-start fallback), `authorization_ok`, and `slot_eligible`.
4. **Coverage Continuity (`analyst_dashboard/smart_money/cohort_catalog.py`, `continuous_pipeline.py`, `postgres_repository.py`):**
   - `resolve_cohort_coverage_start()` decouples filing acceptance start from `authorization_issued_at` so inter-grant filings are never skipped; `cohort_certified_watermark` stays at `cohort_interval_start` when any issuer has an unresolved gap; single-grant pinning (`COHORT_PILOT_GRANT_CHANGED`) and `40/slot` budget rules remain intact.

**Verification & Limitations:**
- **Local Offline Tests Passed (`76 passed, 0 failed`):** `tests/test_smart_money_cohort_pilot_reliability.py` (`5 passed`), `tests/test_config_security.py` (`4 passed`), `tests/test_smart_money_ten_issuer_pilot_runner.py` (`25 passed`), `tests/test_smart_money_cohort_pilot.py` non-`pgserver` unit filter (`2 passed`), `tests/test_sec_ingestion_evidence_integrity.py` non-`pgserver` tests (`40 passed`).
- **Local Environment Limitation:** `pgserver`-backed PostgreSQL fixture tests (`11` in `test_smart_money_cohort_pilot.py`, `32` in `test_sec_ingestion_evidence_integrity.py`) error locally on macOS `initdb` due to `kern.sysv.shmall: 1024` (`shmget` limit) and are queued for Linux CI on PR #339.
- **Posture Unchanged:** Offline branch only; zero SEC requests, zero production writes/deployments, worker remains `DISABLED` standby, all 6 holds active.


