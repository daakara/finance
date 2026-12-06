"""Expiry-bound, scope-bound continuous SEC authorization.

This is a defense-in-depth interlock, not an authorization to operate. Only an
explicitly approved production operation may set these values and OWNER role.
All values are rechecked at each worker cycle and pipeline stage/issuer boundary.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from typing import Mapping, Sequence
from zoneinfo import ZoneInfo

_SHA = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ID = re.compile(r"^[a-f0-9]{32}$")
_ACCESSION = re.compile(r"^[0-9]{10}-[0-9]{2}-[0-9]{6}$")

SCOPE_DAILY_10 = "DAILY_10_ISSUER_FORM4"
SCOPE_TRIAL_2 = "RECURRING_2_ISSUER_FORM4_TRIAL"
SCOPE_TRIAL_10 = "RECURRING_10_ISSUER_FORM4_PILOT"
SCOPE_HISTORICAL_BACKFILL = "HISTORICAL_BACKFILL"
SCOPE_BRKB_DOC_VERIFY = "BRKB_DOC_VERIFICATION_READ_ONLY"
SCOPE_EXPANSION_CATALOG_DISCOVERY = "EXPANSION_2_CIK_CATALOG_DISCOVERY"
SCOPE_EXPANSION_FILING_RETRIEVAL = "EXPANSION_2_CIK_FILING_RETRIEVAL"
SCOPE_EXPANSION_MANIFEST_FILING_RETRIEVAL = "EXPANSION_MANIFEST_FILING_RETRIEVAL"
SCOPE_EXPANSION_HOLDBACK_REENUMERATION = "EXPANSION_2_CIK_HOLDBACK_REENUMERATION"
SCOPE_EXPANSION_MANIFEST_DISCOVERY = "EXPANSION_MANIFEST_CATALOG_DISCOVERY"
SCOPE_EXPANSION_MANIFEST_HOLDBACK_REENUMERATION = "EXPANSION_MANIFEST_HOLDBACK_REENUMERATION"
HISTORICAL_BACKFILL_MAX_WINDOW_SECONDS = 15 * 60
HISTORICAL_BACKFILL_MAX_ATTEMPTS = 12
BRKB_DOC_VERIFY_MAX_WINDOW_SECONDS = 15 * 60
BRKB_DOC_VERIFY_MAX_ATTEMPTS = 4
EXPANSION_DISCOVERY_UNIVERSE_ID = "UB-ARX-EXPANSION-500-20261108"
EXPANSION_DISCOVERY_MAX_WINDOW_SECONDS = 15 * 60
EXPANSION_DISCOVERY_MAX_PER_CIK_ATTEMPTS = 4
EXPANSION_DISCOVERY_MAX_TOTAL_ATTEMPTS = 8
EXPANSION_MANIFEST_DISCOVERY_MAX_PER_CIK_ATTEMPTS = 4
EXPANSION_MANIFEST_DISCOVERY_MAX_TOTAL_ATTEMPTS = 40
EXPANSION_BATCH_2_ALLOWLIST_SHA256 = "620356279ea839d4d34cddc007b1eaa43d67927d1ae18855796f4d22ca5d8134"
BRKB_CATALOG_REFRESH_ALLOWLIST_SHA256 = "b6d3d99a45449af37f3371543f6481769be3b788b45e75c76f6eac91e74d621a"
BRKB_CATALOG_REFRESH_MAX_TOTAL_ATTEMPTS = 4
EXPANSION_MANIFEST_MAX_TOTAL_BY_SHA256: dict[str, int] = {
    EXPANSION_BATCH_2_ALLOWLIST_SHA256: EXPANSION_MANIFEST_DISCOVERY_MAX_TOTAL_ATTEMPTS,
    BRKB_CATALOG_REFRESH_ALLOWLIST_SHA256: BRKB_CATALOG_REFRESH_MAX_TOTAL_ATTEMPTS,
}
EXPANSION_APPROVED_MANIFEST_ALLOWLIST_SHA256S: frozenset[str] = frozenset(
    EXPANSION_MANIFEST_MAX_TOTAL_BY_SHA256
)


def manifest_discovery_max_total(allowlist_sha256: str) -> int:
    """Return the fail-closed total wire-request cap for an approved discovery manifest."""
    norm = str(allowlist_sha256 or "").strip().lower()
    if norm not in EXPANSION_MANIFEST_MAX_TOTAL_BY_SHA256:
        raise RuntimeError("DISCOVERY_ALLOWLIST_MISMATCH")
    return EXPANSION_MANIFEST_MAX_TOTAL_BY_SHA256[norm]
EXPANSION_RETRIEVAL_MAX_WINDOW_SECONDS = 15 * 60
EXPANSION_RETRIEVAL_PER_CIK_CAPS: dict[str, int] = {"FOX": 36, "NWS": 24}
EXPANSION_RETRIEVAL_MAX_TOTAL_ATTEMPTS = 60
EXPANSION_RETRIEVAL_MANIFEST_SHA256 = "139a8105f0efa96bfd8ac995e90647808ce9e463c62cce436b65196b4cf3d4d8"
EXPANSION_BATCH_2_RETRIEVAL_MANIFEST_SHA256 = "e0f3b1463d39a964ae4f413e11266702d47354361ab8ed1014cb77656a20d600"
EXPANSION_BATCH_2_RETRIEVAL_MAX_TOTAL_ATTEMPTS = 268
EXPANSION_BATCH_2_RETRIEVAL_CIKS: dict[str, str] = {
    "A": "0001090872",
    "ABBV": "0001551152",
    "ABNB": "0001559720",
    "ABT": "0000001800",
    "ACN": "0001467373",
    "ADBE": "0000796343",
    "ADI": "0000006281",
    "ADM": "0000007084",
    "AEP": "0000004904",
    "AFL": "0000004977",
}
EXPANSION_HOLDBACK_SECONDS = 86400
EXPANSION_HOLDBACK_CUTOFFS: dict[str, str] = {
    "0001754301": "2026-12-05T00:12:38.979404+00:00",
    "0001564708": "2026-12-05T00:12:41.828237+00:00",
}
EXPANSION_DISCOVERY_CIKS: dict[str, str] = {
    "FOX": "0001754301",
    "NWS": "0001564708",
}
EXPANSION_DISCOVERY_ALIAS_PAIRS: dict[str, tuple[str, ...]] = {
    "0001754301": ("FOX", "FOXA"),
    "0001564708": ("NWS", "NWSA"),
}
EXPANSION_DISCOVERY_ALLOWLIST_SHA256 = hashlib.sha256(
    json.dumps(
        [{"cik": "0001564708", "ticker": "NWS"}, {"cik": "0001754301", "ticker": "FOX"}],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
).hexdigest()
EXPANSION_HOLDBACK_REENUMERATION_BINDING_SHA256 = hashlib.sha256(
    json.dumps(
        {
            "allowlist_sha256": EXPANSION_DISCOVERY_ALLOWLIST_SHA256,
            "manifest_sha256": EXPANSION_RETRIEVAL_MANIFEST_SHA256,
            "cutoffs": EXPANSION_HOLDBACK_CUTOFFS,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
).hexdigest()
BRKB_DOC_VERIFY_TICKER = "BRK-B"
BRKB_DOC_VERIFY_CIK = "0001067983"
BRKB_DOC_VERIFY_TARGETS: dict[str, str] = {
    "0001193125-26-397059": "https://www.sec.gov/Archives/edgar/data/1067983/000119312526397059/ownership.xml",
    "0001193125-26-403089": "https://www.sec.gov/Archives/edgar/data/1067983/000119312526403089/ownership.xml",
    "0001193125-26-409451": "https://www.sec.gov/Archives/edgar/data/1067983/000119312526409451/ownership.xml",
    "0001193125-26-414744": "https://www.sec.gov/Archives/edgar/data/1067983/000119312526414744/ownership.xml",
}
BRKB_DOC_VERIFY_ALLOWLIST_SHA256 = "fe0724ae427d1bc6431bb9043bbee880531cc046103f9383162cfa3c68af8e94"
HISTORICAL_BACKFILL_JPM_TICKER = "JPM"
HISTORICAL_BACKFILL_JPM_CIK = "0000019617"
HISTORICAL_BACKFILL_JPM_ACCESSIONS = (
    "0001225208-26-008974",
    "0001225208-26-008051",
    "0001225208-26-008050",
    "0001225208-26-007727",
)
HISTORICAL_BACKFILL_ALLOWLIST_SHA256 = "364395b291a3a8fa18b9fc7e2ffbb09d719b2ce50b3a9b157543497e0cffce5a"
COHORT_PILOT_ID = "ARX-TRIAL-10-ISSUER-001"
COHORT_PILOT_REQUESTS_PER_ISSUER = 4
COHORT_PILOT_REQUESTS_PER_SLOT = 40
COHORT_PILOT_SLOTS = ((9, 15), (13, 0), (16, 30))
COHORT_PILOT_WINDOW_MINUTES = 10


_SCOPE = SCOPE_DAILY_10
_UNIVERSE = "UB-US-EQUITIES-20261025-001"
COHORT_CIKS = {
    "NVDA": "0001045810",
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "AMZN": "0001018724",
    "GOOGL": "0001652044",
    "META": "0001326801",
    "TSLA": "0001318605",
    "BRK-B": "0001067983",
    "JPM": "0000019617",
    "V": "0001403161",
}
_ISSUERS = tuple(COHORT_CIKS)
_TRIAL_2_ISSUERS = ("NVDA", "AAPL")
_TRIAL_2_CIKS = {
    "NVDA": "0001045810",
    "AAPL": "0000320193",
}
_MAX_SECONDS = 24 * 60 * 60


def _time_utc(raw: str | None) -> datetime:
    if not raw or not raw.endswith("Z"):
        raise RuntimeError("CONTINUOUS_AUTH_TIME_INVALID")
    try:
        parsed = datetime.fromisoformat(raw[:-1] + "+00:00")
    except ValueError:
        raise RuntimeError("CONTINUOUS_AUTH_TIME_INVALID") from None
    if parsed.utcoffset() is None or parsed.utcoffset().total_seconds() != 0:
        raise RuntimeError("CONTINUOUS_AUTH_TIME_INVALID")
    return parsed


def validate_cohort_issuers(issuers: Sequence[dict[str, str]] | None) -> None:
    pairs = [(item.get("ticker"), str(item.get("cik", "")).strip().zfill(10)) for item in issuers or ()]
    if len(pairs) != len(COHORT_CIKS) or dict(pairs) != COHORT_CIKS:
        raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")


def parse_backfill_allowlist(env: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """Parse and hash-verify ARX_BACKFILL_ACCESSIONS against ARX_BACKFILL_ALLOWLIST_SHA256."""
    values = os.environ if env is None else env
    raw_accessions = (values.get("ARX_BACKFILL_ACCESSIONS") or "").strip()
    expected_sha = (values.get("ARX_BACKFILL_ALLOWLIST_SHA256") or "").strip().lower()
    if not raw_accessions:
        raise RuntimeError("BACKFILL_ALLOWLIST_MISSING")
    accessions = [item.strip() for item in raw_accessions.split(",") if item.strip()]
    if not accessions or any(not _ACCESSION.fullmatch(acc) for acc in accessions):
        raise RuntimeError("BACKFILL_ALLOWLIST_INVALID")
    if len(set(accessions)) != len(accessions):
        raise RuntimeError("BACKFILL_ALLOWLIST_DUPLICATE")
    if not _SHA256.fullmatch(expected_sha):
        raise RuntimeError("BACKFILL_ALLOWLIST_SHA_INVALID")
    computed_sha = hashlib.sha256(
        json.dumps(accessions, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if computed_sha != expected_sha:
        raise RuntimeError("BACKFILL_ALLOWLIST_TAMPERED")
    return tuple(accessions)


def parse_discovery_caps(
    env: Mapping[str, str] | None = None,
    *,
    max_per_cik: int = EXPANSION_DISCOVERY_MAX_PER_CIK_ATTEMPTS,
    max_total: int = EXPANSION_DISCOVERY_MAX_TOTAL_ATTEMPTS,
) -> tuple[int, int]:
    """Validate optional per-CIK and total wire-request caps for expansion catalog discovery."""
    values = os.environ if env is None else env
    raw_per_cik = (values.get("ARX_DISCOVERY_MAX_PER_CIK") or str(max_per_cik)).strip()
    raw_total = (values.get("ARX_DISCOVERY_MAX_TOTAL") or str(max_total)).strip()
    try:
        per_cik = int(raw_per_cik)
        total = int(raw_total)
    except ValueError as exc:
        raise RuntimeError("DISCOVERY_CAP_INVALID") from exc
    if per_cik <= 0 or per_cik > max_per_cik:
        raise RuntimeError("DISCOVERY_PER_CIK_CAP_EXCEEDED")
    if total <= 0 or total > max_total or per_cik > total:
        raise RuntimeError("DISCOVERY_TOTAL_CAP_EXCEEDED")
    return per_cik, total


def cohort_pilot_grant_window(values: Mapping[str, str]) -> tuple[datetime, datetime]:
    issued = _time_utc(values.get("ARX_CONTINUOUS_AUTH_ISSUED_AT"))
    expires = _time_utc(values.get("ARX_CONTINUOUS_AUTH_EXPIRES_AT"))
    ny = ZoneInfo("America/New_York")
    if expires <= issued or issued.astimezone(ny).date() != expires.astimezone(ny).date():
        raise RuntimeError("COHORT_PILOT_GRANT_MUST_FIT_ONE_NY_DAY")
    return issued, expires


def resolve_release_identity(env: Mapping[str, str] | None = None) -> str:
    """Resolves verified 40-hex release SHA from environment or git repository metadata.

    Fails closed if release identity is missing, malformed, or conflicting between
    runtime environment sources (e.g. ARX_RELEASE_SHA != RAILWAY_GIT_COMMIT_SHA).
    """
    values = os.environ if env is None else env
    arx_sha = (values.get("ARX_RELEASE_SHA") or "").strip().lower()
    railway_sha = (values.get("RAILWAY_GIT_COMMIT_SHA") or "").strip().lower()

    if arx_sha and not _SHA.fullmatch(arx_sha):
        raise RuntimeError(f"RELEASE_PROVENANCE_INVALID: ARX_RELEASE_SHA '{arx_sha}' is not a valid 40-character hex SHA")
    if railway_sha and not _SHA.fullmatch(railway_sha):
        raise RuntimeError(f"RELEASE_PROVENANCE_INVALID: RAILWAY_GIT_COMMIT_SHA '{railway_sha}' is not a valid 40-character hex SHA")

    if arx_sha and railway_sha:
        if arx_sha.lower() != railway_sha.lower():
            raise RuntimeError(
                f"RELEASE_PROVENANCE_CONFLICT: ARX_RELEASE_SHA ({arx_sha}) conflicts with RAILWAY_GIT_COMMIT_SHA ({railway_sha})"
            )
        return arx_sha.lower()

    if railway_sha:
        return railway_sha.lower()
    if arx_sha:
        return arx_sha.lower()

    git_env_sha = (values.get("GIT_COMMIT_SHA") or "").strip().lower()
    if git_env_sha:
        if not _SHA.fullmatch(git_env_sha):
            raise RuntimeError(f"RELEASE_PROVENANCE_INVALID: GIT_COMMIT_SHA '{git_env_sha}' is not a valid 40-character hex SHA")
        return git_env_sha.lower()

    try:
        import subprocess
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
            check=False,
        )
        out = res.stdout.strip()
        if _SHA.fullmatch(out):
            return out.lower()
    except Exception:
        pass

    raise RuntimeError("RELEASE_PROVENANCE_MISSING: No verified 40-hex release SHA available in runtime environment or git metadata")


def require_continuous_authorization(
    *,
    env: Mapping[str, str] | None = None,
    issuers: Sequence[dict[str, str]] | None = None,
    now: datetime | None = None,
) -> None:
    """Fail closed on missing, expired, future, wrong-release or wrong-scope grant.

    No credentials, user-supplied values, or DSNs appear in exception strings.
    This guard does not modify application state or grant any permissions.
    """
    values = os.environ if env is None else env
    if values.get("ARX_CONTINUOUS_INGESTION_AUTHORIZED") != "true":
        raise RuntimeError("CONTINUOUS_AUTH_MISSING")
    if values.get("ARX_SEC_EGRESS_ROLE", "").strip().upper() != "OWNER":
        raise RuntimeError("CONTINUOUS_AUTH_OWNER_REQUIRED")

    scope = values.get("ARX_CONTINUOUS_AUTH_SCOPE")
    if scope not in (
        SCOPE_DAILY_10,
        SCOPE_TRIAL_2,
        SCOPE_TRIAL_10,
        SCOPE_HISTORICAL_BACKFILL,
        SCOPE_BRKB_DOC_VERIFY,
        SCOPE_EXPANSION_CATALOG_DISCOVERY,
        SCOPE_EXPANSION_FILING_RETRIEVAL,
        SCOPE_EXPANSION_MANIFEST_FILING_RETRIEVAL,
        SCOPE_EXPANSION_HOLDBACK_REENUMERATION,
        SCOPE_EXPANSION_MANIFEST_DISCOVERY,
        SCOPE_EXPANSION_MANIFEST_HOLDBACK_REENUMERATION,
    ):
        raise RuntimeError("CONTINUOUS_AUTH_SCOPE_MISMATCH")

    expected_universe = (
        EXPANSION_DISCOVERY_UNIVERSE_ID
        if scope
        in (
            SCOPE_EXPANSION_CATALOG_DISCOVERY,
            SCOPE_EXPANSION_FILING_RETRIEVAL,
            SCOPE_EXPANSION_MANIFEST_FILING_RETRIEVAL,
            SCOPE_EXPANSION_HOLDBACK_REENUMERATION,
            SCOPE_EXPANSION_MANIFEST_DISCOVERY,
            SCOPE_EXPANSION_MANIFEST_HOLDBACK_REENUMERATION,
        )
        else _UNIVERSE
    )
    if values.get("ARX_CONTINUOUS_AUTH_UNIVERSE_ID") != expected_universe:
        raise RuntimeError("CONTINUOUS_AUTH_UNIVERSE_MISMATCH")

    grant_id = values.get("ARX_CONTINUOUS_AUTH_ID", "")
    if not _ID.fullmatch(grant_id):
        raise RuntimeError("CONTINUOUS_AUTH_ID_INVALID")

    expected_sha = (values.get("ARX_CONTINUOUS_AUTH_RELEASE_SHA") or "").strip()
    actual_sha = resolve_release_identity(values)
    if not _SHA.fullmatch(expected_sha) or actual_sha != expected_sha:
        raise RuntimeError("CONTINUOUS_AUTH_RELEASE_MISMATCH")

    if scope == SCOPE_DAILY_10:
        tickers = tuple(item.get("ticker") for item in (issuers or []))
        if tickers != _ISSUERS:
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
    elif scope == SCOPE_TRIAL_2:
        if not issuers or len(issuers) != 2:
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
        iss_dict: dict[str, str | None] = {}
        for item in issuers:
            t = item.get("ticker")
            if not t or t not in _TRIAL_2_CIKS:
                raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
            c = item.get("cik")
            if c is not None and str(c).zfill(10) != _TRIAL_2_CIKS[t]:
                raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
            iss_dict[t] = str(c).zfill(10) if c is not None else None
        if set(iss_dict.keys()) != set(_TRIAL_2_ISSUERS):
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")

    if scope == SCOPE_TRIAL_10:
        validate_cohort_issuers(issuers)
        issued, expires = cohort_pilot_grant_window(values)
    elif scope == SCOPE_HISTORICAL_BACKFILL:
        if not issuers or len(issuers) != 1:
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
        item = issuers[0]
        t = (item.get("ticker") or "").strip().upper()
        c = str(item.get("cik", "")).strip().zfill(10)
        if not t or t not in COHORT_CIKS or c != COHORT_CIKS[t]:
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
        env_ticker = (values.get("ARX_BACKFILL_ISSUER_TICKER") or "").strip().upper()
        if env_ticker != t:
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
        env_cik = (values.get("ARX_BACKFILL_ISSUER_CIK") or "").strip()
        if env_cik and env_cik.zfill(10) != c:
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
        allowlist = parse_backfill_allowlist(values)
        if t == HISTORICAL_BACKFILL_JPM_TICKER and set(allowlist) != set(HISTORICAL_BACKFILL_JPM_ACCESSIONS):
            raise RuntimeError("BACKFILL_ACCESSION_OUT_OF_SCOPE")
        issued = _time_utc(values.get("ARX_CONTINUOUS_AUTH_ISSUED_AT"))
        expires = _time_utc(values.get("ARX_CONTINUOUS_AUTH_EXPIRES_AT"))
    elif scope == SCOPE_BRKB_DOC_VERIFY:
        if not issuers or len(issuers) != 1:
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
        item = issuers[0]
        t = (item.get("ticker") or "").strip().upper()
        c = str(item.get("cik", "")).strip().zfill(10)
        if t != BRKB_DOC_VERIFY_TICKER or c != BRKB_DOC_VERIFY_CIK:
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
        allowlist_sha = (values.get("ARX_DOC_VERIFY_ALLOWLIST_SHA256") or "").strip().lower()
        if allowlist_sha != BRKB_DOC_VERIFY_ALLOWLIST_SHA256:
            raise RuntimeError("DOC_VERIFY_ALLOWLIST_MISMATCH")
        issued = _time_utc(values.get("ARX_CONTINUOUS_AUTH_ISSUED_AT"))
        expires = _time_utc(values.get("ARX_CONTINUOUS_AUTH_EXPIRES_AT"))
    elif scope == SCOPE_EXPANSION_CATALOG_DISCOVERY:
        if not issuers or len(issuers) != len(EXPANSION_DISCOVERY_CIKS):
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
        seen_ciks: dict[str, str] = {}
        for item in issuers:
            t = (item.get("ticker") or "").strip().upper()
            c = str(item.get("cik", "")).strip().zfill(10)
            if t not in EXPANSION_DISCOVERY_CIKS or EXPANSION_DISCOVERY_CIKS[t] != c:
                raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
            seen_ciks[t] = c
        if seen_ciks != EXPANSION_DISCOVERY_CIKS:
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
        allowlist_sha = (values.get("ARX_DISCOVERY_ALLOWLIST_SHA256") or "").strip().lower()
        if allowlist_sha != EXPANSION_DISCOVERY_ALLOWLIST_SHA256:
            raise RuntimeError("DISCOVERY_ALLOWLIST_MISMATCH")
        parse_discovery_caps(values)
        issued = _time_utc(values.get("ARX_CONTINUOUS_AUTH_ISSUED_AT"))
        expires = _time_utc(values.get("ARX_CONTINUOUS_AUTH_EXPIRES_AT"))
    elif scope in (SCOPE_EXPANSION_MANIFEST_DISCOVERY, SCOPE_EXPANSION_MANIFEST_HOLDBACK_REENUMERATION):
        allowlist_sha = (values.get("ARX_DISCOVERY_ALLOWLIST_SHA256") or "").strip().lower()
        if allowlist_sha not in EXPANSION_APPROVED_MANIFEST_ALLOWLIST_SHA256S:
            raise RuntimeError("DISCOVERY_ALLOWLIST_MISMATCH")
        if not issuers:
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
        norm_issuers: list[dict[str, str]] = []
        seen_ciks: set[str] = set()
        for item in issuers:
            t = (item.get("ticker") or "").strip().upper()
            raw_c = str(item.get("cik", "")).strip()
            if not t or not raw_c.isdigit():
                raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
            c = raw_c.zfill(10)
            if c in seen_ciks:
                raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
            seen_ciks.add(c)
            norm_issuers.append({"cik": c, "ticker": t})
        computed_sha = hashlib.sha256(
            json.dumps(norm_issuers, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if computed_sha != allowlist_sha:
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
        parse_discovery_caps(
            values,
            max_per_cik=EXPANSION_MANIFEST_DISCOVERY_MAX_PER_CIK_ATTEMPTS,
            max_total=manifest_discovery_max_total(allowlist_sha),
        )
        issued = _time_utc(values.get("ARX_CONTINUOUS_AUTH_ISSUED_AT"))
        expires = _time_utc(values.get("ARX_CONTINUOUS_AUTH_EXPIRES_AT"))
    elif scope == SCOPE_EXPANSION_FILING_RETRIEVAL:
        if not issuers or len(issuers) != len(EXPANSION_DISCOVERY_CIKS):
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
        seen_ret_ciks: dict[str, str] = {}
        for item in issuers:
            t = (item.get("ticker") or "").strip().upper()
            c = str(item.get("cik", "")).strip().zfill(10)
            if t not in EXPANSION_DISCOVERY_CIKS or EXPANSION_DISCOVERY_CIKS[t] != c:
                raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
            seen_ret_ciks[t] = c
        if seen_ret_ciks != EXPANSION_DISCOVERY_CIKS:
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
        manifest_sha = (values.get("ARX_RETRIEVAL_MANIFEST_SHA256") or "").strip().lower()
        if manifest_sha != EXPANSION_RETRIEVAL_MANIFEST_SHA256:
            raise RuntimeError("RETRIEVAL_MANIFEST_MISMATCH")
        issued = _time_utc(values.get("ARX_CONTINUOUS_AUTH_ISSUED_AT"))
        expires = _time_utc(values.get("ARX_CONTINUOUS_AUTH_EXPIRES_AT"))
    elif scope == SCOPE_EXPANSION_MANIFEST_FILING_RETRIEVAL:
        if not issuers or len(issuers) != len(EXPANSION_BATCH_2_RETRIEVAL_CIKS):
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
        seen_b2_ciks: dict[str, str] = {}
        for item in issuers:
            t = (item.get("ticker") or "").strip().upper()
            c = str(item.get("cik", "")).strip().zfill(10)
            if t not in EXPANSION_BATCH_2_RETRIEVAL_CIKS or EXPANSION_BATCH_2_RETRIEVAL_CIKS[t] != c:
                raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
            seen_b2_ciks[t] = c
        if seen_b2_ciks != EXPANSION_BATCH_2_RETRIEVAL_CIKS:
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
        manifest_sha = (values.get("ARX_RETRIEVAL_MANIFEST_SHA256") or "").strip().lower()
        if manifest_sha != EXPANSION_BATCH_2_RETRIEVAL_MANIFEST_SHA256:
            raise RuntimeError("RETRIEVAL_MANIFEST_MISMATCH")
        issued = _time_utc(values.get("ARX_CONTINUOUS_AUTH_ISSUED_AT"))
        expires = _time_utc(values.get("ARX_CONTINUOUS_AUTH_EXPIRES_AT"))
    elif scope == SCOPE_EXPANSION_HOLDBACK_REENUMERATION:
        if not issuers or len(issuers) != len(EXPANSION_DISCOVERY_CIKS):
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
        seen_hb_ciks: dict[str, str] = {}
        for item in issuers:
            t = (item.get("ticker") or "").strip().upper()
            c = str(item.get("cik", "")).strip().zfill(10)
            if t not in EXPANSION_DISCOVERY_CIKS or EXPANSION_DISCOVERY_CIKS[t] != c:
                raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
            seen_hb_ciks[t] = c
        if seen_hb_ciks != EXPANSION_DISCOVERY_CIKS:
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
        allowlist_sha = (values.get("ARX_DISCOVERY_ALLOWLIST_SHA256") or "").strip().lower()
        if allowlist_sha != EXPANSION_DISCOVERY_ALLOWLIST_SHA256:
            raise RuntimeError("DISCOVERY_ALLOWLIST_MISMATCH")
        manifest_sha = (values.get("ARX_RETRIEVAL_MANIFEST_SHA256") or "").strip().lower()
        if manifest_sha != EXPANSION_RETRIEVAL_MANIFEST_SHA256:
            raise RuntimeError("RETRIEVAL_MANIFEST_MISMATCH")
        parse_discovery_caps(values)
        issued = _time_utc(values.get("ARX_CONTINUOUS_AUTH_ISSUED_AT"))
        expires = _time_utc(values.get("ARX_CONTINUOUS_AUTH_EXPIRES_AT"))
    elif scope in (SCOPE_EXPANSION_MANIFEST_DISCOVERY, SCOPE_EXPANSION_MANIFEST_HOLDBACK_REENUMERATION):
        allowlist_sha = (values.get("ARX_DISCOVERY_ALLOWLIST_SHA256") or "").strip().lower()
        if allowlist_sha not in EXPANSION_APPROVED_MANIFEST_ALLOWLIST_SHA256S:
            raise RuntimeError("DISCOVERY_ALLOWLIST_MISMATCH")
        if not issuers:
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
        norm_issuers: list[dict[str, str]] = []
        seen_ciks: set[str] = set()
        for item in issuers:
            t = (item.get("ticker") or "").strip().upper()
            raw_c = str(item.get("cik", "")).strip()
            if not t or not raw_c.isdigit():
                raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
            c = raw_c.zfill(10)
            if c in seen_ciks:
                raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
            seen_ciks.add(c)
            norm_issuers.append({"cik": c, "ticker": t})
        computed_sha = hashlib.sha256(
            json.dumps(norm_issuers, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if computed_sha != allowlist_sha:
            raise RuntimeError("CONTINUOUS_AUTH_ISSUER_MISMATCH")
        parse_discovery_caps(
            values,
            max_per_cik=EXPANSION_MANIFEST_DISCOVERY_MAX_PER_CIK_ATTEMPTS,
            max_total=manifest_discovery_max_total(allowlist_sha),
        )
        issued = _time_utc(values.get("ARX_CONTINUOUS_AUTH_ISSUED_AT"))
        expires = _time_utc(values.get("ARX_CONTINUOUS_AUTH_EXPIRES_AT"))
    else:
        issued = _time_utc(values.get("ARX_CONTINUOUS_AUTH_ISSUED_AT"))
        expires = _time_utc(values.get("ARX_CONTINUOUS_AUTH_EXPIRES_AT"))
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None or current.utcoffset().total_seconds() != 0:
        raise RuntimeError("CONTINUOUS_AUTH_CLOCK_INVALID")
    window = (expires - issued).total_seconds()
    max_window = (
        HISTORICAL_BACKFILL_MAX_WINDOW_SECONDS
        if scope == SCOPE_HISTORICAL_BACKFILL
        else (
            BRKB_DOC_VERIFY_MAX_WINDOW_SECONDS
            if scope == SCOPE_BRKB_DOC_VERIFY
            else (
                EXPANSION_DISCOVERY_MAX_WINDOW_SECONDS
                if scope
                in (
                    SCOPE_EXPANSION_CATALOG_DISCOVERY,
                    SCOPE_EXPANSION_FILING_RETRIEVAL,
                    SCOPE_EXPANSION_MANIFEST_FILING_RETRIEVAL,
                    SCOPE_EXPANSION_HOLDBACK_REENUMERATION,
                    SCOPE_EXPANSION_MANIFEST_DISCOVERY,
                    SCOPE_EXPANSION_MANIFEST_HOLDBACK_REENUMERATION,
                )
                else _MAX_SECONDS
            )
        )
    )
    if window <= 0 or window > max_window:
        raise RuntimeError(
            "BACKFILL_WINDOW_EXCEEDED"
            if scope == SCOPE_HISTORICAL_BACKFILL and window > max_window
            else (
                "DOC_VERIFY_WINDOW_EXCEEDED"
                if scope == SCOPE_BRKB_DOC_VERIFY and window > max_window
                else (
                    "DISCOVERY_WINDOW_EXCEEDED"
                    if scope
                    in (
                        SCOPE_EXPANSION_CATALOG_DISCOVERY,
                        SCOPE_EXPANSION_HOLDBACK_REENUMERATION,
                        SCOPE_EXPANSION_MANIFEST_DISCOVERY,
                        SCOPE_EXPANSION_MANIFEST_HOLDBACK_REENUMERATION,
                    )
                    and window > max_window
                    else "CONTINUOUS_AUTH_WINDOW_INVALID"
                )
            )
        )
    if current < issued:
        raise RuntimeError("CONTINUOUS_AUTH_NOT_YET_VALID")
    if current >= expires:
        raise RuntimeError("CONTINUOUS_AUTH_EXPIRED")
