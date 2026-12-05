"""PG16 rehearsal and unit tests for the 42-document FOX/NWS manifest retrieval runner."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import psycopg2
import pytest
import requests

from analyst_dashboard.smart_money.continuous_authorization import (
    EXPANSION_DISCOVERY_UNIVERSE_ID,
    EXPANSION_RETRIEVAL_MANIFEST_SHA256,
    SCOPE_EXPANSION_FILING_RETRIEVAL,
    require_continuous_authorization,
)
from analyst_dashboard.smart_money.expansion_manifest_retrieval import (
    EXPANSION_RETRIEVAL_BUDGET_KEY,
    load_and_verify_retrieval_manifest,
    run_expansion_manifest_retrieval,
)
from analyst_dashboard.smart_money.storage.postgres_repository import PostgresSmartMoneyRepository

MANIFEST_PATH = Path(
    os.environ.get(
        "TEST_EXPANSION_RETRIEVAL_MANIFEST",
        "/Users/iDavid/.gemini/antigravity/brain/97879bf6-6b75-4ff8-9e70-27a192c971f2/scratch/fox_nws_retrieval_manifest_90d.json",
    )
)


def _valid_env(sha: str = "a" * 40) -> Dict[str, str]:
    now = datetime.now(timezone.utc)
    return {
        "ARX_CONTINUOUS_INGESTION_AUTHORIZED": "true",
        "ARX_SEC_EGRESS_ROLE": "OWNER",
        "ARX_CONTINUOUS_AUTH_SCOPE": SCOPE_EXPANSION_FILING_RETRIEVAL,
        "ARX_CONTINUOUS_AUTH_UNIVERSE_ID": EXPANSION_DISCOVERY_UNIVERSE_ID,
        "ARX_CONTINUOUS_AUTH_ID": "0123456789abcdef0123456789abcdef",
        "ARX_CONTINUOUS_AUTH_RELEASE_SHA": sha,
        "ARX_RELEASE_SHA": sha,
        "ARX_RETRIEVAL_MANIFEST_SHA256": EXPANSION_RETRIEVAL_MANIFEST_SHA256,
        "ARX_CONTINUOUS_AUTH_ISSUED_AT": (now - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ARX_CONTINUOUS_AUTH_EXPIRES_AT": (now + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "SEC_USER_AGENT": "ARX-Terminal Test (ops@arxterminal.com)",
    }


def _form4_xml(cik: str, symbol: str, *, holding_only: bool = False) -> str:
    tx_block = "" if holding_only else """
    <nonDerivativeTransaction>
      <securityTitle><value>Class A Common Stock</value></securityTitle>
      <transactionDate><value>2026-11-15</value></transactionDate>
      <transactionCoding><transactionFormType>4</transactionFormType><transactionCode>P</transactionCode><equitySwapInvolved>0</equitySwapInvolved></transactionCoding>
      <transactionAmounts>
        <transactionShares><value>100</value></transactionShares>
        <transactionPricePerShare><value>45.50</value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode>
      </transactionAmounts>
    </nonDerivativeTransaction>"""
    return f"""<?xml version="1.0"?>
<ownershipDocument>
  <schemaVersion>X0508</schemaVersion>
  <documentType>4</documentType>
  <periodOfReport>2026-11-15</periodOfReport>
  <issuer>
    <issuerCik>{cik}</issuerCik>
    <issuerName>ISSUER {symbol}</issuerName>
    <issuerTradingSymbol>{symbol}</issuerTradingSymbol>
  </issuer>
  <reportingOwner>
    <reportingOwnerId><rptOwnerCik>0001999999</rptOwnerCik><rptOwnerName>Test Insider</rptOwnerName></reportingOwnerId>
    <reportingOwnerRelationship><isDirector>1</isDirector><isOfficer>0</isOfficer></reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTable>{tx_block}
  </nonDerivativeTable>
</ownershipDocument>"""


def _xml_response(status: int, body: str, url: str) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status
    resp.url = url
    resp._content = body.encode("utf-8")
    return resp


def test_retrieval_authorization_and_manifest_binding(tmp_path: Path) -> None:
    if not MANIFEST_PATH.exists():
        pytest.skip("42-doc manifest not present")
    issuers = [{"ticker": "FOX", "cik": "0001754301"}, {"ticker": "NWS", "cik": "0001564708"}]
    env = _valid_env()
    require_continuous_authorization(env=env, issuers=issuers)

    with pytest.raises(RuntimeError, match="RETRIEVAL_MANIFEST_MISMATCH"):
        require_continuous_authorization(env={**env, "ARX_RETRIEVAL_MANIFEST_SHA256": "0" * 64}, issuers=issuers)

    loaded = load_and_verify_retrieval_manifest(MANIFEST_PATH)
    assert len(loaded["targets"]) == 42

    tampered = json.loads(MANIFEST_PATH.read_text())
    tampered["targets"][0]["url"] = "https://www.sec.gov/Archives/edgar/data/1045810/evil.xml"
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered))
    with pytest.raises(RuntimeError, match="RETRIEVAL_MANIFEST_TAMPERED"):
        load_and_verify_retrieval_manifest(tampered_path)


@pytest.mark.skipif(not os.environ.get("TEST_EXPANSION_RETRIEVAL_PG_DSN"), reason="PG16 rehearsal DSN not provided")
def test_pg16_42_doc_rehearsal_resume_holding_only_and_partial_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not MANIFEST_PATH.exists():
        pytest.skip("42-doc manifest not present")
    dsn = os.environ["TEST_EXPANSION_RETRIEVAL_PG_DSN"]
    for k, v in _valid_env().items():
        monkeypatch.setenv(k, v)

    loaded = load_and_verify_retrieval_manifest(MANIFEST_PATH)
    targets = loaded["targets"]
    url_to_target = {t["url"]: t for t in targets}
    holding_only_acc = targets[0]["accession_number"]
    partial_acc = targets[20]["accession_number"]
    # Fail 8 FOX filings in Run 1 (within FOX's 10-request headroom: 26 base + 8 retries = 34 <= 36)
    fail_once_accs = {t["accession_number"] for t in targets[34:]}

    with psycopg2.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM sm_reconciliation_receipts")
        receipts_before = cur.fetchone()[0]
        cur.execute("SELECT active_snapshot_id FROM scanner_active_snapshots WHERE scan_type = 'SMART_MONEY'")
        active_before = cur.fetchone()[0]

    phase = {"run": 1}

    def fake_send(self: requests.Session, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        url = str(request.url)
        target = url_to_target[url]
        acc = target["accession_number"]
        cik = str(target["cik"]).zfill(10)
        sym = target["primary_ticker"]
        if phase["run"] == 1 and acc in fail_once_accs:
            return _xml_response(503, "unavailable", url)
        xml = _form4_xml(cik, sym, holding_only=(acc == holding_only_acc))
        return _xml_response(200, xml, url)

    monkeypatch.setattr(requests.Session, "send", fake_send)
    repo = PostgresSmartMoneyRepository(dsn=dsn)

    # Seed partial failure state for partial_acc: row in form4_raw_filings WITHOUT sm_source_availability_ledger
    partial_target = [t for t in targets if t["accession_number"] == partial_acc][0]
    partial_xml = _form4_xml(partial_target["cik"], partial_target["primary_ticker"])
    repo.save_raw_filing({
        "ticker": partial_target["primary_ticker"],
        "cik": partial_target["cik"],
        "company_name": "NEWS CORP" if partial_target["cik"] == "0001564708" else "FOX CORP",
        "accession_number": partial_acc,
        "filing_date": partial_target["filing_date"],
        "accepted_datetime": partial_target["acceptance_datetime"],
        "document_type": partial_target["form"],
        "xml_content": partial_xml,
        "source_url": partial_target["url"],
        "content_hash": hashlib.sha256(partial_xml.encode("utf-8")).hexdigest(),
    })

    # Run 1: first 34 complete (including holding-only + recovered partial_acc), last 8 fail 503
    res1 = run_expansion_manifest_retrieval(
        manifest_path=MANIFEST_PATH,
        repository=repo,
        max_retries_per_accession=0,
    )
    assert res1["ingested_count"] == 34
    assert res1["holding_only_count"] == 1
    assert holding_only_acc in res1["holding_only_accessions"]
    assert res1["incomplete_count"] == 8

    # Run 2 (resume): skips the 34 completed filings, fetches and completes the remaining 8
    phase["run"] = 2
    res2 = run_expansion_manifest_retrieval(
        manifest_path=MANIFEST_PATH,
        repository=repo,
        max_retries_per_accession=0,
    )
    assert res2["skipped_completed_count"] == 34
    assert res2["ingested_count"] == 8
    assert res2["incomplete_count"] == 0
    assert res2["cumulative_by_issuer"]["FOX"] == 34
    assert res2["cumulative_by_issuer"]["NWS"] == 16
    assert res2["cumulative_wire_requests"] == 50

    with psycopg2.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM sm_reconciliation_receipts")
        assert cur.fetchone()[0] == receipts_before
        cur.execute("SELECT active_snapshot_id FROM scanner_active_snapshots WHERE scan_type = 'SMART_MONEY'")
        assert cur.fetchone()[0] == active_before
        cur.execute(
            "SELECT COUNT(*) FROM form4_parsed_transactions WHERE accession_number = %s",
            (holding_only_acc,),
        )
        assert cur.fetchone()[0] == 0
        cur.execute(
            "SELECT COUNT(*) FROM sm_source_availability_ledger WHERE accession_number = %s",
            (holding_only_acc,),
        )
        assert cur.fetchone()[0] == 1
        cur.execute(
            """SELECT f.accepted_datetime, f.created_at, av.public_availability_at, av.recorded_at
               FROM form4_raw_filings f
               JOIN sm_source_availability_ledger av USING (accession_number)
               WHERE f.accession_number = %s""",
            (holding_only_acc,),
        )
        acc_dt, raw_created_at, pub_at, ledger_recorded_at = cur.fetchone()
        assert acc_dt == pub_at
        assert raw_created_at > acc_dt
        assert ledger_recorded_at > pub_at


@pytest.mark.skipif(not os.environ.get("TEST_EXPANSION_RETRIEVAL_PG_DSN"), reason="PG16 rehearsal DSN not provided")
def test_pg16_raw_and_ledger_present_but_missing_expected_transactions_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not MANIFEST_PATH.exists():
        pytest.skip("42-doc manifest not present")
    dsn = os.environ["TEST_EXPANSION_RETRIEVAL_PG_DSN"]
    for k, v in _valid_env().items():
        monkeypatch.setenv(k, v)

    loaded = load_and_verify_retrieval_manifest(MANIFEST_PATH)
    targets = loaded["targets"]
    missing_tx_target = targets[1]
    holding_only_target = targets[0]
    missing_tx_acc = missing_tx_target["accession_number"]
    holding_only_acc = holding_only_target["accession_number"]

    repo = PostgresSmartMoneyRepository(dsn=dsn)
    # Seed holding-only (raw + ledger + 0 txs) AND missing-tx (raw + ledger + 0 txs despite XML having a tx)
    holding_xml = _form4_xml(holding_only_target["cik"], holding_only_target["primary_ticker"], holding_only=True)
    tx_xml = _form4_xml(missing_tx_target["cik"], missing_tx_target["primary_ticker"], holding_only=False)
    with repo.ingestion_transaction() as tx_conn:
        for tgt, xml_body in ((holding_only_target, holding_xml), (missing_tx_target, tx_xml)):
            repo.save_raw_filing({
                "ticker": tgt["primary_ticker"],
                "cik": tgt["cik"],
                "company_name": "NEWS CORP" if tgt["cik"] == "0001564708" else "FOX CORP",
                "accession_number": tgt["accession_number"],
                "filing_date": tgt["filing_date"],
                "accepted_datetime": tgt["acceptance_datetime"],
                "document_type": tgt["form"],
                "xml_content": xml_body,
                "source_url": tgt["url"],
                "content_hash": hashlib.sha256(xml_body.encode("utf-8")).hexdigest(),
            }, conn=tx_conn)
            repo.save_availability(
                tgt["accession_number"],
                tgt["acceptance_datetime"],
                source="EXPANSION_2_CIK_RETRIEVAL",
                source_reference=tgt["url"],
                conn=tx_conn,
            )

    url_to_target = {t["url"]: t for t in targets}

    def fake_send(self: requests.Session, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        url = str(request.url)
        tgt = url_to_target[url]
        assert tgt["accession_number"] not in (holding_only_acc, missing_tx_acc)
        return _xml_response(200, _form4_xml(tgt["cik"], tgt["primary_ticker"]), url)

    monkeypatch.setattr(requests.Session, "send", fake_send)
    res = run_expansion_manifest_retrieval(
        manifest_path=MANIFEST_PATH,
        repository=repo,
        max_retries_per_accession=0,
    )
    assert res["wire_requests_this_run"] == len(targets) - 2
    assert holding_only_acc in res["skipped_completed"]
    assert any(
        item["accession_number"] == missing_tx_acc
        and item["disposition"] == "RECOVERED_MISSING_TRANSACTIONS"
        and item["transactions_count"] == 1
        for item in res["ingested"]
    )
    with psycopg2.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM form4_parsed_transactions WHERE accession_number = %s", (missing_tx_acc,))
        assert cur.fetchone()[0] == 1
        cur.execute("SELECT COUNT(*) FROM form4_parsed_transactions WHERE accession_number = %s", (holding_only_acc,))
        assert cur.fetchone()[0] == 0
