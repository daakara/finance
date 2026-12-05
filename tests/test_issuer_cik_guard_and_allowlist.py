"""Tests for ingestion-time issuer-CIK guard and per-ticker Form 4 scoring allowlist."""
from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from analyst_dashboard.data.sec_edgar_fetcher import (
    get_form4_public_scoring_allowlist,
    get_form4_shadow_scoring_allowlist,
    is_nvda_form4_public_scoring_enabled,
    is_nvda_form4_shadow_scoring_enabled,
)
from analyst_dashboard.smart_money.continuous_pipeline import SmartMoneyContinuousPipeline
from analyst_dashboard.smart_money.form4_parser import normalize_cik, verify_form4_xml_issuer_cik
from analyst_dashboard.smart_money.storage.postgres_repository import PostgresSmartMoneyRepository


def _form4_xml(issuer_cik: str | None, reporting_cik: str = "0001067983", symbol: str = "BRK.A") -> str:
    issuer_block = f"<issuerCik>{issuer_cik}</issuerCik>" if issuer_cik is not None else ""
    return f"""<?xml version="1.0"?>
<ownershipDocument>
  <schemaVersion>X0508</schemaVersion>
  <documentType>4</documentType>
  <periodOfReport>2026-10-29</periodOfReport>
  <issuer>
    {issuer_block}
    <issuerName>TEST ISSUER</issuerName>
    <issuerTradingSymbol>{symbol}</issuerTradingSymbol>
  </issuer>
  <reportingOwner>
    <reportingOwnerId><rptOwnerCik>{reporting_cik}</rptOwnerCik><rptOwnerName>BERKSHIRE HATHAWAY INC</rptOwnerName></reportingOwnerId>
    <reportingOwnerRelationship><isTenPercentOwner>1</isTenPercentOwner></reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <securityTitle><value>Common Stock</value></securityTitle>
      <transactionDate><value>2026-10-29</value></transactionDate>
      <transactionCoding><transactionFormType>4</transactionFormType><transactionCode>S</transactionCode></transactionCoding>
      <transactionAmounts>
        <transactionShares><value>100</value></transactionShares>
        <transactionPricePerShare><value>50.00</value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>D</value></transactionAcquiredDisposedCode>
      </transactionAmounts>
      <ownershipNature><directOrIndirectOwnership><value>D</value></directOrIndirectOwnership></ownershipNature>
    </nonDerivativeTransaction>
  </nonDerivativeTable>
</ownershipDocument>"""


def test_normalize_and_verify_valid_berkshire_cik() -> None:
    assert normalize_cik("1067983") == "0001067983"
    assert verify_form4_xml_issuer_cik(_form4_xml("1067983"), "0001067983", "acc-valid") == "0001067983"
    assert verify_form4_xml_issuer_cik(_form4_xml("0001067983"), "1067983", "acc-valid") == "0001067983"


@pytest.mark.parametrize(
    "xml_cik,symbol,expected_err",
    [
        ("0000920760", "LEN", "ISSUER_CIK_MISMATCH"),
        ("0000927066", "DVA", "ISSUER_CIK_MISMATCH"),
        ("0000908937", "SIRI", "ISSUER_CIK_MISMATCH"),
        (None, "BRK-B", "MISSING_XML_ISSUER_CIK"),
        ("", "BRK-B", "MISSING_XML_ISSUER_CIK"),
        ("INVALID_CIK", "BRK-B", "INVALID_XML_ISSUER_CIK"),
    ],
)
def test_verify_form4_xml_issuer_cik_fails_closed(xml_cik: str | None, symbol: str, expected_err: str) -> None:
    xml = _form4_xml(xml_cik, reporting_cik="0001067983", symbol=symbol)
    with pytest.raises(ValueError, match=expected_err):
        verify_form4_xml_issuer_cik(xml, "0001067983", "acc-bad")


def test_verify_form4_xml_issuer_cik_rejects_bad_xml_and_target() -> None:
    with pytest.raises(ValueError, match="INVALID_TARGET_CIK"):
        verify_form4_xml_issuer_cik(_form4_xml("0001067983"), "bad-cik", "acc-1")
    with pytest.raises(ValueError, match="XML_PARSE_ERROR"):
        verify_form4_xml_issuer_cik("<broken", "0001067983", "acc-2")


def test_save_raw_filing_guarded_blocks_third_party_before_db_write() -> None:
    mock_conn = MagicMock()
    repo = PostgresSmartMoneyRepository("postgresql://unused")
    dva_filing = {
        "accession_number": "0001193125-26-438090",
        "cik": "0001067983",
        "ticker": "BRK-B",
        "company_name": "BERKSHIRE HATHAWAY INC",
        "filing_date": "2026-10-29",
        "accepted_datetime": "2026-10-29T21:21:38Z",
        "xml_content": _form4_xml("0000927066", reporting_cik="0001067983", symbol="DVA"),
        "content_hash": "h1",
        "source_url": "https://sec.gov/dva",
    }
    with pytest.raises(ValueError, match="ISSUER_CIK_MISMATCH"):
        repo.save_raw_filing(dva_filing, conn=mock_conn, enforce_issuer_cik_guard=True)
    mock_conn.cursor.assert_not_called()


def test_continuous_pipeline_rejects_third_party_before_any_writes() -> None:
    mock_repo = MagicMock()
    pipeline = SmartMoneyContinuousPipeline(repository=mock_repo, allow_test_mode=True)
    raw_filings = [
        {
            "accession_number": "0001193125-26-445930",
            "cik": "0001067983",
            "ticker": "BRK-B",
            "company_name": "BERKSHIRE HATHAWAY INC",
            "filing_date": "2026-11-03",
            "accepted_datetime": "2026-11-04T02:30:04Z",
            "document_type": "4",
            "xml_content": _form4_xml("0000908937", reporting_cik="0001067983", symbol="SIRI"),
            "content_hash": "h2",
            "source_url": "https://sec.gov/siri",
        }
    ]
    with pytest.raises(ValueError, match="ISSUER_CIK_MISMATCH"):
        pipeline._parse_and_reconcile_transaction(raw_filings, "cycle-1", "2026-11-30T21:15:00Z", MagicMock())
    mock_repo.save_raw_filing.assert_not_called()
    mock_repo.save_availability.assert_not_called()
    mock_repo.save_parsed_transactions.assert_not_called()


def test_per_ticker_allowlist_preserves_nvda_and_isolates_removals() -> None:
    # 1. Legacy NVDA flag preserved when explicit allowlist is unset
    with patch.dict(os.environ, {"ARX_NVDA_FORM4_PUBLIC_SCORING": "true"}, clear=False):
        os.environ.pop("ARX_FORM4_PUBLIC_SCORING_ALLOWLIST", None)
        assert get_form4_public_scoring_allowlist() == {"NVDA"}
        assert is_nvda_form4_public_scoring_enabled("NVDA") is True
        assert is_nvda_form4_public_scoring_enabled("BRK-B") is False
        assert is_nvda_form4_public_scoring_enabled("AAPL") is False

    # 2. Explicit multi-ticker allowlist enables both without affecting others
    with patch.dict(
        os.environ,
        {"ARX_NVDA_FORM4_PUBLIC_SCORING": "false", "ARX_FORM4_PUBLIC_SCORING_ALLOWLIST": "NVDA, BRK-B"},
        clear=False,
    ):
        assert get_form4_public_scoring_allowlist() == {"NVDA", "BRK-B"}
        assert is_nvda_form4_public_scoring_enabled("NVDA") is True
        assert is_nvda_form4_public_scoring_enabled("BRK-B") is True
        assert is_nvda_form4_public_scoring_enabled("AAPL") is False

    # 3. Removing one ticker leaves the remaining ticker unaffected
    with patch.dict(
        os.environ,
        {"ARX_NVDA_FORM4_PUBLIC_SCORING": "false", "ARX_FORM4_PUBLIC_SCORING_ALLOWLIST": "NVDA"},
        clear=False,
    ):
        assert is_nvda_form4_public_scoring_enabled("NVDA") is True
        assert is_nvda_form4_public_scoring_enabled("BRK-B") is False

    # 4. Shadow allowlist mirrors the same behavior
    with patch.dict(
        os.environ,
        {"ARX_NVDA_FORM4_SHADOW_SCORING": "true", "ARX_FORM4_SHADOW_SCORING_ALLOWLIST": "BRK-B"},
        clear=False,
    ):
        assert get_form4_shadow_scoring_allowlist() == {"NVDA", "BRK-B"}
        assert is_nvda_form4_shadow_scoring_enabled("NVDA") is True
        assert is_nvda_form4_shadow_scoring_enabled("BRK-B") is True
        assert is_nvda_form4_shadow_scoring_enabled("AAPL") is False
