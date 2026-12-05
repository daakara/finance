"""
Unit and HTTP route parity tests for default-off NVDA-only Form 4 shadow scoring.
"""

import os
import json
import hashlib
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.routes.analytics as analytics_mod
from analyst_dashboard.data.sec_edgar_fetcher import is_nvda_form4_shadow_scoring_enabled


MOCK_TECH = {
    "executionStatus": "IN_BUY_ZONE",
    "riskRewardRatio": 2.8,
    "setup_pattern": "VCP Setup",
    "stage_phase": "Stage 2 Advancing Growth Phase",
    "rsi_14": 58.0,
    "stop_loss": 130.0,
    "current_price": 142.5,
}
MOCK_FUND = {"qualityScore": 88.0, "piotroski_f": 8, "growthScore": 90.0, "valuationScore": 65.0}
MOCK_FUND_PROV = {"isVerified": True, "source": "SEC_EDGAR_10K"}
MOCK_MACRO = {"yield_curve_10y2y": 0.25, "credit_spread": 3.4}


def _complete_buy_envelope():
    return {
        "status": "AVAILABLE_WITH_RESULTS",
        "status_code": 200,
        "cik": "0001045810",
        "items": [
            {
                "form": "4",
                "filing_date": "2026-09-18",
                "accession_number": "0001045810-26-000901",
                "has_ledger_public_availability": True,
                "has_parsed_transaction": True,
                "transactions": [
                    {
                        "transaction_id": "tx-buy-1",
                        "transaction_code": "P",
                        "transaction_type": "Purchase (Code P)",
                        "total_value_usd": 1500000.0,
                        "is_effective": True,
                    }
                ],
            }
        ],
        "cached": True,
        "coverage_status": "COMPLETE",
        "certified_watermark": "2026-09-19T21:13:29Z",
        "receipt_inventory_count": 1,
        "is_pipeline_held": True,
    }


def test_flag_default_off_and_nvda_only():
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("ARX_NVDA_FORM4_SHADOW_SCORING", None)
        assert is_nvda_form4_shadow_scoring_enabled("NVDA") is False
    with patch.dict(os.environ, {"ARX_NVDA_FORM4_SHADOW_SCORING": "true"}):
        assert is_nvda_form4_shadow_scoring_enabled("NVDA") is True
        assert is_nvda_form4_shadow_scoring_enabled("AAPL") is False


def test_qualifying_complete_receipt_produces_isolated_shadow_score():
    env = _complete_buy_envelope()
    with patch.dict(os.environ, {"ARX_NVDA_FORM4_SHADOW_SCORING": "true"}):
        res = analytics_mod.evaluate_nvda_form4_shadow_score(
            "NVDA", env, MOCK_TECH, MOCK_FUND, None, MOCK_MACRO, MOCK_FUND_PROV
        )
    assert res is not None
    assert res["shadow_scored"] is True
    assert res["scoring_cutoff"] == "2026-09-19T21:13:29Z"
    assert res["smart_money_pillar"]["score"] == 90.0
    assert res["smart_money_pillar"]["pointContribution"] == 22.5
    assert res["options_status"] == "UNAVAILABLE"
    assert res["congress_status"] == "PIPELINE_HELD"


def test_rejects_acceptance_proxy_and_truncated_inventory_and_missing_tx():
    with patch.dict(os.environ, {"ARX_NVDA_FORM4_SHADOW_SCORING": "true"}):
        # 1. Acceptance-proxy fallback rejected
        env_proxy = _complete_buy_envelope()
        env_proxy["items"][0]["has_ledger_public_availability"] = False
        r1 = analytics_mod.evaluate_nvda_form4_shadow_score(
            "NVDA", env_proxy, MOCK_TECH, MOCK_FUND, None, MOCK_MACRO, MOCK_FUND_PROV
        )
        assert r1["shadow_scored"] is False
        assert r1["reason"].startswith("ACCEPTANCE_PROXY_REJECTED")

        # 2. Receipt inventory > public preview limit (LIMIT 25) rejected explicitly
        env_trunc = _complete_buy_envelope()
        env_trunc["receipt_inventory_count"] = 26
        r2 = analytics_mod.evaluate_nvda_form4_shadow_score(
            "NVDA", env_trunc, MOCK_TECH, MOCK_FUND, None, MOCK_MACRO, MOCK_FUND_PROV
        )
        assert r2["shadow_scored"] is False
        assert r2["reason"] == "INVENTORY_EXCEEDS_PREVIEW_LIMIT:26>1"

        # 3. Missing parsed transaction data fails closed
        env_no_tx = _complete_buy_envelope()
        env_no_tx["items"][0]["has_parsed_transaction"] = False
        env_no_tx["items"][0]["transactions"] = []
        r3 = analytics_mod.evaluate_nvda_form4_shadow_score(
            "NVDA", env_no_tx, MOCK_TECH, MOCK_FUND, None, MOCK_MACRO, MOCK_FUND_PROV
        )
        assert r3["shadow_scored"] is False
        assert r3["reason"] == "MISSING_TRANSACTION_DATA"


def test_distinguishes_certified_zero_activity_vs_empty_eligible_trade_set():
    with patch.dict(os.environ, {"ARX_NVDA_FORM4_SHADOW_SCORING": "true"}):
        # Certified zero activity (AVAILABLE_NO_RESULTS + COMPLETE)
        env_zero = {
            "status": "AVAILABLE_NO_RESULTS",
            "status_code": 200,
            "cik": "0001045810",
            "items": [],
            "cached": True,
            "coverage_status": "COMPLETE",
            "certified_watermark": "2026-09-19T21:13:29Z",
            "receipt_inventory_count": 0,
            "is_pipeline_held": True,
        }
        r_zero = analytics_mod.evaluate_nvda_form4_shadow_score(
            "NVDA", env_zero, MOCK_TECH, MOCK_FUND, None, MOCK_MACRO, MOCK_FUND_PROV
        )
        assert r_zero["certified_zero_activity"] is True
        assert r_zero["empty_eligible_trade_set"] is False
        assert r_zero["sec_form4_status"] == "VERIFIED_NO_ACTIVITY"
        assert r_zero["smart_money_pillar"]["pointContribution"] == 0.0

        # Empty eligible trade set (Code F tax withholding only)
        env_tax = _complete_buy_envelope()
        env_tax["items"][0]["transactions"][0]["transaction_code"] = "F"
        env_tax["items"][0]["transactions"][0]["transaction_type"] = "Tax Withholding (Code F)"
        r_tax = analytics_mod.evaluate_nvda_form4_shadow_score(
            "NVDA", env_tax, MOCK_TECH, MOCK_FUND, None, MOCK_MACRO, MOCK_FUND_PROV
        )
        assert r_tax["certified_zero_activity"] is False
        assert r_tax["empty_eligible_trade_set"] is True
        assert r_tax["sec_form4_status"] == "EMPTY_ELIGIBLE_TRADE_SET"
        assert r_tax["smart_money_pillar"]["pointContribution"] == 0.0
        assert r_zero["confluenceScore"] == r_tax["confluenceScore"]


def test_inventory_scoping_ignores_pre_window_holding_only_and_fails_closed_on_missing():
    with patch.dict(os.environ, {"ARX_NVDA_FORM4_SHADOW_SCORING": "true"}):
        env = _complete_buy_envelope()
        env["receipt_accession_inventory"] = ["0001045810-26-000901"]
        # Pre-window holding-only filing (like 2026-08-24) with no parsed transactions must be ignored
        env["items"].append({
            "form": "4",
            "filing_date": "2026-08-24",
            "accession_number": "0001347842-26-000015",
            "has_ledger_public_availability": True,
            "has_parsed_transaction": False,
            "transactions": [],
        })
        res = analytics_mod.evaluate_nvda_form4_shadow_score(
            "NVDA", env, MOCK_TECH, MOCK_FUND, None, MOCK_MACRO, MOCK_FUND_PROV
        )
        assert res["shadow_scored"] is True
        assert res["smart_money_pillar"]["score"] == 90.0

        # Missing required in-window accession (e.g. truncated by preview limit) must fail closed
        env_missing = _complete_buy_envelope()
        env_missing["receipt_accession_inventory"] = [
            "0001045810-26-000901",
            "0001045810-26-000902",
        ]
        env_missing["receipt_inventory_count"] = 2
        res_missing = analytics_mod.evaluate_nvda_form4_shadow_score(
            "NVDA", env_missing, MOCK_TECH, MOCK_FUND, None, MOCK_MACRO, MOCK_FUND_PROV
        )
        assert res_missing["shadow_scored"] is False
        assert res_missing["reason"] == "MISSING_REQUIRED_INVENTORY_ACCESSIONS:0001045810-26-000902"


def test_public_form4_flag_default_off_and_non_nvda():
    from analyst_dashboard.data.sec_edgar_fetcher import is_nvda_form4_public_scoring_enabled

    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("ARX_NVDA_FORM4_PUBLIC_SCORING", None)
        assert is_nvda_form4_public_scoring_enabled("NVDA") is False

    with patch.dict(os.environ, {"ARX_NVDA_FORM4_PUBLIC_SCORING": "true"}):
        assert is_nvda_form4_public_scoring_enabled("NVDA") is True
        assert is_nvda_form4_public_scoring_enabled("AAPL") is False


def test_public_form4_scores_nvda_and_preserves_invalidation_and_certified_vs_cached():
    env = _complete_buy_envelope()
    env["filings_count"] = 2
    env["receipt_accession_inventory"] = ["0001045810-26-000901"]
    env["items"].append({
        "form": "4",
        "filing_date": "2026-08-24",
        "accession_number": "0001347842-26-000015",
        "has_ledger_public_availability": True,
        "has_parsed_transaction": False,
        "transactions": [],
    })

    with patch.object(analytics_mod.sec_fetcher, "get_shadow_form4_envelope", return_value=env):
        prepared, err = analytics_mod._validate_and_prepare_nvda_form4_envelope("NVDA", env)
        assert err is None and prepared is not None
        assert len(prepared["items"]) == 1
        assert env["filings_count"] == 2

        pub_smart = analytics_mod.smart_money_engine.assess_symbol(
            symbol="NVDA",
            asset_class="EQUITY",
            security_type="COMMON_STOCK",
            include_curated=False,
            live_sec=prepared,
        )
        pub_conf_inputs = analytics_mod._build_smart_money_confluence_inputs(
            "NVDA",
            asset_class="EQUITY",
            security_type="COMMON_STOCK",
            include_curated=False,
            live_sec=prepared,
        )
        conf_on = analytics_mod.confluence_engine.calculate_confluence(
            symbol="NVDA",
            technical_data=MOCK_TECH,
            smart_money_data=pub_conf_inputs,
            fundamental_data=None,
            catalyst_data=None,
            macro_data=MOCK_MACRO,
            fundamental_provenance={"isVerified": False, "evidenceStatus": "UNVERIFIED"},
            asset_class="EQUITY",
        )
        conf_off = analytics_mod.confluence_engine.calculate_confluence(
            symbol="NVDA",
            technical_data=MOCK_TECH,
            smart_money_data=None,
            fundamental_data=None,
            catalyst_data=None,
            macro_data=MOCK_MACRO,
            fundamental_provenance={"isVerified": False, "evidenceStatus": "UNVERIFIED"},
            asset_class="EQUITY",
        )
        assert conf_on["confluenceScore"] != conf_off["confluenceScore"]
        sm_pillar = next(p for p in conf_on["pillars"] if p["pillar"] == "SMART_MONEY_FLOW")
        assert sm_pillar["score"] == 90.0

        trace = analytics_mod.DecisionTraceEngine.build_decision_trace(
            symbol="NVDA",
            current_price=150.0,
            candles=[{"time": "2026-11-30", "close": 150.0}] * 20,
            freshness={"status": "FRESH", "stalenessDays": 0, "candleCount": 20},
            technicals=MOCK_TECH,
            confluence=conf_on,
            factor_scores={},
            optimal_execution={},
            smart_money=pub_smart,
            macro_difficulty=None,
            catalyst_report=None,
            user_role="retail",
            security_type="COMMON_STOCK",
            asset_class="EQUITY",
        )
        assert trace["isActionable"] is False
        assert trace["canSizeTrade"] is False
        assert trace["decisionState"] in ("EVIDENCE_INCOMPLETE", "INSUFFICIENT_DATA")
