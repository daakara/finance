"""Comprehensive Security and Routing Integrity Tests for ApiKeyAuthMiddleware.

Addresses ARX-TERMINAL-42 under Security Issue #203 (SEC-001 / SEC-002).
Guarantees verified:
1. Genuinely unknown paths return HTTP 404 without emitting CRITICAL security misconfiguration logs.
2. Registered protected routes remain strictly fail-closed (HTTP 500) when production ARX_API_KEY is unconfigured.
3. Public research and delegated-auth routes retain their existing contracts.
4. Framework-aware route matching covers dynamic path parameters, mounted sub-routers, and trailing slashes.
5. Method mismatches on protected routes do not bypass authentication.
6. Handlers for protected routes are never executed without valid authorization.
7. Error responses are generic and do not disclose internal configuration details (e.g. ARX_API_KEY).
"""

import os
import logging
import unittest
from unittest.mock import patch
from starlette.testclient import TestClient
from starlette.responses import JSONResponse
from fastapi import FastAPI, APIRouter

from api.middleware.api_key_auth import (
    ApiKeyAuthMiddleware,
    RouteMatchStatus,
    inspect_route_match,
    is_production,
    get_configured_api_key,
    _secure_compare,
)


class TestApiKeyAuthRoutingSecurity(unittest.TestCase):
    """Adversarial and regression test suite for framework-aware route matching and authentication."""

    def setUp(self):
        self.app = FastAPI()
        self.app.add_middleware(ApiKeyAuthMiddleware)

        self.handler_invocations = {
            "public_health": 0,
            "public_instruments": 0,
            "delegated_cache": 0,
            "protected_classified": 0,
            "protected_dynamic": 0,
            "protected_slash": 0,
            "mounted_action": 0,
        }

        # Public research endpoint 1: /health
        @self.app.get("/health")
        def health_endpoint():
            self.handler_invocations["public_health"] += 1
            return {"status": "online"}

        # Public research endpoint 2: /api/v1/market/instruments/{symbol}
        @self.app.get("/api/v1/market/instruments/{symbol}")
        def instruments_endpoint(symbol: str):
            self.handler_invocations["public_instruments"] += 1
            return {"symbol": symbol, "status": "ACTIVE"}

        # Delegated auth endpoint: /api/v1/cache/clear
        @self.app.post("/api/v1/cache/clear")
        def cache_clear_endpoint():
            self.handler_invocations["delegated_cache"] += 1
            return {"status": "purged"}

        # Registered protected static endpoint: /api/v1/protected/classified
        @self.app.get("/api/v1/protected/classified")
        def protected_classified_endpoint():
            self.handler_invocations["protected_classified"] += 1
            return {"data": "classified_payload"}

        # Registered protected dynamic endpoint: /api/v1/protected/users/{user_id}
        @self.app.get("/api/v1/protected/users/{user_id}")
        def protected_dynamic_endpoint(user_id: str):
            self.handler_invocations["protected_dynamic"] += 1
            return {"user_id": user_id, "role": "admin"}

        # Registered protected route with trailing slash: /api/v1/protected/trailing/
        @self.app.get("/api/v1/protected/trailing/")
        def protected_trailing_endpoint():
            self.handler_invocations["protected_slash"] += 1
            return {"trailing": True}

        # Mounted sub-application with its own routes
        subapp = FastAPI()

        @subapp.get("/action")
        def subapp_action():
            self.handler_invocations["mounted_action"] += 1
            return {"mounted": "ok"}

        self.app.mount("/api/v1/subapp", subapp)

        self.client = TestClient(self.app, raise_server_exceptions=False)

    # -------------------------------------------------------------------------
    # 1. Genuinely Unknown Paths Return HTTP 404 Without Critical Sentry Alerts
    # -------------------------------------------------------------------------

    def test_unknown_probe_paths_return_404_in_production_without_critical_log(self):
        """Unknown paths (e.g. decommissioned or crawler probes) return HTTP 404 without logging CRITICAL."""
        probes = [
            "/api/v1/radar",
            "/api/v1/sec/NVDA/filings",
            "/api/v1/sec/filings?symbol=NVDA",
            "/api/v1/insiders/NVDA",
            "/",
            "/api/v1/nonexistent",
            "/api/v1/subapp/unregistered_path",
        ]

        logger = logging.getLogger("api.middleware.api_key_auth")
        with patch.dict(os.environ, {"ENVIRONMENT": "production", "ARX_API_KEY": ""}):
            for path in probes:
                with self.assertLogs(logger, level="DEBUG") as log_capture:
                    resp = self.client.get(path)
                    self.assertEqual(resp.status_code, 404, f"Path {path} did not return 404")
                    data = resp.json()
                    self.assertEqual(data["error"], "Not Found")
                    self.assertEqual(data["message"], "Resource not found.")
                    self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
                    self.assertEqual(resp.headers.get("X-Frame-Options"), "DENY")

                    # Verify no CRITICAL logs were emitted
                    critical_records = [
                        record for record in log_capture.records if record.levelno >= logging.CRITICAL
                    ]
                    self.assertEqual(
                        critical_records,
                        [],
                        f"CRITICAL log erroneously emitted for unknown path {path}: {critical_records}",
                    )

    # -------------------------------------------------------------------------
    # 2. Registered Protected Routes Fail Closed When Production Key Unset
    # -------------------------------------------------------------------------

    def test_registered_protected_route_fails_closed_when_key_unset_in_production(self):
        """Registered protected routes return HTTP 500 with generic error and emit CRITICAL log when key unset."""
        logger = logging.getLogger("api.middleware.api_key_auth")
        with patch.dict(os.environ, {"ENVIRONMENT": "production", "ARX_API_KEY": ""}):
            with self.assertLogs(logger, level="CRITICAL") as log_capture:
                resp = self.client.get("/api/v1/protected/classified")
                self.assertEqual(resp.status_code, 500)
                data = resp.json()
                self.assertEqual(data["error"], "Internal Server Misconfiguration")
                self.assertEqual(data["message"], "Authentication service is currently unavailable.")
                self.assertNotIn("ARX_API_KEY", data["message"])
                self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
                self.assertEqual(self.handler_invocations["protected_classified"], 0)

                # Confirm CRITICAL log specifically fired for the protected route
                critical_messages = [r.getMessage() for r in log_capture.records if r.levelno == logging.CRITICAL]
                self.assertTrue(any("SECURITY FAIL-CLOSED" in msg for msg in critical_messages))
                self.assertTrue(any("/api/v1/protected/classified" in msg for msg in critical_messages))

    # -------------------------------------------------------------------------
    # 3. Public Research Endpoints Retain Existing Contracts
    # -------------------------------------------------------------------------

    def test_public_research_endpoints_permitted_unauthenticated(self):
        """Public research endpoints succeed unauthenticated in production whether key is unset or set."""
        # Unset key
        with patch.dict(os.environ, {"ENVIRONMENT": "production", "ARX_API_KEY": ""}):
            r1 = self.client.get("/health")
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.json()["status"], "online")

            r2 = self.client.get("/api/v1/market/instruments/AAPL")
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.json()["symbol"], "AAPL")

        # Configured key
        with patch.dict(os.environ, {"ENVIRONMENT": "production", "ARX_API_KEY": "prod-secret-key-42"}):
            r3 = self.client.get("/health")
            self.assertEqual(r3.status_code, 200)

            r4 = self.client.get("/api/v1/market/instruments/AAPL")
            self.assertEqual(r4.status_code, 200)

    # -------------------------------------------------------------------------
    # 4. Delegated Auth Endpoints Retain Existing Contracts
    # -------------------------------------------------------------------------

    def test_delegated_auth_endpoints_contract_preserved(self):
        """Delegated auth endpoints pass through to route-level auth or validate key integrity."""
        # When ARX_API_KEY is configured, corrupt X-API-Key is rejected with 403
        with patch.dict(os.environ, {"ENVIRONMENT": "production", "ARX_API_KEY": "prod-secret-key-42"}):
            resp_invalid = self.client.post("/api/v1/cache/clear", headers={"X-API-Key": "corrupt-key"})
            self.assertEqual(resp_invalid.status_code, 403)
            self.assertEqual(resp_invalid.json()["error"], "Forbidden")
            self.assertEqual(self.handler_invocations["delegated_cache"], 0)

            # Valid key passes through to router handler
            resp_valid = self.client.post("/api/v1/cache/clear", headers={"X-API-Key": "prod-secret-key-42"})
            self.assertEqual(resp_valid.status_code, 200)
            self.assertEqual(resp_valid.json()["status"], "purged")
            self.assertEqual(self.handler_invocations["delegated_cache"], 1)

    # -------------------------------------------------------------------------
    # 5. Protected Route Credential Invariants (401 Missing, 403 Invalid, 200 Valid)
    # -------------------------------------------------------------------------

    def test_protected_route_with_configured_production_key(self):
        """Protected routes require valid X-API-Key header when configured in production."""
        with patch.dict(os.environ, {"ENVIRONMENT": "production", "ARX_API_KEY": "prod-secret-key-42"}):
            # Missing key -> 401
            resp_missing = self.client.get("/api/v1/protected/classified")
            self.assertEqual(resp_missing.status_code, 401)
            self.assertEqual(resp_missing.json()["error"], "Unauthorized")
            self.assertEqual(self.handler_invocations["protected_classified"], 0)

            # Invalid key -> 403
            resp_invalid = self.client.get(
                "/api/v1/protected/classified", headers={"X-API-Key": "invalid-key"}
            )
            self.assertEqual(resp_invalid.status_code, 403)
            self.assertEqual(resp_invalid.json()["error"], "Forbidden")
            self.assertEqual(self.handler_invocations["protected_classified"], 0)

            # Valid key -> 200
            resp_valid = self.client.get(
                "/api/v1/protected/classified", headers={"X-API-Key": "prod-secret-key-42"}
            )
            self.assertEqual(resp_valid.status_code, 200)
            self.assertEqual(resp_valid.json()["data"], "classified_payload")
            self.assertEqual(self.handler_invocations["protected_classified"], 1)

    # -------------------------------------------------------------------------
    # 6. Framework-Aware Matching: Dynamic Parameters & Trailing Slashes
    # -------------------------------------------------------------------------

    def test_dynamic_path_parameter_route_matching(self):
        """Dynamic paths (e.g. /users/{user_id}) are correctly recognized as registered routes."""
        with patch.dict(os.environ, {"ENVIRONMENT": "production", "ARX_API_KEY": "prod-secret-key-42"}):
            # Valid parameter path matches registered route
            resp_ok = self.client.get(
                "/api/v1/protected/users/user_99", headers={"X-API-Key": "prod-secret-key-42"}
            )
            self.assertEqual(resp_ok.status_code, 200)
            self.assertEqual(resp_ok.json()["user_id"], "user_99")
            self.assertEqual(self.handler_invocations["protected_dynamic"], 1)

            # Non-existent route pattern still returns 404
            resp_404 = self.client.get(
                "/api/v1/unregistered/users/user_99", headers={"X-API-Key": "prod-secret-key-42"}
            )
            self.assertEqual(resp_404.status_code, 404)

    def test_trailing_slash_normalization_matching(self):
        """Route defined with trailing slash matches both with and without trailing slash."""
        with patch.dict(os.environ, {"ENVIRONMENT": "production", "ARX_API_KEY": "prod-secret-key-42"}):
            # Exact with slash
            r1 = self.client.get(
                "/api/v1/protected/trailing/", headers={"X-API-Key": "prod-secret-key-42"}
            )
            self.assertEqual(r1.status_code, 200)

            # Without trailing slash
            r2 = self.client.get(
                "/api/v1/protected/trailing", headers={"X-API-Key": "prod-secret-key-42"}
            )
            self.assertEqual(r2.status_code, 200)

    def test_mounted_subapplication_route_matching(self):
        """Mounted FastAPI subapplications are resolved via framework-aware inspection."""
        with patch.dict(os.environ, {"ENVIRONMENT": "production", "ARX_API_KEY": "prod-secret-key-42"}):
            # Registered mounted route
            r_ok = self.client.get(
                "/api/v1/subapp/action", headers={"X-API-Key": "prod-secret-key-42"}
            )
            self.assertEqual(r_ok.status_code, 200)
            self.assertEqual(r_ok.json()["mounted"], "ok")
            self.assertEqual(self.handler_invocations["mounted_action"], 1)

            # Non-existent path inside mounted prefix returns 404
            r_404 = self.client.get(
                "/api/v1/subapp/nonexistent", headers={"X-API-Key": "prod-secret-key-42"}
            )
            self.assertEqual(r_404.status_code, 404)

    # -------------------------------------------------------------------------
    # 7. Method Mismatch Invariants: Never Bypass Protected Authentication
    # -------------------------------------------------------------------------

    def test_method_mismatch_on_protected_route_never_bypasses_authentication(self):
        """Sending wrong method (POST instead of GET) on protected route must NOT bypass auth."""
        # Unconfigured key in production -> fails closed with 500
        with patch.dict(os.environ, {"ENVIRONMENT": "production", "ARX_API_KEY": ""}):
            resp_500 = self.client.post("/api/v1/protected/classified")
            self.assertEqual(resp_500.status_code, 500)
            self.assertEqual(self.handler_invocations["protected_classified"], 0)

        # Configured key in production without auth header -> 401
        with patch.dict(os.environ, {"ENVIRONMENT": "production", "ARX_API_KEY": "prod-secret-key-42"}):
            resp_401 = self.client.post("/api/v1/protected/classified")
            self.assertEqual(resp_401.status_code, 401)
            self.assertEqual(self.handler_invocations["protected_classified"], 0)

            # Configured key with invalid auth header -> 403
            resp_403 = self.client.post(
                "/api/v1/protected/classified", headers={"X-API-Key": "wrong-key"}
            )
            self.assertEqual(resp_403.status_code, 403)
            self.assertEqual(self.handler_invocations["protected_classified"], 0)

            # Configured key with VALID auth header -> Starlette handles method mismatch and returns 405
            resp_405 = self.client.post(
                "/api/v1/protected/classified", headers={"X-API-Key": "prod-secret-key-42"}
            )
            self.assertEqual(resp_405.status_code, 405)
            # The protected GET handler was NEVER invoked
            self.assertEqual(self.handler_invocations["protected_classified"], 0)

    # -------------------------------------------------------------------------
    # 8. Generic Client Errors: Zero Exposure of Environment Variables
    # -------------------------------------------------------------------------

    def test_error_responses_do_not_leak_auth_configuration_details(self):
        """Responses for 500, 401, 403, and 404 never contain 'ARX_API_KEY' or internal config details."""
        with patch.dict(os.environ, {"ENVIRONMENT": "production", "ARX_API_KEY": ""}):
            r500 = self.client.get("/api/v1/protected/classified")
            self.assertNotIn("ARX_API_KEY", r500.text)
            self.assertNotIn("configured", r500.text)

        with patch.dict(os.environ, {"ENVIRONMENT": "production", "ARX_API_KEY": "secret"}):
            r401 = self.client.get("/api/v1/protected/classified")
            self.assertNotIn("ARX_API_KEY", r401.text)

            r403 = self.client.get("/api/v1/protected/classified", headers={"X-API-Key": "bad"})
            self.assertNotIn("ARX_API_KEY", r403.text)

            r404 = self.client.get("/api/v1/unknown")
            self.assertNotIn("ARX_API_KEY", r404.text)
