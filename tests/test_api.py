"""Smoke tests for the Phase 1 API."""

import unittest

from fastapi.testclient import TestClient

from backend.main import app


class HealthEndpointTests(unittest.TestCase):
    def test_health_endpoint_reports_api_status(self) -> None:
        with TestClient(app) as client:
            response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok", "service": "api"})


if __name__ == "__main__":
    unittest.main()
