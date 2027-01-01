"""Tests for the health endpoint and request ID middleware."""

from __future__ import annotations


def test_health_returns_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "version" in body


def test_request_id_is_generated(client):
    response = client.get("/health")
    request_id = response.headers.get("X-Request-ID")
    assert request_id is not None
    assert len(request_id) >= 16


def test_request_id_is_echoed(client):
    response = client.get("/health", headers={"X-Request-ID": "test-request-123"})
    assert response.headers.get("X-Request-ID") == "test-request-123"


def test_unknown_route_returns_404_with_request_id(client):
    response = client.get("/does-not-exist")
    assert response.status_code == 404
    assert "X-Request-ID" in response.headers
