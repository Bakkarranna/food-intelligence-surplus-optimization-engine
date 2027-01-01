"""Tests for structured request logging."""

from __future__ import annotations

import json


def test_request_log_contains_required_fields(client, capsys):
    response = client.get("/health", headers={"X-Request-ID": "log-check-1"})
    assert response.status_code == 200

    captured = capsys.readouterr().out
    records = []
    for line in captured.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    matching = [r for r in records if r.get("event") == "request_completed"
                and r.get("request_id") == "log-check-1"]
    assert matching, f"No structured log record found in: {captured}"
    record = matching[0]
    for field in ("request_id", "model_version", "latency_ms", "confidence", "status_code"):
        assert field in record
    assert record["latency_ms"] >= 0
    assert "image" not in json.dumps(record).lower()
