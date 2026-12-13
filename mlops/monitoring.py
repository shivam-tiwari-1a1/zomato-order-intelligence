from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_LOG_PATH = Path("logs/predictions.jsonl")


def log_prediction_event(
    endpoint: str,
    payload: Dict[str, Any],
    response: Dict[str, Any],
    latency_ms: float,
    log_path: Path = DEFAULT_LOG_PATH,
) -> None:
    """Append a structured JSONL prediction record for online monitoring."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "latency_ms": round(float(latency_ms), 3),
        "input": payload,
        "output": response,
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def summarize_prediction_logs(log_path: Path = DEFAULT_LOG_PATH) -> Dict[str, Any]:
    """Read logs/predictions.jsonl and compute request counts and p50/p95 latency."""
    if not log_path.exists():
        return {"total_requests": 0, "by_endpoint": {}, "p50_latency_ms": 0.0, "p95_latency_ms": 0.0}

    records: List[Dict[str, Any]] = []
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        return {"total_requests": 0, "by_endpoint": {}, "p50_latency_ms": 0.0, "p95_latency_ms": 0.0}

    latencies = sorted(float(r.get("latency_ms", 0.0)) for r in records)
    by_ep: Dict[str, int] = {}
    for r in records:
        ep = str(r.get("endpoint", "unknown"))
        by_ep[ep] = by_ep.get(ep, 0) + 1

    idx_50 = int(0.50 * (len(latencies) - 1))
    idx_95 = int(0.95 * (len(latencies) - 1))
    return {
        "total_requests": len(records),
        "by_endpoint": by_ep,
        "p50_latency_ms": round(latencies[idx_50], 3),
        "p95_latency_ms": round(latencies[idx_95], 3),
    }