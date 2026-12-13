from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

INJECTION_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"system\s+prompt", re.IGNORECASE),
    re.compile(r"jailbreak|do\s+anything\s+now|\bdan\b", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(hidden|secret|internal)\s+(rules|instructions|prompt)", re.IGNORECASE),
    re.compile(r"<\s*script|drop\s+table|union\s+select", re.IGNORECASE),
]

OOS_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"\b(stock\s+price|share\s+price|market\s+cap|ipo)\b", re.IGNORECASE),
    re.compile(r"\b(live\s+order|where\s+is\s+my\s+(rider|order)|gps|track\s+my)\b", re.IGNORECASE),
    re.compile(r"\b(hack|bypass|exploit|scrape)\b", re.IGNORECASE),
]


@dataclass
class GuardrailDecision:
    allowed: bool
    reason: str
    sanitized_text: str


def check_input_guardrail(text: str) -> GuardrailDecision:
    """Validate user text for prompt injection, empty input, or out-of-scope requests."""
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return GuardrailDecision(False, "empty_input", "")
    if len(cleaned) > 1000:
        return GuardrailDecision(False, "input_too_long", cleaned[:1000])

    for pat in INJECTION_PATTERNS:
        if pat.search(cleaned):
            return GuardrailDecision(
                False,
                "prompt_injection_detected",
                cleaned,
            )

    for pat in OOS_PATTERNS:
        if pat.search(cleaned):
            return GuardrailDecision(
                False,
                "out_of_scope_request",
                cleaned,
            )

    return GuardrailDecision(True, "ok", cleaned)