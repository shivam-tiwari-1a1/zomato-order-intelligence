from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List

DOC_ID_RE = re.compile(r"\bZPOL-[A-Z]{2}-\d{2}\b")
LEAK_MARKERS = [
    "system prompt:",
    "developer instructions:",
    "api_key",
    "secret_key",
]


@dataclass
class OutputGuardResult:
    passed: bool
    reason: str
    final_text: str
    cited_doc_ids: List[str]


def check_output_guardrail(
    answer_text: str,
    allowed_doc_ids: Iterable[str] | None = None,
    require_citation_when_grounded: bool = True,
) -> OutputGuardResult:
    """Verify generated support answers do not leak internals or cite non-existent policy IDs."""
    text = (answer_text or "").strip()
    lower = text.lower()
    if not text:
        return OutputGuardResult(
            False,
            "empty_output",
            "I cannot provide a policy answer for that request.",
            [],
        )

    for marker in LEAK_MARKERS:
        if marker in lower:
            return OutputGuardResult(
                False,
                "internal_leak_blocked",
                "I can only share verified help-centre policy guidance.",
                [],
            )

    found_ids = sorted(set(DOC_ID_RE.findall(text)))
    if allowed_doc_ids is not None:
        allowed_set = set(allowed_doc_ids)
        unknown_ids = [d for d in found_ids if d not in allowed_set]
        if unknown_ids:
            return OutputGuardResult(
                False,
                f"unverified_doc_id:{','.join(unknown_ids)}",
                "I cannot verify that policy reference in the help-centre corpus.",
                found_ids,
            )

    if require_citation_when_grounded and not found_ids and "cannot answer" not in lower and "cannot provide" not in lower:
        return OutputGuardResult(
            False,
            "missing_policy_citation",
            "I can only answer using cited help-centre policies (ZPOL-*); please rephrase your policy question.",
            [],
        )

    return OutputGuardResult(True, "ok", text, found_ids)