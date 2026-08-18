from __future__ import annotations

from dataclasses import dataclass
import math
import re


@dataclass
class ValidationResult:
    valid: bool
    checked_facts: int
    warnings: list[str]


NUMBER_PATTERN = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?%?")


def validate_numeric_claims(answer: str, evidence_text: str) -> ValidationResult:
    """
    Lightweight guardrail: if an answer contains numeric claims, verify that
    each normalized number appears in the deterministic evidence payload.
    This is intentionally conservative.
    """
    answer_numbers = NUMBER_PATTERN.findall(answer)
    evidence_numbers = {
        token.rstrip("%").lower()
        for token in NUMBER_PATTERN.findall(evidence_text)
    }

    warnings = []
    checked = 0
    for token in answer_numbers:
        normalized = token.rstrip("%").lower()
        try:
            value = float(normalized)
        except ValueError:
            continue
        checked += 1

        if normalized not in evidence_numbers:
            # Allow rounded claims if a nearby evidence number exists.
            candidates = []
            for e in evidence_numbers:
                try:
                    candidates.append(float(e))
                except ValueError:
                    pass
            if not any(
                math.isclose(value, c, rel_tol=0.02, abs_tol=0.05)
                for c in candidates
            ):
                warnings.append(f"Numeric claim '{token}' was not directly supported.")

    return ValidationResult(
        valid=not warnings,
        checked_facts=checked,
        warnings=warnings,
    )
