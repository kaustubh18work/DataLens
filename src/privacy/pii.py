from __future__ import annotations

import re

import pandas as pd


PATTERNS = {
    "email": re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$"),
    "phone": re.compile(r"^\+?[\d\s().-]{8,}$"),
    "aadhaar_like": re.compile(r"^\d{4}\s?\d{4}\s?\d{4}$"),
    "pan_like": re.compile(r"^[A-Z]{5}\d{4}[A-Z]$"),
}


def _name_signal(column: str) -> set[str]:
    name = column.lower()
    found = set()
    if any(t in name for t in ("email", "e_mail", "mail")):
        found.add("email")
    if any(t in name for t in ("phone", "mobile", "telephone", "tel")):
        found.add("phone")
    if any(t in name for t in ("aadhaar", "aadhar")):
        found.add("aadhaar_like")
    if "pan" in name and "company" not in name:
        found.add("pan_like")
    if any(t in name for t in ("passport",)):
        found.add("passport")
    return found


def detect_pii(df: pd.DataFrame, sample_size: int = 1000) -> pd.DataFrame:
    rows = []
    sample = df.head(sample_size)

    for column in df.columns:
        values = sample[column].dropna().astype(str).str.strip()
        detected: set[str] = set()
        phone_pattern_match = False

        for label, pattern in PATTERNS.items():
            if not len(values):
                continue
            matches = values.str.fullmatch(pattern).fillna(False)
            if label == "phone":
                # Dates such as 2026-01-01 contain eight digits and hyphens but
                # are not telephone numbers.
                matches = matches & ~values.str.fullmatch(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}")
                digit_counts = values.str.replace(r"\D", "", regex=True).str.len()
                matches = matches & digit_counts.between(8, 15)
            if label == "phone" and matches.mean() >= 0.8:
                phone_pattern_match = True
            if matches.mean() >= 0.8:
                detected.add(label)

        name_signals = _name_signal(str(column))
        detected.update(name_signals)

        # Phone requires a strong value pattern or an explicit phone-like
        # column name; date-like values cannot qualify.
        if "phone" in detected and "phone" not in name_signals and not phone_pattern_match:
            detected.discard("phone")

        risk = "high" if detected else "low"
        rows.append({
            "column": column,
            "pii_types": sorted(detected),
            "risk": risk,
        })

    return pd.DataFrame(rows)
