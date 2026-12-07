"""Detect mention forms eligible for conservative repair."""
import re
from pathlib import Path
from typing import Any

DICTIONARY_PATHS = [Path("/usr/share/dict/words"), Path("/usr/share/dict/american-english")]
KNOWN_ABBREVIATIONS = {
    "NASA", "FBI", "CIA", "NSA", "FAA", "FDA", "CDC", "EPA", "DOE", "DOD", "DHS", "USDA", "NOAA", "NHTSA", "OSHA",
    "SEC", "FTC", "FCC", "IRS", "FEMA", "UN", "U.N", "WHO", "UNESCO", "UNICEF", "WTO", "IMF", "NATO", "EU", "OPEC",
    "ASEAN", "OECD", "IAEA", "ILO", "IOC", "FIFA", "ICC", "ICJ", "WFP", "UNHCR", "AI", "ML", "NLP", "CNN", "RNN",
    "LSTM", "GPU", "CPU", "RAM", "SSD", "HTTP", "HTTPS", "TCP", "UDP", "DNS", "IP", "API", "SQL", "HTML", "CSS",
    "DNA", "RNA", "MRNA", "PCR", "MRI", "CT", "ECG", "ICU", "HIV", "AIDS", "GDP", "CPI", "IPO", "ETF", "CEO", "CFO",
    "COO", "HR", "R&D", "M&A", "UCLA", "MIT", "NYU", "LSE", "UCL", "CALTECH", "NHS", "BBC", "ESPN", "NBA", "NFL",
    "MLB", "NCAA", "UEFA", "F1", "USPS", "NYPD", "LAPD", "MTA", "HSBC", "AFP", "ABC", "CBS", "CAIR", "NTFS", "FUSE", "QNX", "SAS"
}
_WORD_FORMS: set[str] | None = None


def load_word_forms() -> set[str]:
    global _WORD_FORMS
    if _WORD_FORMS is not None:
        return _WORD_FORMS
    forms: set[str] = set()
    for path in DICTIONARY_PATHS:
        if not path.exists():
            continue
        try:
            with path.open("r", encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    word = line.strip()
                    if word and re.fullmatch(r"[A-Za-z][A-Za-z'-]*", word):
                        forms.add(word)
        except OSError:
            continue
    _WORD_FORMS = forms
    return forms


def titlecase_word(text: str) -> str:
    return "-".join(part[:1].upper() + part[1:].lower() for part in text.split("-"))


def appears_in_context_as_normal_word(mention: str, row: dict[str, Any]) -> bool:
    context = f"{row.get('context_left', '')} {row.get('context_right', '')}"
    normal = titlecase_word(mention)
    lower = mention.lower()
    return bool(re.search(rf"(?<![A-Za-z])({re.escape(normal)}|{re.escape(lower)})(?![A-Za-z])", context))


def canonical_abbrev_key(mention: str) -> str:
    return re.sub(r"[^A-Za-z0-9&]", "", mention).upper()


def is_known_abbreviation(mention: str) -> bool:
    key = canonical_abbrev_key(mention)
    return key in {canonical_abbrev_key(item) for item in KNOWN_ABBREVIATIONS}


def is_uppercase_common_word(mention: str, row: dict[str, Any]) -> bool:
    if is_known_abbreviation(mention):
        return False
    if not re.fullmatch(r"[A-Z][A-Z-]{2,}", mention):
        return False
    if len(mention.replace("-", "")) <= 3:
        return False
    forms = load_word_forms()
    lower = mention.lower()
    title = titlecase_word(mention)
    if lower in forms:
        return True
    if title in forms:
        return True
    if appears_in_context_as_normal_word(mention, row):
        return True
    if "-" in mention:
        return True
    if len(mention.replace("-", "")) > 5:
        return True
    return False


def is_abbreviation_like(row: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    mention = str(row.get("mention", "")).strip()
    detail = {"source_mention": mention}
    if not mention:
        detail["gate_reason"] = "empty_mention"
        return False, detail

    if is_uppercase_common_word(mention, row):
        detail["gate_reason"] = "uppercase_common_word"
        return False, detail

    compact = re.sub(r"[^A-Za-z0-9]", "", mention)
    letters = re.sub(r"[^A-Za-z]", "", mention)
    known_abbreviation = is_known_abbreviation(mention)
    has_acronym_punctuation = bool(re.fullmatch(r"(?:[A-Z]\.){2,}[A-Z]?\.?", mention) or re.fullmatch(r"[A-Z](?:[&/][A-Z])+", mention))
    is_short_all_caps = bool(re.fullmatch(r"[A-Z][A-Z0-9]{1,5}", compact) and letters.upper() == letters and len(letters) >= 2)
    is_mixed_short_code = bool(known_abbreviation and re.fullmatch(r"[A-Z]+[0-9]+|[A-Z]*[0-9]+[A-Z]+", compact) and 2 <= len(compact) <= 12)
    is_mixed_case_abbreviation = bool(known_abbreviation and re.fullmatch(r"[A-Za-z][A-Za-z0-9&.-]{1,12}", mention) and mention != mention.lower())

    should_run = known_abbreviation or has_acronym_punctuation or is_short_all_caps or is_mixed_short_code or is_mixed_case_abbreviation
    detail.update({
        "gate_reason": "abbreviation_like" if should_run else "not_abbreviation_like",
        "known_abbreviation": known_abbreviation,
        "has_acronym_punctuation": has_acronym_punctuation,
        "is_short_all_caps": is_short_all_caps,
        "is_mixed_short_code": is_mixed_short_code,
        "is_mixed_case_abbreviation": is_mixed_case_abbreviation,
    })
    return should_run, detail



