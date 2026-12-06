"""Interpretable linguistic risk & specificity indicators for ReviewTrust Phase 2.

Preserves and improves the heuristic signals from legacy/reviewtrust_v2.py while
avoiding substring errors, overlapping double-counting, and arbitrary probability scores.
"""

from __future__ import annotations

import re
from typing import Any

from src.data.preprocess import clean_review_text

# Ordered longest-first to avoid double-counting overlapping substrings
PROMOTIONAL_PHRASES: tuple[str, ...] = (
    "best product ever",
    "best hotel ever",
    "worth every penny",
    "highly recommended",
    "cannot recommend enough",
    "changed my life",
    "must buy",
    "amazing product",
    "excellent product",
    "buy it now",
    "five stars",
    "10/10",
)

WORD_RE = re.compile(r"\b[a-zA-Z0-9']+\b")
EXCLAMATION_RUN_RE = re.compile(r"!{2,}")
ALL_CAPS_WORD_RE = re.compile(r"\b[A-Z]{4,}\b")
ADJACENT_REPEAT_RE = re.compile(r"\b([a-zA-Z]{2,})\s+\1\b", re.IGNORECASE)
SPECIFIC_DETAIL_RE = re.compile(
    r"\b(?:\d+(?:\.\d+)?\s*(?:hours?|hrs?|minutes?|mins?|days?|weeks?|months?|years?|gb|mb|mah|mm|cm|kg|g|oz|inch|inches|fps|hz|watts?|w|dollars?|bucks|\$)|"
    r"battery|charging|display|screen|camera|hinge|zipper|stitching|fabric|sizing|firmware|bluetooth|wifi|delivery|packaging|warranty|refund)\b",
    re.IGNORECASE,
)


def _find_non_overlapping_phrases(text_lower: str, phrases: tuple[str, ...]) -> list[str]:
    """Match promotional phrases via word boundaries without double-counting overlapping spans."""
    matched_spans: list[tuple[int, int]] = []
    matched_phrases: list[str] = []

    for phrase in sorted(phrases, key=len, reverse=True):
        pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")
        for match in pattern.finditer(text_lower):
            start, end = match.span()
            overlaps = any(not (end <= s or start >= e) for s, e in matched_spans)
            if not overlaps:
                matched_spans.append((start, end))
                matched_phrases.append(match.group(0))
                break

    return matched_phrases


def extract_linguistic_signals(text: str) -> dict[str, Any]:
    """Extract modular, non-overlapping linguistic signals from a review string.

    Distinguishes weak heuristic risk signals from observable specificity indicators,
    without assigning arbitrary fraud probabilities.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected string review text, got {type(text).__name__}.")

    cleaned = clean_review_text(text)
    if not cleaned:
        raise ValueError("Review text cannot be empty or whitespace-only.")

    text_lower = cleaned.lower()
    words = WORD_RE.findall(text_lower)
    word_count = len(words)
    char_length = len(cleaned)
    unique_words = len(set(words))
    type_token_ratio = round(unique_words / word_count, 3) if word_count > 0 else 0.0

    signals: list[dict[str, str]] = []

    # 1. Promotional phrases (weak heuristic unless heavily stacked)
    promo_matches = _find_non_overlapping_phrases(text_lower, PROMOTIONAL_PHRASES)
    if promo_matches:
        severity = "medium" if len(promo_matches) >= 3 else "low"
        signals.append(
            {
                "type": "promotional_language",
                "severity": severity,
                "evidence": ", ".join(promo_matches),
                "explanation": (
                    f"Detected {len(promo_matches)} generic promotional phrase(s); "
                    "enthusiastic phrasing alone does not prove deception."
                ),
                "source": "linguistic_rules",
            }
        )

    # 2. Excessive punctuation or shouting
    total_exclamations = cleaned.count("!")
    runs = EXCLAMATION_RUN_RE.findall(cleaned)
    all_caps = ALL_CAPS_WORD_RE.findall(cleaned)
    if total_exclamations >= 3 or len(runs) >= 1:
        signals.append(
            {
                "type": "excessive_punctuation",
                "severity": "low" if total_exclamations < 6 else "medium",
                "evidence": f"{total_exclamations} exclamation mark(s)" + (f", runs={runs}" if runs else ""),
                "explanation": "Repeated exclamation emphasis detected.",
                "source": "linguistic_rules",
            }
        )
    if len(all_caps) >= 2:
        signals.append(
            {
                "type": "excessive_capitalization",
                "severity": "low",
                "evidence": ", ".join(all_caps[:5]),
                "explanation": "Multiple all-uppercase words detected.",
                "source": "linguistic_rules",
            }
        )

    # 3. Very short / generic review
    if word_count < 8:
        signals.append(
            {
                "type": "short_generic_review",
                "severity": "low",
                "evidence": f"{word_count} word(s)",
                "explanation": "Very short review lacks detailed context.",
                "source": "linguistic_rules",
            }
        )

    # 4. Repeated words or low lexical diversity
    adjacent_repeats = [m.group(0) for m in ADJACENT_REPEAT_RE.finditer(cleaned)]
    if adjacent_repeats:
        signals.append(
            {
                "type": "repeated_words",
                "severity": "low",
                "evidence": ", ".join(adjacent_repeats[:5]),
                "explanation": "Adjacent duplicated word(s) detected.",
                "source": "linguistic_rules",
            }
        )

    if word_count >= 20 and type_token_ratio < 0.50:
        signals.append(
            {
                "type": "repetitive_wording",
                "severity": "medium",
                "evidence": f"type_token_ratio={type_token_ratio} across {word_count} words",
                "explanation": "Unusually low lexical diversity across review text.",
                "source": "linguistic_rules",
            }
        )

    # 5. Observable product/usage specificity (contextual positive evidence, not a risk signal)
    detail_matches = list(dict.fromkeys(m.group(0).lower() for m in SPECIFIC_DETAIL_RE.finditer(cleaned)))
    if detail_matches:
        signals.append(
            {
                "type": "product_specific_details",
                "severity": "info",
                "evidence": ", ".join(detail_matches[:6]),
                "explanation": "Contains measurable or component-specific usage details.",
                "source": "linguistic_rules",
            }
        )

    return {
        "metrics": {
            "word_count": word_count,
            "char_length": char_length,
            "unique_word_count": unique_words,
            "type_token_ratio": type_token_ratio,
            "exclamation_count": total_exclamations,
            "promotional_phrase_count": len(promo_matches),
            "specific_detail_count": len(detail_matches),
        },
        "signals": signals,
    }
