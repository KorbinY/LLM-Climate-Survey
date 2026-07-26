from __future__ import annotations

import json
import re

from constants import CONFIDENCE_LEVELS


def word_count(value: str) -> int:
    return len(value.split()) if value else -1


def parse_response(text: str) -> tuple[str, str]:
    cleaned = re.sub(r"```(?:json)?|```", "", str(text), flags=re.I).strip()
    blocks = re.findall(r"\{[^{}]*\}", cleaned, flags=re.S)

    for candidate in reversed(blocks or [cleaned]):
        try:
            payload = json.loads(candidate)
            normalized = {str(key).lower(): value for key, value in payload.items()}
            answer = str(normalized.get("answer", "")).strip()
            confidence = str(
                normalized.get(
                    "confidence", normalized.get("confidence level", "")
                )
            ).strip()
            if answer and confidence:
                return answer, confidence
        except (json.JSONDecodeError, TypeError, AttributeError):
            pass

    answer_match = re.search(
        r"(?is)\banswer\b\s*[\"']?\s*:\s*[\"']?(.*?)(?=,\s*[\"']?"
        r"(?:confidence|confidence level)\b|\n|})",
        cleaned,
    )
    confidence_match = re.search(
        r"(?i)\b(?:confidence|confidence level)\b\s*[\"']?\s*:\s*[\"']?"
        r"(very low|low|medium|high|very high)",
        cleaned,
    )
    answer = (
        answer_match.group(1).strip(" \t\r\n,\"'") if answer_match else ""
    )
    confidence = confidence_match.group(1) if confidence_match else ""
    return answer, confidence


def validate_response(
    answer: str, confidence: str
) -> tuple[bool, str, str]:
    answer = str(answer or "").strip()
    key = re.sub(r"[^A-Za-z]", "", str(confidence or "")).lower()
    canonical_confidence = CONFIDENCE_LEVELS.get(key, "")
    valid_answer = bool(answer) and answer.upper() not in {"ERROR", "N/A"}
    is_valid = valid_answer and bool(canonical_confidence)
    return is_valid, answer, canonical_confidence
