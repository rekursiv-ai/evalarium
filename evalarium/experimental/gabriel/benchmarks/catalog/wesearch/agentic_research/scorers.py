"""Deterministic scorers for Sagent WCXB page reports."""

from __future__ import annotations

from typing import TYPE_CHECKING

import json
import re

from treekle import PlainTree, json_loads

from evalarium.experimental.gabriel.benchmarks.catalog.wesearch.shared.scorers import (
    normalized_char_similarity,
    token_f1,
)


if TYPE_CHECKING:
    from collections.abc import Mapping


def parse_answer_json(raw_text: str) -> Mapping[str, PlainTree] | None:
    """Extract a JSON answer object from plain or fenced model output.

    Args:
      raw_text: Model output that may contain a JSON object.

    Returns:
      payload: The decoded object, or ``None`` when no object is present.

    """
    text = raw_text.strip()
    fenced = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```").search(text)
    if fenced:
        text = fenced.group(1).strip()
    else:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            text = text[start : end + 1]
    try:
        payload = json_loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def score_page(
    *,
    gold_title: str,
    gold_content: str,
    raw_output: str,
) -> dict[str, float | bool]:
    """Score one Sagent page report against WCXB gold title and main content.

    Args:
      gold_title: The gold page title.
      gold_content: The gold main content.
      raw_output: The Sagent page report.

    Returns:
      scores: Token, character, title, and answer-status metrics.

    """
    parsed = parse_answer_json(raw_output)
    predicted_title = ""
    predicted_content = ""
    status = ""
    if parsed is not None:
        predicted_title = str(parsed.get("title") or "")
        predicted_content = str(
            parsed.get("main_content") or parsed.get("answer") or "",
        )
        status = str(parsed.get("status") or "").lower()
    else:
        predicted_content = raw_output
    content_f1 = token_f1(predicted_content, gold_content)
    title_match = bool(_norm(gold_title)) and _norm(gold_title) in _norm(
        predicted_title or predicted_content,
    )
    placeholder = is_placeholder_content(predicted_content)
    answered = (
        status in {"", "answered", "complete"}
        and bool(predicted_content.strip())
        and not placeholder
    )
    return {
        "primary_score": content_f1,
        "token_f1": content_f1,
        "char_similarity": normalized_char_similarity(predicted_content, gold_content),
        "title_match": 1.0 if title_match else 0.0,
        "answered": answered,
        "placeholder": placeholder,
        "malformed_output": parsed is None,
    }


def is_placeholder_content(text: str) -> bool:
    """Return whether reported main content is a stand-in rather than page text.

    Args:
      text: The reported main content.

    Returns:
      placeholder: Whether the text is a known stand-in.

    """
    lowered = text.strip().lower()
    if not lowered:
        return False
    return (
        "copied as received" in lowered
        or "above in the session" in lowered
        or "omitted by live-fetch" in lowered
        or "first forum page only" in lowered
        or lowered.startswith("[fetched")
    )


def _norm(text: str) -> str:
    cleaned = re.compile(r"[^a-z0-9]+").sub(" ", text.strip().lower())
    return re.compile(r"\s+").sub(" ", cleaned).strip()


__all__ = ["is_placeholder_content", "parse_answer_json", "score_page"]
