"""Tests for WCXB page-report scoring."""

from evalarium.experimental.gabriel.benchmarks.catalog.wesearch.agentic_research.scorers import (
    is_placeholder_content,
    parse_answer_json,
    score_page,
)


def test_matching_main_content_scores_high() -> None:
    raw = (
        '{"case_id": "2869", "status": "answered", '
        '"title": "Git Branching - Branches in a Nutshell", '
        '"main_content": "Nearly every VCS has some form of branching support."}'
    )
    score = score_page(
        gold_title="Git Branching - Branches in a Nutshell",
        gold_content="Nearly every VCS has some form of branching support.",
        raw_output=raw,
    )
    assert score["primary_score"] == 1.0
    assert score["title_match"] == 1.0


def test_wrong_content_scores_low() -> None:
    raw = '{"title": "Other", "main_content": "Unrelated forum post."}'
    score = score_page(
        gold_title="Git Branching - Branches in a Nutshell",
        gold_content="Nearly every VCS has some form of branching support.",
        raw_output=raw,
    )
    assert score["primary_score"] < 0.2
    assert score["title_match"] == 0.0


def test_placeholder_content_is_not_answered() -> None:
    raw = (
        '{"case_id": "0232", "status": "answered", '
        '"title": "Mobile UX Design: A Complete Guide for 2026", '
        '"main_content": "[Fetched live page main content is above in the '
        'session; copied as received.]"}'
    )
    score = score_page(
        gold_title="Mobile UX Design: The Ultimate Guide 2025",
        gold_content="Mobile UX design is the work of making an app easy to use.",
        raw_output=raw,
    )
    assert score["placeholder"] is True
    assert score["answered"] is False


def test_fenced_and_embedded_json_are_parsed() -> None:
    assert parse_answer_json('```json\n{"title": "t"}\n```') == {"title": "t"}
    assert parse_answer_json('prefix {"answer": "body"} suffix') == {"answer": "body"}
    assert parse_answer_json("not json") is None
    assert parse_answer_json("[1]") is None


def test_unparsed_output_is_scored_as_plain_text() -> None:
    score = score_page(gold_title="", gold_content="page text", raw_output="page text")
    assert score["malformed_output"] is True
    assert score["primary_score"] == 1.0
    assert is_placeholder_content("") is False
    assert is_placeholder_content("[fetched later]") is True


def test_omission_note_is_not_answered() -> None:
    raw = (
        '{"case_id": "0537", "status": "answered", '
        '"title": "2024: The year of desktop FreeBSD?", '
        '"main_content": "Yeah, I went there with the title.\\n\\n'
        "[Main content retrieved from first forum page only; page contains "
        'additional 20-page thread omitted by live-fetch response.]"}'
    )
    score = score_page(
        gold_title="2024: The year of desktop FreeBSD?",
        gold_content="Yeah, I went there with the title.",
        raw_output=raw,
    )
    assert score["placeholder"] is True
    assert score["answered"] is False


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
