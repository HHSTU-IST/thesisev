"""Scoring/rubric security regressions (H4/M2/M5/M6/M8/M13-M16/L6-L9)."""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest

from tests.conftest import build_section, build_thesis_document
from thesisev.llm import ModelConfig
from thesisev.rubric_utils import (
    RubricItem,
    ScoreCriterion,
    merge_rubric_items,
    normalize_rubric_items,
    parse_score_value,
    stringify_format_requirement_value,
)
from thesisev.scoring import (
    MAX_CONTEXT_SECTIONS,
    build_content_context,
    build_score_prompt,
    build_score_report,
    calculate_score_report,
    determine_score_source,
    normalize_llm_score_criteria,
    parse_llm_json_response,
    score_rubric_items,
    validate_rubric_local_scorability,
)
from thesisev.scoring_format import (
    evaluate_docx_expected_rule,
    parse_length_to_points,
    score_format_rules,
)

BUILTIN_RUBRIC = "score_thesis_tech.json"


def _item(
    name: str = "论文质量",
    key: str = "writing_quality",
    *,
    max_score: float = 10.0,
    evaluation: str = "llm",
) -> RubricItem:
    return RubricItem(
        name=name, standards=[], evaluation=evaluation, max_score=max_score, key=key
    )


def _score_items(
    items: list[RubricItem],
    *,
    content_context: dict[str, Any] | None = None,
    model_config: ModelConfig | None = None,
) -> list[ScoreCriterion]:
    return score_rubric_items(
        document=build_thesis_document(),
        topic_analysis={"document_ratio": 0.5, "topic_keywords": []},
        format_issues=[],
        writing_issues=[],
        content_context=content_context if content_context is not None else {},
        keywords=[],
        technology_details=[],
        format_requirements=None,
        rubric_items=items,
        rubric_source=BUILTIN_RUBRIC,
        rubric_filename=BUILTIN_RUBRIC,
        model_config=model_config,
    )


class _TextResponse:
    def __init__(self, text: str) -> None:
        self.content = text


def _patch_llm(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    monkeypatch.setattr(ModelConfig, "is_available", lambda self: True)
    monkeypatch.setattr("thesisev.scoring.create_chat_model", lambda config: object())
    monkeypatch.setattr(
        "thesisev.scoring.invoke_chat_model_with_retry",
        lambda model, messages: _TextResponse(text),
    )


def _entry(name: str, key: str, score: float = 10.0) -> dict[str, Any]:
    return {
        "key": key,
        "name": name,
        "score": score,
        "evidence": ["示例证据"],
        "deductions": [],
        "suggestions": [],
    }


# --- H4: strict key/name binding ------------------------------------------------


def test_h4_duplicate_criterion_names_rejected() -> None:
    """Two entries naming the same rubric item must not double-count it."""

    rubric = [
        _item("选题及工作量", "topic_workload"),
        _item("论文质量", "writing_quality"),
    ]
    payload = {
        "criteria": [
            _entry("选题及工作量", "topic_workload"),
            _entry("选题及工作量", "topic_workload"),
        ]
    }
    with pytest.raises(ValueError, match="duplicate rubric criterion"):
        normalize_llm_score_criteria(payload, rubric)


def test_h4_unknown_name_rejected_even_for_single_item() -> None:
    """A one-item request may not bind an arbitrary label to that item."""

    with pytest.raises(ValueError, match="unknown rubric criterion name"):
        normalize_llm_score_criteria(
            {"criteria": [_entry("任意评分项", "writing_quality")]}, [_item()]
        )


def test_h4_missing_criteria_rejected() -> None:
    """Partial coverage must fail instead of scoring the missing item as zero."""

    rubric = [
        _item("选题及工作量", "topic_workload"),
        _item("论文质量", "writing_quality"),
    ]
    with pytest.raises(ValueError, match="does not cover rubric items"):
        normalize_llm_score_criteria(
            {"criteria": [_entry("论文质量", "writing_quality")]}, rubric
        )


def test_h4_bad_binding_degrades_to_local(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Parse failure on binding degrades the whole LLM answer to local rules."""

    payload = {
        "criteria": [
            _entry("论文质量", "writing_quality"),
            _entry("论文质量", "writing_quality"),
        ]
    }
    _patch_llm(monkeypatch, json.dumps(payload, ensure_ascii=False))
    with caplog.at_level(logging.WARNING, logger="thesisev.scoring"):
        criteria = _score_items(
            [
                _item("论文质量", "writing_quality"),
                _item("选题及工作量", "topic_workload"),
            ],
            model_config=ModelConfig(),
        )
    assert [criterion.evaluation for criterion in criteria] == [
        "llm_fallback_local",
        "llm_fallback_local",
    ]
    assert "error=ValueError" in caplog.text


def test_h4_exact_key_and_name_binding_accepted() -> None:
    """A complete, identity-consistent answer still scores normally."""

    item = _item("论文质量", "writing_quality")
    criteria = normalize_llm_score_criteria(
        {"criteria": [_entry("论文质量", "writing_quality")]}, [item]
    )
    assert criteria[0].key == "writing_quality"
    assert criteria[0].score == 10.0


# --- M2: README score formula ----------------------------------------------------


def test_m2_fractional_full_score_yields_100() -> None:
    """Total 0.5 with 0.5 earned must report 100, not 50."""

    criteria = [
        ScoreCriterion(
            key="a", name="A", score=0.25, max_score=0.25, evaluation="local"
        ),
        ScoreCriterion(
            key="b", name="B", score=0.25, max_score=0.25, evaluation="local"
        ),
    ]
    report = build_score_report(
        criteria=criteria, rubric_source="x", score_source="local"
    )
    assert report.raw_total == 0.5
    assert report.score == 100


def test_m2_zero_total_still_reports_zero() -> None:
    report = build_score_report(criteria=[], rubric_source="x", score_source="local")
    assert report.score == 0


# --- M5: only programming errors propagate -------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        TypeError("bad type"),
        AttributeError("bad attribute"),
        KeyError("bad key"),
        IndexError("bad index"),
        NameError("bad name"),
    ],
)
def test_m5_programming_errors_propagate(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def boom(**kwargs: Any) -> Any:
        raise error

    monkeypatch.setattr("thesisev.scoring.score_item_with_llm", boom)
    with pytest.raises(type(error)):
        _score_items([_item()], model_config=ModelConfig())


def test_m5_provider_error_still_degrades_with_type_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(**kwargs: Any) -> Any:
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr("thesisev.scoring.score_item_with_llm", boom)
    with caplog.at_level(logging.WARNING, logger="thesisev.scoring"):
        criteria = _score_items([_item()], model_config=ModelConfig())
    assert criteria[0].evaluation == "llm_fallback_local"
    assert "error=RuntimeError" in caplog.text


# --- M6: brace-balanced JSON extraction -----------------------------------------


def test_m6_prose_braces_then_real_json() -> None:
    payload = {
        "criteria": [
            {
                "name": "论文质量",
                "score": 10,
                "evidence": ['比值 8/10，括号 } 和引号 "'],
                "deductions": [],
                "suggestions": [],
            }
        ]
    }
    text = (
        "说明 {这里不是 JSON}，请注意转义。\n"
        f"{json.dumps(payload, ensure_ascii=False)}\n以上为结果。"
    )
    response = _TextResponse(text)
    assert parse_llm_json_response(response) == payload


# --- M8: score-source documentation ----------------------------------------------


def test_m8_score_source_values_documented() -> None:
    doc = determine_score_source.__doc__ or ""
    assert '"llm"' in doc and '"local"' in doc and '"mixed"' in doc


# --- M13: merge only by stable key -----------------------------------------------


def test_m13_uploaded_name_must_not_override_default(
    caplog: pytest.LogCaptureFixture,
) -> None:
    defaults = [_item("选题及工作量", "topic_workload", max_score=10.0)]
    uploaded = [_item("topic_workload", "bogus_key", max_score=1.0)]
    with caplog.at_level(logging.WARNING, logger="thesisev.rubric_utils"):
        merged = merge_rubric_items(defaults, uploaded)
    assert merged[0].max_score == 10.0
    assert merged[0].name == "选题及工作量"
    assert "unmatched key" in caplog.text


def test_m13_matching_key_still_overlays_label() -> None:
    defaults = [_item("选题及工作量", "topic_workload", max_score=10.0)]
    uploaded = [_item("工作量", "topic_workload", max_score=7.0)]
    merged = merge_rubric_items(defaults, uploaded)
    assert merged[0].name == "工作量"
    assert merged[0].max_score == 7.0


# --- M14: negative max scores are rejected --------------------------------------


def test_m14_negative_parsed_score_rejected() -> None:
    with pytest.raises(ValueError, match="negative"):
        normalize_rubric_items(
            [
                {
                    "criterion": "选题及工作量",
                    "key": "topic_workload",
                    "score": -1,
                    "evaluation": "local",
                }
            ]
        )


def test_m14_negative_max_score_rejected_in_scoring() -> None:
    bad = _item("论文质量", "writing_quality", max_score=-3.0)
    with pytest.raises(ValueError, match="negative max_score"):
        normalize_llm_score_criteria(
            {"criteria": [_entry("论文质量", "writing_quality", score=0)]}, [bad]
        )
    with pytest.raises(ValueError, match="negative max_score"):
        validate_rubric_local_scorability([bad], rubric_filename=BUILTIN_RUBRIC)


def test_m14_negative_uploaded_score_rejected_by_report() -> None:
    with pytest.raises(ValueError, match="negative"):
        calculate_score_report(
            document=build_thesis_document(),
            topic_analysis={},
            format_issues=[],
            writing_issues=[],
            content_context={},
            keywords=[],
            technology_details=[],
            rubric={
                "items": [
                    {
                        "criterion": "选题及工作量",
                        "key": "topic_workload",
                        "score": -2,
                        "evaluation": "local",
                    }
                ],
                "source_name": "bad.json",
            },
            model_config=None,
        )


# --- M15: anonymous rules each contribute a penalty -----------------------------


def _always_violating_rule(label: str, rule_id: str = "") -> dict[str, Any]:
    return {
        "section": "版式",
        "section_weight": 1.0,
        "id": rule_id,
        "label": label,
        "points": 1.0,
        "check": {"type": "word_count_range", "min": 1_000_000},
    }


def test_m15_two_rules_without_id_both_deduct() -> None:
    summary = score_format_rules(
        document=build_thesis_document(),
        format_issues=[],
        rules=[_always_violating_rule("规则甲"), _always_violating_rule("规则乙")],
        format_requirements=None,
    )
    assert summary["deduction"] == 2.0
    assert len(summary["deductions"]) == 2


def test_m15_real_duplicate_id_deducted_once() -> None:
    summary = score_format_rules(
        document=build_thesis_document(),
        format_issues=[],
        rules=[
            _always_violating_rule("规则甲", "same-id"),
            _always_violating_rule("规则乙", "same-id"),
        ],
        format_requirements=None,
    )
    assert summary["deduction"] == 1.0


# --- M16: global compliance across every table/section --------------------------


def _table_rule() -> dict[str, Any]:
    return {
        "section": "版式",
        "section_weight": 1.0,
        "id": "table_center",
        "label": "表格居中",
        "points": 2.0,
        "check": {
            "type": "docx_expected",
            "expected": [{"path": "table.alignment", "value": "center"}],
        },
    }


def test_m16_second_non_compliant_table_fails_rule() -> None:
    document = build_thesis_document(
        format_snapshot={
            "tables": [{"alignment": "center"}, {"alignment": "left"}],
            "sections": [],
            "paragraphs": [],
        }
    )
    verdict, evidence = evaluate_docx_expected_rule(document, _table_rule())
    assert verdict is False
    assert "合规 1/2" in evidence

    summary = score_format_rules(
        document=document,
        format_issues=[],
        rules=[_table_rule()],
        format_requirements=None,
    )
    assert summary["deduction"] == 2.0


def test_m16_all_tables_compliant_passes_rule() -> None:
    document = build_thesis_document(
        format_snapshot={
            "tables": [{"alignment": "center"}, {"alignment": "center"}],
            "sections": [],
            "paragraphs": [],
        }
    )
    verdict, evidence = evaluate_docx_expected_rule(document, _table_rule())
    assert verdict is True
    assert "合规 2/2" in evidence


# --- L6/L7/L8: small parser fixes -----------------------------------------------


def test_l6_boolean_format_value_is_lowercase() -> None:
    assert stringify_format_requirement_value(True) == "true"
    assert stringify_format_requirement_value(False) == "false"


def test_l7_scientific_notation_parsed_and_partial_numbers_rejected() -> None:
    assert parse_score_value("1e3") == 1000.0
    assert parse_score_value("8.5e-1") == 0.85
    assert parse_score_value("得8.5分") == 8.5
    with pytest.raises(ValueError):
        parse_score_value("8/10")
    with pytest.raises(ValueError):
        parse_score_value("1e")


def test_l8_min_is_not_treated_as_inches() -> None:
    assert parse_length_to_points("5min") == 5.0
    assert parse_length_to_points("5in") == 360.0
    assert parse_length_to_points("1英寸") == 72.0


# --- L9: truncated prompt evidence is visible -----------------------------------


def test_l9_context_truncation_flagged_in_prompt_and_report() -> None:
    section_count = MAX_CONTEXT_SECTIONS + 2
    document = build_thesis_document()
    document.sections = [
        build_section(f"{index} 章节", "正文内容") for index in range(section_count)
    ]
    context = build_content_context(
        document=document,
        topic_analysis={"document_ratio": 0.5, "topic_keywords": []},
        keywords=[],
        technology_details=[],
    )
    assert context["context_truncated"] is True
    assert context["context_section_count"] == MAX_CONTEXT_SECTIONS

    prompt = build_score_prompt(
        content_context=context, rubric_items=[_item()], rubric_filename=BUILTIN_RUBRIC
    )
    assert "已截断" in prompt
    assert f"前 {MAX_CONTEXT_SECTIONS} 个章节" in prompt

    report = calculate_score_report(
        document=document,
        topic_analysis={},
        format_issues=[],
        writing_issues=[],
        content_context=context,
        keywords=[],
        technology_details=[],
        model_config=None,
    )
    result = report.to_dict()
    assert result["context_truncated"] is True
    assert result["context_section_count"] == MAX_CONTEXT_SECTIONS


def test_l9_short_document_not_flagged_as_truncated() -> None:
    context = build_content_context(
        document=build_thesis_document(),
        topic_analysis={},
        keywords=[],
        technology_details=[],
    )
    assert context["context_truncated"] is False
    assert "已截断" not in build_score_prompt(
        content_context=context, rubric_items=[_item()], rubric_filename=BUILTIN_RUBRIC
    )
