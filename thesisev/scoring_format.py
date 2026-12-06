"""Local format scoring rules and DOCX expectation checks."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from typing import Any, TypedDict

from thesisev.models import Issue, ThesisDocument
from thesisev.resources import load_json_resource
from thesisev.rubric_utils import (
    FORMAT_RUBRIC_KEY,
    RubricItem,
    ScoreCriterion,
    build_criterion,
    coerce_finite_number,
    deduplicate_preserving_order,
    parse_string_list,
)
from thesisev.scoring_content import count_terms
from thesisev.settings import get_float

#: The format score keeps a floor: at most this fraction of an item's max score
#: may be deducted, so a paper is never zeroed out purely on formatting.
#: Tunable via ``[scoring_format] max_format_deduction_ratio``.
MAX_FORMAT_DEDUCTION_RATIO = get_float("scoring_format", "max_format_deduction_ratio")

#: Upper bound on the penalty any single format rule contributes, so one
#: misconfigured weight cannot dominate the whole format criterion.
#: Tunable via ``[scoring_format] max_rule_penalty``.
MAX_RULE_PENALTY = get_float("scoring_format", "max_rule_penalty")


def extract_format_rules(format_spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract normalized format rules from the bundled format spec."""

    sections = format_spec.get("sections", [])
    if not isinstance(sections, list):
        raise TypeError("format rubric sections must be a list")

    rules: list[dict[str, Any]] = []
    for section in sections:
        if not isinstance(section, dict):
            continue
        section_name = str(section.get("name") or section.get("id") or "").strip()
        section_weight = parse_float_value(section.get("weight", 0))
        for rule in section.get("rules", []):
            if not isinstance(rule, dict):
                continue
            check = normalize_rule_check(rule)
            rules.append(
                {
                    "section": section_name,
                    "section_weight": section_weight,
                    "id": str(rule.get("id") or "").strip(),
                    "label": str(rule.get("label") or "").strip(),
                    "points": parse_float_value(rule.get("points", 1)),
                    "check": check,
                }
            )
    return rules


def score_format_compliance(
    *,
    document: ThesisDocument,
    format_issues: list[Issue],
    format_requirements: dict[str, Any] | None,
    rubric_item: RubricItem,
    format_filename: str,
) -> ScoreCriterion:
    """Score one local format rubric item from a bundled structured spec.

    The concrete spec file is resolved per rubric, so the same engine serves
    both the built-in preset and uploaded rubrics.
    """

    format_spec = normalize_format_spec_payload(load_json_resource(format_filename))
    rules = extract_format_rules(format_spec)
    if not rules:
        msg = f"format rubric rules are empty: {format_filename}"
        raise ValueError(msg)
    summary = score_format_rules(
        document=document,
        format_issues=format_issues,
        rules=rules,
        format_requirements=format_requirements,
    )
    format_count = (
        len(format_requirements.get("items", []))
        if format_requirements is not None
        else 0
    )
    max_deduction = rubric_item.max_score * MAX_FORMAT_DEDUCTION_RATIO
    score = max(0.0, rubric_item.max_score - min(max_deduction, summary["deduction"]))
    criterion = build_criterion(
        key=rubric_item.key or FORMAT_RUBRIC_KEY,
        rubric_item=rubric_item,
        score=score,
        evidence=[
            f"格式规范来源 {format_filename}",
            f"格式要求条目 {format_count}",
            f"格式问题 {len(format_issues)} 项",
        ]
        + summary["evidence"],
        deductions=summary["deductions"],
        suggestions=summary["suggestions"],
    )
    criterion.evaluation = "local_program"
    return criterion


#: Shared context handed to each format-signal handler.
class _FormatRuleContext(TypedDict):
    document: ThesisDocument
    rule: dict[str, Any]
    signal: dict[str, Any]
    issue_categories: Counter[str]


#: A format handler returns (matched, rule_evidence): whether the rule was
#: violated and the human-readable evidence string for the report.
FormatSignalHandler = Callable[[_FormatRuleContext], tuple[bool, str]]


def _handle_word_count_range(ctx: _FormatRuleContext) -> tuple[bool, str]:
    signal = ctx["signal"]
    document = ctx["document"]
    min_words = parse_optional_float(signal.get("min"))
    max_words = parse_optional_float(signal.get("max"))
    word_count = document.total_word_count
    evidence = f"{ctx['rule']['label']}: {word_count} 字"
    matched = (min_words is not None and word_count < min_words) or (
        max_words is not None and word_count > max_words
    )
    return matched, evidence


def _handle_section_count_min(ctx: _FormatRuleContext) -> tuple[bool, str]:
    signal = ctx["signal"]
    document = ctx["document"]
    min_sections = parse_optional_float(signal.get("min")) or 0
    section_count = len(document.sections)
    evidence = f"{ctx['rule']['label']}: {section_count} 个章节"
    return section_count < min_sections, evidence


def _handle_text_contains_any(ctx: _FormatRuleContext) -> tuple[bool, str]:
    signal = ctx["signal"]
    document = ctx["document"]
    terms = parse_string_list(signal.get("terms", []))
    matched_terms = [term for term in terms if term in document.cleaned_text]
    matched_display = "，".join(matched_terms) if matched_terms else "未命中"
    evidence = f"{ctx['rule']['label']}: {matched_display}"
    return not matched_terms, evidence


def _handle_issue_category(ctx: _FormatRuleContext) -> tuple[bool, str]:
    signal = ctx["signal"]
    categories = parse_string_list(signal.get("categories", []))
    hit_count = sum(ctx["issue_categories"].get(category, 0) for category in categories)
    evidence = f"{ctx['rule']['label']}: {hit_count} 项问题"
    return hit_count > 0, evidence


def _handle_text_term_count_min(ctx: _FormatRuleContext) -> tuple[bool, str]:
    signal = ctx["signal"]
    document = ctx["document"]
    terms = parse_string_list(signal.get("terms", []))
    min_hits = parse_optional_float(signal.get("min")) or 0
    hit_count = count_terms(document.cleaned_text, tuple(terms))
    evidence = f"{ctx['rule']['label']}: {hit_count} 次关键词命中"
    return hit_count < min_hits, evidence


def _handle_manual_review(ctx: _FormatRuleContext) -> tuple[bool, str]:
    return False, f"{ctx['rule']['label']}: 需人工核对"


def _handle_docx_expected(ctx: _FormatRuleContext) -> tuple[bool, str]:
    verdict, evidence = evaluate_docx_expected_rule(ctx["document"], ctx["rule"])
    if verdict is None:
        return False, f"{evidence}；无法自动判定，需人工核对"
    return not verdict, evidence


#: Registry mapping each ``signal_type`` to its handler. Adding a new format
#: check means defining one handler and one entry here — no growing if/elif.
FORMAT_SIGNAL_HANDLERS: dict[str, FormatSignalHandler] = {
    "word_count_range": _handle_word_count_range,
    "section_count_min": _handle_section_count_min,
    "text_contains_any": _handle_text_contains_any,
    "issue_category": _handle_issue_category,
    "text_term_count_min": _handle_text_term_count_min,
    "manual_review": _handle_manual_review,
    "docx_expected": _handle_docx_expected,
}


def score_format_rules(
    *,
    document: ThesisDocument,
    format_issues: list[Issue],
    rules: list[dict[str, Any]],
    format_requirements: dict[str, Any] | None,
) -> dict[str, Any]:
    """Score bundled format rules against document signals."""

    issue_categories = Counter(issue.category for issue in format_issues)
    evidence: list[str] = []
    deductions: list[str] = []
    suggestions: list[str] = []
    deduction = 0.0
    seen_penalty_keys: set[tuple[Any, ...]] = set()

    for index, rule in enumerate(rules):
        signal = normalize_rule_check(rule)
        signal_type = str(signal.get("type", "")).strip()
        suggestion = build_rule_suggestion(rule)

        handler = FORMAT_SIGNAL_HANDLERS.get(signal_type)
        if handler is None:
            rule_evidence = f"{rule['label']}: 未定义检查类型，需人工核对"
            matched = False
        else:
            matched, rule_evidence = handler(
                {
                    "document": document,
                    "rule": rule,
                    "signal": signal,
                    "issue_categories": issue_categories,
                }
            )

        expected_lines = format_expected_items(get_rule_expected(rule))
        expected_text = "；".join(expected_lines)
        if expected_text:
            rule_evidence = f"{rule_evidence}；期望 {expected_text}"
        evidence.append(rule_evidence)
        if matched:
            # Only a real, repeated id within the same section is a duplicate.
            # Rules without an id each score independently: an empty penalty
            # key must never collapse two distinct violations into one.
            section = str(rule.get("section", "")).strip()
            rule_id = str(rule.get("id") or "").strip()
            if rule_id:
                penalty_key: tuple[Any, ...] = ("id", section, rule_id)
            else:
                penalty_key = (
                    "anonymous",
                    section,
                    str(rule.get("label") or "").strip(),
                    index,
                )
            if penalty_key in seen_penalty_keys:
                continue
            seen_penalty_keys.add(penalty_key)
            rule_penalty = parse_float_value(rule.get("points", 1)) * parse_float_value(
                rule.get("section_weight", 1)
            )
            deduction += min(rule_penalty, MAX_RULE_PENALTY)
            deductions.append(f"{rule['label']} 不符合要求")
            if suggestion:
                suggestions.append(str(suggestion))

    if format_requirements is not None and len(format_requirements) > 0:
        evidence.append("已读取内置格式要求，可用于人工复核")

    return {
        "deduction": deduction,
        "evidence": evidence,
        "deductions": deduplicate_preserving_order(deductions),
        "suggestions": deduplicate_preserving_order(suggestions),
    }


def format_expected_value(value: Any) -> str:
    """Format a rule expectation for display."""

    if value in (None, ""):
        return ""
    if isinstance(value, dict):
        parts = [f"{key}={value[key]}" for key in value]
        return ", ".join(parts)
    if isinstance(value, list):
        if value and all(isinstance(item, dict) for item in value):
            parts = []
            for item in value:
                path = str(item.get("path", "")).strip()
                expected = item.get("value", "")
                if path:
                    parts.append(f"{path}={expected}")
            if parts:
                return "; ".join(parts)
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()


def format_expected_items(value: Any) -> list[str]:
    """Convert expected entries into display strings."""

    if value in (None, ""):
        return []
    if isinstance(value, list):
        items: list[str] = []
        for entry in value:
            if isinstance(entry, dict):
                path = str(entry.get("path", "")).strip()
                expected = entry.get("value", "")
                if path:
                    items.append(f"{path} = {expected}")
            else:
                text = str(entry).strip()
                if text:
                    items.append(text)
        return items
    if isinstance(value, dict):
        return [f"{key} = {value[key]}" for key in value]
    text = str(value).strip()
    return [text] if text else []


_PARAGRAPH_PATH_PREFIXES = ("paragraph.", "run.", "paragraph_format.")
#: Compliance ratio threshold for paragraph-level docx expectations.  Tunable
#: via ``[scoring_format] docx_paragraph_compliance_ratio``.
DOCX_PARAGRAPH_COMPLIANCE_RATIO = get_float(
    "scoring_format", "docx_paragraph_compliance_ratio"
)


def evaluate_docx_expected_rule(
    document: ThesisDocument, rule: dict[str, Any]
) -> tuple[bool | None, str]:
    """Evaluate a docx-style expected rule against the stored snapshot.

    Paragraph-level expectations (``paragraph.*`` / ``run.*`` /
    ``paragraph_format.*``) and table/page-section expectations (``table.*`` /
    ``section.*``) are judged as a compliance ratio across every applicable
    target instead of a single best-matching sample. Only document-global
    scalar properties (``document.*``) are looked up once in the snapshot.

    Returns ``(verdict, evidence)`` where ``verdict`` is ``True`` on pass,
    ``False`` on failure, and ``None`` when the rule cannot be judged from the
    stored snapshot (for example no applicable paragraphs were found).
    """

    snapshot = document.format_snapshot or {}
    check = normalize_rule_check(rule)
    expected_items = get_rule_expected(rule) or []
    if not isinstance(expected_items, list):
        return False, f"{rule['label']}: 期望项格式无效"

    expected = [item for item in expected_items if isinstance(item, dict)]
    if not expected:
        return None, f"{rule['label']}: 无可判定的期望项，需人工核对"
    if any(_is_paragraph_expected_path(item) for item in expected):
        return evaluate_docx_paragraph_rule(snapshot, rule, expected, check)
    if any(
        str(item.get("path", "")).strip().startswith(("table.", "section."))
        for item in expected
    ):
        return evaluate_docx_multi_target_rule(snapshot, rule, expected)
    return evaluate_docx_single_target_rule(snapshot, rule, expected)


def _is_paragraph_expected_path(item: dict[str, Any]) -> bool:
    """Whether an expected path targets paragraph-level formatting."""

    path = str(item.get("path", "")).strip()
    return path.startswith(_PARAGRAPH_PATH_PREFIXES)


def evaluate_docx_single_target_rule(
    snapshot: dict[str, Any], rule: dict[str, Any], expected: list[dict[str, Any]]
) -> tuple[bool | None, str]:
    """Evaluate table/section/document-global expectations (first-hit rule)."""

    label = str(rule.get("label") or rule.get("id") or "").strip()
    paths = {str(item.get("path", "")).strip() for item in expected}
    tables: list[Any] = (
        snapshot.get("tables", []) if isinstance(snapshot.get("tables"), list) else []
    )
    sections: list[Any] = (
        snapshot.get("sections", [])
        if isinstance(snapshot.get("sections"), list)
        else []
    )
    if any(path.startswith("table.") for path in paths) and not tables:
        return None, f"{label}: 文档中未找到表格，需人工核对"
    if any(path.startswith("section.") for path in paths) and not sections:
        return None, f"{label}: 文档中未找到页面节，需人工核对"

    results: list[str] = []
    all_matched = True
    for item in expected:
        path = str(item.get("path", "")).strip()
        if not path:
            all_matched = False
            continue
        expected_value = item.get("value")
        actual = lookup_docx_snapshot_value(snapshot, path)
        matched = compare_docx_expected_value(path, actual, expected_value)
        results.append(
            f"{path}: 期望 {format_docx_expected_scalar(expected_value)}，"
            f"实际 {format_docx_expected_scalar(actual)}"
        )
        if not matched:
            all_matched = False
    return all_matched, f"{label}: {'；'.join(results)}"


def evaluate_docx_multi_target_rule(
    snapshot: dict[str, Any], rule: dict[str, Any], expected: list[dict[str, Any]]
) -> tuple[bool | None, str]:
    """Judge table/section expectations across every matching snapshot item.

    A single well-formatted table must not hide a violating second table. The
    same global compliance ratio used for paragraph rules applies here, so a
    rule passes only when sufficiently many targets are compliant.
    """

    label = str(rule.get("label") or rule.get("id") or "").strip()
    notes: list[str] = []
    passed = True
    for root, snapshot_key, display in (
        ("table", "tables", "表格"),
        ("section", "sections", "页面节"),
    ):
        items = [
            item
            for item in expected
            if str(item.get("path", "")).strip().startswith(f"{root}.")
        ]
        if not items:
            continue
        targets = snapshot.get(snapshot_key, [])
        candidates = (
            [item for item in targets if isinstance(item, dict)]
            if isinstance(targets, list)
            else []
        )
        if not candidates:
            return None, f"{label}: 文档中未找到{display}，需人工核对"

        compliant = 0
        failures: list[str] = []
        for target in candidates:
            target_failures: list[str] = []
            for item in items:
                path = str(item.get("path", "")).strip()
                remainder = path.partition(".")[2]
                actual = (
                    resolve_section_value(target, remainder)
                    if root == "section"
                    else target.get(remainder)
                )
                expected_value = item.get("value")
                if not compare_docx_expected_value(path, actual, expected_value):
                    target_failures.append(
                        f"{path}: 期望 {format_docx_expected_scalar(expected_value)}，"
                        f"实际 {format_docx_expected_scalar(actual)}"
                    )
            if not target_failures:
                compliant += 1
            elif len(failures) < 3:
                failures.append(
                    f"{display} #{len(failures) + 1}: {'；'.join(target_failures)}"
                )

        ratio = compliant / max(len(candidates), 1)
        target_passed = ratio >= DOCX_PARAGRAPH_COMPLIANCE_RATIO
        passed = passed and target_passed
        note = f"{display}合规 {compliant}/{len(candidates)}（{ratio * 100:.1f}%）"
        if not target_passed:
            note += (
                f"，期望至少 {DOCX_PARAGRAPH_COMPLIANCE_RATIO * 100:g}% 合规"
                f"；反例：{'；'.join(failures)}"
            )
        notes.append(note)

    global_items = [
        item
        for item in expected
        if not str(item.get("path", "")).strip().startswith(("table.", "section."))
    ]
    if global_items:
        global_verdict, global_evidence = evaluate_docx_single_target_rule(
            snapshot, rule, global_items
        )
        if global_verdict is not True:
            passed = False
        notes.append(global_evidence)
    return passed, f"{label}: {'；'.join(notes)}"


def evaluate_docx_paragraph_rule(
    snapshot: dict[str, Any],
    rule: dict[str, Any],
    expected: list[dict[str, Any]],
    check: dict[str, Any],
) -> tuple[bool | None, str]:
    """Evaluate paragraph expectations across all applicable paragraphs."""

    label = str(rule.get("label") or rule.get("id") or "").strip()
    paragraphs = (
        snapshot.get("paragraphs", [])
        if isinstance(snapshot.get("paragraphs"), list)
        else []
    )
    scope = check.get("scope", {})
    scope_styles = parse_string_list(
        scope.get("styles", []) if isinstance(scope, dict) else []
    )
    style_expected = next(
        (
            str(item.get("value", "")).strip()
            for item in expected
            if str(item.get("path", "")).strip() == "paragraph.style"
            and item.get("value")
        ),
        None,
    )
    has_run_expectations = any(
        str(item.get("path", "")).strip().startswith("run.") for item in expected
    )

    candidates = collect_docx_rule_paragraphs(
        paragraphs,
        scope_styles=scope_styles,
        style_expected=style_expected,
        has_run_expectations=has_run_expectations,
    )
    if not candidates:
        return None, f"{label}: 未找到可判定的目标段落"

    total = len(candidates)
    compliant = 0
    failures: list[str] = []
    for paragraph in candidates:
        paragraph_failures: list[str] = []
        for item in expected:
            path = str(item.get("path", "")).strip()
            if not path or path == "paragraph.style":
                continue
            expected_value = item.get("value")
            actual = lookup_docx_paragraph_value(paragraph, path)
            if not compare_docx_expected_value(path, actual, expected_value):
                paragraph_failures.append(
                    f"{path}: 期望 {format_docx_expected_scalar(expected_value)}，"
                    f"实际 {format_docx_expected_scalar(actual)}"
                )
        if not paragraph_failures:
            compliant += 1
            continue
        if len(failures) < 3:
            excerpt = re.sub(r"\s+", " ", str(paragraph.get("text", ""))).strip()
            prefix = f"“{excerpt[:60]}...”" if excerpt else "（空段落）"
            failures.append(f"{prefix}: {'；'.join(paragraph_failures)}")

    ratio = compliant / max(total, 1)
    passed = ratio >= DOCX_PARAGRAPH_COMPLIANCE_RATIO
    if passed:
        summary = (
            f"共 {total} 段适用段落全部合规"
            if compliant == total
            else f"合规 {compliant}/{total} 段（{ratio * 100:.1f}%）"
        )
        return True, f"{label}: {summary}"
    return (
        False,
        (
            f"{label}: 合规 {compliant}/{total} 段（{ratio * 100:.1f}%），"
            f"期望至少 {DOCX_PARAGRAPH_COMPLIANCE_RATIO * 100:g}% 合规；"
            f"反例：{'；'.join(failures)}"
        ),
    )


def collect_docx_rule_paragraphs(
    paragraphs: list[Any],
    *,
    scope_styles: list[str],
    style_expected: str | None,
    has_run_expectations: bool,
) -> list[dict[str, Any]]:
    """Collect the paragraphs a docx rule applies to.

    When the rule names styles (via ``scope.styles`` or ``paragraph.style``),
    only paragraphs of those styles are considered; an unset style is treated
    as the implicit Normal body default when Normal is requested. Without
    style hints, body paragraphs after the first level-one heading are used,
    excluding explicit heading styles. Empty paragraphs and (for run rules)
    run-less paragraphs are skipped because they carry no format signal.

    ``paragraphs`` is read straight out of the untyped format snapshot, so
    entries that are not mappings are dropped here rather than downstream.
    """

    candidates = select_body_paragraphs(
        [paragraph for paragraph in paragraphs if isinstance(paragraph, dict)]
    )
    wanted = [*scope_styles]
    if (
        style_expected is not None
        and style_expected != ""
        and style_expected not in wanted
    ):
        wanted.append(style_expected)
    if wanted:
        wanted_tokens = {normalize_docx_expected_token(style) for style in wanted}

        def included(paragraph: dict[str, Any]) -> bool:
            style = paragraph.get("style")
            if style is None:
                return "normal" in wanted_tokens
            return normalize_docx_expected_token(style) in wanted_tokens

        candidates = [paragraph for paragraph in candidates if included(paragraph)]
    else:
        candidates = [
            paragraph
            for paragraph in candidates
            if not str(paragraph.get("style") or "")
            .strip()
            .lower()
            .startswith("heading")
        ]

    candidates = [
        paragraph
        for paragraph in candidates
        if str(paragraph.get("text") or "").strip()
    ]
    if has_run_expectations:
        candidates = [
            paragraph
            for paragraph in candidates
            if paragraph.get("run") or paragraph.get("runs")
        ]
    return candidates


def lookup_docx_paragraph_value(paragraph: dict[str, Any], path: str) -> Any:
    """Resolve a dotted paragraph/run path against one paragraph snapshot."""

    if not path:
        return None
    root, _, remainder = path.partition(".")
    if root == "run":
        return resolve_paragraph_run_value(paragraph, remainder)
    return resolve_paragraph_format_value(paragraph, remainder)


def build_rule_suggestion(rule: dict[str, Any]) -> str:
    """Build a short rule-based suggestion without hint text."""

    label = str(rule.get("label", "")).strip() or str(rule.get("id", "")).strip()
    expected = format_expected_value(get_rule_expected(rule))
    if expected:
        return f"请核对{label}：{expected}"
    return f"请核对{label}"


def select_body_paragraphs(
    paragraphs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Prefer body paragraphs after the first level-one heading."""

    for index, paragraph in enumerate(paragraphs):
        if normalize_docx_expected_token(
            paragraph.get("style")
        ) == normalize_docx_expected_token("Heading 1"):
            return paragraphs[index:]
    return paragraphs


def resolve_paragraph_format_value(paragraph: dict[str, Any], remainder: str) -> Any:
    """Resolve a paragraph-format property from one paragraph snapshot."""

    if not remainder:
        return paragraph
    if remainder == "style":
        return paragraph.get("style")
    if remainder == "alignment":
        return paragraph.get("alignment")
    if remainder == "line_spacing":
        return paragraph.get("line_spacing")
    if remainder == "paragraph_format.line_spacing":
        return paragraph.get("line_spacing")
    if remainder == "space_before":
        return default_zero_length(paragraph.get("space_before_pt"))
    if remainder == "paragraph_format.space_before":
        return default_zero_length(paragraph.get("space_before_pt"))
    if remainder == "space_after":
        return default_zero_length(paragraph.get("space_after_pt"))
    if remainder == "paragraph_format.space_after":
        return default_zero_length(paragraph.get("space_after_pt"))
    if remainder == "first_line_indent":
        return paragraph.get("first_line_indent_pt")
    if remainder == "paragraph_format.first_line_indent":
        return paragraph.get("first_line_indent_pt")
    return paragraph.get(remainder)


def resolve_paragraph_run_value(paragraph: dict[str, Any], remainder: str) -> Any:
    """Resolve a run property from one paragraph's primary run."""

    run = paragraph.get("run", {})
    if not isinstance(run, dict):
        return None
    if remainder == "font.name":
        return run.get("font_name")
    if remainder == "font.size":
        return run.get("font_size_pt")
    if remainder == "font.bold":
        return run.get("bold")
    return run.get(remainder)


def _first_snapshot_item(snapshot: dict[str, Any], key: str) -> Any:
    """Return the first mapping entry of a snapshot list, or ``None``."""

    items = snapshot.get(key, [])
    if not isinstance(items, list) or not items or not isinstance(items[0], dict):
        return None
    return items[0]


def resolve_from_first_paragraph(snapshot: dict[str, Any], remainder: str) -> Any:
    """Resolve a paragraph property from the first stored paragraph."""

    paragraph = _first_snapshot_item(snapshot, "paragraphs")
    return (
        None
        if paragraph is None
        else resolve_paragraph_format_value(paragraph, remainder)
    )


def default_zero_length(value: Any) -> Any:
    """Represent an unset DOCX spacing length as its effective zero value."""

    return 0.0 if value is None else value


def resolve_from_first_run(snapshot: dict[str, Any], remainder: str) -> Any:
    """Resolve a run property from the first stored run."""

    paragraph = _first_snapshot_item(snapshot, "paragraphs")
    return (
        None if paragraph is None else resolve_paragraph_run_value(paragraph, remainder)
    )


def lookup_docx_snapshot_value(snapshot: dict[str, Any], path: str) -> Any:
    """Resolve a dotted path against the stored docx snapshot."""

    if not path:
        return None
    root, _, remainder = path.partition(".")
    if root == "document":
        if remainder == "word_count":
            return snapshot.get("word_count")
        if remainder == "section_count":
            return snapshot.get("section_count")
        return snapshot.get(remainder)
    if root == "paragraph":
        return resolve_from_first_paragraph(snapshot, remainder)
    if root == "paragraph_format":
        return resolve_from_first_paragraph(snapshot, remainder)
    if root == "run":
        return resolve_from_first_run(snapshot, remainder)
    if root == "table":
        return resolve_from_first_table(snapshot, remainder)
    if root == "section":
        return resolve_from_first_section(snapshot, remainder)
    return None


def resolve_from_first_table(snapshot: dict[str, Any], remainder: str) -> Any:
    """Resolve a table property from the first table snapshot."""

    table = _first_snapshot_item(snapshot, "tables")
    return None if table is None else table.get(remainder)


_SECTION_PROPERTY_NAMES = {
    "top_margin": "top_margin_pt",
    "bottom_margin": "bottom_margin_pt",
    "left_margin": "left_margin_pt",
    "right_margin": "right_margin_pt",
}


def resolve_section_value(section: dict[str, Any], remainder: str) -> Any:
    """Resolve a page-section property from one section snapshot."""

    return section.get(_SECTION_PROPERTY_NAMES.get(remainder, remainder))


def resolve_from_first_section(snapshot: dict[str, Any], remainder: str) -> Any:
    """Resolve a section property from the first section snapshot."""

    section = _first_snapshot_item(snapshot, "sections")
    return None if section is None else resolve_section_value(section, remainder)


def compare_docx_expected_value(path: str, actual: Any, expected: Any) -> bool:
    """Compare actual and expected values for docx-style paths."""

    if actual is None:
        if path.endswith(("space_before", "space_after")):
            return compare_length_value(0, expected)
        return False
    if path.endswith("font.size"):
        return compare_numeric_value(actual, expected, tolerance=0.25)
    if path.endswith("line_spacing"):
        return compare_numeric_value(actual, expected, tolerance=0.1)
    if path.endswith(("space_before", "space_after")):
        return compare_length_value(actual, expected)
    if path.endswith("first_line_indent"):
        return compare_length_value(actual, expected)
    if path.endswith("alignment"):
        return normalize_docx_expected_token(actual) == normalize_docx_expected_token(
            expected
        )
    if path.endswith("font.name"):
        return normalize_docx_font_name(actual) == normalize_docx_font_name(expected)
    if path.endswith("style"):
        return normalize_docx_expected_token(actual) == normalize_docx_expected_token(
            expected
        )
    if isinstance(expected, bool):
        return bool(actual) is expected
    if isinstance(expected, int | float) and not isinstance(expected, bool):
        return compare_numeric_value(actual, expected, tolerance=0.25)
    return str(actual).strip() == str(expected).strip()


def _compare_parsed(
    actual: Any,
    expected: Any,
    parser: Callable[[Any], float | None],
    tolerance: float,
) -> bool:
    """Compare two values through a parser with an absolute tolerance."""

    actual_value, expected_value = parser(actual), parser(expected)
    if actual_value is None or expected_value is None:
        return False
    return abs(actual_value - expected_value) <= tolerance


def compare_numeric_value(actual: Any, expected: Any, *, tolerance: float) -> bool:
    """Compare numeric values with tolerance."""

    return _compare_parsed(actual, expected, parse_flexible_numeric_value, tolerance)


def compare_length_value(actual: Any, expected: Any) -> bool:
    """Compare typographic lengths after normalization."""

    return _compare_parsed(actual, expected, parse_length_to_points, 0.5)


def parse_flexible_numeric_value(value: Any) -> float | None:
    """Parse numeric-like values from strings or numbers."""

    if value in (None, ""):
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, int | float):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def parse_length_to_points(value: Any) -> float | None:
    """Parse common document length expressions into points."""

    if value in (None, ""):
        return None
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip().lower()
    if not text:
        return None
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return None
    magnitude = float(match.group(0))
    # Match units as whole tokens: a bare substring test treats "5min" as
    # five inches (360pt), inflating the expected length by an order of size.
    if re.search(r"(?<![A-Za-z])(?:cm|centimeters?|centimetres?)(?![A-Za-z])", text):
        return round(magnitude * 28.3465, 2)
    if re.search(r"(?<![A-Za-z])(?:pt|points?)(?![A-Za-z])", text):
        return round(magnitude, 2)
    inch_token = re.search(r"(?<![A-Za-z])(?:inches|inch|in)(?![A-Za-z])", text)
    if inch_token is not None or "英寸" in text:
        return round(magnitude * 72, 2)
    return round(magnitude, 2)


def normalize_docx_expected_token(value: Any) -> str:
    """Normalize docx enum-like expected values."""

    text = str(value).strip().lower()
    text = text.replace("wd_align_paragraph.", "")
    text = text.replace("wd_table_alignment.", "")
    return text.replace("_", "")


def normalize_docx_font_name(value: Any) -> str:
    """Normalize common Chinese and English font aliases."""

    token = str(value).strip().lower().replace(" ", "")
    aliases = {
        "simhei": "黑体",
        "黑体": "黑体",
        "simsun": "宋体",
        "宋体": "宋体",
        "songti": "宋体",
        "songtisc": "宋体",
        "songtiscregular": "宋体",
    }
    return aliases.get(token, token)


def format_docx_expected_scalar(value: Any) -> str:
    """Format a scalar value for docx evidence output."""

    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def parse_optional_float(value: Any) -> float | None:
    """Parse an optional numeric value."""

    if value in (None, ""):
        return None
    return parse_float_value(value)


def normalize_rule_check(rule: dict[str, Any]) -> dict[str, Any]:
    """Normalize a rule's check payload into a dict."""

    check = rule.get("check", rule.get("signal", {}))
    if not isinstance(check, dict):
        return {}
    return check


def get_rule_expected(rule: dict[str, Any]) -> Any:
    """Fetch expected values from the rule check payload."""

    check = normalize_rule_check(rule)
    return check.get("expected")


def parse_float_value(value: Any) -> float:
    """Parse a numeric value with validation."""

    return coerce_finite_number(value, field="numeric format rubric value")


def normalize_format_spec_payload(payload: Any) -> dict[str, Any]:
    """Normalize format spec payloads into the internal structured shape."""

    if isinstance(payload, list):
        return {"sections": payload}
    if isinstance(payload, dict) and "sections" in payload:
        return payload
    msg = "format rubric JSON must be a list or an object with sections"
    raise ValueError(msg)
