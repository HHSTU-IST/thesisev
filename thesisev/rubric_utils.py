"""Shared rubric parsing and scoring helpers."""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, cast

logger = logging.getLogger(__name__)

#: A numeric string is a single complete number, optionally surrounded by
#: whitespace/Chinese explanation ("8分", "得8.5分"). Reject partial matches
#: such as "1e3" -> 1 or "8/10" -> 8 instead of silently reading the first
#: digits. Scientific notation is parsed in full.
_NUMERIC_TEXT_RE = re.compile(
    r"^[\s\u4e00-\u9fff:：,，。；;]*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"[\s\u4e00-\u9fff:：,，。；;]*$"
)


@dataclass(slots=True)
class ScoreCriterion:
    """Per-criterion score with evidence and improvement hints."""

    key: str
    name: str
    score: float
    max_score: float
    standards: list[str] = field(default_factory=list)
    evaluation: str = ""
    evidence: list[str] = field(default_factory=list)
    deductions: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the criterion to a JSON-friendly dictionary."""

        return asdict(self)


@dataclass(slots=True)
class RubricItem:
    """Normalized rubric item loaded from JSON or upload metadata.

    ``key`` is the stable, code-facing identifier used for scorer dispatch
    and cross-version merging. It is decoupled from ``name`` so that rubric
    labels can change (for example 译文 vs 英文摘要) without breaking code.
    """

    name: str
    standards: list[str]
    evaluation: str
    max_score: float
    key: str = ""


FORMAT_RUBRIC_KEY = "format"

#: Display name of the built-in format-compliance rubric item. Rubrics that have
#: no ``key`` fall back to matching on this label, so it is an identity marker,
#: not just prose -- keep it in sync with the bundled config's ``criterion``.
FORMAT_RUBRIC_NAME = "格式规范"

#: Bundled scoring presets: preset name -> rubric/format filenames.  This is
#: the single source of truth for the rubric<->format relationship: service
#: resolves a preset to its files, while scoring/api derive the paired format
#: from ``FORMAT_RUBRIC_BY_SCORE_RUBRIC`` below.  Adding a preset is one entry
#: here -- no filename keys or prefix checks are duplicated elsewhere.
PRESET_CONFIGS: dict[str, dict[str, str]] = {
    "thesis_tech": {
        "rubric": "score_thesis_tech.json",
        "format": "score_thesis_tech_f.json",
    },
}

#: Default bundled rubric when a caller supplies no explicit preset.  Kept as a
#: named alias so existing ``rubric_filename`` signatures stay stable.
DEFAULT_THESIS_TECH_RUBRIC = PRESET_CONFIGS["thesis_tech"]["rubric"]

#: rubric filename -> paired format filename, derived from ``PRESET_CONFIGS``
#: so the mapping is declared once.
FORMAT_RUBRIC_BY_SCORE_RUBRIC = {
    config["rubric"]: config["format"]
    for config in PRESET_CONFIGS.values()
    if config.get("format")
}


def is_builtin_preset_rubric(rubric_filename: str) -> bool:
    """Whether ``rubric_filename`` belongs to a registered built-in preset.

    Replaces the old ``startswith("score_thesis_tech")`` special case.  A rubric
    counts as built-in -- so its local scorer fallback must stay complete and
    ``llm``-configured items are still validated -- iff it is a preset rubric.
    """

    return any(
        config["rubric"] == rubric_filename for config in PRESET_CONFIGS.values()
    )


#: Stable keys for built-in thesis rubric items. Aliases (译文/英文摘要) map to
#: the same key so scorer dispatch never depends on a single Chinese label.
KNOWN_RUBRIC_KEYS: dict[str, str] = {
    "选题及工作量": "topic_workload",
    "调查论证": "research_argument",
    "译文": "translation",
    "英文摘要": "translation",
    "实验方案、分析与技能": "experiment_analysis",
    "论文质量": "writing_quality",
    "创新": "innovation",
}


def infer_rubric_key(name: str) -> str:
    """Return a stable rubric key for a built-in item name.

    Unknown names fall back to the name itself so that custom or IoT rubrics
    (whose local scorers match by name) keep working unchanged.
    """

    return KNOWN_RUBRIC_KEYS.get(name, name)


def normalize_criterion_name(criterion: Any) -> str:
    """Normalize criterion labels to their top-level rubric name."""

    if not isinstance(criterion, str) or not criterion.strip():
        msg = "rubric criterion must be a non-empty string"
        raise ValueError(msg)
    text = cast(str, criterion).strip()
    return str(re.split(r"[：:]", text, maxsplit=1)[0]).strip()


def deduplicate_preserving_order(values: list[str]) -> list[str]:
    """Deduplicate strings while preserving first-seen order (shared helper)."""

    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def clip_text(text: str, *, limit: int = 80) -> str:
    """Collapse whitespace and clip to ``limit`` with an ellipsis (shared)."""

    compact = re.sub(r"\s+", " ", str(text or "")).strip()
    return compact if len(compact) <= limit else f"{compact[:limit].rstrip()}..."


def parse_string_list(value: Any) -> list[str]:
    """Normalize a JSON-ish value into a compact list of non-empty strings.

    ``None``/empty become ``[]``; a list is stringified element-wise and
    filtered; any other scalar is wrapped in a single-item list. Shared by the
    rubric, scoring, and format layers so string coercion stays uniform.
    """

    if value in (None, ""):
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def coerce_finite_number(value: Any, *, field: str) -> float:
    """Coerce a numeric-or-numeric-string value into a finite float.

    Accepts ``int``/``float`` directly and tolerates the numeric strings an LLM
    commonly emits (``"8"``, ``"8.5"``, ``"8分"``) when the whole string is a
    single number. Scientific notation such as ``"1e3"`` is honored in full;
    mixed expressions such as ``"8/10"`` are rejected rather than truncated to
    their first digits. Booleans, missing values, unparseable text, and
    non-finite results still raise, so callers degrade deterministically.
    """

    if isinstance(value, bool):
        msg = f"{field} must be numeric"
        raise TypeError(msg)
    if isinstance(value, int | float):
        number = float(value)
    elif isinstance(value, str):
        match = _NUMERIC_TEXT_RE.fullmatch(value.strip())
        if match is None:
            msg = f"{field} must be numeric"
            raise ValueError(msg)
        number = float(match.group(1))
    else:
        msg = f"{field} must be numeric"
        raise TypeError(msg)
    if not math.isfinite(number):
        msg = f"{field} must be finite"
        raise ValueError(msg)
    return number


def parse_score_value(value: Any) -> float:
    """Parse a numeric score value, rejecting non-finite inputs."""

    return coerce_finite_number(value, field="rubric score")


def build_criterion(
    *,
    key: str,
    rubric_item: RubricItem,
    score: float,
    evidence: list[str],
    deductions: list[str],
    suggestions: list[str],
) -> ScoreCriterion:
    """Clamp and round a criterion score."""

    clamped_score = round(max(0.0, min(rubric_item.max_score, score)), 2)
    return ScoreCriterion(
        key=key,
        name=rubric_item.name,
        score=clamped_score,
        max_score=rubric_item.max_score,
        standards=rubric_item.standards,
        evaluation="local",
        evidence=evidence,
        deductions=ensure_deduction_visibility(
            score=clamped_score, max_score=rubric_item.max_score, deductions=deductions
        ),
        suggestions=suggestions,
    )


def ensure_deduction_visibility(
    *, score: float, max_score: float, deductions: list[str]
) -> list[str]:
    """Ensure non-full scores always expose a visible deduction reason."""

    if deductions or score >= max_score:
        return deductions
    lost_points = round(max_score - score, 2)
    return [f"未达到满分，扣 {lost_points:g} 分"]


def parse_rubric_criterion(criterion: Any) -> str:
    """Parse a rubric criterion as non-empty text."""

    if not isinstance(criterion, str) or not criterion.strip():
        msg = "rubric criterion must be a non-empty string"
        raise ValueError(msg)
    return cast(str, criterion).strip()


def parse_rubric_score(score: Any) -> float:
    """Parse a rubric score as a non-negative numeric value."""

    if isinstance(score, bool):
        msg = "rubric score must be numeric"
        raise TypeError(msg)
    if isinstance(score, int | float):
        number = float(score)
        if number < 0:
            msg = f"rubric score must not be negative: {score}"
            raise ValueError(msg)
        return number
    msg = "rubric score must be numeric"
    raise TypeError(msg)


def parse_rubric_item(*, criterion: Any, value: Any) -> dict[str, Any]:
    """Parse one rubric item from flat or nested JSON shapes."""

    item: dict[str, Any] = {"criterion": parse_rubric_criterion(criterion)}
    if isinstance(value, dict):
        item["score"] = parse_rubric_score(value.get("score", value.get("分数")))
        item["standard"] = parse_string_list(
            value.get("standard", value.get("standards", value.get("标准", [])))
        )
        if value.get("key"):
            item["key"] = str(value["key"]).strip()
        if value.get("evaluation"):
            item["evaluation"] = str(value["evaluation"]).strip().lower()
        return item
    empty_standards: list[str] = []
    item["score"] = parse_rubric_score(value)
    item["standard"] = empty_standards
    return item


def normalize_rubric_payload(payload: Any) -> list[dict[str, Any]]:
    """Normalize rubric JSON into criterion-score items."""

    if isinstance(payload, dict):
        return [
            parse_rubric_item(criterion=criterion, value=value)
            for criterion, value in payload.items()
        ]

    if isinstance(payload, list):
        items: list[dict[str, Any]] = []
        for entry in payload:
            if not isinstance(entry, dict) or len(entry) != 1:
                msg = "rubric list entries must be single-key objects"
                raise ValueError(msg)
            criterion, value = next(iter(entry.items()))
            items.append(parse_rubric_item(criterion=criterion, value=value))
        return items

    msg = "rubric JSON must be an object or a list of single-key objects"
    raise ValueError(msg)


def normalize_rubric_items(
    items: list[dict[str, Any]], *, require_all: bool = True
) -> list[RubricItem]:
    """Normalize rubric item dictionaries preserving configured order."""

    normalized = []
    for item in items:
        name = normalize_criterion_name(item.get("criterion", ""))
        max_score = parse_score_value(item.get("score", 0))
        if max_score < 0:
            msg = f"rubric max_score must not be negative: name={name!r}"
            raise ValueError(msg)
        normalized.append(
            RubricItem(
                name=name,
                standards=parse_string_list(
                    item.get("standard", item.get("standards", []))
                ),
                evaluation=str(item.get("evaluation") or "llm").strip().lower(),
                max_score=max_score,
                key=str(item.get("key") or infer_rubric_key(name)).strip() or name,
            )
        )
    if require_all and not normalized:
        msg = "score rubric must contain at least one criterion"
        raise ValueError(msg)
    return normalized


def merge_rubric_items(
    default_items: list[RubricItem], uploaded_items: list[RubricItem]
) -> list[RubricItem]:
    """Overlay uploaded rubric scores onto default criteria.

    Only the stable ``key`` is an identity. Matching an upload by its display
    ``name`` as well would let an unrelated key with a default's name silently
    overwrite that default. Uploads with an unknown or missing key are ignored
    (with a warning), preserving order and preventing unknown criteria from
    leaking into the rubric.
    """

    default_keys = {item.key for item in default_items if item.key}
    overlay: dict[str, RubricItem] = {}
    for item in uploaded_items:
        if not item.key:
            logger.warning(
                "ignoring uploaded rubric item without a key: name=%r", item.name
            )
            continue
        if item.key not in default_keys:
            logger.warning(
                "ignoring uploaded rubric item with unmatched key=%r (name=%r)",
                item.key,
                item.name,
            )
            continue
        overlay[item.key] = item

    merged: list[RubricItem] = []
    for item in default_items:
        replacement = overlay.get(item.key)
        if replacement is None:
            merged.append(item)
            continue
        if replacement.name != item.name:
            logger.warning(
                "rubric overlay for key=%r renamed %r to %r",
                item.key,
                item.name,
                replacement.name,
            )
        merged.append(replacement)
    return merged


def parse_format_requirement_label(label: Any) -> str:
    """Parse a format-requirements item label."""

    if not isinstance(label, str) or not label.strip():
        msg = "format requirement label must be a non-empty string"
        raise ValueError(msg)
    return cast(str, label).strip()


def stringify_format_requirement_value(value: Any) -> str:
    """Convert a format-requirements value into compact display text."""

    if isinstance(value, str):
        text = cast(str, value).strip()
        if not text:
            msg = "format requirement value must not be empty"
            raise ValueError(msg)
        return text
    # bool is a subclass of int: check it first so true renders as "true".
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return str(value)
    if value is None:
        return "null"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def normalize_format_requirements_payload(payload: Any) -> list[dict[str, str]]:
    """Normalize format-requirements JSON into display-friendly items."""

    if isinstance(payload, dict):
        return [
            {
                "label": parse_format_requirement_label(label),
                "value": stringify_format_requirement_value(value),
            }
            for label, value in payload.items()
        ]

    if isinstance(payload, list):
        items: list[dict[str, str]] = []
        for index, entry in enumerate(payload, start=1):
            if isinstance(entry, str):
                items.append({"label": f"要求 {index}", "value": entry.strip()})
                continue
            if isinstance(entry, dict) and len(entry) == 1:
                label, value = next(iter(entry.items()))
                items.append(
                    {
                        "label": parse_format_requirement_label(label),
                        "value": stringify_format_requirement_value(value),
                    }
                )
                continue
            items.append(
                {
                    "label": f"要求 {index}",
                    "value": stringify_format_requirement_value(entry),
                }
            )
        if items:
            return items
        msg = "format requirements JSON list must not be empty"
        raise ValueError(msg)

    msg = "format requirements JSON must be an object or a list"
    raise ValueError(msg)


def normalize_structured_format_requirements(
    payload: dict[str, Any], *, source_name: str
) -> dict[str, Any]:
    """Normalize the structured format rubric into a UI-friendly summary."""

    sections = payload.get("sections", [])
    if not isinstance(sections, list):
        raise TypeError("format rubric sections must be a list")

    section_items: list[dict[str, Any]] = []
    display_items: list[dict[str, str]] = []
    for section in sections:
        if not isinstance(section, dict):
            continue
        section_label = str(section.get("name") or section.get("id") or "").strip()
        rule_count = 0
        for rule in section.get("rules", []):
            if not isinstance(rule, dict):
                continue
            rule_count += 1
            raw_check = rule.get("check", {})
            check: dict[str, Any] = raw_check if isinstance(raw_check, dict) else {}
            rule_label = str(rule.get("label") or rule.get("id") or "").strip()
            display_items.append(
                {
                    "label": f"{section_label} / {rule_label}",
                    "value": stringify_format_requirement_value(
                        check.get("expected", "")
                    ),
                }
            )
        section_items.append(
            {
                "label": section_label,
                "weight": section.get("weight", 0),
                "rule_count": rule_count,
            }
        )

    return {
        "source_name": source_name,
        "item_count": len(display_items),
        "items": display_items,
        "sections": section_items,
    }
