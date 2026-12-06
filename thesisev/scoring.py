"""Rule-based scoring for thesis evaluation rubrics."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage

from thesisev.llm import (
    ModelConfig,
    create_chat_model,
    extract_response_text,
    invoke_chat_model_with_retry,
)
from thesisev.models import Issue, TechnologyStackItem, ThesisDocument
from thesisev.resources import load_json_resource
from thesisev.rubric_utils import (
    DEFAULT_THESIS_TECH_RUBRIC,
    FORMAT_RUBRIC_BY_SCORE_RUBRIC,
    FORMAT_RUBRIC_KEY,
    FORMAT_RUBRIC_NAME,
    RubricItem,
    ScoreCriterion,
    build_criterion,
    is_builtin_preset_rubric,
    merge_rubric_items,
    normalize_rubric_items,
    normalize_rubric_payload,
    parse_score_value,
    parse_string_list,
)
from thesisev.scoring_content import (
    score_experiment_analysis,
    score_innovation,
    score_research_argument,
    score_topic_workload,
    score_translation,
    score_writing_quality,
)
from thesisev.scoring_format import (
    extract_format_rules,
    format_expected_value,
    get_rule_expected,
    normalize_format_spec_payload,
    parse_float_value,
    score_format_compliance,
)
from thesisev.settings import get_int

logger = logging.getLogger(__name__)

#: Prompt-evidence budgets: how much document text may reach the LLM scoring
#: prompt, kept bounded so scoring stays within context limits.  Tunable from
#: the ``[scoring]`` table in ``config/settings.toml``.
MAX_CONTEXT_SECTIONS = get_int("scoring", "max_context_sections")
SECTION_EXCERPT_LIMIT = get_int("scoring", "section_excerpt_limit")
ABSTRACT_EXCERPT_LIMIT = get_int("scoring", "abstract_excerpt_limit")


#: Bundle of everything a local content scorer may need. Keeping one context
#: object lets the registry store uniform callables despite the underlying
#: ``scoring_content`` functions having different argument lists.
class _LocalScoringContext(TypedDict):
    document: ThesisDocument
    topic_analysis: dict[str, Any]
    format_issues: list[Issue]
    writing_issues: list[Issue]
    keywords: list[str]
    technology_details: list[TechnologyStackItem]
    format_requirements: dict[str, Any] | None
    rubric_item: RubricItem
    rubric_filename: str


#: A local scorer: consumes the shared context, returns one criterion.
LocalScorer = Callable[[_LocalScoringContext], ScoreCriterion]

#: Registry mapping each stable rubric key to its local scorer. Adding a new
#: content rule is now: implement the scorer in ``scoring_content`` and add one
#: entry here (plus its rubric config) — no frozenset edit and no if/elif chain.
LOCAL_SCORERS: dict[str, LocalScorer] = {
    "topic_workload": lambda ctx: score_topic_workload(
        ctx["document"],
        ctx["topic_analysis"],
        ctx["technology_details"],
        ctx["rubric_item"],
    ),
    "research_argument": lambda ctx: score_research_argument(
        ctx["document"],
        ctx["keywords"],
        ctx["rubric_item"],
    ),
    "translation": lambda ctx: score_translation(ctx["document"], ctx["rubric_item"]),
    "experiment_analysis": lambda ctx: score_experiment_analysis(
        ctx["document"],
        ctx["technology_details"],
        ctx["rubric_item"],
    ),
    "writing_quality": lambda ctx: score_writing_quality(
        ctx["document"],
        ctx["writing_issues"],
        ctx["rubric_item"],
    ),
    "innovation": lambda ctx: score_innovation(
        ctx["document"],
        ctx["technology_details"],
        ctx["rubric_item"],
    ),
}

#: Stable keys implemented by the local content scorers, derived from the
#: registry so this set and :data:`LOCAL_SCORERS` can never diverge.
THESIS_LOCAL_SCORER_KEYS = frozenset(LOCAL_SCORERS)

#: Stand-in text the scoring prompt puts in the JSON skeleton.  The skeleton is
#: pre-filled with the real criterion identity, so a model that answers by
#: echoing it verbatim would otherwise be recorded as a genuine score; the
#: placeholder is rejected instead so the item falls back to the local rules.
PROMPT_PLACEHOLDER = "..."

#: Exceptions that indicate a bug in our own scoring code rather than a bad
#: provider response or malformed LLM output. These must surface instead of
#: being silently converted into a local fallback.
_PROGRAMMING_ERRORS = (TypeError, AttributeError, KeyError, IndexError, NameError)


class ScoreReport:
    """Normalized score report derived from rubric criteria."""

    def __init__(
        self,
        *,
        score: int,
        raw_score: float,
        raw_total: float,
        criteria: list[ScoreCriterion],
        rubric_source: str,
        score_source: str,
        context_truncated: bool = False,
        context_section_count: int | None = None,
    ) -> None:
        self.score = score
        self.raw_score = raw_score
        self.raw_total = raw_total
        self.criteria = criteria
        self.rubric_source = rubric_source
        self.score_source = score_source
        self.context_truncated = context_truncated
        self.context_section_count = context_section_count

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to a JSON-friendly dictionary."""

        return {
            "score": self.score,
            "raw_score": self.raw_score,
            "raw_total": self.raw_total,
            "rubric_source": self.rubric_source,
            "score_source": self.score_source,
            "context_truncated": self.context_truncated,
            "context_section_count": self.context_section_count,
            "criteria": [criterion.to_dict() for criterion in self.criteria],
        }


def calculate_score_report(
    *,
    document: ThesisDocument,
    topic_analysis: dict[str, Any],
    format_issues: list[Issue],
    writing_issues: list[Issue],
    content_context: dict[str, Any],
    keywords: list[str],
    technology_details: list[TechnologyStackItem],
    format_requirements: dict[str, Any] | None = None,
    rubric: dict[str, Any] | None = None,
    rubric_filename: str = DEFAULT_THESIS_TECH_RUBRIC,
    model_config: ModelConfig | None = None,
) -> ScoreReport:
    """Calculate a rubric-based percentage score from rubric config."""

    rubric_items, rubric_source = resolve_rubric_items(
        rubric=rubric, rubric_filename=rubric_filename
    )
    criteria = score_rubric_items(
        document=document,
        topic_analysis=topic_analysis,
        format_issues=format_issues,
        writing_issues=writing_issues,
        content_context=content_context,
        keywords=keywords,
        technology_details=technology_details,
        format_requirements=format_requirements,
        rubric_items=rubric_items,
        rubric_source=rubric_source,
        rubric_filename=rubric_filename,
        model_config=model_config,
    )
    return build_score_report(
        criteria=criteria,
        rubric_source=rubric_source,
        score_source=determine_score_source(criteria),
        context_truncated=bool(content_context.get("context_truncated", False)),
        context_section_count=content_context.get("context_section_count"),
    )


def score_rubric_items(
    *,
    document: ThesisDocument,
    topic_analysis: dict[str, Any],
    format_issues: list[Issue],
    writing_issues: list[Issue],
    content_context: dict[str, Any],
    keywords: list[str],
    technology_details: list[TechnologyStackItem],
    format_requirements: dict[str, Any] | None,
    rubric_items: list[RubricItem],
    rubric_source: str,
    rubric_filename: str,
    model_config: ModelConfig | None,
) -> list[ScoreCriterion]:
    """Score each rubric item according to its configured evaluation method."""

    validate_rubric_local_scorability(rubric_items, rubric_filename=rubric_filename)
    local_kwargs: dict[str, Any] = {
        "document": document,
        "topic_analysis": topic_analysis,
        "format_issues": format_issues,
        "writing_issues": writing_issues,
        "keywords": keywords,
        "technology_details": technology_details,
        "format_requirements": format_requirements,
    }
    criteria: list[ScoreCriterion] = []
    shared_model: Any = None
    for item in rubric_items:
        method = item.evaluation.strip().lower()
        if method == "llm" and model_config is not None and model_config.is_available():
            try:
                if shared_model is None:
                    shared_model = create_chat_model(model_config)
                criteria.append(
                    score_item_with_llm(
                        content_context=content_context,
                        rubric_item=item,
                        rubric_filename=rubric_filename,
                        model_config=model_config,
                        model=shared_model,
                    )
                )
            except _PROGRAMMING_ERRORS:
                # A bug in our own code must not masquerade as a provider issue.
                logger.exception(
                    "llm scoring programming error for %s (rubric=%s)",
                    item.name,
                    rubric_filename,
                )
                raise
            except Exception as exc:  # noqa: BLE001 - provider errors are heterogeneous
                logger.warning(
                    "llm scoring failed for %s (rubric=%s, error=%s); "
                    "falling back to local: %s",
                    item.name,
                    rubric_filename,
                    type(exc).__name__,
                    exc,
                )
                criteria.append(
                    mark_llm_fallback_if_needed(
                        score_item_locally(
                            rubric_item=item,
                            rubric_filename=rubric_filename,
                            **local_kwargs,
                        ),
                        requested_method="llm",
                    )
                )
            continue
        criteria.append(
            mark_llm_fallback_if_needed(
                score_item_locally(
                    rubric_item=item, rubric_filename=rubric_filename, **local_kwargs
                ),
                requested_method=method,
            )
        )
    return criteria


def validate_rubric_local_scorability(
    rubric_items: list[RubricItem], *, rubric_filename: str
) -> None:
    """Raise early when a rubric item has no local scorer behind it.

    LLM-configured items may be answered by any model, so they are exempt
    unless the item belongs to a built-in thesis rubric whose local fallback
    must stay complete. Local items (or thesis items, which can silently fall
    back to local when no API key is configured) must resolve to an
    implemented scorer, otherwise an unknown criterion would previously have
    been reported as a silent zero score.
    """

    thesis_tech = is_builtin_preset_rubric(rubric_filename)
    supported = THESIS_LOCAL_SCORER_KEYS | {FORMAT_RUBRIC_KEY}
    for item in rubric_items:
        if item.max_score < 0:
            msg = (
                f"rubric item has negative max_score: name={item.name!r} "
                f"max_score={item.max_score}"
            )
            raise ValueError(msg)
        if item.evaluation == "llm" and not thesis_tech:
            continue
        if (item.key or item.name) in supported or item.name in supported:
            continue
        msg = (
            "rubric item has no local scorer: "
            f"name={item.name!r} key={item.key!r} "
            f"(rubric={rubric_filename})"
        )
        raise ValueError(msg)


def mark_llm_fallback_if_needed(
    criterion: ScoreCriterion, *, requested_method: str
) -> ScoreCriterion:
    """Preserve method transparency when an LLM-configured item falls back locally."""

    if requested_method == "llm" and criterion.evaluation == "local":
        criterion.evaluation = "llm_fallback_local"
    return criterion


def score_item_with_llm(
    *,
    content_context: dict[str, Any],
    rubric_item: RubricItem,
    rubric_filename: str,
    model_config: ModelConfig,
    model: Any = None,
) -> ScoreCriterion:
    """Score a single rubric item with the LLM.

    ``model`` lets the caller pass a chat client that is reused across several
    rubric items (one HTTP connection pool per evaluation); when it is omitted a
    client is built from ``model_config``.
    """

    prompt = build_score_prompt(
        content_context=content_context,
        rubric_items=[rubric_item],
        rubric_filename=rubric_filename,
    )
    chat_model = model if model is not None else create_chat_model(model_config)
    response = invoke_chat_model_with_retry(
        chat_model,
        [
            SystemMessage(
                content=(
                    "你是一名严谨的中文论文评分老师。"
                    "你只负责单个评分项打分，不负责格式检测。"
                    "请仅根据提供的内容证据和评分标准，给出该项分数。"
                    "必须只输出纯 JSON，不要 Markdown，不要解释。"
                )
            ),
            HumanMessage(content=prompt),
        ],
    )
    try:
        payload = parse_llm_json_response(response)
        criteria = normalize_llm_score_criteria(payload, [rubric_item])
    except (TypeError, KeyError, AttributeError) as exc:
        # Malformed provider output is a parse failure. Normalize it so the
        # caller can degrade this one item instead of mistaking it for a bug.
        raise ValueError(f"invalid llm score payload: {exc}") from exc
    return criteria[0]


def score_item_locally(
    *,
    document: ThesisDocument,
    topic_analysis: dict[str, Any],
    format_issues: list[Issue],
    writing_issues: list[Issue],
    keywords: list[str],
    technology_details: list[TechnologyStackItem],
    format_requirements: dict[str, Any] | None,
    rubric_item: RubricItem,
    rubric_filename: str,
) -> ScoreCriterion:
    """Score a single rubric item using local heuristics.

    Dispatch is driven by the stable rubric key (see ``RubricItem.key``) so it
    never depends on a Chinese label that may drift between rubric versions.
    """

    key = rubric_item.key or rubric_item.name
    ctx: _LocalScoringContext = {
        "document": document,
        "topic_analysis": topic_analysis,
        "format_issues": format_issues,
        "writing_issues": writing_issues,
        "keywords": keywords,
        "technology_details": technology_details,
        "format_requirements": format_requirements,
        "rubric_item": rubric_item,
        "rubric_filename": rubric_filename,
    }
    scorer = LOCAL_SCORERS.get(key)
    if scorer is not None:
        return scorer(ctx)
    if key == FORMAT_RUBRIC_KEY or rubric_item.name == FORMAT_RUBRIC_NAME:
        format_filename = FORMAT_RUBRIC_BY_SCORE_RUBRIC.get(rubric_filename)
        if format_filename is None:
            return build_criterion(
                key=FORMAT_RUBRIC_KEY,
                rubric_item=rubric_item,
                score=0,
                evidence=["该评分预设未配置内置格式规范文件"],
                deductions=["缺少格式规范文件映射"],
                suggestions=["为该预设补充格式规范文件"],
            )
        try:
            return score_format_compliance(
                document=document,
                format_issues=format_issues,
                format_requirements=format_requirements,
                rubric_item=rubric_item,
                format_filename=format_filename,
            )
        except Exception as exc:  # noqa: BLE001 - malformed spec degrades one item
            logger.warning(
                "format scoring failed (file=%s rubric=%s); degrading format item: %s",
                format_filename,
                rubric_filename,
                exc,
            )
            return build_criterion(
                key=FORMAT_RUBRIC_KEY,
                rubric_item=rubric_item,
                score=0,
                evidence=["格式规范自动评分失败，需人工核对"],
                deductions=["格式规范无法自动判定"],
                suggestions=["检查格式规范 JSON 配置或进行人工复核"],
            )
    return build_criterion(
        key=key,
        rubric_item=rubric_item,
        score=0,
        evidence=["未实现本地评分逻辑"],
        deductions=["缺少本地评分映射"],
        suggestions=["补充该评分项的本地规则"],
    )


def build_score_report(
    *,
    criteria: list[ScoreCriterion],
    rubric_source: str,
    score_source: str,
    context_truncated: bool = False,
    context_section_count: int | None = None,
) -> ScoreReport:
    """Build a normalized score report from criterion scores."""

    raw_score = round(sum(item.score for item in criteria), 2)
    raw_total = round(sum(item.max_score for item in criteria), 2)
    # The README formula divides by the actual full score; only a zero total
    # (no scoring criteria at all) may produce a zero percentage.
    score = round(raw_score / raw_total * 100) if raw_total > 0 else 0
    return ScoreReport(
        score=max(0, min(100, score)),
        raw_score=raw_score,
        raw_total=raw_total,
        criteria=criteria,
        rubric_source=rubric_source,
        score_source=score_source,
        context_truncated=context_truncated,
        context_section_count=context_section_count,
    )


#: ``evaluation`` tokens that all mean "this criterion was produced without a
#: live LLM contribution": the plain local rubric scorer, the deterministic
#: format-compliance engine, and the fallback used when an LLM-labelled item
#: could not be scored remotely.
_LOCAL_EVALUATION_TOKENS = frozenset({"local", "local_program", "llm_fallback_local"})


def determine_score_source(criteria: list[ScoreCriterion]) -> str:
    """Summarize how the final score was produced.

    Returns one of three values:

    * ``"llm"`` -- every criterion was scored by the LLM;
    * ``"local"`` -- every criterion came from local rules, including the
      deterministic format engine and LLM items that fell back locally;
    * ``"mixed"`` -- both LLM and local contributions are present.

    ``"mixed"`` is intentional and distinct from ``"local"``: it makes a
    partially remote score visible in the report metadata.
    """

    sources = {(item.evaluation or "local").strip().lower() for item in criteria}
    if sources == {"llm"}:
        return "llm"
    if sources <= _LOCAL_EVALUATION_TOKENS:
        return "local"
    return "mixed"


def build_content_context(
    *,
    document: ThesisDocument,
    topic_analysis: dict[str, Any],
    keywords: list[str],
    technology_details: list[TechnologyStackItem],
) -> dict[str, Any]:
    """Build bounded content-only evidence for LLM scoring."""

    tech_summary = [
        {
            "name": item.name,
            "category": item.category,
            "matched_terms": item.matched_terms,
        }
        for item in technology_details
    ]
    eligible_sections = [
        section for section in document.sections if not section.is_mermaid_code
    ]
    section_summary = [
        {
            "identifier": section.identifier,
            "level": section.level,
            "title": section.title,
            "word_count": section.word_count,
            "excerpt": truncate_context_text(
                section.content, limit=SECTION_EXCERPT_LIMIT
            ),
        }
        for section in eligible_sections[:MAX_CONTEXT_SECTIONS]
    ]
    return {
        "title": document.title,
        "source_type": document.source_type,
        "total_word_count": document.total_word_count,
        "section_count": len(document.sections),
        "context_section_count": len(section_summary),
        "context_truncated": len(eligible_sections) > MAX_CONTEXT_SECTIONS,
        "abstract": truncate_context_text(
            document.abstract, limit=ABSTRACT_EXCERPT_LIMIT
        ),
        "topic_analysis": {
            "document_ratio": topic_analysis.get("document_ratio", 0),
            "topic_keywords": topic_analysis.get("topic_keywords", []),
        },
        "keywords": keywords,
        "technology_details": tech_summary,
        "sections": section_summary,
    }


def truncate_context_text(text: str, *, limit: int) -> str:
    """Keep prompt evidence bounded while preserving readable excerpts."""

    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= limit:
        return compact
    return f"{compact[:limit].rstrip()}..."


def build_score_prompt(
    *,
    content_context: dict[str, Any],
    rubric_items: list[RubricItem],
    rubric_filename: str,
) -> str:
    """Build an LLM prompt that exposes content evidence only.

    The JSON skeleton is pre-filled with the real ``key`` / ``name`` /
    ``max_score`` of the requested items.  An earlier revision illustrated the
    shape with the *first* rubric item's name and score as a bare example, and
    a small local model copied those literals back instead of reading the
    rubric -- every other item then failed to parse and silently fell back to
    the local rules.  Pre-filling makes a lazy copy produce the correct
    identity, so only the judgement fields are left to the model.

    The per-item scale is spelled out for the same reason.  The top-level field
    is also called ``score``, and a bare "``score`` 为百分制总分" was read as a
    statement about the per-item field too: models answered 60 / 78 / 80 for
    items whose ``max_score`` was 10 or 5, every score clamped to full marks and
    the report inflated to a near-perfect total.
    """

    rubric_summary = [
        {
            "key": item.key or item.name,
            "name": item.name,
            "max_score": item.max_score,
            "standards": item.standards,
        }
        for item in rubric_items
    ]
    payload = {
        "content_context": content_context,
        "rubric_source": rubric_filename,
        "rubric": rubric_summary,
    }
    skeleton = {
        "criteria": [
            {
                "key": item.key or item.name,
                "name": item.name,
                "score": 0,
                "max_score": item.max_score,
                "evidence": [PROMPT_PLACEHOLDER],
                "deductions": [PROMPT_PLACEHOLDER],
                "suggestions": [PROMPT_PLACEHOLDER],
            }
            for item in rubric_items
        ],
        "raw_score": 0,
        "raw_total": sum(item.max_score for item in rubric_items),
        "score": 0,
    }
    return (
        "请根据以下论文信息，为 rubric 中列出的评分项打分，并输出严格 JSON。\n"
        "输出必须严格套用下面这个骨架：\n"
        f"{json.dumps(skeleton, ensure_ascii=False)}\n"
        "骨架中 criteria 的长度、以及每项的 key、name、max_score 都是给定值，"
        "必须原样保留，不得增删、改名或替换成其他评分项。\n"
        "你只需要把每项的 score、evidence、deductions、suggestions "
        "替换成该项的真实评分内容；这四个字段都必须写成具体的中文句子，"
        f'不得保留 "{PROMPT_PLACEHOLDER}" 这类占位符。\n'
        "要求：\n"
        "1. criteria 中每一项的 score 是该评分项的得分，必须落在 "
        "[0, 该项 max_score] 区间内，不得写成百分制："
        "例如 max_score 为 10 时 score 只能是 0 到 10 之间的数，"
        "不得取 60、80 这类百分数。\n"
        "2. raw_score 为各项 score 之和，raw_total 为各项 max_score 之和；"
        "顶层的 score 才是百分制总分，等于 raw_score 除以 raw_total 再乘 100 取整。\n"
        "3. 评分标准和评价方法必须来自 rubric_source 对应的配置文件。\n"
        "4. 评分必须参考评分标准，但分数由你综合判断。\n"
        "5. 证据、扣分原因、建议都要简洁具体；"
        "任何低于满分的评分项，deductions 必须给出具体扣分理由，不能留空。\n"
        "6. 只能依据 content_context 中的内容证据评分；"
        "不得推测或评价格式、标点和口语化表达。\n"
        f"{_context_truncation_note(content_context)}"
        f"内容证据：{json.dumps(payload, ensure_ascii=False)}"
    )


def _context_truncation_note(content_context: dict[str, Any]) -> str:
    """Make bounded section evidence explicit in the prompt and the report."""

    if not bool(content_context.get("context_truncated", False)):
        return ""
    sent = content_context.get("context_section_count", "")
    total = content_context.get("section_count", "")
    return (
        f"注意：内容证据中的章节已截断，仅包含前 {sent} 个章节"
        f"（全文共 {total} 个章节），未提供的章节不得作为评分依据。\n"
    )


def parse_llm_json_response(response: Any) -> dict[str, Any]:
    """Parse JSON from an LLM response.

    Prefer the whole response. Only when that fails, scan for balanced JSON
    objects; braces inside quoted strings (and escaped quotes) must not end a
    candidate early, and non-JSON prose before/after the object is ignored.
    """

    text = extract_response_text(response).strip()
    if not text:
        raise ValueError("empty llm response")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        for candidate in _balanced_json_objects(text):
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue
        raise


def _balanced_json_objects(text: str) -> list[str]:
    """Yield brace-balanced object candidates from free-form LLM text."""

    candidates: list[str] = []
    start = text.find("{")
    while start >= 0:
        depth = 0
        in_string = False
        escaped = False
        candidate_end: int | None = None
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start : index + 1])
                    candidate_end = index
                    break
        # Skip a complete candidate entirely; only retry after an unbalanced
        # opening brace, where a nested object may still be the real payload.
        next_start = start + 1 if candidate_end is None else candidate_end + 1
        start = text.find("{", next_start)
    return candidates


def normalize_llm_score_criteria(
    payload: dict[str, Any], rubric_items: list[RubricItem]
) -> list[ScoreCriterion]:
    """Normalize LLM score payload into score criteria."""

    for item in rubric_items:
        if item.max_score < 0:
            msg = (
                f"rubric item has negative max_score: name={item.name!r} "
                f"max_score={item.max_score}"
            )
            raise ValueError(msg)

    # Bind strictly by the stable key or the exact configured name. An
    # arbitrary label (even for a one-item request) is never a valid answer.
    rubric_by_identity: dict[str, RubricItem] = {}
    for item in rubric_items:
        for identity in (item.key, item.name):
            label = identity.strip()
            if not label:
                continue
            existing = rubric_by_identity.get(label)
            if existing is not None and existing is not item:
                msg = f"ambiguous rubric identity: {label!r}"
                raise ValueError(msg)
            rubric_by_identity[label] = item

    criteria_payload = payload.get("criteria", [])
    if not isinstance(criteria_payload, list):
        raise TypeError("llm score payload criteria must be a list")

    criteria: list[ScoreCriterion] = []
    bound_ids: set[int] = set()
    for entry in criteria_payload:
        if not isinstance(entry, dict):
            raise TypeError("llm score payload criteria entry must be an object")
        key = str(entry.get("key") or "").strip()
        name = str(entry.get("name") or "").strip()
        if not key and not name:
            raise ValueError("llm score criterion has neither key nor name")
        key_item = rubric_by_identity.get(key) if key else None
        name_item = rubric_by_identity.get(name) if name else None
        if key and key_item is None:
            raise ValueError(f"unknown rubric criterion key: {key}")
        if name and name_item is None:
            raise ValueError(f"unknown rubric criterion name: {name}")
        if key_item is not None and name_item is not None and key_item is not name_item:
            msg = f"conflicting rubric identity: key={key!r} name={name!r}"
            raise ValueError(msg)
        rubric_item = key_item if key_item is not None else name_item
        if rubric_item is None:
            raise ValueError("llm score criterion could not be bound to the rubric")
        if id(rubric_item) in bound_ids:
            msg = f"duplicate rubric criterion: {rubric_item.key or rubric_item.name}"
            raise ValueError(msg)
        bound_ids.add(id(rubric_item))
        raw_score = parse_score_value(entry.get("score", 0))
        clamped_score = round(min(max(raw_score, 0.0), rubric_item.max_score), 2)
        evidence = parse_string_list(entry.get("evidence", []))
        if clamped_score != round(raw_score, 2):
            logger.warning(
                "llm returned out-of-range score for %s: %.2f not in [0, %s]; "
                "clamped to %.2f",
                rubric_item.name,
                raw_score,
                rubric_item.max_score,
                clamped_score,
            )
            evidence.append(
                f"LLM 返回分数 {round(raw_score, 2)} 超出 "
                f"[0, {rubric_item.max_score}]，已修正为 {clamped_score}"
            )
        score = clamped_score
        deductions = parse_string_list(entry.get("deductions", []))
        validate_llm_deductions(
            criterion_name=rubric_item.name,
            score=score,
            max_score=rubric_item.max_score,
            deductions=deductions,
        )
        suggestions = parse_string_list(entry.get("suggestions", []))
        reject_prompt_placeholders(
            criterion_name=rubric_item.name,
            evidence=evidence,
            deductions=deductions,
            suggestions=suggestions,
        )
        criteria.append(
            ScoreCriterion(
                key=rubric_item.key or rubric_item.name,
                name=rubric_item.name,
                score=score,
                max_score=rubric_item.max_score,
                standards=rubric_item.standards,
                evaluation="llm",
                evidence=evidence,
                deductions=deductions,
                suggestions=suggestions,
            )
        )
    if len(bound_ids) != len(rubric_items):
        missing = [
            item.key or item.name for item in rubric_items if id(item) not in bound_ids
        ]
        msg = f"llm score payload does not cover rubric items: {', '.join(missing)}"
        raise ValueError(msg)
    return criteria


def reject_prompt_placeholders(
    *,
    criterion_name: str,
    evidence: list[str],
    deductions: list[str],
    suggestions: list[str],
) -> None:
    """Reject a scoring response that echoed the prompt's skeleton verbatim."""

    for field_name, values in (
        ("evidence", evidence),
        ("deductions", deductions),
        ("suggestions", suggestions),
    ):
        if PROMPT_PLACEHOLDER in values:
            msg = (
                f"llm score criterion {criterion_name} returned the prompt "
                f"placeholder in {field_name}"
            )
            raise ValueError(msg)


def validate_llm_deductions(
    *, criterion_name: str, score: float, max_score: float, deductions: list[str]
) -> None:
    """Require LLM scoring to explain every non-full score."""

    if score < max_score and not deductions:
        msg = (
            f"llm score criterion {criterion_name} is below max "
            "but deductions are empty"
        )
        raise ValueError(msg)


def resolve_rubric_items(
    *, rubric: dict[str, Any] | None, rubric_filename: str
) -> tuple[list[RubricItem], str]:
    """Resolve rubric items from upload metadata or bundled config."""

    default_items = append_builtin_format_rubric_item(
        normalize_rubric_items(
            normalize_rubric_payload(load_json_resource(rubric_filename))
        ),
        rubric_filename=rubric_filename,
    )
    if rubric is not None and rubric.get("items"):
        return merge_rubric_items(
            default_items, normalize_rubric_items(rubric["items"], require_all=False)
        ), str(rubric.get("source_name") or "uploaded_rubric.json")
    return default_items, rubric_filename


def append_builtin_format_rubric_item(
    items: list[RubricItem], *, rubric_filename: str
) -> list[RubricItem]:
    """Append built-in format scoring derived from the paired format JSON."""

    if any(item.name == FORMAT_RUBRIC_NAME for item in items):
        return items
    format_filename = FORMAT_RUBRIC_BY_SCORE_RUBRIC.get(rubric_filename)
    if format_filename is None:
        return items
    return [*items, build_format_rubric_item(format_filename)]


def build_format_rubric_item(format_filename: str) -> RubricItem:
    """Build a local format rubric item from a bundled format specification."""

    format_spec = normalize_format_spec_payload(load_json_resource(format_filename))
    rules = extract_format_rules(format_spec)
    if not rules:
        msg = f"format rubric rules are empty: {format_filename}"
        raise ValueError(msg)
    return RubricItem(
        name=FORMAT_RUBRIC_NAME,
        standards=build_format_standards(rules),
        evaluation="local",
        max_score=sum_format_rule_points(rules),
        key=FORMAT_RUBRIC_KEY,
    )


def sum_format_rule_points(rules: list[dict[str, Any]]) -> float:
    """Calculate the format full score from rule points and section weights."""

    total = sum(
        parse_float_value(rule.get("points", 0))
        * parse_float_value(rule.get("section_weight", 1))
        for rule in rules
    )
    return round(total, 4)


def build_format_standards(rules: list[dict[str, Any]]) -> list[str]:
    """Create compact human-readable standards from structured format rules."""

    standards: list[str] = []
    for rule in rules:
        label = str(rule.get("label") or rule.get("id") or "").strip()
        expected = format_expected_value(get_rule_expected(rule))
        if label and expected:
            standards.append(f"{label}: {expected}")
        elif label:
            standards.append(label)
    return standards
