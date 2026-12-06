"""Comment generation helpers."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from thesisev.llm import (
    ModelConfig,
    create_chat_model,
    extract_response_text,
    invoke_chat_model_with_retry,
)
from thesisev.models import Section, TechnologyStackItem
from thesisev.rubric_utils import deduplicate_preserving_order
from thesisev.terms import COMMENT_KEYWORD_NOISE_TERMS, GENERIC_TITLE_TERMS

logger = logging.getLogger(__name__)


def generate_comment(
    title: str,
    keywords: list[str],
    technology_details: list[TechnologyStackItem],
    topic_keywords: list[str],
    topic_relevance_ratio: float,
    root_sections: list[Section],
    model_config: ModelConfig | None = None,
) -> tuple[str, dict[str, Any], str]:
    """Generate a concise content evaluation and validation checks."""

    focus_keywords = select_comment_keywords(title=title, fallback_keywords=keywords)
    comment, comment_source = generate_comment_with_llm(
        title=title,
        focus_keywords=focus_keywords,
        technology_details=technology_details,
        topic_keywords=topic_keywords,
        topic_relevance_ratio=topic_relevance_ratio,
        root_sections=root_sections,
        model_config=model_config,
    )
    checks = assess_comment(comment=comment, title=title, keywords=focus_keywords)
    if not checks["passes_keyword_coverage"]:
        comment = reinforce_keyword_coverage(comment, checks["missing_keywords"])
        checks = assess_comment(comment=comment, title=title, keywords=focus_keywords)
    return comment, checks, comment_source


def generate_comment_with_llm(
    *,
    title: str,
    focus_keywords: list[str],
    technology_details: list[TechnologyStackItem],
    topic_keywords: list[str],
    topic_relevance_ratio: float,
    root_sections: list[Section],
    model_config: ModelConfig | None,
) -> tuple[str, str]:
    """Generate content commentary with an LLM and fall back to rule-based text."""

    fallback = build_rule_based_comment(
        title=title,
        focus_keywords=focus_keywords,
        technology_details=technology_details,
        topic_keywords=topic_keywords,
        topic_relevance_ratio=topic_relevance_ratio,
        root_sections=root_sections,
    )
    if model_config is None or not model_config.is_available():
        return fallback, "fallback"

    prompt = build_comment_prompt(
        title=title,
        focus_keywords=focus_keywords,
        technology_details=technology_details,
        topic_keywords=topic_keywords,
        topic_relevance_ratio=topic_relevance_ratio,
        root_sections=root_sections,
    )
    try:
        model = create_chat_model(model_config)
        response = invoke_chat_model_with_retry(
            model,
            [
                SystemMessage(
                    content=(
                        "你是一名严谨的中文论文评审助手。"
                        "请根据给定分析结果生成一段 120 到 180 字的内容评价。"
                        "评价必须优先围绕论文标题判断正文与题目的契合度。"
                        "评价要聚焦选题、论证、方案、技术路线和创新价值。"
                        "不要泛泛讨论章节数量或章节比例。"
                        "不要评价格式、排版、标点规范，也不要给出分数。"
                        "题目中可识别多个关键词时至少包含两个，不要直接复述完整论文标题。"
                    )
                ),
                HumanMessage(content=prompt),
            ],
        )
    except Exception as exc:  # noqa: BLE001 - any LLM failure falls back to the template
        logger.warning("comment llm generation failed; using local template: %s", exc)
        return fallback, "fallback"

    content = extract_response_text(response).strip()
    if not content:
        return fallback, "fallback"
    return content.replace(title, "、".join(focus_keywords) or "研究主题"), "llm"


def build_rule_based_comment(
    *,
    title: str,
    focus_keywords: list[str],
    technology_details: list[TechnologyStackItem],
    topic_keywords: list[str],
    topic_relevance_ratio: float,
    root_sections: list[Section],
) -> str:
    """Build the original deterministic comment as a safe fallback."""

    topic_summary = summarize_topic_relevance(topic_keywords, topic_relevance_ratio)
    technology_summary = summarize_technology(technology_details)
    focus_text = "、".join(focus_keywords) if focus_keywords else "研究主题"
    comment = f"论文围绕{focus_text}等内容展开。{topic_summary}{technology_summary}"
    return comment.replace(title, focus_text)


def build_comment_prompt(
    *,
    title: str,
    focus_keywords: list[str],
    technology_details: list[TechnologyStackItem],
    topic_keywords: list[str],
    topic_relevance_ratio: float,
    root_sections: list[Section],
) -> str:
    """Build an LLM prompt from content-related thesis signals."""

    grouped: dict[str, list[str]] = defaultdict(list)
    for item in technology_details:
        grouped[item.category].append(item.name)
    technology_summary = (
        "；".join(
            f"{category}: {', '.join(names[:4])}" for category, names in grouped.items()
        )
        or "未提取到明确技术栈"
    )
    visible_topic_keywords = filter_comment_keywords(topic_keywords)
    return (
        f"论文标题：{title}\n"
        f"建议覆盖关键词：{'、'.join(focus_keywords) or '研究主题'}\n"
        f"主题关键词：{'、'.join(visible_topic_keywords) or '无'}\n"
        f"主题相关内容占比：{topic_relevance_ratio * 100:.1f}%\n"
        f"技术栈：{technology_summary}\n"
        "请以论文标题为中心评价内容质量，不要讨论章节数量、章节比例、"
        "格式、标点、排版或评分。"
        "请输出一段中文内容评价，不要分点。"
    )


def select_comment_keywords(title: str, fallback_keywords: list[str]) -> list[str]:
    """Pick a small set of title-related keywords for the comment."""

    title_keywords = extract_title_keywords(title)
    selected = filter_comment_keywords(title_keywords)
    if not selected:
        for keyword in fallback_keywords:
            if keyword == title or not is_comment_keyword_candidate(keyword):
                continue
            selected.append(keyword)
    compact = [keyword for keyword in selected if keyword not in GENERIC_TITLE_TERMS]
    return compact[:3]


def filter_comment_keywords(keywords: list[str]) -> list[str]:
    """Remove template and file-format markers from commentary keywords."""

    return deduplicate_preserving_order(
        [keyword for keyword in keywords if is_comment_keyword_candidate(keyword)]
    )


def is_comment_keyword_candidate(keyword: str) -> bool:
    """Keep commentary keywords focused on thesis content."""

    normalized = keyword.strip().lower()
    return bool(normalized) and normalized not in COMMENT_KEYWORD_NOISE_TERMS


def extract_title_keywords(title: str) -> list[str]:
    """Extract compact title keywords while skipping generic thesis terms."""

    parts = re.split(r"[的与及和：:（）()\-\s]+", title)
    keywords: list[str] = []
    for part in parts:
        stripped = part.strip()
        if not stripped:
            continue
        if stripped in GENERIC_TITLE_TERMS:
            continue
        if stripped.isdigit():
            continue
        if len(stripped) == 1 and not re.search(r"[A-Za-z]", stripped):
            continue
        keywords.append(stripped)
    return keywords


def summarize_technology(technology_details: list[TechnologyStackItem]) -> str:
    """Summarize technology extraction results for the comment."""

    if not technology_details:
        return "技术方案描述仍可进一步具体化。"
    grouped: dict[str, list[str]] = defaultdict(list)
    for item in technology_details:
        grouped[item.category].append(item.name)
    category_names = list(grouped)
    first_category = category_names[0]
    tech_names = grouped[first_category][:2]
    tech_text = "、".join(tech_names)
    if len(category_names) >= 2:
        return (
            f"技术方案中体现出对{first_category}与{category_names[1]}的关注，"
            f"如{tech_text}等要素已有一定体现。"
        )
    return f"技术方案中已体现出对{first_category}的关注，如{tech_text}等要素。"


def summarize_topic_relevance(
    topic_keywords: list[str], topic_relevance_ratio: float
) -> str:
    """Summarize topical focus from the relevance analysis."""

    if not topic_keywords:
        return "主题关键词仍可进一步明确。"
    keyword_text = "、".join(topic_keywords[:2])
    if topic_relevance_ratio >= 0.7:
        return f"主题聚焦度较好，与{keyword_text}相关的内容占比较高。"
    if topic_relevance_ratio >= 0.45:
        return f"主题关联内容占比基本合理，核心内容能够围绕{keyword_text}展开。"
    return f"与{keyword_text}相关的内容占比仍然偏低，存在一定偏题风险。"


def assess_comment(*, comment: str, title: str, keywords: list[str]) -> dict[str, Any]:
    """Validate keyword coverage and title repetition."""

    covered_keywords = [
        keyword for keyword in keywords if keyword and keyword in comment
    ]
    missing_keywords = [
        keyword for keyword in keywords if keyword and keyword not in comment
    ]
    expected_keyword_count = min(2, len(keywords))
    passes_keyword_coverage = len(covered_keywords) >= expected_keyword_count
    repeats_title = title in comment
    return {
        "covered_keywords": covered_keywords,
        "missing_keywords": missing_keywords,
        "passes_keyword_coverage": passes_keyword_coverage,
        "repeats_title": repeats_title,
    }


def reinforce_keyword_coverage(comment: str, missing_keywords: list[str]) -> str:
    """Prefix the comment with the missing keywords when coverage falls short.

    LLM-written prose rarely contains the template phrase ``"等内容展开"``,
    so replacing that literal used to be a silent no-op.  A short, explicit
    keyword clause works for any wording and stays readable as a lead-in.
    """

    if not missing_keywords:
        return comment
    addition = "、".join(missing_keywords[:2])
    prefix = f"关键词覆盖：{addition}。"
    return f"{prefix}{comment}" if comment else prefix
