"""Analysis helpers for statistics and issue detection."""

from __future__ import annotations

import functools
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, TypedDict

import tiktoken

from thesisev.logic_review import detect_logic_issues
from thesisev.models import (
    Issue,
    Paragraph,
    Section,
    Statistic,
    TechnologyStackItem,
    ThesisDocument,
)
from thesisev.resources import load_json_resource
from thesisev.rubric_utils import deduplicate_preserving_order
from thesisev.terms import (
    ACTION_NOISE_FRAGMENTS,
    ACTION_OBJECT_TERMS,
    ACTION_PREFIXES,
    ACTION_VERBS,
    DOMAIN_KEY_PHRASES,
    GENERIC_ANALYSIS_TERMS,
    GENERIC_PHRASE_TERMS,
    GENERIC_TOPIC_TERMS,
    PHRASE_NOISE_FRAGMENTS,
    PHRASE_PREFIXES,
    SECTION_HEADING_TERMS,
    TECHNOLOGY_KEYWORDS,
    TITLE_SUFFIXES,
    TOPIC_NOISE_GENERIC_FRAGMENTS,
    TOPIC_NOISE_GENERIC_TERMS,
)

#: The five analyzer dictionaries (stopwords, colloquial wording, and the
#: chinese/english/repeated punctuation rules) are grouped into a single
#: ``config/lexicons.json`` file; the module-level names below are unchanged so
#: the rest of the analyzers keep referencing them exactly as before.
#: :func:`refresh_lexicons` rebinds them after ``clear_resource_caches()``.
LEXICONS: dict[str, Any]
STOPWORDS: set[str]
COLLOQUIAL: dict[str, dict[str, Any]]
PUNCTUATION_CHINESE: dict[str, dict[str, Any]]
PUNCTUATION_ENGLISH: dict[str, dict[str, Any]]
PUNCTUATION_REPEATED: dict[str, Any]
REPEATED_PUNCTUATION_PATTERN: re.Pattern[str]


def refresh_lexicons() -> None:
    """Reload the bundled lexicons and rebind every derived module global."""

    global LEXICONS, STOPWORDS, COLLOQUIAL, PUNCTUATION_CHINESE
    global PUNCTUATION_ENGLISH, PUNCTUATION_REPEATED, REPEATED_PUNCTUATION_PATTERN

    lexicons = load_json_resource("lexicons.json")
    LEXICONS = lexicons
    STOPWORDS = set(lexicons["stopwords"])
    COLLOQUIAL = lexicons["colloquial"]
    PUNCTUATION_CHINESE = lexicons["punctuation"]["chinese"]
    PUNCTUATION_ENGLISH = lexicons["punctuation"]["english"]
    PUNCTUATION_REPEATED = lexicons["punctuation"]["repeated"]
    REPEATED_PUNCTUATION_PATTERN = re.compile(PUNCTUATION_REPEATED["pattern"])


refresh_lexicons()

# Narrative particles trimmed from both ends of a fragment. They are matched
# character by character, so a regex character class states the intent that a
# multi-character `str.strip` argument would obscure.
EDGE_PARTICLE_CHARS = "的与及和并且或者以及在对将把为是中上下"
EDGE_PARTICLES_PATTERN = re.compile(
    rf"\A[{EDGE_PARTICLE_CHARS}]+|[{EDGE_PARTICLE_CHARS}]+\Z"
)
TIKTOKEN_ENCODING_NAME = "cl100k_base"


@functools.cache
def tiktoken_encoding() -> tiktoken.Encoding:
    """Return the tiktoken encoding, built once and only on first use."""

    return tiktoken.get_encoding(TIKTOKEN_ENCODING_NAME)


@dataclass(slots=True)
class LocalIssueGroups:
    """Local issue groups kept separate from LLM content evidence."""

    format_issues: list[Issue]
    writing_issues: list[Issue]
    logic_issues: list[Issue] = field(default_factory=list)

    @property
    def all_issues(self) -> list[Issue]:
        """Return the combined list for compatibility with the existing UI."""

        return [*self.format_issues, *self.writing_issues, *self.logic_issues]


def build_statistics(
    document: ThesisDocument, *, topic_analysis: dict[str, Any] | None = None
) -> list[Statistic]:
    """Build display statistics for level-two section content."""

    annotate_section_statistics(document)
    if topic_analysis is None:
        annotate_topic_relevance(document)
    statistics: list[Statistic] = []
    for section in document.sections:
        if section.level != 2:
            continue
        relevant_word_count = count_section_subtree_topic_relevant_words(section)
        statistics.append(
            Statistic(
                label=f"章节占比 - {section.title}",
                value=(
                    f"{section.ratio * 100:.1f}% "
                    f"({section.subtree_word_count}/{document.total_word_count})"
                ),
            )
        )
        statistics.append(
            Statistic(
                label=f"主题相关度 - {section.title}",
                value=(
                    f"{section.topic_relevance_score * 100:.1f}% "
                    f"({relevant_word_count}/{max(section.subtree_word_count, 1)})"
                ),
            )
        )
    return statistics


def extract_keywords(
    document: ThesisDocument,
    *,
    topic_keywords: list[str] | None = None,
) -> list[str]:
    """Extract simple thesis keywords from the title and top frequent terms.

    ``topic_keywords`` lets a caller reuse the (relatively expensive,
    deterministic) result of :func:`extract_topic_keywords` instead of paying
    for it a second time in the same evaluation pass.
    """

    title_tokens = normalize_topic_terms(split_title_keywords(document.title))
    topic_tokens = (
        extract_topic_keywords(document)
        if topic_keywords is None
        else list(topic_keywords)
    )
    latin_terms = normalize_topic_terms(
        extract_latin_terms(build_topic_body_text(document))
    )
    candidates = deduplicate_preserving_order(title_tokens + topic_tokens + latin_terms)
    return candidates[:5]


#: A single alternation over every Latin alias replaces one full-text regex
#: scan per alias. ``contains_term`` applies identical lookarounds and
#: IGNORECASE, so collecting the lowercased matches reproduces its verdict for
#: every alias (verified against all 52 Latin aliases in the catalog).
_TECH_ALIASES: tuple[tuple[str, str, tuple[str, ...], tuple[bool, ...]], ...] = tuple(
    (
        entry["name"],
        entry["category"],
        tuple(entry["aliases"]),
        tuple(bool(re.search(r"[A-Za-z0-9]", alias)) for alias in entry["aliases"]),
    )
    for entry in TECHNOLOGY_KEYWORDS
)
_LATIN_ALIASES = sorted(
    {
        alias
        for _, _, aliases, is_latin in _TECH_ALIASES
        for alias, latin in zip(aliases, is_latin)
        if latin
    },
    key=len,
    reverse=True,
)
_TECH_ALIAS_PATTERN = re.compile(
    rf"(?<![A-Za-z0-9])(?:{'|'.join(re.escape(a) for a in _LATIN_ALIASES)})"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)


@lru_cache(maxsize=8)
def _detect_technology(text: str) -> tuple[TechnologyStackItem, ...]:
    """Pure technology detection keyed on document text (bounded to 8 drafts)."""

    latin_hits = {
        match.group(0).lower() for match in _TECH_ALIAS_PATTERN.finditer(text)
    }
    found: list[TechnologyStackItem] = []
    for name, category, aliases, is_latin in _TECH_ALIASES:
        matched_terms = [
            alias
            for alias, latin in zip(aliases, is_latin)
            if (alias.lower() in latin_hits if latin else alias in text)
        ]
        if not matched_terms:
            continue
        found.append(
            TechnologyStackItem(
                name=name,
                category=category,
                matched_terms=sorted(set(matched_terms), key=str.lower),
            )
        )
    return tuple(sorted(found, key=lambda item: (item.category, item.name.lower())))


def extract_technology_details(document: ThesisDocument) -> list[TechnologyStackItem]:
    """Extract categorized technology names with keyword matching."""

    return list(_detect_technology(document.cleaned_text))


def extract_topic_keywords(document: ThesisDocument) -> list[str]:
    """Extract topic keywords from the title, abstract, and body."""

    body_text = build_topic_body_text(document)
    abstract = "" if document.abstract == document.front_matter else document.abstract
    title_tokens = normalize_topic_terms(split_title_keywords(document.title))
    abstract_tokens = normalize_topic_terms(
        extract_tiktoken_keywords(abstract, top_k=6)
    )
    action_tokens = normalize_topic_terms(
        extract_paragraph_action_keywords(collect_topic_paragraphs(document))
    )
    body_tokens = normalize_topic_terms(extract_tiktoken_keywords(body_text, top_k=8))
    latin_terms = normalize_topic_terms(extract_latin_terms(body_text))

    prioritized: list[str] = []
    for token in (
        title_tokens + abstract_tokens + latin_terms + action_tokens + body_tokens
    ):
        if token in prioritized:
            continue
        if prioritized and not should_keep_supplemental_topic_term(token):
            continue
        prioritized.append(token)
    return prioritized[:6]


def build_topic_body_text(document: ThesisDocument) -> str:
    """Build topic-analysis text from evaluable body sections only."""

    return "\n".join(
        section.content
        for section in document.sections
        if not section.skip_format_check
    )


def collect_topic_paragraphs(document: ThesisDocument) -> list[Paragraph]:
    """Collect body paragraphs while excluding template-like sections."""

    return [
        paragraph
        for section in document.sections
        if not section.skip_format_check
        for paragraph in section.paragraphs
    ]


def detect_issue_groups(document: ThesisDocument) -> LocalIssueGroups:
    """Detect local issues without mixing format and writing concerns."""

    return LocalIssueGroups(
        format_issues=detect_punctuation_issues(document),
        writing_issues=detect_colloquial_issues(document),
        logic_issues=detect_logic_issues(document),
    )


def detect_punctuation_issues(document: ThesisDocument) -> list[Issue]:
    """Detect punctuation issues with sentence-level locations."""

    issues: list[Issue] = []
    for section in document.sections:
        if section.skip_format_check:
            continue
        for paragraph in section.paragraphs:
            if paragraph.skip_format_check:
                continue
            for sentence in paragraph.sentences:
                sentence_text = sentence.text
                has_chinese = bool(re.search(r"[\u4e00-\u9fff]", sentence_text))
                has_latin = bool(re.search(r"[A-Za-z]", sentence_text))
                if has_chinese:
                    issues.extend(
                        detect_punctuation_chinese(
                            section=section,
                            paragraph_index=paragraph.index,
                            sentence_index=sentence.index,
                            sentence_text=sentence_text,
                        )
                    )
                    if sentence_text.endswith("."):
                        issues.append(
                            build_issue(
                                category="标点误用",
                                rule_id="cn_ascii_period",
                                severity="medium",
                                message="中文语境中的句末使用了英文句号，建议统一为中文句号。",
                                suggestion="建议将句末英文句号`.`替换为中文句号`。`。",
                                section=section,
                                paragraph_index=paragraph.index,
                                sentence_index=sentence.index,
                                matched_text=".",
                                excerpt=sentence_text,
                            )
                        )
                if not has_chinese and has_latin:
                    issues.extend(
                        detect_punctuation_english(
                            section=section,
                            paragraph_index=paragraph.index,
                            sentence_index=sentence.index,
                            sentence_text=sentence_text,
                        )
                    )
                repeated_match = REPEATED_PUNCTUATION_PATTERN.search(sentence_text)
                if repeated_match is not None:
                    issues.append(
                        build_issue(
                            category="标点误用",
                            rule_id=PUNCTUATION_REPEATED["rule_id"],
                            severity=PUNCTUATION_REPEATED["severity"],
                            message=PUNCTUATION_REPEATED["message"],
                            suggestion=PUNCTUATION_REPEATED["suggestion"],
                            section=section,
                            paragraph_index=paragraph.index,
                            sentence_index=sentence.index,
                            matched_text=repeated_match.group(0),
                            excerpt=sentence_text,
                        )
                    )
    return deduplicate_issues(issues)


def detect_colloquial_issues(document: ThesisDocument) -> list[Issue]:
    """Detect colloquial expressions in thesis sections."""

    issues: list[Issue] = []
    for section in document.sections:
        if section.skip_format_check:
            continue
        for paragraph in section.paragraphs:
            if paragraph.skip_format_check:
                continue
            for sentence in paragraph.sentences:
                for phrase, rule in COLLOQUIAL.items():
                    if phrase not in sentence.text:
                        continue
                    if not should_match_colloquial(phrase, sentence.text, rule):
                        continue
                    issues.append(
                        build_issue(
                            category="口语化表达",
                            rule_id=rule["rule_id"],
                            severity=rule["severity"],
                            message=build_colloquial_message(phrase, rule),
                            suggestion=build_colloquial_suggestion(rule),
                            section=section,
                            paragraph_index=paragraph.index,
                            sentence_index=sentence.index,
                            matched_text=phrase,
                            excerpt=sentence.text,
                        )
                    )
    return deduplicate_issues(issues)


class TopicAnalysis(TypedDict, total=False):
    """Topic relevance summary shared by the analyzer and evaluation API."""

    topic_keywords: list[str]
    relevant_word_count: int
    document_ratio: float
    earned_score: float
    total_score: float
    source: str


def annotate_topic_relevance(document: ThesisDocument) -> TopicAnalysis:
    """Annotate paragraphs and sections with topic relevance information."""

    topic_keywords = extract_topic_keywords(document)
    for paragraph in document.paragraphs:
        result = analyze_paragraph_topic_relevance(paragraph, topic_keywords)
        paragraph.topic_relevance_score = result["score"]
        paragraph.topic_matched_keywords = result["matched_keywords"]
        paragraph.topic_is_relevant = result["is_relevant"]
    relevant_word_count = 0
    for section in document.sections:
        annotate_section_topic_relevance(section, topic_keywords)
        relevant_word_count += section.topic_relevant_word_count
    document_ratio = round(relevant_word_count / max(document.total_word_count, 1), 4)
    return {
        "topic_keywords": topic_keywords,
        "relevant_word_count": relevant_word_count,
        "document_ratio": document_ratio,
    }


def annotate_section_topic_relevance(
    section: Section, topic_keywords: list[str]
) -> None:
    """Annotate a section with topic relevance derived from its paragraphs."""

    matched_keywords: set[str] = set()
    relevant_word_count = 0
    weighted_score = 0.0
    for paragraph in section.paragraphs:
        result = analyze_paragraph_topic_relevance(paragraph, topic_keywords)
        paragraph.topic_relevance_score = result["score"]
        paragraph.topic_matched_keywords = result["matched_keywords"]
        paragraph.topic_is_relevant = result["is_relevant"]
        if paragraph.topic_is_relevant:
            relevant_word_count += paragraph.word_count
        matched_keywords.update(paragraph.topic_matched_keywords)
        weighted_score += paragraph.topic_relevance_score * paragraph.word_count

    section.topic_relevance_score = round(
        weighted_score / max(section.word_count, 1), 4
    )
    section.topic_relevant_word_count = relevant_word_count
    section.topic_matched_keywords = sorted(matched_keywords)


class ParagraphTopicRelevance(TypedDict):
    """Typed result of one paragraph topic-relevance analysis."""

    score: float
    matched_keywords: list[str]
    is_relevant: bool


@lru_cache(maxsize=16384)
def _paragraph_topic_relevance(
    text: str, word_count: int, keywords: tuple[str, ...]
) -> tuple[float, tuple[str, ...], bool]:
    """Pure core of paragraph relevance, cached by its immutable inputs."""

    if not keywords:
        return 0.0, (), False
    matched = tuple(
        keyword for keyword in keywords if matches_topic_keyword(text, keyword)
    )
    total_weight = sum(topic_keyword_weight(keyword) for keyword in keywords)
    matched_weight = sum(topic_keyword_weight(keyword) for keyword in matched)
    strong_match_count = sum(is_strong_topic_keyword(keyword) for keyword in matched)
    score = round(matched_weight / max(total_weight, 1.0), 4)
    is_relevant = (
        strong_match_count >= 2
        or matched_weight >= 1.8
        or score >= 0.38
        or (strong_match_count >= 1 and word_count <= 40 and matched_weight >= 1.0)
    )
    return score, matched, is_relevant


def analyze_paragraph_topic_relevance(
    paragraph: Paragraph, topic_keywords: list[str]
) -> ParagraphTopicRelevance:
    """Analyze a paragraph's topic relevance using keyword coverage."""

    score, matched, is_relevant = _paragraph_topic_relevance(
        paragraph.text, paragraph.word_count, tuple(topic_keywords)
    )
    return {
        "score": score,
        "matched_keywords": list(matched),
        "is_relevant": is_relevant,
    }


def annotate_section_statistics(document: ThesisDocument) -> None:
    """Populate ratio statistics on the document's section tree."""

    total_words = max(document.total_word_count, 1)
    for section in document.root_sections:
        compute_section_subtree(section)
    for section in document.root_sections:
        section.parent_ratio = 1.0
        apply_section_ratios(
            section, total_words=total_words, parent_total=section.subtree_word_count
        )


def compute_section_subtree(section: Section) -> int:
    """Compute the subtree word count for a section."""

    child_total = sum(compute_section_subtree(child) for child in section.children)
    section.subtree_word_count = section.word_count + child_total
    return section.subtree_word_count


def apply_section_ratios(section: Section, total_words: int, parent_total: int) -> None:
    """Apply document-level and parent-level ratios to a section tree."""

    section.ratio = round(section.subtree_word_count / max(total_words, 1), 4)
    if section.children:
        for child in section.children:
            child.parent_ratio = round(
                child.subtree_word_count / max(section.subtree_word_count, 1), 4
            )
            apply_section_ratios(
                child, total_words=total_words, parent_total=section.subtree_word_count
            )


def count_section_subtree_topic_relevant_words(section: Section) -> int:
    """Count relevant words within one section and its descendants."""

    relevant_word_count = sum(
        paragraph.word_count
        for paragraph in section.paragraphs
        if paragraph.topic_is_relevant
    )
    return relevant_word_count + sum(
        count_section_subtree_topic_relevant_words(child) for child in section.children
    )


def split_technology_stack(
    technology_details: list[TechnologyStackItem],
) -> dict[str, list[str]]:
    """Split display technologies into software and hardware groups."""

    software_categories = {
        "software",
        "platform",
        "Web 框架",
        "向量检索",
        "图像处理",
        "工程基础设施",
        "推理框架",
        "数据库",
        "数据处理",
        "机器学习框架",
        "模型平台",
        "模型框架",
        "编程语言",
        "通信协议",
    }
    grouped: dict[str, list[str]] = {
        "software_technology_stack": [],
        "hardware_technology_stack": [],
    }
    for item in technology_details:
        if item.category in software_categories:
            grouped["software_technology_stack"].append(item.name)
        elif item.category in {"hardware", "device"}:
            grouped["hardware_technology_stack"].append(item.name)
    return grouped


def extract_tiktoken_keywords(text: str, top_k: int) -> list[str]:
    """Extract mixed-language keywords from tiktoken windows with light filtering."""

    if not text.strip():
        return []
    candidate_counts: Counter[str] = Counter()
    for segment in build_tiktoken_text_chunks(text):
        for keyword in extract_phrase_candidates(segment):
            candidate_counts[keyword] += 1

    def sort_key(item: tuple[str, int]) -> tuple[float, int, str]:
        keyword, frequency = item
        return (keyword_candidate_score(keyword, frequency), len(keyword), keyword)

    ranked_candidates = sorted(
        candidate_counts.items(),
        key=sort_key,
        reverse=True,
    )
    selected: list[str] = []
    for candidate, _ in ranked_candidates:
        if is_redundant_keyword_candidate(candidate, selected):
            continue
        selected.append(candidate)
        if len(selected) >= top_k * 2:
            break
    return normalize_topic_terms(selected)[:top_k]


def build_tiktoken_text_chunks(text: str, max_tokens: int = 48) -> list[str]:
    """Split original text into readable chunks, using tiktoken only for sizing."""

    raw_segments = [
        segment.strip()
        for segment in re.split(r"[，。！？；：\n\r]+", text)
        if segment.strip()
    ]
    chunks: list[str] = []
    current_parts: list[str] = []
    current_token_count = 0

    for segment in raw_segments:
        segment_token_count = _segment_token_count(segment)
        if current_parts and current_token_count + segment_token_count > max_tokens:
            chunks.append("，".join(current_parts))
            current_parts = []
            current_token_count = 0
        current_parts.append(segment)
        current_token_count += segment_token_count

    if current_parts:
        chunks.append("，".join(current_parts))

    return [
        segment
        for segment in deduplicate_preserving_order(chunks + raw_segments)
        if segment and segment not in STOPWORDS
    ]


def extract_phrase_candidates(text: str) -> list[str]:
    """Extract compact phrase candidates from readable text fragments."""

    segments = [
        segment.strip()
        for segment in re.split(r"[，。！？；：,.!?;:()\[\]（）【】\n\r\t、/]+", text)
        if segment.strip()
    ]
    candidates: list[str] = []
    for segment in segments:
        candidates.extend(extract_latin_terms(segment))
        candidates.extend(extract_chinese_phrases(segment))
    return normalize_topic_terms(candidates)


def extract_chinese_phrases(text: str) -> list[str]:
    """Extract compact Chinese phrases from a sentence-like fragment."""

    cleaned = re.sub(r"[A-Za-z0-9+\-]+", " ", text)
    fragments = [
        fragment.strip()
        for fragment in re.split(r"[，。！？；：、\s]+", cleaned)
        if fragment.strip()
    ]
    phrases: list[str] = []
    for fragment in fragments:
        fragment = normalize_phrase_fragment(fragment)
        if not fragment:
            continue
        for match in re.findall(r"[\u4e00-\u9fff]{2,10}", fragment):
            normalized_match = normalize_domain_phrase(match)
            if not normalized_match:
                continue
            if is_topic_keyword_candidate_phrase(normalized_match):
                phrases.append(normalized_match)
    return deduplicate_preserving_order(phrases)


@lru_cache(maxsize=32768)
def normalize_phrase_fragment(fragment: str) -> str:
    """Trim common narrative prefixes from a Chinese fragment."""

    compact = fragment.strip()
    changed = True
    while changed:
        changed = False
        for prefix in PHRASE_PREFIXES:
            if compact.startswith(prefix) and len(compact) > len(prefix) + 1:
                compact = compact[len(prefix) :]
                changed = True
                break
    return compact.strip()


@lru_cache(maxsize=32768)
def normalize_domain_phrase(phrase: str) -> str:
    """Normalize longer Chinese fragments into compact domain phrases."""

    compact = phrase.strip()
    for target in DOMAIN_KEY_PHRASES:
        if target in compact:
            return target
    if compact.endswith("和句子") and "段落" in compact:
        return "句子识别"
    if compact.startswith("识别") and len(compact) <= 6:
        suffix = compact[2:]
        if suffix in ACTION_OBJECT_TERMS:
            return f"{suffix}识别"
    if compact.startswith("解析") and len(compact) <= 6:
        return compact
    if compact.startswith("形成") and "数据结构" in compact:
        return "数据结构"
    compact = EDGE_PARTICLES_PATTERN.sub("", compact)
    if not compact:
        return ""
    if len(compact) > 6 and not re.search(r"[A-Za-z0-9]", compact):
        return ""
    if not is_topic_keyword_candidate(compact):
        return ""
    return compact


def is_topic_keyword_candidate_phrase(phrase: str) -> bool:
    """Reject generic Chinese phrase candidates."""

    if phrase in GENERIC_TOPIC_TERMS or phrase in GENERIC_ANALYSIS_TERMS:
        return False
    if phrase in GENERIC_PHRASE_TERMS:
        return False
    if phrase in TOPIC_NOISE_GENERIC_TERMS:
        return False
    if phrase.startswith(PHRASE_PREFIXES):
        return False
    if any(fragment in phrase for fragment in PHRASE_NOISE_FRAGMENTS):
        return False
    return not any(fragment in phrase for fragment in TOPIC_NOISE_GENERIC_FRAGMENTS)


def keyword_candidate_score(candidate: str, frequency: int) -> float:
    """Score a keyword candidate by frequency and phrase specificity."""

    length_bonus = min(len(candidate), 6) * 0.15
    latin_bonus = 0.4 if re.search(r"[A-Za-z0-9]", candidate) else 0.0
    return frequency + length_bonus + latin_bonus


def is_redundant_keyword_candidate(candidate: str, selected: list[str]) -> bool:
    """Drop candidates that are mostly covered by a stronger selected phrase."""

    for existing in selected:
        if candidate == existing:
            return True
        if re.search(r"[A-Za-z0-9]", candidate) or re.search(r"[A-Za-z0-9]", existing):
            continue
        if candidate in existing and len(existing) >= len(candidate):
            return True
    return False


@lru_cache(maxsize=16384)
def _segment_token_count(segment: str) -> int:
    """Token count of one text segment, cached across repeated segments."""

    return len(tiktoken_encoding().encode(segment))


@lru_cache(maxsize=8192)
def extract_action_phrases(text: str) -> tuple[str, ...]:
    """Extract explicit functionality phrases that are often central to the topic.

    Cached by input text: a thesis revisits the same boilerplate paragraphs and
    the extraction is pure, so repeated calls are free.
    """

    if not text.strip():
        return ()
    phrases: list[str] = []
    for segment in split_action_segments(text):
        compact = clean_action_phrase(segment)
        if not compact:
            continue
        phrases.extend(extract_action_phrase_candidates(compact))
    return tuple(deduplicate_preserving_order(phrases))


def split_action_segments(text: str) -> list[str]:
    """Split text into short action-oriented segments."""

    return [
        segment.strip()
        for segment in re.split(
            r"[，。！？；：,.!?;:()\[\]（）【】\n\r\t、/]+|(?:和|与|及|并|以及)", text
        )
        if segment.strip()
    ]


@lru_cache(maxsize=8192)
def extract_action_phrase_candidates(text: str) -> tuple[str, ...]:
    """Extract compact action phrases from a cleaned sentence fragment.

    Cached because the same compacted segment repeats many times across a
    thesis (1722 duplicate calls collapsed to 82 unique inputs on a 20x
    sample). Returning a tuple keeps the cached value immutable.
    """

    candidates: list[str] = []
    for verb in ACTION_VERBS:
        candidates.extend(
            match.group(1)
            for match in re.finditer(rf"([\u4e00-\u9fff]{{2,6}}{verb})", text)
        )
        candidates.extend(
            match.group(1)
            for match in re.finditer(rf"({verb}[\u4e00-\u9fff]{{2,4}})", text)
        )
    return tuple(
        phrase
        for phrase in deduplicate_preserving_order(candidates)
        if phrase not in STOPWORDS
        and is_action_phrase_candidate(phrase)
        and is_specific_action_phrase(phrase)
    )


def extract_paragraph_action_keywords(paragraphs: list[Paragraph]) -> list[str]:
    """Pick a small set of action phrases with paragraph-level coverage."""

    selected: list[str] = []
    for paragraph in paragraphs:
        paragraph_phrases = extract_action_phrases(paragraph.text)
        if not paragraph_phrases:
            continue
        selected.extend(paragraph_phrases[:2])
    return deduplicate_preserving_order(selected)


def extract_latin_terms(text: str) -> list[str]:
    """Extract Latin technical terms that keyword windows may not prioritize well."""

    latin_terms = re.findall(r"[A-Za-z][A-Za-z0-9+\-]{1,}", text)
    return [term for term in latin_terms if is_topic_keyword_candidate(term)]


def split_title_keywords(title: str) -> list[str]:
    """Split the title into compact keyword-like units."""

    parts = re.split(r"[的与及和：:（）()\-\s]+", title)
    keywords: list[str] = []
    for part in parts:
        compact = normalize_title_phrase(part.strip())
        if not compact or compact in STOPWORDS or len(compact) > 10:
            continue
        keywords.append(compact)
    return deduplicate_preserving_order(keywords)


def deduplicate_issues(issues: list[Issue]) -> list[Issue]:
    """Deduplicate issues by category and excerpt."""

    unique: dict[tuple[str, str, str, int, int, str], Issue] = {}
    for issue in issues:
        key = (
            issue.category,
            issue.rule_id,
            issue.section_identifier,
            issue.paragraph_index,
            issue.sentence_index,
            issue.matched_text,
        )
        unique.setdefault(key, issue)
    return list(unique.values())


@lru_cache(maxsize=4096)
def _term_pattern(term: str) -> re.Pattern[str] | None:
    """Compile (once) the boundary-aware pattern for a Latin/alphanumeric term."""

    if re.search(r"[A-Za-z0-9]", term):
        return re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", re.IGNORECASE
        )
    return None


def contains_term(text: str, term: str) -> bool:
    """Check whether a term appears in the text with simple boundary handling."""

    pattern = _term_pattern(term)
    if pattern is not None:
        return pattern.search(text) is not None
    return term in text


def matches_topic_keyword(text: str, keyword: str) -> bool:
    """Match a topic keyword with a fallback for longer Chinese phrases."""

    if contains_term(text, keyword):
        return True
    if re.search(r"[A-Za-z0-9]", keyword):
        return False
    if len(keyword) < 4:
        return False
    subterms = [keyword[index : index + 3] for index in range(len(keyword) - 2)]
    hit_count = sum(subterm in text for subterm in subterms)
    return hit_count >= max(2, (len(subterms) * 2 + 2) // 3)


def topic_keyword_weight(keyword: str) -> float:
    """Assign a higher weight to stronger topic keywords."""

    if re.search(r"[A-Za-z0-9]", keyword):
        return 1.2
    if len(keyword) >= 4:
        return 1.0
    return 0.6


def is_strong_topic_keyword(keyword: str) -> bool:
    """Decide whether a keyword is strong enough to anchor paragraph relevance."""

    if re.search(r"[A-Za-z0-9]", keyword):
        return True
    return len(keyword) >= 4


@lru_cache(maxsize=32768)
def is_topic_keyword_candidate(token: str) -> bool:
    """Keep topic keywords compact and readable."""

    if not token or len(token) < 2:
        return False
    if re.search(r"[A-Za-z0-9]", token):
        return len(token) <= 24
    if len(token) > 8:
        return False
    if re.fullmatch(r"\d+(\.\d+)*", token):
        return False
    if token.endswith(("一个用于", "辅助系", "研究背景与目标")):
        return False
    return 2 <= len(token) <= 6


def is_action_phrase_candidate(token: str) -> bool:
    """Allow slightly longer action phrases than generic topic terms."""

    if not token or len(token) < 2:
        return False
    if re.search(r"[A-Za-z0-9]", token):
        return False
    if len(token) > 8:
        return False
    return not re.fullmatch(r"\d+(\.\d+)*", token)


def normalize_topic_terms(tokens: list[str]) -> list[str]:
    """Normalize and filter topic term candidates."""

    normalized: list[str] = []
    for token in tokens:
        compact = token.strip("，。！？；：,.!?;:()[]（）【】")
        if not compact:
            continue
        compact = normalize_title_phrase(compact)
        if compact in GENERIC_ANALYSIS_TERMS or compact in SECTION_HEADING_TERMS:
            continue
        if compact in TOPIC_NOISE_GENERIC_TERMS:
            continue
        if (
            compact.startswith(("本文", "本章", "该模块", "本系统"))
            and len(compact) > 2
        ):
            continue
        if compact.endswith(("本章", "后续", "部分")):
            continue
        if re.fullmatch(r"\d+(\.\d+)*", compact):
            continue
        if re.search(r"[A-Za-z0-9]", compact):
            normalized.append(compact)
            continue
        if any(
            stop_fragment in compact
            for stop_fragment in (
                "用于",
                "目标",
                "内容",
                "模块",
                "后续",
                "基础",
                "结果",
                "整体",
                "质量",
                "任务",
                "报告",
            )
        ):
            continue
        if compact in GENERIC_TOPIC_TERMS:
            continue
        if any(fragment in compact for fragment in TOPIC_NOISE_GENERIC_FRAGMENTS):
            continue
        normalized.append(compact)
    return deduplicate_preserving_order(normalized)


@lru_cache(maxsize=32768)
def normalize_title_phrase(token: str) -> str:
    """Trim generic title suffixes while preserving the core subject phrase."""

    compact = token.strip()
    for prefix in ("基于", "面向"):
        if compact.startswith(prefix) and len(compact) > len(prefix) + 1:
            compact = compact[len(prefix) :]
    for suffix in TITLE_SUFFIXES:
        if compact.endswith(suffix) and len(compact) > len(suffix) + 1:
            compact = compact[: -len(suffix)]
            break
    return compact.strip()


def should_keep_supplemental_topic_term(token: str) -> bool:
    """Keep only stronger supplemental terms once core keywords are already present."""

    if re.search(r"[A-Za-z0-9]", token):
        return True
    if len(token) < 4:
        return False
    return token not in GENERIC_TOPIC_TERMS


def clean_action_phrase(phrase: str) -> str:
    """Trim context noise from action-like phrases extracted from the body."""

    compact = phrase.strip("，。！？；：,.!?;:()[]（）【】")
    for marker in ("负责", "可以"):
        if marker in compact:
            compact = compact.split(marker, 1)[-1]
    changed = True
    while changed:
        changed = False
        for prefix in ACTION_PREFIXES:
            if compact.startswith(prefix) and len(compact) > len(prefix) + 1:
                compact = compact[len(prefix) :]
                changed = True
                break
    compact = compact.lstrip("的与和及并可会将对把在从为")
    if "的" in compact:
        tail = compact.split("的")[-1]
        if len(tail) >= 4:
            compact = tail
    compact = compact.strip()
    if compact in GENERIC_TOPIC_TERMS:
        return ""
    if any(fragment in compact for fragment in ACTION_NOISE_FRAGMENTS):
        return ""
    return compact


def is_specific_action_phrase(phrase: str) -> bool:
    """Reject overly generic action phrases that are poor topic anchors."""

    if phrase in GENERIC_TOPIC_TERMS:
        return False
    if any(fragment in phrase for fragment in ACTION_NOISE_FRAGMENTS):
        return False
    if phrase.startswith(ACTION_VERBS):
        suffix = phrase[2:]
        return (
            suffix not in GENERIC_TOPIC_TERMS and suffix not in GENERIC_ANALYSIS_TERMS
        )
    if phrase.endswith(ACTION_VERBS):
        prefix = phrase[:-2]
        return (
            prefix not in GENERIC_TOPIC_TERMS and prefix not in GENERIC_ANALYSIS_TERMS
        )
    return True


def should_match_colloquial(
    phrase: str, sentence_text: str, rule: dict[str, object]
) -> bool:
    """Filter overly broad colloquial rules to reduce obvious false positives."""

    if len(phrase) == 1 and not bool(rule.get("allow_single_char", False)):
        return False
    if phrase == "特别" and any(
        token in sentence_text for token in ("特别是", "特别是在")
    ):
        return False
    if phrase == "然后" and any(
        token in sentence_text for token in ("然后进行", "然后对", "然后将")
    ):
        return False
    if phrase == "其实" and any(
        token in sentence_text for token in ("其实质", "其实际")
    ):
        return False
    return phrase in sentence_text


def build_colloquial_message(phrase: str, rule: dict[str, object]) -> str:
    """Build a colloquial issue message from rule config."""

    message = rule.get("message")
    if isinstance(message, str) and message:
        return message
    return f"检测到口语化表达“{phrase}”，可能不适合正式论文语境。"


def build_colloquial_suggestion(rule: dict[str, object]) -> str:
    """Build a colloquial issue suggestion from rule config."""

    suggestion = str(rule["suggestion"])
    replacements = rule.get("replacement_examples", [])
    if isinstance(replacements, list) and replacements:
        example_text = "、".join(str(item) for item in replacements)
        return f"{suggestion} 可参考：{example_text}。"
    return suggestion


def detect_punctuation_chinese(
    section: Section, paragraph_index: int, sentence_index: int, sentence_text: str
) -> list[Issue]:
    """Detect ASCII punctuation used in Chinese sentences."""

    return _detect_punctuation(
        PUNCTUATION_CHINESE, section, paragraph_index, sentence_index, sentence_text
    )


def detect_punctuation_english(
    section: Section, paragraph_index: int, sentence_index: int, sentence_text: str
) -> list[Issue]:
    """Detect Chinese punctuation used in English-like sentences."""

    return _detect_punctuation(
        PUNCTUATION_ENGLISH, section, paragraph_index, sentence_index, sentence_text
    )


def _detect_punctuation(
    lexicon: dict[str, dict[str, Any]],
    section: Section,
    paragraph_index: int,
    sentence_index: int,
    sentence_text: str,
) -> list[Issue]:
    """Build punctuation issues from one lexicon (shared by both detectors)."""

    return [
        build_issue(
            category="标点误用",
            rule_id=rule["rule_id"],
            severity=rule["severity"],
            message=rule["message"],
            suggestion=rule["suggestion"],
            section=section,
            paragraph_index=paragraph_index,
            sentence_index=sentence_index,
            matched_text=mark,
            excerpt=sentence_text,
        )
        for mark, rule in lexicon.items()
        if mark in sentence_text
    ]


def build_issue(
    *,
    category: str,
    rule_id: str,
    severity: str,
    message: str,
    suggestion: str,
    section: Section,
    paragraph_index: int,
    sentence_index: int,
    matched_text: str,
    excerpt: str,
) -> Issue:
    """Build an issue object with stable location metadata."""

    return Issue(
        category=category,
        rule_id=rule_id,
        severity=severity,
        message=message,
        suggestion=suggestion,
        section_identifier=section.identifier,
        section_title=section.title,
        paragraph_index=paragraph_index,
        sentence_index=sentence_index,
        matched_text=matched_text,
        excerpt=excerpt,
    )
