"""CLI entrypoint for thesisev."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from thesisev.analyzers import split_technology_stack
from thesisev.llm import (
    ENGINE_LOCAL,
    ENGINE_REMOTE,
    build_model_config,
    local_context_hint,
    resolve_runtime,
)
from thesisev.models import (
    EvaluationResult,
    Section,
    TechnologyStackItem,
    ThesisDocument,
)
from thesisev.parser import SUPPORTED_SOURCE_SUFFIXES
from thesisev.service import (
    evaluate_document,
    resolve_preset_files,
    structure_document,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""

    parser = argparse.ArgumentParser(
        prog="thesisev",
        description=(
            "Analyze a thesis file and produce a structure or evaluation report."
        ),
    )
    parser.add_argument("path", help="Path to a md or docx thesis file.")
    parser.add_argument(
        "--output",
        choices=("report", "structure"),
        default="report",
        help="Choose whether to output the evaluation report or the parsed structure.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON instead of the human-readable output.",
    )
    parser.add_argument(
        "--engine",
        choices=(ENGINE_LOCAL, ENGINE_REMOTE),
        default=ENGINE_LOCAL,
        help=(
            "Inference engine. 'local' (default) uses the on-host Ollama server "
            "so the thesis never leaves this machine; 'remote' calls the "
            "DeepSeek API and requires DEEPSEEK_API_KEY."
        ),
    )
    parser.add_argument(
        "--provider",
        default=None,
        help=(
            "LLM provider, overriding --engine. Defaults to the provider that "
            "backs the selected engine."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Explicit model name. If omitted, a provider-specific default is used.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature for LLM comment generation.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help=(
            "Maximum output tokens for generated commentary. "
            "If omitted, the provider's own default is used."
        ),
    )
    parser.add_argument(
        "--preset",
        choices=("thesis_tech",),
        default="thesis_tech",
        help="Built-in scoring preset. Currently only thesis_tech is supported.",
    )
    return parser


def main() -> int:
    """Run the CLI."""

    parser = build_parser()
    args = parser.parse_args()
    source = Path(args.path)
    if not source.exists():
        parser.error(f"file not found: {source}")
    if not source.is_file():
        parser.error(f"path is not a file: {source}")
    if source.suffix.lower() not in SUPPORTED_SOURCE_SUFFIXES:
        parser.error(
            f"unsupported file type: {source.suffix or 'unknown'}; "
            f"expected one of {', '.join(SUPPORTED_SOURCE_SUFFIXES)}"
        )
    if args.output == "structure":
        document = structure_document(source)
        if args.json:
            print(json.dumps(document.to_dict(), ensure_ascii=False, indent=2))
        else:
            print_structure(document)
        return 0

    rubric_filename, _format_filename = resolve_preset_files(args.preset)
    model_config = build_model_config(
        engine=args.engine,
        provider=args.provider,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    model_config, runtime_warning = resolve_runtime(model_config)
    if bool(runtime_warning):
        print(f"warning: {runtime_warning}", file=sys.stderr)
    result = evaluate_document(
        source,
        model_config=model_config,
        rubric_filename=rubric_filename,
    )
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        context_hint = local_context_hint(model_config)
        if context_hint is not None:
            print(f"note: {context_hint}", file=sys.stderr)
        print_report(result)
    return 0


def print_report(result: EvaluationResult) -> None:
    """Print a human-readable evaluation report."""

    print(f"Title: {result.document.title}")
    print(f"Source: {result.document.source_path}")
    print(f"Type: {result.document.source_type}")
    model_meta = result.metadata.get("model", {})
    engine_label = "本地" if model_meta.get("engine") == ENGINE_LOCAL else "远程"
    print(
        f"Engine: {engine_label} ({model_meta.get('provider', '-')}"
        f"/{model_meta.get('model', '-')})"
        f" available={model_meta.get('available', False)}"
        f" ({model_meta.get('availability', '-')})"
    )
    print(f"Score Source: {result.metadata.get('score_source', 'local')}")
    print(f"Comment Source: {result.metadata.get('comment_source', 'fallback')}")
    print()
    print("Statistics:")
    for item in result.statistics:
        print(f"- {item.label}: {item.value}")
    print()
    print("Keywords:")
    print(f"- {'、'.join(result.keywords) if result.keywords else 'None'}")
    print("Topic Keywords:")
    print(f"- {'、'.join(result.topic_keywords) if result.topic_keywords else 'None'}")
    print("Topic Relevance:")
    print(f"- {result.topic_relevance_ratio * 100:.1f}%")
    print()
    print("Technology Stack:")
    for line in build_technology_stack_lines(result.technology_details):
        print(line)
    print()
    print(f"Score: {result.score}")
    print("Content Evaluation:")
    print(result.comment)
    print("Comment Checks:")
    keyword_coverage = result.comment_checks.get("passes_keyword_coverage")
    print(f"- keyword_coverage: {'ok' if keyword_coverage else 'needs review'}")
    repeats_title = result.comment_checks.get("repeats_title")
    print(f"- title_repetition: {'ok' if not repeats_title else 'needs review'}")
    print()
    print("Format Issues:")
    if not result.issues:
        print("- None")
        return
    for issue in result.issues:
        print(
            f"- [{issue.category}] {issue.section_identifier} {issue.section_title} "
            f"(P{issue.paragraph_index}, S{issue.sentence_index}, "
            f"rule={issue.rule_id}): "
            f"{issue.message}\n"
            f"  Matched: {issue.matched_text}\n"
            f"  Suggestion: {issue.suggestion}\n"
            f"  Excerpt: {issue.excerpt}"
        )


def build_technology_stack_lines(
    technology_details: list[TechnologyStackItem],
) -> list[str]:
    """Build software and hardware technology-stack lines for the CLI."""

    grouped = split_technology_stack(technology_details)
    software = "、".join(grouped["software_technology_stack"]) or "无"
    hardware = "、".join(grouped["hardware_technology_stack"]) or "无"
    return [f"- 软件技术栈: {software}", f"- 硬件技术栈: {hardware}"]


def print_structure(document: ThesisDocument) -> None:
    """Print a human-readable structure report."""

    print(f"Title: {document.title}")
    print(f"Source: {document.source_path}")
    print(f"Type: {document.source_type}")
    print(f"Total Words: {document.total_word_count}")
    print(f"Paragraphs: {len(document.paragraphs)}")
    print(f"Sentences: {len(document.sentences)}")
    if document.paragraphs:
        relevant_paragraphs = sum(
            paragraph.topic_is_relevant for paragraph in document.paragraphs
        )
        total_paragraphs = len(document.paragraphs)
        print(f"Topic-Relevant Paragraphs: {relevant_paragraphs}/{total_paragraphs}")
    print()
    if document.front_matter:
        print("Front Matter:")
        print(document.front_matter)
        print()
    print("Section Tree:")
    for section in document.root_sections:
        print_section_tree(section)


def print_section_tree(section: Section, indent: int = 0) -> None:
    """Print a section and its children recursively."""

    prefix = "  " * indent
    ratio_display = f", doc_ratio={section.ratio * 100:.1f}%"
    if indent > 0:
        ratio_display += f", parent_ratio={section.parent_ratio * 100:.1f}%"
    print(
        f"{prefix}- [{section.identifier}] {section.title} "
        f"(L{section.level}, paragraphs={len(section.paragraphs)}, "
        f"words={section.word_count}, subtree={section.subtree_word_count}, "
        f"topic={section.topic_relevance_score * 100:.1f}%{ratio_display})"
    )
    for child in section.children:
        print_section_tree(child, indent + 1)


if __name__ == "__main__":
    sys.exit(main())
