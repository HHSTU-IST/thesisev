"""Regression tests for parser/CLI/resource-cache security fixes.

Covers H2 (DOCX style/nesting recursion), M17 (heading regex and unclosed
Mermaid fences), M18 (style-count cap), L12 (CLI suffix whitelist) and L13
(bounded resource caches with an explicit invalidation entry point).
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zipfile import ZipFile

import pytest

from thesisev import analyzers, cli, parser, resources

_XML_HEADER = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
_CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_DOC_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_PKG_REL_TYPE = "application/vnd.openxmlformats-package.relationships+xml"
_DOC_CT = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
)
_STYLES_CT = "application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"

_CONTENT_TYPES = (
    _XML_HEADER
    + f'<Types xmlns="{_CT_NS}">\n'
    + f'<Default Extension="rels" ContentType="{_PKG_REL_TYPE}"/>\n'
    + '<Default Extension="xml" ContentType="application/xml"/>\n'
    + f'<Override PartName="/word/document.xml" ContentType="{_DOC_CT}"/>\n'
    + f'<Override PartName="/word/styles.xml" ContentType="{_STYLES_CT}"/>\n'
    + "</Types>"
)
_PACKAGE_RELS = (
    _XML_HEADER
    + f'<Relationships xmlns="{_REL_NS}">\n'
    + '<Relationship Id="rId1" '
    + f'Type="{_DOC_REL_NS}/officeDocument" Target="word/document.xml"/>\n'
    + "</Relationships>"
)
_DOCUMENT_RELS = (
    _XML_HEADER
    + f'<Relationships xmlns="{_REL_NS}">\n'
    + f'<Relationship Id="rId1" Type="{_DOC_REL_NS}/styles" Target="styles.xml"/>\n'
    + "</Relationships>"
)
_DOCUMENT_XML = (
    _XML_HEADER
    + f'<w:document xmlns:w="{_W_NS}">\n'
    + "<w:body><w:p><w:r><w:t>正文</w:t></w:r></w:p></w:body>\n"
    + "</w:document>"
)


def _write_minimal_docx(path: Path, styles_xml: str) -> None:
    """Write a minimal but python-docx-loadable DOCX with a custom styles part."""

    with ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", _CONTENT_TYPES)
        archive.writestr("_rels/.rels", _PACKAGE_RELS)
        archive.writestr("word/_rels/document.xml.rels", _DOCUMENT_RELS)
        archive.writestr("word/document.xml", _DOCUMENT_XML)
        archive.writestr("word/styles.xml", styles_xml)


def _styles_xml(style_entries: str) -> str:
    return _XML_HEADER + f'<w:styles xmlns:w="{_W_NS}">' + style_entries + "</w:styles>"


def test_cyclic_docx_styles_raise_value_error(tmp_path: Path) -> None:
    """A cyclic basedOn chain must fail cleanly, never with RecursionError."""

    styles = _styles_xml(
        '<w:style w:type="paragraph" w:styleId="A"><w:name w:val="A"/>'
        '<w:basedOn w:val="B"/></w:style>'
        '<w:style w:type="paragraph" w:styleId="B"><w:name w:val="B"/>'
        '<w:basedOn w:val="A"/></w:style>'
    )
    path = tmp_path / "cyclic.docx"
    _write_minimal_docx(path, styles)

    document = parser.open_docx_document(path)
    with pytest.raises(ValueError, match="cyclic DOCX style inheritance"):
        parser.build_docx_style_map(document)
    with pytest.raises(ValueError, match="cyclic DOCX style inheritance"):
        parser.load_document(path)


def test_self_referential_style_snapshot_raises_value_error() -> None:
    """Direct snapshot resolution is guarded too, not just map building."""

    style_map = {"A": {"based_on": "A"}}
    with pytest.raises(ValueError, match="cyclic DOCX style inheritance"):
        parser.resolve_docx_style_map(style_map)
    with pytest.raises(ValueError, match="cyclic DOCX style inheritance"):
        parser.resolve_docx_style_snapshot("A", style_map)


def test_style_inheritance_depth_limit_raises_value_error() -> None:
    """A long acyclic chain is rejected instead of exhausting the stack."""

    style_map: dict[str, dict[str, Any]] = {
        f"S{index}": {"based_on": f"S{index + 1}"} for index in range(60)
    }
    style_map["S60"] = {}
    with pytest.raises(ValueError, match="too deep"):
        parser.resolve_docx_style_map(style_map)
    with pytest.raises(ValueError, match="too deep"):
        parser.resolve_docx_style_snapshot("S0", style_map)


def test_normal_style_inheritance_result_is_unchanged() -> None:
    """Legal basedOn chains still inherit properties as before."""

    style_map = {
        "A": {"based_on": "B", "font_name": "宋体"},
        "B": {"based_on": "Normal", "font_size_pt": 12.0},
        "Normal": {"name": "Normal", "bold": False},
    }
    resolved = parser.resolve_docx_style_map(style_map)
    assert resolved["A"]["font_name"] == "宋体"
    assert resolved["A"]["font_size_pt"] == 12.0
    assert resolved["A"]["bold"] is False
    assert parser.resolve_docx_style_snapshot("A", style_map)["font_size_pt"] == 12.0


def test_deeply_nested_tables_are_truncated() -> None:
    """Excessive table nesting yields a marker instead of recursing forever."""

    table: Any = SimpleNamespace(
        rows=[
            SimpleNamespace(
                cells=[
                    SimpleNamespace(
                        paragraphs=[SimpleNamespace(text="深层内容")], tables=[]
                    )
                ]
            )
        ]
    )
    for _ in range(parser.MAX_NESTED_TABLE_DEPTH + 2):
        table = SimpleNamespace(
            rows=[
                SimpleNamespace(cells=[SimpleNamespace(paragraphs=[], tables=[table])])
            ]
        )
    document = SimpleNamespace(paragraphs=[], tables=[table])

    text = parser.read_docx_text_from_document(document)
    assert "深层内容" not in text
    assert "已截断" in text
    assert len(list(parser.iter_docx_nested_tables(table))) <= (
        parser.MAX_NESTED_TABLE_DEPTH
    )


def test_roman_heading_requires_uppercase_and_word_boundary() -> None:
    """An English word followed by a colon is no longer a section heading."""

    assert parser.match_section_heading("civil: 概述") is None
    assert parser.match_section_heading("x. note") is None
    assert parser.match_section_heading("I. 引言") is not None
    assert parser.match_section_heading("IV.2 设计") is not None


def test_unclosed_mermaid_fence_is_not_checked_as_prose(tmp_path: Path) -> None:
    """Everything after an unclosed mermaid fence stays code, not prose."""

    markdown = (
        "论文标题\n"
        "# 1 引言\n"
        "正文内容。\n\n"
        "```mermaid\n"
        "graph TD;\n"
        "A-->B; 口语化表达，还有这个;\n"
        "2. 假章节: 内容\n"
    )
    path = tmp_path / "thesis.md"
    path.write_text(markdown, encoding="utf-8")

    document = parser.load_document(path)
    assert [section.title for section in document.sections] == ["引言"]
    code_paragraphs = [p for p in document.paragraphs if p.is_mermaid_code]
    assert code_paragraphs
    assert all(not paragraph.sentences for paragraph in code_paragraphs)
    prose = "\n".join(p.text for p in document.paragraphs if not p.is_mermaid_code)
    assert "口语化表达" not in prose

    issues = analyzers.detect_issue_groups(document)
    assert not [issue for issue in issues.all_issues if "口语化表达" in issue.excerpt]


def test_excessive_docx_styles_are_rejected(tmp_path: Path) -> None:
    """A styles part with more than the cap of styles is refused."""

    entries = "".join(
        f'<w:style w:type="paragraph" w:styleId="S{index}">'
        f'<w:name w:val="S{index}"/></w:style>'
        for index in range(parser.MAX_DOCX_STYLE_COUNT + 8)
    )
    path = tmp_path / "many_styles.docx"
    _write_minimal_docx(path, _styles_xml(entries))

    with pytest.raises(ValueError, match="too many styles"):
        parser.load_document(path)


def test_cli_rejects_unsupported_suffix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A .txt path produces a friendly argparse error, not a traceback."""

    source = tmp_path / "thesis.txt"
    source.write_text("正文", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["thesisev", str(source), "--output", "structure"])

    with pytest.raises(SystemExit) as exc_info:
        cli.main()
    assert exc_info.value.code == 2
    error = capsys.readouterr().err
    assert "unsupported file type" in error
    assert ".md" in error and ".docx" in error


def test_cli_suffix_check_is_case_insensitive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Uppercase suffixes pass the whitelist and reach the parser."""

    class _ReachedParser(Exception):
        pass

    def _fake_structure(source: Path) -> None:
        raise _ReachedParser(source.suffix)

    source = tmp_path / "thesis.DOCX"
    source.write_bytes(b"placeholder")
    monkeypatch.setattr(sys, "argv", ["thesisev", str(source), "--output", "structure"])
    monkeypatch.setattr(cli, "structure_document", _fake_structure)

    with pytest.raises(_ReachedParser) as exc_info:
        cli.main()
    assert exc_info.value.args[0] == ".DOCX"


def test_resource_json_cache_is_bounded() -> None:
    """The JSON loader uses a bounded LRU cache, not an unbounded cache."""

    info = resources._load_json_at_path.cache_info()
    assert info.maxsize is not None
    assert 0 < info.maxsize <= 64


def test_clear_resource_caches_refreshes_analyzer_lexicons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The public clear entry point drops cached payloads and reloads lexicons."""

    config_dir = tmp_path / "config"
    config_dir.mkdir()
    payload = copy.deepcopy(resources.load_json_resource("lexicons.json"))
    payload["stopwords"] = [*payload["stopwords"], "哨兵词"]
    (config_dir / "lexicons.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )

    original_config_dir = resources.config_dir
    try:
        monkeypatch.setattr(resources, "config_dir", lambda: config_dir)
        resources.clear_resource_caches()
        assert "哨兵词" in analyzers.STOPWORDS
        assert "哨兵词" in analyzers.LEXICONS["stopwords"]
        assert resources._load_json_at_path.cache_info().currsize == 1
    finally:
        monkeypatch.setattr(resources, "config_dir", original_config_dir)
        resources.clear_resource_caches()

    assert "哨兵词" not in analyzers.STOPWORDS
