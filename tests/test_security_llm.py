"""LLM 链路安全回归（M7/M11/M12/L3-L5/L10/L11）。

这些用例锁定的是「元数据不能撒谎」和「凭据不能串台」两类行为：深度复核
失败必须降级为与不启用一致的结果；远程 provider 缺 key 时不得借用 SDK 的
OPENAI_API_KEY；落盘元数据不得包含 URL 中的 userinfo。
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from tests.conftest import build_section, build_thesis_document
from thesisev import llm as llm_module
from thesisev.commentary import generate_comment, reinforce_keyword_coverage
from thesisev.deep_review import run_deep_review, run_deep_review_with_status
from thesisev.llm import (
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    ENGINE_LOCAL,
    OLLAMA_PLACEHOLDER_API_KEY,
    RETIRED_DEEPSEEK_MODELS,
    ModelConfig,
    ProviderSettings,
    build_model_config,
    create_chat_model,
    create_ollama_chat_model,
)
from thesisev.logic_review import (
    _collect_metric_claims,
    _detect_conflicting_metric_claims,
)
from thesisev.models import EvaluationResult
from thesisev.service import evaluate_document


class _FakeScoreReport:
    """Minimal score-report double for pipeline-level tests."""

    score = 88
    score_source = "local"

    def to_dict(self) -> dict[str, Any]:
        return {}


def _stub_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace document loading, scoring and commenting with local stubs."""

    monkeypatch.setattr(
        "thesisev.service.load_document", lambda path: build_thesis_document()
    )
    monkeypatch.setattr(
        "thesisev.service.calculate_score_report", lambda **kwargs: _FakeScoreReport()
    )
    monkeypatch.setattr(
        "thesisev.service.generate_comment",
        lambda **kwargs: ("本地评语。", {"passes_keyword_coverage": True}, "local"),
    )


def _capturing_chat_model(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, Any]]:
    """Swap the SDK client for a spy that records its constructor kwargs."""

    captured: list[dict[str, Any]] = []

    def spy(**kwargs: Any) -> Any:
        captured.append(kwargs)
        return object()

    monkeypatch.setattr(llm_module, "ChatOpenAI", spy)
    return captured


# --- M7: failed deep review must not be reported as LLM -------------------------


def test_m7_failed_deep_review_matches_disabled_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 500 from the model degrades to exactly the no-deep-review result."""

    _stub_pipeline(monkeypatch)

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("model returned 500")

    monkeypatch.setattr("thesisev.deep_review.invoke_chat_model_with_retry", boom)

    def evaluate(available: bool) -> EvaluationResult:
        config = ModelConfig(provider="ollama")
        config.runtime_reachable = available
        return evaluate_document("thesis.md", model_config=config)

    failed = evaluate(True)
    disabled = evaluate(False)

    assert failed.metadata["deep_review"]["source"] == "failed"
    assert failed.metadata["evaluation_roles"]["logic_deep_review"] == "failed"
    assert failed.metadata["deep_review"]["added_count"] == 0
    assert disabled.metadata["deep_review"]["source"] == "skipped"
    assert disabled.metadata["evaluation_roles"]["logic_deep_review"] == "skipped"
    assert failed.issues == disabled.issues
    assert failed.score == disabled.score


def test_m7_successful_deep_review_is_reported_as_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a model that actually answered may claim the ``llm`` source."""

    _stub_pipeline(monkeypatch)
    finding = {
        "type": "logic",
        "severity": "low",
        "message": "LLM 发现的独有论证断点",
        "suggestion": "补充证据",
        "section": "",
    }

    class FakeModel:
        def invoke(self, messages: list[Any]) -> Any:
            return SimpleNamespace(
                content=json.dumps({"findings": [finding]}, ensure_ascii=False)
            )

    monkeypatch.setattr(
        "thesisev.deep_review.create_chat_model", lambda config: FakeModel()
    )
    config = ModelConfig(provider="ollama")
    config.runtime_reachable = True
    result = evaluate_document("thesis.md", model_config=config)

    assert result.metadata["deep_review"]["source"] == "llm"
    assert result.metadata["deep_review"]["added_count"] == 1
    assert result.metadata["evaluation_roles"]["logic_deep_review"] == "llm"
    assert any(issue.rule_id == "llm_logic" for issue in result.issues)


# --- M11: a remote key must never fall back to OPENAI_API_KEY -------------------


def test_m11_missing_remote_key_never_uses_openai_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SDK's OPENAI_API_KEY fallback must not feed a DeepSeek endpoint."""

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-canary-openai-only")
    monkeypatch.setitem(
        llm_module.PROVIDER_SETTINGS,
        "deepseek",
        ProviderSettings(
            api_key_env="DEEPSEEK_API_KEY",
            base_url=llm_module.DEFAULT_DEEPSEEK_BASE_URL,
        ),
    )
    captured = _capturing_chat_model(monkeypatch)

    config = build_model_config(provider="deepseek")
    assert config.api_key is None
    assert config.is_available() is False
    with pytest.raises(ValueError, match="API key"):
        create_chat_model(config)
    assert captured == []


def test_m11_local_placeholder_key_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ollama still gets its placeholder, not an ambient OpenAI credential."""

    monkeypatch.setenv("OPENAI_API_KEY", "sk-canary-openai-only")
    captured = _capturing_chat_model(monkeypatch)

    create_ollama_chat_model(ModelConfig(provider="ollama"))

    assert len(captured) == 1
    assert captured[0]["api_key"] == OLLAMA_PLACEHOLDER_API_KEY
    assert "sk-canary-openai-only" not in json.dumps(captured, ensure_ascii=False)


# --- M12: persisted base URLs must not carry userinfo ---------------------------


def test_m12_metadata_redacts_url_userinfo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``user:pass@host`` base URL must be stripped before persistence."""

    monkeypatch.setitem(
        llm_module.PROVIDER_SETTINGS,
        "deepseek",
        ProviderSettings(
            api_key_env="DEEPSEEK_API_KEY",
            base_url=llm_module.DEFAULT_DEEPSEEK_BASE_URL,
            base_url_env="SECURITY_TEST_DEEPSEEK_BASE_URL",
        ),
    )
    monkeypatch.setenv(
        "SECURITY_TEST_DEEPSEEK_BASE_URL",
        "https://svc-user:svc-pass@api.deepseek.com/v1",
    )
    config = ModelConfig(provider="deepseek", model="deepseek-flash")

    metadata = config.to_metadata()
    assert metadata["base_url"] == "https://api.deepseek.com/v1"
    serialized = json.dumps(metadata, ensure_ascii=False)
    assert "svc-user" not in serialized
    assert "svc-pass" not in serialized

    monkeypatch.setenv("SECURITY_TEST_DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    assert config.to_metadata()["base_url"] == "https://api.deepseek.com/v1"


# --- L3: keyword reinforcement must work on LLM prose --------------------------


def test_l3_keyword_reinforcement_has_no_template_phrase_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Coverage checks must pass even when the reply lacks ``等内容展开``."""

    monkeypatch.setattr(
        "thesisev.commentary.generate_comment_with_llm",
        lambda **kwargs: ("这段评语不含模板短语，也未提到关键词。", "llm"),
    )
    comment, checks, source = generate_comment(
        title="",
        keywords=["目标检测", "边缘计算"],
        technology_details=[],
        topic_keywords=[],
        topic_relevance_ratio=0.5,
        root_sections=[],
    )

    assert source == "llm"
    assert checks["passes_keyword_coverage"] is True
    assert comment.startswith("关键词覆盖：目标检测、边缘计算。")
    assert "等内容展开" not in comment
    assert reinforce_keyword_coverage("原文。", []) == "原文。"


# --- L4: a non-positive finding budget returns nothing --------------------------


def test_l4_zero_max_findings_returns_empty_without_calling_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``max_findings=0`` must not append a finding before breaking."""

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the model must not be called for a zero budget")

    monkeypatch.setattr("thesisev.deep_review.create_chat_model", forbidden)
    config = ModelConfig(provider="ollama")
    config.runtime_reachable = True
    assert config.is_available()

    assert (
        run_deep_review(
            document=build_thesis_document(), model_config=config, max_findings=0
        )
        == []
    )
    assert run_deep_review_with_status(
        document=build_thesis_document(), model_config=config, max_findings=0
    ) == ([], "skipped")


# --- L5: four-digit metric values must survive parsing --------------------------


def test_l5_four_digit_metric_is_not_truncated() -> None:
    """``设备内存 1024MB`` must not be recorded as ``设备内存 102MB``."""

    sections = [
        build_section("1 方案", "设备内存 1024MB。推理时延 12.5ms。"),
        build_section("2 实验", "设备内存 102MB。推理时延 13ms。"),
    ]
    values = [claim["value"] for claim in _collect_metric_claims(sections)]

    assert "1024MB" in values
    assert "102MB" in values
    assert "12.5ms" in values
    assert "102" not in values

    issues = _detect_conflicting_metric_claims(sections)
    assert any(
        "1024MB" in issue.message and "102MB" in issue.message for issue in issues
    )


# --- L10: retired DeepSeek aliases are rejected ---------------------------------


@pytest.mark.parametrize("alias", sorted(RETIRED_DEEPSEEK_MODELS))
def test_l10_retired_deepseek_alias_is_rejected(alias: str) -> None:
    """A stopped alias must fail fast instead of going out on the wire."""

    with pytest.raises(ValueError, match="retired DeepSeek alias"):
        build_model_config(provider="deepseek", model=alias)
    with pytest.raises(ValueError, match="retired DeepSeek alias"):
        build_model_config(engine="remote", model=alias.upper())

    assert (
        build_model_config(provider="deepseek", model="deepseek-flash").model
        == "deepseek-flash"
    )


# --- L11: blank CLI values fall back to defaults --------------------------------


def test_l11_blank_provider_and_model_fall_back_to_defaults() -> None:
    """Whitespace-only overrides must not create an empty provider/model."""

    config = build_model_config(provider="   ", model="  \t ")
    assert config.provider == DEFAULT_PROVIDER == "ollama"
    assert config.model == DEFAULT_MODEL == "qwen3:8b"
    assert config.engine == ENGINE_LOCAL

    remote = build_model_config(provider=" DEEPSEEK ", model="   ")
    assert remote.provider == "deepseek"
    assert remote.model == "deepseek-flash"
