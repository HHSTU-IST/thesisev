"""LangChain model configuration for thesis evaluation commentary.

Two **engines** are supported, and the engine is derived from the selected
provider:

``local`` (default, provider ``ollama``)
    An Ollama server on this host, reached through its OpenAI-compatible
    endpoint.  The thesis never leaves the machine, and the scoring model is
    pinned to one weight version, so scores stay comparable across runs.

``remote`` (provider ``deepseek``)
    DeepSeek's hosted API.  Higher scoring quality on subjective rubric items,
    at the cost of uploading the document to a third party and of a model alias
    that can be re-pointed without notice.

Because the engine is derived, ``--provider deepseek`` and ``--engine remote``
are equivalent; :func:`build_model_config` maps an engine name onto its
provider.  Both engines share the same LangChain call path, so switching only
changes the endpoint and the request body, and neither needs an extra
dependency.

Every provider's defaults -- default model, base URL, output-token budget,
locality, placeholder key and the provider-specific ``extra_body`` builder --
live in one :data:`PROVIDER_SPECS` table.  Adding a provider means adding a
single :class:`ProviderSpec` entry; no dispatch ``if``/``elif`` chain has to be
edited.
"""

from __future__ import annotations

import json
import logging
import os
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_openai import ChatOpenAI

from thesisev.paths import config_dir
from thesisev.settings import get_int

logger = logging.getLogger(__name__)

ENGINE_LOCAL = "local"
ENGINE_REMOTE = "remote"

#: Provider selected for each engine when the caller names only an engine.
ENGINE_PROVIDERS: dict[str, str] = {
    ENGINE_LOCAL: "ollama",
    ENGINE_REMOTE: "deepseek",
}

DEFAULT_ENGINE = ENGINE_LOCAL
DEFAULT_PROVIDER = ENGINE_PROVIDERS[DEFAULT_ENGINE]
DEFAULT_MODEL = "qwen3:8b"

#: Ollama ignores the API key, but the OpenAI client refuses to build without
#: one, so a placeholder is supplied for the local engine.
OLLAMA_PLACEHOLDER_API_KEY = "ollama"

#: ``langchain-openai`` unconditionally rewrites the ``max_tokens`` keyword to
#: ``max_completion_tokens``, a name neither DeepSeek nor Ollama documents, so
#: the limit has to be repeated in ``extra_body`` to reach the wire.
#:
#: The budget must clear the largest JSON this pipeline asks for.  Both prompts
#: carry prose ``evidence`` / ``deductions`` / ``suggestions``: a 20-point rubric
#: item measured ~700 output tokens, and the deep review asks for up to six
#: findings.  A budget that is too small does not fail loudly -- the provider
#: stops at ``finish_reason=length``, the JSON ends mid-string, and the caller
#: silently degrades to the local rules, so the ``400`` default that used to sit
#: here cost the score items *and* the whole deep review without a visible
#: error.  Providers without an explicit budget fall back to this floor.
#: Tunable via ``[llm] fallback_max_tokens`` in ``config/settings.toml``.
FALLBACK_MAX_TOKENS = get_int("llm", "fallback_max_tokens")

#: DeepSeek retired the ``deepseek-chat`` / ``deepseek-reasoner`` aliases on
#: 2026-07-24; requests to them now fail with an HTTP error.  The documented
#: model IDs are ``deepseek-flash`` and ``deepseek-v4-pro``.  There is no
#: published old-to-new mapping, so :func:`build_model_config` rejects a
#: retired alias instead of silently substituting a different model.
RETIRED_DEEPSEEK_MODELS = frozenset({"deepseek-chat", "deepseek-reasoner"})

#: Ollama's OpenAI-compatible route drops an unknown ``num_ctx`` key while
#: decoding, so the context window can only be raised server-side.  A 12 GiB
#: card falls in the ``< 24 GiB`` tier, whose default is 4096 tokens -- close
#: enough to this pipeline's prompt size that overflow silently discards the
#: *front* of the conversation, system prompt included.
#: Tunable via ``[llm] min_recommended_local_context`` in ``config/settings.toml``.
MIN_RECOMMENDED_LOCAL_CONTEXT = get_int("llm", "min_recommended_local_context")
LOCAL_CONTEXT_ENV = "OLLAMA_CONTEXT_LENGTH"


def _read_env(name: str | None) -> str | None:
    """Read a non-empty environment variable, if a name was configured."""

    if name is None:
        return None
    return os.getenv(name) or None


def _as_optional_str(value: object) -> str | None:
    """Coerce a TOML value to a stripped string, or ``None`` when empty."""

    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _redact_url_userinfo(url: str | None) -> str | None:
    """Remove ``user:pass@`` from a URL before it is written to metadata.

    A base URL is persisted in ``data/history.json``; keeping embedded
    credentials there would leak them to every later reader.  URLs without
    userinfo are returned byte-for-byte unchanged.
    """

    if not url or "@" not in url:
        return url
    parts = urllib.parse.urlsplit(url)
    if "@" not in parts.netloc:
        return url
    return urllib.parse.urlunsplit(
        (
            parts.scheme,
            parts.netloc.rpartition("@")[2],
            parts.path,
            parts.query,
            parts.fragment,
        )
    )


@dataclass(frozen=True, slots=True)
class ProviderSettings:
    """Credential and endpoint settings declared for one provider.

    ``api_key_env`` / ``base_url_env`` name environment variables and win when
    they are set; ``api_key`` / ``base_url`` hold literal values so a local run
    can be configured without exporting anything.
    """

    api_key_env: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    base_url_env: str | None = None

    def resolve_api_key(self) -> str | None:
        """Return the credential value, preferring the environment variable."""

        from_env = _read_env(self.api_key_env)
        if from_env is not None:
            return from_env
        return self.api_key

    def resolve_base_url(self, default: str | None = None) -> str | None:
        """Return the endpoint base URL, preferring the environment variable."""

        from_env = _read_env(self.base_url_env)
        if from_env is not None:
            return from_env
        return self.base_url or default


def build_deepseek_extra_body(max_tokens: int) -> dict[str, Any]:
    """Build the DeepSeek-specific top-level request fields.

    ``extra_body`` is merged into the top-level JSON body by the OpenAI SDK,
    which is the only route to DeepSeek's own ``thinking`` switch.  Thinking is
    disabled because it is enabled by default, and the chain of thought would
    otherwise consume the token budget and pollute the JSON reply.
    """

    return {"thinking": {"type": "disabled"}, "max_tokens": max_tokens}


def build_ollama_extra_body(max_tokens: int) -> dict[str, Any]:
    """Build the Ollama-specific top-level request fields.

    ``reasoning_effort`` is the OpenAI-compatible route to Ollama's thinking
    switch; ``"none"`` requests no thinking output.  Qwen3 runs with thinking
    enabled by default in Ollama, and the trace would otherwise eat the token
    budget and leave ``content`` empty.  The native ``think`` field is not
    accepted on this route -- only the Responses API exposes it.
    """

    return {"reasoning_effort": "none", "max_tokens": max_tokens}


@dataclass(frozen=True, slots=True)
class ProviderSpec:
    """All built-in defaults for one provider, in a single place.

    ``extra_body_builder`` is ``None`` for providers reached through the
    generic :func:`init_chat_model` path rather than the OpenAI-compatible
    client; those providers still get their default model and locality from
    this record, so adding one never touches a dispatch chain.
    """

    default_model: str
    base_url: str | None
    max_tokens: int
    is_local: bool
    placeholder_api_key: str | None = None
    extra_body_builder: Callable[[int], dict[str, Any]] | None = None


#: Single source of truth for provider defaults.  Add a provider by adding an
#: entry here -- ``LOCAL_PROVIDERS``, the base-URL / model / budget tables and
#: :func:`create_chat_model` all derive from it.
PROVIDER_SPECS: dict[str, ProviderSpec] = {
    "ollama": ProviderSpec(
        default_model=DEFAULT_MODEL,
        base_url="http://127.0.0.1:11434/v1",
        max_tokens=1024,
        is_local=True,
        placeholder_api_key=OLLAMA_PLACEHOLDER_API_KEY,
        extra_body_builder=build_ollama_extra_body,
    ),
    "deepseek": ProviderSpec(
        default_model="deepseek-flash",
        base_url="https://api.deepseek.com",
        max_tokens=2048,
        is_local=False,
        extra_body_builder=build_deepseek_extra_body,
    ),
    "openai": ProviderSpec(
        default_model="gpt-4o-mini",
        base_url=None,
        max_tokens=FALLBACK_MAX_TOKENS,
        is_local=False,
    ),
    "anthropic": ProviderSpec(
        default_model="claude-3-5-haiku-latest",
        base_url=None,
        max_tokens=FALLBACK_MAX_TOKENS,
        is_local=False,
    ),
}

#: Providers served from this host.  They need no credential, so they count as
#: available as soon as their runtime is reachable.
LOCAL_PROVIDERS = frozenset(
    name for name, spec in PROVIDER_SPECS.items() if spec.is_local
)

#: Derived convenience views, kept for callers and introspection.
DEFAULT_BASE_URLS: dict[str, str] = {
    name: spec.base_url
    for name, spec in PROVIDER_SPECS.items()
    if spec.base_url is not None
}
DEFAULT_DEEPSEEK_BASE_URL = DEFAULT_BASE_URLS["deepseek"]
DEFAULT_OLLAMA_BASE_URL = DEFAULT_BASE_URLS["ollama"]
DEFAULT_MAX_TOKENS: dict[str, int] = {
    name: spec.max_tokens for name, spec in PROVIDER_SPECS.items()
}


@dataclass(frozen=True, slots=True)
class LocalRuntimeProbe:
    """Outcome of a reachability probe against a local inference server."""

    reachable: bool
    model_installed: bool | None
    models: tuple[str, ...]
    detail: str
    #: Effective context window of the configured model when the server
    #: already holds it in memory, otherwise ``None``.  Only Ollama exposes
    #: this (via its native ``/api/ps``); other OpenAI-compatible servers
    #: leave it unset.
    context_length: int | None = None


@dataclass(slots=True)
class ModelConfig:
    """Runtime model configuration used by the evaluation pipeline."""

    provider: str = DEFAULT_PROVIDER
    model: str = DEFAULT_MODEL
    temperature: float = 0.2

    #: Explicit output-token override.  ``None`` -- the default -- resolves to
    #: the provider's own budget through :attr:`output_tokens`, so a config
    #: built here directly and one built by :func:`build_model_config` cannot
    #: drift apart on the budget.
    max_tokens: int | None = None
    timeout: int = 60

    #: Result of :func:`probe_local_runtime` for a local engine.  ``None``
    #: means the runtime was never probed.  ``False`` forces the deterministic
    #: degradation path so a stopped server costs no retry backoff.
    runtime_reachable: bool | None = None

    #: Effective context window reported by the local server for an
    #: already-loaded model.  ``None`` means it could not be observed, which
    #: is not an error -- the window may simply be fine, or the server may not
    #: be Ollama.
    local_context_window: int | None = None

    @property
    def output_tokens(self) -> int:
        """Return the output-token budget actually sent to the provider."""

        if self.max_tokens is not None:
            return self.max_tokens
        return default_max_tokens_for_provider(self.provider)

    @property
    def engine(self) -> str:
        """Return the engine this provider belongs to."""

        return ENGINE_LOCAL if self.is_local else ENGINE_REMOTE

    @property
    def is_local(self) -> bool:
        """Whether this provider is served from this host.

        Consulted live from :data:`PROVIDER_SPECS` so a newly registered
        provider is reflected without rebuilding an import-time snapshot.
        """

        spec = PROVIDER_SPECS.get(self.provider)
        return bool(spec and spec.is_local)

    @property
    def requires_credential(self) -> bool:
        """Whether this provider cannot run without an API key."""

        return not self.is_local

    @property
    def settings(self) -> ProviderSettings:
        """Return the provider settings declared in ``provider_env.toml``."""

        return PROVIDER_SETTINGS.get(self.provider, ProviderSettings())

    @property
    def api_key(self) -> str | None:
        """Return the resolved credential value, or ``None`` when unneeded."""

        if self.is_local:
            return None
        return self.settings.resolve_api_key()

    @property
    def base_url(self) -> str | None:
        """Return the resolved endpoint base URL for the configured provider."""

        spec = PROVIDER_SPECS.get(self.provider)
        fallback = spec.base_url if spec is not None else None
        resolved = self.settings.resolve_base_url(fallback)
        if resolved is not None:
            return resolved
        return fallback

    @property
    def credential_source(self) -> str | None:
        """Describe where the credential came from without exposing its value."""

        if self.is_local:
            return "not-required"
        settings = self.settings
        if _read_env(settings.api_key_env) is not None:
            return f"env:{settings.api_key_env}"
        if bool(settings.api_key):
            return "config"
        return None

    def is_available(self) -> bool:
        """Whether the configured model can actually answer requests.

        A local engine needs no credential and therefore counts as available;
        the runtime probe is what can demote it, so callers must run
        :func:`resolve_runtime` before relying on this for a local engine.
        """

        if self.runtime_reachable is False:
            return False
        if not self.requires_credential:
            return True
        return bool(self.api_key)

    def availability(self) -> str:
        """Return a short, non-secret reason for the availability verdict."""

        if self.runtime_reachable is False:
            return "runtime_unreachable"
        if not self.requires_credential:
            return "credential_not_required"
        if bool(self.api_key):
            return f"credential:{self.credential_source}"
        return "credential_missing"

    def context_window_adequate(self) -> bool | None:
        """Whether the observed local context window meets the floor.

        ``None`` when the window was not observed -- which is not a failure,
        only an absence of information.  The check lives here so the floor is
        never duplicated in the frontend.
        """

        if self.local_context_window is None:
            return None
        return self.local_context_window >= MIN_RECOMMENDED_LOCAL_CONTEXT

    def to_metadata(self) -> dict[str, Any]:
        """Serialize model configuration for result metadata.

        The credential value is deliberately never included: this metadata is
        persisted into ``data/history.json`` alongside every review.
        """

        return {
            "engine": self.engine,
            "provider": self.provider,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.output_tokens,
            "timeout": self.timeout,
            "base_url": _redact_url_userinfo(self.base_url),
            "requires_credential": self.requires_credential,
            "credential_source": self.credential_source,
            "available": self.is_available(),
            "availability": self.availability(),
            "context_window": self.local_context_window,
            "context_window_adequate": self.context_window_adequate(),
        }


def build_model_config(
    *,
    engine: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int | None = None,
    timeout: int = 60,
) -> ModelConfig:
    """Build a model config from CLI, API or UI inputs.

    ``provider`` wins over ``engine`` because the engine is derived from the
    provider; ``engine`` exists so a caller can switch modes without knowing
    which provider backs each one.  ``max_tokens=None`` selects the provider's
    own default.  Blank (whitespace-only) ``provider`` / ``model`` values count
    as unset and fall back to the engine / provider defaults.  A retired
    DeepSeek alias is rejected rather than sent to an API that no longer
    accepts it.
    """

    resolved_provider = (
        (_as_optional_str(provider) or _provider_for_engine(engine)).strip().lower()
    )
    resolved_model = (
        _as_optional_str(model) or default_model_for_provider(resolved_provider)
    ).strip()
    if (
        resolved_provider == "deepseek"
        and resolved_model.lower() in RETIRED_DEEPSEEK_MODELS
    ):
        msg = (
            f"model {resolved_model!r} is a retired DeepSeek alias; "
            "use 'deepseek-flash' or 'deepseek-v4-pro'"
        )
        raise ValueError(msg)
    return ModelConfig(
        provider=resolved_provider,
        model=resolved_model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    )


def _provider_for_engine(engine: str | None) -> str:
    """Map an engine name onto its provider, defaulting to the local engine."""

    normalized = (engine or DEFAULT_ENGINE).strip().lower()
    return ENGINE_PROVIDERS.get(normalized, ENGINE_PROVIDERS[DEFAULT_ENGINE])


def default_model_for_provider(provider: str) -> str:
    """Return the default model name recorded for a provider in the spec table.

    Unknown providers fall back to using the provider name as the model name,
    mirroring the previous inline mapping's ``.get(provider, provider)``.
    """

    spec = PROVIDER_SPECS.get(provider)
    return spec.default_model if spec is not None else provider


def default_max_tokens_for_provider(provider: str) -> int:
    """Return the output-token budget recorded for a provider in the spec table."""

    spec = PROVIDER_SPECS.get(provider)
    return spec.max_tokens if spec is not None else FALLBACK_MAX_TOKENS


def extract_response_text(response: Any) -> str:
    """Extract text content from a LangChain response object."""

    content = getattr(response, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    if content is None:
        return ""
    return str(content)


def _compatible_spec(
    provider: str,
) -> tuple[str, Callable[[int], dict[str, Any]], str | None]:
    """Return ``(base_url, extra_body_builder, placeholder_key)`` for a backend.

    Raises when the provider is not registered as an OpenAI-compatible backend
    (no base URL or no ``extra_body`` builder), so callers never hand ``None``
    to :func:`create_openai_compatible_chat_model`.
    """

    spec = PROVIDER_SPECS.get(provider)
    builder = spec.extra_body_builder if spec is not None else None
    base_url = spec.base_url if spec is not None else None
    placeholder = spec.placeholder_api_key if spec is not None else None
    if builder is None or base_url is None:
        msg = f"provider {provider!r} is not a configured OpenAI-compatible backend"
        raise ValueError(msg)
    return base_url, builder, placeholder


def _is_compatible_provider(provider: str) -> bool:
    """Whether a provider is served through the OpenAI-compatible client."""

    spec = PROVIDER_SPECS.get(provider)
    return (
        spec is not None
        and spec.extra_body_builder is not None
        and spec.base_url is not None
    )


def create_chat_model(config: ModelConfig):
    """Create a LangChain chat model instance from the runtime config.

    Providers registered as OpenAI-compatible (base URL + ``extra_body``
    builder in :data:`PROVIDER_SPECS`) go through
    :func:`create_openai_compatible_chat_model`; everything else falls back to
    the generic :func:`init_chat_model` factory.
    """

    if _is_compatible_provider(config.provider):
        base_url, builder, placeholder = _compatible_spec(config.provider)
        return create_openai_compatible_chat_model(
            config,
            default_base_url=base_url,
            extra_body=builder(config.output_tokens),
            placeholder_api_key=placeholder,
        )

    extra_kwargs: dict[str, Any] = {
        "temperature": config.temperature,
        "max_tokens": config.output_tokens,
        "timeout": config.timeout,
    }
    base_url = config.base_url
    if base_url is not None:
        extra_kwargs["base_url"] = base_url
    return init_chat_model(
        model=config.model, model_provider=config.provider, **extra_kwargs
    )


def create_openai_compatible_chat_model(
    config: ModelConfig,
    *,
    default_base_url: str,
    extra_body: dict[str, Any],
    placeholder_api_key: str | None = None,
) -> ChatOpenAI:
    """Build a client for a provider that speaks the OpenAI protocol.

    A remote provider must get its credential from its own config or a
    placeholder.  Never omit ``api_key`` for one: the OpenAI SDK would then
    fall back to ``OPENAI_API_KEY`` and send that unrelated secret to this
    provider's endpoint.  Local engines keep using their placeholder key.
    """

    kwargs: dict[str, Any] = {
        "model": config.model,
        "temperature": config.temperature,
        "max_tokens": config.output_tokens,
        "timeout": config.timeout,
        "base_url": config.base_url or default_base_url,
        "extra_body": extra_body,
    }
    api_key = config.api_key or placeholder_api_key
    if api_key is not None:
        kwargs["api_key"] = api_key
    elif config.requires_credential:
        msg = (
            f"provider {config.provider!r} requires an API key; refusing to use "
            "the SDK's OPENAI_API_KEY fallback for a different endpoint"
        )
        raise ValueError(msg)
    return ChatOpenAI(**kwargs)


def _create_named_compatible_model(config: ModelConfig, provider: str) -> ChatOpenAI:
    """Build a chat model for one registered OpenAI-compatible provider."""

    base_url, builder, placeholder = _compatible_spec(provider)
    return create_openai_compatible_chat_model(
        config,
        default_base_url=base_url,
        extra_body=builder(config.output_tokens),
        placeholder_api_key=placeholder,
    )


def create_deepseek_chat_model(config: ModelConfig) -> ChatOpenAI:
    """Create a DeepSeek chat model through the OpenAI-compatible client."""

    return _create_named_compatible_model(config, "deepseek")


def create_ollama_chat_model(config: ModelConfig) -> ChatOpenAI:
    """Create a chat model backed by the local Ollama server."""

    return _create_named_compatible_model(config, "ollama")


def probe_local_runtime(
    config: ModelConfig, *, timeout: float = 2.0
) -> LocalRuntimeProbe | None:
    """Check that a local engine's server answers and holds the model.

    Returns ``None`` for a remote engine.  The probe is a single short HTTP
    request to the server's model list, so it can fail fast and describe *why*
    a local run would otherwise degrade silently.

    The request bypasses any configured proxy on purpose: the endpoint is on
    the loopback interface, and an HTTP proxy in the environment would turn a
    healthy local server into a spurious failure.
    """

    if not config.is_local:
        return None
    base_url = (config.base_url or DEFAULT_OLLAMA_BASE_URL).rstrip("/")
    endpoint = f"{base_url}/models"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(endpoint, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        return LocalRuntimeProbe(
            reachable=False,
            model_installed=None,
            models=(),
            detail=(
                f"local inference server is not reachable at {base_url}: {exc.reason}"
            ),
        )
    except (OSError, ValueError) as exc:
        return LocalRuntimeProbe(
            reachable=False,
            model_installed=None,
            models=(),
            detail=(
                f"local inference server at {base_url} returned an invalid "
                f"response: {exc}"
            ),
        )

    models = _extract_model_ids(payload)
    installed = _model_is_installed(config.model, models)
    context_length = (
        _probe_loaded_context(base_url, config.model, timeout=timeout)
        if installed
        else None
    )
    if installed:
        detail = f"local inference server at {base_url} is ready with {config.model}"
        narrow = (
            context_length is not None
            and context_length < MIN_RECOMMENDED_LOCAL_CONTEXT
        )
        if narrow:
            detail += (
                f", but its context window is {context_length} tokens "
                f"(recommended: {MIN_RECOMMENDED_LOCAL_CONTEXT})"
            )
    else:
        detail = (
            f"local inference server at {base_url} is running but {config.model} "
            f"is not pulled (installed: {', '.join(models) or 'none'})"
        )
    return LocalRuntimeProbe(
        reachable=True,
        model_installed=installed,
        models=models,
        detail=detail,
        context_length=context_length,
    )


def _probe_loaded_context(
    base_url: str, model: str, *, timeout: float = 2.0
) -> int | None:
    """Read the effective context window of an already-loaded model.

    Ollama reports it through the native ``/api/ps`` endpoint; the
    OpenAI-compatible ``/v1/models`` route does not expose it.  A missing
    endpoint (any non-Ollama server) or an unloaded model yields ``None``
    rather than an error, because the window is a quality hint, not a
    hard precondition.
    """

    root = base_url.rstrip("/").removesuffix("/v1")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{root}/api/ps", timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError:
        return None
    except OSError:
        return None
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    entries = payload.get("models")
    if not isinstance(entries, list):
        return None
    windows: list[tuple[int, int]] = []
    wanted_base = model.split(":", 1)[0]
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name") or entry.get("model")
        window = entry.get("context_length")
        if not isinstance(name, str) or not isinstance(window, int) or window <= 0:
            continue
        if name == model:
            windows.append((2, window))
        elif name.split(":", 1)[0] == wanted_base:
            # A bare repository name matches any installed tag, same rule the
            # installation check uses.
            windows.append((1, window))
    if not windows:
        return None
    return max(windows)[1]


def _extract_model_ids(payload: Any) -> tuple[str, ...]:
    """Read model identifiers out of an OpenAI-compatible ``/models`` reply."""

    if not isinstance(payload, dict):
        return ()
    entries = payload.get("data")
    if not isinstance(entries, list):
        return ()
    return tuple(
        str(entry["id"])
        for entry in entries
        if isinstance(entry, dict) and isinstance(entry.get("id"), str)
    )


def _model_is_installed(model: str, installed: tuple[str, ...]) -> bool:
    """Match a configured model name against the server's installed list.

    A bare repository name matches any installed tag of that repository, so
    ``model="qwen3"`` is satisfied by ``qwen3:8b``.
    """

    wanted = model.strip()
    if wanted in installed:
        return True
    wanted_base = wanted.split(":", 1)[0]
    return any(name.split(":", 1)[0] == wanted_base for name in installed)


def resolve_runtime(
    config: ModelConfig, *, probe_timeout: float = 2.0
) -> tuple[ModelConfig, str | None]:
    """Probe a local engine and demote the config when its server is down.

    Returns the resolved config together with a human-readable warning, or
    ``None`` when the run can proceed without comment.  Demoting sets
    ``runtime_reachable`` to ``False``, which makes :meth:`is_available` false
    and sends the pipeline straight down its deterministic path instead of
    paying for connection-refused retries on every one of its calls.

    A reachable server holding the model in a window narrower than
    :data:`MIN_RECOMMENDED_LOCAL_CONTEXT` is *not* demoted -- it still
    answers -- but it is reported, because Ollama truncates an overlong
    prompt from the front, which drops the system prompt and the JSON
    skeleton and makes every scoring call fail without an error of its own.
    """

    probe = probe_local_runtime(config, timeout=probe_timeout)
    if probe is None:
        return config, None
    if not probe.reachable:
        config.runtime_reachable = False
        return config, probe.detail
    if probe.model_installed is False:
        config.runtime_reachable = False
        return config, probe.detail
    config.runtime_reachable = True
    config.local_context_window = probe.context_length
    if probe.context_length is not None and (
        probe.context_length < MIN_RECOMMENDED_LOCAL_CONTEXT
    ):
        return config, (
            f"{config.model} is loaded with a {probe.context_length}-token "
            f"context window; {MIN_RECOMMENDED_LOCAL_CONTEXT} is recommended. "
            "Ollama truncates an overlong prompt from the front, which drops "
            "the system prompt and the JSON skeleton, so scoring calls fall "
            f"back to local rules silently. Restart the server with "
            f"{LOCAL_CONTEXT_ENV}={MIN_RECOMMENDED_LOCAL_CONTEXT}."
        )
    return config, None


def local_context_hint(config: ModelConfig) -> str | None:
    """Describe the server-side context-window prerequisite for a local engine.

    The Ollama OpenAI-compatible route silently discards an unknown
    ``num_ctx`` key, so the window can only be raised by the server.  Returning
    a hint rather than a warning keeps it informational: a small window
    degrades answer quality without failing the run.

    When the probe already observed the window, this stays quiet --
    :func:`resolve_runtime` has said something concrete, and repeating a
    generic prerequisite on top of it would only add noise.
    """

    if not config.is_local or config.local_context_window is not None:
        return None
    return (
        f"本地引擎的上下文窗口需在服务端设置：启动 Ollama 前设 "
        f"{LOCAL_CONTEXT_ENV}={MIN_RECOMMENDED_LOCAL_CONTEXT}。"
        "OpenAI 兼容接口会丢弃请求体内的 num_ctx，"
        "本机显存档位对应的默认窗口为 4096，超出时会从 prompt 开头截断，"
        "丢弃系统提示与 JSON 骨架。"
    )


def warn_if_output_truncated(response: Any) -> bool:
    """Warn when the provider stopped at the output budget, not at the end.

    A truncated reply is the failure mode that hides best: the JSON simply ends
    mid-string, so the parser raises and the caller degrades to the local rules
    while the report still looks complete.  Lifting ``finish_reason`` into a log
    line makes the cause visible instead of leaving it to be inferred from a
    stray ``JSONDecodeError``.
    """

    metadata = getattr(response, "response_metadata", None) or {}
    if metadata.get("finish_reason") != "length":
        return False
    logger.warning(
        "llm response hit the output-token budget (finish_reason=length); "
        "the JSON may be truncated -- raise max_tokens if parsing fails"
    )
    return True


def invoke_chat_model_with_retry(
    model: Any,
    messages: Any,
    *,
    attempts: int = 3,
    base_delay: float = 1.0,
) -> Any:
    """Invoke a chat model with exponential-backoff retries.

    Transient provider/network errors are retried with ``base_delay *
    2 ** attempt`` sleeps between attempts. When every attempt fails the last
    exception is re-raised so callers can degrade to deterministic scoring.
    """

    last_error: Exception | None = None
    for attempt in range(max(1, attempts)):
        try:
            response = model.invoke(messages)
        except Exception as exc:  # noqa: BLE001 - provider errors are heterogeneous
            last_error = exc
            if attempt + 1 < max(1, attempts):
                time.sleep(base_delay * (2**attempt))
            continue
        warn_if_output_truncated(response)
        return response
    if last_error is not None:
        raise last_error
    msg = "invoke_chat_model_with_retry called without a model"
    raise RuntimeError(msg)


def load_provider_settings() -> dict[str, ProviderSettings]:
    """Load provider credentials and endpoints from the bundled TOML config."""

    config_path = config_dir() / "provider_env.toml"
    try:
        with config_path.open("rb") as file:
            config = tomllib.load(file)
    except (FileNotFoundError, OSError, tomllib.TOMLDecodeError) as exc:
        logger.warning(
            "provider config unreadable at %s; running without provider settings: %s",
            config_path,
            exc,
        )
        return {}

    providers = config.get("providers", {})
    settings: dict[str, ProviderSettings] = {}
    if not isinstance(providers, dict):
        logger.warning(
            "provider config at %s has a non-mapping [providers] table; ignoring",
            config_path,
        )
        return settings
    for provider, values in providers.items():
        if not isinstance(values, dict):
            continue
        settings[provider] = ProviderSettings(
            api_key_env=_as_optional_str(values.get("api_key_env")),
            api_key=_as_optional_str(values.get("api_key")),
            base_url=_as_optional_str(values.get("base_url")),
            base_url_env=_as_optional_str(values.get("base_url_env")),
        )
    return settings


PROVIDER_SETTINGS = load_provider_settings()
