"""Security regression tests for the API, history persistence and settings.

Each test maps to an item in the read-only audit report and asserts the
vulnerability is closed without relying on the production LLM or network.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import time
from collections.abc import Iterator, MutableMapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import build_thesis_document
from thesisev import api, settings
from thesisev.api import app
from thesisev.models import EvaluationResult

pytest.importorskip("fastapi.testclient")

from fastapi.testclient import TestClient

SAMPLE_MD = "# 测试论文\n\n正文内容用于验证上传流程。\n"


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture()
def isolated_jobs() -> Iterator[Any]:
    """Hand a test a clean job registry, restoring the shared one afterwards."""

    saved = dict(api._JOBS)
    with api._JOB_LOCK:
        api._JOBS.clear()
    try:
        yield api
    finally:
        with api._JOB_LOCK:
            api._JOBS.clear()
            api._JOBS.update(saved)


@pytest.fixture()
def isolated_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect all history files (including the lock) into a temp dir."""

    monkeypatch.setattr(api, "HISTORY_DIR", tmp_path)
    monkeypatch.setattr(api, "HISTORY_PATH", tmp_path / "history.json")
    monkeypatch.setattr(api, "HISTORY_TMP_PATH", tmp_path / "history.json.tmp")
    monkeypatch.setattr(api, "HISTORY_LOCK_PATH", tmp_path / "history.json.lock")
    return tmp_path


@pytest.fixture()
def isolated_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    """Point the settings loader at an empty temp config dir."""

    original = settings.config_dir
    monkeypatch.setattr(settings, "config_dir", lambda: tmp_path)
    try:
        yield tmp_path
    finally:
        monkeypatch.setattr(settings, "config_dir", original)
        settings.reload()


def _write_settings(path: Path, text: str) -> None:
    (path / settings.SETTINGS_FILENAME).write_text(text, encoding="utf-8")


def _result(metadata: dict[str, Any] | None = None) -> EvaluationResult:
    """Build a minimal result without touching the network."""

    return EvaluationResult(
        document=build_thesis_document(),
        statistics=[],
        issues=[],
        keywords=[],
        technology_stack=[],
        technology_details=[],
        topic_keywords=[],
        topic_relevance_ratio=0.0,
        score=80,
        comment="ok",
        metadata=metadata or {},
    )


def _worker_kwargs(job_id: str, source: Path) -> dict[str, Any]:
    return {
        "job_id": job_id,
        "source": source,
        "engine": "local",
        "provider": None,
        "model": None,
        "temperature": 0.2,
        "max_tokens": None,
        "rubric_filename": "score_thesis_tech.json",
        "rubric_summary": None,
        "format_summary": None,
        "preset": "thesis_tech",
    }


def _stub_pipeline(monkeypatch: pytest.MonkeyPatch, result: Any) -> None:
    """Replace every blocking worker dependency with a local stub."""

    monkeypatch.setattr(api, "build_model_config", lambda **kwargs: object())
    monkeypatch.setattr(api, "resolve_runtime", lambda config: (config, None))
    monkeypatch.setattr(api, "evaluate_document", lambda *args, **kwargs: result)


# --------------------------------------------------------------------------
# H1: a reaped job must never be revived by a late worker
# --------------------------------------------------------------------------


def test_update_evaluation_job_refuses_terminal_and_unknown(
    isolated_jobs: Any,
) -> None:
    job = isolated_jobs.register_evaluation_job()
    assert job is not None
    assert isolated_jobs.finalize_evaluation_job(
        job["job_id"], status="error", error="reaped"
    )
    assert isolated_jobs.update_evaluation_job(job["job_id"], status="running") is False
    assert isolated_jobs.update_evaluation_job("missing", status="running") is False
    record = isolated_jobs.get_evaluation_job(job["job_id"])
    assert record is not None
    assert record["status"] == "error"
    assert "started_at" not in record


def test_reaped_worker_does_not_evaluate_and_still_cleans_upload(
    isolated_jobs: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = isolated_jobs.register_evaluation_job()
    assert job is not None
    isolated_jobs.finalize_evaluation_job(job["job_id"], status="error", error="reaped")
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    source = uploads / "thesis.md"
    source.write_text(SAMPLE_MD, encoding="utf-8")
    monkeypatch.setattr(api, "UPLOAD_DIR", uploads)

    def fail(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a reaped job must not run the pipeline")

    monkeypatch.setattr(api, "build_model_config", fail)
    api.run_evaluation_job(**_worker_kwargs(job["job_id"], source))

    record = isolated_jobs.get_evaluation_job(job["job_id"])
    assert record is not None
    assert record["status"] == "error"
    assert record["error"] == "reaped"
    assert not source.exists()


# --------------------------------------------------------------------------
# H3: multipart form fields must honour EvaluateRequest's constraints
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("temperature", "-0.1"),
        ("temperature", "2.01"),
        ("max_tokens", "63"),
        ("max_tokens", "4001"),
    ],
)
def test_upload_form_rejects_out_of_range_values(
    client: TestClient, field: str, value: str
) -> None:
    response = client.post(
        "/evaluate/upload",
        files={"file": ("thesis.md", io.BytesIO(SAMPLE_MD.encode()), "text/markdown")},
        data={"preset": "thesis_tech", field: value},
    )
    assert response.status_code == 400


def test_upload_form_accepts_constraint_boundaries() -> None:
    api.validate_upload_generation_params(temperature=0.0, max_tokens=64)
    api.validate_upload_generation_params(temperature=2.0, max_tokens=4000)
    api.validate_upload_generation_params(temperature=0.2, max_tokens=None)


# --------------------------------------------------------------------------
# M1: out-of-range settings fall back to the built-in default
# --------------------------------------------------------------------------


def test_every_default_is_inside_its_range() -> None:
    for section, knobs in settings.DEFAULTS.items():
        for key, default in knobs.items():
            bounds = settings.RANGES.get(section, {}).get(key)
            assert bounds is not None
            assert bounds[0] <= default <= bounds[1]


def test_out_of_range_ints_fall_back_with_warning(
    isolated_settings: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_settings(
        isolated_settings,
        "[api]\n"
        "max_jobs = 0\n"
        "max_history_items = -1\n"
        "max_upload_bytes = 0\n"
        "upload_read_chunk_bytes = 0\n"
        "evaluate_max_workers = 0\n"
        "job_timeout_seconds = 0\n",
    )
    with caplog.at_level(logging.WARNING):
        settings.reload()
    for key in (
        "max_jobs",
        "max_history_items",
        "max_upload_bytes",
        "upload_read_chunk_bytes",
        "evaluate_max_workers",
        "job_timeout_seconds",
    ):
        assert settings.get_int("api", key) == settings.DEFAULTS["api"][key]
    assert "outside" in caplog.text


def test_out_of_range_and_nonfinite_floats_fall_back(
    isolated_settings: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_settings(
        isolated_settings,
        "[scoring_format]\n"
        "max_format_deduction_ratio = 1.5\n"
        "docx_paragraph_compliance_ratio = nan\n"
        "max_rule_penalty = inf\n",
    )
    with caplog.at_level(logging.WARNING):
        settings.reload()
    for key in (
        "max_format_deduction_ratio",
        "docx_paragraph_compliance_ratio",
        "max_rule_penalty",
    ):
        assert (
            settings.get_float("scoring_format", key)
            == settings.DEFAULTS["scoring_format"][key]
        )
    assert "outside" in caplog.text


def test_legal_settings_override_is_still_honoured(isolated_settings: Path) -> None:
    _write_settings(isolated_settings, "[api]\nmax_jobs = 7\n")
    settings.reload()
    assert settings.get_int("api", "max_jobs") == 7


# --------------------------------------------------------------------------
# M3: repeated / malformed Content-Length and trailing-slash path variants
# --------------------------------------------------------------------------


def _scope(path: str, headers: list[tuple[bytes, bytes]]) -> dict[str, Any]:
    return {
        "type": "http",
        "path": path,
        "headers": headers,
        "method": "POST",
        "query_string": b"",
        "scheme": "http",
    }


def test_duplicate_content_length_is_treated_as_oversized() -> None:
    middleware = api.EvaluateUploadSizeLimitMiddleware(app=app, max_body_bytes=100)
    scope = _scope(
        "/evaluate/upload",
        [(b"content-length", b"10"), (b"content-length", b"10")],
    )
    assert middleware.is_oversized_by_header(scope) is True


@pytest.mark.parametrize("value", [b"-1", b"abc", b"", b"1, 1"])
def test_malformed_content_length_is_treated_as_oversized(value: bytes) -> None:
    middleware = api.EvaluateUploadSizeLimitMiddleware(app=app, max_body_bytes=100)
    scope = _scope("/evaluate/upload", [(b"content-length", value)])
    assert middleware.is_oversized_by_header(scope) is True


def test_single_valid_content_length_is_honoured() -> None:
    middleware = api.EvaluateUploadSizeLimitMiddleware(app=app, max_body_bytes=100)
    small = _scope("/evaluate/upload", [(b"content-length", b"100")])
    large = _scope("/evaluate/upload", [(b"content-length", b"101")])
    assert middleware.is_oversized_by_header(small) is False
    assert middleware.is_oversized_by_header(large) is True


def test_trailing_slash_variant_is_still_size_limited() -> None:
    middleware = api.EvaluateUploadSizeLimitMiddleware(app=app, max_body_bytes=10)
    scope = _scope("/evaluate/upload/", [(b"content-length", b"11")])
    sent: list[MutableMapping[str, Any]] = []

    async def receive() -> MutableMapping[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: MutableMapping[str, Any]) -> None:
        sent.append(message)

    asyncio.run(middleware(scope, receive, send))
    assert sent[0]["status"] == 413


# --------------------------------------------------------------------------
# M4: cross-process history lock + fsync + atomic replace
# --------------------------------------------------------------------------


def test_foreign_history_lock_blocks_append(
    isolated_history: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = isolated_history / "history.json.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    os.close(descriptor)
    monkeypatch.setattr(api, "_HISTORY_LOCK_TIMEOUT_SECONDS", 0.05)
    with pytest.raises(TimeoutError, match="history file lock"):
        api.append_history(_result())
    assert not (isolated_history / "history.json").exists()


def test_stale_history_lock_is_reclaimed(isolated_history: Path) -> None:
    lock = isolated_history / "history.json.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    os.write(descriptor, b"1234")
    os.close(descriptor)
    stale = time.time() - api._HISTORY_LOCK_STALE_SECONDS - 10
    os.utime(lock, (stale, stale))

    api.append_history(_result())
    assert (isolated_history / "history.json").exists()
    assert not lock.exists()


def test_append_history_fsyncs_and_replaces_atomically(
    isolated_history: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced: list[int] = []
    monkeypatch.setattr(api.os, "fsync", lambda fd: synced.append(fd))
    api.append_history(_result())
    assert synced, "the history file must be fsynced before the swap"
    assert not (isolated_history / "history.json.tmp").exists()
    assert not (isolated_history / "history.json.lock").exists()
    entries = json.loads(
        (isolated_history / "history.json").read_text(encoding="utf-8")
    )
    assert len(entries) == 1
    assert entries[0]["score"] == 80


# --------------------------------------------------------------------------
# M9: every worker failure path terminates the job
# --------------------------------------------------------------------------


class _BrokenResult:
    def to_dict(self) -> dict[str, Any]:
        msg = "serialization exploded"
        raise RuntimeError(msg)


def test_to_dict_failure_finalizes_job_as_error(
    isolated_jobs: Any,
    isolated_history: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job = isolated_jobs.register_evaluation_job()
    assert job is not None
    _stub_pipeline(monkeypatch, _BrokenResult())
    monkeypatch.setattr(
        api, "append_history", lambda result: pytest.fail("must not persist")
    )
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path)
    source = tmp_path / "thesis.md"
    source.write_text(SAMPLE_MD, encoding="utf-8")

    api.run_evaluation_job(**_worker_kwargs(job["job_id"], source))

    record = isolated_jobs.get_evaluation_job(job["job_id"])
    assert record is not None
    assert record["status"] == "error"
    assert "serialization exploded" in record["error"]
    assert "started_at" in record
    assert not source.exists()


def test_history_failure_keeps_done_result_and_warns(
    isolated_jobs: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    job = isolated_jobs.register_evaluation_job()
    assert job is not None
    _stub_pipeline(monkeypatch, _result())

    def broken_history(result: EvaluationResult) -> None:
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr(api, "append_history", broken_history)
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path)
    source = tmp_path / "thesis.md"
    source.write_text(SAMPLE_MD, encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        api.run_evaluation_job(**_worker_kwargs(job["job_id"], source))

    record = isolated_jobs.get_evaluation_job(job["job_id"])
    assert record is not None
    assert record["status"] == "done"
    assert record["result"]["metadata"]["preset"] == "thesis_tech"
    assert "history write failed" in caplog.text


# --------------------------------------------------------------------------
# M10: a failed executor submit must not strand a job or an upload
# --------------------------------------------------------------------------


def test_submit_failure_removes_job_and_cleans_upload(
    client: TestClient,
    isolated_jobs: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BrokenExecutor:
        def submit(self, *args: Any, **kwargs: Any) -> None:
            msg = "executor shut down"
            raise RuntimeError(msg)

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(api, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(api, "_EVALUATE_EXECUTOR", BrokenExecutor())

    response = client.post(
        "/evaluate/upload",
        files={"file": ("thesis.md", io.BytesIO(SAMPLE_MD.encode()), "text/markdown")},
        data={"preset": "thesis_tech"},
    )
    assert response.status_code == 500
    with api._JOB_LOCK:
        assert api._JOBS == {}
    assert list(uploads.iterdir()) == []


# --------------------------------------------------------------------------
# L1: naive and future timestamps must not escape the reaper
# --------------------------------------------------------------------------


@pytest.mark.parametrize("offset_seconds", [-3600, 3600])
def test_reap_handles_naive_and_future_timestamps(
    isolated_jobs: Any,
    monkeypatch: pytest.MonkeyPatch,
    offset_seconds: int,
) -> None:
    monkeypatch.setattr(isolated_jobs, "JOB_TIMEOUT_SECONDS", 60)
    job = isolated_jobs.register_evaluation_job()
    assert job is not None
    now = datetime.now(UTC)
    stamp = (now + timedelta(seconds=offset_seconds)).replace(tzinfo=None)
    isolated_jobs.update_evaluation_job(
        job["job_id"], status="running", started_at=stamp.isoformat()
    )
    assert job["job_id"] in isolated_jobs.reap_stale_jobs(now=now)
    record = isolated_jobs.get_evaluation_job(job["job_id"])
    assert record is not None
    assert record["status"] == "error"


# --------------------------------------------------------------------------
# L2: uploaded bytes must match the declared file type
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("thesis.docx", b"this is not a zip archive"),
        ("thesis.md", b"\xff\xfe\x00binary"),
        ("thesis.md", b" \n\t"),
    ],
)
def test_upload_rejects_content_that_disagrees_with_suffix(
    client: TestClient, filename: str, content: bytes
) -> None:
    response = client.post(
        "/evaluate/upload",
        files={"file": (filename, io.BytesIO(content), "application/octet-stream")},
        data={"preset": "thesis_tech"},
    )
    assert response.status_code == 400


@pytest.mark.parametrize(
    ("suffix", "content"),
    [(".docx", b"PK\x03\x04rest of archive"), (".md", "中文论文正文".encode())],
)
def test_valid_magic_numbers_are_accepted(suffix: str, content: bytes) -> None:
    upload = api.UploadFile(filename=f"thesis{suffix}", file=io.BytesIO(content))
    asyncio.run(api.validate_upload_content(upload, suffix))


# --------------------------------------------------------------------------
# M12: credentials embedded in history URLs must not reach disk
# --------------------------------------------------------------------------


def test_history_metadata_strips_url_userinfo() -> None:
    result = _result(
        metadata={
            "model": {
                "base_url": "https://user@example.invalid:8443/v1/chat",
                "api_key": None,
                "model": "local-model",
            }
        }
    )
    entry = api.build_history_entry(result)
    assert entry["model"]["base_url"] == "https://example.invalid:8443/v1/chat"
    assert entry["model"]["model"] == "local-model"
    assert "api_key" not in entry["model"]
    assert "user@" not in json.dumps(entry)
