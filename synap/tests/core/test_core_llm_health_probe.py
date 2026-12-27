"""Core reports a missing, placeholder, or rejected LLM key via /health (503) instead of crashing startup."""
from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest

from synap.cloud.shared import core_startup, edition


class _FakeResponse:
    def __init__(self, status_code: int):
        self.status_code = status_code


class _FakeAsyncClient:
    def __init__(self, outcomes, calls):
        self._outcomes = list(outcomes) if isinstance(outcomes, list) else [outcomes]
        self._calls = calls

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def get(self, url, headers=None):
        self._calls.append((url, dict(headers or {})))
        outcome = self._outcomes.pop(0) if len(self._outcomes) > 1 else self._outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture(autouse=True)
def _reset_health(monkeypatch):
    core_startup.reset_llm_health_for_tests()
    monkeypatch.setattr(edition, "checks_settings_at_start", True)
    yield
    core_startup.reset_llm_health_for_tests()


def _stub_httpx(monkeypatch, outcome):
    calls = []
    monkeypatch.setattr(httpx, "AsyncClient", lambda timeout=5.0: _FakeAsyncClient(outcome, calls))
    return calls


def test_cloud_skips_llm_probe(monkeypatch):
    monkeypatch.setattr(edition, "checks_settings_at_start", False)
    calls = _stub_httpx(monkeypatch, _FakeResponse(401))

    result = asyncio.run(
        core_startup.probe_llm_at_startup({"SYNAP_LLM_PROVIDER": "openai"})
    )

    assert result is None
    assert core_startup.llm_health_problem() is None
    assert calls == []


@pytest.mark.parametrize(
    "provider,env_var,value",
    [
        ("openai", "OPENAI_API_KEY", ""),
        ("openai", "OPENAI_API_KEY", "add-your-openai-key"),
        ("anthropic", "ANTHROPIC_API_KEY", ""),
        ("anthropic", "ANTHROPIC_API_KEY", "add-your-anthropic-key"),
        ("openai-compatible", "SYNAP_LLM_API_KEY", "add-your-key"),
    ],
)
def test_missing_or_placeholder_key_marks_health_without_http_call(monkeypatch, provider, env_var, value):
    calls = _stub_httpx(monkeypatch, _FakeResponse(200))
    env = {"SYNAP_LLM_PROVIDER": provider, env_var: value}
    if provider == "openai-compatible":
        env["SYNAP_LLM_BASE_URL"] = "http://localhost:8000/v1"

    problem = asyncio.run(core_startup.probe_llm_at_startup(env))

    assert problem is not None
    assert core_startup.llm_health_problem() == problem
    assert calls == []
    if value:
        assert value not in problem


def test_plural_openai_keys_env_is_probed_until_a_working_key_is_found(monkeypatch):
    calls = _stub_httpx(monkeypatch, [_FakeResponse(401), _FakeResponse(200)])
    env = {
        "SYNAP_LLM_PROVIDER": "openai",
        "OPENAI_API_KEYS": " , sk-revoked , sk-working , sk-unused",
        "OPENAI_API_KEY": "sk-fallback",
    }

    assert asyncio.run(core_startup.probe_llm_at_startup(env)) is None
    assert core_startup.llm_health_problem() is None
    assert calls == [
        ("https://api.openai.com/v1/models", {"Authorization": "Bearer sk-revoked"}),
        ("https://api.openai.com/v1/models", {"Authorization": "Bearer sk-working"}),
    ]


def test_plural_keys_all_rejected_marks_health_unready(monkeypatch):
    calls = _stub_httpx(monkeypatch, [_FakeResponse(401), _FakeResponse(403)])
    env = {
        "SYNAP_LLM_PROVIDER": "openai",
        "OPENAI_API_KEYS": "sk-bad-1, sk-bad-2",
    }

    problem = asyncio.run(core_startup.probe_llm_at_startup(env))

    assert problem is not None
    assert "HTTP 403" in problem
    assert "sk-bad-1" not in problem and "sk-bad-2" not in problem
    assert len(calls) == 2


def test_malformed_base_url_logs_setting_name_and_keeps_startup_alive(monkeypatch, caplog):
    _stub_httpx(monkeypatch, httpx.InvalidURL("Invalid port: 'abc'"))
    bad_url = "http://localhost:abc/v1"
    env = {
        "SYNAP_LLM_PROVIDER": "openai-compatible",
        "SYNAP_LLM_BASE_URL": bad_url,
    }

    with caplog.at_level(logging.WARNING, logger="synap.cloud.shared.core_startup"):
        problem = asyncio.run(core_startup.probe_llm_at_startup(env))

    assert problem is None
    assert core_startup.llm_health_problem() is None
    assert "SYNAP_LLM_BASE_URL" in caplog.text
    assert bad_url not in caplog.text


def test_anthropic_probe_uses_x_api_key_header(monkeypatch):
    calls = _stub_httpx(monkeypatch, _FakeResponse(200))
    env = {"SYNAP_LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "sk-ant-secret"}

    assert asyncio.run(core_startup.probe_llm_at_startup(env)) is None
    assert calls == [
        (
            "https://api.anthropic.com/v1/models",
            {"x-api-key": "sk-ant-secret", "anthropic-version": "2023-06-01"},
        )
    ]


def test_openai_compatible_keyless_does_not_read_openai_key(monkeypatch):
    calls = _stub_httpx(monkeypatch, _FakeResponse(200))
    env = {
        "SYNAP_LLM_PROVIDER": "openai-compatible",
        "SYNAP_LLM_BASE_URL": "http://localhost:8000/v1/",
        "OPENAI_API_KEY": "sk-should-not-be-used",
    }

    assert asyncio.run(core_startup.probe_llm_at_startup(env)) is None
    assert calls == [("http://localhost:8000/v1/models", {})]


def test_ollama_probes_api_tags_without_auth(monkeypatch):
    calls = _stub_httpx(monkeypatch, _FakeResponse(200))
    env = {"SYNAP_LLM_PROVIDER": "ollama", "OLLAMA_BASE_URL": "http://127.0.0.1:11434/"}

    assert asyncio.run(core_startup.probe_llm_at_startup(env)) is None
    assert calls == [("http://127.0.0.1:11434/api/tags", {})]


@pytest.mark.parametrize("status_code", [401, 403])
def test_auth_rejection_marks_health_unready_without_leaking_key(monkeypatch, status_code):
    secret = "sk-super-secret-value-1234"
    _stub_httpx(monkeypatch, _FakeResponse(status_code))
    env = {"SYNAP_LLM_PROVIDER": "openai", "OPENAI_API_KEY": secret}

    problem = asyncio.run(core_startup.probe_llm_at_startup(env))

    assert problem is not None
    assert f"HTTP {status_code}" in problem
    assert secret not in problem
    assert core_startup.llm_health_problem() == problem


@pytest.mark.parametrize(
    "outcome",
    [
        httpx.ConnectTimeout("timed out"),
        _FakeResponse(404),
        _FakeResponse(503),
    ],
)
def test_transient_or_non_auth_probe_failure_keeps_health_ok(monkeypatch, caplog, outcome):
    _stub_httpx(monkeypatch, outcome)
    env = {"SYNAP_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-secret"}

    with caplog.at_level(logging.WARNING, logger="synap.cloud.shared.core_startup"):
        problem = asyncio.run(core_startup.probe_llm_at_startup(env))

    assert problem is None
    assert core_startup.llm_health_problem() is None
    assert "sk-secret" not in caplog.text
    assert caplog.messages


def test_health_endpoint_returns_503_when_llm_probe_failed():
    import os
    import subprocess
    import sys
    import textwrap
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    script = textwrap.dedent(
        """
        import asyncio, json, sys, types
        from synap.cloud.shared import core_startup, edition, prompt_switch as ps
        class U(types.ModuleType):
            def __getattr__(self, n):
                if n.startswith("__"):
                    raise AttributeError(n)
                return "x"
        for i, (status, _p) in ps.INTERFACES.items():
            if status == ps.CORE_STATUS and not i.endswith("prompt_resolver"):
                sys.modules[ps.core_name(i)] = U(ps.core_name(i))
        from synap.cloud.application import main
        from synap.cloud.application.ingestion import startup
        edition.waits_for_first_start = False
        edition.health_needs_ingestion = False
        startup._start_failures = []
        startup._running = True
        core_startup._llm_health_problem = "bad key reason"
        r503 = asyncio.run(main.health())
        edition.checks_settings_at_start = False
        r200 = asyncio.run(main.health())
        print(json.dumps({
            "status_code": r503.status_code,
            "body": json.loads(r503.body),
            "cloud": r200,
        }))
        """
    )
    env = {**os.environ, "SYNAP_EDITION": "core", "PYTHONPATH": str(root)}
    done = subprocess.run([sys.executable, "-c", script], cwd=root, env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    data = json.loads(done.stdout.strip().splitlines()[-1])
    assert data["status_code"] == 503
    assert data["body"] == {"status": "not_ready", "edition": "core", "reason": "bad key reason"}
    assert data["cloud"] == {"status": "ok", "edition": "core"}
