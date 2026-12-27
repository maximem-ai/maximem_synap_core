"""Core: what the server checks before it starts, so a wrong setting stops it with the reason.

Whether the checks run is a plain value of the edition module (``checks_settings_at_start``); this
file never reads the edition name. Where it is false, ``check_at_startup`` does nothing.

The checks:

* every prompt text Core owes is present;
* ``SYNAP_LLM_PROVIDER`` and ``SYNAP_LLM_MODEL`` are both set and valid;
* ``EMBEDDING_PROVIDER`` is not ``remote``;
* ``EMBEDDING_PROVIDER=openai`` has an ``OPENAI_API_KEY``.

The LLM API key itself is checked by ``probe_llm_at_startup``: a missing,
placeholder, or rejected key keeps the server up and marks ``/health`` as
``503 not_ready`` instead of crashing startup.
"""
from __future__ import annotations

import logging
import os
from typing import Dict, List, Mapping, Optional, Tuple

from synap.cloud.shared import edition

logger = logging.getLogger(__name__)

_DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
_DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
_DEFAULT_ANTHROPIC_VERSION = "2023-06-01"
_DEFAULT_OLLAMA_BASE_URL = "http://host.docker.internal:11434"
_PROBE_TIMEOUT_SECONDS = 5.0

# Reason reported by /health when Core's LLM key is missing, a placeholder, or rejected.
_llm_health_problem: Optional[str] = None


def llm_health_problem() -> Optional[str]:
    """The current LLM key/auth health failure for ``/health``, or ``None`` when ok."""
    return _llm_health_problem


def reset_llm_health_for_tests() -> None:
    """Clear the cached LLM health probe result between tests."""
    global _llm_health_problem
    _llm_health_problem = None


def _all_keys(env: Mapping[str, str], plural_var: str, single_var: str) -> List[str]:
    plural = env.get(plural_var) or ""
    keys = [item.strip() for item in plural.split(",") if item.strip()]
    if keys:
        return keys
    single = (env.get(single_var) or "").strip()
    return [single] if single else []


def _llm_probe_targets(
    env: Mapping[str, str],
) -> Tuple[List[Tuple[str, Dict[str, str]]], Optional[str], Optional[str]]:
    """Return ``(targets, static_problem, url_setting_name)`` for the configured Core LLM provider."""
    from synap.cloud.infrastructure.llm import settings as llm_settings

    provider = (env.get(llm_settings.PROVIDER_VAR) or "").strip().lower()
    prefix = llm_settings.PLACEHOLDER_PREFIX

    if provider == "openai":
        keys = [k for k in _all_keys(env, "OPENAI_API_KEYS", "OPENAI_API_KEY") if not k.lower().startswith(prefix)]
        if not keys:
            return (
                [],
                "The configured LLM provider (openai) has no valid OPENAI_API_KEY set. "
                "Set a real key and restart.",
                None,
            )
        url = f"{_DEFAULT_OPENAI_BASE_URL}/models"
        return [(url, {"Authorization": f"Bearer {k}"}) for k in keys], None, None

    if provider == "anthropic":
        keys = [
            k
            for k in _all_keys(env, "ANTHROPIC_API_KEYS", "ANTHROPIC_API_KEY")
            if not k.lower().startswith(prefix)
        ]
        if not keys:
            return (
                [],
                "The configured LLM provider (anthropic) has no valid ANTHROPIC_API_KEY set. "
                "Set a real key and restart.",
                None,
            )
        url = f"{_DEFAULT_ANTHROPIC_BASE_URL}/models"
        return (
            [(url, {"x-api-key": k, "anthropic-version": _DEFAULT_ANTHROPIC_VERSION}) for k in keys],
            None,
            None,
        )

    if provider == "openai-compatible":
        base_url = (env.get(llm_settings.BASE_URL_VAR) or "").strip().rstrip("/")
        key = (env.get("SYNAP_LLM_API_KEY") or "").strip()
        if key.lower().startswith(prefix):
            return (
                [],
                "The configured LLM provider (openai-compatible) still has a placeholder "
                "SYNAP_LLM_API_KEY. Set a real key or clear it for a keyless server.",
                llm_settings.BASE_URL_VAR,
            )
        if not base_url:
            return [], None, llm_settings.BASE_URL_VAR
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        return [(f"{base_url}/models", headers)], None, llm_settings.BASE_URL_VAR

    if provider == "ollama":
        base_url = (env.get("OLLAMA_BASE_URL") or _DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")
        return [(f"{base_url}/api/tags", {})], None, "OLLAMA_BASE_URL"

    return [], None, None


async def probe_llm_at_startup(
    environ: Optional[Mapping[str, str]] = None,
    *,
    timeout: float = _PROBE_TIMEOUT_SECONDS,
) -> Optional[str]:
    """Check the configured Core LLM key with a zero-token metadata request.

    Never crashes startup and never echoes or logs the API key. Missing,
    placeholder, or rejected (HTTP 401/403) keys are recorded so ``/health``
    answers ``503 not_ready``. Transient network errors, malformed base URLs,
    and non-auth HTTP statuses log a warning and leave ``/health`` ready.
    When multiple keys are configured, ``/health`` only turns ``503`` if every
    key is rejected.
    """
    global _llm_health_problem
    if not edition.checks_settings_at_start:
        _llm_health_problem = None
        return None

    env = os.environ if environ is None else environ
    provider = (env.get("SYNAP_LLM_PROVIDER") or "").strip().lower()
    targets, static_problem, url_setting = _llm_probe_targets(env)
    if static_problem:
        logger.error(static_problem)
        _llm_health_problem = static_problem
        return static_problem
    if not targets:
        _llm_health_problem = None
        return None

    import httpx

    last_auth_status: Optional[int] = None
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            for url, headers in targets:
                response = await client.get(url, headers=headers)
                if response.status_code in (401, 403):
                    last_auth_status = response.status_code
                    continue
                if response.status_code >= 400:
                    logger.warning(
                        "Startup LLM key probe for provider %r returned HTTP %s; "
                        "continuing without marking /health not_ready.",
                        provider,
                        response.status_code,
                    )
                _llm_health_problem = None
                return None
    except httpx.InvalidURL:
        logger.warning(
            "Startup LLM key probe for provider %r could not parse %s; "
            "continuing without marking /health not_ready.",
            provider,
            url_setting or "the configured URL",
        )
        _llm_health_problem = None
        return None
    except (httpx.HTTPError, OSError) as exc:
        logger.warning(
            "Startup LLM key probe for provider %r could not reach endpoint (%s); "
            "continuing without marking /health not_ready.",
            provider,
            type(exc).__name__,
        )
        _llm_health_problem = None
        return None

    if last_auth_status is not None:
        problem = (
            f"The configured LLM provider ({provider}) rejected its API key "
            f"(HTTP {last_auth_status}). Check the key and restart."
        )
        logger.error(problem)
        _llm_health_problem = problem
        return problem

    _llm_health_problem = None
    return None


class CoreStartupError(RuntimeError):
    """A setting or a prompt text that Core needs is missing or wrong."""


def problems(environ: Optional[Mapping[str, str]] = None) -> List[CoreStartupError]:
    """One error per thing that is wrong. Empty means the server may start."""
    env = os.environ if environ is None else environ
    found: List[CoreStartupError] = []

    from synap.cloud.shared import prompt_switch

    found.extend(CoreStartupError(m) for m in prompt_switch.check_core_pack())

    from synap.cloud.infrastructure.llm import settings as llm_settings

    try:
        if llm_settings.load(env) is None:
            found.append(CoreStartupError(
                f"{llm_settings.PROVIDER_VAR} and {llm_settings.MODEL_VAR} are not set. "
                "Core uses one provider and one model for everything: set both in the environment file."
            ))
    except llm_settings.LLMSettingsError as exc:
        found.append(CoreStartupError(str(exc)))

    from synap.cloud.infrastructure.llm.providers.base import timeout_setting_problems

    found.extend(CoreStartupError(m) for m in timeout_setting_problems(env))

    provider = (env.get("EMBEDDING_PROVIDER") or "sentence-transformers").strip().lower()
    if provider == "remote":
        found.append(CoreStartupError(
            "EMBEDDING_PROVIDER=remote is not available in Core: the standalone embedding service "
            "does not ship. Use sentence-transformers (the default) or openai."
        ))
    elif provider == "openai" and not (env.get("OPENAI_API_KEY") or "").strip():
        found.append(CoreStartupError(
            "EMBEDDING_PROVIDER=openai needs OPENAI_API_KEY, and it is not set. "
            "Set the key, or use sentence-transformers."
        ))
    return found


def check_at_startup(environ: Optional[Mapping[str, str]] = None) -> None:
    """Raise ``CoreStartupError`` listing everything that is wrong. Does nothing where the edition does not check."""
    if not edition.checks_settings_at_start:
        return
    found = problems(environ)
    if found:
        raise CoreStartupError("Synap Core cannot start: " + " | ".join(str(e) for e in found))
