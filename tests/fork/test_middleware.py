"""Fork middleware: body rewrites on Messages routes, pass-through elsewhere."""

import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from fcc_fork import install_fork_extensions, middleware
from fcc_fork.lifecycle import ForkLifecycle
from fcc_fork.project_settings import clear_cache
from fcc_fork.settings import ForkSettings
from free_claude_code.core.json_types import JsonObject, JsonValue, load_json_value

_OFF = ForkSettings(context_optimize=False)
_BODY: JsonObject = {
    "model": "claude-sonnet-4-5",
    "messages": [{"role": "user", "content": "x"}],
}


@pytest.fixture(autouse=True)
def _isolate_cache() -> Iterator[None]:
    clear_cache()
    yield
    clear_cache()


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / "proj"
    (root / ".claude").mkdir(parents=True)
    (root / ".claude" / "settings.json").write_text(
        json.dumps({"freeClaudeCode": {"models": {"sonnet": "deepseek/flash"}}}),
        encoding="utf-8",
    )
    return root


def _client(settings: ForkSettings) -> TestClient:
    """An app that echoes what reached it after the fork middleware."""
    app = FastAPI()
    install_fork_extensions(app, settings)

    async def echo(request: Request) -> JsonObject:
        raw = await request.body()
        return {
            "raw": raw.decode("utf-8"),
            "content_length": request.headers.get("content-length"),
        }

    async def health() -> JsonObject:
        return {"ok": True}

    for path in ("/v1/messages", "/v1/messages/count_tokens", "/v1/responses"):
        app.post(path)(echo)
    app.get("/health")(health)
    return TestClient(app)


def _echoed(response: httpx.Response) -> tuple[str, str | None]:
    """Return the body and content-length the wrapped app received."""
    payload = load_json_value(response.content)
    assert isinstance(payload, dict)
    raw = payload["raw"]
    length = payload["content_length"]
    assert isinstance(raw, str)
    assert length is None or isinstance(length, str)
    return raw, length


def _received_json(response: httpx.Response) -> JsonValue:
    raw, length = _echoed(response)
    assert length == str(len(raw.encode("utf-8")))
    return load_json_value(raw)


def _fake_compaction(monkeypatch: pytest.MonkeyPatch) -> list[JsonObject]:
    seen: list[JsonObject] = []

    async def optimize(body: JsonObject, _settings: ForkSettings) -> bool:
        seen.append(dict(body))
        body["messages"] = [{"role": "user", "content": "compacted ✓"}]
        return True

    async def ready(_self: ForkLifecycle) -> None:
        return None

    def schedule(_self: ForkLifecycle) -> None:
        return None

    monkeypatch.setattr(middleware, "optimize_body", optimize)
    monkeypatch.setattr(ForkLifecycle, "wait_ready", ready)
    monkeypatch.setattr(ForkLifecycle, "ensure_startup_scheduled", schedule)
    return seen


def test_disabled_extensions_install_nothing() -> None:
    app = FastAPI()
    install_fork_extensions(app, ForkSettings(extensions_enabled=False))
    assert app.user_middleware == []


def test_unchanged_body_is_replayed_byte_for_byte() -> None:
    raw = b'{"model":  "claude-sonnet-4-5", "messages": []}'
    response = _client(_OFF).post("/v1/messages", content=raw)
    assert _echoed(response) == (raw.decode(), str(len(raw)))


def test_other_routes_and_methods_pass_through(project: Path) -> None:
    client = _client(_OFF)
    raw = b'{"model":"claude-sonnet-4-5"}'
    assert client.get("/health").status_code == 200
    response = client.post(
        "/v1/responses", content=raw, headers={"x-free-claude-project": str(project)}
    )
    assert _echoed(response)[0] == raw.decode()


@pytest.mark.parametrize("raw", [b"not json", b"[1, 2]", b"", b'"text"'])
def test_non_object_bodies_are_left_for_upstream(raw: bytes, project: Path) -> None:
    response = _client(_OFF).post(
        "/v1/messages", content=raw, headers={"x-free-claude-project": str(project)}
    )
    assert _echoed(response)[0] == raw.decode()


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
def test_project_override_rewrites_model(project: Path, path: str) -> None:
    response = _client(_OFF).post(
        path, json=_BODY, headers={"X-Free-Claude-Project": str(project)}
    )
    assert _received_json(response) == {**_BODY, "model": "deepseek/flash"}


def test_project_override_skips_unmatched_tier_and_bad_header(project: Path) -> None:
    client = _client(_OFF)
    opus: JsonObject = {**_BODY, "model": "claude-opus-4-7"}
    unmatched = client.post(
        "/v1/messages", json=opus, headers={"x-free-claude-project": str(project)}
    )
    assert _received_json(unmatched) == opus
    rejected = client.post(
        "/v1/messages", json=_BODY, headers={"x-free-claude-project": "/etc"}
    )
    assert _received_json(rejected) == _BODY


def test_compaction_runs_on_messages_only(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _fake_compaction(monkeypatch)
    client = _client(ForkSettings())

    compacted = _received_json(client.post("/v1/messages", json=_BODY))
    assert compacted == {
        **_BODY,
        "messages": [{"role": "user", "content": "compacted ✓"}],
    }
    counted = _received_json(client.post("/v1/messages/count_tokens", json=_BODY))
    assert counted == _BODY
    assert len(seen) == 1


def test_compaction_sees_the_project_override(
    monkeypatch: pytest.MonkeyPatch, project: Path
) -> None:
    seen = _fake_compaction(monkeypatch)
    _client(ForkSettings()).post(
        "/v1/messages", json=_BODY, headers={"x-free-claude-project": str(project)}
    )
    assert seen[0]["model"] == "deepseek/flash"


def test_compaction_failure_fails_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_compaction(monkeypatch)

    async def explode(_body: JsonObject, _settings: ForkSettings) -> bool:
        raise RuntimeError("compaction fault")

    monkeypatch.setattr(middleware, "optimize_body", explode)
    with pytest.raises(RuntimeError, match="compaction fault"):
        _client(ForkSettings()).post("/v1/messages", json=_BODY)


def test_startup_is_scheduled_by_any_request(monkeypatch: pytest.MonkeyPatch) -> None:
    scheduled: list[str] = []

    def schedule(_self: ForkLifecycle) -> None:
        scheduled.append("called")

    monkeypatch.setattr(ForkLifecycle, "ensure_startup_scheduled", schedule)
    _client(_OFF).get("/health")
    assert scheduled == ["called"]
