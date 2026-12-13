"""Wire-JSON adapter around the context-optimizer package."""

from pathlib import Path

import pytest
from context_optimizer import ContextOptimizer, token_counter

from fcc_fork.context_optimization import (
    ollama_v1_url,
    optimize_body,
    package_settings,
)
from fcc_fork.settings import ForkSettings
from free_claude_code.core.json_types import JsonObject, JsonValue

type _Messages = list[dict[str, JsonValue]]


@pytest.fixture
def savings_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "token-savings.jsonl"
    monkeypatch.setenv("CLAUDE_TOKEN_SAVINGS_LOG", str(path))
    return path


def _fake_optimizer(monkeypatch: pytest.MonkeyPatch, *, tokens_after: int) -> None:
    async def optimize(
        *,
        messages: _Messages,
        system: JsonValue,
        settings: object,
        tools: JsonValue,
    ) -> tuple[_Messages, JsonValue, int]:
        # Rewrite in place, like the real tiers may: the baseline must
        # already have been counted from the untouched payload.
        messages[0]["content"] = "short"
        return messages, system, tokens_after

    monkeypatch.setattr(ContextOptimizer, "optimize", optimize)

    def count(
        messages: _Messages,
        _system: JsonValue,
        _tools: JsonValue,
        *,
        tokenizer_name: str,
    ) -> int:
        return len(str(messages))

    monkeypatch.setattr(token_counter, "count_tokens", count)


@pytest.mark.asyncio
async def test_optimize_rewrites_body_and_records_savings(
    savings_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_optimizer(monkeypatch, tokens_after=7)
    system: JsonValue = [
        {"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}
    ]
    body: JsonObject = {
        "model": "claude-sonnet-4-5",
        "max_tokens": 10,
        "system": system,
        "messages": [{"role": "user", "content": "x" * 5000}],
    }
    assert await optimize_body(body, ForkSettings()) is True
    assert body["messages"] == [{"role": "user", "content": "short"}]
    # Wire fields the adapter does not own survive untouched.
    assert body["system"] == system
    assert body["max_tokens"] == 10
    (line,) = savings_log.read_text(encoding="utf-8").splitlines()
    assert '"tokens_after": 7' in line
    assert '"tokens_before": 50' in line


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "messages", [None, [], "text", [{"role": "user", "content": "a"}, "bad"]]
)
async def test_invalid_messages_are_left_for_upstream_validation(
    savings_log: Path, monkeypatch: pytest.MonkeyPatch, messages: JsonValue
) -> None:
    _fake_optimizer(monkeypatch, tokens_after=1)
    body: JsonObject = {"model": "m", "messages": messages}
    assert await optimize_body(body, ForkSettings()) is False
    assert body == {"model": "m", "messages": messages}
    assert not savings_log.exists()


@pytest.mark.asyncio
async def test_absent_system_is_not_added(
    savings_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_optimizer(monkeypatch, tokens_after=1)
    body: JsonObject = {"messages": [{"role": "user", "content": "hi"}]}
    await optimize_body(body, ForkSettings())
    assert "system" not in body


@pytest.mark.asyncio
async def test_optimizer_failure_propagates(
    savings_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_optimizer(monkeypatch, tokens_after=1)

    async def explode(**_kwargs: object) -> None:
        raise RuntimeError("compaction fault")

    monkeypatch.setattr(ContextOptimizer, "optimize", explode)
    body: JsonObject = {"messages": [{"role": "user", "content": "hi"}]}
    with pytest.raises(RuntimeError, match="compaction fault"):
        await optimize_body(body, ForkSettings())
    assert not savings_log.exists()


@pytest.mark.parametrize(
    ("base", "expected"),
    [
        ("http://localhost:11434", "http://localhost:11434/v1"),
        ("http://localhost:11434/", "http://localhost:11434/v1"),
        ("http://host/v1", "http://host/v1"),
    ],
)
def test_ollama_v1_url(base: str, expected: str) -> None:
    assert ollama_v1_url(base) == expected


def test_package_settings_maps_fork_values() -> None:
    mapped = package_settings(
        ForkSettings(
            ollama_base_url="http://ollama:1",
            context_tier0_max_lines=9,
            context_headroom_enabled=False,
            context_block_selection_mode="off",
            context_block_storage_dir="/tmp/blocks",
        )
    )
    assert mapped.ollama_base_url == "http://ollama:1/v1"
    assert mapped.tier0_max_lines == 9
    assert mapped.headroom_enabled is False
    assert mapped.block_selection_mode == "off"
    assert mapped.block_storage_dir == "/tmp/blocks"
