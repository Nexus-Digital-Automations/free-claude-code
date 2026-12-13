"""Token-savings rows written per optimized request (fcc_fork/token_savings.py)."""

from pathlib import Path

import pytest

from fcc_fork.token_savings import record_optimization
from free_claude_code.core.json_types import JsonValue, load_json_value


@pytest.fixture
def savings_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "token-savings.jsonl"
    monkeypatch.setenv("CLAUDE_TOKEN_SAVINGS_LOG", str(path))
    return path


def test_record_writes_the_shared_schema(savings_log: Path) -> None:
    record_optimization(1000, 400, "abc")
    (line,) = savings_log.read_text(encoding="utf-8").splitlines()
    row: JsonValue = load_json_value(line)
    assert isinstance(row, dict)
    assert row["event"] == "token_savings.record"
    assert row["context"] == {
        "system": "context-optimizer",
        "tool": "optimize",
        "session_id": None,
        "session_key": "abc",
        "kind": "savings",
        "tokens_before": 1000,
        "tokens_after": 400,
        "baseline_method": "raw_request",
        "estimator": "tokenizer",
        "cap_tokens": None,
    }


def test_rows_append(savings_log: Path) -> None:
    record_optimization(10, 5, "a")
    record_optimization(20, 5, "b")
    lines = savings_log.read_text(encoding="utf-8").splitlines()
    assert ['"session_key": "a"' in lines[0], '"session_key": "b"' in lines[1]] == [
        True,
        True,
    ]
    assert len(lines) == 2


def test_unwritable_log_does_not_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setenv("CLAUDE_TOKEN_SAVINGS_LOG", str(blocker / "x.jsonl"))
    record_optimization(1, 1, "k")
