"""X-Free-Claude-Project header validation and override lookup.

Critical path: an untrusted header value must not point the proxy at
filesystem locations outside the user's home.
"""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from fcc_fork.project_models import (
    project_cwd_from_header,
    project_model_override,
)
from fcc_fork.project_settings import clear_cache


@pytest.fixture(autouse=True)
def _isolate_cache() -> Iterator[None]:
    clear_cache()
    yield
    clear_cache()


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    return tmp_path


def _project(home: Path, models: dict[str, str]) -> Path:
    project = home / "proj"
    (project / ".claude").mkdir(parents=True)
    (project / ".claude" / "settings.json").write_text(
        json.dumps({"freeClaudeCode": {"models": models}}), encoding="utf-8"
    )
    return project


@pytest.mark.parametrize("value", [None, "", "relative/path", "/etc"])
def test_rejected_header_values(home: Path, value: str | None) -> None:
    assert project_cwd_from_header(value) is None


def test_nonexistent_path_rejected(home: Path) -> None:
    assert project_cwd_from_header(str(home / "does-not-exist")) is None


def test_file_path_rejected(home: Path) -> None:
    target = home / "file.txt"
    target.write_text("x", encoding="utf-8")
    assert project_cwd_from_header(str(target)) is None


def test_symlink_escaping_home_rejected(
    home: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    outside = tmp_path_factory.mktemp("outside")
    link = home / "link"
    link.symlink_to(outside, target_is_directory=True)
    assert project_cwd_from_header(str(link)) is None


def test_valid_path_under_home_accepted(home: Path) -> None:
    project = home / "myproj"
    project.mkdir()
    assert project_cwd_from_header(str(project)) == project.resolve()


def test_home_itself_accepted(home: Path) -> None:
    assert project_cwd_from_header(str(home)) == home.resolve()


def test_override_uses_tier_then_default(home: Path) -> None:
    project = _project(home, {"sonnet": "deepseek/flash", "default": "lmstudio/qwen"})
    header = str(project)
    assert project_model_override(header, "claude-sonnet-4-6") == "deepseek/flash"
    assert project_model_override(header, "claude-opus-4-7") == "lmstudio/qwen"


def test_fable_tier_override(home: Path) -> None:
    project = _project(home, {"fable": "open_router/big", "opus": "deepseek/x"})
    assert project_model_override(str(project), "claude-fable-5-2") == "open_router/big"


def test_no_override_without_header_or_block(home: Path) -> None:
    bare = home / "bare"
    bare.mkdir()
    assert project_model_override(None, "claude-sonnet-4-6") is None
    assert project_model_override(str(bare), "claude-sonnet-4-6") is None
    assert project_model_override("/etc", "claude-sonnet-4-6") is None
