"""Fork settings loading: env file, process-env precedence, validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from fcc_fork.settings import (
    ForkSettings,
    fork_env_path,
    load_fork_settings,
)


def test_defaults_when_nothing_configured(tmp_path: Path) -> None:
    settings = load_fork_settings({"FCC_FORK_ENV_FILE": str(tmp_path / "absent.env")})
    assert settings == ForkSettings()
    assert settings.extensions_enabled is True
    assert settings.context_optimize is True
    assert settings.ollama_model == "qwen3:8b"
    assert settings.context_block_storage_dir is None


def test_env_file_values_are_read(tmp_path: Path) -> None:
    env_file = tmp_path / "fork.env"
    env_file.write_text(
        "CONTEXT_OPTIMIZE=false\nCONTEXT_TIER0_MAX_LINES=42\n", encoding="utf-8"
    )
    settings = load_fork_settings({"FCC_FORK_ENV_FILE": str(env_file)})
    assert settings.context_optimize is False
    assert settings.context_tier0_max_lines == 42


def test_process_env_wins_over_file(tmp_path: Path) -> None:
    env_file = tmp_path / "fork.env"
    env_file.write_text("OLLAMA_MODEL=from-file\n", encoding="utf-8")
    settings = load_fork_settings(
        {"FCC_FORK_ENV_FILE": str(env_file), "OLLAMA_MODEL": "from-env"}
    )
    assert settings.ollama_model == "from-env"


def test_blank_values_count_as_unset(tmp_path: Path) -> None:
    settings = load_fork_settings(
        {
            "FCC_FORK_ENV_FILE": str(tmp_path / "absent.env"),
            "CONTEXT_BLOCK_STORAGE_DIR": "  ",
            "CONTEXT_TIER0_MAX_LINES": "",
        }
    )
    assert settings.context_block_storage_dir is None
    assert settings.context_tier0_max_lines == 200


def test_unrelated_env_keys_are_ignored(tmp_path: Path) -> None:
    settings = load_fork_settings(
        {"FCC_FORK_ENV_FILE": str(tmp_path / "absent.env"), "PATH": "/usr/bin"}
    )
    assert settings == ForkSettings()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("CONTEXT_TIER0_MAX_LINES", "many"),
        ("CONTEXT_OPTIMIZE", "sometimes"),
        ("CONTEXT_BLOCK_SELECTION_MODE", "random"),
    ],
)
def test_invalid_values_fail_loudly(tmp_path: Path, key: str, value: str) -> None:
    with pytest.raises(ValidationError):
        load_fork_settings(
            {"FCC_FORK_ENV_FILE": str(tmp_path / "absent.env"), key: value}
        )


def test_default_env_path_is_in_config_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert fork_env_path({}) == tmp_path / ".fcc" / "fork.env"


@pytest.mark.parametrize(
    ("optimize", "enabled", "autostart", "expected"),
    [
        (True, True, True, True),
        (False, True, True, False),
        (True, False, True, False),
        (True, True, False, False),
    ],
)
def test_manages_headroom_sidecar(
    optimize: bool, enabled: bool, autostart: bool, expected: bool
) -> None:
    settings = ForkSettings(
        context_optimize=optimize,
        context_headroom_enabled=enabled,
        context_headroom_autostart=autostart,
    )
    assert settings.manages_headroom_sidecar is expected
