"""Fork-only settings, loaded separately from upstream's managed config.

Owns: every env key the fork adds. Values come from the process environment
first, then from ``~/.fcc/fork.env`` (override the path with
``FCC_FORK_ENV_FILE``). Upstream's managed ``~/.fcc/.env`` has its own schema
and is deliberately not used here.

Does NOT own: provider or routing configuration (upstream ``config/``).
"""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from free_claude_code.config.env_files import dotenv_values_from_file
from free_claude_code.config.paths import config_dir_path

FORK_ENV_FILE_ENV = "FCC_FORK_ENV_FILE"
FORK_ENV_FILENAME = "fork.env"


class ForkSettings(BaseModel):
    """Validated fork configuration; field aliases are the env key names."""

    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    # Master switch for every fork extension on the request path.
    extensions_enabled: bool = Field(default=True, alias="FCC_FORK_EXTENSIONS")

    # ---- Ollama (compaction model host) ----
    ollama_base_url: str = Field(
        default="http://localhost:11434", alias="OLLAMA_BASE_URL"
    )
    ollama_model: str = Field(default="qwen3:8b", alias="OLLAMA_MODEL")
    # Bound on how long a message request waits for sidecar + model warm-up.
    ollama_warmup_max_wait_s: float = Field(
        default=8.0, alias="OLLAMA_WARMUP_MAX_WAIT_S"
    )

    # ---- Context optimization ----
    context_optimize: bool = Field(default=True, alias="CONTEXT_OPTIMIZE")
    context_max_thinking_turns: int = Field(
        default=1, alias="CONTEXT_MAX_THINKING_TURNS"
    )
    context_compact_threshold_tokens: int = Field(
        default=65000, alias="CONTEXT_COMPACT_THRESHOLD_TOKENS"
    )
    context_tier0_max_lines: int = Field(default=200, alias="CONTEXT_TIER0_MAX_LINES")
    context_tier0_head_lines: int = Field(default=50, alias="CONTEXT_TIER0_HEAD_LINES")
    context_tier0_tail_lines: int = Field(default=50, alias="CONTEXT_TIER0_TAIL_LINES")
    context_render_preview_chars: int = Field(
        default=2000, alias="CONTEXT_RENDER_PREVIEW_CHARS"
    )
    context_compaction_max_tokens: int = Field(
        default=4000, alias="CONTEXT_COMPACTION_MAX_TOKENS"
    )
    context_compaction_temperature: float = Field(
        default=0.3, alias="CONTEXT_COMPACTION_TEMPERATURE"
    )
    context_compaction_keep_alive: str = Field(
        default="30m", alias="CONTEXT_COMPACTION_KEEP_ALIVE"
    )
    # HuggingFace model ID or tiktoken encoding name used for token counting.
    context_tokenizer_model: str = Field(
        default="deepseek-ai/DeepSeek-V3", alias="CONTEXT_TOKENIZER_MODEL"
    )
    context_tier0b_digest_enabled: bool = Field(
        default=True, alias="CONTEXT_TIER0B_DIGEST_ENABLED"
    )
    context_tier0b_digest_min_bytes: int = Field(
        default=8000, alias="CONTEXT_TIER0B_DIGEST_MIN_BYTES"
    )
    context_tier0b_digest_timeout_seconds: float = Field(
        default=5.0, alias="CONTEXT_TIER0B_DIGEST_TIMEOUT_SECONDS"
    )
    context_tier0c_digest_enabled: bool = Field(
        default=True, alias="CONTEXT_TIER0C_DIGEST_ENABLED"
    )
    context_tier0c_digest_min_bytes: int = Field(
        default=4000, alias="CONTEXT_TIER0C_DIGEST_MIN_BYTES"
    )
    context_tier0c_keep_recent_calls: int = Field(
        default=3, alias="CONTEXT_TIER0C_KEEP_RECENT_CALLS"
    )
    context_tier0d_digest_enabled: bool = Field(
        default=True, alias="CONTEXT_TIER0D_DIGEST_ENABLED"
    )
    context_tier0d_digest_min_bytes: int = Field(
        default=16_000, alias="CONTEXT_TIER0D_DIGEST_MIN_BYTES"
    )
    context_tier0e_enabled: bool = Field(default=True, alias="CONTEXT_TIER0E_ENABLED")

    # ---- Headroom sidecar (replaces the Ollama Tier 0b digester when on) ----
    context_headroom_enabled: bool = Field(
        default=True, alias="CONTEXT_HEADROOM_ENABLED"
    )
    context_headroom_url: str = Field(
        default="http://127.0.0.1:8787", alias="CONTEXT_HEADROOM_URL"
    )
    context_headroom_timeout_seconds: float = Field(
        default=10.0, alias="CONTEXT_HEADROOM_TIMEOUT_SECONDS"
    )
    # When true the server starts/stops the sidecar container itself.
    context_headroom_autostart: bool = Field(
        default=True, alias="CONTEXT_HEADROOM_AUTOSTART"
    )
    context_headroom_image: str = Field(
        default="ghcr.io/chopratejas/headroom:latest",
        alias="CONTEXT_HEADROOM_IMAGE",
    )

    # ---- Block tower (conversation-level compaction) ----
    context_block_selection_mode: Literal["selective", "all", "off"] = Field(
        default="selective", alias="CONTEXT_BLOCK_SELECTION_MODE"
    )
    context_block_seal_min_tail_tokens: int = Field(
        default=3_000, alias="CONTEXT_BLOCK_SEAL_MIN_TAIL_TOKENS"
    )
    context_block_seal_min_requests: int = Field(
        default=4, alias="CONTEXT_BLOCK_SEAL_MIN_REQUESTS"
    )
    context_block_target_summary_tokens: int = Field(
        default=500, alias="CONTEXT_BLOCK_TARGET_SUMMARY_TOKENS"
    )
    # None = <repo_root>/.context/blocks/ derived by the optimizer package.
    context_block_storage_dir: str | None = Field(
        default=None, alias="CONTEXT_BLOCK_STORAGE_DIR"
    )

    @property
    def manages_headroom_sidecar(self) -> bool:
        return (
            self.context_optimize
            and self.context_headroom_enabled
            and self.context_headroom_autostart
        )


def fork_env_path(env: Mapping[str, str] | None = None) -> Path:
    """Return the fork env file path, honoring ``FCC_FORK_ENV_FILE``."""
    source = os.environ if env is None else env
    explicit = source.get(FORK_ENV_FILE_ENV, "").strip()
    if explicit:
        return Path(explicit).expanduser()
    return config_dir_path() / FORK_ENV_FILENAME


def load_fork_settings(env: Mapping[str, str] | None = None) -> ForkSettings:
    """Build settings from the env file overlaid by the process environment.

    Blank values count as unset. Invalid values raise ``ValidationError`` so a
    misconfigured server fails at startup instead of mid-request.
    """
    source = os.environ if env is None else env
    path = fork_env_path(source)
    file_values = dotenv_values_from_file(path) if path.is_file() else {}
    merged = {**file_values, **source}
    return ForkSettings.model_validate(
        {key: value for key, value in merged.items() if value.strip()}
    )
