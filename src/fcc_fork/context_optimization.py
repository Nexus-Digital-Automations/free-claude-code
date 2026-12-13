"""Adapter between raw Messages request bodies and the context-optimizer package.

Owns: mapping fork settings to the package's settings, running the optimizer
on the request's ``messages`` / ``system`` / ``tools`` JSON, and recording one
token-savings row per request.

Does NOT own: tier logic, caching, Ollama management (all in the package).
Works on the wire JSON, before upstream validates or routes it, so it applies
equally to converted and native-passthrough providers.

Called by: fcc_fork/middleware.py.
"""

from typing import TYPE_CHECKING

from free_claude_code.core.json_types import JsonObject, JsonValue

from .settings import ForkSettings
from .token_savings import record_optimization

# The package pulls in openai and tiktoken; upstream's startup contract keeps
# those out of server start-up, so it is imported on first use.
if TYPE_CHECKING:
    from context_optimizer import ContextOptimizerSettings


def package_settings(settings: ForkSettings) -> ContextOptimizerSettings:
    from context_optimizer import ContextOptimizerSettings

    return ContextOptimizerSettings(
        compact_threshold_tokens=settings.context_compact_threshold_tokens,
        max_thinking_turns=settings.context_max_thinking_turns,
        ollama_base_url=ollama_v1_url(settings.ollama_base_url),
        ollama_model=settings.ollama_model,
        tier0_max_lines=settings.context_tier0_max_lines,
        tier0_head_lines=settings.context_tier0_head_lines,
        tier0_tail_lines=settings.context_tier0_tail_lines,
        render_preview_chars=settings.context_render_preview_chars,
        compaction_max_tokens=settings.context_compaction_max_tokens,
        compaction_temperature=settings.context_compaction_temperature,
        context_compaction_keep_alive=settings.context_compaction_keep_alive,
        tokenizer_name=settings.context_tokenizer_model,
        tier0b_digest_enabled=settings.context_tier0b_digest_enabled,
        tier0b_digest_min_bytes=settings.context_tier0b_digest_min_bytes,
        tier0b_digest_timeout_seconds=settings.context_tier0b_digest_timeout_seconds,
        headroom_enabled=settings.context_headroom_enabled,
        headroom_url=settings.context_headroom_url,
        headroom_timeout_seconds=settings.context_headroom_timeout_seconds,
        tier0c_digest_enabled=settings.context_tier0c_digest_enabled,
        tier0c_digest_min_bytes=settings.context_tier0c_digest_min_bytes,
        tier0c_keep_recent_calls=settings.context_tier0c_keep_recent_calls,
        tier0d_digest_enabled=settings.context_tier0d_digest_enabled,
        tier0d_digest_min_bytes=settings.context_tier0d_digest_min_bytes,
        tier0e_enabled=settings.context_tier0e_enabled,
        block_selection_mode=settings.context_block_selection_mode,
        block_seal_min_tail_tokens=settings.context_block_seal_min_tail_tokens,
        block_seal_min_requests=settings.context_block_seal_min_requests,
        block_target_summary_tokens=settings.context_block_target_summary_tokens,
        block_storage_dir=settings.context_block_storage_dir,
    )


def ollama_v1_url(base_url: str) -> str:
    """Append the OpenAI-compatible /v1 suffix the optimizer expects."""
    trimmed = base_url.rstrip("/")
    return trimmed if trimmed.endswith("/v1") else f"{trimmed}/v1"


async def optimize_body(body: JsonObject, settings: ForkSettings) -> bool:
    """Compact ``body`` in place; return whether the optimizer ran.

    Bodies without a non-empty list of message objects are left for upstream
    validation to reject. Optimizer failures propagate: a compaction fault
    must fail the request, never silently ship an un-compacted payload.
    """
    messages = _message_dicts(body.get("messages"))
    if not messages:
        return False
    from context_optimizer import ContextOptimizer
    from context_optimizer.block_tower.session_key import derive_session_key
    from context_optimizer.token_counter import count_tokens

    system = body.get("system")
    system_arg = system if isinstance(system, (str, list)) else None
    tools = body.get("tools")
    tools_arg = tools if isinstance(tools, list) else None
    pkg_settings = package_settings(settings)

    # Counted before optimize(), which may rewrite these dicts in place.
    tokens_before = count_tokens(
        messages, system_arg, tools_arg, tokenizer_name=pkg_settings.tokenizer_name
    )
    session_key = derive_session_key(messages)
    out_messages, out_system, tokens_after = await ContextOptimizer.optimize(
        messages=messages,
        system=system_arg,
        settings=pkg_settings,
        tools=tools_arg,
    )
    body["messages"] = out_messages
    if out_system is not None or "system" in body:
        body["system"] = out_system
    record_optimization(tokens_before, tokens_after, session_key)
    return True


def _message_dicts(value: JsonValue) -> list[dict[str, JsonValue]] | None:
    if not isinstance(value, list):
        return None
    messages: list[dict[str, JsonValue]] = []
    for item in value:
        if not isinstance(item, dict):
            return None
        messages.append(item)
    return messages
