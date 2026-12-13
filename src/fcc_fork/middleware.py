"""ASGI middleware that applies the fork's request rewrites.

Owns: buffering Anthropic Messages request bodies and rewriting them before
upstream sees them — the per-project model override (messages and
count_tokens) and context compaction (messages only).

Does NOT own: routing, validation, or provider dispatch (all upstream). A body
that is not a JSON object is replayed untouched so upstream reports the error.

Registered by: fcc_fork/__init__.py install_fork_extensions.
"""

import json
from collections import deque

from loguru import logger
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from free_claude_code.core.json_types import JsonObject

from .context_optimization import optimize_body
from .lifecycle import ForkLifecycle
from .project_models import PROJECT_HEADER, project_model_override
from .settings import ForkSettings

MESSAGES_PATH = "/v1/messages"
COUNT_TOKENS_PATH = "/v1/messages/count_tokens"
_REWRITE_PATHS = frozenset({MESSAGES_PATH, COUNT_TOKENS_PATH})


class ForkExtensionsMiddleware:
    """Rewrite Messages request bodies; pass every other request through."""

    def __init__(
        self, app: ASGIApp, *, settings: ForkSettings, lifecycle: ForkLifecycle
    ) -> None:
        self.app = app
        self._settings = settings
        self._lifecycle = lifecycle

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        self._lifecycle.ensure_startup_scheduled()
        method: object = scope["method"]
        path: object = scope["path"]
        if method != "POST" or not isinstance(path, str) or path not in _REWRITE_PATHS:
            await self.app(scope, receive, send)
            return

        buffered, raw = await _read_body(receive)
        if raw is None:
            # Client disconnected mid-body: replay what arrived, unchanged.
            await self.app(scope, _replay(buffered, receive), send)
            return
        rewritten = await self._rewrite(raw, scope, path)
        if rewritten is None:
            await self.app(scope, _replay(buffered, receive), send)
            return
        body_message: Message = {
            "type": "http.request",
            "body": rewritten,
            "more_body": False,
        }
        await self.app(
            _with_content_length(scope, len(rewritten)),
            _replay([body_message], receive),
            send,
        )

    async def _rewrite(self, raw: bytes, scope: Scope, path: str) -> bytes | None:
        """Return the rewritten body, or None when it is left unchanged."""
        body = _json_object(raw)
        if body is None:
            return None
        changed = False

        model = body.get("model")
        if isinstance(model, str):
            override = project_model_override(_header(scope, PROJECT_HEADER), model)
            if override is not None and override != model:
                logger.debug("PROJECT_MODEL: '{}' -> '{}'", model, override)
                body["model"] = override
                changed = True

        if path == MESSAGES_PATH and self._settings.context_optimize:
            await self._lifecycle.wait_ready()
            changed = await optimize_body(body, self._settings) or changed

        if not changed:
            return None
        return json.dumps(body, ensure_ascii=False).encode("utf-8")


async def _read_body(receive: Receive) -> tuple[list[Message], bytes | None]:
    """Drain the request body; the bytes are None if the client disconnected."""
    buffered: list[Message] = []
    chunks: list[bytes] = []
    while True:
        message = await receive()
        buffered.append(message)
        if message["type"] != "http.request":
            return buffered, None
        chunk: object = message.get("body", b"")
        if isinstance(chunk, bytes):
            chunks.append(chunk)
        if not message.get("more_body", False):
            return buffered, b"".join(chunks)


def _replay(messages: list[Message], receive: Receive) -> Receive:
    """Serve ``messages`` first, then defer to the original channel."""
    pending = deque(messages)

    async def replay() -> Message:
        if pending:
            return pending.popleft()
        return await receive()

    return replay


def _json_object(raw: bytes) -> JsonObject | None:
    try:
        parsed: object = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    body: JsonObject = parsed
    return body


def _header(scope: Scope, name: str) -> str | None:
    wanted = name.encode("latin-1")
    headers: list[tuple[bytes, bytes]] = scope["headers"]
    for key, value in headers:
        if key == wanted:
            return value.decode("latin-1")
    return None


def _with_content_length(scope: Scope, length: int) -> Scope:
    headers: list[tuple[bytes, bytes]] = scope["headers"]
    kept = [(key, value) for key, value in headers if key != b"content-length"]
    kept.append((b"content-length", str(length).encode("ascii")))
    return {**scope, "headers": kept}
