"""Fork-owned extensions, kept apart from upstream-owned modules.

Everything this fork adds to the request path lives in this package so an
upstream update only has to preserve one call site:
``install_fork_extensions(app)`` in ``api/app.py``.

Owns: fork settings, per-project model overrides, context compaction wiring,
token-savings rows, and the Headroom sidecar / Ollama warm-up lifecycle.
"""

from fastapi import FastAPI

from .lifecycle import ForkLifecycle
from .middleware import ForkExtensionsMiddleware
from .settings import ForkSettings, load_fork_settings

__all__ = ["ForkSettings", "install_fork_extensions", "load_fork_settings"]


def install_fork_extensions(app: FastAPI, settings: ForkSettings | None = None) -> None:
    """Attach the fork middleware; a no-op when ``FCC_FORK_EXTENSIONS`` is off.

    Must run before upstream registers its own middleware so this one sits
    innermost, inside request correlation and outcome tracking.
    """
    resolved = settings if settings is not None else load_fork_settings()
    if not resolved.extensions_enabled:
        return
    app.add_middleware(
        ForkExtensionsMiddleware,
        settings=resolved,
        lifecycle=ForkLifecycle(resolved),
    )
