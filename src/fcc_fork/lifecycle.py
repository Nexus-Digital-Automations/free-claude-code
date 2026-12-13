"""Start-up of the fork's helper processes, driven from the request path.

Upstream owns the ASGI lifespan and gives extensions no hook into it, so the
fork starts its helpers on the first HTTP request instead: the Headroom
sidecar and the Ollama compaction model warm up once, in the background.
Message requests wait for that warm-up, bounded by
``ollama_warmup_max_wait_s``; past the bound they proceed and compaction
degrades to mechanical truncation until the helpers are ready.

The sidecar is stopped from ``atexit``. A restart that replaces the process
image skips ``atexit``; the next start then finds the container running and
reuses it.

Called by: fcc_fork/middleware.py.
"""

import asyncio
import atexit

from loguru import logger

from . import headroom_sidecar
from .settings import ForkSettings


class ForkLifecycle:
    """Owns the one-shot background start of the fork's helpers."""

    def __init__(self, settings: ForkSettings) -> None:
        self._settings = settings
        self._startup: asyncio.Task[None] | None = None

    def ensure_startup_scheduled(self) -> None:
        """Schedule helper start-up once; later calls are no-ops."""
        if self._startup is not None or not self._settings.context_optimize:
            return
        if self._settings.manages_headroom_sidecar:
            atexit.register(headroom_sidecar.stop_blocking, self._settings)
        self._startup = asyncio.create_task(self._start_helpers())

    async def wait_ready(self) -> None:
        """Wait for start-up up to the configured bound; never raises."""
        self.ensure_startup_scheduled()
        startup = self._startup
        if startup is None or startup.done():
            return
        timeout_s = self._settings.ollama_warmup_max_wait_s
        _done, pending = await asyncio.wait({startup}, timeout=timeout_s)
        if pending:
            logger.warning("FORK: helper_startup_pending timeout_s={}", timeout_s)

    async def _start_helpers(self) -> None:
        # Imported here: the package pulls in openai, which upstream's startup
        # contract keeps out of server start-up.
        from context_optimizer.ollama_supervisor import OllamaSupervisor

        try:
            await headroom_sidecar.ensure_started(self._settings)
            ready = await OllamaSupervisor.ensure_ready(self._settings)
            logger.info("OLLAMA: warmup_done ready={}", ready)
        except Exception as exc:
            # Both helpers are documented never to raise; this guard keeps an
            # unexpected fault from surfacing as an unretrieved task error.
            logger.warning(
                "FORK: helper_startup_failed exc_type={}", type(exc).__name__
            )
