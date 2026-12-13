"""Owns: lifecycle of the optional Headroom compression sidecar container.

When ``context_headroom_enabled`` and ``context_headroom_autostart`` are set,
the fork starts a Headroom proxy container and stops it at process exit, so
the context-optimizer's ``headroom_compress`` tier has a sidecar to call at
``context_headroom_url``.

Runs through OrbStack explicitly (``docker --context orbstack``) so it never
falls back to Docker Desktop. Best-effort throughout: a missing OrbStack,
missing image, or unhealthy container logs a warning and lets requests
proceed — the compress tier degrades to pass-through. No entry point raises.

Called by: fcc_fork/lifecycle.py.
"""

import asyncio
import subprocess
from asyncio.subprocess import PIPE, STDOUT
from urllib.parse import urlparse

import httpx
from loguru import logger

from .settings import ForkSettings

_CONTAINER_NAME = "fcc-headroom"
# Explicit OrbStack context — never plain docker / Docker Desktop.
_DOCKER = ("docker", "--context", "orbstack")
_HEALTH_TIMEOUT_S = 30.0
_HEALTH_POLL_S = 1.0
_STOP_TIMEOUT_S = 20.0


def _port(url: str) -> int:
    return urlparse(url).port or 8787


async def _run(*args: str, timeout: float = 20.0) -> tuple[int, str]:
    """Run a command, returning (returncode, combined-output). Never raises."""
    try:
        # Arg-list spawn: no shell, so no interpolation surface.
        proc = await asyncio.create_subprocess_exec(*args, stdout=PIPE, stderr=STDOUT)
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        return proc.returncode or 0, out.decode(errors="replace").strip()
    except (TimeoutError, OSError) as exc:
        return 1, f"{type(exc).__name__}: {exc}"


async def _is_running(name: str) -> bool:
    code, out = await _run(
        *_DOCKER,
        "ps",
        "--filter",
        f"name=^{name}$",
        "--filter",
        "status=running",
        "--format",
        "{{.Names}}",
    )
    return code == 0 and name in out.splitlines()


async def _wait_healthy(url: str, timeout_s: float) -> bool:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    async with httpx.AsyncClient(timeout=2.0) as client:
        while loop.time() < deadline:
            try:
                resp = await client.get(f"{url.rstrip('/')}/health")
                if resp.status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
            await asyncio.sleep(_HEALTH_POLL_S)
    return False


async def ensure_started(settings: ForkSettings) -> None:
    """Start the Headroom sidecar if managed and not already running.

    Idempotent (skips if already running) and best-effort: any failure logs a
    warning and returns. Never raises.
    """
    if not settings.manages_headroom_sidecar:
        return

    url = settings.context_headroom_url
    port = _port(url)
    image = settings.context_headroom_image

    if await _is_running(_CONTAINER_NAME):
        logger.info("HEADROOM: sidecar already running ({})", _CONTAINER_NAME)
        if not await _wait_healthy(url, _HEALTH_TIMEOUT_S):
            logger.warning("HEADROOM: running sidecar not healthy at {}", url)
        return

    # Clear any stopped leftover of the same name before launching fresh.
    await _run(*_DOCKER, "rm", "-f", _CONTAINER_NAME, timeout=15.0)
    code, out = await _run(
        *_DOCKER,
        "run",
        "-d",
        "--rm",
        "--name",
        _CONTAINER_NAME,
        "-p",
        f"{port}:{port}",
        "-e",
        "HEADROOM_NO_CCR_INJECT_TOOL=1",
        "-e",
        "HEADROOM_TELEMETRY=off",
        "-e",
        "HEADROOM_STATELESS=true",
        image,
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        timeout=60.0,
    )
    if code != 0:
        logger.warning(
            "HEADROOM: could not start sidecar via OrbStack (image {}). "
            "Compression passes through until a sidecar is available. detail={}",
            image,
            out[:300],
        )
        return

    if await _wait_healthy(url, _HEALTH_TIMEOUT_S):
        logger.info("HEADROOM: sidecar ready at {} (image {})", url, image)
    else:
        logger.warning(
            "HEADROOM: sidecar started but not healthy within {}s at {}",
            _HEALTH_TIMEOUT_S,
            url,
        )


def stop_blocking(settings: ForkSettings) -> None:
    """Stop the managed sidecar at process exit. Best-effort; never raises.

    Synchronous because it runs from ``atexit``, after the event loop is gone.
    """
    if not settings.manages_headroom_sidecar:
        return
    try:
        subprocess.run(
            [*_DOCKER, "stop", _CONTAINER_NAME],
            capture_output=True,
            timeout=_STOP_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("HEADROOM: sidecar stop failed error={}", exc)
