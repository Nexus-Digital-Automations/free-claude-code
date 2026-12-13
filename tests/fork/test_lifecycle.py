"""One-shot, bounded helper start-up (fcc_fork/lifecycle.py)."""

import asyncio
import atexit

import pytest
from context_optimizer import OllamaSupervisor

from fcc_fork import headroom_sidecar
from fcc_fork.lifecycle import ForkLifecycle
from fcc_fork.settings import ForkSettings


class _Helpers:
    """Stand-ins for the sidecar and Ollama warm-up."""

    def __init__(self, *, block: bool = False, fail: bool = False) -> None:
        self.sidecar_starts = 0
        self.warmups = 0
        self.release = asyncio.Event()
        self._block = block
        self._fail = fail

    async def ensure_started(self, _settings: ForkSettings) -> None:
        self.sidecar_starts += 1
        if self._fail:
            raise RuntimeError("boom")

    async def ensure_ready(self, _settings: ForkSettings) -> bool:
        self.warmups += 1
        if self._block:
            await self.release.wait()
        return True


@pytest.fixture
def registered(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    hooks: list[object] = []

    def register(func: object, *_args: object) -> None:
        hooks.append(func)

    monkeypatch.setattr(atexit, "register", register)
    return hooks


def _install(monkeypatch: pytest.MonkeyPatch, helpers: _Helpers) -> None:
    monkeypatch.setattr(headroom_sidecar, "ensure_started", helpers.ensure_started)
    monkeypatch.setattr(OllamaSupervisor, "ensure_ready", helpers.ensure_ready)


@pytest.mark.asyncio
async def test_startup_runs_once(
    monkeypatch: pytest.MonkeyPatch, registered: list[object]
) -> None:
    helpers = _Helpers()
    _install(monkeypatch, helpers)
    owner = ForkLifecycle(ForkSettings())
    owner.ensure_startup_scheduled()
    owner.ensure_startup_scheduled()
    await owner.wait_ready()
    await owner.wait_ready()
    assert (helpers.sidecar_starts, helpers.warmups) == (1, 1)
    assert registered == [headroom_sidecar.stop_blocking]


@pytest.mark.asyncio
async def test_disabled_optimizer_starts_nothing(
    monkeypatch: pytest.MonkeyPatch, registered: list[object]
) -> None:
    helpers = _Helpers()
    _install(monkeypatch, helpers)
    owner = ForkLifecycle(ForkSettings(context_optimize=False))
    await owner.wait_ready()
    assert (helpers.sidecar_starts, helpers.warmups) == (0, 0)
    assert registered == []


@pytest.mark.asyncio
async def test_unmanaged_sidecar_registers_no_exit_hook(
    monkeypatch: pytest.MonkeyPatch, registered: list[object]
) -> None:
    helpers = _Helpers()
    _install(monkeypatch, helpers)
    owner = ForkLifecycle(ForkSettings(context_headroom_autostart=False))
    await owner.wait_ready()
    assert helpers.warmups == 1
    assert registered == []


@pytest.mark.asyncio
async def test_wait_is_bounded_and_startup_continues(
    monkeypatch: pytest.MonkeyPatch, registered: list[object]
) -> None:
    helpers = _Helpers(block=True)
    _install(monkeypatch, helpers)
    owner = ForkLifecycle(ForkSettings(ollama_warmup_max_wait_s=0.01))
    await asyncio.wait_for(owner.wait_ready(), timeout=5)
    assert helpers.warmups == 1
    helpers.release.set()
    await owner.wait_ready()


@pytest.mark.asyncio
async def test_helper_failure_does_not_raise(
    monkeypatch: pytest.MonkeyPatch, registered: list[object]
) -> None:
    helpers = _Helpers(fail=True)
    _install(monkeypatch, helpers)
    owner = ForkLifecycle(ForkSettings())
    await owner.wait_ready()
    assert helpers.sidecar_starts == 1
