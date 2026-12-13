"""Headroom sidecar control flow (fcc_fork/headroom_sidecar.py).

All docker/health I/O is mocked: these assert the no-op gates, the idempotent
skip when already running, a fresh launch through OrbStack when absent, and
graceful degradation when a launch fails. No real container is touched.
"""

import subprocess

import pytest

from fcc_fork import headroom_sidecar
from fcc_fork.settings import ForkSettings


def _settings(*, enabled: bool = True, autostart: bool = True) -> ForkSettings:
    return ForkSettings(
        context_headroom_enabled=enabled,
        context_headroom_autostart=autostart,
        context_headroom_url="http://127.0.0.1:8787",
        context_headroom_image="ghcr.io/example/headroom:test",
    )


class _Runner:
    """Records every _run invocation and replies based on the subcommand."""

    def __init__(self, *, running: bool = False, run_rc: int = 0) -> None:
        self.calls: list[tuple[str, ...]] = []
        self._running = running
        self._run_rc = run_rc

    async def __call__(self, *args: str, timeout: float = 20.0) -> tuple[int, str]:
        self.calls.append(args)
        if "ps" in args:
            return (0, "fcc-headroom") if self._running else (0, "")
        if "run" in args:
            return (self._run_rc, "" if self._run_rc == 0 else "boom")
        return (0, "")

    def launched_container(self) -> bool:
        return any("run" in call for call in self.calls)

    def every_call_used_orbstack(self) -> bool:
        return all(
            call[:3] == ("docker", "--context", "orbstack") for call in self.calls
        )


def _patch(monkeypatch: pytest.MonkeyPatch, runner: _Runner) -> None:
    async def healthy(_url: str, _timeout: float) -> bool:
        return True

    monkeypatch.setattr(headroom_sidecar, "_run", runner)
    monkeypatch.setattr(headroom_sidecar, "_wait_healthy", healthy)


def _record_subprocess_runs(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    calls: list[list[str]] = []

    def run(args: list[str], **_kwargs: object) -> None:
        calls.append(list(args))

    monkeypatch.setattr(subprocess, "run", run)
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings",
    [
        _settings(enabled=False),
        _settings(autostart=False),
        ForkSettings(context_optimize=False),
    ],
)
async def test_unmanaged_is_noop(
    monkeypatch: pytest.MonkeyPatch, settings: ForkSettings
) -> None:
    runner = _Runner()
    _patch(monkeypatch, runner)
    await headroom_sidecar.ensure_started(settings)
    assert runner.calls == []


@pytest.mark.asyncio
async def test_already_running_skips_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _Runner(running=True)
    _patch(monkeypatch, runner)
    await headroom_sidecar.ensure_started(_settings())
    assert not runner.launched_container()


@pytest.mark.asyncio
async def test_starts_when_absent_via_orbstack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _Runner(running=False)
    _patch(monkeypatch, runner)
    await headroom_sidecar.ensure_started(_settings())
    assert runner.launched_container()
    assert runner.every_call_used_orbstack()


@pytest.mark.asyncio
async def test_launch_failure_degrades_without_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _Runner(running=False, run_rc=1)
    _patch(monkeypatch, runner)
    await headroom_sidecar.ensure_started(_settings())
    assert runner.launched_container()


@pytest.mark.asyncio
async def test_run_reports_missing_binary_without_raising() -> None:
    code, detail = await headroom_sidecar._run("fcc-no-such-binary-for-test")
    assert code == 1
    assert "FileNotFoundError" in detail


def test_stop_blocking_noop_when_unmanaged(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _record_subprocess_runs(monkeypatch)
    headroom_sidecar.stop_blocking(_settings(enabled=False))
    assert calls == []


def test_stop_blocking_invokes_orbstack_docker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _record_subprocess_runs(monkeypatch)
    headroom_sidecar.stop_blocking(_settings())
    assert calls == [["docker", "--context", "orbstack", "stop", "fcc-headroom"]]


def test_stop_blocking_swallows_missing_docker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(*_args: object, **_kwargs: object) -> None:
        raise FileNotFoundError("docker")

    monkeypatch.setattr(subprocess, "run", missing)
    headroom_sidecar.stop_blocking(_settings())
