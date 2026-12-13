"""Per-project model override from the ``X-Free-Claude-Project`` header.

Owns: validating the untrusted header value and mapping the request's model
name to the project's override ref.

The override is applied by rewriting the request's ``model`` to a direct
``<provider>/<model>`` ref, which upstream's ModelRouter resolves natively.
That keeps upstream routing code untouched. Consequence: an overridden
request no longer carries a Claude tier name, so upstream's per-tier
reasoning setting does not apply to it; the global reasoning policy does.

Called by: fcc_fork/middleware.py.
"""

from pathlib import Path

from loguru import logger

from .project_settings import load_project_settings

# Claude Code sends the active project dir via this header (lowercased by ASGI).
PROJECT_HEADER = "x-free-claude-project"


def project_cwd_from_header(raw: str | None) -> Path | None:
    """Return the validated project dir, or None to use global config.

    Accepts only an existing absolute directory inside the user's home, so a
    header cannot point the proxy at arbitrary filesystem locations. Rejections
    log at DEBUG and never raise.
    """
    if not raw:
        return None
    candidate = Path(raw)
    if not candidate.is_absolute():
        logger.debug("PROJECT_HEADER: rejected not_absolute value={}", raw)
        return None
    try:
        resolved = candidate.resolve()
        home_resolved = Path.home().resolve()
    except OSError as exc:
        logger.debug("PROJECT_HEADER: resolve_failed value={} error={}", raw, exc)
        return None
    if not resolved.is_dir():
        logger.debug("PROJECT_HEADER: rejected not_a_dir value={}", raw)
        return None
    if home_resolved not in resolved.parents and resolved != home_resolved:
        logger.debug(
            "PROJECT_HEADER: rejected outside_home value={} home={}",
            raw,
            home_resolved,
        )
        return None
    return resolved


def project_model_override(header_value: str | None, model: str) -> str | None:
    """Return the project's ``<provider>/<model>`` override for ``model``."""
    cwd = project_cwd_from_header(header_value)
    if cwd is None:
        return None
    project = load_project_settings(cwd)
    if project is None:
        return None
    return project.model_for(model)
