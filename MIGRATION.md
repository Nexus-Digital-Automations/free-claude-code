# Migration: fork updated to upstream `v6.9.2` (2026-12)

The fork was brought from its 2026-06 base to upstream
(`Alishahryar1/free-claude-code`) `main` at `5ef29f54` (`v6.9.2`). Upstream's
tree was taken as-is; the fork's additions were re-added as isolated modules so
later upstream updates touch as few shared files as possible.

## Licence

Upstream switched from MIT to **AGPL-3.0-only** on 2026-09-24. This repository
now carries upstream's `LICENSE`, so the combined work, including the fork's
additions, is AGPL-3.0-only.

## Where the fork's code lives now

| Capability | Before | Now |
|---|---|---|
| Fork settings (`CONTEXT_*`, `OLLAMA_MODEL`, ...) | fields in `config/settings.py` | `src/fcc_fork/settings.py` (`ForkSettings`) |
| Context-optimizer adapter | `api/context_optimization.py`, called from `api/services.py` | `fcc_fork/context_optimization.py`, called from `fcc_fork/middleware.py` |
| Token-savings log | `api/token_savings.py` | `fcc_fork/token_savings.py` |
| Per-project model overrides | `config/project_settings.py` + `Settings.resolve_model` + a FastAPI dependency | `fcc_fork/project_settings.py` + `fcc_fork/project_models.py` |
| Headroom sidecar | `core/headroom_sidecar.py`, started in `api/runtime.py` | `fcc_fork/headroom_sidecar.py`, started by `fcc_fork/lifecycle.py` |
| Ollama warm-up | `api/runtime.py` | `fcc_fork/lifecycle.py` |
| Packages | `packages/*` | unchanged location |
| Tests | spread across `tests/api`, `tests/config`, `tests/core` | `tests/fork/` |

Upstream-owned files the fork edits (keep these on the next update):

- `src/free_claude_code/api/app.py`: one import and one
  `install_fork_extensions(app)` call.
- `pyproject.toml`: the `context-optimizer` dependency and source, and
  `project-excludes = ["packages/**"]` for pyrefly.
- `.gitignore`, `.github/dependabot.yml`: appended fork entries.

Fork-owned files outside `src/fcc_fork/`: `conftest.py` (turns the extensions off for
upstream's test suite), `CLAUDE.md`, `AGENTS.md`, `MIGRATION.md`, `docs/`,
`specs/`, `scripts/cc-*`, `scripts/setup-cc-switcher.sh`, `.gitleaks.toml`,
`.security-ignore`, `.github/workflows/security.yml`.

## Configuration changes you must act on

- **Fork settings moved out of `.env`.** Upstream now owns `~/.fcc/.env` with a
  fixed schema and imports the repository `.env` only once. Put fork keys
  (`CONTEXT_*`, `OLLAMA_MODEL`, `OLLAMA_WARMUP_MAX_WAIT_S`) in
  **`~/.fcc/fork.env`** (or the file named by `FCC_FORK_ENV_FILE`), or export
  them in the process environment, which takes precedence.
- **`FCC_FORK_EXTENSIONS=0`** switches every fork extension off.
- **Model and provider settings** are upstream's: edit them in the Admin UI or
  `~/.fcc/.env`. `scripts/cc-provider.sh` and `scripts/cc-status` now read and
  write `~/.fcc/.env` (override with `FCC_MANAGED_ENV_FILE`).
- **Provider id renames** from upstream: `opencode` is now `opencode_zen`.

## Behaviour changes

- **Compaction runs on the wire JSON** of `POST /v1/messages`, before upstream
  validates and routes it. It therefore also applies to upstream's native
  Anthropic passthrough providers, and `cache_control` markers on system blocks
  are no longer stripped by the adapter.
- **Compaction no longer supplies the `input_tokens` estimate**; upstream
  computes its own.
- **Per-project override** is applied by rewriting the request's `model` to the
  override's `<provider>/<model>` ref. Upstream's per-tier reasoning setting
  (`REASONING_OPUS` etc.) does not apply to an overridden request; the global
  reasoning policy does. A `fable` tier was added alongside
  `default`/`opus`/`sonnet`/`haiku`.
- **Helper start-up is lazy.** Upstream owns the ASGI lifespan, so the Headroom
  sidecar and Ollama warm-up start on the first HTTP request, in the
  background. Message requests wait up to `OLLAMA_WARMUP_MAX_WAIT_S` for them.
  The sidecar is stopped from `atexit`; a restart that replaces the process
  leaves it running and the next start reuses it.
- **Packages require Python 3.14.** Upstream's CI bans
  `from __future__ import annotations` repository-wide; with those imports
  removed the packages rely on Python 3.14's deferred annotations, so their
  `requires-python` is now `>=3.14`.

## Dropped in favour of upstream

- **Fork Vertex provider.** Upstream ships its own (`VERTEX_PROJECT_ID`,
  `VERTEX_LOCATION`, ADC auth, model discovery). **Not equivalent:** it always
  calls `endpoints/openapi`, so the fork's dedicated-endpoint support
  (`VERTEX_ENDPOINT_ID`), static model list (`VERTEX_MODELS`), static token
  fallback (`VERTEX_ACCESS_TOKEN`) and Gemma `<think>`-tag replay are gone.
- **Duplicate-delivery guard in messaging.** Upstream's tree manager rejects
  duplicate deliveries itself.
- **`httpx` proxy preflight in the CLI** and the fork's Vertex admin fields:
  upstream owns those files.

---

# Earlier migration (2026-06)

## Fork re-platformed onto upstream's post-`26b8a29` architecture

This fork was re-platformed from its pre-refactor layout onto upstream
(`Alishahryar1/free-claude-code`) after the `26b8a29` "core anthropic / runtime"
refactor. The fork's custom capabilities were ported, not the old file layout.
Full plan and per-phase log: `specs/upstream-full-rebase.md`. Rollback point: the
`pre-rebase-2026-06` git tag.

## Where the fork's custom code now lives

| Capability | Old location (pre-refactor) | New location |
|---|---|---|
| Anthropic protocol helpers | `providers/common/*` | `core/anthropic/*` (+ `providers/error_mapping.py`) — `providers/common/` is **deleted** |
| Context-optimizer adapter | `providers/common/context_optimizer.py` | `api/context_optimization.py` (binds to `api.models`, so it lives in `api/`, not `core/`) |
| Ollama supervisor | `providers/common/ollama_supervisor.py` (shim) | imported directly from `context_optimizer.ollama_supervisor`; warm-up wired in `api/runtime.py` `AppRuntime` |
| Context-optimizer package | `packages/context-optimizer/` | unchanged (editable `[tool.uv.sources]` dependency) |
| Compaction call site | `api/routes.py` | `api/services.py` `ClaudeProxyService.create_message` (now `async`) |
| Compaction metrics | `api/metrics.py` (`COMPACTION_*`) | `core/trace.py` events (`api.compaction.applied` / `.error`) |
| Vertex provider | `providers/vertex/` (on `OpenAICompatibleProvider`) | `providers/vertex/` on `OpenAIChatTransport`; registered in `config/provider_catalog.py`, `providers/registry.py`, admin manifest |
| Per-project model overrides | `Settings.resolve_model` reading a contextvar | `Settings.resolve_model(project_cwd=...)` param (config stays neutral) + `api/model_router.py` reads `api/context.py:current_project_cwd` |
| Optimization handlers | `api/optimization_handlers.py` | upstream already provides identical handlers — no port needed |

## Behavioral notes

- **`OLLAMA_BASE_URL`** is shared: upstream's native ollama provider uses the bare
  host; the context-optimizer adapter appends `/v1` for the OpenAI-compatible surface.
- **Context compaction** defaults on in production but is disabled in the proxy unit
  test suite (`tests/conftest.py: CONTEXT_OPTIMIZE=0`) since it needs a live Ollama;
  the `context-optimizer` package owns its own tier tests.
- **Vertex** auth is ADC-preferred (install the `vertex` extra: `google-auth`) with a
  `VERTEX_ACCESS_TOKEN` static fallback. It keeps upstream's native `gemini` provider.
- **Conventions adopted from upstream:** Python 3.14, `uv run`, `ruff format` (py314),
  `ty` type-checking (no `# type: ignore`), and a semver bump in `pyproject.toml` for
  any production-file change.

## Still pending at time of writing

Messaging (`messaging/`) reconcile + `AppRuntime` wiring, and the final cutover, are
tracked in `specs/upstream-full-rebase.md`.
