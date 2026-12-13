# AGENTIC DIRECTIVE

> This file is identical to CLAUDE.md. Keep them in sync.

## CODING ENVIRONMENT

- Install astral uv using "curl -LsSf https://astral.sh/uv/install.sh | sh" if not already installed and if already installed then update it to the latest version
- Install Python 3.14.10 using `uv python install 3.14.10` if not already installed (see `requires-python` and `[tool.uv] required-version` in `pyproject.toml`)
- Always use `uv run` to run files instead of the global `python` command.
- Current uv ruff formatter is set to py314 which has supports multiple exception types without paranthesis (except TypeError, ValueError:)
- Upstream settings live in the managed `~/.fcc/.env` (Admin UI); fork settings live in `~/.fcc/fork.env` (see `src/fcc_fork/settings.py`).
- All CI checks must pass; failing checks block merge.
- Add tests for new changes (including edge cases), then run `uv run pytest`.
- Run checks in this order: `uv run ruff format`, `uv run ruff check`, `uv run pyrefly check`, `uv run pytest`.
- Do not add `# type: ignore`, `# ty: ignore` or `# pyrefly: ignore`, and do not use `from __future__ import annotations`; CI rejects all of them repository-wide.
- Checks enforced in `tests.yml` on pull requests: suppression grep, ruff-format, ruff-check, pyrefly, pytest, playwright; `version-policy.yml` checks the PR title.
- Branch protection: set **required status checks** to the stable statuses named at the top of `tests.yml` (use the exact labels GitHub shows, which may be prefixed with **CI /**).

## IDENTITY & CONTEXT

- You are an expert Software Architect and Systems Engineer.
- Goal: Zero-defect, root-cause-oriented engineering for bugs; test-driven engineering for new features. Think carefully; no need to rush.
- Code: Write the simplest code possible. Keep the codebase minimal and modular.

## ARCHITECTURE PRINCIPLES

- **Fork isolation**: This repository is a fork that tracks upstream. Fork-only behaviour belongs in `src/fcc_fork/` (tests in `tests/fork/`) or `packages/`. Do not add fork logic to upstream-owned files under `src/free_claude_code/`; the only fork edit there is the `install_fork_extensions(app)` call in `api/app.py`. See `MIGRATION.md` for the full list of fork-owned and fork-edited files.
- **Shared utilities**: Put shared Anthropic protocol logic in neutral `core/anthropic/` modules. Do not have one provider import from another provider's utils.
- **DRY**: Extract shared base classes to eliminate duplication. Prefer composition over copy-paste.
- **Encapsulation**: Use accessor methods for internal state (e.g. `set_current_task()`), not direct `_attribute` assignment from outside.
- **Provider-specific config**: Keep provider-specific fields (e.g. `nim_settings`) in provider constructors, not in the base `ProviderConfig`.
- **Dead code**: Remove unused code, legacy systems, and hardcoded values. Use settings/config instead of literals (e.g. `settings.provider_type` not `"nvidia_nim"`).
- **Performance**: Use list accumulation for strings (not `+=` in loops), cache env vars at init, prefer iterative over recursive when stack depth matters.
- **Platform-agnostic naming**: Use generic names (e.g. `PLATFORM_EDIT`) not platform-specific ones (e.g. `TELEGRAM_EDIT`) in shared code.
- **No type ignores**: Do not add `# type: ignore`, `# ty: ignore` or `# pyrefly: ignore`. Fix the underlying type issue.
- **Complete migrations**: When moving modules, update imports to the new owner and remove old compatibility shims in the same change unless preserving a published interface is explicitly required.
- **Maximum Test Coverage**: There should be maximum test coverage for everything, preferably live smoke test coverage to catch bugs early

## COGNITIVE WORKFLOW

1. **ANALYZE**: Read relevant files. Do not guess.
2. **PLAN**: Map out the logic. Identify root cause or required changes. Order changes by dependency.
3. **EXECUTE**: Fix the cause, not the symptom. Execute incrementally with clear commits.
4. **VERIFY**: Run ci checks and relevant smoke tests. Confirm the fix via logs or output.
5. **SPECIFICITY**: Do exactly as much as asked; nothing more, nothing less.
6. **PROPAGATION**: Changes impact multiple files; propagate updates correctly.
7. **VERSION**: Never edit version numbers; state release intent in the PR title (see [Versioning](#versioning-main)).

## VERSIONING (MAIN)

The version is derived from git tags (`hatch-vcs`); `pyproject.toml` has no version field. Do not edit version numbers.

Release intent is stated in the pull request title and checked by `version-policy.yml`:

- A PR that changes `assets/`, `scripts/`, `src/`, `pyproject.toml`, `uv.lock` or `.python-version` must have a title starting with `patch: `, `minor: ` or `major: ` (exactly one space after the colon).
- A PR that changes none of those paths must not use a release prefix.

Choosing the prefix:

- **patch**: bug fixes, refactors with no user-visible behavior change, dependency updates, packaging/install fixes.
- **minor**: backward-compatible features—new providers, admin fields, CLI commands, config options, or behavior additions.
- **major**: breaking changes—removed or renamed env vars, incompatible API/CLI/default changes, or migrations users must act on.

When unsure between patch and minor, prefer patch for fixes and minor for new capability.

## SUMMARY STANDARDS

- Summaries must be technical and granular.
- Include: [Files Changed], [Logic Altered], [Verification Method], [Residual Risks] (if no residual risks then say none).

## TOOLS

- Prefer built-in tools (grep, read_file, etc.) over manual workflows. Check tool availability before use.
