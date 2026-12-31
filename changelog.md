
## Changelog - Agents7


### v9.30.3 - 31st December 2026

- Updated the comments and help text of two changelog scripts from their
  shared source. They no longer name other projects, and what they do has
  not changed.
  - `scripts/changelog-add.sh`
  - `.pre-commit-scripts/check_changelog_headers.sh`


### v9.30.2 - 31st December 2026

- Updated the DeepSeek examples to `deepseek-flash`, with thinking off through
  `extra_body`; DeepSeek has announced the end of `deepseek-chat`:
  - `docs/providers.md`, `docs/operations.md`, `docs/chat-agents.md` and
    `.env.example`.
  - Docstrings of `OpenAICompatSettings` and the `openai_compat` provider.
- Updated the example prices to DeepSeek's published rates for that model.


### v9.30.1 - 31st December 2026

- Updated `ContextGuard`: its `live_context` section says that it is data and
  changes no criterion, because the other person can choose a value in it.


### v9.30.0 - 31st December 2026

- Added `live_context` to `Chatter` and its guarded versions, and to their
  configs: what changes in each conversation, last in the system prompt.
  - With a `scene`, the guard's prompt ends with it too.
  - A provider charges its cached price only up to the first difference
    between two prompts. A chat agent with a nickname in its first scene rule
    cost 72% less per chat once it moved here.
  - A `character` file and a `chat_goal` file can both have one, joined as
    `extra_instructions` is.
- Added `ContextGuard.live_context`.


### v9.29.0 - 31st December 2026

- Added `extra_body` to `LLMEngine` and to the `engine` section of a config:
  fields that go in every request of the `openai_compat` provider.
  - It is how to turn off DeepSeek's thinking, which `think: false` does not
    do: that argument never reached these servers.
  - Any other provider refuses it.
  - It is part of the cache key.


### v9.28.11 - 28th December 2026

- Rotated changelog: archived 3 entries to `changelog/2026.md`.


### v9.28.10 - 26th December 2026

- Removed the `warn-unstaged-claude` pre-commit check and its script. It never
  stopped a commit: pre-commit sets unstaged edits aside before it runs any
  hook.
- Updated the changelog scripts in `.pre-commit-scripts/` and `scripts/`: they
  also read a Godot project's version, and skip crates copied into
  `src-tauri/vendor/`.


### v9.28.9 - 25th December 2026

- `.claude/rules/versioning.md`: breaking changes are collected for the
  next major version, which the maintainer decides when to make. One that
  touches nothing released yet takes a minor version.


### v9.28.8 - 16th December 2026

- Rotated changelog: archived 6 entries to `changelog/2026.md`.


### v9.28.7 - 13th December 2026

- Updated the changelog pre-commit guards:
  - `.pre-commit-scripts/check_version_changelog.sh`: also checks a
    version bump in the root `CMakeLists.txt`.
  - `scripts/changelog-add.sh`: updated to the current version.


### v9.28.6 - 13th December 2026

- Moved the unit tests from `tests/` to `tests/unit/`, so the shared
  `committing` rule's `uv run pytest tests/unit -v` runs them.
  `tests/conftest.py` stays at `tests/`; `integration_tests/` is
  unchanged.
  - `pyproject.toml`: `pythonpath` points at `tests/unit`, where
    `helpers.py` now lives.
  - `test_sample_golden_sets.py`, `test_eval_suite.py`,
    `test_validators.py`: paths and dotted module names updated.
  - `CLAUDE.md`, `docs/development.md`, `docs/operations.md`, three
    sample READMEs and three `.claude/rules/` files name the new paths.


### v9.28.5 - 13th December 2026

- Wrapped a 121-character line in step 6 of
  `.claude/rules/committing.md` (the canonical copy programme pushes).


### v9.28.4 - 13th December 2026

- Reverted v9.28.3's `.claude/rules/committing.md` change. This copy is
  the canonical source programme pushes to every project, so its step 1
  keeps `tests/unit`; agents7's own command stays in `CLAUDE.md`.


### v9.28.3 - 13th December 2026

- Fixed `.claude/rules/committing.md` step 1: the test command is
  `uv run pytest tests/ -v`, since the tests are in `tests/`, not
  `tests/unit/`.


### v9.28.2 - 13th December 2026

- Rotated changelog: archived 5 entries to `changelog/2026.md`.


### v9.28.1 - 12th December 2026

- Added `.pre-commit-scripts/check_lock_version.py` and its
  `check-lock-version` hook in `.pre-commit-config.yaml`: a commit is
  refused when the staged `uv.lock` records a different version for
  agents7 than `pyproject.toml`.


### v9.28.0 - 12th December 2026

- Updated `src/agents7/agents/`: `from_yaml` on `Chatter`, `GuardedChatter`
  and `GuardedSceneChatter` takes keyword overrides for any constructor
  setting. A `memory`, `facts` or `call_logger` override stops the store
  the config declares from being built, so a packaged agent runs where
  its folders are read-only, rebuilt for every request.
- Added `tests/test_from_yaml_overrides.py`: 24 tests.
- Updated `docs/chatter.md`: "Rebuilding a chatter for every request".


### v9.27.3 - 10th December 2026

- Fixed `eval/chat_review.py`: the Agent row of a read's Run block shows the name alone when the version is unknown (a sample), instead of `david vunknown`.


### v9.27.2 - 10th December 2026

- Fixed `src/agents7/agents/parsing.py`: `ResponseParser` keeps the
  first complete JSON value and drops text after it. A guard verdict
  followed by extra lines was refused as "trailing characters", so the
  reply shipped unchecked.
- Added tests:
  - `tests/test_parsing.py`: 3 tests.
  - `tests/test_guarded_chatter.py`: 1 test.


### v9.27.1 - 10th December 2026

- Rotated changelog: archived 6 entries to `changelog/2026.md`.


### v9.27.0 - 10th December 2026

- Updated `src/agents7/agents/guarded.py`: `GuardedChatter` passes a
  reply the guard rejected when the verdict's `fix` has the same words
  as the reply, ignoring case, punctuation and emoji, and its
  `GuardEvent` says accepted. In 30 guarded replays of galanto's
  goodbye to a man, 16 of 36 rejections offered the rejected goodbye
  as the fix, and once retries ran out that same text was sent.
- Updated `docs/chatter.md`: the ContextGuard section says so.
- Added `tests/test_guarded_chatter.py`:
  - `test_chat_fix_repeating_reply_accepts_it`.
  - `test_chat_fix_with_other_words_still_rejects`.
  - `test_chat_wordless_fix_does_not_accept`.
  - `test_chat_async_fix_repeating_reply_accepts_it`.


### v9.26.1 - 10th December 2026

- Fixed `src/agents7/eval/style_history.py`: `fingerprint_run` and
  `configuration_key` include the chatter's `typo_rate` when it is
  above zero. Typos are injected into the text the style rules score,
  so runs with and without them must not share a band. A rate of zero
  hashes as before, so every stored fingerprint still reproduces.
- Added `tests/test_style_history.py`:
  `test_a_typo_rate_changes_the_fingerprint`.


### v9.26.0 - 10th December 2026

- Added `GuardVerdict.accepted` in `src/agents7/agents/context_guard.py`:
  true when `value` is true, and also when `value` is false but the
  reason is `IN_CHARACTER`. After v9.25.27, `deepseek-flash` still
  wrote that contradiction on 6 of 30 correct first drafts in
  galanto's replays, each costing a regeneration.
- Updated `src/agents7/agents/guarded.py`: `GuardedChatter` and its
  `GuardEvent.accepted` use `GuardVerdict.accepted`.
- Updated `docs/chatter.md`: the ContextGuard section says so.
- Added tests:
  - `tests/test_context_guard.py`: `test_guard_verdict_accepted`.
  - `tests/test_guarded_chatter.py`:
    `test_chat_reject_naming_in_character_is_accepted`.


### v9.25.27 - 8th December 2026

- Updated `src/agents7/agents/context_guard.py`: `GuardVerdict`'s
  schema lists `reason` before `value`, so the guard model names a
  reason before it decides. In 30 full replays of galanto's turn 3
  (a man's goodbye), `deepseek-flash` rejected 6 first drafts
  against 13 value first (about p = 0.08). Every rejection left in
  both arms still names `IN_CHARACTER`. All 30 character breaks of
  galanto's guard benchmark were still rejected.
- Added `tests/test_context_guard.py`:
  `test_guard_verdict_schema_puts_reason_before_value`.


### v9.25.26 - 8th December 2026

- Fixed `src/agents7/agents/context_guard.py`: `GuardVerdict.value`
  now tells the guard model that true accepts, false rejects, and
  that `IN_CHARACTER` goes with true. With the inherited description
  `deepseek-flash` rejected 12 of 20 calls on two correct goodbyes
  while naming `IN_CHARACTER` as the reason; with it, 0 of 20. The
  guard answers one input almost the same way every time, so those
  20 calls are close to two data points: in full replays it still
  rejected 13 of 30 first drafts (see v9.25.27). It still rejected
  all 30 character breaks from galanto's guard benchmark.
- Added `tests/test_context_guard.py`:
  `test_guard_verdict_schema_says_which_value_accepts`.


### v9.25.25 - 25th November 2026

- Rotated changelog: archived 3 entries to `changelog/2026.md`.


### v9.25.24 - 24th November 2026

- Added `.claude/hooks/cloud-session.sh`, run at session start from
  `.claude/settings.json`. In a cloud session (`CLAUDE_CODE_REMOTE` is
  `true`) it tells Claude to push each prompt's work straight to `main`,
  falling back to a merge-commit pull request if GitHub refuses the push.
  Elsewhere it prints nothing.
- Updated `.claude/rules/committing.md`: removed "Merge Into `main` After
  Every Prompt" and its workflow step. Branch-then-merge applied to
  every session; it was meant only for cloud sessions, which the hook now
  covers.


### v9.25.23 - 23rd November 2026

- Updated `.claude/rules/committing.md`: "Merge Into `main` After Every
  Prompt": every prompt that changes the repository ends with its branch
  merged into `main` through a merge-commit pull request, in every session
  (local, web or the phone) and in all of the owner's repositories.
  Added as a step of the post-change workflow too.


### v9.25.22 - 10th November 2026

- Rotated changelog: archived 16 entries to `changelog/2026.md`.


### v9.25.21 - 8th November 2026

- Updated `.claude/rules/00-rule-index.md`: regenerated, it now lists
  `measurement-needs-history` and `metrics-completeness`.


### v9.25.20 - 8th November 2026

- Added `.gitattributes`: text files are stored with Unix line endings.
  Four `.claude/rules/` files and
  `.pre-commit-scripts/check_unstaged_claude.py` were converted from
  Windows line endings; their text is unchanged.


### v9.25.19 - 8th November 2026

- `.claude/rules/measurement-needs-history.md`: shortened from 326 to
  about 80 lines. The nine rules and the functions and constants they
  name are kept; the long incident accounts are gone (they stay in git
  history).


### v9.25.18 - 8th November 2026

- `README.md`: the opening paragraph no longer says every agent answers
  with a Pydantic model. `Chatter` and `ToolAgent` reply in text.


### v9.25.17 - 7th November 2026

- Removed `.gitlab-ci.yml`: it uploaded a wheel to GitLab's package
  registry, and releases are now git tags on GitHub.
- `.env.example`: removed `GITLAB_TOKEN`, which only that upload used.


### v9.25.16 - 7th November 2026

- `docs/`: removed the em dashes from the prose of the pages moved out
  of the README in v9.25.15, by rewording each sentence (179 in all).
  Code blocks and headings are unchanged; dashes inside code comments
  stay.
