
## Changelog - Agents7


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


### v9.25.15 - 7th November 2026

- `README.md` is a short overview (86 lines, was 3,377): what agents7 is,
  the agent types, installing, one example, and links. Its reference
  sections moved unchanged to new pages:
  - `docs/agents.md`: building agents.
  - `docs/providers.md`: LLM providers.
  - `docs/operations.md`: cost, caching and logging.
  - `docs/pipelines.md` and `docs/tools.md`.
  - `docs/evaluation.md`.
  - `docs/chat-agents.md`.
  - `docs/architecture.md` and `docs/development.md`.
- `CLAUDE.md` and `.claude/rules/committing.md`: user-facing changes are
  documented on the `docs/` page; the README stays an overview (owner,
  7th November 2026).


### v9.25.14 - 7th November 2026

- Added `docs/agent-packages.md`: how an agent in its own repository
  depends on an agents7 tag and shows up in agents7-ui. The example agent
  is `github.com/carlospinto4p/agent-sentiment_classifier`.
- Removed `docs/repository-split.md` and `docs/superpowers/`, internal
  planning notes; `README.md` and `CLAUDE.md` point at the new page.


### v9.25.13 - 7th November 2026

- Removed `samples/sentiment_classifier/`. It is now its own package at
  `github.com/carlospinto4p/sentiment_classifier` (step 3 of
  `docs/repository-split.md`), with its own output model and an
  `agents7.agents` entry point. `agents7.models.demo.Sentiment` stays:
  `examples/configs/demo_sentiment_classifier.yml` and the tests use it.
- `docs/repository-split.md`: status updated to steps 1 to 3 done.


### v9.25.12 - 7th November 2026

- `.claude/rules/testing.md`: the SQLite fixture line states the
  session-scoped template pattern itself instead of pointing at a rule
  that is not in this repository.


### v9.25.11 - 7th November 2026

- `CLAUDE.md`: restored what v9.25.10 had dropped or changed from the
  old repository's file: the Shell Commands, Project Configuration,
  Versioning / Release and Testing sections, the "describe changes"
  and `uv pip install -e .` steps, running the integration suite on
  every change, and the auto-fix lint command. Removed a release-tag
  step v9.25.10 had added on its own.
- `.claude/rules/optimization-areas.md`: restored the "sequential LLM
  calls that could be batched" signal, lost with a broken fragment.


### v9.25.10 - 7th November 2026

- Added the project's Claude Code setup, carried over from the old
  combined repository and cleaned for a public repository:
  - `CLAUDE.md`: written for the framework alone.
  - `.claude/rules/`: committing, versioning, testing, the review-area
    notes, `metrics-completeness.md` and `measurement-needs-history.md`,
    with paths at the repository root and the UI-only Svelte notes
    left for the UI's repository.
  - `.claude/skills/validate-guarded-scene/` and its `.opencode/`
    command.
  - `.claude/settings.json`: tool permissions.
- Added the pre-commit setup: `.pre-commit-config.yaml` (ruff pinned to
  v0.15.9, changelog and version guards) and `.pre-commit-scripts/`.
- Added `scripts/changelog-add.sh` and `scripts/pre-commit.sh`.
- `.gitignore`: per-machine Claude Code files.


### v9.25.9 - 7th November 2026

- The framework is now its own repository, cut from the monorepo with
  its history kept: the package sits at the repository root and
  `samples/` beside it.
- Added `LICENSE` (MIT), `ruff.toml`, and a `.gitignore` for the new
  layout.
- `tests/test_sample_golden_sets.py`: finds `samples/` at the
  repository root.
- `README.md`: installs a tagged release instead of a subfolder.
- The sample READMEs point at the repository root instead of
  `agents7_framework/`.


### v9.25.8 - 7th November 2026

- `docs/repository-split.md`: the owner agreed the design and answered
  its four open questions; they are now decisions, followed by the
  order of work.


### v9.25.7 - 7th November 2026

- Added `docs/repository-split.md`: the proposed design for splitting
  the framework, the UI and each agent into separate repositories, with
  the owner's decisions so far and the open questions.


### v9.25.6 - 7th November 2026

- Rotated changelog: archived 5 entries to `changelog/2026.md`.


### v9.25.5 - 7th November 2026

- `README.md`: the core dependencies no longer list `cpinto`, removed
  from `pyproject.toml` long ago.
- `changelog/2026.md`: four entries reworded.


### v9.25.4 - 7th November 2026

- Prepared the repository for its public copy on GitHub:
  - `agents/context_guard.py`: the guard prompt's example of joking
    back at a bot accusation now says "Soy un bot con gato y todo"; its
    test checks for it.
  - `pyproject.toml`: the author's email is `carlospinto4p@gmail.com`.
  - `README.md`: installation is from the GitHub repository, since the
    package is not on PyPI.
  - Added a root `README.md` and an MIT `LICENSE`; the samples link to
    the framework folder instead of the GitLab project.


### v9.25.3 - 7th November 2026

- Reworded examples, docs and tests ahead of publishing this
  repository:
  - `README.md`, `docs/chatter.md`, `docs/design.md`, `roadmap.md`,
    `examples/`: the character examples use the sample persona David
    García López.
  - `src/agents7/`: docstrings and comments only; no code changed.
  - `tests/`: fixtures and assertions use David and neutral made-up
    names; the same behaviour is tested.
  - Deleted seven recorded benchmark outputs (`output_guard_*.txt`).
  - `changelog.md`, `changelog/2026.md`, `.claude/rules/`: the same
    rewording; versions, dates and order are unchanged.


### v9.25.2 - 7th November 2026

- The agent catalog moved out of this repository, with its history.
  The generic samples moved from the catalog's `examples/` to
  `samples/` at the repository root:
  - Moved `tests/test_example_golden_sets.py` to
    `tests/test_sample_golden_sets.py`, now walking `samples/`.
  - Removed the catalog-only refinement rule, skill and command,
    which moved with the catalog.
  - `CLAUDE.md`: the Catalog section became a Samples section that
    points at the new repository.
  - `chat-agent-validation.md`, `measurement-needs-history.md`:
    dropped the catalog paths from their triggers.
- Fixed `.pre-commit-scripts/check_changelog_headers.sh`: it read a
  changelog deleted whole as destroyed headers, which blocked the
  move above. It now leaves deleted files out (`--diff-filter=d`).
