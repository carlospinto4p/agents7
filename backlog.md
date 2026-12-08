# Backlog - Agents7

### 2026.12.08 (found in galanto's tenth read)

- [ ] **A guarded reply can ship the very text the guard rejected.**
  `GuardedChatter._use_fix_or_text` in `src/agents7/agents/guarded.py`
  returns the last verdict's `fix` once retries run out, without
  checking it differs from the rejected reply. In galanto's
  `docs/reads/2026-12-08/andrea.json`, turn 3, the guard rejected four
  replies, offered the right line as its fix three times, and on the
  last check returned the rejected reply word for word as its fix;
  that is what was sent. Decide what to send when the last fix equals
  the rejected text (an earlier fix, or treat it as no fix), and add a
  regression test. Priority: MEDIUM. Effort: Small.

### 2026.11.07 (found while rewording the changelogs)

- [ ] **`changelog/2026.md` holds the `### v8.1.0 - 5th September 2026`
  entry twice**, near lines 373 and 528. Compare the two, keep one, and
  check whether a neighbouring version's entry was the one meant.
  Effort: Small.
