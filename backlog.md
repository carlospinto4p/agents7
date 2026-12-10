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
- [ ] **A guard retry is told why, never what.** `_add_feedback` in
  `src/agents7/agents/guarded.py` sends the regeneration only the
  rejection reason; the guard's `fix` reaches the chatter only in the
  last, fix-guided attempt. In galanto's tenth read, turn 3, the guard
  rejected a reply to a man as "off-topic" while offering the scene's
  goodbye as its fix, and each retry went back to the topic, cooking,
  instead of leaving. Decide whether retries should carry the fix too,
  and measure it on galanto's `scripts/man_cutoff_probe.py --guarded`
  (the guard rejected 28 drafts over ten replays on 8th December 2026,
  `data/man_cutoff/2026-12-08-205646-guarded/` in that repository).
  Priority: MEDIUM. Effort: Small.

### 2026.12.10 (found counting galanto's goodbye rejections)

- [ ] **A guard verdict followed by extra text fails to parse, and the
  reply ships unchecked.** Twice in 30 guarded replays on v9.26.1,
  `deepseek-flash` returned a valid `GuardVerdict` JSON object and
  then more lines after it, and `parsing.py` raised "Invalid JSON:
  trailing characters at line 3 column 1", so `GuardedChatter`
  passed the reply through without a verdict. Seen in galanto's
  `data/man_cutoff/2026-12-10-001828-guarded/` and
  `-001918-guarded/`. Decide whether the parser should take the first
  complete JSON object and ignore what follows, and add a regression
  test. Priority: MEDIUM. Effort: Small.

### 2026.11.07 (found while rewording the changelogs)

- [ ] **`changelog/2026.md` holds the `### v8.1.0 - 5th September 2026`
  entry twice**, near lines 373 and 528. Compare the two, keep one, and
  check whether a neighbouring version's entry was the one meant.
  Effort: Small.
