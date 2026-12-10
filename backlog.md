# Backlog - Agents7

### 2026.12.08 (found in galanto's tenth read)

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
  **Waiting for a case that produces rejections again** (owner, 10th
  December 2026): on galanto v0.8.4 with agents7 v9.27.0 the probe gave
  0 rejections in 400 guarded replays (galanto commit `2439daa`), so a
  change could not be measured there. Pick this up when a read or probe
  shows retries again; ship the change only with a measurement behind
  it. Priority: MEDIUM. Effort: Small.

