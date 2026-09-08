# ctb.rs working rules

## MCP execution

- Use osku/MCP for every repository read, edit, command and benchmark. Stay inside the
  project, preserve existing edits, and read the affected implementation/tests first.
- Reuse the known `remote_session_id`. If project tools become `requires_remote_session`,
  instructions disappear, or the catalog collapses, read capabilities with that session;
  if still unbound, reopen the same ID with `project_path`, rediscover the current tool
  schema, then prove recovery with one bounded read or harmless command before writes.
  A sessionless capability query alone proves no outage or lost binding.
- Never guess stale fields. `session` uses `project_path`; `workspace_task` uses
  `action="start"`, workspace-relative `cwd`, and structured program/args through Python.
  If Runtime advertises a core tool but the chat catalog does not expose it, discover that
  exact action with connector `list_resources`, then invoke the loaded tool; do not rebind
  an already-active session. Use explicit read/observe views. No SSH or shell.
- `mcpx_received=true` proves MCPX delivery. Client/schema errors without it are fixed
  against the current schema. UI/context compaction such as `Skipped N messages` is not
  an MCP failure. Missing receipts leave delivery unconfirmed; an explicit platform
  rejection establishes interception. Recover existing task/result/file evidence before
  repeating effects. Record exact errors; consult official MCP docs; preserve approvals.
- Keep calls granular: one coherent edit, test, build or benchmark case. Follow returned
  cursors/offsets for truncated results; do not rerun effects to recover output. After two
  no-progress attempts, change recovery method. Keep Activity concise (<512 bytes/field).
  Use one request ID per result read; serialize shared-target builds/device benchmarks.
- Edit against a fresh SHA with unique matches/ranges. On `STALE_REVISION` or
  `MATCH_NOT_FOUND`, reread and regenerate with a new idempotency key. Compile/test after
  edits and finish or restore partial changes before unrelated work. Reuse idempotency
  keys only for identical requests; honor revision guards and concurrent edits.
- Before a tool-blocked conclusion: discover the exact action, try a session-bound
  bounded probe, and reconcile existing effects. A successful probe ends recovery:
  resume the task. Never infer global failure from transcript omissions or stale reports.
  Incident and evidence: `plans/mcp-false-halt-incident-2026-09-07.md`.

## Numerical correctness

No silent fallback. Unsupported physical features remain explicit errors. Production
formula or numerical-wiring changes require a rendered paper/SI equation, checked-in
`ref/tblite` source, or named released-binary boundary capture. Record provenance and
pin an isolated non-vacuous test before integration. Residuals localize discrepancies;
they never justify fitted corrections. Preserve units, signs, coefficients, matrix
layouts, symmetry, AO/shell mappings, generation ownership and SCF policy. Validate
derivatives against reference gradients or finite differences.

## Rust and performance

Keep changes local and allocation-conscious; avoid unrelated refactors, wrappers and
borrow-checker clones. Optimize measured work, data layout, locality, allocation and
memory traffic with simple compiler-friendly loops. External LAPACK/FFI is out of scope
unless explicitly requested; the March 2026 Accelerate trial did not materially improve
the tested heavy periodic cases. Match tblite integral recurrence, including translated
g-shell branches, while testing currently unused branches directly against source.

## Acceptance and delivery

Implementation, numerical acceptance and performance acceptance are separate gates.
Reopen weak or historical gates after relevant source changes; compilation, zero selected
tests, unavailable-device skips and same-backend A/B identity do not prove numerical
correctness. Check nonfinite/error paths, reset/restart, geometry invalidation, state
materialization and public consumers. Run the smallest falsifying tests first, then widen
only for changed behavior, failures or remaining risk; include affected doctests. The
maintained WebGPU library gate is `benchmarks/gxtb-fast-regression.py`: build <=30 s,
serialized resource-sensitive tests <=55 s with an 8 s/test hard limit, complementary
CPU tests <=30 s. A timeout is a regression to localize; do not raise caps to make it pass.
Benchmark-scale/full finite-difference audits stay opt-in or release-acceptance gates.

Performance claims require immutable source/binary/input provenance, isolated serial
reversed A/B cases, wall time, absolute/relative change, peak RSS, cycles/errors and
telemetry. Separate cold, warm, restart, geometry and product-materialization costs.
API bytes measure payloads; host wait includes device work. Keep paper and binary
behavior distinct in provenance and tests.
Investigate regressions without loosening tolerances. Update the tracklist with actual
evidence and unresolved gates; never mark unverified work complete. Commit only when
requested, after validation.
