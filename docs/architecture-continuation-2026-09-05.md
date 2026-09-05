# Architecture continuation: 2026-09-05

> Historical checkpoint through 16:11 JST. Subsequent work retired the orphan
> sources, added reusable STDA preparation, adopted the approved relative-error
> contract, and verified the corrected periodic response boundary. See
> [the five-item closure record](five-item-closure-2026-09-05.md) for current status.
> The measurements and failures below remain evidence for their original binaries.

## Repository state and scope

The remote checkout was read successfully on oskuMac. It is `main`, four commits
ahead of `origin/main`, at `e68e03d5e92c594b4253e991fab926683031d5fc`.
The pre-existing uncommitted D3 package and shared-lattice migration was preserved.
This continuation neither staged nor committed files, rewrote history, nor removed
any legacy orphan source. Six-stage completion is still unaccepted.

## Implemented changes

The D3 split exposed an exhaustive-match compile error in STDA's cached parameter
error cloning. The `Error::D3` branch now preserves the existing external-error
message policy. The data provenance test reads the independent `dftd3` owner with
its original reference-data SHA and upstream source commit unchanged. Public module
classification now checks the shared `mctc::lattice` owner instead of requiring the
removed `tb::cutoff` module. Strict orphan-source detection remains unchanged.

STDA has a public `ResponseInput` boundary with borrowed basis, logical orbital
channels and electric-dipole integrals. Its solver depends on input data rather than
a calculation session. The xTB4sTDA ground-state route remains independent.
g-xTB coefficients and energies are borrowed; unrestricted occupations are also
borrowed, while restricted alpha/beta occupations require one logical O(nao) sum.
The existing degenerate-pair response gauge uses copy-on-write coefficients and
leaves the caller's electronic state unchanged. An explicit-array standalone Rust
example and four public-interface tests exercise closed/open-shell results,
SOS/linear response, allocation addresses, column-major input and invalid data.

WebGPU diagnostics now belong to the calculation context, accumulate across SCF
resets and geometry replacement, and include buffer initialization and explicit
buffer allocation bytes. The unused global last-result slot was removed. A bounded,
calculation-local cache reuses identical immutable uniform buffers without changing
geometry invalidation or numerical kernels. Full payload bytes and lengths form the
cache key. It retains at most 64 buffers of at most 256 payload bytes each.

## Verification ledger

All commands ran offline. Full stdout/stderr and exit codes remain in
`benchmarks/architecture-continuation-20260905-validation.json` and
`benchmarks/architecture-continuation-20260905-validation-followup.json`.
Additional D3 integration tests, the final architecture check and patch checks are
recorded in `benchmarks/architecture-continuation-20260905-final-validation.json`.
The first file preserves the initial migration failures, including those subsequently
fixed; its orchestrator exit status does not stand for the individual command results.

| Verification | Latest result |
|---|---|
| Workspace all-feature libraries, binaries and examples, locked | Passed |
| tb/tb-cli/stda all-feature all-target compilation | Passed after provenance path fix |
| tb library, release, webgpu + gxtb-audit | 1,277 passed; 0 failed; 5 existing ignored |
| STDA library, release, slow-tests | 80 passed; 0 failed; 2 existing ignored |
| New public STDA input tests | 4 passed; 0 failed |
| STDA existing excitation integration tests | 30 passed; 2 original failures; 1 existing ignored |
| dftd3 library | 15 passed |
| dftd4 library | 39 passed |
| revd4 library and model integration | 3 + 5 passed |
| D3/D4 documentation examples | 1 + 1 passed |
| D3 original provenance/digest test | 1 passed |
| D3 owner/reference/periodic/xTB integration | 1 + 1 + 1 + 2 passed |
| Repository architecture policy | 28 passed; 1 original orphan-source failure |
| AST rule tests | 50 passed |
| tb documentation examples | 5 passed |
| tb/stda documentation build | Passed |
| Standalone STDA example | Executed successfully |
| Targeted Rust formatting and git diff --check | Passed |

No numerical fixture, reference value, tolerance or ignore annotation was changed
by this continuation. Existing manual GPU/audit benchmarks remain separately gated;
the new cache/telemetry tests require a real native GPU and have no skip fallback.

The retained STDA failures are the CO2 static linear-response zz component,
19.975505828857 versus 19.975517000000 (absolute error 1.117e-5), and the periodic
Chain ground state, unconverged after 250 iterations at -72.673283946221346 Hartree.
The existing large-cell-limit diagnostic remains explicitly ignored as it was before.
The strict orphan audit still lists these 11 files:

```text
crates/tb/src/calculation.rs
crates/tb/src/scf/shell_coulomb.rs
crates/tb/src/results.rs
crates/tb/src/ceh/workflows.rs
crates/tb/src/calculation/api.rs
crates/tb/src/api/mod.rs
crates/tb/src/xtb/execution.rs
crates/tb/src/xtb/gxtb/scf/resident.rs
crates/tb/src/xtb/system.rs
crates/tb/src/method.rs
crates/tb/src/wavefunction/mod.rs
```

## Final measured GPU comparison

Hardware: Apple M4 Max, 16 CPU cores, 128 GiB RAM. Both binaries used the release
profile and the same `gpu-pipeline-bench` feature configuration. Runs were serial,
with `TB_THREADS=1`, `TB_GXTB_BENCH_EIGENSOLVER=sygvd`, and
`TB_DEBUG_WEBGPU_TELEMETRY=1`. Each cell used three independent processes with
21 repetitions; geometry updates used a warmup followed by 21 updates. Adjacent
A/B order alternated between batches. First observations are excluded from warm
medians. Frozen-restart restoration is outside the operation timer. Fresh-session
timers include method preparation; persistent-session first calls begin after it.

The final build was measured after formatting and integration fixes. Full observations,
commands, process peak RSS and counter payloads are in
`benchmarks/architecture-continuation-20260905-final-paired.json`. Earlier baseline
and intermediate paired records remain intact. Binary SHA-256 values:

```text
before: 9d2bcbeaea39eda0856702c24bb62dd0a27c4fbad7cb3174b97477a3f7698f33
after:  78fc9cb65a6bda27b86ed8b0acc173063c75f13d72739fa8c8b79d73d35dcb2f
```

| Fixture / GPU lifecycle | Warm median ms, before -> after | Peak RSS MiB, before -> after | Explicit buffers/operation, before -> after |
|---|---:|---:|---:|
| CO2 fresh session | 4.514916 -> 4.431479 | 37.453 -> 37.422 | 91 -> 90 |
| CO2 cold electronic state | 1.952958 -> 1.911604 | 32.812 -> 32.688 | 0 -> 0 |
| CO2 fixed restart | 0.514938 -> 0.513645 | 32.688 -> 33.484 | 0 -> 0 |
| CO2 geometry update | 2.708791 -> 2.639125 | 37.500 -> 37.391 | 90 -> 71 |
| 07-mb33 fresh session | 17.371333 -> 17.430396 | 43.500 -> 43.297 | 96 -> 95 |
| 07-mb33 cold electronic state | 9.852854 -> 9.861584 | 37.203 -> 36.781 | 0 -> 0 |
| 07-mb33 fixed restart | 2.185751 -> 2.197229 | 37.109 -> 37.906 | 0 -> 0 |
| 07-mb33 geometry update | 9.679125 -> 9.625083 | 43.891 -> 43.422 | 94 -> 74 |

RSS is the median of three process peaks measured with macOS `time -l`, including
initialization and the process's entire repetition sequence. It cannot be interpreted
as an individual operation's allocation delta. Timing ranges overlap and several
medians increase. No general speedup or whole-program no-regression claim follows.

| Fixture / GPU lifecycle | Host payload bytes, before -> after | Readback payload bytes, unchanged |
|---|---:|---:|
| CO2 fresh session | 28,460 -> 28,444 | 5,184 |
| CO2 cold electronic state | 5,472 -> 5,472 | 4,608 |
| CO2 fixed restart | 1,368 -> 1,368 | 1,152 |
| CO2 geometry update | 24,356 -> 23,908 | 1,728 |
| 07-mb33 fresh session | 492,476 -> 492,460 | 282,576 |
| 07-mb33 cold electronic state | 35,200 -> 35,200 | 269,120 |
| 07-mb33 fixed restart | 7,040 -> 7,040 | 53,824 |
| 07-mb33 geometry update | 464,316 -> 463,852 | 67,280 |

Host payload includes initialization writes plus subsequent queue/belt writes.
Geometry-update initialization bytes decrease by 448 for CO2 and 464 for 07-mb33;
explicit GPU allocation bytes decrease from 33,764 to 33,316 and from 691,352 to
690,888 respectively. Every warm operation made zero new device requests and zero
pipeline compilations. Geometry-dependent storage is still rebuilt.

The first fresh-session medians, including initialization, are 20.120041 -> 19.843375 ms
for CO2 and 34.056167 -> 33.360583 ms for 07-mb33. Device-initialization components
are 8.920459 -> 8.839833 ms and 9.442000 -> 8.928417 ms respectively.

All 2,040 final paired calculations converged. Every corresponding before/after
observation within the same backend had exactly equal energy and iteration count.
Across CPU and GPU, the largest absolute total-energy difference, including geometry
updates, was 1.3878993456728494e-6 Hartree for CO2 and 1.2358600542938802e-6 Hartree
for 07-mb33. These values are observed differences, with no new tolerance introduced.
CPU remains faster for both fixtures in all four measured modes. For example, final
CPU geometry-update medians are 0.478375 ms and 6.515292 ms respectively.

Counters cover API payloads and explicit application GPU buffers. Private driver and
wgpu staging allocations and physical memory-bus traffic are outside this boundary.
No gradients, open-shell GPU workloads, periodic GPU performance, browser/wasm or
larger-system throughput claim is made from these two molecular benchmark fixtures.

## Remaining acceptance work

The STDA input/session boundary and its new tests are implemented. Response workspace
still constructs Cartesian overlap and its Lowdin factor; caching them across requests
requires further work. They are distinct from the ground state's spherical overlap.
No separately parametrized GFN2 response model or new GxtbTda kernel was introduced.

The internal GFN2/g-xTB prepared-state/runtime ownership consolidation and remaining
Arc/matrix-wrapper cleanup are still open. Numerical CO2 and Chain failures need their
own fixes, with unchanged acceptance criteria. Guarded physical retirement of the 11
orphan files remains outstanding. GPU allocation reductions are demonstrated for this
scope, while broader correctness/performance closure and final six-stage acceptance
remain open.
