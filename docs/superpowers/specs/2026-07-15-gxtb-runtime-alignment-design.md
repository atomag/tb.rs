# g-xTB Runtime and Replay Alignment Design

## Decision

Recovery will no longer advance by replaying every chemistry case or by
decomposing a terminal residual into more candidate terms. The alignment unit
is one named algorithmic boundary. Work advances through this funnel:

1. profile the normal Rust path or one fixed-state replay;
2. identify a call-count, dimension, or complexity discrepancy;
3. capture that exact released-binary boundary with GDB;
4. use checked-in Fortran and targeted Ghidra output to recover operation
   order;
5. pin the boundary with one isolated, non-vacuous test;
6. make one evidence-backed implementation change;
7. run a small generic sentinel panel;
8. run the full closure gate once, at the end.

This is an alignment plan, not a search for another theory term. Residuals and
timings select a boundary to inspect. They cannot authorize a formula,
coefficient, selector, damping law, or fallback.

## Correct recovery target

The target is the complete released g-xTB runtime for every supported element,
with paper/source behavior retained under separate names wherever the released
binary differs. It is not a Ce-specific 10f correction and it is not a target
energy for Ce2O3.

High-angular-momentum coverage is defined by:

- the generic all-29 released `f`-element gate (`Z=58..71` and `Z=89..103`);
- the independent UO2Cl2 actinide coefficient and fixed-state derivative
  captures;
- selected `s`, `p`, `d`, and `f` transform and integral boundaries;
- MnO2 for open-shell accumulation sensitivity;
- TiO2 for a compact periodic performance sentinel.

Ce2O3 remains a conditional high-`l` amplifier. It is run only when a smaller
boundary selects the H0/high-angular-momentum lane. No production branch may
select Ce, lanthanides, actinides, or a particular fixture.

## Two alignment lanes

The investigation exposed two different workloads that must not be compared as
if they were the same program.

### Normal runtime lane

This lane measures pre-SCF preparation, SCF Fock construction, exchange,
energy, eigensolve, and public post-processing. A timing comparison is valid
only on the same x86 host, with the same thread count, the same requested work,
and a matching fixed-state or converged-state boundary. Different SCF basins or
cycle counts invalidate a total-runtime ratio.

### Fixed-state derivative replay lane

This lane replays a captured density, energy-weighted density, potential,
translation list, and derivative writer state. It is allowed to be a
diagnostic entry point, but it must call the same production kernels as normal
runtime. A multi-mode decomposition test is not a benchmark.

## Investigation evidence

### The reported 482-second replay was not a production comparison

The previously reported Ce2O3 number came from a debug test that executes
multiple complete H0 replays. The corresponding optimized three-replay test
finishes in about 3.7 seconds on the current host. This does not prove the H0
path is fast; it proves that debug profile, test harness, and repeated
decomposition dominated the 482-second observation.

The three complete decomposition tests below are useful discovery tools but
are inappropriate default-suite gates:

- `o12_6b_nacoo2_fused_h0_linear_components_localize_first_mismatch`;
- `o12_6d_ce2o3_fused_h0_linear_components_localize_first_mismatch`;
- `o12_3c_10f_3b_ce2o3_density_h0_components_localize_first_mismatch`.

They will become explicitly ignored discovery tests. One-pass derivative
capsules, selected pair boundaries, the all-29 gate, UO2Cl2, live periodic
panels, and public-property gates remain normal closure tests.

### Normal Rust SCF is not currently eigensolver-bound

The current optimized Rust TiO2 sentinel completed 86 SCF iterations. Its
internal timing attributed roughly 52% of the SCF loop to Fock construction,
35% to energy evaluation, and 12% to eigensolve. The released OMP1 and OMP4
runs converge in different cycle counts and basins, so their total wall times
cannot yet be used as a Rust/Fortran speed ratio.

This agrees with the existing Apple Accelerate experiment: replacing the
standard symmetric eigensolver did not materially improve the heavy periodic
cases. The next targets are algorithm topology, duplicate work, and matrix
assembly, not an external LAPACK backend.

### Normal runtime computes inactive paper exchange work

`GxtbExchangeTermWeights::binary_parity_defaults()` makes MFX and OFX zero and
activates the released KFOCK owner. Despite that exclusive ownership:

- `source_generator_for_density_with_shell_charges` first builds complete MFX
  and OFX AO matrices and only then adds KFOCK;
- `energy` evaluates both complete paper energies before multiplying them by
  zero.

Sampling the TiO2 run found this inactive source/assembly work inside the SCF
hot path. This is a strong duplicate-work candidate, but it remains second to
the already proven H0 algorithm discrepancy. Before changing it, a released
call-topology capture must confirm that the default runtime invokes only the
KFOCK owner at the corresponding potential and energy boundaries.

### The H0 replay contains a proven algorithm mismatch

Sampling the optimized Ce2O3 fixed-state H0 replay attributed about 85% of the
active test-worker samples to the fused H0 response, about 65% to the H0
gradient traversal, and about 51% to
`diat_trafo_grad_tblite_source` itself.

The reason is visible in the implementation:

- Rust `crates/tb/src/ceh/diat_trafo.rs` lines 1061-1133 evaluates each
  `O^T S O`-shaped derivative expression with loops over output indices
  `(a,b)` and both contraction indices `(k,l)`. For square dimension `d`, the
  work is `Theta(d^4)`.
- Checked-in `ref/tblite/src/tblite/integral/diat_trafo.f90` lines 119-193
  evaluates every transform as two staged GEMMs. Its work is `Theta(d^3)`.
- The released x86 decompile
  `var/gxtb_recovery/o12_periodic/ghidra_diat_trafo/`
  calls `tblite_blas_level3_mp_wrap_dgemm_` at 15 static call sites inside
  `tblite_integral_diat_trafo_mp_diat_trafo_grad_.V`; it is not using the Rust
  four-index contraction.
- Existing GDB captures bind the same released function to the H0 worker and
  prove the 9x9 `d` shape and the UO2Cl2 square 16x16 caller capacity with its
  active 16x4 `spdf` transform window.

For `spdf`, `d=16`; the quartic contraction grows much faster than the released
staged matrix products. It also changes floating-point parenthesization, so it
is a plausible contributor to last-bit boundary divergence. It is not yet
claimed to explain every remaining numerical mismatch.

This discrepancy is generic in angular momentum and therefore is the correct
first recovery target for heavier elements. It requires no new physical term:
the checked-in Fortran source and named released-binary function already
authorize the exact staged algorithm.

## Alignment architecture

### Source-ordered pure-Rust matrix products

Translate `diat_trafo_grad` in the same four stages and accumulation order as
the checked-in Fortran routine:

1. build `trafomat` and `dtrafomat` once;
2. form `interm_oso`, `interm_doso`, `interm_osdo`, and `interm_odso` with
   ordered two-GEMM products;
3. scale the four intermediate families independently;
4. transform each family back with the same `alpha`/`beta` accumulation
   sequence.

Use the existing pure-Rust `algebra::blas`/`ndarray` GEMM backend. Do not add an
external BLAS or LAPACK dependency. Preserve the distinct CEH compatibility,
checked-in-source, and released-g-xTB harmonic builders; alignment of matrix
product topology must not erase those evidence-backed naming boundaries.

### Observational instrumentation only

Rust timing output will gain narrow buckets and counts for:

- AO Fock assembly;
- dense exchange source/add;
- dense exchange energy;
- H0 overlap-gradient block construction;
- diatomic transform-gradient calls, dimensions, and elapsed time.

Instrumentation must be disabled by default and must not select algorithms or
change values. GDB captures call order, arguments, shapes, and hashes; it is not
used for timing because software breakpoints distort runtime.

### Same-host comparison

Build a pinned x86 Rust release binary and run it in the same native-x86 Colima
VM used by the released executable. Record:

- Rust toolchain and target;
- Cargo.lock SHA;
- builder image digest;
- executable SHA;
- released binary SHA
  `1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26`;
- input SHA, arguments, environment, thread count, CPU description;
- cycle count or fixed-state hash;
- warmups, repetitions, median, and median absolute deviation.

Cross-architecture ARM/x86 wall-time ratios and QEMU/native ratios are
diagnostic only.

## Evidence funnel and stop rules

For each candidate owner:

1. Require one of: a call-count discrepancy, a descriptor/dimension
   discrepancy, a complexity discrepancy, or a named boundary mismatch.
2. Capture only that owner and its immediate caller/return.
3. Export only the selected function from Ghidra. Reuse existing exports when
   they already name the function and binary.
4. Write the isolated failing gate before production changes.
5. Implement the smallest source- or binary-backed correction.
6. Stop if the isolated boundary does not improve; do not broaden the sweep.
7. After two experiments without new argument-level evidence, recapture or
   change the target.

No result may introduce a residual table, fitted scale, element selector,
method fallback, or chemistry-specific route.

## Sentinel matrix

| Sentinel | Purpose | Required comparison |
|---|---|---|
| Water plus one-center H/O/Cl | small finite/runtime sanity | exact boundary and public totals |
| TiO2 rutile | compact periodic performance and SCF work | same-host phase counts; fixed-state comparison if cycles differ |
| MnO2 pyrolusite | open-shell and accumulation sensitivity | exact selected boundaries plus released live gate |
| UO2Cl2 | independent actinide `f` coverage | exact coefficient and H0 derivative capsules |
| all 29 `f` elements | generic domain proof | non-vacuous coefficient/integral response |
| Ce2O3 | conditional high-`l` amplifier only | run after an H0/high-`l` boundary selects it |

## Completion criteria

Alignment is complete when:

- the released and Rust paths have matching call topology and dimensions at
  each changed owner;
- `diat_trafo_grad` follows the released/source staged-GEMM topology rather
  than a quartic contraction;
- binary-default exchange does not execute inactive paper MFX/OFX work;
- focused boundary hashes and existing energy/Fock/gradient/property gates do
  not regress;
- all-29 and UO2Cl2 gates prove the implementation is generic;
- same-host profiles show the selected phase improvement beyond measurement
  noise without moving work to an unmeasured bucket;
- the default suite excludes multi-pass discovery decompositions and the full
  closure suite passes once from clean processes.
