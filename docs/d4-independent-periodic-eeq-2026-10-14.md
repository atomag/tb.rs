# Independent D4: larger systems, periodic cells, and automatic charges

Date: 2026-10-14. Base HEAD: `27582b5c04a6d8831db8efc63a6dc38a0c40aa3f`.
The changes are uncommitted. Unrelated working-tree changes were preserved.

## Delivered interface

The fixed 1024-atom gate is removed from host validation and the CN shader.
`GpuD4` now accepts molecules and Chain/Slab/Bulk periodic cells with explicit
charges. The independent pass has no dependency on the `tb` application or SCF.
Size is bounded by checked shader indices, storage bindings, total buffer sizes,
and device workgroup dimensions. The default context requests the adapter's
supported storage/buffer limits. A shared caller device retains its own limits.

`EeqGpuD4::d4(context, &structure, options)` computes EEQ2019 charges from the
geometry and `structure.total_charge`. The result includes the charge response
in Cartesian gradients and strain. No per-atom charge input or electronic SCF
calculation is required. `EeqGpuD4::new` also accepts explicit D4S/revD4 models.
revD4 with EEQ2019 is an explicit alternative charge model; it does not reproduce
native g-xTB self-consistent electronic charges by construction.

| Boundary | External-charge GPU dispersion | Automatic EEQ2019 workflow |
|---|---|---|
| Molecule | Supported | CPU-f64 EEQ + GPU dispersion + CPU-f64 response |
| Chain | Supported | Explicit error; external charges required |
| Slab | Supported | Explicit error; external charges required |
| Bulk | Supported | CPU-f64 Ewald EEQ + GPU dispersion + CPU-f64 response |

The automatic path is explicitly hybrid. It does not claim device-only charge
solution. No 3D Ewald charge law is substituted for a chain/slab boundary.
Native targets expose the synchronous automatic-charge workflow; browser
execution and hardware backends other than Metal remain unverified.

## Numerical and ownership decisions

The existing EEQ2019 CPU owner supplies the KKT system and its analytic response:

\[
A\begin{bmatrix}q\\\lambda\end{bmatrix}
=\begin{bmatrix}-\chi_{\mathrm{eff}}\\Q\end{bmatrix},\qquad
A=\begin{bmatrix}J&\mathbf 1\\\mathbf 1^T&0\end{bmatrix}.
\]

A retained f64 LU factorization is reused for charges and the adjoint solve.
For dispersion potential \(v=\partial E/\partial q\), the adjoint solves
\(A^T z=(v,0)^T\). The charge contribution is contracted as
\(z^T(db-dA\,x)\), without constructing a full charge-response tensor.
The returned gradient is

\[
\frac{dE}{dR}=\left.\frac{\partial E}{\partial R}\right|_q
+\sum_i\frac{\partial E}{\partial q_i}\frac{\partial q_i}{\partial R}.
\]

The same chain is applied to the raw strain tensor. EEQ self-energy is excluded
from the dispersion correction. The charge constraint and nonfinite outputs are
checked. `solve_mut` avoids a second adjoint RHS vector. The retained dense LU
matrix uses 8(N+1)^2 logical bytes; factorization remains cubic in the dense case.
Response work still allocates temporary vectors and recomputes the Ewald
response contractions. No allocation-free CPU charge path is claimed.

EEQ coordination and D4 coordination retain their distinct definitions and
cutoffs. Sharing these two quantities would change the charge model. Molecular
and bulk EEQ use the existing Rust owner and checked-in
`ref/multicharge/src/multicharge/model/eeq.f90`, including `get_amat_3d` and
`get_damat_3d`. Reference SHA256:
`a579f32e1617414baceb0eff139cdec306f6eeda186e07b59d5f572e23aa15e5`.

Periodic dispersion uses explicit physical neighbors (atom, lattice image).
Each central atom owns its derivative; pairs carry one-half energy/virial and
unordered neighbor triples carry one-third. Repeated base-atom indices can be
distinct physical sites. This permits correct self-image pair and ATM terms in
single-atom cells. Legacy TB explicit-task multiplicities remain unchanged.
The shared pair/ATM equations and independent f64 scalar/finite-difference
oracles validate the new counting. Supercell extensivity is checked separately.

Host coordinates are wrapped into a central cell. The image bounds follow
`ceil(R*norm(inverse_cell_row))+1`, covering skew cells and wrapped pair offsets.
A single metadata buffer holds Cartesian translations and integer image indices.
The pair/ATM image stencil is a prefix of the CN stencil, so longer CN cutoffs
do not enlarge the inner ATM traversal unnecessarily. Images are retained until
the cell changes. Caller-owned GPU coordinates must be canonicalized by their
producer before the zero-copy route is used.

The pass keeps six dispatches in one compute pass and the existing 16 owned GPU
allocations (14 with caller-owned coordinates/charges). The image table extends
an existing buffer; no additional persistent GPU allocation is introduced.
Reference weights and direct response storage still share disjoint-lifetime
scratch. Two-dimensional dispatch supports work sets exceeding a single dispatch
axis. A forced-small-grid hardware test checks all output identities.

Same-cell geometry replacement reuses GPU buffers. EEQ geometry updates rebuild
the charge factorization. `EeqGpuD4::replace_geometry` supports changed cells or
topology transactionally while sharing context pipelines. Invalid updates retain
the previous state. Low-level `GpuD4` callers prepare a new pass when the cell changes.

## Measured time and memory

Apple M4 Max / Metal, release build, compensated f32 dispersion. Mixed C/O/N/H
grids use 3.1/3.3/3.7 Bohr spacings. Periodic cells use the corresponding diagonal
cell lengths. CN/pair/ATM cutoffs are 12/12/6 Bohr; switch widths are 2/1 Bohr.
ATM is enabled in every row. The exact fixture is in
`crates/dftd4/examples/d4_expanded_cost.rs`.

Each case ran in three isolated serial processes, each with warmup and seven
measured evaluations. Rows report the median of process medians. Warm total
includes GPU execution, terminal readback, and the CPU charge-response chain.
It reuses the same geometry's charges and LU. The charge-solve column is paid
at preparation and again when geometry changes. Context creation and cold
shader costs are excluded from warm timing and retained separately in raw data.
Each stage median is independent, so displayed stage medians need not sum exactly.

| Case | N | Charge solve ms | GPU + readback ms | Charge response ms | Warm total ms | Peak RSS MiB | GPU buffers MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Molecular D4, EEQ | 65 | 0.061 | 0.930 | 0.080 | 1.014 | 24.56 | 0.186 |
| Molecular D4, EEQ | 256 | 1.291 | 2.264 | 0.743 | 2.994 | 25.59 | 2.215 |
| Molecular D4, supplied q | 1025 | 0 | 5.455 | 0 | 5.455 | 24.95 | 32.917 |
| Molecular D4, EEQ | 1025 | 59.651 | 5.814 | 8.115 | 13.911 | 41.33 | 32.917 |
| Molecular D4, supplied q | 3073 | 0 | 21.785 | 0 | 21.785 | 25.86 | 290.746 |
| Bulk D4, EEQ | 32 | 4.666 | 5.893 | 6.089 | 11.976 | 24.56 | 0.066 |
| Bulk D4, supplied q | 64 | 0 | 7.555 | 0 | 7.555 | 24.56 | 0.185 |
| Bulk D4, EEQ | 64 | 17.067 | 8.082 | 21.908 | 29.990 | 24.64 | 0.185 |
| Bulk revD4, EEQ | 32 | 4.668 | 5.885 | 6.076 | 11.967 | 24.64 | 0.078 |

Peak RSS is measured with `wait4` for each process; the table uses the median
of the three process peaks. GPU bytes are owned logical buffers including
retained readback staging. CPU LU bytes are reported separately: for N=1025 the
matrix occupies 8.031 MiB. RSS and GPU buffer totals have different accounting
boundaries and must not be added or equated. No GPU timestamp or cycle count
was collected. Available memory can still make an allocation fail below the
advertised device maximum.

For N=1025 automatic D4, a geometry update costs 59.620 ms before the subsequent
dispersion/response evaluation. For N=64 bulk automatic D4, the update costs
16.772 ms. The warm result therefore does not represent a new-geometry total.
Periodic CPU Ewald response is the largest measured stage for the 64-atom bulk
case. It remains a target for later reuse/parallelization work.

A separate frozen-old/new A/B/B/A molecular comparison keeps the previous
fixture and 30/12/6-Bohr cutoffs unchanged. Compensated resident time changes
from 0.3854 to 0.3976 ms at N=65 (+3.17%) and from 1.2266 to 1.2447 ms at
N=256 (+1.47%). Native f32 changes are +3.39% and +4.59%. This expansion has
small measured molecular overhead; no zero-overhead claim is made.

## Acceptance and remaining boundaries

The final package gate passes 44 unit tests, 11 GPU integration tests, five
revD4 compatibility tests and two doctests. Three existing opt-in tests remain
ignored: two benchmarks and the previously documented raw-C6 derivative precision
diagnostic. The expanded tests add automatic-charge finite differences with a
nonzero charge chain, periodic gradients and all nine strain components,
single-atom image triples, 18 model/boundary/ATM-policy cases, image relabeling,
supercell replication, state replacement and dispatch capacity checks.

All 42 selected existing TB D4 tests pass (38 owner/resident tests plus four
direct-shader tests). The precompiled SPIR-V integration check passes. Existing
acceptance tolerances were unchanged. The initial single-atom ATM fixture had
no triangle within its cutoff; a denser fixture made the check nonvacuous and
then passed. No production formula was fitted to that test.

On the small periodic fixture the maximum observed pair-energy error is
2.38e-9 Hartree and the maximum ATM error is 2.19e-11 Hartree. Periodic fixed-q
finite-difference gradients/strain pass their 3e-6 scaled tolerances; automatic
charge response passes 4e-6. A separate 1025-atom one-reference revD4 case gives
energy -0.4009995472533774 Hartree versus the f64 scalar -0.4009993870984294.
The 3073-atom measured path also exercises actual multi-axis coefficient dispatch.

Pair factors still use O(N^2) storage, and dense image-triple traversal retains
cubic worst-case arithmetic. Very large/small/skew cells can exceed image/index
budgets. Existing f32 input limits (centered coordinates +/-4096 Bohr, |q|<=128,
minimum distinct-site separation 0.01 Bohr) remain. Compensated accumulation is
not full f64 elementary arithmetic. Chain/slab automatic charge models are not
implemented. Full physical periodic g-xTB admission remains a separate feature;
this work changes the independent dispersion library only.

## Reproducibility

Final frozen benchmark SHA256:
`821fa775811da6b52f8bdae3e6796e95aafd94dc6e3678375736bad5641b23cc`.
`benchmarks/d4-expanded.py` runs phase/RSS measurements with an eight-second
per-process cap. `target/d4-expanded-20261014/final-build.json` records the build
command and 44 source hashes. `final-*/summary.json` retains all raw process and
stage measurements. `validated-summary.json` independently checks medians,
charge conservation, binary identity and final source stability.
`molecular-abba-final.json` contains the regression comparison. Test records are
`package-final.json`, `tb-integration.json`, `tb-direct.json`, and `precompiled.json`.
Scoped `git diff --check` passes. No commit or push was requested for this step.
