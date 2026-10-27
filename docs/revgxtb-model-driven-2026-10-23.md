# revgxtb: model-driven response architecture

Date: 2026-10-23. Scope: `ctb.rs`, opt-in revgxtb research components.
Status: **Schur algebra, live native response and an opt-in nonlinear H/He
molecular external-RHF prototype are implemented. Physical-forcing compression
has same-scalar derivative and quadratic tail checks. Independent FCI tests
reject general chemical promotion of the native+RHF correction. Nuclear
response, broader physical matching and fresh-geometry runtime remain open.**

The molecular implementation, projection functional, inverse-Schur matching
identity, finite-field experiments, two radial spaces and independent FCI
counterexamples are recorded in
`docs/revgxtb-molecular-external-matching-2026-10-23.md`.
The new `StableResponseCompression` reduces the current physical stiffness
and forcing channels without fitting molecular data. Its error bounds apply
to the declared fixed quadratic response and exclude physical-model error.
The H/He candidate recovers missing transverse polarization but can severely
overpolarize stretched H2 and overbind H3+. No fitted adjustment was used
to hide these failures; the production native model remains unchanged.

## Owner of the electronic energy

The next revgxtb model retains an explicit electronic Hamiltonian and
variational wavefunction. All geometry and density-dependent terms come from
one scalar energy: EHT / ACP / Coulomb / exchange / XC / dispersion plus any
explicitly defined additional response energy. Old g-xTB parameters and
default behavior remain unchanged.

Large-basis reference energies, molecular labels and fitted tensor residuals
are **validation data**. They do not enter the production model's operator,
response-mode selection, Hamiltonian construction or stopping criteria.
The R4/R5 TensorTrain, MolecularTensorTable and ProductTable research
interfaces are preserved, but they are not the proposed new physics owner.
An analytic Gaussian radial table is an immutable physical-integral cache;
its distinction from a fitted energy table must be explicit in metadata.

## Stable-mode elimination from the same physical energy

In legitimate orbital-rotation coordinates x=(p,q), with p explicitly
retained and q high-energy external modes, locally expand one scalar energy:

\[
E=E_0+g_p^Tp+g_q^Tq+
\frac12p^TH_{pp}p+p^TH_{pq}q+\frac12q^TH_{qq}q.
\]

For an independently stable H_qq, analytic elimination gives

\[
q_*(p)=-H_{qq}^{-1}(g_q+H_{qp}p),
\]

\[
E_{\rm eff,0}=E_0-\frac12g_q^TH_{qq}^{-1}g_q,
\quad
g_{\rm eff}=g_p-H_{pq}H_{qq}^{-1}g_q,
\quad
H_{\rm eff}=H_{pp}-H_{pq}H_{qq}^{-1}H_{qp}.
\]

This Schur complement is an exact algebraic reduction of the supplied
quadratic model. There is no fitted approximation in the reduction.
The electronic energy, effective Fock derivative and response Hessian remain
derivatives of the same scalar. It is a *local* expansion; global ground-state
identity, chemistry and geometry transfer require independent checks.

New opt-in Rust API:
`crates/tb/src/xtb/revgxtb/downfold.rs` exposes
`PhysicalResponseBlocks` and `StableSchurDownfold::from_physical_blocks`.
The provider supplies the physical PP, QP and QQ blocks directly, so it need
not materialize a complete parent Hessian. The additional
`StableSchurDownfold::from_hessian_actions` accepts a live matrix-free
response operator; it constructs the necessary blocks through directional
actions and checks cross-block variational symmetry. This API provides
an operator-driven path independent of learned tables, while the cost of
all Hessian actions remains part of full preparation.
Each QQ Cholesky pivot must be
strictly resolved and positive. If an external mode is soft, degenerate or
unstable, the code fails explicitly; that mode belongs in p and remains
variational. No denominator floor, level shift or trained energy correction
is installed.

`RevGxtbResponse::downfold_stable` exists only for the small
preassembled-response/replay path. `reconstruct_into` verifies that all Q
derivatives vanish at the stationary external coordinates. Downfolded
`RevGxtbResponse` supports allocation-free energy/gradient evaluation.

## Live native provider and the external-space boundary

`revgxtb/native_response.rs::NativeOrbitalResponse` now builds
(g_p,g_q,H_pp,H_qp,H_qq) from the current g-xTB complete scalar and physical
Fock. It includes the actual exchange, charge, spin, repulsion and revD4
responses plus the moving-orbital Fock commutator. The density derivative
uses two central-difference steps and Richardson extrapolation, with explicit
step-change/asymmetry gates. It is a numerical response provider.

P/Q currently partition occupied-virtual rotations **within the native AO
span**. Eliminating Q reproduces that same native quadratic response. It does
not restore absent hydrogen p or carbon d basis functions, reproduce a
large-basis teacher, or add a new electronic correction to converged g-xTB.
The next provider for genuinely external AOs still needs an explicit physical
functional outside the native span and consistent replacement/subtraction of
already represented terms. Native Fock matrices alone cannot define that
new external block.

An independent, model-driven **single-electron** external-space proof is now
implemented in `revgxtb/hydrogenic_sternheimer.rs`: the exact Coulomb
Sternheimer equation yields one p-like radial response orbital for each
Cartesian direction and reproduces H 1s polarizability 4.5 a0^3 (and Z^-4
hydrogenic scaling), without molecular fitting or external datasets. It has
four passing release Rust tests and independently checks the differential
equation and finite-field curvature. This prototype cannot yet be applied
as a molecular g-xTB correction because the multi-center Hamiltonian and
native-response double counting have not been established. Full derivation,
results and boundaries: `docs/revgxtb-hydrogenic-external-response-2026-10-23.md`.

The native provider is opt-in, borrows the geometry owner, keeps the stored
SCF state unchanged, conserves each spin's particle number and rejects
fractional/thermal occupations. It accepts a one-electron field through the
single scalar E_native+Tr(P V). Every nonlinear trial re-evaluates that scalar;
no Schur relaxation is added a second time. Trial charges/multipoles are
refreshed; its canonical energies and weighted densities remain unqualified.

Decide modes from orbital curvature/physical coupling and a verified
external-residual bound. A low small-space SCF residual is insufficient.
Differentiable geometry-dependent projectors require their own derivatives.
A fixed semilocal polarizability kernel cannot reproduce all nonlocal exchange
or arbitrary charge-transfer response. The local correction must specify
which physics it replaces or subtracts to avoid double counting EHT/ACP/TB.

For an optional subsequent compression, write the screened contraction as
`L^(-1) H_qp` (where `H_qq=L L^T`) and use singular values in that
whitened physical metric. The discarded singular spectrum bounds the
quadratic kernel error, while the gradient remainder must be bounded
independently. A Tucker/TT factorization can compress higher-dimensional
**analytic** radial/charge/environment operator coefficients after their
physics, derivatives and symmetry are established. No empirical molecular
energy fit is required for the factorization.

The immutable database should store atomic Gaussian basis descriptors,
quadrature/radial factors where derived from integrals, algebraic
normalizations, parameter provenance, domains, units, version/hash and
validation thresholds. Keep teacher wavefunctions/energies solely in
separate reference artifacts. Avoid persisting geometry-specific parent
Focks, charge states or molecular response modes as runtime training tables.

## Existing measured constraints

The R9 cached Li-benzene full solve on the declared R6-controlled
WB97M-V/def2-TZVP target took 51.092 s (two-pair median) and cached
about 486 MB RI data; the water case took 0.732 s. The full-state
40 ms fresh-geometry gate is still open. R8 reduced dimensions but
retained expensive parent Gaussian/RI, XC and VV10 generation and
failed the target full-space orbital stationarity test.

The new Schur implementation removes *stable response variables after
physical blocks are obtained*. It does not yet eliminate the upstream
primitive integral work and does not imply a net speedup, improved
chemical accuracy, or a new accepted periodic model. The correct next
measure is end-to-end physical-block generation + a single variational
SCF + independent online error bound. Measure total new primitive
recurrences, quadrature visits, wall time, peak RSS and matched-accuracy
energy/gradient errors before any default change.

## Local tests and remaining gates

`crates/tb/tests/revgxtb_downfold.rs` tests exact scalar/gradient
envelope identities, reconstruction, Q stationarity, charge/mode
bookkeeping, disconnected size consistency, unstable-mode errors, and
five real six-mode response fixtures from R3/R6. Existing R6/R7/R8/R9
source evidence and failed experiments remain unchanged.

The native g-xTB block provider and same-native-functional counting are now
implemented and validated for the selected finite systems. Still open:
external-AO physical model and its matching to the native energy; analytic
density and geometry response; finite-temperature/periodic extension; broad
chemistry validation; and 40 ms complete-cost acceptance. Production defaults
remain unchanged. See `docs/revgxtb-native-response-2026-10-23.md`.

## Initial Schur-only validation, 2026-10-23

On the existing Apple host, locked/offline release tests used the repo
`target/response-vendor` overlay. The process-local
`DEVELOPER_DIR=/Library/Developer/CommandLineTools` selects the installed
Command Line Tools and avoids changing the system developer selection.

- New `revgxtb_downfold`: **5 passed, 0 failed**. Includes exact
  energy/gradient identities, explicit soft-mode rejection, an operator
  matrix-vector callback/adjoint gate, size consistency and five frozen
  molecular-response fixtures.
- Existing `revgxtb_response`: **4 passed, 0 failed**.
- Existing `revgxtb_replay`: **2 passed, 0 failed, 1 opt-in benchmark ignored**.
- Independently, NumPy full-Hessian vs Schur reductions of five frozen
  six-mode cases under two distinct retained subspaces yielded maximum
  energy difference 2.84217e-14 Ha, maximum full orbital gradient
  8.88178e-16, and minimum eliminated-block eigenvalue 0.690573 Ha.

That initial Schur-only round performed no new electronic SCF or geometry
benchmark. The subsequent live-provider round solved LiH/water native SCFs,
checked scalar orbital curvatures, and independently relaxed finite-field
states using the complete nonlinear native energy. Initial and failed run
artifacts remain preserved. High-level target chemistry, nuclear derivatives
and fresh-geometry performance acceptance remain open.
