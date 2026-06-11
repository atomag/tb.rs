# g-xTB Step-Back Audit

Date: 2026-06-11

This note answers the current strategic question: what mismatches have we
actually found, how does the Rust implementation compare with the g-xTB paper and
SI, what is already implemented, what is still waiting, and what order should the
remaining work follow.

The source-of-truth order remains:

1. Paper/SI for decomposition, equations, naming, and expected data flow.
2. Open reference implementations for published submodels: `ref/multicharge`,
   `ref/qvSZP`, and `ref/ptb`.
3. `ref/xtb-gxtb` binary/decompile evidence where g-xTB has closed tables,
   closed implementation details, or paper/binary disagreement.
4. Safe Rust using the existing `tblite` structure, `ndarray`, and `nalgebra`.

The corrected equation parse for this audit is in
`papers/gxtb-supporting-information.manual-parse.md`. The implementation-facing
notes are in `docs/gxtb-manual-equation-audit-2026-06-11.md`. Both are based on
manual inspection of rendered SI page images under `tmp/gxtb_si_equation_pages/`;
no OCR output is used for the corrected formulas.

## Bottom Line

Yes, we have real mismatches. They are narrower than they were a day ago, but
they are still large enough that a public `gxtb` calculator would be premature.

The strongest mismatch is H0 state/full-matrix parity. The paper-level H0 shape,
table layout, diatomic transform, final writeback, H0 q-vSZP exponent scaling,
decoded primitive coefficient columns, and q-vSZP callback formula are now
mostly aligned. A focused Rust fixture now reproduces the binary raw
`overlap_cgto` source values for water O-H and H-H when the ARM64-probed
qeff/normalization callback states are injected. Production H0 q-vSZP basis
lowering now applies the same descriptor self-normalization, and the seeded
source-block reducer reproduces the captured O-H/H-H post-transform source
values with max error `3.330669073875e-16`. The binary still differs from the
current production builder because Rust does not yet produce those
path-specific qeffs itself. The next work is not another broad H0 table pass; it
is recovering the exact q-vSZP charge/router feeding the recovered helper.

The second mismatch is state ownership. The paper says the normal q-vSZP charge
input `q_A` is predicted by EEQBC, and SI Sec. 1.4 says q-vSZP, EEQBC,
D4S-rev, and internal H0/repulsion/TB/MFX CNs are distinct. Rust stores the
right channels, but `GxtbPreScfState` can still be built from caller-injected
q-vSZP charges/CNs, and `repulsion_energy_from_eeqbc_state` still routes cached
EEQBC CN into repulsion. Those are acceptable transitional hooks, but they are
not paper-complete production state.

The third mismatch is the repulsion effective charge formula. SI Eq. 53 includes
a quadratic EEQBC-charge term. The decompiled slice currently validates only the
linear binary path. Rust follows the binary path for parity, but the quadratic
term remains an explicit audit item.

The fourth mismatch is now the q-vSZP charge source, not the q-vSZP formula.
SI Eq. 28 and the open `ref/qvSZP` implementation indicate a CN-charge cross
term, and the ARM64 `cgto_update`/`get_qeff` probes confirm the executable also
computes `k3 * CN * q`. The executable helper keeps the standalone q-vSZP
quadratic sign convention and guarded square root, so Rust follows
`k0*(q - k1*q^2) + k2*(sqrt(CN + 1e-12)-1e-6) + k3*CN*q`. The remaining
paper/binary audit is why the binary charge scalars entering q-vSZP differ from
the current Rust EEQBC solve for the same water fixture.

Progress is still meaningful: EEQBC finite/PBC charge solves, normal q-vSZP
lowering, H0 q-vSZP descriptor materialization, non-gradient repulsion, H0
table/object shape, and local ACP are implemented with real references. What is
waiting is the first trustworthy one-electron matrix (`H_EHT + H_ACP`), then
shell populations and the first SCC terms.

## Current Mismatches

### H0 Source-Block Parity

This is the active numerical blocker.

The paper anchor is SI Sec. 1.7, especially Eqs. 62-67: the EHT Hamiltonian is
`Tr(H_EHT o P)`, offsite entries use shell-energy averages, angular Wolfsberg
scaling, shell polynomials, and a diatomic-frame scaled overlap.

The binary probes now rule out several suspects:

- H0 object slots for self-energy, CN shift, reference occupation, radius,
  `hscale`, sigma/pi/delta scales, `shpoly2`, and `shpoly4` match the recovered
  tables.
- `diat_trafo` matches the binary for the first O-H block.
- Final symmetric writeback matches the binary loop: `old + scale * source`.
- The immediate binary path is `overlap_cgto -> slice copy/reuse -> diat_trafo
  -> writeback`, not the earlier adjacent `multipole_cgto` probe.

The remaining mismatch is no longer the first O-H/H-H source block when binary
qeffs are supplied. It is the charge/router state that creates those H0 qeffs,
plus residual full-matrix scalar/branch differences after that router is
ported.

The newest `h0-overlap-cgto` dump decodes the actual Fortran `cgto_type`
payloads passed to the immediate H0 `overlap_cgto` path returning to
`0x1001a4238`. The direct argument words are stack descriptors; dereferenced
pointer candidates decode to the real H s, O s, and O p CGTOs. Their exponents
match `ref/qvSZP/q-vSZP_basis/basisq_gxtb` multiplied by the extracted
`H0_QVSZP_EXP_SCALE` tables exactly for the water H0 path:

- H s: ratio `1.0620846674` for all eight primitives.
- O s: ratio `1.0279753385` for all six primitives.
- O p: ratio `1.2723840699` for all six primitives.

The contraction coefficients also revealed a paper/binary distinction. The
decoded H0 source CGTO payload stores a primitive-normalized base coefficient
block and an adjacent primitive-normalized q-vSZP charge-coefficient-looking
block. Rust currently implements the H0-specific raw-payload preparation as
`(base + qeff*qcoeff) * primitive_gaussian_normalization(l, alpha_scaled)`,
without the generic q-vSZP shell self-normalization, and tests the neutral
decoded H s, O s, and O p coefficient sentinels plus nonzero-qeff adaptation.

A newer probe narrows this further. The ARM64 `overlap_cgto` function does not
multiply the decoded raw `cgto_type` coefficient array directly. It first calls
compiler descriptor callbacks and stores per-argument temporary coefficient
arrays; the primitive loop multiplies those materialized arrays. The corrected
`h0-overlap-materialized` probe stops just after those callbacks at
`0x1000dc1d8` and captures the first eight water H0 overlap calls. For the first
O(s)-H(s) source call, the binary overlap loop sees O(s) coefficients
`[-1.342634393091, 1.140219598446, 0.301416280111, ...]` and H(s)
coefficients `[0.036515103352, 0.063899161322, 0.114115149056, ...]`; for the
first O(p)-H(s) call it sees O(p) coefficients
`[2.003039566869, 2.435552738066, 1.772937516429, ...]`.

The x64 `qvszp_get_coeffs` decompile resolves the descriptor callback formula:
`out[i] = normalization * (base_coeff[i] + qeff * qcoeff[i])`. Fitting the
ARM64 materialized arrays against the decoded raw base/qcoeff columns reproduces
them to roundoff. The first water calls expose normalization/qeff pairs of
O(s) `1.182448778192427` / `-0.0370214699409933`, H(s)
`0.5975241203560476` / `0.3062218254099106`, and O(p)
`0.632543435121114` / `-0.03702146994098896`. Therefore the immediate mismatch
is not the q-vSZP callback formula. A new non-ignored Rust test,
`gxtb_h0_qvszp_descriptor_states_reproduce_binary_overlap_source_block`,
materializes those probed O(s), O(p), and H(s) descriptor states into `Cgto`
objects and reproduces the binary raw source values O(s)-H(s)
`0.5095849069868829`, O(p_y)-H(s) `0.23588876067932163`,
O(p_z)-H(s) `0.35485100782268475`, and H(s)-H(s)
`0.22394101782707865`. Production `gxtb_h0_basis_set` now applies the same
overlap-derived descriptor normalization, so the remaining mismatch is the
H0-specific charge/router state supplied to that callback.

The direct `qvszp-get-coeffs` callback-state probe confirms the fitted
immediate-overlap state and adds one important constraint for the production
design: the adjacent `multipole_cgto` callbacks inside the same H0 entry use a
different state. For water, immediate `overlap_cgto` sees O qeff
`-0.03702146994098871` and H qeff `0.3062218254099106`, while the adjacent
`multipole_cgto` path sees O qeff `-0.07690875892375719` and H qeff
`0.45338274732884193`. The normalizations differ as well. The descriptors differ
too: immediate H0 overlap uses the H0 exponent-scaled q-vSZP descriptor, while
the adjacent multipole path uses the normal unscaled q-vSZP descriptor. That
means the Rust state should not be modeled as one atom-level qeff array reused
by every H0-adjacent integral, and it should not model every H0-adjacent
callback as one shared H0 descriptor either. It needs the same
descriptor/state boundary the binary uses, or an exactly equivalent safe Rust
representation of that boundary. Rust now has that first representation for
non-gradient coefficient materialization: it preserves normal and H0-scaled
two-column descriptors, uses `overlap_cgto` self-overlap to reproduce
`get_normalization`, and materializes the probed binary coefficient arrays. The
remaining state gap is the charge/router and its path-specific descriptor
selection in the H0 source-block builder.

That closes supplied-qeff H0 source-block parity for the first water O-H/H-H
blocks. The ignored source-block reducer now seeds the scan with the probed
callback qeffs and reports `qeff_O=-0.03702147`, `qeff_H=0.30622183`, and
max source-block error `3.330669073875e-16`. Therefore the proven remaining H0
mismatch before full matrix parity is the charge/router: production must compute
the charge state that yields those path-specific qeffs instead of relying on
probe-injected state.

Implementation implication: do not expose a runnable `gxtb` calculator until
q-vSZP charge routing and full H0 matrix parity are resolved. The first one-electron
matrix would otherwise bake in a wrong basis/source-state contract.

### Paper H0 Polynomial vs Binary H0 Object

The paper anchor is SI Eq. 67, which describes a first-order shell polynomial.
The recovered binary H0 object carries three polynomial slots: the legacy
square-root slot, `shpoly2`, and `shpoly4`. Runtime evidence shows the g-xTB
base square-root slot is zero while `shpoly2` and `shpoly4` are non-zero.

Rust currently follows the binary object contract. This is the right parity
choice, but it must remain documented as a closed implementation extension to
the printed Eq. 67 rather than treated as a paper-derived formula.

### q-vSZP Effective-Charge And Charge Source

The paper anchor is SI Sec. 1.2 Eq. 28. The extracted text and the standalone
`ref/qvSZP/src/write_output.f90` implementation both express the last q-vSZP
descriptor contribution as a coordination-charge cross term. ARM64
Ghidra/Rizin for `___tblite_basis_qvszp_MOD_get_qeff` and the live
`cgto_update` probe recognize:

```text
qeff = k0*(q - k1*q^2) + k2*(sqrt(CN + 1e-12)-1e-6) + k3*CN*q
```

The helper formula is therefore closed for the current binary. The unresolved
part is the charge source: the binary enters q-vSZP for water with O/H charges
`-0.33341855227710043` / `0.1667092761385502`, while the current Rust EEQBC
solve gives `-0.2902287581598819` / `0.14511437907994093`.

Implementation implication: recover the charge-model/router caller of
`qvszp_get_qeff` together with the H0 q-vSZP route. This audit is upstream of
H0 source-block parity because the probed H0 qeffs are exactly the state the
current production builder cannot yet reproduce.

### Repulsion Effective Charge

The paper anchor is SI Sec. 1.6 Eq. 53:

```text
Zeff(q_EEQBC) = Zeff,0 * (1 - kq*q_EEQBC + kq,2*q_EEQBC^2)
```

This quadratic term was confirmed from the rendered SI page image, not from the
degraded PDF text extraction.

The decompiled `get_scaled_zeff` slice validated against Rust contains only the
linear path:

```text
Zeff(q_EEQBC) = Zeff,0 * (1 - rep_q*q_EEQBC)
```

Rust currently follows the binary evidence. This is a real paper/binary tension,
not a simplification. The missing work is an x64 audit for where, if anywhere,
the quadratic term is folded into another table or omitted in the shipping
binary.

### CN Production Boundary

The paper anchor is SI Sec. 1.4: one g-xTB calculation uses separate CN
parametrizations for q-vSZP, EEQBC, DFT-revD4, and the internal
repulsion/H0/first-second-order TB/Mulliken-Fock terms.

Rust has the right storage shape in `GxtbCoordinationNumbers` and
`GxtbPreScfState`, but only the EEQBC CN is currently produced internally by the
EEQBC2025 path. The q-vSZP, internal, and D4S-rev channels are still caller-fed
in tests. This is structurally aligned but not production aligned.

There is one concrete alignment hazard in the current API: the transitional
`repulsion_energy_from_eeqbc_state` helper uses the EEQBC2025 cached CN for the
repulsion update. Production g-xTB repulsion must use the internal CN channel
from SI Sec. 1.4, not the EEQBC charge-model CN. Keep this helper as a
diagnostic/early integration bridge only, or remove it once the internal CN
producer exists.

There is a second charge-state hazard: SI Sec. 1.2 states that q-vSZP uses
EEQBC-predicted partial charges for `q_A`. The Rust pre-SCF input currently
allows a separate `qvszp_charges` slice. That is useful while probing the binary,
but the production builder should derive normal q-vSZP charges from the solved
EEQBC state unless binary evidence proves a separate charge source.

Implementation implication: the next pre-SCF work should turn those named slots
into geometry-derived producers, not broaden the public calculator surface.

### ACP Integration

The paper anchor is SI Sec. 1.8, especially Eqs. 75c, 78c, 79, and 80.

Rust has real extracted ACP tables, CN-scaled projectors, `S_ACP`, and
`H_ACP = S_ACP S_ACP^T`. This is local-equation aligned. The mismatch is
integration: `H_ACP` is not yet added to the g-xTB one-electron matrix, and
there is no molecule-level `H_EHT + H_ACP` binary fixture gate.

### Gradient Shape

The non-gradient H0 path carries the recovered `shpoly`/`shpoly2`/`shpoly4`
contract. The generic derivative path still stores only the legacy one-slot
`get_shpoly` metadata and differentiates the legacy expression. Therefore H0
gradient support is not g-xTB-aligned even if the non-gradient matrix path is
made parity-correct.

### SCF/Fock-Matrix Boundary

The paper anchor is SI Sec. 1.1.4, which explicitly says g-xTB cannot use only
an SCC loop over atomic/shell charges because non-local Fock exchange is density
matrix based. It requires DIIS over the full Fock matrix.

Rust's existing `InteractionType` atom/shell potential interface can host many
Coulomb/TB-style terms, but it cannot express range-separated Mulliken Fock
exchange or onsite exchange correction faithfully. A dense
density-matrix-dependent Fock contribution hook is required before implementing
MFX/OFX.

## Paper Alignment Matrix

| Component | Paper/SI anchor | Current Rust state | Alignment gap |
| --- | --- | --- | --- |
| Energy decomposition | SI Eq. 15 | Component foundation exists | No assembled g-xTB energy or public calculator |
| EEQBC2025 | EEQBC paper/SI, `ref/multicharge` | Finite and 3D periodic solves implemented and parity-tested | Gradients and broader molecular fixture coverage still missing |
| q-vSZP | SI Sec. 1.2 Eqs. 26-28, `ref/qvSZP` | Source-backed table parsing, finite `ncoord_basq` CN, coefficient update, normalization, normal `BasisSet` lowering, and callback-state binary probes | The open q-vSZP implementation route is `ref/qvSZP`; the remaining binary gap is the upstream normal/H0 charge router that supplies callback state |
| H0-adapted q-vSZP | SI Sec. 1.2 adaptation paragraph, Sec. 1.7 | Separate H0 basis lowering, exponent scaling, shell removal, primitive-normalized decoded CGTO coefficients, descriptor normalization, and supplied-qeff O-H/H-H source-block parity | Exact H0 charge/router state still needs binary proof |
| CN channels | SI Sec. 1.4 | Named channels exist; EEQBC, finite q-vSZP, and internal H0/TB/repulsion/MFX channels are internally produced | D4S-rev CN and q-vSZP derivative/PBC policy remain open |
| Repulsion | SI Sec. 1.6 Eqs. 52-53 | Non-gradient binary linear path implemented | Eq. 53 quadratic term unresolved; production path needs internal CN, not cached EEQBC CN |
| H0/EHT | SI Sec. 1.7 Eqs. 62-67 | Tables, object slots, diat transform, writeback shape implemented | Source block and full matrix parity open; gradient path stale |
| ACP | SI Sec. 1.8 Eqs. 75c, 78c-80 | Local operator implemented with extracted tables | Not wired into one-electron matrix |
| First-order TB | SI Sec. 1.9 Eqs. 81-92 | Not implemented | Needs shell populations and second-order kernel plumbing |
| Second-order TB | SI Sec. 1.10 Eqs. 93-103 | Not implemented | Needs shell Mulliken populations, gamma kernel, Fock contribution |
| Anisotropic electrostatics | SI Sec. 1.11 | Not implemented | Needs multipole moment/population plumbing |
| Spin polarization | SI Sec. 1.12 | Not implemented | Depends on shell populations and spin state handling |
| Third/fourth-order TB | SI Secs. 1.13-1.14 | Not implemented | Depends on shell/atom charge plumbing |
| MFX/OFX | SI Secs. 1.15-1.16 | Not implemented | Needs dense density-matrix Fock hook |
| DFT-revD4/D4S-rev | SI Sec. 1.17 | Existing D4/D4S infrastructure only | g-xTB parameters/CN/channel/self-consistent wiring missing |

## Progress Toward g-xTB

Implemented with real backing:

- Local papers/SI and parsed text files under `papers/`.
- ARM64 binary fixture path and x64 decompile path under `ref/xtb-gxtb`.
- Rizin/rev.ng/c2rust-oriented extraction pipeline and compact slice reports
  under `tmp/decomp`.
- EEQBC2025 finite and 3D periodic charge solve from `ref/multicharge`.
- Real EEQBC, q-vSZP/H0-adjacent, ACP, H0, and non-gradient repulsion tables.
- q-vSZP parsing, qeff calculation, coefficient adaptation, normalization, and
  `BasisSet` lowering.
- H0-adapted q-vSZP lowering as a separate basis path. The exponent/shell
  prefix part is binary-validated for water H0, and production descriptor
  normalization reproduces binary raw and post-transform O-H/H-H source values
  when supplied probed callback qeffs; the open mismatch is the binary
  path-specific charge/router.
- Non-gradient g-xTB repulsion cache, energy, and EEQBC-charge potential.
- g-xTB H0 table accessors, object shape, diatomic-frame transform, and
  writeback probes.
- ACP local one-electron operator.
- `GxtbModel`, `GxtbModelCache`, and `GxtbPreScfState` as a component boundary.

Partially implemented:

- H0/EHT: table/object/transform/writeback evidence is strong, and supplied
  qeff raw/post-transform source values now match; matrix parity is blocked by
  H0 q-vSZP charge routing and residual full-matrix scalar differences.
- Pre-SCF: the owned state has the right channels, but not all channels are
  produced internally.
- q-vSZP state: the formula and basis lowering are implemented, but the
  production route still needs to harden the paper rule that EEQBC charges feed
  `q_A` and that each CN channel is produced by its own parametrization.
- Repulsion: non-gradient binary semantics are implemented, but Eq. 53 quadratic
  handling and isolated binary component fixtures are not closed.
- ACP: local operator exists, but one-electron assembly is missing.

Waiting:

- H0 q-vSZP charge routing and full matrix parity.
- Geometry-derived q-vSZP, internal, and D4S-rev CN producers.
- Calculator-level `H_EHT + H_ACP`.
- Shell Mulliken populations and first/second-order TB.
- Anisotropic electrostatics, spin, third/fourth-order TB.
- Dense Fock hook plus range-separated Mulliken Fock exchange and onsite exchange.
- g-xTB DFT-revD4/D4S-rev wiring.
- Gradients.
- Public `CalculatorBuilder::gxtb`.

## Better Alignment Decisions

1. Keep `GxtbModel` as an internal component model for now. It should become a
   runnable calculator only after the first one-electron matrix and first SCC
   terms have parity gates.
2. Make `GxtbPreScfState` a producer boundary. It should solve EEQBC, compute all
   named CN channels, compute normal and H0 q-vSZP effective charges, and lower
   both basis views without callers injecting half the state.
3. In the production pre-SCF builder, source normal q-vSZP `q_A` from solved
   EEQBC charges, and route repulsion/H0/TB/MFX through the internal CN channel.
   Keep caller-fed charge/CN paths only as explicit diagnostics and fixture
   reducers.
4. Treat H0-adapted q-vSZP as a distinct source of CGTOs for H0, not a view of
   the normal q-vSZP basis. It also needs per-callback descriptor state; the
   immediate overlap and adjacent multipole paths are already proven to use
   different qeff/normalization values.
5. Prefer paper/source implementation for open submodels such as EEQBC and
   q-vSZP. Use decompile for closed tables, binary-specific variants, and any
   paper/binary disagreement.
6. Keep the current q-vSZP effective-charge helper tied to the recovered
   `get_qeff` form. The next q-vSZP/H0 audit is the charge/router state that
   supplies the binary charge scalar, not another formula rewrite.
7. Add a dense Fock contribution interface before MFX/OFX. Trying to force MFX
   through atom/shell potentials would contradict SI Sec. 1.1.4.
8. Do not spend more effort on H0 object slots, `hscale`, or `diat_trafo` unless
   new evidence appears. The next H0 work is the q-vSZP charge/router feeding
   the recovered materialization callback.

## Recommended Sequence

1. Recover the q-vSZP charge/router around the immediate `overlap_cgto` path,
   and audit the normal `qvszp_get_qeff` caller at the same time. The callback
   formula, descriptor materialization, overlap-derived non-gradient
   normalization, and supplied-qeff O-H/H-H source blocks are now known; the
   next target is the charge source that differs from Rust EEQBC and the
   path-specific descriptor selection from targeted x64/ARM64 probes and
   decompile.
2. Promote the supplied-qeff H0 source-block diagnostic into a focused parity
   gate once qeffs are production-generated, then close the full water H0 matrix
   gate.
3. Implement geometry-derived CN producers for q-vSZP, internal
   H0/TB/repulsion/MFX, and D4S-rev. EEQBC already has its producer. At the same
   time, make the production pre-SCF builder derive q-vSZP `q_A` from solved
   EEQBC charges and stop using EEQBC CN for production repulsion.
4. Wire `H_EHT + H_ACP` as the first g-xTB one-electron matrix and validate it
   against a binary fixture.
5. Close the repulsion audit: generate isolated binary fixtures for repulsion
   energy/potential and decompile enough x64 code to decide the Eq. 53 quadratic
   term.
6. Implement shell population plumbing, second-order gamma, and first/second-
   order TB Fock contributions. These establish the SCC backbone for later
   terms.
7. Add anisotropic electrostatics, spin polarization, third-order TB, and
   fourth-order onsite TB after shell/atom charge plumbing is stable.
8. Add the dense Fock hook, then implement range-separated Mulliken Fock exchange
   and onsite exchange correction.
9. Wire self-consistent DFT-revD4/D4S-rev using its own CN channel.
10. Add gradients after the non-gradient energy/Fock path is parity-gated.
11. Expose `CalculatorBuilder::gxtb` only after H0, ACP, repulsion, and
    first/second-order TB have molecule-level parity gates.
