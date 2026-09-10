# GPU terminal stationarity and memory lifetime design

## Domain and mathematical contract

The implemented terminal route covers the existing finite, restricted,
integer-occupation native WebGPU domain. The precision-aware molecular route
remains 529 through 1024 AOs. The established route remains selected through
528 AOs. These limits do not establish broad chemistry or cross-vendor accuracy.

For a real overlap-orthonormal frame and fixed restricted occupations,

\[
C^{\mathsf T}SC=I,\qquad D=\operatorname{diag}(I_{n_o},0),\qquad
P=2CDC^{\mathsf T},\qquad H=C^{\mathsf T}F[P]C.
\]

An infinitesimal orthogonal rotation with
\(\kappa^{\mathsf T}=-\kappa\) produces

\[
\delta P=2C[\kappa,D]C^{\mathsf T},\qquad
\delta E=2\operatorname{Tr}([D,H]\kappa).
\]

Consequently, vanishing occupied-virtual coupling is the orbital-stationarity
condition for this fixed-occupation density. Rotations within either equally
occupied block preserve the density. This first-order condition does not prove
that the solution is the global minimum, nor that its individual orbitals are
canonical. The zero condition is invariant under independent block rotations;
a finite entrywise-maximum threshold remains gauge-dependent.

The implemented certificate is the maximum absolute element of the occupied-
virtual block in the retained frame. Its independent f64 audit limit is 2e-5.
The compact candidate used an internal 1.8e-5 correction trigger. Final2 changes
that internal trigger, and its matching device acceptance limit, to 1.9e-5.
The independent stationarity and same-density energy limits remain unchanged.
This is an explicit internal tolerance change. The measured device/f64 agreement
motivated the remaining 1e-6 margin; it is an empirical qualification for the
validated cases and hardware, rather than a universal error bound.

The original canonical-orbital residual remains a separate quantity:

\[
R=F[P]C-SC\operatorname{diag}(\varepsilon).
\]

Final2 does not diagonalize both equally occupied blocks of the rebuilt physical
Fock operator. Rayleigh diagonal publication and sorting alone do not establish
that contract. The original 2e-5 all-column residual gate remains open wherever
its recorded residual exceeds the limit. No stationarity pass is presented as
an all-column pass.

## Execution and storage

The initial certificate forms only \(F C_v\), followed by
\(C_o^{\mathsf T}(F C_v)\) and tile maxima. Both contractions retain compensated
f32 components. Its arithmetic work scales as
\(O(n^2n_v+n n_o n_v)\). Two dispatches replace the previous full projection
and reduction. The existing metric-product allocation holds the compact product;
no new AO-square allocation is needed for the certificate.

If the certificate requests a correction, the device-controlled sequence performs
an occupied-virtual secant/Newton-style tangent correction, metric retraction,
density reconstruction, a complete physical Fock rebuild, and new stationarity,
metric, electron-count, and finite-state checks. At most four corrections are
encoded. Converged, failed, exhausted, and reset states control the indirect
schedule. A successful certificate is required before the accepted control state
is published; ordinary SCF energy/density thresholds and sweep budgets are retained.

Before correction, the converged coarse density is copied into a dead DIIS error-
history plane for use as a geometry predictor. The published density remains the
corrected physical state. An additional orbital-basis predictor split was measured
and removed after it failed to change the observed geometry cycle sequence.
The local-warm experimental eigensolver path was also removed.

Memory work also removes redundant shell-pair metadata and duplicate prepared
dipoles, and avoids explicit zero initialization of history planes whose entries
are overwritten before becoming reachable. Allocation volume, initialization
payload, and process peak RSS are separate measurements. Runtime-only telemetry
can exclude preparation performed before its observation boundary. RSS changes
cannot be assigned additively to individual modifications from the combined A/B
experiment.

## Validation boundary

`stationarity.py` enables `TB_DEBUG_RESIDENT_PARITY` and independently evaluates
f64 physical quantities from the returned state. In `resident_driver.rs`, that
flag forces host-state materialization. `campaign.py` and `extended_geometry.py`
measure the energy-only lifecycle without that diagnostic flag. Materialized and
device-only restart trajectories can differ. The report therefore keeps the
40 diagnostic observations separate from the timing observations; it does not
claim that every timed density received an independent f64 audit.

The six-update experiment compares baseline, compact, and final2 in reversed
process orders, with a CPU reference at each displacement. It records both the
per-call median and the sum over all six updates so shifted correction timing
cannot be hidden by the shorter three-update summary.

Implementation anchors: `spectral_terminal_ov_certificate.wgsl`,
`spectral_terminal_control.wgsl`, `spectral_terminal_secant.wgsl`,
`scf/f32_native/webgpu/eigensolver.rs`, and
`xtb/gxtb/backend/webgpu/gxtb_resident_scf.rs` under `crates/tb`.
Tests cover analytic occupied-virtual coupling versus within-block coupling,
compact/full compensated certificates, secant response, controller
failure/exhaustion/reset, publication, and public lifecycle ownership.
