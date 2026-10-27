# Finite-occupation local residual: declared experiment

Date: 2026-10-13. Parent: local-response-theory-gates-2026-10-13.md.

## Goal and hypothesis

A single-reference angular/scalar Taylor residual fails Li ionization and water
stretch holdouts. Test a common rotation-invariant, spin-even local energy
polynomial across physically allowed atomic densities. Include total charge,
s/p redistribution, and their charge/spin cross terms. The polynomial's energy,
Fock and overlap adjoint must be derivatives of the same expression.

This is a separate explicitly selected prototype. No production default or old
parameter table is replaced. Offline teachers are original omegaB97X/def2-TZVPPD;
results for omegaB97M-V remain separate. The general density-functional identities
used by the existing local-response.rs are retained. Fractional ground-state
piecewise linearity is a property of ensemble minimizers, not a demand that every
unminimized atom-block density have a piecewise-linear energy.

## Representation

Charge and collinear spin blocks are D_c and D_s, using the existing dual-density
map (PS+SP)/2. Scalar coordinates are s and p populations in each spin sector.
The 40 coefficients comprise a constant, the 18 spin-even scalar monomials of
degree 1 through 3, twelve density-dependent dipole/quadrupole quadratic terms,
four scalar-spin/angular-spin cross terms, and five cubic angular invariants.
Full p multiplets are preserved. Hydrogen admits only its existing scalar s
space. No extra AO, diagonalization, grid or iterative solve is required online.

The dual-density map is not a positive atom density. Diagnose occupation-domain
excursions explicitly; do not hide them by clipping eigenvalues. The new fit
cannot establish two-center or external-space accuracy from atom-only data.

## Data and acceptance fixed before candidate testing

Use reproducible finite-density atomic samples and independently computed atomic
charge-state anchors. Energy and projected Fock residuals are fitted jointly.
Molecular and battery energies are excluded from coefficient selection.
Use held-out atomic samples to expose polynomial representation error.

Two atom-only anchor variants are frozen before molecular testing. The protected
variant preserves the original neutral/cation/empty atomic energies at their
recorded SCF densities. The teacher variant reproduces independent full-basis
omegaB97X atomic relative energies at these same anchor densities. A unique
charge-only polynomial of degree (number of anchors minus one) imposes the
constraints. Subsequent orbital relaxation is tested independently. Neither
constraint guarantees that the anchor density remains the lowest SCF root.
Original omegaB97X Li ionization is 5.310476 eV in this reference; agreement
with that teacher and agreement with NIST are different acceptance questions.
No weights or coefficients are selected from molecular or battery results.

Numerical gates: analytical energy/Fock/overlap derivatives, directional
curvature, rotation/spin symmetries, disconnected additivity, exactly disabled
path, complete finite and periodic SCF derivatives and invalid inputs.

Accuracy: Li ionization must not worsen relative to the same independently
calculated teacher by more than 1 meV. Methane and water stretch absolute errors
must not increase by more than 0.1 meV relative to the fragment baseline.
The maximum absolute Li-benzene 2.2/2.8/3.6 Angstrom error should improve by at
least 25%. These molecular observables are holdouts. They do not tune the table.
Add at least one previously unused molecular/atomic control if the first gates
pass. Passing a local fit does not count as passing molecular accuracy.

Only candidates with valid numerical gates may be run as diagnostic battery
models. Matched graphite/LiC12/LiC6/bcc-Li endpoint energies are always labeled
formal until independent periodic-reference, geometry and electronic-phase gates
pass. Report failed accuracy gates even when a formal voltage appears better.
No fabricated voltage correction and no per-system suppression of coefficients.

## Provenance

Source state and frozen prior evidence remain under the kernel-completion and
local-response benchmark directories. New data/scripts/results are isolated in
benchmarks/gxtb-anchored-density-20261013/.
