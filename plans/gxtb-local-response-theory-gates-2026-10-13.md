# Local-response theory: implemented scope and remaining acceptance gates

Date: 2026-10-13. All repository operations and calculations use osku.

## Decision

A low-cost local response has been integrated into the existing small-basis
CPU-f64 g-xTB energy, Fock and nuclear-response paths. The earlier angular
implementation was found in the live workspace and revalidated before reuse.
This session added explicit scalar s/p curvature and first-derivative terms.
The default model and legacy parameter table remain unchanged.

The angular, scalar-curvature, and first-plus-second-order variants are
scientific prototypes. None has passed the requested molecular no-regression
gate. Successful derivative tests do not close that gate.

## What is implemented

Let D_sigma=(P_sigma S+S P_sigma)/2. In each real s+p atomic block, decompose
the trace-free part into scalar s/p redistribution (dimension 1), s-p vector
(dimension 3), and traceless symmetric p-p tensor (dimension 5). Charge and
collinear-spin combinations are treated independently. The scalar coordinate
uses T=diag(sqrt(3)/2,-1/sqrt(12),-1/sqrt(12),-1/sqrt(12)).

The independent scalar extension has energy

    g_h (h_charge-h_reference)
    + k_h_charge (h_charge-h_reference)^2/2
    + k_h_spin h_spin^2/2.

The local residual coefficients are teacher-minus-original-model derivatives
at the same spherical atomic ensemble. The new implementation uses the same
energy to generate F=(SV+VS)/2 and dE/dS=(PV+VP)/2. The scalar reference and
linear term require explicit evaluation of the scalar energy; E=Tr(PF)/2
cannot be substituted for the nonhomogeneous energy.

Online work remains a small number of O(N_AO^2) row/block operations. No new
AO, diagonalization, real-space grid, large-basis Fock or iterative auxiliary
solve is added. Offline teachers are original omegaB97X and omegaB97M-V in
separate def2-TZVPPD calculations. The complete local Taylor prototype uses
16 angular residuals, 8 scalar curvatures, 4 scalar slopes and 4 fixed scalar
reference coordinates for Li/C/N/O. H has an explicit zero entry. This is not
103-element coverage. Unsupported element/basis/backend combinations must
remain explicit errors.

## Completed numerical gates

Core tests include the nonhomogeneous scalar terms, Fock and overlap
adjoints, atom-block rotation, disconnected-fragment additivity and invalid
input. Complete-SCF tests cover finite and periodic nuclear gradients,
density Fock/curvature checks, reset/restart and exactly zero corrections.
Atomic scalar slopes and Hessians match independent DFT teachers through the
final Rust Fock path to approximately 2.22e-16 and 1.29e-12 Ha, respectively.
Raw commands and observations are stored in
benchmarks/gxtb-kernel-completion-20261013/.

The previous angular-only frozen binary has a completed 16-execution A/B/B/A
battery panel and separate LiC6 real-orbital stability probe. A distinct
current-source binary measures the full Taylor model. Each result must retain
its own binary/source/calibration/input hashes; timings cannot be exchanged
between these revisions. Physical voltage acceptance remains null.

## Rejected assumptions and measurements

1. Isolated atomic Hessian matching alone is sufficient for transfer.
   Rejected for the tested fixed-reference constant residual: scalar-only
   matching gives Li ionization 6.35659 eV for the X target, compared with
   5.41041 eV from the baseline and 5.3917 eV from NIST. All involved SCFs
   converge, so numerical stationarity cannot hide this physical regression.
2. Adding the independently computed first derivative completes the practical
   model. It improves the X-target Li ionization to 5.91003 eV and the
   methane stretch error to 2.419 meV, but water-stretch error still increases
   and the atomic ionization remains worse than baseline.
3. A better battery voltage alone admits the model. Rejected as a criterion.
   No matching periodic DFT energies, equilibrium structures or complete
   electronic branch search have been established in this session.

No molecular binding, Li ionization target or battery voltage was used to
choose a numerical residual coefficient. Per-system removal or scaling of
coefficients after observing these failures is not part of this experiment.

## The next first-principles approximation

At a fixed AO representation, define the matched residual functional f as
teacher energy minus base energy. Along an admissible density path,

    f(D0+dD)=f(D0)+g0:dD
        + integral_0^1 (1-t) dD:K(D0+t*dD):dD dt.

The implemented local Taylor model replaces K along this path by a small
constant on-site block and retains only selected density directions. Matching
K at D0 leaves f(D0) and g0 undetermined. Matching g0 as well still leaves
finite-amplitude, charge-transfer and environment dependence unconstrained.

The next prototype should therefore preserve a common energy representation
while adding information in the following order:

- Include the atomic trace/charge coordinate and its mixing with s/p
  redistribution, alongside the existing 1+3+5 trace-free decomposition.
  Vary physically allowed charge and spin states, including empty-valence
  and neutral atomic anchors. The finite electron-removal energy is an
  independent target; it is not determined by a neutral trace-free Hessian.
- Distill a small energy interpolant whose value, gradient and Hessian derive
  from the same coefficients over a few allowed atomic reference states.
  Interpolating Hessian entries independently requires an integrability
  proof and appropriate integration constants. If coefficients depend on
  density, their density derivatives enter the Fock explicitly.
- Test the missing short-range two-center response on generic dimers and
  finite density perturbations, without using Li-battery endpoints as
  fitting data. Keep long-range analytic behavior and disconnected limits.
  Cross-center contributions need their own numerical oracle and cannot be
  inferred uniquely from an internal g-xTB component energy ledger.
- Validate the representation of local density under basis/environment
  change. D=(PS+SP)/2 is a chosen dual-density descriptor, not a guarantee of
  positive atom-block occupations. Basis-map error and descriptor error
  must be separated from the functional residual before asserting a
  density-domain constraint.

These directions are specific next experiments, not completed production
features. A larger parameter count or a tensor compression algorithm alone
cannot substitute for the missing constraints. Apply low-rank compression
after choosing a physically sufficient space and a derivative error budget.

## Acceptance required before default replacement

Separate numerical acceptance from model accuracy. Require finite/PBC
energy-Fock-force consistency, charge conservation, overlap conditioning,
rotation and spin symmetries, stable derivative paths across geometry changes,
and an exact disabled-correction path. Do not force genuine soft metallic
modes to become positive with denominator clipping or an artificial gap.

Require holdout atomic ionization/excitation, ordinary H/C/N/O molecular
relative energies, charged and open-shell states, noncovalent pairs, and a
non-Li metal test. Report all regressions and set property-specific maximum
regression budgets before fitting. Current water and Li-ionization failures
keep this gate open.

Only then admit matched graphite/LiC12/LiC6/bcc-Li energies after electronic
branch, periodic representation, geometry and external-reference checks.
Always report wall time, peak RSS and actual SCF work in paired, immutable
runs. CPU overhead is measured separately from accuracy and GPU support.

## Sources

The local implementation is crates/tb/src/xtb/gxtb/local_response.rs.
Integration tests are crates/tb/tests/gxtb_local_response.rs and the explicit
local-response modes in crates/tb/tests/gxtb_ws_matched_phase.rs.

NIST lithium ionization: https://physics.nist.gov/cgi-bin/Ionization/atom.php?element=Li
PySCF response source: https://pyscf.org/_modules/pyscf/scf/_response_functions.html
NN-xTB (2026), DOI 10.1038/s41467-026-73184-z, is relevant to environment-
dependent operator corrections and joint property supervision. Its larger
training regime does not establish accuracy or low-cost transfer for this
atom-only prototype.
