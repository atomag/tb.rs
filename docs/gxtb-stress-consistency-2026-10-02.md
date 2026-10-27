# Periodic g-xTB stress consistency, 2026-10-02

## Status

This report records the **initial response-repair checkpoint** and its exact
producers. Later own-model experiments reopened additional numerical gates;
see [cutoff and thermal controls](gxtb-cutoff-and-thermal-controls-2026-10-02.md).
The original isolated Python plugin is not the final post-AES/cutoff producer.
The counts below must not be relabeled as tests of later source snapshots.
The original four-phase public strain series reused calculator state; only Li
had a separate fresh-calculator check. A later fresh-every-sample smoke test of
that historical plugin exposes a large LiC6 small-step discontinuity, so its
reported 0.044 GPa reused-state residual is not a fresh-state acceptance bound.
Final public validation uses independent fresh calculators and records blocked
phases explicitly.

The native CPU periodic workflow suite passes 10/10 tests with the repaired source.
This is derivative consistency acceptance, not a battery-voltage or phonon
accuracy claim. Forty-two relevant existing CPU tests and all seven crate
doctests also pass. An isolated rebuilt Python plugin was subsequently checked
on CPU, including public D4 parity. The separate native GPU maintained gate
passes 230 GPU/resource-sensitive and 1137 complementary CPU tests, with 14
pre-existing opt-in tests ignored; see the [GPU report](../plans/gxtb-gpu-physical-stress-2026-10-02.md).
Those native Rust/Metal results are not relabeled as Python-plugin GPU checks.
Existing installed plugins were not replaced.

## Contract and original evidence

The deformation derivative is sigma_ab = dE/d epsilon_ab in Hartree. Physical
stress is sigma/V in Hartree/Bohr^3. Both Cartesian positions and lattice vectors
must transform with the same deformation at fixed fractional coordinates.

The original Atomli probe used the four battery fixture cells (source JSON SHA256
928a67cf329139557c99e77708f8004ba1b49ba2cc0fe7c3bf6de8694d989a29), input-cell Gamma
sampling, CPU g-xTB and strains +/-1e-4 and +/-5e-5. Its native XTB component hash
was 44981bb86502ee7f2de4744e17cae839fad456b7b084a775f968a589e3d75da8. The observed
isotropic stress errors were approximately 13.19 GPa (Li), 53.12 (graphite),
40.59 (LiC12), and 15.22 (LiC6). A fresh-calculator Li control converged at every
point and had identical public energy and force-consistent energy.

The current dirty checkout is not byte-identical to that installed producer.
A fresh standalone Rust build was therefore used for causal checks. Its Li
baseline trace was -0.363916312080 Ha versus finite-difference -0.196425533003 Ha.
No experimental voltage, fitted offset, rescaling or empirical stress correction
was used.

## Independent defects and corrections

1. **Exchange overwrote prior strain contributions.**
   The periodic final derivative called assign_gxtb_periodic_exchange_sigma,
   copying the first three atomic gradient vectors into sigma. This reproduces
   a named released-binary artifact rather than an energy derivative. It erased
   classical, TB/AES and D4 strain contributions. The current periodic exchange
   forward scalar has no explicit interatomic gamma/BO dependence at fixed
   density, overlap and shell charges. Preserve prior sigma, retaining the
   existing overlap and shell-potential responses. The explicit historical
   assignment helper remains available for its isolated binary audit.
   In Li, the overwritten trace was +0.167528773724 Ha.

2. **TB3 lost periodic-image virials and its CN lattice response.**
   The maintained shell-cubic scalar is E3 = (1/3) sum_ij Gamma_i qi^2 qj tau_ij,
   with tau summed over the supplied images. Its radial derivative now adds
   pair_gradient[a] * (r_i-r_j-T)[b] once per directed term. Nonzero self images
   contribute cell stress despite zero atomic force. No extra factor of 1/2
   belongs here. Periodic assembly consumes third_order_sigma, including the
   existing CN lattice chain, instead of reconstructing a molecular virial.
   A one-carbon fixed-charge self-image test changed from zero analytic response
   versus -0.001467410860553 Ha FD to agreement within 1.3e-12 Ha. The separate
   synthetic CN lattice-chain check agrees within 1.2e-12 Ha.

3. **The static H0 anisotropy field omitted its periodic strain response.**
   Its fixed-field integral response and the geometry-dependent field response
   are distinct terms. The periodic field response now accumulates its translated
   pair virial. The finite molecular binary convention remains unchanged.
   An independent fixed-adjoint test covers all nine tensor entries and agrees
   with the forward field scalar to approximately 1.1e-12 Ha.

4. **AES reciprocal stress omitted derivatives of multipole projections.**
   Under F, reciprocal vectors transform as k -> F^(-T) k. Weighted and
   rank-resolved routines differentiated exp(-k^2/(4 alpha^2))/(V k^2) but not
   k.dot(mu), (k.dot(mu_i))(k.dot(mu_j)), or k.Q.k. The missing terms were already
   present in the unweighted implementation. They are now included in physical
   weighted and rank-resolved paths. The explicit historical
   UnscaledFirstDipoleNoTrace convention retains its captured behavior.
   Before correction, fixed-moment LiC12 CD/DD/CQ trace errors were
   -0.6767316, +0.1375058, and -0.3053454 Ha. They sum to the full remaining
   assembled error. After correction, all three agree to <=1.5e-9 Ha.

5. **AES reciprocal zero-mode and vacuum-surface volume terms were missing.**
   The forward reciprocal matrices contain A_DD=(4pi/V)I/6 and
   A_SQ=-(4pi/V)I/9. The g-xTB vacuum surface adds A_DD=(4pi/V)I/3.
   With M=sum_i s_i mu_i, their energy constants are
   E_DD=k5*(4pi/V)*|M|^2/4 and
   E_SQ=-k5*(4pi/V)*charge_total*Tr(Theta_total)/9.
   Their strain response is -E_constant on each diagonal, zero off-diagonal.
   A deliberately charged/polarized fixed-moment test exposed the otherwise
   symmetry-hidden DD residual of +0.00576001 Ha before correction. It and a
   nonzero quadrupole-trace control now pass.

The energy definitions, parameter tables, occupations and Cartesian-force
formulas were not fitted or replaced. Source references include the maintained
forward functions in gxtb/charge/mod.rs, h0/anisotropy.rs and coulomb/multipole.rs;
the unweighted reciprocal derivative; and ref/tblite/src/tblite/xtb/singlepoint.f90.
The TB3 maintained scalar is distinguished from the inactive printed-SI
atom-coupled expression; see docs/gxtb-exchange-decision-log.md and the named
released energy-slot capture documented next to the tau producer.

## Verified CPU results

The 10 tests cover:
- Li, graphite, LiC12 and LiC6: isotropic plus all six symmetric strain directions
- stress/deformation-derivative volume normalization
- a separate fresh-SCF Li control
- nonzero Cartesian derivatives on displaced graphite and LiC12
- TB3 self-image and CN-chain isolation
- nine H0 field-strain components
- neutral and charged/polarized fixed-moment TB/AES scalars
- integer-lattice translation invariance

Maximum raw strain-derivative errors across the tensor tests:
- Li: 9.865024e-9 Ha
- graphite: 1.246693e-8 Ha
- LiC6: 5.788339e-8 Ha
- LiC12: 9.225162e-7 Ha

The maximum selected Cartesian-gradient error is 1.147466e-5 Ha/Bohr
(approximately 0.000590 eV/Angstrom), below the unchanged 2e-5 Ha/Bohr gate.
All strain tests retain the 2e-5 Ha tolerance.

Finite-difference convergence was checked rather than inferred from one step.
Graphite and LiC6 show small stencil-dependent energy non-smoothness at some
larger strains. Final full-tensor stencils use 1.25e-5 and 6.25e-6 and explicitly
require agreement between them. Cartesian checks use 5e-4 and 2.5e-4 Bohr.
The zero-temperature LiC6 cold SCF can choose different electronic branches;
each general strain trial uses fresh geometry/work with a copy of the same
converged electronic guess. The fresh-SCF Li test remains independent of that
branch-continuation procedure. This does not certify global electronic-state
selection or a phonon supercell.

## Physical-admission limit and tested numerical prescription

Physical g-xTB phonon/thermal admission remains **closed**. The implementation
now differentiates its maintained scalar consistently, but neither a stable
relaxed phonon supercell nor converged force constants or global electronic-state
selection has been established by this work.

The accepted native prescription is ScfOptions energy_threshold=1e-11 Ha,
density_threshold=1e-9, max_iterations=250, and the method-default electronic
temperature T=0. For general strain controls, first converge the center, clone
its electronic state, prepare each deformed geometry separately, and replace
its state with that clone. Compare both 1.25e-5 and 6.25e-6 strain stencils, not
just one; all deformation and force tolerances above remain unchanged. The
separate fresh-calculator Li control avoids relying exclusively on continuation.
This prescription was tested on the named small cells; transferring it to
relaxation, supercells or finite temperature still requires convergence checks.

The current public Python XTB constructor exposes method, charge, unpaired,
device and adapter only. Its frozen native binding does not expose these SCF
thresholds or electronic-state restart control; the optional diagnostics property
was unavailable in the observed public probe. Do not claim that public-default
results used tight native settings. Their residual step sensitivity has not been
fully attributed to a particular numerical source. Use the verified native path
for further tightly controlled tests, or expose and regression-test the controls
in the public binding before public g-xTB thermal work. Then check relaxed-cell
forces, supercell/displacement convergence and branch stability before admission.

## Reproduction and artifacts

From the repository root:

    RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    cargo test --locked --offline --config 'source.vendored-sources.directory="target/response-vendor"' \
      -j1 --release -p tb --features periodic-tests --test gxtb_periodic_workflows \
      -- --nocapture --test-threads=1

Use the existing offline vendor overlay; the default vendor directory lacked
the locked petgraph dependency. No dependency installation was performed.

Raw first final-run output:
benchmarks/gxtb-stress-consistency-20261002/cpu-final-first.json

Final formatted-test revalidation and documentation checks are recorded in
cpu-final.json and doctests.json; existing test coverage in cpu-existing-tests.json;
CPU source/binary/input identities in cpu-provenance.json (same directory).

Causal task receipts:
- fresh-source Li baseline: task_4f706a11e642f4c8
- TB3 self-image red/green: task_abad2895120a31e6 / task_d8340397eb153c9c
- H0 field red/green: task_0b03fc39114681bb / task_35aaf31ea90c6094
- AES projection red/green: task_56c1b21bb0b9ab43 / task_fb1b5d49377ea31c
- polarized volume-term red: task_963dd18bde887455
- complete CPU suite: task_2205604a20aef255
- formatted final suite and seven doctests: task_da08fc711ee5502e
- 42 existing CPU tests: task_b0fe6a8a812150be

## Isolated Python-plugin verification

A combined Atomli xTB/D4 plugin was built from the stable repaired source using
the environment in ase.rs/scripts/build-atomli-engine.sh: profile fast, one build
job, PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1, PYO3_BUILD_EXTENSION_MODULE=1, and
macOS dynamic_lookup linker flags. A plain Cargo attempt first failed at the
Python-symbol link step; the supported extension environment succeeded in 76.9 s.
No installation command was run. The stale ASE imports of the renamed g-xTB
AdapterSelector/ExecutionPolicy types were corrected with local import aliases.

Staged module:
../ase.rs/target/gxtb-stress-20261002/4b505b4a0131c379/atomli_tb.abi3.so

SHA256:
4b505b4a0131c3798b31e5455da35d9df8ec769794cb327dd40e6c049f17cc36

The plugin's normal feature graph includes GPU code; the public probe explicitly
selected device=cpu. GPU numerical acceptance is separately owned.

Public CPU results:
- Fresh-calculator Li isotropic stress error: 5.0123e-6 GPa, down from 13.19 GPa
- All four phase energies equal the force-consistent energy at method-default T=0
- The large stress mismatch is removed on all four phases
- The public default SCF controls retain finite-difference step sensitivity:
  the sampled errors reach 0.044 GPa for graphite at h=1e-4, 0.025 GPa for LiC12
  at h=6.25e-6, and 0.031 GPa for LiC6 at h=1e-4. These are not substituted for
  the tight-SCF native acceptance results above
- The optional public SCF-diagnostics getter reports that the requested property
  is unavailable; this is recorded rather than fabricated
- Public PBE+ATM D4 on Li/graphite/LiC12/LiC6 has exactly identical forces/stresses
  to the installed engine and energy differences <=1.73e-14 eV
- Installed loader and native-library hashes before/after are identical; the
  installed native engine remains 44981bb86502ee7f2de4744e17cae839fad456b7b084a775f968a589e3d75da8

Reproducible probe: benchmarks/validate-atomli-gxtb-stress.py

Raw report:
../ase.rs/target/gxtb-stress-20261002/public-cpu-verification.json

Build and public verification receipts:
task_98e2bf5cd36af78c / task_5da650d09304170c

No commit, push, installed-plugin replacement, experimental-voltage fit, or
physical phonon admission is implied by these implementation results.
