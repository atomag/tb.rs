# EEQBC-Fragment repair: validation, time, RSS and voltage

Date: 2026-10-13 (Asia/Tokyo; measurements on 2026-10-12 UTC)

## Result

All three identified charge-source defects have been addressed in the separately
selected EEQBC-Fragment prototype: the dissociation charge constraint, the local
charge descriptor, and propagation through charge-dependent bases, matrices,
SCF, energy/Fock evaluation and geometry response.

The final targeted validation passed **24/24 cases**, with zero failures or
ignored cases. The four periodic endpoint calculations passed in all **16**
serial A/B/B/A executions. Their repeated energies were identical.

For the matched C12-host 2x2x1 / bcc-Li 3x3x3 benchmark:

- Average formal insertion voltage: **0.813133780499 -> 0.813168513781 V**.
- Voltage change: **+0.0347333 mV**.
- Complete-panel mean wall time: **61.32636 -> 63.33553 s**, an increase of
  **2.00917 s (+3.276%)**.
- Complete-panel peak RSS: **134.156 -> 134.016 MiB**, effectively unchanged
  within the observed variation.
- A separate corrected LiC6 real-orbital probe resolved no negative direction
  in its 40-product search; its lowest sampled curvature was
  **+0.05095314592994331 Ha/rad²**.

The public default remains EEQBC2025. The new model is an explicit prototype,
and the physical equilibrium voltage remains **admitted_voltage_V=null**.

Primary execution evidence:
[validation-final.json](../benchmarks/gxtb-eeqbc-fragment-20261013/validation-final.json),
[comparison-abba.json](../benchmarks/gxtb-eeqbc-fragment-20261013/comparison-abba.json),
[fragment-lic6-stability40.json](../benchmarks/gxtb-eeqbc-fragment-20261013/fragment-lic6-stability40.json).

## Implemented model and source ownership

The full derivation, dimensions, original EEQBC provenance and limitations are
in [the model specification](gxtb-eeqbc-fragment-model-2026-10-13.md).

Fixed atom labels specify integer asymptotic sector charges \(Q^0\). Let \(F\)
map atomic charges to sectors, \(D=\operatorname{diag}(N_f)\), and \(L(R)\) be
the Laplacian formed from the original inter-sector bond capacities, using a
fixed one-atomic-unit capacitance normalization. The model solves

\[
(D+L)u=Q^0,\qquad
q_{\rm local}=q_{\rm EN/CN}+F^{\mathsf T}u,
\]

\[
\begin{pmatrix}A&F^{\mathsf T}\\F&-L\end{pmatrix}
\begin{pmatrix}q\\\lambda\end{pmatrix}
=
\begin{pmatrix}b\\Q^0\end{pmatrix}.
\]

The original atomic EEQBC equations assemble \(A,b\) with the corrected local
source. As capacity vanishes, each declared sector recovers its specified
charge and \(u_f=Q_f^0/N_f\). At finite capacity, net sector transfer remains
a degree of freedom. Geometry never triggers a new partition or a hard
fragment-charge clamp.

The charge solve is the stationary condition of an explicitly documented
auxiliary quadratic functional. Its units are charge squared. The physical
energy remains \(E_{\rm g-xTB}[P,R;q^*(R)]\), with its complete charge chain
rule; the auxiliary functional is kept separate from the energy in Hartree.

| Defect | Implemented remedy |
|---|---|
| Shared global multiplier permits remote transfer | Capacity-dependent sector saddle system with correct disconnected-sector constraints |
| Global Q/N contaminates remote local descriptors | Graph-smoothed sector source; exact Qf/Nf limit for disconnected sectors |
| Final charge replacement leaves old bases/matrices/response | Selected model persists through PreparedSystem, both q-vSZP bases, both overlaps, EHT, ACP, H0, SCF runtime, density energy/Fock, geometry replacement and charge adjoints |

The public selection API is:

    let spec = EeqbcFragmentSpec::new(atom_fragments, fragment_charges)?;
    let method = Gxtb::default().with_eeqbc_fragment(spec);

The structure's total charge must equal the sum of the specified charges.
Labels refer to the exact prepared atom order. The lower-level entry is
Model::from_gxtb_tables_with_eeqbc_fragment(&structure, spec).

The gradient implementation includes both descriptor response
\(u_x=-(D+L)^{-1}L_xu\) and the lower-block response \(L_x\lambda\).
Finite and periodic source derivatives, including periodic image and
self-capacity terms, use the selected model. Contracted derivatives use an
adjoint solve. Prepared and response charge arrays are compared at the
boundary to catch source mismatches.

Single-sector calls delegate to the legacy solver and preserve its bits.
The compatibility cache retains the original atomic-source shape; the
actual fragment saddle system is stored separately, as described in the
model specification.

### Code entry points

- [Core model](../crates/tb/src/multicharge/eeqbc_fragment.rs)
- [Core public exports](../crates/tb/src/multicharge/mod.rs)
- [Selected g-xTB model and preparation](../crates/tb/src/xtb/gxtb/model.rs)
- [Public method](../crates/tb/src/xtb/gxtb/method.rs)
- [Prepared system ownership](../crates/tb/src/xtb/gxtb/system.rs)
- [SCF runtime](../crates/tb/src/scf/runtime.rs)
- [CPU density energy/Fock](../crates/tb/src/xtb/gxtb/calculation/density.rs)
- [Geometry response](../crates/tb/src/xtb/gxtb/response/geometry.rs)
- [Core tests](../crates/tb/tests/eeqbc_fragment.rs)
- [Complete SCF integration tests](../crates/tb/tests/gxtb_eeqbc_fragment.rs)

## Separation and contact results

The prepared Li charges recover exactly **0 or +1 e** in the tested separated
neutral/ionic cases. The aromatic source charges and descriptors match the
isolated reference. A charged third remote sector also leaves a pre-existing
neutral component unchanged.

Across **40** comparisons of EHT, ACP, H0, normal-basis overlap and H0-basis
overlap, the maximum difference is **0** in each matrix's natural units.
These cover benzene at 160/640 Å and coronene at 640/1280 Å, each with Li0
and Li+.

Full SCF energy residual means combined-system energy minus independently
computed isolated-fragment energies:

| System | Separation / Å | Full SCF energy residual / Ha |
|---|---:|---:|
| Benzene + Li0 | 640 | -2.4868995751603507e-14 |
| Benzene + Li+ | 640 | -3.195256503829569e-9 |
| Coronene + Li0 | 640 | +6.039613253960852e-14 |
| Coronene + Li0 | 1280 | +6.039613253960852e-14 |
| Coronene + Li+ | 640 | -1.1794955234734061e-8 |
| Coronene + Li+ | 1280 | -1.4750325405543663e-9 |

SCF Li populations correspond to charges of approximately
-4.8530e-11 e (neutral) and +0.9999999999514699 e (ionic).
For ionic coronene, doubling distance reduces the residual by approximately
eight, consistent with the ion/quadrupole \(R^{-3}\) tail in this geometry.
The two-distance \(R^{-3}\) extrapolated residual is -7.578699572669783e-13 Ha.
The raw physical energies are retained.

At the original **2.2 Å neutral Li-benzene geometry**, full SCF gives:

| Quantity | EEQBC2025 | EEQBC-Fragment | Change |
|---|---:|---:|---:|
| Binding energy / eV | +0.3407190399108684 | +0.33994379610588893 | -0.000775243804979453 |
| SCF Li charge / e | -0.1982140109750266 | -0.19819231838997642 | +0.00002169258505018 |

The corrected pre-SCF EEQBC Li charge is +0.22963220972756704 e.
Finite transfer therefore remains active at contact. The negative SCF Li
charge in this molecular case still needs physical assessment; permitted
transfer alone establishes no reference-level charge accuracy.

Using the pre-existing omegaB97M-V/def2-SVP result of -0.13736415 eV from
[the original diagnosis](gxtb-molecular-periodic-model-diagnosis-2026-10-12.md),
the corrected binding discrepancy is approximately **+0.477308 eV**.
The present correction changes binding by only **-0.775244 meV**.
The prior independent DFT result has been reused as a reference; a new DFT
calculation was outside this implementation run.

## Variational and compatibility gates

[validation-final.json](../benchmarks/gxtb-eeqbc-fragment-20261013/validation-final.json)
contains the exact commands, source hashes, nonempty test counts and raw
observations. Both new suites run without filtering.

| Verification | Maximum observed difference |
|---|---:|
| Complete energy first directional derivative versus Fock | 4.0824569592923243e-10 |
| Electronic orbital curvature: scalar energy versus Fock response | 6.334089069914839e-8 |
| Neutral LiH full nuclear gradient versus energy difference / Ha Bohr^-1 | 5.969427079380307e-10 |
| Charged LiH+ full nuclear gradient versus energy difference / Ha Bohr^-1 | 4.3718989886643023e-10 |
| Neutral LiH nuclear directional curvature | 5.414378147217125e-8 |
| Charged LiH+ nuclear directional curvature | 2.624706008091948e-9 |

Directional quantities use the test's stated natural units and
normalization. Charged LiH+ explicitly exercises nonzero descriptor response.
Two difference steps are checked. Geometry replacement with both Reset and
Preserve state reuse agrees with a fresh calculation.

The Hessian evidence covers electronic orbital directional curvature and
finite-difference nuclear directional curvature. A complete analytic nuclear
Hessian API has not been added.

| Final gate | Passed | Executable test time / s | Cargo wall including build / s |
|---|---:|---:|---:|
| EEQBC-Fragment core | 12 | 0.04 | 1.217722 |
| Complete Fragment SCF integration | 7 | 0.60 | 1.996344 |
| Existing CPU density evaluation | 3 | 2.46 | 3.422201 |
| Existing actual public runtime preparation | 1 | 0.00 at displayed precision | 0.926591 |
| Existing EEQBC/q-vSZP geometry derivative | 1 | 0.34 | 20.843211 |
| **Total selected cases** | **24** | | |

The last case requires gxtb-audit,slow-tests; its feature build takes
20.25 s. Compilation times are separate from the performance panel.

The changed WebGPU feature paths compile successfully with
webgpu,gxtb-audit, as recorded in
[webgpu-feature-check.json](../benchmarks/gxtb-eeqbc-fragment-20261013/webgpu-feature-check.json).
Compile wall time is 19.850544 s. Fragment numerical execution currently
requires explicit CPU f64; unsupported GPU/resident response requests return
an error before reaching legacy descriptor kernels.

## Matched periodic voltage

### Workload and reference identity

Host: **Apple M4 Max, 128 GiB RAM, macOS 27.0.1 arm64**.
Compiler: **rustc 1.100.0-nightly, 2026-09-24**.

The C12 common host uses a **2x2x1** construction: graphite has 48 C atoms,
LiC12 has 48 C + 4 Li, and LiC6 has 48 C + 8 Li. The bcc Li **3x3x3**
reference contains 54 atoms.

Both models use identical frozen geometries, zero electronic temperature,
CPU f64 arithmetic, electron/spin policies, dispersion and exchange settings,
root search, energy threshold 1e-11 and Fock threshold 1e-12. The benchmark
retains the declared graphite magnetic root competition and seed inputs.

The intercalates use one neutral carbon-host sector and one neutral sector
per Li atom. Each pure reference uses one neutral sector. Every selected
source is also used for the independent energy ledger and derivative finish.

| Energy normalization | EEQBC2025 / Ha | EEQBC-Fragment / Ha |
|---|---:|---:|
| Graphite per C6 | -228.69474699142162 | -228.69474699142162 |
| LiC12 per C6 | -232.47604179576993 | -232.47604260584572 |
| LiC6 per C6 | -236.25607757641850 | -236.25607885284307 |
| bcc Li per Li | -7.531448469725412 | -7.531448469725412 |

Let \(E_x\) be energy per C6 for Li_xC6, and let \(\mu_{\rm Li}\) be the
metal energy per Li. With the recorded Hartree-to-eV factor 27.211386245988,

\[
V_{x_1\to x_2}
=-\frac{E_{x_2}-E_{x_1}-(x_2-x_1)\mu_{\rm Li}}{x_2-x_1}
\,27.211386245988.
\]

| Li_xC6 interval | EEQBC2025 / V | EEQBC-Fragment / V | Change / mV |
|---|---:|---:|---:|
| x=0 -> 0.5 | 0.847393560685 | 0.847437647256 | +0.0440866 |
| x=0.5 -> 1 | 0.778874000313 | 0.778899380306 | +0.0253800 |
| x=0 -> 1 average | **0.813133780499** | **0.813168513781** | **+0.0347333** |

All four endpoints were recomputed in every panel. Repetition errors are
exactly zero for all four energies in both modes.

The historical 0.979360494928 V result belongs to the **2x2x3** host mesh.
The baseline for the present comparison is **0.813133780499 V** on 2x2x1.

The corrected LiC6 SCF charge is +0.6754107815352943 e per Li, compared with
+0.6754028447782792 e before. Both use 15 primary plus 3 restart SCF cycles.

The small voltage shift follows from the source definition. For neutral
reference sectors, \(Q^0=0\) gives \(u=0\), identical to the original
neutral-system Q/N source. The mixed endpoints change through the net-sector
charge-transfer closure. The graphite and Li references retain exact
single-sector legacy behavior. The separation repair therefore has a large
effect on the pathological remote limit and a small measured effect on
these contact endpoints.

## Time and RSS

The identical immutable executable runs A1/B1/B2/A2, with two observations
per model and serial endpoint processes. Phase traversal is reversed for
B2. Builds and other heavy tests are excluded from the timed sequence.

Each process includes cold preparation, complete root search, qualification
restart, independent scalar-energy reconstruction, and derivative
materialization. Wall time is measured around that complete process. Peak
RSS is the maximum resident-set size reported by macOS time -l in bytes,
converted with \(1\,{\rm MiB}=2^{20}\) bytes.

Means use the two runs per model. RSS is the maximum across those runs.
Complete-panel time sums the phase means, and complete-panel RSS is the
maximum across the component processes.

| Endpoint | Legacy mean / s | Fragment mean / s | Time change | Legacy peak RSS / MiB | Fragment peak RSS / MiB |
|---|---:|---:|---:|---:|---:|
| Graphite | 18.35799 | 18.40579 | +0.260% | 123.625 | 119.797 |
| LiC12 | 14.70797 | 14.52455 | -1.247% | 113.922 | 115.406 |
| LiC6 | 18.02051 | 20.10842 | +11.586% | 134.156 | 134.016 |
| bcc Li | 10.23988 | 10.29676 | +0.555% | 99.688 | 99.438 |
| **Complete panel** | **61.32636** | **63.33553** | **+3.276%** | **134.156** | **134.016** |

Hardware cycles increase **0.94265%** for the complete panel. LiC6 hardware
cycles increase **2.29958%**, alongside the observed **11.586%** wall-time
increase. The LiC6 raw times are 17.11294/18.92808 s for legacy and
20.20374/20.01310 s for Fragment. Clock/runtime variability is visible, and
two repeats provide limited precision for attributing small costs. The
0.141 MiB panel-RSS difference is too small to establish an allocation
improvement.

SCF work is identical between models and repetitions:

| Endpoint | Primary cycles | Candidate cycles | Restart cycles | Total recorded cycles |
|---|---:|---:|---:|---:|
| Graphite | 206 | 331 | 9 | 546 |
| LiC12 | 16 | 0 | 3 | 19 |
| LiC6 | 15 | 0 | 3 | 18 |
| bcc Li | 13 | 0 | 3 | 16 |

All raw wall samples, hardware counters, hashes and SCF telemetry are in
[comparison-abba.json](../benchmarks/gxtb-eeqbc-fragment-20261013/comparison-abba.json).

## Separate LiC6 electronic-stability probe

The corrected 2x2x1 LiC6 endpoint was independently rerun with the same
immutable executable and inputs, enabling a 40-product real-orbital
stability search. It retained exactly the matched-panel energy.

| Quantity | Result |
|---|---:|
| Real rotation-space dimension | 24,800 |
| Hessian-vector products | 40 |
| Fock evaluations | 81 |
| Lowest sampled curvature / Ha rad^-2 | +0.05095314592994331 |
| Ritz residual / Ha rad^-2 | 3.246358857762324e-7 |
| Ritz convergence at requested tolerance | true |
| Independent scalar curvatures | +0.050953933623532066; +0.05095334017823916 |
| Response step error | 6.324801793411439e-14 |
| Alpha/beta mode overlap | -0.9999999999997199 |
| Status | NoNegativeModeResolved |
| Energy change from timed endpoint / Ha | 0 |
| Separate complete-probe wall / s | 31.12185125 |
| Separate peak RSS / MiB | 158.375 |

These time/RSS values include that run's endpoint calculation and stability
work and are recorded separately from the A/B/B/A performance comparison.
No root descent or replacement was requested. Primitive translation
symmetry is preserved. The result satisfies the requested sampled
real-orbital test, while global_stability_certified remains false.

Evidence:
[fragment-lic6-stability40.json](../benchmarks/gxtb-eeqbc-fragment-20261013/fragment-lic6-stability40.json).

## Provenance and remaining acceptance

The original dirty source tree, relevant inputs and original executable
were preserved before editing. The updated executable's legacy mode
reproduces all four original-executable endpoint energies exactly.

- Original executable SHA-256:
  3274e66652e97e5ff0e1a49d18d54bd58bac05e3f8df253940e01a7b4ba3ed97
- Measured executable SHA-256:
  9d377f79084332336648a3a52dd593a204ffd47638d5b53a0d5f8fa0b01dcfa7
- Captured delta archive SHA-256:
  00e06582d847ca1ed27552de8e0c36851be68c733ee49d7ad8045757178e6580

The final
[production-source audit](../benchmarks/gxtb-eeqbc-fragment-20261013/final-production-provenance.json)
confirms all 12 production Rust files still match the measured binary's
source capture. Subsequent integration-test additions are identified
separately. This connects the final implementation to the performance
and voltage evidence.

Reproduction drivers are
[run_endpoint.py](../benchmarks/gxtb-eeqbc-fragment-20261013/run_endpoint.py),
[summarize_ab.py](../benchmarks/gxtb-eeqbc-fragment-20261013/summarize_ab.py) and
[run_stability.py](../benchmarks/gxtb-eeqbc-fragment-20261013/run_stability.py).
Each case JSON records its exact argument array, environment and source/input
identity. Core and integration test commands are preserved in validation-final.json.

The implementation-level P0 gates for the specified sectors now pass.
The following scientific acceptance items remain open:

1. Reference calibration of short-range transfer and binding, including the
   molecular SCF charge sign, broader fragments/geometries and independent DFT.
2. Dense periodic meshes, complete endpoint electronic-branch competition,
   complex-orbital/global stability, and independent periodic DFT.
3. Structural relaxation, cell/force/stress validation at battery geometries,
   temperature/free-energy corrections and equilibrium voltage accuracy.
4. Additional dissociation products inside a previously single declared
   sector require their asymptotic sectors to be specified before the scan.
   Complete SCF occupations and fragment charge sectors remain distinct
   model ingredients.
5. Full analytic nuclear Hessian and GPU Fragment response implementations.

The prototype can be selected explicitly for further controlled evaluation.
The physical-voltage acceptance gate remains closed.
