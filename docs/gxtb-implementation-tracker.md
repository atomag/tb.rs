# g-xTB Implementation Tracker

Date started: 2026-06-10

Principles:

- No fallback implementation: every production function must trace to paper, binary decompilation, generated code, or an existing translated tblite component.
- Prefer decompiled/generated references for formula recovery; use the paper/SI to name and structure the Rust code.
- Every production step gets a failing test first.
- Public/repo-facing names use Rust/domain style. Use `gxtb` for builders and
  method selection; keep `new_gxtb_*` only when documenting binary symbols.
- Table extraction is all-element by default. New recovered table families must
  cover the closed g-xTB supported range `Z=1..103` or document a hard symbol
  extent proving otherwise; partial H/O-only extraction is not acceptable.
- When the paper/SI gives a complete equation but the closed binary has not yet
  proved that the term is enabled or wired for the current runtime, implement
  the full equation in production and gate its runtime contribution with an
  explicit zero multiplier. The code comment must state the paper equation and
  why the weight is zero for binary parity. Do not replace those terms with
  simplified placeholders.

## Status Update: 2026-06-16

- Installed `radare2` 6.1.6 and added the repeatable host-side recovery script
  `scripts/extract_gxtb_r2pipe_recovery.py`. It uses `r2pipe` to read the x64
  statically linked `ref/xtb-gxtb/gxtb_x64/bin/xtb` symbol/string tables, emits
  bounded per-function radare2 views, and dumps block-data objects under
  `tmp/gxtb_r2pipe_recovery/out`. Raw extraction output remains outside
  production Rust.
- The refreshed r2pipe pass captured 371 recovery-target symbol matches, 307
  string matches, 21 function views, and 34 block-data objects. The clean x64
  symbol/string views contain `rep_q`, but still no `rep_q2` or `kq2` hit. This
  strengthens the current SI Eq. 53 audit: the full quadratic paper form stays
  implemented, while the binary-parity charge law keeps
  `GXTB_REPULSION_EQ53_BINARY_INACTIVE_QUADRATIC_SCALE = 0.0` until a real
  anonymous field or enabled branch is found.
- Source availability is now separated by component. EEQBC2025 is open-source
  and already implemented/tested from `ref/multicharge`, including finite and
  periodic charge solves. ACP and D4S-rev source paths appear in the closed x64
  debug/symbol metadata, but the local public `ref/tblite`/`ref/dftd4`
  checkouts do not contain those g-xTB modules; keep using the g-xTB paper plus
  closed-binary recovery for those deltas. Existing Rust ACP and D4S-rev modules
  already carry the full SI Eq. 80 and Eq. 161 paths with explicit
  binary-parity gates.
- Current recovery priority is unchanged: strict `get_kfock` parity still needs
  BO/onsite source-producer ownership for the recovered Hadamard branch. The
  r2pipe cache now gives a reproducible x64 symbol/function baseline before
  continuing with Rizin/rz-ghidra slices for source-view producers.

## Status Update: 2026-06-14

- Public finite water now has an active molecule-level guard for the
  charge-state repulsion energy boundary. A red public singlepoint test showed
  that adding the decompiled live `repulsion/get_energy` scalar shifted the
  printed water total by `+0.41187 Eh`, almost exactly the isolated
  repulsion-energy fixture. The current binary-compatible public path keeps the
  live SI Sec. 1.6 charge potential in SCC/Fock assembly, but excludes the
  matching scalar from the printed molecule SCF energy. `TB_DEBUG_ENERGY=1`
  still reports the scalar beside the other terms so the isolated decompiled
  `get_energy` fixture remains inspectable.
- The remaining public water mismatch is now the smaller but chemically
  important charge-response gap: Rust water ends near Mulliken charges
  `[-0.401843, 0.200922, 0.200922]`, while the cached binary fixture reports
  `[-0.65530845, 0.32765423, 0.32765423]`. The active public guard therefore
  uses a `2.0e-4 Eh` energy tolerance that catches the old repulsion scalar
  double-counting but does not claim final parity.
- A strict full `get_kfock` water call-2 cache test now exists as an ignored
  diagnostic in `xtb::gxtb_exchange`: current MFX+OFX gives AO `(0,0) =
  -0.094157 Eh`, while the binary `get_kfock` cache is `-0.479443 Eh`. This
  confirms the next implementation target is the recovered finite
  `get_kfock` Hadamard/source-producer branch, not another H0/q-vSZP or
  shell-TB rewrite. The missing layer is the semantic producer that maps SCF
  density/overlap/basis into the recovered `var_4a0`, `var_c80`, `var_4a8`,
  source-factor, and per-cluster scale descriptors; the low-level safe
  Hadamard/source helpers already exist.
- Implementation log: the first binary-register-to-decompiled-descriptor
  source bridge is now locked down. The ARM64 `mfx-get-kfock` fixture records
  `x3 = density` and `x4 = overlap`; the x64 decompile maps those to
  `arg4 -> var_4a8h` and `arg5 -> var_4a0h`. Safe Rust helpers now compose
  the recovered source and pre-worker stages with
  `density spin slice -> var_4a8/var_c80` and `overlap -> var_4a0`, while
  leaving the unresolved `iStack_920` source factor explicit. Active tests in
  `crates/tblite/tests/gxtb_exchange.rs` pin this against
  `water/mfx_get_kfock_call2.json`.
- Implementation log: the next `get_kfock` source-factor boundary is now
  descriptor-selected instead of passed as an already-shaped matrix.
  `GxtbKfockSourceFactorDescriptorInput` and the descriptor-backed source and
  pre-worker wrappers lower the reviewed x64 line-2084/2254
  `var_760h -> iStack_920` RHS source view from base offset plus row/column
  strides. The backing source data still has no final BO/onsite-RI chemistry
  label, and the zero-gated exchange branch remains disabled until that label
  is recovered.
- Implementation log: the reviewed x64 product block also now has a named
  `var_4a0h`-backed source/pre-worker path. The clean C seeds the RHS cursor
  from `var_4a0h` data plus descriptor strides before storing
  `iStack_920 = var_760 * var_4a0`; Rust exposes that as
  `gxtb_get_kfock_recovered_source_stage_with_var4a0_source_factor()` and the
  matching pre-worker helper. This is still a recovered setup boundary, not a
  nonzero dense exchange activation.
- Implementation log: `fcn.08016cf2` now has safe source-view expanders for the
  recovered scalar loop operands. Same-index expansion applies the decompiled
  element `+1` offset only to `primary_weight`, `diagonal_source`, and
  `secondary_source`; off-diagonal expansion applies it only to `mixed_source`
  and `diagonal_source`. This removes one source of descriptor churn while
  keeping the backing descriptors and BO/onsite-RI/onsite-FX chemistry labels
  explicit for the next parity-backed slice.
- Implementation log: the decompile slicer and Rust metadata now expose the
  `fcn.08016cf2` source-base register/local-stack map as
  `gxtb_get_kfock_outlined_worker_source_base_roles()`. This pins the pre-loop
  setup feeding source operand registers, for example same-index
  `primary_source` as `%r9` from `-0x930 + row offset` and off-diagonal
  `mixed_source` as `%r9` from `-0x920 + row offset`. It is still below final
  descriptor ownership and chemistry labels; the next slice should map these
  base slots back to `var_760h`/`iStack_800`/`iStack_860`/`iStack_8c0`/
  `iStack_d0`/`var_4a8h` where the binary proves that ancestry.
- Implementation log: the first source-base seed slice is now pinned for the
  fan-in-derived slots only. `gxtb_get_kfock_outlined_worker_source_base_seed_roles()`
  maps `-0x9c8`/`-0x968` to `iStack_8c0`, `-0x9b0`/`-0x910` to
  `iStack_800`, and `-0x9d0`/`-0x908` to `iStack_860`, matching the x64 seed
  stores before the scalar source loops. This remains a fan-in-only contract.
- Implementation log: the mixed cursor source-base seed slice is now pinned as
  `gxtb_get_kfock_outlined_worker_mixed_source_base_seed_roles()`. It maps
  `-0x930` to `var_4a8h`, `-0x920` to `iStack_d0`, and `-0x928`/`-0x900` to
  the hidden `var_760h`/`var_720h` pair. This recovers descriptor ancestry for
  the SI Eqs. 150-156 dense MFX/OFX source-vector plumbing, not final BO/
  onsite-RI/onsite-FX labels; the next slice should connect these
  descriptor-backed bases into source-view producer/value assembly and parity
  fixtures.
- Implementation log: `gxtb_get_kfock_outlined_worker_source_view_descriptor_roles()`
  now merges operand offset rules, source-base stack slots, and seed descriptor
  ancestry for all 19 recovered `fcn.08016cf2` source fields. This is the
  source-view descriptor plan for the SI Eqs. 150-156 dense MFX/OFX worker; it
  still stops before executing the exchange contribution or assigning BO/
  onsite-RI/onsite-FX labels. The next implementation slice should use this
  plan to build safe value producers from the recovered pre-worker stage and
  cache parity fixtures for the source vectors.
- Implementation log: `gxtb_get_kfock_outlined_worker_fan_in_source_view_cache_from_pre_worker_stage()`
  now builds the fan-in-owned source-vector cache from the recovered
  pre-worker stage. It covers `iStack_8c0` row-offset/outer-source slots
  `-0x9c8`/`-0x968`, `iStack_800` slots `-0x9b0`/`-0x910`, and
  `iStack_860` slots `-0x9d0`/`-0x908`, including the recovered `var_878`
  scale on `-0x910` and `-0x968`. The current `var_4a8`, current
  `iStack_d0`, and mixed `var_760` source-window producers remain the next
  decompile-backed value slice before full source-view slot assembly.
- Implementation log: the `fcn.08016cf2` tail-store weight offsets are also
  lowered into safe Rust view selection. `gxtb_get_kfock_outlined_worker_tail_weights_from_views()`
  reads the primary weight from the raw `%r9` cursor, applies the recovered
  `+1` offset for diagonal secondary weight, and applies the recovered `+1`
  offset for mirror weight while leaving `%r10` index provenance and descriptor
  backing storage explicit.
- Implementation log: `gxtb_get_kfock_outlined_worker_apply_source_view_slots()`
  now composes the recovered `fcn.08016cf2` source-vector and tail-weight views
  in the nested `%rcx/%rdi` tail-loop order. This is the decompiled worker
  plumbing under the SI Eqs. 150-156 dense MFX/OFX full-Fock boundary: it
  validates branch order, binds each slot's tail-weight `primary_register_index`
  to the raw `%rcx` value, expands branch-specific source views, and selects
  only the tail weights consumed by that branch. It still does not assign final
  BO/onsite-RI/onsite-FX labels; the next recovered layer is the source-vector
  producer/backing descriptor mapping.

## Status Update: 2026-06-12

- Finite `g-xTB` singlepoint runtime preparation now builds the full
  `GxtbPreparedPreScfComponents` substrate before preparing SCC. The runtime
  derives the internal H0/TB/repulsion/MFX CN channel from that state, installs
  the verified `H_EHT + H_ACP` matrix as geometry H0, and then wires the
  TB1/TB2 shell-TB hook plus default dense MFX/OFX hook without callers
  manually injecting CN. Periodic singlepoint runtime preparation deliberately
  errors until the caller can pass the explicit translation set required by the
  recovered CN kernels.
- `GxtbModel::prepare_finite_pre_scf_components_with_gxtb_defaults` is now the
  safe finite-molecule substrate for public `gxtb` wiring. It solves closed
  EEQBC2025, computes all source-backed CN channels, lowers separate
  H0-adapted and ACP descriptor q-vSZP bases, assembles `H_EHT + H_ACP`, and
  returns the SI Eq. 15 atomic increment plus charge-dependent g-xTB repulsion.
  It now feeds the public `CalculatorBuilder::gxtb` entry point and does not
  use a GFN repulsion/dispersion placeholder.
- `PreparedSinglepointScfState` can now consume that finite pre-SCF substrate
  and install the prepared SI Eq. 15 / SI Eq. 62 one-electron matrix
  `H_EHT + H_ACP` into `ScfGeometryCache::h0_matrix`. The hook validates atom
  numbers, internal CN, and H0 q-vSZP AO layout before replacing the generic
  bare-H0 matrix, so the eventual public `gxtb` path cannot accidentally enter
  SCC with ACP missing.
- The finite g-xTB singlepoint classical pre-SCF path now consumes the same
  prepared substrate for SI Eq. 15 scalar and atomwise energy storage:
  `E_incr` comes from the recovered element increment table and repulsion comes
  from the charge-dependent g-xTB repulsion cache. The branch no longer asks the
  generic `EffectiveRepulsion` or non-SC D4 objects for g-xTB classical energy.
- A finite public `CalculatorBuilder::gxtb` / `XtbCalculator::gxtb` path now
  exists. It uses the prepared H0-adapted q-vSZP basis, rejects periodic inputs
  through the finite pre-SCF substrate, routes public classical energy through
  `E_incr + E_rep`, and runs at least one prepared SCF iteration using the
  runtime-owned binary-wired D4S-rev cache rather than an unprepared generic D4
  slot. The constructor also turns `Structure::num_unpaired > 0` into the
  required spin-channel request, matching the cached water-cation binary fixture
  boundary (`--chrg 1 --uhf 1`) and the neutral hydroxyl radical fixture
  boundary (`--chrg 0 --uhf 1`) while leaving the actual g-xTB spin
  energy/potential constants in `GxtbSpinPolarization`. This is runnable finite
  orchestration, not a claim of full end-to-end binary parity yet.
- The public finite g-xTB classical energy API now returns named components
  rather than only an anonymous subtotal: SI Eq. 15 atomic increment, finite
  pre-SCF charge-state repulsion, current binary-wired D4S-rev zero-scaled
  contribution, and any extra non-SCF interactions. The water fixture pins the
  atomic increment against printed binary output and separately records that
  `repulsion_energy.json` is an isolated later `get_energy` call at
  `[-0.4610768114, 0.2305384057, 0.2305384057]`, not the pre-SCF EEQBC
  repulsion scalar. This avoids reusing that fixture as a classical pre-SCF
  target before SCF charge-state repulsion is wired.
- The prepared g-xTB SCF runtime now carries a real `GxtbModel` plus cache and
  adds SI Sec. 1.6 repulsion through the current `wfn%qat` charge state at the
  SCC potential boundary. The isolated binary repulsion fixtures still prove
  both the `vat/vsh` potential delta and the matching decompiled `get_energy`
  scalar, but public molecule energy excludes that scalar for current binary
  parity. To avoid double-counting, the singlepoint pre-SCF classical subtotal
  now keeps only `E_incr` plus non-SCF interactions; the finite pre-SCF
  repulsion and live `get_energy` scalar remain named diagnostics/components,
  not final-energy addends.
- The g-xTB spin-polarization term is now wired beyond the table/helper layer:
  direct SCC potential construction and prepared g-xTB SCF runtime construction
  install `GxtbSpinPolarization`, the magnetization-channel shell potential is
  added through SI Eq. 124, and SCF energy includes the matching SI Eq. 120
  term. For g-xTB, the generic upstream `SpinPolarization` object is treated as
  the spin-channel request only; the actual energy/potential constants come
  from the recovered g-xTB W0 table and `pa_wll_scale`.
- The public SCC potential convenience builder now also includes the g-xTB
  TB1/TB2 shell-TB contribution when called with a g-xTB H0 and internal CN.
  A water binary fixture gate compares the combined first-order onsite and
  charge-type/offsite shell potential deltas after the normal Fock-preparation
  spread, so direct potential probes and the prepared SCF loop no longer
  exercise different g-xTB shell-TB surfaces.
- The all-element extraction audit is the required table checkpoint:
  `python3 scripts/gxtb_table_coverage.py --values-out tmp/gxtb_tables/all_element_tables.json`.
  The ignored cache materializes every currently recovered table family for
  `Z=1..103`, including xTB-module ACP/H0/TB/Fock tables, repulsion plus the
  pair-radius triangle, closed/open EEQBC2025, q-vSZP parameters and basis,
  one-center exchange, spin-polarization W0 constants, and D4S-rev data.

## Status Snapshot: 2026-06-11

This is the current step-back view. The repository now has a real g-xTB
pre-SCF/component foundation, but it is not yet a runnable `CalculatorBuilder::gxtb`
implementation. The strongest implementation rule is unchanged: use paper/source
for structure and equations, but executable parity follows the `ref/xtb-gxtb`
binary when the closed implementation extends or differs from the printed SI.
The dedicated mismatch/progress/sequence audit is
`docs/gxtb-stepback-audit-2026-06-11.md`.
The corrected paper-equation read is
`papers/gxtb-supporting-information.manual-parse.md`, based on manual
inspection of rendered SI page images under `tmp/gxtb_si_equation_pages/`
and the re-rendered no-OCR check under `tmp/pdfs/gxtb_equation_check/`, rather
than OCR. The latest Poppler render from the saved `papers/` PDFs is under
`tmp/pdfs/equation_visual_recheck_2026_06_11/`. The implementation-facing
audit notes are in `docs/gxtb-manual-equation-audit-2026-06-11.md`.

### Mismatches Found

- **H0 source-state parity is now a strict production gate for the water
  addition fixture.** The old Molden-basis water binary gate is now known to
  use the wrong basis for the H0 source state and remains a diagnostic only.
  The production pre-SCF route reproduces the binary water normal and H0
  `get_qeff` callback values, and the active fixture
  `gxtb_water_h0_addition_matches_binary_with_prescf_h0_qvszp_basis` compares
  Rust's H0 addition against the binary final H0 matrix after subtracting the
  captured preexisting base matrix in
  `tests/fixtures/gxtb/water/h0_matrix.json`. That gate now passes at the usual
  `3.0e-12 Eh` tolerance after recovering the binary-compatible H0 covalent
  radius scale (`aatoau = 1.889725949`) from the ARM64 object/writeback probes.
  The ARM64 writeback probe resolves the final CAS-add loop:
  the binary writes `old + d29 * source_block_value` into both symmetric AO
  targets. For AO `(3, 4)`, the binary source is `0.9119497961231474`, the scale
  is `-0.2888557523752931`, and the preexisting target value is
  `-0.00023644619157564225`, giving the cached binary matrix entry exactly.
  Therefore target orientation and the final multiply/add are no longer the
  leading suspects. The non-ignored Rust fixture
  `gxtb_h0_qvszp_descriptor_states_reproduce_binary_overlap_source_block`
  also proves that, once the probed binary qeff/normalization states are
  supplied to the H0 q-vSZP descriptors, Rust `overlap_cgto` reproduces the raw
  binary O-H and H-H source values. Production `gxtb_h0_basis_set` now applies
  the same descriptor self-normalization, and the seeded source-block reducer
  reproduces the captured O-H/H-H post-transform source values with max error
  `3.330669073875e-16`. Closed EEQBC now also feeds production pre-SCF q-vSZP
  state that reproduces the binary water normal and H0 `get_qeff` callback
  values. The component one-electron parity gap is therefore no longer H0
  source-state/scalar assembly: isolated H0 addition and isolated ACP are now
  fixture-gated, and their `H_EHT + H_ACP` sum is gated component-wise.
- **The H0 `overlap_cgto` prepared-CGTO payload now exposes both base and
  charge-coefficient columns, and the callback formula is recovered.**
  The LLDB decoder follows the Fortran descriptors to the actual
  `cgto_type` payloads used by the immediate H0 path returning to
  `0x1001a4238`. For water, the decoded H s, O s, and O p exponents match
  `basisq_gxtb` times the extracted `H0_QVSZP_EXP_SCALE` values exactly:
  H s `1.0620846674`, O s `1.0279753385`, and O p `1.2723840699`.
  The first coefficient block matches
  `base_coefficient * primitive_gaussian_normalization(l, alpha_scaled)`, and
  the following block matches the primitive-normalized q-vSZP charge
  coefficients. Rust now prepares H0 coefficients as
  `(base + qeff*qcoeff) * primitive_gaussian_normalization(...)`, without the
  generic q-vSZP shell self-normalization, and gates this with
  `h0_qvszp_coefficients_match_decoded_binary_primitive_normalization`.
  The x64 `qvszp_get_coeffs` decompile shows the binary materialization formula
  is `normalization * (base + qeff*qcoeff)`, and the ARM64 materialized arrays
  fit that formula to roundoff. Production H0 q-vSZP lowering now applies the
  same non-gradient normalization state before lowering into a `BasisSet`; the
  water pre-SCF path now produces the same H0 callback qeff values through
  closed EEQBC plus source-backed q-vSZP CN.
- **The actual H0 overlap loop uses q-vSZP descriptor callbacks before
  multiplying primitives.** The corrected ARM64
  `--probe h0-overlap-materialized` breakpoint at `0x1000dc1d8` stops after the
  `overlap_cgto` descriptor callbacks and captures the coefficient arrays that
  the primitive loop multiplies. For the first water O(s)-H(s) call, those
  temporaries begin with O(s)
  `[-1.342634393091, 1.140219598446, 0.301416280111]` and H(s)
  `[0.036515103352, 0.063899161322, 0.114115149056]`; the first O(p)-H(s)
  call begins with O(p)
  `[2.003039566869, 2.435552738066, 1.772937516429]`. The x64 decompile shows
  these are exactly `normalization * (base + qeff*qcoeff)` when fitted against
  the decoded raw base/qcoeff columns. First-call fitted normalization/qeff
  values are O(s) `1.182448778192427` / `-0.0370214699409933`, H(s)
  `0.5975241203560476` / `0.3062218254099106`, and O(p)
  `0.632543435121114` / `-0.03702146994098896`. The H0 source-block parity
  target is therefore met once the qeff state is supplied to the H0 descriptor.
  The newer `--probe qvszp-get-coeffs`
  callback-state dump confirms those immediate `overlap_cgto` values directly
  and also shows that adjacent `multipole_cgto` callbacks use different O/H
  qeff and normalization state. The multipole callbacks also use normal
  unscaled q-vSZP descriptors rather than the H0 exponent-scaled descriptors.
  That rules out a single atom-level qeff cache, and also rules out one shared
  H0 descriptor, as the full H0-adjacent descriptor contract.
- **The H0 diatomic transform itself is no longer suspect.** The ARM64
  `--probe h0-diat-trafo` dump captures the binary `diat_trafo` input/output
  block for water, and `ceh::diat_trafo` now matches the first O-H block
  exactly in a Rust unit test. The mismatch must be before or after that
  kernel: `multipole_cgto`/scaled-overlap block construction, shell/AO index
  mapping, same-center/offsite branch choice, or source-block state before
  final writeback.
- **The H0 overlap/writeback probes narrow the remaining mismatch to
  molecule-level H0 source/scalar assembly.** The corrected ARM64
  `--probe h0-overlap-cgto` dump captures
  the immediate `overlap_cgto` buffers returned to the generic H0 worker at
  `0x1001a4238`. For the first O-H direction, two successive calls leave the
  in-place pre-transform column as `[0.509584906987, 0,
  0.235888760679, 0.354851007823]`, exactly matching the first
  `diat_trafo` input. For H-H, the H0 pre-transform s/s value is
  `0.22394101782707865`, not the ordinary exported Molden/SCF overlap
  `0.1946340697246`. The `--probe h0-writeback` dump then shows the
  post-transform source values actually written: O-H source values
  `1.3096083758802068`, `0.6062226186961875`, and
  `0.9119497961231474`, plus H-H source `0.6938730506311249`. The earlier
  `--probe h0-multipole-cgto` dump is still useful for ABI/integral evidence,
  but it is not the immediate source path for these first H0 matrix writes.
  Rust now reproduces these source values through the production H0 q-vSZP
  `BasisSet` when supplied the probed O/H qeffs.
- **H0 object evidence is now table- and scalar-aligned for the water H0-addition
  gate.** The x64
  Ghidra object layout gives the closed semantic slots, while the ARM64 parity
  binary uses different compiler descriptor views. Runtime LLDB confirms the
  live H0 object is in `x5` and now identifies the self-energy, CN-shift,
  `shpoly2`, `shpoly4`, `hscale`, radius, and sigma/pi/delta views for water.
  The final scalar miss was the ordinary-element radius conversion; Rust now
  uses the binary-compatible H0 covalent-radius scale for those object slots.
- **H0 paper and binary differ in the polynomial detail.** SI Sec. 1.7
  Eqs. 66-67 describe a first-order atomic shell polynomial. The recovered
  generic H0 object has three slots: a zero base square-root slot, non-zero
  linear `shpoly2`, and non-zero quadratic-distance `shpoly4`. Rust now follows
  the binary object contract and documents this as a closed implementation
  extension to the printed equation.
- **q-vSZP `get_qeff` is now binary-closed while the paper/source formula stays
  explicit.** SI Sec. 1.2 Eq. 28, the g-xTB main text Eq. 11, the published
  q-vSZP Eq. 3, and `ref/qvSZP/src/write_output.f90` express the final
  descriptor contribution as a CN-charge cross term. ARM64 Ghidra/Rizin for
  `___tblite_basis_qvszp_MOD_get_qeff`, plus the live `cgto_update` router
  probe, shows the executable helper computes
  `k0*(q - k1*q^2) + k2*(sqrt(CN + 1e-12)-1e-6) + k3*CN*q`. Rust
  `qvszp_effective_charge` now follows that binary helper, while the parsed SI
  keeps the printed equation as the theory anchor.
- **The direct binary `get_qeff` hook is a callback-state probe, not the open
  q-vSZP implementation route.** The ARM64 `--probe qvszp-get-qeff` fixture at
  `tmp/gxtb_h0_dump/lldb/water_h0_qvszp_get_qeff_state.json` returns the
  scalar qeff in floating register `d1` from `cgto_update`. For water it matches
  the existing `get_coeffs` callback states exactly: normal O/H qeffs
  `-0.07690875892375719` / `0.45338274732884193`, and H0 O/H qeffs
  `-0.03702146994098871` / `0.3062218254099106`. The companion
  `--probe qvszp-cgto-update` fixture proves `cgto_update` receives the q-vSZP
  CN in `x3` and the charge scalar in `x4`; `get_qeff` then sees charge in `x1`
  and CN in `x2`. The binary charge scalars entering q-vSZP for water are O/H
  `-0.33341855227710043` / `0.1667092761385502`. Rust now reproduces those
  values through `Eeqbc2025Parameters::gxtb_2025()`; q-vSZP itself remains
  source-backed from `ref/qvSZP` and
  `ref/qvSZP/q-vSZP_basis/basisq_gxtb`.
- **Closed g-xTB EEQBC2025 is a separate parameterization from public
  multicharge.** Direct LLDB calls to the ARM64 scalar helpers dumped all
  H-Lr `chi`, `eta`, `rad`, `kcnchi`, `kqchi`, `cap`, `cov_radii`, `avg_cn`,
  and `rvdw_scale` tables into
  `tmp/gxtb_h0_dump/lldb/gxtb_eeqbc_direct_params.json`; the generated Rust
  table lives in `crates/tblite/src/multicharge/eeqbc2025_gxtb_param.rs` and is
  regenerated by `scripts/extract_gxtb_eeqbc_params.py`. The closed model uses
  the same EEQBC matrix equations as public multicharge, but with `kcnrad =
  0.30`, `kbc = 0.75`, no `kqeta`/charge-hardness term, and pair vdW radii
  scaled by the arithmetic mean of the two element `rvdw_scale` values. For
  water this reproduces the binary `mctc_ncoord` CN, EN-weighted `qloc`,
  `get_cmat_0d`, `get_xvec`, `get_coulomb_matrix`, and final
  `get_eeqbc_charges` values to roundoff. Public `multicharge_2025()` remains
  unchanged for open-source reference parity tests.
- **H0-adapted q-vSZP lowering now has decoded CGTO payload parity and injected-state
  source-block parity.** q-vSZP lowering implements SI Sec. 1.2 Eqs. 26-27,
  the decompiled `get_qeff` slice adjacent to Eq. 28, and the decompiled
  `get_coeffs` formula. The H0 path now applies the extracted
  `pa_h0_qvszp_k0/k2/k3_scal` and `ps_h0_qvszp_exp_scal` tables, keeps `k1`
  unchanged as specified by the SI, removes polarization shells through the
  binary `NSHELL` prefix, and lowers a separate H0 q-vSZP `BasisSet`. Runtime
  CGTO decoding validates exponent scaling, primitive normalization, and the
  presence of the charge-coefficient block for the water H0 H s, O s, and O p
  source CGTOs. Safe Rust descriptor materialization and production H0 q-vSZP
  `BasisSet` lowering now also reproduce the probed binary raw H0 O-H and H-H
  overlap source values, and the source-backed pre-SCF path now supplies the
  same H0 qeffs for the water fixture. The open mismatch is no longer q-vSZP
  implementation or charge production for that fixture; it is the remaining
  full H0 matrix assembly/scalar path around the source block. The writeback
  probe still shows why this path needs binary source-block parity: for H-H, the
  binary H0 source is
  `0.22394101782707865 * ksig(H,H) = 0.6938730506311249`, while the exported
  ordinary overlap is only `0.1946340697246`.
- **The generic H0 gradient path is not g-xTB-aligned yet.** The non-gradient
  H0 matrix path now carries the recovered `shpoly`/`shpoly2`/`shpoly4`
  contract. The generic derivative path still stores only `get_shpoly` in
  `H0ShellMeta` and differentiates the legacy one-slot expression, so it must
  not be treated as g-xTB gradient coverage until the H0 source-block/scalar
  parity and derivative formulas are recovered.
- **CN routing is structurally aligned; all four CN producers now have a
  source-backed finite/explicit-image path.**
  `GxtbPreScfState` separates EEQBC, q-vSZP, internal H0/TB/repulsion/MFX, and
  D4S-rev CN channels as required by SI Sec. 1.4. EEQBC CN is produced through
  the multicharge-backed path, finite q-vSZP CN is produced from
  `ref/qvSZP::ncoord_basq`, and the internal H0/TB/repulsion/MFX CN now follows
  the mctc `erf` channel with the extracted g-xTB `CN_RCOV` table. D4S-rev CN is
  now produced through the D4 `erf` kernel with Head-Gordon electronegativity
  weighting, `30 bohr` cutoff from the x64 `new_d4srev_dispersion` constructor,
  scaled Pyykko radii, and a `Z=1..103` guard matching the extracted D4S-rev
  model/reference tables.
- **Repulsion has a paper/binary audit item.** SI Sec. 1.6 Eq. 53 includes a
  quadratic charge term in `Zeff`, confirmed from the rendered SI page
  image; the recovered `get_scaled_zeff` slice and extracted `pa_rep_*` tables
  expose the linear binary path
  `Zeff * (1 - rep_q * q)`. Keep the decompiled linear path for parity
  until x64 decompile/symbol evidence proves where the quadratic term lives.
  Production Rust now has an explicit `GxtbRepulsionChargeLaw` with both the
  decompiled linear law and the full Eq. 53 quadratic form, including the
  corresponding `dZeff/dq` charge-potential derivative. The default g-xTB table
  route remains the decompiled-linear law because x64 `libxtb.a` and the ARM64
  parity dylib expose `pa_rep_q` but no `pa_rep_q2` symbol/table in the current
  binary artifacts. That binary route now keeps the Eq. 53 quadratic slot as
  the named `GXTB_REPULSION_EQ53_BINARY_INACTIVE_QUADRATIC_SCALE = 0.0`
  multiplier, so the full equation shape is present without silently enabling
  an unrecovered term.
  The same no-OCR recheck confirms Eq. 54 is single-exponential on paper, while
  current Rust keeps the second exponential branch recovered from the binary;
  this is a separate closed-implementation extension until isolated repulsion
  fixtures prove the component behavior.
- **ACP is binary-gated at the component level.** The operator follows SI
  Sec. 1.8 Eqs. 75c, 78c, 79, and 80 with extracted tables. Rust mirrors the
  x64 object form: primitive-normalized auxiliary projectors plus a signed
  `ps_acp_level` diagonal weight between overlap factors. The ARM64
  `get_acp` fixture shows `x6 + 0xb0` is the signed `36 x 6`
  auxiliary-overlap workspace and saved entry `x7` is the existing H0
  accumulator; post-minus-pre `x7` is isolated `H_ACP`. ACP uses the normal
  q-vSZP descriptor callback basis, not the H0 qeff basis or the open-source
  normal q-vSZP shell-normalization path. `GxtbModel` now has a distinct ACP
  basis route and a component-gated `H_EHT + H_ACP` sum for water.

### Paper Alignment Audit

- **SI Eq. 15 energy decomposition:** the Rust code has component pieces for
  EEQBC, q-vSZP, repulsion, H0 table shape, ACP, and the paper-level
  `HEHT + HACP` one-electron matrix. First- and second-order shell TB now enter
  the prepared SCC loop as charge-dependent raw atom/shell potentials plus
  matching energy terms. It still does not assemble the full g-xTB energy
  expression because dense exchange, D4S-rev, higher-order TB, gradients, and
  the public calculator are not wired into one SCF path.
- **SI Sec. 1.2 q-vSZP:** q-vSZP coefficient update, normalization,
  effective-charge descriptor, and `BasisSet` lowering are implemented from the
  paper/open-source q-vSZP formula. The paper-specific H0 q-vSZP variant now
  has a production lowering path: exponent scaling, H0 effective-charge
  scaling, and light-element polarization-shell removal are table-driven. The
  exponent/shell-prefix part is binary-validated for the water H0 path, and the
  raw prepared coefficients match the decoded primitive-normalized H0 CGTO
  payload. Descriptor callback materialization and numeric raw source-block
  values now match the binary when the probed callback state is injected, and
  closed EEQBC now produces the same water normal/H0 qeff state through the
  source-backed q-vSZP CN path. ACP additionally uses the normal descriptor
  basis recovered from later `overlap_cgto` callback states in `get_acp`.
  The remaining H0 decompile audit is therefore
  post-qeff matrix assembly: shell-pair scalar, branch, reuse, and writeback
  context around the source block.
- **SI Sec. 1.4 CN channels:** the Rust state separates the different CN roles,
  which is the correct shape. q-vSZP CN is now source-backed from
  `ref/qvSZP::ncoord_basq`, and the internal H0/TB/repulsion/MFX CN channel is
  produced with the recovered g-xTB `erf` form. The re-rendered SI Eq. 47 image
  prints the opposite sign from the recovered executable; Rust follows the
  executable sign where CN decreases with distance. D4S-rev CN is now produced
  through the D4 `erf` kernel with the recovered `30 bohr` cutoff. Derivatives
  and PBC policy for q-vSZP CN remain future gradient work.
- **SI Sec. 1.6 repulsion:** the implemented non-gradient path follows the
  decompiled binary tables and formulas. The paper/binary mismatch is the
  printed quadratic charge-dependent `Zeff` term versus the recovered linear
  `Zeff * (1 - rep_q * q)` path. The isolated `get_energy` fixture also shows
  that the closed function receives a runtime charge-state vector, not
  necessarily the raw solved EEQBC vector; the water fixture's charge state is
  inverted from the binary `scaled_zeff` cache as
  `[-0.4610768114, 0.2305384057, 0.2305384057]`. Keep the binary path, but mark
  the quadratic term as an explicit paper/binary compatibility note before
  gradients or final component claims: the x64 symbol audit in
  `scripts/extract_gxtb_xtb_tables.py` now verifies the current archive exposes
  `pa_rep_q` and no `pa_rep_q2`/`pa_rep_kq2` candidate table.
- **SI Sec. 1.7 H0:** table accessors, angular `hscale`, polynomial slots,
  radii, diatomic scaling, `diat_trafo`, and the final symmetric writeback loop
  are now binary-aligned. The remaining mismatch is not the printed Wolfsberg
  form itself; it is the closed implementation's H0-adapted q-vSZP source block
  and any shell-pair branch state used before writeback.
- **SI Sec. 1.8 ACP:** the local auxiliary-overlap operator is implemented with
  real tables and comments carrying the relevant equations. The implementation
  applies primitive Gaussian normalization and the binary-observed
  `S_ACP diag(c_ACP) S_ACP^T` form so negative ACP levels survive. The
  isolated ARM64 `get_acp` fixture now gates both the signed auxiliary-overlap
  workspace and final `H_ACP`; the paper-level `H_EHT + H_ACP` matrix is gated
  component-wise from isolated H0 and ACP binary fixtures.
- **SI Sec. 1.9+ SCF terms:** the existing `InteractionType` atom/shell
  potential interface can host Coulomb/TB-like potentials, but it cannot express
  range-separated Mulliken Fock exchange. A dense density-matrix-dependent Fock
  hook is required before implementing exchange faithfully. The second-order
  shell TB/Coulomb builder now exists as a production `EffectiveCoulomb` input:
  it extracts `pa_hubbard_parameter`, `pa_tb2_hubbard_cn`, and
  `ps_tb2_shell_hubbard` from the x64 object, applies SI Eq. 102 atom-local CN
  scaling, and uses the decompiled `gexp = 1` plus harmonic averaging selected
  by `tblite_utils_average::new_average(id=2)`. The first-order shell TB helper
  now extracts `pa_tb1_ipea_cn`, `ps_tb1_ipea`, and `ps_tb1_zeffsh`; implements
  SI Eqs. 83 and 89 with the decompiled onsite literals `1.0`, `0.025`, and
  `0.666666666`; and mirrors the closed implementation's square-root CN
  scaling `sqrt(CN + 1e-12) - 1e-6` instead of the printed linear Eq. 84 form.
  The water first-order onsite component is now fixture-gated against the ARM64
  `tblite_coulomb_firstorder::get_potential` call-9 `vat`/`vsh` deltas. The
  offsite Eq. 86 sign is now pinned through the ARM64
  `tblite_coulomb_charge_type::get_potential` call-9 fixture: after the x64
  `get_amat_0d` slice exposed TB2 square-root CN scaling and the
  `k^(2),x = 0.294621155` screened denominator from SI Eq. 101, Rust's
  `TB2 potential + TB1 offsite potential` reproduces the binary shell
  potential deltas to `3.0e-12`. A
  `GxtbShellTbRuntime` now owns TB1, TB2, and the TB2 shell Coulomb cache, then
  adds the TB1/TB2 raw `vat`/`vsh` channels and matching energy components from
  the current `Wavefunction` shell/atom Mulliken charges. `PreparedSinglepointScfState`
  now builds that runtime automatically for g-xTB Hamiltonians from the prepared
  internal CN channel, and `run_prepared_coulomb_scf` threads it through the SCC
  mixer, Fock-potential update, and energy expression. This is still not the
  public g-xTB calculator. The shell-TB parity gate now also includes neutral
  methane: ARM64 `tblite_coulomb_firstorder::get_potential` and
  `tblite_coulomb_charge_type::get_potential` final call-8 fixtures reproduce
  the C/H shell partition and TB1/TB2 shell potentials to `3.0e-12`. The fixture
  dump path now records binary `wfn%qat`/`wfn%qsh` from the recovered ARM64
  wavefunction offsets `0x270`/`0x2c8`; the first methane red/green cycle also
  pinned that molecule fixtures must use the mctc CODATA coordinate conversion,
  not the older q-vSZP/H0 radius `aatoau`. Remaining work is broader shell
  population fixtures, higher-order TB/multipoles, and the full
  pre-SCF-to-SCF orchestration.

### Implemented Foundation

- Local paper/SI cache under `papers/`, plus Rizin/rev.ng/c2rust extraction
  tooling and per-function slice reports under `tmp/decomp/`.
- Real extracted/generated tables for EEQBC2025, H0-adjacent data, ACP, and
  non-gradient repulsion. Base q-vSZP formulas and basis parameters come from
  the open `ref/qvSZP` implementation and
  `ref/qvSZP/q-vSZP_basis/basisq_gxtb`; decompile is not the primary q-vSZP
  implementation route.
- EEQBC2025 finite and 3D periodic charge solves from `ref/multicharge`, with
  parity tests against open-source multicharge fixtures.
- q-vSZP parsing, base parameter extraction from `basisq_gxtb`, g-xTB
  effective-charge descriptors, coefficient adaptation, normalization, normal
  `BasisSet` lowering, finite `ref/qvSZP::ncoord_basq` CN production,
  H0-adapted q-vSZP parameter/exponent scaling,
  polarization-shell removal, and separate H0 `BasisSet` lowering. The
  H0 exponent/shell-prefix path and primitive-normalized raw prepared base/qcoeff
  columns are checked against decoded binary CGTO payloads. Safe Rust q-vSZP
  descriptor helpers now preserve the two-column callback payload and reproduce
  both the H0-overlap and normal/multipole binary materialized coefficient
  sentinels. The non-gradient `get_normalization` state is reproduced with the
  existing Rust `overlap_cgto` self-overlap kernel, and H0 fixtures now
  reproduce both raw and post-transform binary O-H/H-H source values from the
  probed qeffs. The recovered materialization, normalization, and first
  source-block formulas are known, and production pre-SCF qeff generation now
  matches the binary water callback state. The remaining H0 work is full-matrix
  source/scalar assembly, not another q-vSZP basis rewrite.
- Non-gradient g-xTB repulsion cache, energy, and charge-potential derivative
  from decompiled binary semantics. The water ARM64 fixtures now pin the
  binary pair damping slots, repulsion matrix, scaled Zeff vector, energy and
  potential matvecs, atomic alpha, atomwise energy from isolated `get_energy`,
  and atomwise `potential_type%vat` delta from isolated `get_potential`.
- g-xTB second-order shell TB/Coulomb model construction. The new
  `GxtbSecondOrderShellTb` builder produces the CN-scaled shell hardness table,
  harmonic pair Hubbard tensor, and `EffectiveCoulomb` model used by the shared
  shell Coulomb cache. Focused tests pin the real extracted TB2 tables, SI
  Eq. 102 scaling, the decompiled `gexp = 1`/harmonic kernel, and
  `E = 1/2 q^T A q`, `V = A q` behavior for a water-shaped q-vSZP shell layout.
- Prepared SCC insertion for g-xTB first-/second-order shell TB. When a prepared
  g-xTB SCF state has internal CN, it owns a `GxtbShellTbRuntime`; the shared SCC
  driver treats this as a shell-resolved mixer channel, adds TB1/TB2 raw
  potentials before shell-potential Fock preparation, and adds the matching
  TB1/TB2 energy contribution each iteration. Molecule-level shell-TB component
  fixtures now cover water and methane, with methane adding a carbon `s/p`
  shell split and a second final-SCF-cycle call pattern.
- g-xTB H0 defaults for shell self-energies, CN shifts, reference occupations,
  q-vSZP exponent scales, `get_rad`, `get_shpoly2`, `get_shpoly4`,
  `get_diat_scale`, `new_gxtb_h0spec`/`get_hscale`, and CEH-style
  diatomic-frame scaled overlap. ARM64 runtime probes independently confirm
  the self-energy, CN-shift, `shpoly2`, `shpoly4`, `hscale`, radius, and
  sigma/pi/delta object views for the water fixture, and a direct
  `diat_trafo` probe confirms the transform kernel on the first O-H H0 block.
  Runtime probes now capture the `overlap_cgto` buffers feeding the first H0
  `diat_trafo` calls, the earlier `multipole_cgto` buffers for the adjacent
  integral path, the decoded H0-path CGTO payloads, and the exact
  post-transform source values, scale factors, and symmetric AO targets at
  writeback. These probes define the parity target for the H0-adapted q-vSZP
  source block and show that the immediate blocker is the exact
  effective-charge/source-CGTO state feeding raw `overlap_cgto`.
- ACP table parsing/defaults, the normal q-vSZP descriptor basis route used by
  binary `get_acp`, local one-electron operator, and
  `GxtbOneElectronHamiltonian` assembly/energy for `H_EHT + H_ACP`.
- Dense AO-space SCF contribution plumbing for density-matrix-dependent terms,
  plus the first MFX kernel from SI Eqs. 150-153: `f_avg`, compact Eq. 153
  AO Fock matrix contraction with direct Eq. 153 parity coverage using the
  rendered `-1/8` coefficient,
  `1/2 Tr(F o P)` energy, and an AO-gamma-backed
  `GxtbMfxDenseFock` contribution object. The MFX AO gamma builder now expands
  the real recovered g-xTB shell Hubbard and averaging-exponent tables through
  SI Eq. 149 with explicit or recovered-default `R0_AB` reference distances, and
  `GxtbMfxDenseFock::from_gxtb_tables` plus
  `GxtbModel::mfx_dense_fock_from_pre_scf_state` expose that path at the
  production pre-SCF boundary. `GxtbMfxDenseFock::from_gxtb_tables_with_gxtb_defaults`
  and the matching `GxtbModel` wrapper now build the x64-recovered default
  `R0_AB` matrix and SI Eq. 149 kernel defaults without caller injection.
  OFX now has the paper-level Eq. 156 dual-density builder, Eq. 155 onsite
  energy assembly over an AO-resolved, already alpha-scaled `Lambda` matrix,
  recovered x64 `tblite_data_onecxints` one-center integral table materialized
  as production Rust data, an alpha-scaled `Lambda` builder, and a rendered
  SI Eq. 159 Fock assembly test. `GxtbOfxDenseFock` now exposes this path
  through the dense-Fock trait, and `GxtbModel` can build it from the validated
  pre-SCF state with recovered `alpha = 0.15`. `GxtbMfxOfxDenseFock` now
  composes the verified SI Sec. 1.15 MFX and SI Sec. 1.16 OFX dense-Fock terms
  through one SCF hook, matching the additive `get_kfock` call structure visible
  in the x64 object. The remaining exchange implementation gap is the
  decompiled onsite-RI/BO correction branch inside `new_exchange_fock` /
  `get_kfock`. The finite-system `get_gbocorr_0d` atom-pair damping formula is
  now recovered as `gxtb_bocorr_damping_matrix`: for off-diagonal pairs it
  evaluates `0.5 * strength_AB * (1 + erf(-kq * (R_AB - R0_AB) / width_AB))`
  and mirrors the result to the symmetric atom-pair slot, matching the x64
  outlined loop at `0x8054fe9`. The constructor pair descriptors are now mapped:
  slot `0x3f0` is arithmetic-averaged atom `pa_fock_cscale`, slot `0x458` is
  geometric-averaged atom `pa_fock_crad`, and slot `0x450` is the
  `1.8897261246204404` erf-argument scalar passed as `__NLITPACK_46`.
  The decompiled `onsite_ri_hadamard_add` AO block primitive is now implemented:
  for each shell-local AO block it applies
  `target_block += scalar_shell * source_block`, skipping shell scales below the
  recovered `epsilon(1.0)` threshold. Remaining BO work is mapping the
  `get_kfock` scalar source into that primitive, the periodic `get_gbocorr_3d`
  path, then unignoring the full water `get_kfock` cache parity fixture. The
  x64 `fcn.08016cf2` outlined worker now also has pinned scalar accumulator
  primitives for the same-index `xmm6/xmm5` updates at
  `0x1bc5638..0x1bc563e`, the off-diagonal main-accumulator update at
  `0x1bc5a4b`, and the tail primary/mirror stores at
  `0x1bc64f3..0x1bc6540`. The tail store now also has a reviewed local-slot
  role contract: primary output base `-0xa30`, primary weight `-0xa38`,
  diagonal secondary weight `-0xa60`, mirror weight `-0xa58`, and mirror output
  cursor `-0xa50`. The reviewed scalar tail now has a safe array-level writer
  that applies the primary-only diagonal branch or primary+mirror off-diagonal
  branch to explicit output slices while preserving the recovered scalar helper.
  The same-index and off-diagonal per-slot skeletons are also available as
  safe Rust helpers: they compose the recovered accumulator FMA sequence with
  the tail writer while keeping all source terms, weights, and indices explicit.
  The late source setup also has the reviewed x64 line 3220/3244
  `DSYMM -> DGEMM` reducer: `var_760 = symm(var_4a0) * iStack_920` followed by
  `iStack_980 = var_760 * var_4a0`, both with recovered `alpha=1, beta=0`.
  The adjacent line-3283 scalar scatter update is now a safe explicit-index
  helper using the recovered `old + 0.25 * iStack_5e0[k]` fused-add order.
  These are decompile-level source/output operations for SI Eqs. 150-156, not
  final chemistry labels. The x64 constructor
  descriptors feeding this path are now also materialized:
  `get_offdiagonal_exchange_scaling` builds a local-shell-by-atom matrix from
  `pg_fock_offdiag_l`, and `get_charge_exchange_fraction_scaling` builds the
  matching descriptor from `pg_fock_kq`; both preserve the x64 first-index
  local-shell, second-index atom layout and zero unused atom-shell slots.
- `GxtbModel`, `GxtbModelCache`, and `GxtbPreScfState` as the component/pre-SCF
  boundary for EEQBC, q-vSZP, repulsion, H0, ACP, and later SCF terms.
- `GxtbModel::atomic_increment_energy` consumes the recovered all-element
  `pa_increment` table for the zeroth-order frozen-core increment in main-text
  Eq. 13 / SI Eq. 15. The cached ARM64 water fixture gates this against the
  binary `core increment energy` line.
- Fast x64 Rizin caller slices for `new_gxtb_calculator`, `add_basis`,
  `add_hamiltonian`, `add_acp`, and `add_repulsion`. The new calculator order
  recovered from x64 objdump is charge model, basis, ACP, ncoord, increment,
  H0, repulsion, dispersion, Coulomb, exchange, spin polarization, iterator.
  The `add_basis` caller confirms that the binary builds normal q-vSZP CGTOs,
  then clones/adapts the descriptors for H0 by applying
  `ps_h0_qvszp_exp_scal` and `pa_h0_qvszp_k{0,2,3}_scal` before calling
  `new_qvszp_basis`.
- x64 object evidence for exchange: `src_tblite_xtb_gxtb.f90.o` exposes
  `ps_fock_shell_hubbard`, `ps_fock_avg_exp`, `pg_fock_offdiag_l`,
  `pg_fock_kq`, `pa_fock_cscale`, and `pa_fock_crad`. The accessor slices show
  `get_shell_hardness_exchange` returning
  `pa_hubbard_parameter[Z] * ps_fock_shell_hubbard[Z,l]` and
  `get_exchange_averaging_exponents` copying `ps_fock_avg_exp[Z,l]`.
  `src_tblite_exchange_fock.f90.o` contains `new_exchange_fock` and scalar
  `get_gmulliken_0d` code with `pow`, `exp`, and `erf` calls matching the SI
  Eq. 149 kernel family. The final three x64 `add_exchange` scalar constructor
  arguments are now normalized as `alpha = 0.15`, `omega = 0.2`, and
  `1 - alpha = 0.85`. The `new_exchange_fock` field trace now also maps
  `get_gmulliken_0d` screening slots `0x320` and `0x328` to SI Eq. 149
  `k_MFX,1 = 0.018511538388678535` and `k_MFX,2 = 1.0`, exposed as
  `GxtbMfxKernelParameters::gxtb_2025_defaults()`. The binary-observed
  atom-ordered `pa_fock_cscale` and `pa_fock_crad` arrays are now materialized through
  `GxtbMfxAtomParameters`, matching the `add_exchange` copy into
  `new_exchange_fock`; the BO correction consumes them as arithmetic
  `strength_AB` and geometric `width_AB` pair matrices, respectively. The
  paper-confirmed pair-exponent rule is
  `xi_lA,lB = max(xi_lA, xi_lB)`. The x64 `add_exchange` slice now also recovers
  the default `R0_AB` source: `mctc_data_vdwrad::get_vdw_rad_pair_num` times
  the `aatoau = 1.8897261246204404` literal times arithmetic
  `pa_rvdw_scale` averaging (`__NLITPACK_39 = 0`). Water's recovered default
  matrix is fixture-gated for O-O, O-H, and H-H pairs. An ARM64 `get_kfock`
  cache fixture now captures water call 2 density, overlap, and the AO Fock
  cache at `cache+0x368`; strict full-cache parity is intentionally an ignored
  test until OFX/onsite-RI terms are present. The x64
  `tblite_data_onecxints` object has now been extracted into
  `gxtb_onecxints_data`: 103 elements, 10 shell-pair channels, and the closed
  `lidx` channel map for s/p/d/f angular pairs. Production Rust uses that table
  to build the alpha-scaled OFX `Lambda` matrix, while d/f channel orientation
  remains a future parity probe before broad d/f fixture claims.
  `GxtbMfxOfxDenseFock` now composes the verified MFX and OFX branches as one
  dense-Fock contribution. The first BO branch kernel, finite-system
  `get_gbocorr_0d`, is implemented as an explicit-matrix damping helper from
  the x64 decompile; the table-backed wrapper now constructs `R0_AB`,
  `strength_AB`, `width_AB`, and the recovered erf scalar from the same
  constructor evidence. The x64 `onsite_ri_hadamard_add` block primitive is
  also implemented as a safe Rust same-shell AO accumulation helper with the
  recovered machine-epsilon skip threshold. Remaining exchange work is now
  mapping the `get_kfock` BO scalar vector into that primitive, periodic
  `get_gbocorr_3d`, and full MFX+OFX+BO `get_kfock` parity. The verified
  MFX/OFX paper terms are now attached to the prepared g-xTB SCC path as the
  default dense-Fock contribution when no explicit dense-Fock object is
  installed.

### Waiting Components

- Residual H0 shell-pair scalar/full matrix parity and gradients.
- Production CN provider for the D4S-rev SI Sec. 1.4 channel; q-vSZP finite CN
  now follows `ref/qvSZP::ncoord_basq`, and internal H0/TB/repulsion/MFX CN now
  follows the mctc `erf` channel with explicit translations. q-vSZP CN
  derivatives and any periodic extension still need explicit treatment.
- Direct calculator-level fixture for the final `HEHT + HACP` one-electron
  assembly remains useful, but isolated H0 addition, isolated ACP, and their
  component sum are now water-gated.
- Component binary fixtures for shell populations and later SCC/Fock terms.
  Isolated repulsion energy and charge potential are now fixture-gated for
  water.
- AES PBC/gradients, TB3 periodic tau/gradients, remaining onsite exchange
  correction and strict full `get_kfock` parity, self-consistent D4S-rev
  public wiring, gradients, and the public `CalculatorBuilder::gxtb`.

### Better Alignment Direction

The implementation should become more paper-aligned by making the existing
component boundary produce the state that the SI describes, rather than by
exposing a partial calculator. Concretely: `GxtbPreScfState` should own solved
EEQBC charges, all CN channels, normal q-vSZP effective charges, a separate
H0-adapted q-vSZP basis/integral path, and one-electron matrix caches.
`InteractionType`-style atom/shell potentials remain useful for SCC-like terms,
but the paper's range-separated Mulliken exchange requires a dense
density-matrix-dependent Fock contribution hook in the SCF loop.

### Recommended Sequence

1. Use the closed EEQBC/g-xTB pre-SCF state as the stable charge boundary and
   keep the strict H0-addition plus ACP and repulsion gates pinned. q-vSZP
   equations and basis tables come from `ref/qvSZP`; closed probes should now
   target shell populations and TB/Fock fixtures rather than another q-vSZP,
   EEQBC, or repulsion rewrite.
2. Extend the pre-SCF decompile target set in the exact recovered calculator
   order: `add_charge_model`, `add_coulomb`, `add_exchange`, `add_dispersion`,
   `add_iterator`, and the helper accessors they call. The new slices should
   stay under `tmp/decomp/`; only reviewed semantic reductions should enter
   production Rust.
3. Finish any remaining H0 scalar parity after the source block is correct:
   post-adaptation shell energies, polynomial factors, same-center/offsite
   branch rules, and generic writeback. Do not spend more time on
   `get_diat_scale`, `get_hscale`, `get_rad`, CN-shift, `shpoly2`, or
   `shpoly4` unless new evidence contradicts the current runtime probes.
4. Use the new all-source-CN pre-SCF helper as the default finite/explicit-image
   boundary: EEQBC remains cache-backed, q-vSZP comes from `ref/qvSZP`,
   internal H0/TB/repulsion/MFX comes from the recovered g-xTB `erf` channel, and
   D4S-rev comes from the DFT-revD4 D4 `erf` CN kernel. The older explicit-CN
   helpers remain useful for binary fixture reducers.
5. Close repulsion/CN audit and parity gaps, especially the SI Eq. 53 quadratic
   charge term, the SI Eq. 47 CN sign tension, and isolated energy/potential
   fixtures.
6. Implement first- and second-order shell TB before higher-order terms because
   they establish shell populations and shell-potential plumbing.
7. Continue dense exchange: the SI Eq. 149 AO gamma builder is now wired into
   `GxtbMfxDenseFock` and `GxtbModel`, with x64-proven `alpha`/`omega`,
   `k_MFX,1`/`k_MFX,2`, pair-exponent semantics, and default `R0_AB` source.
   OFX now also has recovered x64 one-center `Lambda` data, rendered SI Eq. 159
   Fock assembly, dense-Fock/model pre-SCF construction, and a combined
   `GxtbMfxOfxDenseFock` SCF hook for the verified paper terms. The first
   decompiled onsite-RI/BO sub-kernel, finite-system `get_gbocorr_0d`, is now
   implemented as a tested table-backed damping-matrix helper, including
   constructor pair matrices and the recovered erf scalar. The
   `onsite_ri_hadamard_add` same-shell AO block primitive is also in Rust, and
   the constructor atom-shell descriptors from `pg_fock_offdiag_l` and
   `pg_fock_kq` now match the x64 local-shell-by-atom layout. The next exchange
   step is mapping the recovered onsite-RI/onsite-FX tensors and the remaining
   BO scalar/source fields through the `get_kfock` Rust primitives, including
   the pinned `fcn.08016cf2` accumulator/store helpers, then
   fixture-gating the finite branch, unignoring the water
   `get_kfock` cache parity fixture, and continuing anisotropic
   electrostatics, spin, third/fourth-order TB, and D4S-rev.
   `scripts/extract_gxtb_get_kfock_slices.py` now generates
   `tmp/decomp/revng/prescf/rizin_exchange/reports/get_kfock_call_slices.*`
   from the x64 Rizin C, reducing the raw helper-heavy decompile into the three
   hadamard clusters, `onsite_fx_symv` call sites, and the `get_gons`
   worker/output-descriptor mapping that should drive the next safe Rust
   wiring. The `get_gons` reducer now also records the four descriptor zeroing
   passes, the worker's local pointer bindings, the recovered `+/-0.5` scalar
   literals, and compact arithmetic fragments around the guarded source loads
   and scalar multiplies (`var_100h * auVar43`, `var_f8h * auVar49`, plus the
   adjacent truncated multiply sites). These fragments are evidence for the next
   Rust port, not a complete `get_gons` formula yet.
8. Add self-consistent D4S-rev and gradients after charge/Fock plumbing is
   stable.
10. Expose `CalculatorBuilder::gxtb` only after H0, ACP, and first/second-order
   TB have non-ignored molecule-level parity gates.

## Current Slice: g-xTB Pre-SCF, Repulsion, EEQBC PBC, H0 Shape, and ACP

- [x] Download paper and SI to `papers/`.
- [x] Copy q-vSZP and EEQBC paper/SI assets from `~/Downloads` into `papers/`:
  `qvszp-paper.pdf`, `qvszp-supporting-information.{pdf,zip}`,
  `eeqbc-paper.pdf`, and `eeqbc-supporting-information.pdf`.
- [x] Parse q-vSZP and EEQBC paper/SI PDFs with `lit --no-ocr` into adjacent
  `papers/*.txt` files for local theory/source comparison.
- [x] Parse g-xTB paper/SI PDFs with `lit` into
  `papers/gxtb-paper.txt` and `papers/gxtb-supporting-information.txt`.
- [x] Save a corrected manual SI parse into
  `papers/gxtb-supporting-information.manual-parse.md`; the corrected equations
  are read from rendered page images, not OCR.
- [x] Re-render the saved g-xTB, q-vSZP, and EEQBC PDFs with Poppler and
  manually recheck the equations currently implemented in Rust under
  `tmp/pdfs/equation_visual_recheck_2026_06_11/`.
- [x] Install and verify `rz-ghidra`.
- [x] Install and verify `revng` through persistent Docker/Colima.
- [x] Increase the Docker decompile workspace to all 16 host logical CPUs /
  128 GB and verify the container cgroup memory cap.
- [x] Install and verify `c2rust` in the shared Docker workspace.
- [x] Separate ARM64 binary artifacts into `gxtb_arm64_parity_test` for fixture
  generation and parity checks.
- [x] Keep x64 binary/object artifacts as the primary rev.ng/Ghidra
  implementation-recovery source.
- [x] Test full-module rev.ng `emit-c-as-single-file` on x64
  `libtblite_repulsion_gxtb.so` with the earlier 8 CPU / 128 GB cap; it
  OOM-killed at `124.6GiB / 125.5GiB` before producing C.
- [x] Add a Python/regex per-function x64 rev.ng extraction runner and manifest
  under `tmp/decomp/revng/repulsion/per_function/`.
- [x] Establish that one-target `emit-c` is the viable rev.ng granularity under
  the 128 GB cap; 18-target and 4-target batches OOM-kill.
- [x] Generate plain C for `get_scaled_alpha_.V`
  (`0x40a2a0:Code_x86_64`) and `get_scaled_zeff_.V`
  (`0x40dfc0:Code_x86_64`).
- [x] Generate rev.ng model/primitive headers for c2rust inputs.
- [x] Build a clang-parseable c2rust input for the generated
  `get_scaled_alpha_.V` C body.
- [x] Add host-side `scripts/preprocess_revng_gxtb_slice.py` for rev.ng/rizin C
  helper-call normalization into compact JSON/Markdown slice reports.
- [x] Emit x64 slice reports under
  `tmp/decomp/revng/repulsion/per_function/slices/` for `get_scaled_alpha_.V`
  and `get_scaled_zeff_.V`.
- [x] Validate the reports against the existing Rust formulas:
  `coordination_dependent_alpha`, `reduced_pair_alpha`, and
  `scaled_effective_charges`.
- [ ] Reduce/slice the generated `get_scaled_alpha_.V` c2rust input so c2rust
  emits Rust without holding ~70 GB indefinitely.
- [x] Generate checked water fixtures from the `xtb-gxtb` binary.
- [x] Cache stdout, charges, WBO, restart, topology, and Molden export artifacts.
- [x] Add a Rust fixture/schema test for g-xTB binary parity data.
- [x] Probe export modes: `--json`, `--pop`, and `--wbo` terminate normally;
  `--molden 0.0` terminates normally and writes `molden.input`; bare
  `--molden` segfaults.
- [x] Decompile and port `get_scaled_zeff`.
- [x] Test `scaled_effective_charges`.
- [x] Decompile `get_repulsion_matrix._omp_fn.0`.
- [x] Generate readable C/Rust reference for scalar repulsion pair kernel.
- [x] Port exact scalar g-xTB repulsion pair kernel.
- [x] Test scalar kernel against decompiled matrix formula.
- [x] Generate readable C/Rust reference for the non-gradient repulsion matrix.
- [x] Port CN-dependent atomic repulsion alpha and reduced pair alpha from
  decompiled `update`/`get_repulsion_matrix`.
- [x] Port non-gradient g-xTB repulsion matrix/cache update.
- [x] Test matrix build against scalar kernel and symmetry requirements.
- [x] Decompile and port non-gradient `get_energy` semantics:
  `0.5 * matrix * scaled_zeff`, then atomwise accumulation.
- [x] Decompile and port non-gradient `get_potential` charge derivative:
  subtract `rep_zeff(Z) * rep_q(Z) * (matrix * scaled_zeff)`.
- [x] Wire a safe `xtb::gxtb` model layer that accepts explicit geometry,
  translations, g-xTB CN, and an explicit charge-state vector, then routes
  through the decompiled repulsion port without using GFN2 substitutions.
- [x] Add `multicharge::eeqbc2025` as the next production boundary, with
  decompile-named `xvec`, `amat`, and `cmat` work buffers plus geometry/CN input
  validation.
- [x] Wire `Eeqbc2025Model` and `Eeqbc2025Cache` into `GxtbModel` and
  `GxtbModelCache`, so later repulsion/H0/D4/TB slices share the same runtime
  charge-state location.
- [x] Extract `pa_rvdw_scale` and the mctc vdW pair table from the ARM64 parity
  binary, then use them to build real default g-xTB repulsion pair tables.
- [x] Add `GxtbModel::from_gxtb_tables` for structure-level real repulsion model
  construction.
- [x] Wire the recovered g-xTB atomic increment table into `GxtbModel` and gate
  water against the ARM64 binary `core increment energy` fixture.
- [x] Add isolated ARM64 binary parity for water `get_energy`, including the
  binary repulsion matrix, `scaled_zeff`, matvec, atomic alpha, and atomwise
  energy cache values.
- [ ] Wire the checked g-xTB water fixture into the first runnable Rust g-xTB
  singlepoint parity test.
- [x] Feed the state-owned internal g-xTB CN provider into repulsion from
  `GxtbPreScfState`.
- [ ] Decompile and port gradient path.
- [x] Replace the first synthetic g-xTB repulsion pair-table path with extracted
  binary parameter tables for H-Lr.
- [x] Add host-side pre-SCF decompile pipeline for x64 g-xTB archive members:
  extract relocatable objects, link rev.ng-compatible shared images, build a
  base-adjusted target manifest, run per-function rev.ng C extraction, preprocess
  slices, and emit generated Rust review artifacts under `tmp/decomp/rust`.
- [x] Add Rizin as the fast pre-SCF extraction path in
  `scripts/gxtb_prescf_pipeline.py rizin-decompile`; rev.ng remains available
  for targets where its C backend succeeds, but Rizin is now the first tool for
  per-function C recovery.
- [x] Add x64 Rizin extraction targets for g-xTB caller functions:
  `new_gxtb_calculator`, `add_basis`, `add_hamiltonian`, `add_acp`, and
  `add_repulsion`.
- [x] Fix generated Rizin artifact labels so compiler variants `.a`, `.A`, and
  `.V` do not overwrite each other (`_a`, `_cap_a`, `_cap_v`).
- [x] Document the rev.ng `get_xvec` C backend failure mode by keeping the
  Rizin route as the usable extraction path for EEQBC pre-SCF functions.
- [x] Decompile x64 pre-SCF q-vSZP `get_qeff`
  (`qvszp_get_qeff`, `0x412f10:Code_x86_64`) from
  `src_tblite_basis_q-vszp.f90.so`.
- [x] Generate q-vSZP `get_qeff` slice reports:
  `tmp/decomp/revng/prescf/slices/qvszp_get_qeff.slice.{md,json}`.
- [x] Add generated Rust review artifact:
  `tmp/decomp/rust/gxtb_prescf/qvszp_get_qeff.rs`.
- [x] Implement the g-xTB/q-vSZP effective-charge descriptor as safe Rust in
  `xtb::qvszp`; the parsed SI and `ref/qvSZP` keep the CN-charge theory anchor,
  while the production helper follows the recovered binary `get_qeff` form
  `k0*(q - k1*q^2) + k2*(sqrt(CN + 1e-12)-1e-6) + k3*CN*q`.
- [x] Implement standalone q-vSZP coefficient scaling from
  `ref/qvSZP/src/write_output.f90` separately from the g-xTB descriptor:
  `q - k2*q^2 + k1*sqrt(CN) + k3*CN*q`.
- [x] Add parity test that parses real `ref/qvSZP/q-vSZP_basis/basisq_gxtb`
  scaling parameters and compares Rust standalone q-vSZP scaling against a
  compiled Fortran harness evaluating the reference expression.
- [x] Parse the real `basisq_gxtb` q-vSZP table into safe Rust structs:
  element scaling parameters, shells, exponents, base coefficients, and
  charge-coefficient increments.
- [x] Add source-backed q-vSZP shell adaptation from `ref/qvSZP`:
  standalone coefficients use `base + scale*qcoeff`, where
  `scale = q - k2*q^2 + k1*sqrt(CN) + k3*CN*q`.
- [x] Decompile q-vSZP `get_coeffs`, `get_normalization`,
  `get_qvszp_parameters`, and `basis_update` with Rizin for public, `.a`,
  `.A`, and `.V` variants.
- [x] Recover and port the binary `get_coeffs` semantic formula:
  `coeff[i] = normalization * (base_coeff[i] + qeff * qcoeff[i])`.
- [x] Add q-vSZP shell normalization using the same contracted-Gaussian
  overlap expression as the existing `Cgto::normalize`, and test normalized
  q-vSZP shells against that infrastructure.
- [x] Lower normalized g-xTB q-vSZP shells into the existing `BasisSet` via
  atom-specific CGTO basis types, preserving per-atom qeff-dependent
  coefficients and existing shell/AO indexing.
- [x] Teach the decompile preprocessor/generator to emit a Rust review artifact
  for `qvszp_normalized_contraction_coefficients`.
- [x] Decompile EEQBC `get_xvec`, `get_amat_0d`, and `get_cmat_0d` with Rizin
  for public, `.a`, `.A`, and `.V` variants. Current recovered `get_xvec`
  semantics: zero output, fill work vectors through OpenMP helpers, insert the
  charge constraint/RHS value, apply `mchrg_dgemv`, then apply direction
  translation corrections when periodic/image flags are present.
- [x] Add a safe EEQBC2025 matrix/vector assembly layer for the paper-backed
  finite-system path: Maxwell capacitance `C`, screened `A`, and constrained
  RHS `xvec = [C * (chi + psi), qtot]`.
- [x] Recheck EEQBC paper/SI equations from rendered page images. The
  implementation follows `ref/multicharge`: `Cpair = 0.5 * sqrt(xi_i * xi_j) *
  (1 + erf(...))`, as confirmed by the rendered EEQBC SI derivative Eq. 30 and
  `ref/multicharge::get_cpair`.
- [x] Generate the real EEQBC2025 H-Lr parameter table from
  `ref/multicharge/src/multicharge/param/eeqbc2025.f90` into safe Rust and add
  a generated mctc pair-vdW table from `ref/mctc-lib/src/mctc/data/vdwrad.f90`
  for exact bond-capacitor `rvdw(i,j)` access.
- [x] Replace the synthetic EEQBC boundary with the finite multicharge path:
  mctc erf CN, EN-weighted `qloc`, effective radius
  `rad * (1 - kcnrad * CN / avg_cn^norm_exp)`, full `(N + 1)` `cmat`/`amat`,
  `xvec = cmat * xtmp`, and constrained charge solve through the existing
  pure-Rust linear-solver wrapper.
- [x] Add open-source reference parity for EEQBC charges using the explicit
  actinide fixture from
  `ref/multicharge/test/unit/test_model.f90::test_eeqbc_q_actinides`.
- [x] Extract the closed g-xTB EEQBC2025 table directly from the ARM64 binary
  helper functions with `scripts/extract_gxtb_eeqbc_params.py`, add the
  generated `gxtb_2025` parameter set, and gate water parity against binary CN,
  `qloc`, `cmat`, `xvec`, `amat`, and `get_eeqbc_charges` fixtures.
- [x] Teach `GxtbModel` to own default EEQBC2025 parameters, solve the pre-SCF
  EEQBC state into `GxtbModelCache`, and feed the cached charges/CNs into the
  existing g-xTB repulsion wrapper.
- [x] Add q-vSZP `gxtb_basis_set_from_state`, composing the source-backed
  CN-charge qeff with normalized q-vSZP lowering so solved EEQBC charges can
  drive the adaptive basis path.
- [x] Generate real g-xTB q-vSZP effective-charge parameter tables from the open
  q-vSZP basis source `ref/qvSZP/q-vSZP_basis/basisq_gxtb`, not from decompiler
  output. The file header supplies `sqrt(CN)`, `q^2`, and `CN*q` parameters,
  which are mapped to g-xTB `k2`, `k1`, and `k3`; `k0` defaults to unity.
- [x] Implement the finite q-vSZP CN provider from
  `ref/qvSZP/src/chargscfcts.f90::ncoord_basq`, including the q-vSZP-local
  Pyykko radius table (`H = 0.29 A`, not the generic mctc full-table
  `0.32 A`) and `kn = -3.75`. The water parity test compiles a small Fortran
  harness with the same `ncoord_basq` loop and matches Rust to roundoff.
- [x] Add `GxtbModel::pre_scf_state` as the production convenience path using
  the real q-vSZP parameter table, while keeping `pre_scf_state_from_input` for
  explicit parity reducers and binary-state probes.
- [x] Add `GxtbModel::pre_scf_state_from_solved_eeqbc`, which consumes the
  solved EEQBC cache, uses cached EEQBC charges as both the q-vSZP `q_A` and
  `q_A^EEQBC` inputs required by SI Sec. 1.2, and still requires q-vSZP,
  internal, and D4S-rev CN channels explicitly so missing CN producers are not
  hidden by EEQBC reuse.
- [x] Add `GxtbModel::pre_scf_state_from_solved_eeqbc_with_source_qvszp_cn`,
  which computes the finite q-vSZP CN channel from the structure through the
  source-backed `ref/qvSZP::ncoord_basq` Rust port while keeping internal and
  D4S-rev CN channels explicit.
- [x] Add `gxtb_internal_coordination_numbers` for the internal
  H0/TB/repulsion/Mulliken-Fock CN channel from SI Sec. 1.4 Eq. 47:
  `0.5 * (1 + erf(-2.068 * (R - Rcov_AB) / Rcov_AB))`, `25 bohr` cutoff, no
  maximum-CN cut, and the extracted g-xTB `CN_RCOV` radii. The `2.068`
  constant is pinned by the arm64 water `mctc_ncoord` fixture. Tests cover
  finite water and explicit periodic self-image translations.
- [x] Add
  `GxtbModel::pre_scf_state_from_solved_eeqbc_with_source_qvszp_and_internal_cn`,
  which computes both q-vSZP and internal CN channels from source-backed Rust
  producers, feeds solved EEQBC charges into the q-vSZP descriptor, and remains
  available for reducers that need to inject D4S-rev CN from a binary fixture.
- [x] Add `gxtb_d4s_rev_coordination_numbers` for the DFT-revD4/D4S-rev CN
  channel from SI Sec. 1.17: D4 `erf` CN with Head-Gordon electronegativity
  weighting, `30 bohr` cutoff recovered from the x64 D4S-rev dispersion
  constructor, scaled Pyykko covalent radii, and `Z=1..103` support matching the
  extracted D4S-rev model/reference tables. Tests cover finite water and
  explicit periodic self-image translations.
- [x] Add
  `GxtbModel::pre_scf_state_from_solved_eeqbc_with_source_coordination_numbers`,
  which computes q-vSZP, internal H0/TB/repulsion/MFX, and D4S-rev CN channels
  from their dedicated producers after EEQBC charges are solved. The explicit
  D4S-rev helper remains available for fixture reduction and binary-state
  probes.
- [x] Add H0-adapted q-vSZP lowering from SI Sec. 1.2: scale
  `k_q-vSZP,0`, `k_q-vSZP,2`, and `k_q-vSZP,3` with the extracted
  `pa_h0_qvszp_*_scal` tables, leave `k_q-vSZP,1` unchanged, scale shell
  exponents with `ps_h0_qvszp_exp_scal`, drop light-element polarization shells
  via the extracted binary `NSHELL` prefix, and lower a separate H0 q-vSZP
  `BasisSet`.
- [x] Extend `GxtbPreScfState` with a separate H0 q-vSZP effective-charge array
  and add `GxtbModel::h0_qvszp_basis_set_from_pre_scf_state`, so normal q-vSZP
  and H0 q-vSZP basis states are no longer conflated at the model boundary.
- [x] Add periodic EEQBC2025 charge solving:
  mctc-style lattice-point enumeration, Wigner-Seitz image handling, periodic
  `cmat`/`amat`/`xvec`, constrained solve, and a cached 3D periodic water
  parity fixture generated by `ref/multicharge --model eeqbc2025 --json`.
- [x] Add g-xTB H0 structural shape to the existing Hamiltonian infrastructure:
  `CoreMethod::Gxtb`, explicit caller-supplied H0 parameter tables, and an
  angular-shell-value test. No synthetic default H0 parameters are installed.
- [x] Add table-driven atomic correction potential (ACP) operator support from
  g-xTB paper Sec. 2.4 / SI Sec. 1.8:
  Eq. 80 coefficient CN scaling, Eq. 79 auxiliary projector construction,
  Eq. 78c `H_ACP = S_ACP S_ACP^T`, and Eq. 75c energy contraction. The
  production x64 path stores signed `ps_acp_level` values separately from the
  auxiliary CGTO coefficient argument; Rust now mirrors this as
  `H_ACP = S_ACP diag(c_ACP) S_ACP^T` using primitive-normalized unit
  projectors, preserving negative levels instead of squaring them away.
- [x] Add the SI Eq. 80 ACP CN-response primitive for later gradients:
  `acp_scaled_projector_coefficient_cn_derivative`,
  `AcpModel::auxiliary_weight_cn_derivatives`, and
  `acp_energy_cn_derivative_from_weighted_overlap` compute
  `dE_ACP/dCN_A` from Eq. 75c and Eq. 80 without wiring a Cartesian gradient.
  The remaining gradient work is the coordinate derivative of `S_ACP` and the
  selected CN provider, not the ACP coefficient chain rule.
- [x] Add host-side extraction of real x86_64 `tblite_xtb_gxtb` ACP/H0-adjacent
  tables into `xtb::gxtb_xtb_param_data`, with exact H/O/Fe ACP sentinels and
  H0 table sentinels under `tests/gxtb_acp.rs`.
- [x] Wire `AcpParameters::from_gxtb_tables` to the extracted production ACP
  tables. The x64 `add_acp -> new_acp -> get_acp` slice copies `ps_acp_level`
  directly and exposes no CN-average/global-scale argument on that path, so the
  binary-parity constructor preserves stored levels exactly. Focused tests now
  cover the signed weighted-overlap form and the primitive-normalized auxiliary
  projector convention.
- [x] Add safe Rust g-xTB H0 scalar accessors for extracted shell self-energy,
  CN shift, reference occupation, q-vSZP exponent scale, decompiled
  `get_shpoly2 = 2 * pa_h0_shpoly2[Z] * pg_h0_shpoly2[l]`, and harmonic
  `get_diat_scale`.
- [x] Recover `new_gxtb_h0spec`/`get_hscale` from the x64 scalar object after
  confirming `ref/qvSZP`, `ref/tblite`, and `ref/ptb` do not contain the
  g-xTB H0 spec source. The ported H0 angular scale uses arithmetic means of
  `pg_h0_kshell` with the decompiled 1.5 multiplier on d/f cross terms.
- [x] Add `CoreHamiltonian::new_gxtb` with real g-xTB defaults, using
  atom-specific q-vSZP basis types rather than unique element types so repeated
  elements with different q-vSZP contractions keep consistent shell metadata.
- [x] Add an arm64 g-xTB molecule-level H0 fixture for water by breaking on
  `___tblite_xtb_h0_MOD_get_hamiltonian`, stepping out, and caching the exported
  Molden q-vSZP basis plus binary overlap/H0 matrices in
  `tests/fixtures/gxtb/water/h0_matrix.json`.
- [x] Add an active Rust fixture test that verifies the binary-exported Molden
  basis reproduces overlap and diagonal H0 self-energies exactly.
- [x] Add an H0 matrix/addition parity gate against the binary fixture. The
  initial committed failure diagnosed that g-xTB H0 uses diatomic-frame scaled
  overlaps, while the Rust path only had ordinary overlap plus angular `hscale`.
  After source-backed H0 q-vSZP and diatomic-frame overlap work, the restored
  H0-only gate misses by `1.3466439856370646e-3` at O(s)-O(p). LLDB writeback
  shows that value was already present in the binary target matrix before H0
  writeback, so the cached matrix is not a pure H0-addition fixture. The fixture
  now stores `preexisting_base_hamiltonian`, reconstructed from the writeback
  `target_old_value` entries plus the same-center O(s)-O(p) base value. The
  active production-pre-SCF gate subtracts that base and matches the binary H0
  addition at `3.0e-12 Eh`.
- [x] Introduce typed `GxtbPreScfState` / `GxtbCoordinationNumbers` routing so
  EEQBC, q-vSZP, internal H0/repulsion/TB/MFX, and D4S-rev CN channels are
  distinct at the model boundary. The state owns q-vSZP effective charges and
  feeds q-vSZP `BasisSet` lowering plus repulsion through named channels.
- [x] Add the first safe CEH-style diatomic-frame scaled-overlap path to g-xTB
  H0 assembly using extracted `ksig/kpi/kdel`, plus focused tests for SI
  Sec. 1.3 `S^sc` usage and the g-xTB linear shell-polynomial argument from SI
  Eq. 67. This reduces the ignored water H0 fixture from the ordinary-overlap
  max diff `2.2493015447467063e-1 Eh` to `3.1503904833617813e-2 Eh`.
- [x] Add the closed x64 generic H0 object (`src_tblite_xtb_h0.f90.o`) to the
  host-side pre-SCF decompile manifest and tests. The Rizin route now emits
  `h0-generic` slices for `new_hamiltonian`, `get_hamiltonian`, and compiler
  variants without colliding labels.
- [x] Start reducing the generic H0 `get_hamiltonian` body. The useful outlined
  worker calls `overlap_cgto`, applies `diat_trafo`, and carries three
  distance/radius factors through H0 assembly: `sqrt(R/(rad_i + rad_j))`,
  `R/(rad_i + rad_j)`, and `R * R/(rad_i + rad_j)`. This makes the current
  single-argument Rust shell-polynomial helper an incomplete binary model.
- [x] Recover and port the closed x64 H0 `get_rad` and `get_shpoly4` accessors.
  `get_rad` uses Pyykko/mctc covalent radii scaled by the compiled
  angstrom-to-bohr constants with explicit H/F/Ne overrides, and `get_shpoly4`
  derives a non-zero H0 object slot from the same atom/global tables as
  `get_shpoly2` with the compiled `0.0804696812` scale. Focused Rust tests now
  pin both accessors.
- [x] Recover the x64 generic H0 object slot layout well enough to explain the
  current remaining H0 mismatch. The closed `new_hamiltonian` object stores
  `hscale` at offset `0x1e0`, the first shell-polynomial slot at `0x270`,
  `shpoly2` at `0x2d0`, `shpoly4` at `0x330`, and `rad` at `0x390`.
  The g-xTB spec vtable maps those calls to `get_hscale`, base
  `tblite_xtb_spec_mp_get_shpoly_`, `get_shpoly2`, `get_shpoly4`, and
  `get_rad`, respectively. The generic H0 worker combines the three polynomial
  slots as
  `1 + shpoly*sqrt(R/rad_sum) + shpoly2*(R/rad_sum) + shpoly4*(R*R/rad_sum)`.
  This explained the previous Rust mismatch: `get_shpoly2` had been stored in
  the legacy one-slot `shpoly` field and there was no production field for the
  compiled non-zero `get_shpoly4` slot.
- [x] Extract the closed `src_tblite_xtb_spec.f90.o` object into the pre-SCF
  decompile pipeline and slice `tblite_xtb_spec_mp_get_shpoly_`. The x64
  public wrapper dispatches to CPU variants, and the scalar variant only
  zero-fills the output array. This proves the g-xTB base polynomial slot is
  zero; the active slots are `get_shpoly2` and `get_shpoly4`.
- [x] Refactor the Rust H0 object to match the recovered three-slot layout:
  `shpoly` is the legacy square-root slot, `shpoly2` is the linear
  `R/rad_sum` slot, and `shpoly4` is the closed quadratic-distance
  `R*R/rad_sum` slot. `CoreHamiltonian::new_gxtb` now fills zero /
  `get_shpoly2` / `get_shpoly4`, while GFN constructors leave the new slots at
  zero. Focused tests cover default g-xTB q-vSZP shell mapping and both
  `shpoly2` and `shpoly4` H0 assembly.
- [x] Add an ignored molecule-level H0 scalar diagnostic,
  `diagnose_gxtb_water_h0_matrix_ratios`, for the cached binary water fixture.
  It prints shell-pair scalar factors and AO-level `H/S` ratios. The current
  Rust path exactly reproduces its own scalar formula
  `0.5 * (eps_i + eps_j) * hscale * pi_i * pi_j * ksig` for the non-zero water
  channels, so the remaining water H0 mismatch is not an AO orientation or
  diatomic-transform sign issue.
- [x] Add host-side LLDB automation for the ARM64 H0 entry/return dump:
  `scripts/gxtb_h0_lldb_dump.py` stops at
  `___tblite_xtb_h0_MOD_get_hamiltonian`, preserves the real register/stack
  descriptor pointers, steps out, parses tagged `memory read` output, and
  writes raw descriptor headers plus classified matrices under
  `tmp/gxtb_h0_dump/lldb/`. For water, the automated mapping is
  `stack0 -> overlap` and `stack3 -> hamiltonian`; the generated dump matches
  the checked fixture with max absolute differences `0.0` for overlap and
  `2.1684043449710089e-19 Eh` for H0.
- [x] Extend the LLDB dump helper with host-side Molden shell-map parsing and
  AO-level binary `H/S` ratio grouping. The water dump now records shell-pair
  buckets directly from the binary fixture: O(s)-H(s)
  `-0.7256066131532`, O(p)-H(s) mean `-0.6640989462670`, and H-H
  `-0.6535630071939`. This makes the binary side of the scalar mismatch
  reproducible without manually reading test output.
- [x] Extend `scripts/gxtb_h0_lldb_dump.py` with subroutine-output probes for
  ARM64 runtime scalar accessors. The new `--probe diat-scale` mode stops at
  `___tblite_xtb_gxtb_MOD_get_diat_scale`, preserves output descriptors
  `x3/x4/x5`, and dumps sigma/pi/delta matrices; the water dump gives sigma
  `[O-O, O-H, H-O, H-H] = [2.1954655683, 2.5699512641058604,
  2.5699512641058604, 3.098463414]`, pi `[O-O, O-H, H-O, H-H] =
  [2.4402338063, 0, 0, 0]`, and delta all `3.5`, matching the Rust
  `gxtb_h0_diatomic_scale` path.
- [x] Add the companion `--probe hscale` runtime dump. The water hscale output
  contains the same angular values used by the Rust diagnostic:
  `s/s = 0.7129720394`, `s/p = p/s = 0.75555523815`, and
  `p/p = 0.7981384369`. This rules out the extracted diatomic-scale and
  angular-hscale tables as the current water H0 scalar root cause.
- [x] Add the first runtime H0 object-slot probe. On ARM64,
  `___tblite_xtb_h0_MOD_get_hamiltonian` receives the live H0 object in `x5`;
  `--probe h0-object` now defaults to the confirmed ARM64 descriptor views and
  dumps self-energy at `x5+0x000`, hscale at `x5+0x1b8`, and radii at
  `x5+0x348`. The captured water values match the existing Rust/self-energy,
  `get_hscale`, and `get_rad` paths.
- [x] Add an ARM64 runtime H0 object descriptor scanner,
  `scripts/gxtb_h0_lldb_dump.py --probe h0-object-scan`, and run it on the
  water fixture. The scan finds 16 descriptor views. The compact stream at
  `x5+0x058` starts with CN shifts, `shpoly2`, `shpoly4`, sigma scale, pi
  scale, and later delta/auxiliary blocks; shifted views at `x5+0x298`,
  `x5+0x2f0`, `x5+0x498`, `x5+0x4f0`, and `x5+0x548` expose `shpoly2`,
  `shpoly4`, sigma, pi, and delta directly. All labeled water values match the
  extracted Rust H0 table paths, so the remaining full-matrix mismatch is not a
  stale object-table problem.
- [x] Add an ARM64 `diat_trafo` runtime probe,
  `scripts/gxtb_h0_lldb_dump.py --probe h0-diat-trafo`, and run it with
  `OMP_NUM_THREADS=1` on water. The probe captures 9 transform calls from the
  H0/gradient run; the first H0 O-H block has `maxl=(1,1)`, sigma
  `2.5699512641058604`, pre values `[0.509584906987, 0, 0.235888760679,
  0.354851007823]`, and post values `[1.309608375880, 0, 0.606222618696,
  0.911949796123]` in the first Fortran column. A Rust unit test now applies
  `ceh::diat_trafo` to that captured block and matches the binary post values,
  ruling out the transformation kernel itself. The active H0 mismatch is now
  upstream in the block values/indexing fed to `diat_trafo`, or in scalar
  branch state before final writeback.
- [x] Add an ARM64 `multipole_cgto` runtime probe,
  `scripts/gxtb_h0_lldb_dump.py --probe h0-multipole-cgto`, to capture H0
  ordinary integral buffers before they are assembled into the diatomic
  transform block. The corrected ARM64 ABI for this symbol passes `r2`, `vec`,
  and `intcut` by pointer in `x4`, `x5`, and `x6`, and the overlap output as a
  raw buffer pointer in `x7`; stack candidate dumps preserve likely `dpint` and
  `qpint` buffers. The water fixture captures 11 calls. For the first O-H
  direction, raw overlap calls expose s/s `0.504655832545` and p/s
  `[0.264149242789, 0.397363675783]`, while the later `diat_trafo` input block
  carries `[0.509584906987, 0, 0.235888760679, 0.354851007823]` in its first
  column. This proves the remaining H0 task is not the integral kernel alone:
  the closed H0 code assembles/reindexes/reuses shell-pair buffers before
  `diat_trafo`, before the final writeback loop captured below.
- [x] Add an ARM64 `overlap_cgto` runtime probe,
  `scripts/gxtb_h0_lldb_dump.py --probe h0-overlap-cgto`, to capture the
  immediate source-block path feeding the first H0 `diat_trafo` calls. The
  corrected ARM64 ABI is the same raw-buffer convention as the multipole probe:
  `r2`, `vec`, and `intcut` are pointer arguments in `x4`, `x5`, and `x6`, and
  the overlap result is a raw output buffer pointer in `x7`. The first O-H
  source path returns to `0x1001a4238`; call 1 writes s/s
  `0.509584906987` and p/s `[0.264149242789, 0.397363675783]`, while call 2
  leaves the final p/s values `[0.235888760679, 0.354851007823]` in the reused
  buffer. That final in-place column exactly matches the first `diat_trafo`
  input `[0.509584906987, 0, 0.235888760679, 0.354851007823]`. The H-H call
  writes s/s `0.22394101782707865`, which becomes the writeback source
  `0.6938730506311249` after `ksig(H,H) = 3.098463414`.
- [x] Add an ARM64 H0 writeback probe,
  `scripts/gxtb_h0_lldb_dump.py --probe h0-writeback`, to capture the final
  scaled matrix additions at the local CAS loops `0x1001a4050` and
  `0x1001a4088`. The water fixture records the real post-transform source block
  values, scale factor `d29`, old target value, and symmetric AO target. For
  AO `(3,4)`, the binary writes old `-0.00023644619157564225` plus addition
  `-0.2888557523752931 * 0.9119497961231474 = -0.2634219444876469`, giving
  final `-0.26365839067922253`; for H-H AO `(5,4)`, it writes old
  `-0.00033134601818022864` plus addition
  `-0.1828494157223911 * 0.6938730506311249 = -0.1268742818934143`, giving
  final `-0.1272056279115945`. The enriched run
  `tmp/gxtb_h0_dump/lldb/water_h0_writeback_rich.json` also captures source
  windows and register snapshots around the writeback. That narrowed the final
  strict scalar miss to the ordinary-element H0 radius conversion; Rust now uses
  the binary-compatible covalent-radius scale and the water H0-addition gate is
  strict at `3.0e-12 Eh`.
- [x] Add an ignored H0-adapted q-vSZP source-block reducer,
  `xtb::h0::tests::diagnose_gxtb_h0_qvszp_source_blocks_against_binary`.
  The reducer scans atomwise H0 effective charges for the water fixture against
  the captured binary post-transform source values. Before descriptor
  normalization, the best two-parameter fit was `qeff_O = 3.01`,
  `qeff_H = 0.7175`, max source-block error `8.849581974933e-2`. After applying
  binary-style descriptor self-normalization in production H0 q-vSZP lowering
  and seeding the reducer with the probed callback qeffs, the same reducer
  matches O-H and H-H source values with max error `3.330669073875e-16`.
- [x] Add a non-ignored H0 q-vSZP descriptor-state source fixture,
  `xtb::h0::tests::gxtb_h0_qvszp_descriptor_states_reproduce_binary_overlap_source_block`.
  This bypasses the current production one-column lowering and injects the
  ARM64-probed O(s), O(p), and H(s) qeff/normalization states into the safe
  Rust descriptor materializer. With that state, Rust `overlap_cgto` reproduces
  the binary raw H0 source values for O(s)-H(s), O(p_y)-H(s), O(p_z)-H(s), and
  H(s)-H(s). This proves the remaining blocker is production state generation
  and descriptor-state routing, not the non-gradient descriptor callback formula
  or overlap kernel.
- [x] Apply descriptor self-normalization in production
  `QvszpBasisTable::gxtb_h0_basis_set`. The non-ignored
  `gxtb_h0_basis_set_reproduces_binary_overlap_source_block_from_qeff_state`
  gate now proves the production H0 q-vSZP basis lowering reproduces the raw
  binary O-H/H-H source values when supplied the probed qeffs.
- [x] Complete strict water g-xTB H0-addition parity by reducing the closed
  generic H0 slices into exact shell-pair source-block/scalar state, base matrix
  split, binary radius scale, and final writeback rules.
- [x] Extend the LLDB/rizin fixture extraction beyond baseline H0 matrix dumps
  for the first one-electron components. H0 addition, isolated ACP, and
  repulsion energy/potential now have reusable component fixtures; later shell
  populations still need the same treatment. The older H0 scalar-internals path
  (`multipole_cgto`/block construction, `diat_trafo`, H0 q-vSZP source blocks,
  shell-pair factors, and same-center branch data) is already captured enough
  for the water addition fixture.

## Later Slices

## Current Audit Addendum: 2026-06-11

This addendum is the current "step back" view after refreshing the water H0
fixture gates against the checked binary export.

### Fresh Evidence

- The active production-pre-SCF H0-addition gate now passes at strict tolerance:
  `cargo test -p tblite --test gxtb_reference_fixtures gxtb_water_h0_addition_matches_binary_with_prescf_h0_qvszp_basis -- --nocapture`
  compares Rust H0 against `binary_final - preexisting_base_hamiltonian` at
  `3.0e-12 Eh`.
- The old ignored full-matrix/Molden-basis gates remain diagnostic only. They
  use the exported Molden/SCF basis rather than the H0 source-state q-vSZP
  basis, so their shell-pair `H/S` ratios should not be used as the production
  H0 acceptance target.
- The final strict H0 scalar residual was the ordinary-element H0 radius path:
  the closed binary uses the older `aatoau = 1.889725949` covalent-radius scale,
  not the truncated generic `mctc::data::covalent_radius` value. With that
  recovered in `gxtb_h0_radius`, the water O(s)-H(s) writeback scalar matches
  the direct binary `d29` value.
- ARM64 runtime probes of `get_diat_scale` and `get_hscale` now match the
  extracted Rust values used in the diagnostic, so the current water mismatch is
  not explained by the diatomic sigma/pi/delta table or the angular Wolfsberg
  hscale table.
- The new ARM64 H0 object probe confirms `x5` as the live object and identifies
  self-energy, hscale, and radius descriptor views. This rules out those three
  object views as the root cause, while also showing the x64 Ghidra slot-offset
  table is not directly reusable as an ARM64 runtime dump layout.
- The new ARM64 object descriptor scanner labels the remaining water H0 table
  views: `x5+0x058` contains the compact CN-shift / `shpoly2` / `shpoly4` /
  sigma / pi stream, while shifted descriptor views expose `shpoly2`
  (`x5+0x298`), `shpoly4` (`x5+0x2f0`), sigma (`x5+0x498`), pi (`x5+0x4f0`),
  and delta (`x5+0x548`). These match the Rust tables, so the active mismatch
  is not in H0 CN-shift/polynomial/diatomic-scale table extraction.
- The new ARM64 `diat_trafo` probe captures the actual binary `S^sc` transform
  blocks. A direct Rust unit test matches the first O-H binary transform block,
  so the `ceh::diat_trafo` math is not the active mismatch. The binary
  post-transform O-H p/s values imply `S^sc/S` around `2.295`, while the
  current Rust H0 matrix still behaves like plain sigma scaling for that bucket;
  the next target is the block construction/index mapping into and out of
  `diat_trafo`.
- The new ARM64 `multipole_cgto` probe captures the ordinary integral calls
  feeding H0. The probe first exposed a wrong decompiler/ABI assumption: on the
  ARM64 build, `r2`, `vec`, and `intcut` are pointer arguments in `x4`, `x5`,
  and `x6`, and the overlap result is a raw buffer pointer in `x7`. The corrected
  water capture has 11 calls; the first offsite O-H calls give raw s/s overlap
  `0.504655832545` and p/s components
  `[0.264149242789, 0.397363675783]`, but the subsequent `diat_trafo` input
  first column is `[0.509584906987, 0, 0.235888760679, 0.354851007823]`.
  That is enough to rule out a direct "Rust ordinary-overlap block equals binary
  pre-transform block" assumption.
- The corrected ARM64 `overlap_cgto` probe captures the immediate source path
  for the first H0 writeback blocks. The output pointer is a raw buffer in
  `x7`, not a Fortran descriptor. Calls returning to `0x1001a4238` show the
  H0 worker building the O-H pre-transform column through reused overlap
  buffers: the final O-H input to `diat_trafo` is exactly
  `[0.509584906987, 0, 0.235888760679, 0.354851007823]`. The H-H source starts
  from `0.22394101782707865`, explaining the post-transform writeback source
  `0.6938730506311249` after sigma scaling. This supersedes the earlier
  assumption that the first writeback source block had to be reconstructed from
  the `multipole_cgto` dump.
- The new ARM64 `h0-writeback` probe captures the final scaled additions into
  the H0 matrix. It resolves the local CAS writeback sites at `0x1001a4050` and
  `0x1001a4088` and records the source-block value, scale factor, target AO
  address, and old target value. The captured source values explain the cached
  binary H0 entries exactly, for example AO `(3,4)` uses source
  `0.9119497961231474`, scale `-0.2888557523752931`, and old target
  `-0.00023644619157564225`. The H-H writeback uses source
  `0.6938730506311249`, which corresponds to the binary H0 pre-transform
  overlap `0.22394101782707865` times `ksig(H,H) = 3.098463414`, not to the
  ordinary exported Molden/SCF H-H overlap `0.1946340697246` times that scale.
  This shifts the leading H0 task from target writeback orientation to the
  H0-adapted q-vSZP/source-block path.
- The ignored source-block reducer tests whether the production
  H0-adapted q-vSZP lowering can reproduce those captured source blocks by
  scanning water O/H effective charges. With descriptor self-normalization and
  the exact probed qeff seed, the same command
  `cargo test -p tblite xtb::h0::tests::diagnose_gxtb_h0_qvszp_source_blocks_against_binary -- --ignored --nocapture`
  reports `qeff_O=-0.03702147`, `qeff_H=0.30622183`, and max source-block error
  `3.330669073875e-16`. Closed EEQBC later made production pre-SCF reproduce
  those same water callback qeffs, so the active H0 mismatch has moved past
  q-vSZP state generation into molecule-level H0 source/scalar assembly. The
  raw `overlap_cgto` values and first O-H/H-H post-transform source blocks now
  match once that state is supplied.
- The focused ignored Molden-basis diagnostic
  `gxtb_water_h0_shell_pair_ratios_match_binary_fixture` still freezes the
  wrong-basis shell-pair targets. Its expected failure is:
  O(s)-H(s) diff `-1.9301134843037e-3`,
  O(p)-H(s) diff `-9.1237375125689e-2`, and H-H diff
  `+8.7010782306760e-2`.

### Mismatch Ledger

- **H0 paper versus current Rust:** SI Sec. 1.7 Eq. 64 requires the
  extended-Hueckel form with diatomic-frame scaled overlap from SI Sec. 1.3
  Eq. 32. Rust now uses that scaled overlap and the recovered Wolfsberg,
  `get_rad`, `get_shpoly2`, and `get_shpoly4` slots. Production pre-SCF now
  feeds the binary water H0 qeff/source basis, and the base-subtracted
  H0-addition gate passes at `3.0e-12 Eh`.
- **H0 paper versus binary:** SI Sec. 1.7 Eq. 67 prints a first-order shell
  polynomial. The closed generic H0 object exposes a wider contract:
  zero base square-root slot, non-zero linear `shpoly2`, and non-zero
  quadratic-distance `shpoly4`. Production Rust follows the binary contract and
  comments this as a closed-implementation extension to the printed equation.
- **q-vSZP:** SI Sec. 1.2 Eqs. 26-28 are implemented for linear
  effective-charge coefficient adaptation with the CN-charge cross term from
  the g-xTB/q-vSZP papers and `ref/qvSZP`. Standalone q-vSZP coefficient
  scaling is tested against `ref/qvSZP`, where the open source expression
  applies, and the finite q-vSZP CN channel now ports `ncoord_basq` directly
  from the same source. The paper
  also says H0 uses an adapted q-vSZP path with first/second-row polarization
  removal plus H0-specific exponent and effective-charge parameter scaling.
  That path now exists in production Rust and is separate from normal q-vSZP
  lowering. The new materialized-coefficient probe and Rust fixture show the
  descriptor formula and raw H0 overlap source values are reproducible when the
  binary callback state is supplied. The ordinary Molden/SCF basis export is
  not the right source for H0 integrals, and the remaining production H0 gap is
  any path-specific normalization/descriptor-state assembly/reindexing/reuse
  detail around the full matrix path.
- **H0 gradients:** the existing generic derivative implementation remains
  useful for GFN-style H0, but it is not paper- or binary-aligned for g-xTB
  because it differentiates only the legacy single `shpoly` slot and has no
  representation of the H0-adapted source block, `shpoly2`, or `shpoly4`
  derivative terms.
- **CN providers:** `GxtbPreScfState` has distinct EEQBC, q-vSZP, internal,
  and D4S-rev CN channels as required by SI Sec. 1.4. EEQBC CN is produced
  through the multicharge-backed path, finite q-vSZP CN follows
  `ref/qvSZP::ncoord_basq`, and internal H0/TB/repulsion/MFX CN follows the
  mctc `erf` channel using extracted g-xTB radii and explicit translations.
  D4S-rev CN now follows the D4 `erf` CN kernel with `30 bohr` cutoff and
  scaled Pyykko radii; component tests can still inject it explicitly when
  reducing binary states.
- **EEQBC2025:** finite and periodic charge solves are implemented from
  `ref/multicharge` and tested against open source fixtures. Missing pieces are
  analytical derivatives, charge-gradient plumbing, and treating external
  potential as a normal g-xTB state contribution rather than an optional side
  argument.
- **Repulsion:** the non-gradient charge-dependent repulsion is decompile
  backed and uses real binary tables. One paper/binary tension remains visible:
  SI Eq. 53 includes a quadratic `kq,2 * q^2` term, while the recovered
  `get_scaled_zeff` slice and available `pa_rep_*` tables expose only
  `Zeff * (1 - rep_q * q)`. Keep the Rust binary-linear path for parity; the
  host extractor now emits a checked symbol audit showing the current x64
  archive has `pa_rep_q` and no `pa_rep_q2`/`pa_rep_kq2` candidate.
- **ACP:** the local atomic correction potential operator matches SI Sec. 1.8
  Eqs. 75c, 78c, 79, and 80 shape with extracted tables. It uses the
  binary-observed `S_ACP diag(c_ACP) S_ACP^T` representation so signed ACP
  levels survive, and the auxiliary projectors are primitive-normalized before
  calling the Rust overlap kernel. The isolated `get_acp` fixture now gates the
  signed auxiliary-overlap workspace, final `H_ACP`, and component
  `H_EHT + H_ACP` sum for water.
- **Eq. 15 coverage:** first/second/third/fourth-order TB, finite AES,
  spin polarization, range-separated Mulliken Fock exchange, and onsite Fock
  exchange correction now have prepared-SCC component paths. Atomic increment
  orchestration, strict `get_kfock` parity, self-consistent public D4S-rev
  wiring, gradients, and `CalculatorBuilder::gxtb` are still waiting.

### Better Alignment Targets

1. Keep `GxtbModel` as a component/pre-SCF boundary until H0 and the first SCC
   terms are parity-gated. A public calculator now would encode incomplete
   behavior.
2. Promote the typed pre-SCF state from "holder" to "producer": it should own
   solved EEQBC charges, all four CN channels, q-vSZP effective charges, the
   H0-adapted q-vSZP basis, and then the one-electron matrix cache.
3. Split normal g-xTB q-vSZP lowering from H0-adapted q-vSZP lowering. The
   paper requires different H0 exponents/effective-charge parameters, and the
   binary H0 mismatch is too close to that surface to merge the paths.
4. Treat paper/binary tensions as explicit compatibility notes, not silent
   "fixes". H0 `shpoly4`, the q-vSZP helper's binary quadratic/sqrt details
   versus printed Eq. 28, ACP CN scaling, and repulsion `kq,2` are tracked this
   way; the current repulsion extractor now records that no `kq,2` table symbol
   is present in the x64 archive.
5. Keep molecule-level component fixtures pinned while broadening terms:
   H0 shell-pair scalars and `HEHT + HACP` are now gated for water; repulsion
   potential and later shell population/TB terms still need fixtures.

### Sequence From Here

1. **Keep the component one-electron gates pinned.** The H0-adapted q-vSZP
   path exists, supplied binary callback qeffs reproduce captured
   raw/post-transform O-H and H-H source values, and production pre-SCF now
   reproduces the same water normal/H0 qeffs through closed EEQBC plus
   source-backed q-vSZP CN. The current LLDB H0 matrix includes a pre-writeback
   base matrix; that base is stored explicitly in `h0_matrix.json`, and the
   active H0-addition gate passes at `3.0e-12 Eh`. The new ACP fixture stores
   the binary `get_acp` signed auxiliary workspace and isolated `H_ACP`; the
   component `H_EHT + H_ACP` sum is now gated from those isolated fixtures.
2. **Keep decompile focused on H0 scalar/writeback gaps.** q-vSZP itself comes
   from `ref/qvSZP` and `basisq_gxtb`; use Rizin/rev.ng only where the closed
   executable has extra H0 source-block state, shell-pair scalars, or binary
   routing not present in the open q-vSZP source.
3. **Use the completed finite/explicit-image CN producers.** q-vSZP, internal
   H0/TB/repulsion/MFX, and D4S-rev CNs are now source-backed after EEQBC is
   solved. Finite singlepoint `g-xTB` runtime preparation now installs the
   internal channel automatically for prepared SCC; periodic runtime preparation
   still requires explicit image translations before it can be wired without
   using a finite-image shortcut. q-vSZP derivative/PBC policy still needs a
   deliberate decision before gradient work.
4. **Keep repulsion gates pinned while carrying the paper/binary charge-law
   note.**
   Isolated energy and `potential_type%vat` deltas are now fixture-gated; the
   x64 symbol audit now proves the current table surface has only the linear
   `pa_rep_q` path, so later repulsion work should focus on gradients and any
   newly discovered binary source that contradicts the current table evidence.
5. **Fixture-test first- and second-order shell TB inside SCF.** First-order
   shell TB, second-order shell TB, and their shared runtime are implemented
   from real x64 tables and are now threaded through the prepared SCC
   driver/mixer. The singlepoint runtime now reaches that same prepared path
   for finite `g-xTB` by producing internal CN itself, and the public SCC
   potential builder now has a water fixture gate for the combined TB1/TB2
   potential delta. The next production work is molecule-level parity against
   binary WFN/charge fixtures for shell populations and SCF energy deltas before
   broad public calculator wiring.
6. **Keep broadening prepared SCC components before public calculator wiring.**
   Finite AES, spin, higher-order TB, and the verified MFX/OFX dense exchange
   hook are present. The next dense-exchange work is strict `get_kfock` parity
   for the decompiled onsite-RI/BO branch, not another simplified atom/shell
   potential approximation.
7. **Add D4S-rev and gradients after the SCF state is stable.** D4S-rev is
   self-consistent in the paper, but it should not precede correct one-electron
   and first SCC plumbing.
8. **Expose `CalculatorBuilder::gxtb` last.** The public API comes after H0,
   ACP, first/second-order TB, and reference fixtures are no longer ignored.

## Paper Alignment Review: 2026-06-11

This review compares the staged Rust implementation against the g-xTB SI energy
decomposition in Eq. 15 and the supporting q-vSZP / EEQBC papers. The short
version is that the pre-SCF foundations and strict water H0/ACP/repulsion
component gates are real, but the current code is not yet a runnable g-xTB
calculator. The next milestone is first/second-order shell TB and the shell
population state it needs, not another isolated parameter table.

### Mismatches and Alignment Gaps

- **The old Molden-basis H0 gate remains diagnostic; strict water H0-addition
  parity is closed.** The ignored Molden-basis gate
  `cargo test -p tblite --test gxtb_reference_fixtures gxtb_water_full_h0_matrix_matches_binary_export_fixture -- --ignored --nocapture`
  initially failed with max difference `2.2493015447467063e-1 Eh` at AO
  `(0, 4)`: ordinary-overlap Rust `-1.4125145498629788e-1`, binary
  `-3.6618160946096850e-1`. After wiring CEH-style diatomic-frame scaled
  overlap into the local H0 path, the gate failed at
  `3.1503904833617813e-2 Eh`. After replacing the generic
  `shell_cutoff_radius` with the exact decompiled g-xTB `get_rad` accessor, that
  diagnostic still failed at `3.4286591871861838e-2 Eh` at AO `(3, 4)`: Rust
  `-2.9794498255108437e-1`, binary `-2.6365839067922253e-1`. That regression
  in the single scalar metric is acceptable evidence-wise: radius selection is
  now binary-aligned, and the remaining mismatch moved squarely to the H0
  object's multi-slot shell-polynomial/same-center assembly. After proving the
  base `get_shpoly` slot is zero and adding separate Rust `shpoly2`/`shpoly4`
  slots, the same ignored gate fails at `3.6484826441417206e-2 Eh` at AO
  `(3, 4)`: Rust `-3.0014321712063974e-1`, binary
  `-2.6365839067922253e-1`. The slot layout is now binary-shaped, but matrix
  parity is not improved. A scalar-ratio diagnostic narrows the mismatch
  further: O(s)-H(s) was nearly matched (`H/S = -0.7275367266375` in Rust vs
  `-0.7256066131532` in the binary), but O(p)-H(s) is too strong
  (`-0.7553363213927` vs about `-0.664`) and H-H is too weak
  (`-0.5665522248871` vs `-0.6535630071939`). The Rust ratios equal the local
  shell-scalar product, and this path is now known to use the Molden/SCF basis
  rather than the H0 source-state basis. The active production-pre-SCF
  H0-addition gate instead subtracts the captured base matrix and now passes at
  `3.0e-12 Eh`; isolated ACP probing closes the water component
  `H_EHT + H_ACP` fixture, and isolated repulsion probing now closes the water
  energy and charge-potential fixtures. The next blocker is shell-population
  plumbing for the first SCC/TB terms.
- **The first H0 cause is fixed, but exact spec semantics are not.** g-xTB SI
  Sec. 1.7 Eq. 64 defines the extended-Hueckel matrix with the diatomic-frame
  scaled overlap `S^sc` from SI Sec. 1.3 Eq. 32, and SI Eq. 67 makes the shell
  polynomial first-order in `R_AB / R_AB^cov`. The current Rust path uses
  `S^sc` and now carries the recovered square-root/linear/quadratic H0 object
  slots. The closed x64 generic H0 worker computes and reuses
  `sqrt(R/(rad_i + rad_j))`, `R/(rad_i + rad_j)`, and
  `R * R/(rad_i + rad_j)` before H0 writeback, so that object shape is now
  represented in production Rust. What remains unproven is the exact scalar
  state the binary supplies per shell pair and any branch-specific writeback
  rule around that scalar.
- **H0 radius, `shpoly4`, and object slots are aligned, but shell-pair scalars are not.**
  `CoreHamiltonian::new_gxtb` now fills `rad` through `gxtb_h0_radius`, matching
  the decompiled covalent-radius path and H/F/Ne overrides. Rizin also shows
  `get_shpoly4` does not introduce an independent table; it derives a non-zero
  array from the same `pa_h0_shpoly2` / `pg_h0_shpoly2` data with a compiled
  `0.0804696812` scale, and `gxtb_h0_shpoly4` now pins that. The generic
  `new_hamiltonian` slot layout is also mirrored in Rust. The remaining
  alignment issue is the binary scalar actually used for each shell pair:
  O(p)-H(s) and H-H disagree in opposite directions in the water fixture.
- **The paper and binary are not identical at the H0-polynomial detail level.**
  SI Sec. 1.7.1 Eqs. 66-67 describe a first-order atomic shell polynomial in
  `R_AB/R_AB^cov`. The closed x64 generic H0 implementation carries a wider
  object contract: one square-root slot, one linear slot, and one
  `R*R/rad_sum` slot. Since the g-xTB vtable supplies a non-zero `get_shpoly4`,
  the Rust implementation now follows the binary contract while code comments
  mark it as a closed-implementation extension to the printed first-order SI
  equation.
- **The exact base `get_shpoly` slot is now proven zero.** The g-xTB vtable
  points the first polynomial slot at `tblite_xtb_spec_mp_get_shpoly_`, not at
  `get_shpoly2`. The newly extracted closed `xtb/spec` object shows that
  accessor zero-fills the output, so the production g-xTB H0 constructor must
  leave the base `shpoly` slot at zero and place `get_shpoly2`/`get_shpoly4` in
  their own object fields.
- **CN routing is now aligned at the boundary; all finite/explicit-image CN
  producers are internal.** SI Sec. 1.2 Eqs. 26-28 are implemented for the q-vSZP
  contraction update and source-backed CN-charge qeff formula. `ref/qvSZP`
  parity exists for the standalone formula and finite q-vSZP CN provider.
  `GxtbPreScfState` now owns distinct CN arrays for EEQBC,
  q-vSZP, D4S-rev, and the internal H0/repulsion/TB/Mulliken-Fock terms, so the
  model boundary no longer has to reuse one CN vector. EEQBC, finite q-vSZP,
  internal H0/repulsion/TB/Mulliken-Fock, and D4S-rev CNs now have production
  Rust providers. The remaining CN policy gap is q-vSZP derivative/PBC behavior
  before gradients; full DFT-revD4 energy/potential wiring is still separate
  work.
- **H0-adapted q-vSZP has injected-state source validation, but not production
  source validation.** SI Sec. 1.2 states
  that g-xTB modifies q-vSZP for H0 by dropping first/second-row polarization
  functions and by scaling exponents plus selected q-vSZP effective-charge
  parameters. The Rust lowering path now implements those table-driven
  transformations and keeps it separate from normal q-vSZP. The molecule-level
  descriptor fixture reproduces raw binary O-H/H-H source values when the
  probed callback state is injected, and the production pre-SCF water fixture
  now reproduces that H0 qeff state. Full matrix parity still needs the
  molecule-level H0 source/scalar path to consume the same state.
- **EEQBC2025 is in good shape for charges, not gradients.** The Rust EEQBC
  finite and PBC charge paths follow the paper's Maxwell capacitance `C`, `A`
  construction, `b = C * (chi + psi)`, and constrained solve, and are tested
  against `ref/multicharge`. Remaining paper alignment is analytical charge /
  energy derivatives and making the external-potential path part of the g-xTB
  state rather than an optional loose argument.
- **Repulsion is source/decompile backed and component-gated for water.**
  The implemented energy and charge-potential formulas cover SI Sec. 1.6
  Eqs. 52-56 with real binary tables. Isolated ARM64 `get_energy` and
  `get_potential` probes gate the matrix, scaled Zeff, energy matvec, potential
  matvec, atomwise energy, and atomwise `vat` delta. The Eq. 53 quadratic
  charge-law tension remains documented, but the current x64 table-symbol audit
  is now reproducible and shows no quadratic repulsion charge table; remaining
  production work is the gradient path through charge/CN derivatives.
- **ACP matches its local equations and is binary-gated as a one-electron
  component.** `xtb::acp` implements SI Sec. 1.8 Eqs. 75c, 78c, 79, and 80 with
  extracted x64 tables. The isolated `get_acp` fixture validates the normal
  descriptor q-vSZP ACP basis, signed auxiliary-overlap workspace, final
  `H_ACP`, and component `HEHT + HACP` sum; remaining work is integrating this
  into the full SCF calculator.
- **Eq. 15 is now a component-by-component implementation problem, not an
  empty scaffold.** First-/second-/third-order shell TB, fourth-order onsite
  atom TB, anisotropic electrostatics, spin polarization, MFX, and OFX are
  wired into prepared SCC energy/potential paths from real x64 tables and SI
  equations. The remaining high-impact gaps are AES PBC/gradients, strict
  `get_kfock` parity for the onsite-RI/BO branch, D4S-rev public wiring,
  gradients/derivatives, TB3 periodic tau construction, and public
  `CalculatorBuilder::gxtb` orchestration.

### Progress Toward g-xTB

- **Implemented and tested:** local paper/SI cache; rizin/rev.ng/c2rust
  extraction pipeline; generic H0 object discovery in that pipeline; real H-Lr
  parameter tables for EEQBC, q-vSZP/H0, ACP, and repulsion; EEQBC2025 finite
  and PBC charge solve; q-vSZP parsing, effective charge, normalization, and
  `BasisSet` lowering; non-gradient g-xTB repulsion energy/potential with
  isolated binary fixtures; H0 scalar
  table accessors and q-vSZP shell metadata; initial g-xTB H0 diatomic-frame
  scaled-overlap assembly; exact `get_rad` and `get_shpoly4` accessors; ACP
  operator plus isolated binary fixture; binary water fixture cache; active
  molecule-level H0 overlap / diagonal test; and a base-subtracted
  production-pre-SCF H0-addition gate; table-backed first-, second-, and
  third-order shell TB plus fourth-order atom TB builders and a runtime that
  adds TB1/TB2/TB3/TB4 energy and raw `vat`/`vsh` channels from current Mulliken
  charges; prepared SCC insertion for that runtime in the mixer, Fock-potential
  update, and SCF energy expression.
- **Partially implemented:** `GxtbModel` is a pre-SCF component shell with
  EEQBC and repulsion caches plus a typed `GxtbPreScfState` boundary for the
  distinct paper-defined CN channels. The new finite pre-SCF component bundle
  prepares EEQBC, all CN channels, H0/ACP q-vSZP bases, `H_EHT + H_ACP`, atomic
  increment, and charge-dependent repulsion without any GFN placeholder, but it
  now feeds a finite `CalculatorBuilder::gxtb` path. The finite singlepoint
  runtime uses the bundle for both classical pre-SCF energy and SCF geometry
  H0, rather than reusing generic repulsion or bare generic H0.
  `GxtbShellTbRuntime` now models TB1/TB2/TB3/TB4 scalar data, kernels, energy,
  and raw SCC potentials, and the prepared SCF state can carry them through
  SCC; it still needs broader charged/spin molecule parity, periodic TB3 tau,
  gradients, and end-to-end binary parity hardening.
- **Waiting for parity before broadening:** component-level binary fixtures for
  later SCC/Fock terms. Isolated repulsion energy, repulsion charge potential,
  component `H_EHT + H_ACP`, neutral water/methane final-WFN shell populations,
  and the open-shell water-cation plus hydroxyl-radical population/magnetization
  fixtures are already gated.

### Recommended Sequence

1. **Typed pre-SCF state.** Done for the current pre-H0 boundary:
   `GxtbPreScfState` owns positions, translations, EEQBC charges, q-vSZP
   effective charges, atom numbers, and distinct CN arrays for EEQBC, q-vSZP,
   H0/internal TB/repulsion/MFX, and D4S-rev. H0, ACP, and repulsion component
   fixtures now sit on this boundary, and the prepared SCF state can install
   the resulting `H_EHT + H_ACP` matrix after AO-layout validation; the next
   expansion is shell-population state for the first SCC terms.
2. **Keep H0 matrix parity pinned while broadening.** Keep the CEH-style
   diatomic-frame scaled-overlap port and the explicit binary base-matrix split.
   `get_rad`, `get_shpoly4`, the base zero `get_shpoly` slot, the three-slot
   polynomial object layout, `diat_trafo`, final writeback, H0 qeff state, and
   the production H0 source basis are now pinned. The active acceptance test is
   `gxtb_water_h0_addition_matches_binary_with_prescf_h0_qvszp_basis`, currently
   green at `3.0e-12 Eh`. Isolated `get_acp` probing now also gates the
   descriptor-normalized ACP basis and `H_EHT + H_ACP` component sum.
3. **Automate H0 fixture extraction.** Replace the manual LLDB stop/step/dump
   workflow with a script that captures the public H0 descriptors and matrices.
   The first automated water dump now reproduces the existing manual
   overlap/H0 fixture exactly to roundoff and identifies `stack0` as overlap
   and `stack3` as H0. It also groups binary AO-level `H/S` ratios by Molden
   shell pair, exposing the current O(s)-H(s), O(p)-H(s), and H-H scalar targets
   directly in `tmp/gxtb_h0_dump/lldb/water_h0_state.json`. The next extension
   is not another manual matrix dump; it is deeper scalar/intermediate capture
   for `S^sc`, shell-pair factors, and branch rules.
4. **Keep production q-vSZP basis paths separate.** Normal q-vSZP lowering and
   H0-adapted q-vSZP lowering are now separate APIs and pre-SCF state vectors.
   Continue validating normal q-vSZP against `ref/qvSZP`; validate the
   H0-adapted path against the decompiled source-block assembly and binary
   `diat_trafo`/writeback source blocks rather than the ordinary Molden/SCF
   overlap export.
5. **Broaden Coulomb/TB parity before public calculator orchestration.**
   Repulsion energy, repulsion charge potential, first-order onsite shell TB,
   Eq. 86 offsite first-order, and the SI Eq. 101/102 second-order shell
   kernel are fixture-gated for water. The cached binary stdout shell
   populations now reconstruct the water binary shell-charge fixture through
   `q_sh = n0_sh - p_sh`, tying SCC shell populations to g-xTB H0 reference
   occupations. Methane adds the same final-WFN population gate for a carbon
   `s/p` split and four hydrogen shells. The water cation now exercises
   `--chrg 1 --uhf 1` and gates the shell magnetization table as well as charge
   populations; hydroxyl radical adds a neutral `--chrg 0 --uhf 1` open-shell
   fixture with a two-atom magnetization split. Add more charged/spin molecule
   diversity before treating the SCF shell-potential path as stable.
6. **Add anisotropic electrostatics using existing multipole infrastructure.**
   Use SI Sec. 1.11 with all energy terms through quadrupole-quadrupole and keep
   all corresponding finite-system potential derivatives in code. Binary
   compatibility must be an explicit term multiplier, not removal of the paper
   formula.
   Current Rust status: `xtb::gxtb_aes` implements SI Eq. 116 through
   quadrupole-quadrupole and SI Eq. 117 damping with x64 constructor constants
   `k3=0.3405910191`, `k5=0.1691310614`, `k7=0.074034339`, `k9=-0.02` and
   slopes `0.5/1.0/1.0/1.0`. Energy weights default to all five paper terms,
   matching the decompiled `update` allocation shape. Fock weights are separate:
   charge-dipole, dipole-dipole, and charge-quadrupole are active by default,
   while dipole-quadrupole and quadrupole-quadrupole are explicitly multiplied
   by zero per SI Sec. 1.11.2 until the closed binary enables those Fock terms.
   The formulas are still implemented: a focused finite-difference gate enables
   only the DQ/QQ weights and checks the accumulated dipole/quadrupole
   potentials against the full SI Eq. 116 energy. The prepared g-xTB SCF
   runtime now owns AES, includes atom multipole channels in the mixer, adds
   binary-weighted AES potential terms, and includes AES in SCF energy.
   `GxtbAnisotropicElectrostatics::inactive_fock_terms()` now exposes the two
   zero-scaled SI Eq. 116 DQ/QQ Fock branches as runtime metadata, mirroring
   the exchange inactive-term hook and making the paper-implemented but
   binary-inactive status inspectable by parity tests.
7. **Add exchange and higher-order TB.** Spin polarization, finite-system
   third/fourth-order TB, range-separated Mulliken Fock exchange, onsite
   exchange correction, and the dense-Fock SCC hook are now implemented. TB3
   follows rendered SI Eqs. 129/132/133/137/138 with x64 constructor constants
   `k^(3)=1.3`, `k^(3),x=0.2093327496`, and the recovered but not finite-SI
   `2.3` constructor scalar documented in code. TB4 follows SI Eqs. 140/143.
   Remaining work in this batch is periodic TB3 tau from the binary
   `get_taumat_3d` path, gradients, and broader parity fixtures.
8. **Add D4S-rev after charge/Fock plumbing is stable.** The paper makes
   DFT-revD4 self-consistent, but it can wait until the SCF density/charge state
   is already correct.
9. **Harden the public `CalculatorBuilder::gxtb` path against binary fixtures.**
   The finite public calculator is now exposed after H0, ACP, pre-SCF energy,
   TB, spin, AES, and dense-Fock hooks exist. Treat it as a parity-hardening
   surface: broaden charged/open-shell fixtures, keep periodic/gradient paths
   disabled until their explicit-image derivative plumbing exists, and do not
   turn missing SI terms into simplified placeholders.

- [ ] EEQBC2025 gradients:
  finite and 3D-periodic table/CN/qloc/solve paths are implemented and
  parity-tested against `ref/multicharge`; remaining work is derivatives and
  gradient plumbing.
- [x] q-vSZP basis table extraction and full basis-update parity against
  `ref/qvSZP`; table parsing, finite `ncoord_basq` CN, standalone/g-xTB
  coefficient updates, shell normalization, generated all-element basis table
  construction, normal production `BasisSet` lowering, and H0-adapted q-vSZP
  lowering are implemented. Injected-state H0 source-block parity is now
  covered for the first water O-H/H-H raw overlap values, and production
  pre-SCF now matches the binary water normal/H0 qeff fixture. The local
  effective-charge response `dqeff/dq`, `dqeff/dCN`, and `dqeff/dq_EEQBC` is
  implemented from the same source/binary formula. Remaining q-vSZP work is
  Cartesian CN/basis derivatives, periodic policy, and binary basis export
  checks, not decompiling another q-vSZP implementation.
- [ ] g-xTB Hamiltonian parity. Real scalar H0 tables, `get_shpoly2`,
  `get_shpoly4`, `get_rad`, `get_diat_scale`, `new_gxtb_h0spec` angular
  scaling, q-vSZP shell mapping, `CoreHamiltonian::new_gxtb` defaults, initial
  diatomic-frame scaled overlap, and a water binary H0 fixture are implemented;
  the base `get_shpoly` accessor is now proven zero and separate
  square-root/linear/quadratic polynomial slots are implemented, the final
  symmetric writeback loop is captured, and the active H0-addition parity gate
  is strict at `3.0e-12 Eh`. Isolated ACP also gates the component
  `H_EHT + H_ACP` sum. Remaining Hamiltonian work is SCC/TB/Fock terms and the
  final calculator-level assembly.
- [ ] Atomic correction potential (ACP) Cartesian gradient contribution; the
  isolated binary matrix fixture and the SI Eq. 80 `dE_ACP/dCN_A` response are
  implemented. Remaining work is derivative overlap blocks, CN derivative
  plumbing, and binary-compatible gradient gating.
- [x] g-xTB first-, second-, third-, and fourth-order TB energy/potential terms
  for finite systems. TB3/TB4 are theory-first implementations pinned by
  rendered SI equations and x64 constructor/table constants; periodic TB3 tau
  and gradients remain open.
- [x] MFX AO gamma table construction from recovered shell tables and SI Eq. 149.
- [x] Explicit MFX dense-Fock construction from recovered tables and pre-SCF
  model wiring.
- [x] Compact SI Eq. 153 MFX dense-Fock contraction, tested against a direct
  SI Eq. 153 four-index reference fixture and corrected to the rendered `-1/8`
  coefficient.
- [x] Recovered x64 MFX range defaults `alpha = 0.15` and `omega = 0.2`.
- [x] Recovered x64 MFX SI Eq. 149 screening defaults
  `k_MFX,1 = 0.018511538388678535` and `k_MFX,2 = 1.0`.
- [x] Materialized x64/ARM64 `add_exchange` atom constructor tables
  `pa_fock_cscale` and `pa_fock_crad` in production Rust.
- [x] Recovered default MFX `R0_AB` source from x64 `add_exchange` and exposed
  default dense-MFX constructors through `GxtbMfxDenseFock` and `GxtbModel`.
- [x] Added OFX SI Eq. 156 dual-density and Eq. 155 onsite energy assembly over
  AO `Lambda`.
- [x] Extracted x64 `tblite_data_onecxints` one-center exchange-integral table
  into production Rust and built alpha-scaled OFX `Lambda` from it.
- [x] Added rendered SI Eq. 159 OFX Fock assembly over `P_tilde`, overlap, and
  AO `Lambda`.
- [x] Added `GxtbOfxDenseFock` and `GxtbModel` pre-SCF construction for the
  verified OFX dense-Fock contribution.
- [x] Added `GxtbMfxOfxDenseFock` and `GxtbModel` construction for the combined
  verified MFX+OFX dense exchange SCF hook.
- [x] Attached the verified MFX+OFX dense exchange terms to prepared g-xTB SCC:
  `PreparedSinglepointScfState::prepare` installs
  `GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults` for g-xTB H0 when
  no explicit dense-Fock contribution is present, and rebuilds the automatic
  object on repeated prepares so basis-dependent AO tables do not go stale.
- [x] Recovered and implemented finite-system `get_gbocorr_0d` BO damping as
  `gxtb_bocorr_damping_matrix` with explicit `R0_AB`, `strength_AB`, `width_AB`,
  and `kq` inputs.
- [x] Recovered x64 BO constructor pair matrices: arithmetic `pa_fock_cscale`
  for `strength_AB`, geometric `pa_fock_crad` for `width_AB`, and
  `__NLITPACK_46 = 1.8897261246204404` as the finite-system BO erf scalar.
- [x] Added the periodic-image BO damping kernel
  `gxtb_bocorr_damping_matrix_periodic_images` plus a table-backed wrapper.
  The helper applies the recovered 0D erf damping form over explicit
  translations, skips only the central self image, and is tested to reduce
  exactly to the finite table-backed matrix when only the central translation is
  supplied. This is the safe Rust pair-kernel building block for
  `get_gbocorr_3d`; the binary image enumeration/cutoff policy still needs a
  better decompile slice or dedicated periodic fixture before full parity can
  be claimed.
- [x] Implemented the decompiled `onsite_ri_hadamard_add` same-shell AO block
  primitive with the recovered `epsilon(1.0)` absolute-value skip threshold.
- [x] Recovered and implemented the x64 Fock constructor atom-shell descriptor
  builders: `pg_fock_offdiag_l` for offdiagonal exchange scaling and
  `pg_fock_kq` for charge-exchange fraction scaling, both with local-shell by
  atom orientation and zero-filled unused slots.
- [x] Expanded `scripts/extract_gxtb_xtb_tables.py` to cover every current x64
  `tblite_xtb_gxtb_mp_pa_`, `ps_`, and `pg_` parameter symbol for all 103
  supported element indices, including AES, TB3/TB4, WLL, and the x64 repulsion
  table copies. The generated module now carries an
  `EXTRACTED_XTB_PARAMETER_SYMBOLS` manifest and the script test fails if any
  compiled parameter table is left unmapped.
- [x] Hardened the x64 table extractor with explicit table-shape metadata and
  symbol-size checks, so `generate()` rejects any partial table before writing
  Rust. The test suite now also compares all 103 x64 per-element repulsion
  scalars against the ARM64 parity dylib tables (`REP_ZEFF`, `REP_ROFFSET`,
  `REP_Q`, `REP_K1`, `REP_CN`, `REP_ALPHA`, and `REP_RVDW_SCALE`) exactly.
  `generate()` now returns rustfmt-normalized Rust and the tests compare it
  byte-for-byte against `gxtb_xtb_param_data.rs`, so the checked-in all-element
  table module cannot lag behind the extractor.
- [x] Added the same exact-extent guard to the closed EEQBC2025 helper extractor:
  all nine helper-return arrays must contain every one of the 103 supported
  elements before `eeqbc2025_gxtb_param.rs` can be emitted. The cached LLDB JSON
  dump is tested for complete key/length coverage and byte-for-byte regeneration
  of the checked-in Rust table.
- [x] Hardened the ARM64 repulsion table extractor so element tables must have
  exactly 103 values and the pair vdW table must have `103*104/2` values. The
  renderer now rustfmt-normalizes output and is tested byte-for-byte against
  `gxtb_param_data.rs`, preventing accidental partial table refreshes.
- [x] Added a durable x64 archive extractor for the one-center exchange table:
  `scripts/extract_gxtb_onecxints_data.py` reads
  `src_tblite_data_onecxints.f90.o`, validates the `onecxints` and `lidx`
  symbol extents, emits all 103 element rows, and is tested byte-for-byte
  against `gxtb_onecxints_data.rs`. The generated Rust now points at the
  archive/member source instead of a temporary recovered object.
- [x] Added the matching x64 archive extractor for g-xTB spin-polarization W0
  constants: `scripts/extract_gxtb_spin_data.py` reads
  `src_tblite_data_spin.f90.o`, validates the 103x10
  `spin_constants_wb97mv` symbol plus the 4x4 angular `lidx` map, emits
  `gxtb_spin_data.rs`, and is tested byte-for-byte against the checked-in
  Rust module. The generated module documents SI Eq. 120/121 and the
  ss/sp/sd/sf/pp/pd/pf/dd/df/ff channel order.
- [x] Added `scripts/gxtb_table_coverage.py` as the consolidated all-element
  manifest for g-xTB extraction work. It delegates back to the owning extractors
  and guards xTB-module, repulsion, closed EEQBC2025, open EEQBC2025, q-vSZP
  effective-charge, q-vSZP basis, one-center exchange, and spin-polarization
  table families at Z=1..103.
  The manifest now emits individual table records with shape, source symbol,
  total value count, and per-table element extent, so ACP, H0, TB/Fock,
  repulsion, EEQBC, q-vSZP, and one-center exchange coverage can be audited
  without revisiting the binary/source extraction.
- [x] Extended the same all-element manifest path with
  `--values-out tmp/gxtb_tables/all_element_tables.json`. The ignored cache
  materializes the actual recovered values for all current table families:
  closed/open EEQBC2025, q-vSZP effective-charge, the full q-vSZP basis
  (`318` shells / `1598` primitives), repulsion including the upper-triangular
  pair vdW table, xTB-module ACP/H0/TB/Fock tables, one-center exchange rows,
  spin-polarization W0 rows, and the closed x64 D4S-rev model/reference tables.
  D4S-rev coverage validates
  the separate `dftd4_model_reference_d4srev` object plus tanh, covalent-radius,
  R4/R2, pair-weight, hardness, effective-charge, and Pauling-EN data objects;
  the cache reshapes `REFN`, 7-reference arrays, 23-frequency polarizabilities,
  4-parameter tanh rows, and the 103x103 pair-weight matrix for the g-xTB
  supported range. Element-shell, element-three, element-channel, element-basis,
  and D4S-rev reference tables are reshaped as 103 outer rows so later
  implementation slices can read H-Lr data without reopening the x64 archive,
  ARM64 helper cache, or reference Fortran sources.
- [x] Regenerated the all-element value cache on 2026-06-12 with
  `python3 scripts/gxtb_table_coverage.py --values-out tmp/gxtb_tables/all_element_tables.json > tmp/gxtb_tables/coverage_manifest.json`.
  The manifest covers 9 families at Z=1..103: closed/open EEQBC2025, D4S-rev,
  one-center exchange, spin-polarization, q-vSZP basis/effective-charge,
  repulsion, and the xTB-module tables.
- [x] Materialized the D4S-rev tables into production Rust as
  `crates/dftd4/src/model/d4srev_data.rs`, covering all `Z=1..103` elements
  with `REFN`, 7-reference arrays, `GXTBQ/GXTBH`, reference polarizabilities,
  secondary-system correction tables, tanh parameters, pair weights, covalent
  radii, Pauling EN, and R4/R2 rows.
- [x] Added `dftd4::model::GxtbD4SRevModel`, `zeta_tanh`, and `dzeta_tanh`.
  The helpers implement SI Eq. 167 and Eq. 175 and match the decompiled
  `dftd4_model_utils` argument order. `set_refalpha_gxtb` follows the x64
  `set_refalpha_gxtb_num_.a` body: secondary-system correction with `qref = 0`
  and `qmod = GXTBH`. Runtime reference weights use `GXTBQ` as the Eq. 167
  reference charge.
- [x] Added `D4Dispersion::new_d4srev_dispersion(structure, s6, s8, a1, s9)`
  plus the named `D4Dispersion::from_gxtb(structure)` constructor. The named
  constructor uses the SI Sec. 1.17 Eq. 161/Eq. 170 global parameters recovered
  from the x64 `add_dispersion` call site:
  `s6 = 1.0`, `s8 = 8.5302496868`, `a1 = 0.5395219242`, `a2 = 0`, and
  `s9 = 1.826410691`. `D4Dispersion::from_gxtb_binary_wired(structure)` is now
  the current released-binary path and uses named zero multipliers
  `GXTB_D4SREV_BINARY_PAIR_SCALE = 0` and
  `GXTB_D4SREV_BINARY_THREE_BODY_SCALE = 0`. This keeps the full SI Eq. 161
  implementation available while making it explicit that terms not yet exposed
  by the executable are disabled by multiplication, not by removing code.
- [x] Exposed the binary-inactive SI Eq. 161 D4S-rev branches as runtime
  metadata. `gxtb_d4srev_inactive_terms()` now records the zero-scaled two-body
  and ATM terms with their equation number, named multiplier, and binary-parity
  reason, matching the AES/exchange convention for paper-implemented terms
  that remain disabled by multiplication in the released-binary path.
- [x] Routed the public finite g-xTB classical-energy path through the
  calculator-owned D4S-rev dispersion object. The default object is still
  `D4Dispersion::from_gxtb_binary_wired`, so SI Eq. 161 pair/ATM terms evaluate
  with named zero multipliers for binary parity, but the public calculator no
  longer omits the D4S-rev constructor path because its current contribution is
  zero.
- [x] Added the water fixture gate
  `gxtb_water_d4srev_full_theory_and_binary_wiring_are_separated`. With cached
  final Mulliken charges, the full SI D4S-rev expression gives about
  `-5.6281392594e-3 Eh`, while the released binary prints
  `9.6653576484e-8 Eh` for the `dispersion energy` component. The test therefore
  requires the binary-wired D4S-rev constructor to evaluate to zero and asserts
  that the paper-full term remains separate from the currently printed binary
  component until decompile recovers the missing runtime wiring.
- [x] Wired the current binary-compatible D4S-rev object into the prepared
  internal g-xTB SCF state. `PreparedSinglepointScfState::prepare` now installs
  `D4Dispersion::from_gxtb_binary_wired(structure)`, initializes its
  `ContainerCache`, and `run_prepared_coulomb_scf` consumes the prepared
  dispersion/cache through the existing potential and energy hooks when the
  caller has not supplied an explicit dispersion component. Tests cover both
  the zero-scaled binary-wired constructor/cache and a nonzero full-D4S-rev
  probe proving the prepared slot participates in driver energy assembly.
- [x] Added cached g-xTB stdout shell populations to the water reference
  fixture and a molecule-level parity gate:
  `gxtb_water_stdout_shell_populations_reconstruct_binary_shell_charges`
  reconstructs atom charges and shell charges from `CoreHamiltonian::new_gxtb`
  reference occupations and the parsed binary populations.
- [x] Extended `scripts/generate_gxtb_reference_fixtures.py` to generate named
  molecule fixtures and added the methane final-WFN reference cache. The new
  methane gates parse the cached binary stdout, verify final charges/WBO
  artifacts, and reconstruct Mulliken atom charges from
  `CoreHamiltonian::new_gxtb` reference occupations plus shell populations.
  The existing methane shell-TB LLDB potential fixtures remain separate because
  they were captured at a slightly different SCF point than the final stdout
  population table.
- [x] Added a charged/open-shell water-cation fixture generated with
  `--chrg 1 --uhf 1`. The fixture parser now also captures the binary
  "Atomic and shell magnetization" table, and
  `gxtb_water_cation_stdout_shell_populations_reconstruct_open_shell_charges`
  checks cached artifacts, total charge, total magnetization, per-shell
  magnetization sums, and charge reconstruction from H0 reference occupations.
- [x] Implemented `GxtbSpinPolarization::from_gxtb_tables`, which builds the
  SI Eq. 121 onsite `W_l,l',A` matrices from the extracted all-element
  WB97M-V W0 table and g-xTB `pa_wll_scale`. The water-cation fixture now
  exercises SI Eq. 120/124 against binary stdout shell magnetizations and
  manually evaluated O/H reference constants. Direct SCC potential construction
  and `PreparedSinglepointScfState` now install this model for g-xTB, add its
  SI Eq. 124 shell shifts to `vsh[:, 1]`, and include its SI Eq. 120 energy in
  `compute_scf_energy_fortran`. The prepared-driver gate
  `gxtb_spin_polarization_participates_in_driver_potential_and_energy` verifies
  the g-xTB spin contribution alongside shell-TB and dense exchange while
  suppressing the upstream generic spin constants for g-xTB Hamiltonians.
- [x] Added `scripts/extract_qvszp_basis_data.py` and the generated production
  module `xtb::qvszp_basis_data`. `gxtb_qvszp_basis_table()` now returns the
  complete source-backed `basisq_gxtb` table for Z=1..103, with tests proving
  the checked-in Rust module matches the extractor and that the generated
  `QvszpBasisTable` equals `parse_qvszp_basis_table(basisq_gxtb)`.
- [x] Added `GxtbModel` default q-vSZP basis lowering helpers for the normal
  basis, ACP descriptor basis, and H0-adapted basis. These helpers route
  production pre-SCF/H0 fixture paths through the generated `basisq_gxtb` table
  instead of requiring callers to parse `ref/qvSZP` directly.
- [x] Recovered and implemented `new_exchange_fock` onsite-RI tensor slot
  `0x288` as `gxtb_fock_onsite_ri_scaling_tensor_from_tables`: rank-4 ndarray
  layout `(local_shell_B, local_shell_A, atom_B, atom_A)`, geometric average of
  the `pg_fock_offdiag_l` atom-shell descriptor, and zero-filled unused
  atom-local shell slots.
- [x] Recovered and implemented `new_exchange_fock` one-center exchange tensor
  slot `0x208` as `gxtb_fock_onecenter_exchange_tensor_from_tables`: rank-3
  ndarray layout `(local inner shell, local outer shell, atom)`, raw unscaled
  `Lambda0[Z,l_inner,l_outer]` values from `tblite_data_onecxints`, and
  zero-filled unused atom-local shell slots. The AO `Lambda` path still owns the
  SI Eq. 155 `alpha` scaling.
- [x] Recovered and implemented `new_exchange_fock` onsite-FX tensor slot
  `0x178` as `gxtb_fock_onsite_fx_scaling_tensor_from_tables`: rank-4 ndarray
  layout `(local_shell_B, local_shell_A, atom_B, atom_A)`, shell hardness from
  `pa_hubbard_parameter[Z] * ps_fock_shell_hubbard[Z,l]`, generalized SI Eq. 150
  averaging, and `max(ps_fock_avg_exp_B, ps_fock_avg_exp_A)` as the decompiled
  pair exponent. Unused atom-local shell slots stay zero.
- [x] Implemented the decompiled slot `0x288` AO application as
  `gxtb_onsite_ri_tensor_hadamard_add`: each scalar is read as
  `(local_shell_B, local_shell_A, atom_B, atom_A)`, multiplied by the caller
  prefactor, skipped below `epsilon(1.0)`, and applied to the directed AO block
  `target[B_shell, A_shell] += scalar * source[B_shell, A_shell]`.
- [x] Implemented the matching decompiled slot `0x178`/descriptor-offset
  `0x1a0` AO application as `gxtb_onsite_fx_tensor_hadamard_add`, sharing the
  same directed rank-4 atom-shell layout and recovered `epsilon(1.0)` skip
  threshold while keeping the chemistry-specific `get_kfock` source field
  explicit.
- [x] Extracted the x64 `onsite_fx_symv` worker body (`fcn.08026608`) with
  rizin and ported its shell-sum vector primitive as
  `gxtb_onsite_fx_tensor_symv`: for each same-atom source shell it sums the
  source AO vector, skips below `epsilon(1.0)`, then adds
  `slot_0x178[local_target, local_source, atom, atom] * shell_sum` to every AO
  in the target shell. This is the first source-field worker needed before full
  `get_kfock` parity wiring.
- [x] Ported the next `get_kfock` Hadamard AO primitives from the x64 helper
  workers: `gxtb_shell_hadamard_add` applies directed shell-pair scalars as
  `target[B_shell, A_shell] += scale[B_shell,A_shell] * source[...]`, and
  `gxtb_atom_hadamard_add` applies directed atom-pair scalars over every shell
  block on the corresponding atom pair. Both helpers validate matrix shapes,
  finite scalars, and use the recovered `epsilon(1.0)` skip threshold. These
  are the reusable safe-Rust block ports needed before wiring the remaining BO
  scalar/source fields from `get_kfock`.
- [x] Added the safe `get_kfock` Hadamard-cluster bridge:
  `GxtbKfockHadamardClusterKind` records the three recovered x64 helper orders
  from `get_kfock_call_slices.md`, and
  `gxtb_get_kfock_hadamard_cluster_add` applies caller-supplied shell, atom,
  onsite-FX, and onsite-RI terms through the existing safe primitives while
  rejecting helper terms not present in the selected decompiled cluster.
- [x] Added typed recovered call-contract metadata for those three clusters:
  each call now records the reviewed x64 source descriptor, target descriptor,
  exchange-object slot (`0x4c`, `0x350`, `0x1a0`, or `0x290`), and literal
  selectors from `get_kfock_call_slices.md`. This keeps the next source-field
  implementation tied to the decompiled call setup while source matrix
  formulas remain explicit.
- [x] Hardened the `get_kfock` slice extractor for the `get_gons` wrapper:
  it now reports all four zeroed output descriptors, worker pointer bindings
  (`arg_10h`, `arg_18h`, `arg_20h`, `arg_28h`), and the worker `+0.5`/`-0.5`
  literals from the x64 Rizin worker body before Rust wiring consumes those
  source fields.
- [x] Extended `scripts/extract_gxtb_get_kfock_slices.py` so every Hadamard
  call also carries immediate hidden stack arguments and explicit descriptors,
  with return-address stores filtered out. The regenerated report now exposes
  the per-call source/slot contract used by the Rust metadata.
- [x] Extended the same `get_kfock` slicer with structured source-setup events
  before the Hadamard clusters. The regenerated x64 report now records the
  finite-branch BLAS setup (`dsymm`/`dgemm`), the three `onsite_fx_symv`
  source/output descriptor triples (`iStack_800 -> iStack_520`,
  `iStack_860 -> iStack_580`, `iStack_8c0 -> iStack_5e0`), direct
  `var_760h -> iStack_920` product stores, and the `fcn.08016cf2` outlined
  worker handoff with all hidden stack descriptors. This is still evidence,
  not a chemistry formula; the next Rust step is to map these source fields
  onto the existing safe Hadamard primitives and paper-level MFX/OFX terms.
- [x] Extended the `fcn.08016cf2` outlined-worker slicer and safe Rust helpers
  past the tail stores. The report now records the same-index accumulator
  update (`xmm6 = xmm19*xmm7 + xmm6`, then
  `xmm5 = -(xmm16*xmm12) + xmm5`) at `0x1bc5638..0x1bc563e`, the off-diagonal
  scalar main-accumulator update (`xmm5 = -(xmm17*xmm12) + xmm5`) at
  `0x1bc5a10..0x1bc5a4b`, and the existing diagonal/off-diagonal store tails.
  Production Rust exposes these as fused scalar primitives with finite-value
  validation; they intentionally remain decompile-level assembly operations
  until the surrounding descriptor indices assign the BO/MFX source labels.
- [x] Added reviewed tail-slot role extraction for the same outlined worker.
  The regenerated report and production Rust now pin the local slots consumed
  by the tail store: `-0xa38 -> %r9` primary-weight cursor,
  `-0xa30 -> %r8` primary-output base, `-0xa60 -> %rsi` diagonal-secondary
  weight base, `-0xa58 -> %rsi` mirror-weight base, `-0xa50 -> %r14`
  mirror-output cursor, plus the `-0xa00/%rcx` primary index and
  `-0xa08/%rdi` diagonal compare index. This is the mechanical bridge from
  hidden descriptor flow to `gxtb_get_kfock_outlined_worker_store_pair`; the
  next step is still assigning the output descriptors (`var_720`, `var_728`,
  `var_760`) to chemistry-specific BO/MFX source fields.
- [x] Added `gxtb_get_kfock_outlined_worker_store_tail`, a safe ndarray
  writeback wrapper for the recovered tail store. Callers pass explicit primary
  and optional mirror output slices plus explicit indices; the helper performs
  bounds checks and delegates the fused scalar arithmetic to
  `gxtb_get_kfock_outlined_worker_store_pair`. This avoids guessing the
  descriptor/index mapping while making the next worker-level port write into
  Rust workspaces instead of returning detached scalars.
- [x] Added same-index and off-diagonal per-slot skeleton helpers for the
  outlined worker. `gxtb_get_kfock_outlined_worker_store_same_index_slot`
  composes the paired `xmm6/xmm5` accumulator update with the diagonal
  writeback, and `gxtb_get_kfock_outlined_worker_store_offdiagonal_slot`
  composes the negative main-accumulator update with the primary+mirror
  writeback. Both take explicit source terms, weights, output slices, and
  indices, so the future full worker loop can attach descriptor/index evidence
  without rewriting the recovered FMA/store order.
- [x] Added the first safe Rust source-field primitive from that report:
  `gxtb_source_field_elementwise_product` ports the direct decompiled
  `var_760h -> iStack_920` elementwise product stores with shape/finite-value
  validation. It deliberately does not assign a paper-level formula to the two
  inputs yet; it is the reviewed matrix product source consumed by the existing
  Hadamard cluster plumbing.
- [x] Added the safe matrix-column adapter for the decompiled `onsite_fx_symv`
  source setup: `gxtb_source_field_onsite_fx_symv_columns` applies the recovered
  vector worker to every AO slice, matching the `iStack_800 -> iStack_520`,
  `iStack_860 -> iStack_580`, and `iStack_8c0 -> iStack_5e0` descriptor pattern
  from the source-setup report.
- [x] Added the open-source-backed source-field BLAS helper
  `gxtb_source_field_dgemm`, matching `ref/tblite::wrap_dgemm` semantics for
  `transa`, `transb`, `alpha`, and `beta` while using safe Rust loops. This
  covers the decompiled `get_kfock` `dgemm` setup events without introducing an
  external BLAS dependency.
- [x] Recovered the closed x64 `wrap_dsymm` source-field contract from
  `tmp/decomp/revng/prescf/rizin_blas/wrap_dsymm_a.rz-ghidra.c` and ported it
  as `gxtb_source_field_dsymm`: defaults are `side='l'`, `uplo='u'`,
  `alpha=1`, `beta=0`, then BLAS `dsymm` evaluates
  `C = alpha * A_sym * B + beta * C` or `C = alpha * B * A_sym + beta * C`.
  The Rust helper explicitly selects upper/lower symmetric storage, validates
  only the read triangle, and avoids external BLAS.
- [x] Extended the source-setup slicer and Rust contract for the two recovered
  closed level-1 BLAS events in `get_kfock`: line 3211 applies a DAXPY-style
  update scaled by the `0.25` literal from `iStack_520`, and line 3283 applies
  the second DAXPY-style update scaled by the `0.5` literal from `iStack_580`
  with explicit descriptor `iStack_670`. The safe Rust primitive
  `gxtb_source_field_daxpy` ports the BLAS `Y := alpha * X + Y` contract; the
  surrounding source-field chemistry is still kept explicit for later wiring.
- [x] Decompiled the small x64 `src_tblite_blas_level1.f90.o` DAXPY wrappers
  with Rizin (`pdg`) under
  `tmp/decomp/revng/prescf/rizin_blas_level1/`. The wrapper evidence confirms
  descriptor length at offset `0x30`, stride/contiguity checks at offsets
  `0x38`/`0x08`, default alpha `1.0` when the optional scalar is absent, and a
  final call to Fortran `daxpy_` followed by destination writeback for
  temporary non-contiguous descriptors. Production Rust now adds
  `gxtb_source_field_scaled_column_daxpy` for the reviewed `get_kfock` matrix
  pattern: `target[:,j] += prefactor * scale[j] * source[:,j]`.
- [x] Added the first typed source-field workspace helpers for the recovered
  finite `get_kfock` descriptor flow. `gxtb_get_kfock_onsite_fx_source_fields`
  materializes the three reviewed onsite-FX descriptor triples
  `iStack_800 -> iStack_520`, `iStack_860 -> iStack_580`, and
  `iStack_8c0 -> iStack_5e0`. `gxtb_get_kfock_apply_recovered_daxpy_updates`
  applies the line-3211 `0.25 * iStack_520` and line-3283
  `0.5 * iStack_580` column-scaled DAXPY updates in one place. This starts
  turning the recovered source setup from metadata into reusable production
  assembly while keeping still-unknown chemistry labels explicit.
- [x] Added the first safe production primitive from the recovered finite
  `get_gons` worker body. `gxtb_get_gons_source_products` ports the reviewed
  local arithmetic from `fcn.0804d862`: one source scalar is split into
  `+0.5 * scale` and `-0.5 * scale`, `var_100h` is multiplied by the positive
  half-scale, and `var_100h` is also multiplied elementwise with the same-shaped
  `var_f8h` source. The decompile still truncates before the destination
  stores, so this is not yet treated as a complete onsite-RI/BO formula or a
  Fock contribution.
- [x] Extended `scripts/extract_gxtb_get_kfock_slices.py` so the `get_gons`
  worker reducer emits `worker_semantic_operations` with stable Rust-like
  expressions and source evidence lines. The generated ignored report now maps
  the reviewed x64 lines to `positive_half_scale`, `negative_half_scale`,
  `lhs_times_positive_half`, and `lhs_times_rhs`. Production Rust pins the same
  names and evidence through `gxtb_get_gons_semantic_operations`, keeping the
  decompile -> semantic report -> safe helper pipeline explicit without
  importing raw generated C into the crate.
- [x] Added ASM-backed semantic extraction for the first recovered `get_gons`
  post-store normalization branch. The x64 worker lines 587-589 compute
  `1/(4*l + 2)` after testing `l > 0`; the slicer now emits
  `angular_normalization`, and production Rust exposes
  `gxtb_get_gons_angular_normalization(l)` as `None` for the skipped `s` branch
  and `Some(1/(4*l+2))` for `p/d/f`. The destination descriptors remain
  decompile-gated, so this is a verified scalar primitive, not yet a complete
  onsite-RI/BO contribution.
- [x] Extended the ASM-backed `get_gons` reducer and production helper to cover
  the completed scalar store sequence around the first `vfnmadd213sd`: Rust now
  materializes `scaled_auxiliary_complement =
  fma(-scale*auxiliary, lhs_times_rhs, scale*auxiliary)`,
  `negative_scaled_lhs_auxiliary = -2*(lhs_times_positive_half*auxiliary)`, and
  the two `l>0` normalized copies multiplied by `1/(4*l+2)`. This preserves the
  fused negative multiply-add operation order needed for binary parity. The
  chemical labels and target descriptor mapping are still pending; these fields
  are source primitives for the onsite-RI/BO `get_kfock` wiring, not final Fock
  contributions.
- [x] Promoted the decompiled `get_gons` wrapper contract into production Rust:
  `gxtb_get_gons_wrapper_contract` records the four output descriptors
  (`arg_10h`, `arg_18h`, `arg_20h`, `arg_28h`), the matching zero-before-worker
  behavior, the worker `fcn.0804d862`, recovered pointer bindings, and the
  `+0.5`/`-0.5` scalar literals from the slice report. The first store sequence
  is implemented as safe source-field arrays, but assigning those stores to
  final BO/onsite-RI chemistry remains decompile-gated until the descriptor
  aliases are unambiguous.
- [x] Extended the `get_gons` ASM slicer and production metadata with
  `worker_store_destinations` / `gxtb_get_gons_store_destinations`: the four
  reviewed stores now retain value/base/index registers and evidence lines for
  `scaled_auxiliary_complement`, `negative_scaled_lhs_auxiliary`,
  `normalized_scaled_auxiliary_complement`, and
  `normalized_negative_scaled_lhs_auxiliary`. These records deliberately stay
  register-level and do not assign the stores to final BO/onsite-RI descriptors
  until the Fortran descriptor aliases are resolved.
- [x] Added local register-origin recovery for those `get_gons` stores. The
  slicer now records the immediate stack/local base origins (`var_a8h`,
  `var_f8h`, `var_a0h`, `var_118h`) and index expressions
  (`(r13 + r14) * rax`, `((rsi + rdi) + var_70h) * rax`,
  `rax * var_108h`, `(r8 + r9) * rax`) into both the generated report and
  `gxtb_get_gons_store_destinations`. This narrows the descriptor-alias search
  without promoting any unverified onsite-RI/BO chemistry label.
- [x] Added the matching source-load side of the same recovered `get_gons`
  block. The slicer now emits `worker_source_loads`, and production Rust
  exposes `gxtb_get_gons_source_loads` for the three memory operands feeding the
  scalar sequence: `lhs_source` from `[var_38h + var_90h * rax]`, `rhs_source`
  from `[var_c0h + var_98h * rax]`, and `auxiliary_source` from
  `[var_b8h + (r9 + r10) * rax]`. These names match the safe Rust helper inputs
  but remain register-origin evidence until final BO/onsite-RI descriptor
  aliases are assigned.
- [x] Added a safe Rust write boundary for the first recovered `get_gons`
  output block. `GxtbGetGonsOutputViewsMut` and
  `gxtb_get_gons_write_completed_source_fields` copy the two unnormalized fields
  and, for `l>0`, the two normalized fields into explicit caller-owned output
  arrays with shape validation. This ports the reviewed store mechanics while
  keeping final BO/onsite-RI descriptor labels unresolved and caller-owned.
  `gxtb_get_gons_zero_and_write_completed_source_fields` adds the recovered
  wrapper zeroing step before the same stores, so the `l=0` normalized outputs
  remain zero when the worker skips their branch.
- [x] Added the recovered line-1468 `var_4a0h` DSYMM source boundary:
  `gxtb_get_kfock_apply_var4a0_line1468_dsymm_update` applies the default
  `wrap_dsymm(var_4a0h, var_c80h, var_760h)` source update as left/upper,
  `alpha=1`, `beta=0`. The source-setup contract now records `Var4A0` for
  that call, matching the clean x64 C rather than the earlier abbreviated
  report descriptors.
- [x] Added the recovered line-2524 explicit-zero DGEMM source boundary:
  `gxtb_get_kfock_apply_line2524_zero_dgemm_update` applies
  `0.0 * (var_760 * var_4a0) + 0.0 * iStack_c20` through the pure Rust
  `wrap_dgemm` port. This preserves the reviewed descriptor shape and finite
  input validation while keeping the binary-observed zero multiplier explicit.
- [x] Added the typed production source-setup contract
  `gxtb_get_kfock_source_setup_events`, preserving the twelve reviewed x64 finite
  `get_kfock` setup events from the generated report: `dsymm`, three
  `onsite_fx_symv` calls, two direct products, two `dgemm` calls, two
  `daxpy` calls, and the outlined worker fan-in. This is the assembly boundary for wiring the safe
  source-field helpers to the recovered Hadamard clusters. The current
  `get_gons` and `get_gbocorr_3d` decompiles are still wrapper/control-flow
  heavy, so their arithmetic bodies need better slicing before any production
  Rust port.
- [x] Promoted the first source producer before those setup events:
  `gxtb_get_kfock_var4a8_current_column_source` ports the x64
  `var_4a8 -> iStack_800` copy at lines 1487-1495/1510-1512 and preserves the
  one-based `var_798h._4_4_` loop-index convention before the line-1529
  `onsite_fx_symv` call.
- [x] Promoted the second source producer before those setup events:
  `gxtb_get_kfock_var760_diagonal_source` ports the x64
  `var_760 -> iStack_860` copy at lines 1543-1550/1564-1566. The recovered
  descriptor state in the same function fixes `var_708 = 1`, `var_720 = 1`,
  row stride `8`, and column stride `var_710`, reducing the address expression
  to the `var_760[k,k]` diagonal before the line-1582 `onsite_fx_symv` call.
  Final BO/onsite-RI chemistry labels remain explicit until their source
  formulas are pinned.
- [x] Promoted the third source producer before those setup events:
  `gxtb_get_kfock_istack920_row_sum_source` ports the x64
  `iStack_920 -> puVar29 -> iStack_8c0` reduction/copy at lines
  2274-2490. The vectorized pair loop sums `iStack_920` rows into a scratch
  vector and copies it to `iStack_8c0` before the line-2505 `onsite_fx_symv`
  call. The upstream construction of `iStack_920` from the surrounding product
  blocks and final BO/onsite-RI chemistry labels remain explicit.
- [x] Named the recovered upstream `iStack_920` product stores:
  `gxtb_get_kfock_istack920_product_source` ports the reviewed local semantics
  from x64 lines 2084 and 2254 as
  `iStack_920[row,col] = var_760[row,col] * source[row,col]`. The source-setup
  metadata now records `Var4A0` as the recovered RHS descriptor for both
  product events. Its optimized branch stride differs between contiguous and
  strided cases, so production keeps the materialized RHS matrix
  caller-explicit until the BO/onsite-RI labels are pinned by the next
  decompile slice.
- [x] Extended the recovered `Var4A0` descriptor trace beyond the direct product
  stores. The source-setup contract now records `Var4A0` as the line-3211
  DAXPY source descriptor, the line-3220 DSYMM symmetric descriptor, and the
  line-3244 DGEMM RHS descriptor, matching the reviewed `var_4a0h` operands in
  the x64 decompile. This keeps the late BLAS source chain mechanically tied to
  the density/source matrix that still needs final BO/onsite-RI labeling.
- [x] Added the named `Var4A0` late-BLAS numerical boundary:
  `gxtb_get_kfock_apply_var4a0_dsymm_dgemm_segment` applies the recovered
  line-3220 DSYMM and line-3244 DGEMM sequence with the same `var_4a0h`
  descriptor as both the symmetric source and final RHS. This is still
  chemistry-label neutral; it only removes one caller-side ambiguity from the
  decompile-to-Rust `get_kfock` source-field assembly.
- [x] Added the named line-3211 `Var4A0` DAXPY boundary:
  `gxtb_get_kfock_apply_var4a0_line3211_daxpy_update` applies the recovered
  `var_760[:,j] += 0.25 * iStack_520[j] * var_4a0[:,j]` update. This ports the
  reviewed `wrap_daxpy` source-field operation while keeping the downstream
  BO/onsite-RI chemistry label and binary activation separate.
- [x] Added the named line-3283 `Var4A0` DAXPY boundary:
  the source-setup contract now records `Var4A0` for the recovered
  `iStack_670` source descriptor, and
  `gxtb_get_kfock_apply_var4a0_line3283_daxpy_update` applies
  `iStack_628[:,j] += 0.5 * iStack_580[j] * var_4a0[:,j]`. The following
  `0.25 * iStack_5e0` scalar scatter remains its own recovered operation.
- [x] Added the composed line-3283 source update boundary:
  `gxtb_get_kfock_apply_var4a0_line3283_daxpy_and_scatter` applies the
  recovered `Var4A0` DAXPY first and then the explicit-index
  `0.25 * iStack_5e0` scatter. The `iStack_d0` descriptor-index arithmetic is
  still caller-owned, but the reviewed operation order is now encoded in one
  safe Rust boundary.
- [x] Added the recovered single-column onsite-FX source-stage bridge:
  `gxtb_get_kfock_onsite_fx_source_vectors_from_recovered_producers` composes
  the three pinned source producers above with the line-1529/1582/2505
  `onsite_fx_symv` calls, yielding `iStack_520`, `iStack_580`, and
  `iStack_5e0` vectors for the current finite `get_kfock` column. This is
  still upstream of the zero-gated Hadamard branch: `iStack_920` construction,
  BO scalar selectors, and final onsite-RI/BO chemistry labels remain
  explicit.
- [x] Added a larger recovered source-stage boundary:
  `gxtb_get_kfock_recovered_source_stage_from_var4a0` now composes the
  line-1468 `var_4a0h` DSYMM source, explicit `iStack_920 = var_760 *
  source_factor`, and the three onsite-FX source vectors into one ordered safe
  Rust state. The `source_factor` remains caller-owned because the final
  BO/onsite-RI chemistry label is still unresolved; the zero-gated exchange
  branch is not enabled by this wiring.
- [x] Added the recovered pre-worker source state:
  `gxtb_get_kfock_recovered_pre_worker_stage_from_var4a0` extends the source
  stage with the line-2524 `iStack_c20` DGEMM workspace. That workspace is
  still produced as the explicit `0.0 * (var_760 * var_4a0) + 0.0 *
  iStack_c20` binary event, so the reviewed setup order is preserved without
  enabling any unresolved onsite-RI/BO correction contribution.
- [x] Retained the recovered outlined-worker fan-in source vectors:
  `GxtbKfockOnsiteFxInputVectors` and
  `gxtb_get_kfock_onsite_fx_input_vectors_from_recovered_producers` expose the
  pre-`onsite_fx_symv` `iStack_800`, `iStack_860`, and `iStack_8c0` vectors.
  `GxtbKfockRecoveredSourceStage` now carries those inputs next to the
  `iStack_520`, `iStack_580`, and `iStack_5e0` outputs, so line-2541
  `fcn.08016cf2` fan-in can be wired without recomputing descriptor sources.
- [x] Added the typed line-2541 outlined-worker fan-in boundary:
  `GxtbKfockOutlinedWorkerFanIn` and
  `gxtb_get_kfock_outlined_worker_fan_in_from_pre_worker_stage` borrow
  `var_760h`, `iStack_800`, `iStack_860`, and `iStack_8c0` directly from
  `GxtbKfockRecoveredPreWorkerStage` in the hidden stack order recovered from
  x64. This is a descriptor-level call boundary only: paper/SI exchange
  equations whose full binary wiring is not yet proven stay implemented at
  their eventual Rust boundary with explicit named `0.0` prefactors.
- [x] Added the scalar half of that line-2541 call boundary:
  `GxtbKfockOutlinedWorkerCallScalars` records the decompiled
  `var_798h._4_4_` one-based column slot, `var_878h` scale selector, and the
  `var_720h = 1` / `var_728h = 8` descriptor values. The scale follows x64
  lines 1277-1283: one source column selects `0.5`, while two or more source
  columns select `1.0`. `GxtbKfockOutlinedWorkerCallState` now bundles these
  scalars with the borrowed fan-in without executing the unresolved worker
  loop.
- [x] Tightened the line-2541 call-state metadata ownership:
  `GxtbKfockRecoveredSourceStage` now retains both the `var_4a8` source column
  count and the recovered one-based `var_798h._4_4_` column used to build its
  `iStack_800` source. The call-state builder derives `var_878h` and the
  `var_720h`/`var_728h` descriptor scalars from that stage metadata, avoiding a
  possible mismatch between the fan-in vectors and separately supplied loop
  scalars.
- [x] Ported the first non-tail scalar reductions from `fcn.08016cf2`:
  `gxtb_get_kfock_outlined_worker_same_index_source_terms` maps the x64
  same-index loop at `0x1bc55f0..0x1bc563e` into explicit main and secondary
  source terms, and `gxtb_get_kfock_outlined_worker_offdiagonal_source_term`
  maps the off-diagonal loop at `0x1bc5a10..0x1bc5a4b` into the main source
  term consumed by the negative accumulator. These helpers port the reviewed
  scalar arithmetic and finite checks only; descriptor-to-chemistry labels and
  branch activation remain zero-gated until the surrounding worker index
  mapping is complete.
- [x] Pinned the scalar source-input operand roles for that worker. Production
  Rust now exposes `gxtb_get_kfock_outlined_worker_source_operand_roles`, a
  reviewed table that maps every field of
  `GxtbKfockOutlinedWorkerSameIndexSourceInput` and
  `GxtbKfockOutlinedWorkerOffdiagonalSourceInput` to its recovered x64 operand
  expression and evidence address. This is the next descriptor-wiring bridge:
  source expansion can now target named input fields without re-reading raw
  assembly, while the final `var_760h/iStack_800/iStack_860/iStack_8c0`
  aliases and BO/onsite-RI/onsite-FX chemistry labels remain unresolved.
- [x] Extended the host-side `get_kfock` slicer to emit the same
  outlined-worker source operand role table into generated JSON/Markdown
  reports. The extractor preserves x64 addresses and report-line evidence for
  the 21 source-input fields, so production Rust metadata can be checked
  against regenerated decompile output before descriptor aliasing is attempted.
- [x] Composed those source terms through the recovered slot writeback:
  `gxtb_get_kfock_outlined_worker_store_same_index_source_slot` and
  `gxtb_get_kfock_outlined_worker_store_offdiagonal_source_slot` now reduce
  recovered scalar source inputs, apply the pinned accumulator FMA order, and
  write back through the existing tail-store helpers. The only missing layer
  before a full worker loop is the descriptor/index iteration that maps
  `var_760h/iStack_800/iStack_860/iStack_8c0` and `var_720h/var_728h` onto
  these per-slot source inputs and outputs.
- [x] Added the recovered `fcn.08016cf2` tail-index mapper. The x64 tail uses
  raw `%rcx` for the primary loop index, compares it with `%rdi` to select the
  same-index branch, then addresses primary output and diagonal-secondary
  weights as `0x8(%base,%rcx,8)`, which is a Rust element offset of
  `primary_register_index + 1`. The off-diagonal mirror output stores through
  the restored `%r14` cursor at `(%r14)`, so that cursor maps directly to the
  caller-owned mirror slice. Production Rust now exposes this translation as
  `gxtb_get_kfock_outlined_worker_tail_indices` plus a checked writeback
  wrapper, still without assigning unresolved chemistry labels to the worker
  descriptors.
- [x] Ported the next `fcn.08016cf2` iteration boundary: same-index source
  columns now run through the recovered inner loop order
  (`0x1bc55f0..0x1bc564d`) and off-diagonal columns through
  `0x1bc5a10..0x1bc5a54`, accumulating all scalar source terms before exactly
  one recovered tail writeback. The new slice helpers compose the existing
  source-term reducers, accumulator FMAs, recovered tail-index mapping, and
  safe ndarray output writes. They still take caller-expanded scalar source
  inputs, so BO/onsite-RI/onsite-FX descriptor labels remain explicit pending
  the final `var_760h/iStack_800/iStack_860/iStack_8c0` source-to-output
  mapping.
- [x] Added the recovered nested tail-index sequence for the same worker. The
  prologue zeroes `%rcx` for the outer primary loop and `%rdi` for the inner
  compare loop, then the tail increments `%rdi` and the mirror cursor after
  every slot before incrementing `%rcx`. Production Rust exposes this as
  `gxtb_get_kfock_outlined_worker_tail_index_sequence`, with checked
  `slot_count * slot_count` sizing and mirror-cursor overflow handling. This
  gives the eventual full worker a deterministic safe slot order while keeping
  source descriptor chemistry labels separate.
- [x] Added the first full control-flow executor for `fcn.08016cf2`:
  `gxtb_get_kfock_outlined_worker_apply_expanded_source_slots` replays the
  recovered tail sequence, prevalidates that caller-expanded same-index and
  off-diagonal source slots match the recovered branch order, then dispatches
  through the reviewed source-slice reducers and tail writebacks. This removes
  the caller-side loop orchestration from future descriptor wiring while still
  keeping `var_760h/iStack_800/iStack_860/iStack_8c0` source expansion and
  BO/onsite-RI/onsite-FX chemistry labels explicit.
- [x] Added contract-driven Hadamard cluster construction from recovered
  descriptor workspaces. `GxtbKfockHadamardDescriptorSources`,
  `GxtbKfockHadamardScaleInputs`, and
  `gxtb_get_kfock_hadamard_cluster_from_recovered_descriptors` now assemble
  `GxtbKfockHadamardCluster` inputs by walking the reviewed
  `recovered_call_contract` for clusters 1-3. This removes hand-built cluster
  routing at the next `get_kfock` wiring layer while keeping the unresolved
  source producers, scale tensors, and prefactors explicit.
- [x] Added the direct descriptor-to-AO application boundary for those recovered
  clusters: `gxtb_get_kfock_hadamard_cluster_add_from_recovered_descriptors`
  now assembles and applies a reviewed helper cluster in one safe Rust call.
  The default SCC exchange object also exposes `GxtbExchangeTermWeights` with
  SI Sec. 1.15 MFX and SI Sec. 1.16 OFX weights active at `1.0` and the
  recovered `get_kfock` Hadamard branch present as
  `GXTB_EXCHANGE_BINARY_INACTIVE_RECOVERED_KFOCK_HADAMARD_SCALE = 0.0`. This
  keeps the implementation surface visible without silently enabling an
  unresolved source-producer alias chain.
- [x] Tightened that exchange inactive-branch policy at the runtime object:
  `GxtbMfxOfxDenseFock::inactive_exchange_terms()` now exposes the recovered
  `get_kfock` Hadamard clusters with their explicit `0.0` multiplier and
  source-producer reason, and the dense-Fock add/energy methods route through
  the same inactive branch hook. This mirrors the AES/D4S-rev pattern for
  paper/decompile-backed terms that are implemented but not yet binary-wired.
- [x] Added recovered source-alias groups for the later Hadamard clusters.
  `gxtb_get_kfock_hadamard_source_aliases` now records that x64 lines
  2863/2907/2921 compute cluster-2 descriptors `iStack_bc0`, `iStack_b60`,
  and `iStack_b00` from the same current `iStack_d0` slice, while lines
  3102/3112/3144/3152 feed cluster-3 descriptors `iStack_aa0`, `iStack_a40`,
  and `iStack_9e0` from the same current `var_4a8` slice.
  `gxtb_get_kfock_hadamard_descriptor_sources_from_recovered_aliases` turns
  those alias groups into `GxtbKfockHadamardDescriptorSources` without assigning
  final onsite-RI/BO chemistry labels.
- [x] Extended the host-side `get_kfock` slicer so generated JSON/Markdown
  reports emit the same Hadamard source-alias groups. The report now records
  the cluster-2 `iStack_d0` source group and cluster-3 `var_4a8h` source group
  with evidence lines, keeping the production Rust alias helper reproducible
  from regenerated x64 decompile output.
- [x] Composed the recovered Hadamard alias groups through the full finite
  cluster sequence. `gxtb_get_kfock_hadamard_clusters_add_from_recovered_aliases`
  now applies clusters 1, 2, and 3 in the x64 order from the alias inputs and
  reviewed call contracts. This removes another caller-side orchestration layer
  from the zero-gated recovered `get_kfock` branch while keeping the
  source-producer chemistry labels and binary activation unresolved. The helper
  now prevalidates all three recovered clusters before mutating the AO target,
  so missing late aliases such as cluster-3 `var_4a8` cannot leave a partially
  written exchange correction.
- [x] Split the recovered Hadamard alias sequence by per-cluster scale/tensor
  sources. `GxtbKfockHadamardClusterScaleSet` and
  `gxtb_get_kfock_hadamard_clusters_add_from_recovered_aliases_with_cluster_scales`
  now let clusters 1, 2, and 3 use distinct shell, atom, onsite-FX, and
  onsite-RI scale views, matching the x64 hidden-object evidence that the
  later clusters do not all read the same exchange-object slots. The older
  shared-scale helper delegates through this path for compatibility, and the
  branch remains under
  `GXTB_EXCHANGE_BINARY_INACTIVE_RECOVERED_KFOCK_HADAMARD_SCALE = 0.0` until
  the source-producer chain is binary-wired.
- [x] Pinned the exact x64 object expressions for each recovered Hadamard
  helper call. `GxtbKfockRecoveredCallContract` now carries both
  `evidence_line` and `object_expression`, distinguishing cluster-1 primary
  object reads (`iVar43`/`iVar47`) from cluster-2 (`iStack_d0`, `iVar55`,
  `iVar23`) and cluster-3 (`iVar53`, `iStack_3c0`, `iVar28`) scale/tensor
  sources. `scripts/extract_gxtb_get_kfock_slices.py` regenerates the same
  object-expression field into `get_kfock_call_slices.json` and Markdown, so
  later source-producer wiring can be checked mechanically instead of inferred
  from coarse slots like `0x1a0` or `0x290`.
- [x] Added a checked scale-source label boundary for recovered Hadamard
  cluster execution. `GxtbKfockHadamardScaleSourceLabels`,
  `gxtb_get_kfock_hadamard_recovered_scale_source_labels`, and
  `gxtb_get_kfock_hadamard_clusters_add_from_recovered_aliases_with_labeled_cluster_scales`
  let the next source-producer layer declare the x64 object expression used for
  each shell/atom/onsite-FX/onsite-RI scale view and reject mismatches before
  AO writeback. This keeps the zero-gated branch auditable while preserving the
  current binary-inactive multiplier.
- [x] Added `docs/gxtb-exchange-decision-log.md` as the durable exchange
  decision log requested for avoiding repeated reinterpretation. The log's
  Hadamard anchor table is checked by
  `get_kfock_exchange_decision_log_matches_recovered_hadamard_contracts`, which
  compares it against `GxtbKfockRecoveredCallContract` evidence lines and object
  expressions, including the special cluster-3 `iVar28` onsite-RI source.
- [x] Added the first pre-worker-to-Hadamard alias bridge:
  `gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage` derives only
  cluster-1 `var_760` from `GxtbKfockRecoveredPreWorkerStage` and requires
  explicit shape-checked cluster-2 current `iStack_d0` plus cluster-3 current
  `var_4a8` matrices. This prevents future wiring from guessing the late source
  producer loop while still reducing one recovered source-stage boundary.
- [x] Added the recovered late-source descriptor selectors for those Hadamard
  aliases. `gxtb_get_kfock_hadamard_cluster2_current_i_stack_d0_view` ports the
  x64 line-2863/2907/2921 `(outer_index - lower_bound) * stride + base`
  selection, and `gxtb_get_kfock_hadamard_cluster3_current_var4a8_view` ports
  the line-3102/3112/3144/3152 `(one_based_column - 1) * stride + base`
  selection. Both return safe ndarray views over caller-owned flat data, and
  `gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage_and_current_source_descriptors`
  composes those views with the existing pre-worker alias shape check. The next
  missing layer is the producer of the flat current-source data, not the
  descriptor pointer arithmetic.
- [x] Ported the first flat current-source producer after cluster 2:
  `gxtb_get_kfock_apply_cluster2_post_hadamard_copy_and_zero` copies
  `iStack_920` into the selected current `iStack_d0` source view using the same
  recovered descriptor arithmetic, then zeroes `iStack_920` as in the following
  x64 loop. The helper validates shape and finite source values before any
  mutation, so rejected copies cannot erase the scratch source. The host slicer
  now emits this as `post_hadamard_source_updates` in
  `tmp/decomp/revng/prescf/rizin_exchange/reports/get_kfock_call_slices.*`.
- [x] Ported the x64 line-3297 scalar scatter descriptor-index formula.
  `gxtb_get_kfock_line_3297_scatter_indices` now evaluates the checked element
  index from lines 3286-3297: outer descriptor stride from the current
  `var_798h` index, incremented loop slot for the column descriptor, old loop
  slot for the diagonal descriptor, and the explicit `+8` byte offset as a
  `+1` element offset. The existing quarter-scatter add consumes those indices,
  so the numerical FMA path is wired without assigning a premature chemistry
  label to the recovered target slice.
- [x] Composed the recovered post-cluster3 `var_4a0h` source-update sequence.
  `gxtb_get_kfock_apply_cluster3_post_hadamard_var4a0_sequence` now applies
  the x64 order directly: line-3211 DAXPY into `var_760`, line-3220/3244
  DSYMM/DGEMM using `var_4a0h` as the shared source, and line-3283 DAXPY plus
  line-3297 scalar scatter. The helper returns both the line-3211 intermediate
  and the line-3220 overwritten `var_760` state, making the recovered `beta=0`
  overwrite explicit for later parity debugging.
- [x] Promoted the `fcn.08016cf2` source-worker hidden stack descriptors into
  typed metadata. The generated `get_kfock` report now records the full line
  2541 descriptor set (`var_760h`, `iStack_800`, `iStack_860`, `iStack_8c0`,
  `var_798h`, `var_878h`, `var_720h`, `var_728h`, plus the object/context
  descriptors), and production Rust exposes
  `gxtb_get_kfock_outlined_worker_flow()`: inputs are
  `var_760h/iStack_800/iStack_860/iStack_8c0`, `var_798h+4` is the loop index,
  `var_878h` is the recovered scale selector, and outputs are
  `var_720h/var_760h/var_728h`. This is descriptor-level wiring evidence for
  the next numerical `fcn.08016cf2` slice; chemistry labels remain pending.
- [x] Added a lossless typed view of the same line-2541 serial hidden-stack
  contract as `gxtb_get_kfock_outlined_worker_serial_hidden_stack_roles()`.
  The role table classifies the four fan-in descriptors, the `var_798h+4`
  loop-index slot, the `var_878h` scale slot, and the three output descriptors
  while preserving the raw stack offsets/expressions from
  `gxtb_get_kfock_source_setup_events()`. This prevents later BO/onsite-RI/
  onsite-FX work from silently reordering the worker-call boundary; final
  chemistry labels still require the body source-slice mapping plus parity
  fixtures.
- [x] Extended the decompile slicer and production Rust with
  `fcn.08016cf2` entry-prologue load roles. The generated report now emits
  `outlined_worker_entry_load_roles`, and
  `gxtb_get_kfock_outlined_worker_entry_load_roles()` mirrors the 13 reviewed
  loads: five explicit caller descriptors (`var_798h`, `var_4b0h`,
  `var_4b8h`, `iStack_d0`, `var_4a8h`) plus eight hidden stack loads through
  `0x10(%rbx)..0x48(%rbx)`. `var_728h` remains caller-hidden evidence only at
  this point; it must not be wired to a worker-body output cursor until a
  later slice proves where it enters the callee.
- [x] Added tail-slot seed roles for `fcn.08016cf2`. The slicer now emits
  `outlined_worker_tail_slot_seed_roles`, and production Rust exposes
  `gxtb_get_kfock_outlined_worker_tail_slot_seed_roles()`. The proven output
  cursor and weight seeds are descriptor-ancestry-limited:
  `primary_output_base`, `mirror_output_cursor`,
  `diagonal_secondary_weight_base`, `primary_weight_cursor`, and
  `mirror_weight_base` derive from `iStack_d0` descriptor arithmetic. The two
  weight bases are still mixed pointer arithmetic, not BO, onsite-RI,
  onsite-FX, or other chemistry labels. `var_728h` remains absent from proven
  tail seed sources, so it is still not a valid chemistry or output-cursor
  label.
- [x] Resolved pseudo `fcn.08016cf2` to actual x64 address
  `0x1bc4bf2` by anchoring pseudo return `0x80150ca` to the real DGEMM return
  `0x1bc2fca`, dumped the bounded worker body under
  `tmp/decomp/revng/prescf/rizin_exchange/helpers/`, and extended the slicer
  report with the first output-store semantics. The tail at
  `0x1bc64f3..0x1bc6540` now maps to safe Rust as:
  diagonal `primary += primary_weight * main_accumulator
  + diagonal_secondary_weight * secondary_accumulator`, with the secondary term
  preserving the recovered fused operation, and off-diagonal
  `primary += primary_weight * main_accumulator;
  mirror += mirror_weight * main_accumulator`. Production Rust exposes this as
  `gxtb_get_kfock_outlined_worker_store_pair()` plus pinned evidence in
  `gxtb_get_kfock_outlined_worker_semantic_operations()`. This is output
  assembly for the dense MFX/OFX SI Eqs. 150-156 boundary; it is not yet a
  complete chemistry-labeled Fock contribution.
- [x] Captured the second post-cluster3 `get_kfock` outlined-worker caller
  boundary. The regenerated slicer report now emits `Post-Cluster3 Worker Call`
  for `fcn.0801667b`: serial line 3309 passes `var_798h`, `var_4b8h`,
  `iStack_d0`, raw scalar states `auVar69._0_8_`/`auVar70._0_8_`, and the
  `(int64_t)&var_798h + 4` loop-index slot; the OpenMP fork line 3317 passes
  `var_4b8h`, `iStack_d0`, and `var_878h` with four fork arguments. Production
  Rust exposes this as
  `gxtb_get_kfock_post_cluster3_worker_call_contract()`. This is a caller
  contract only; do not assign final chemistry labels until the
  `fcn.0801667b` body is sliced.
- [x] Sliced and ported the first `fcn.0801667b` body math. The actual x64 body
  starts at `0x1bc457b`; the hot block is bounded by the existing
  `fcn.08016cf2` entry at `0x1bc4bf2`, with cold remainder jumps at
  `0x1bc71b8..0x1bc71db`. The local ignored decompile artifacts are
  `tmp/decomp/revng/prescf/rizin_exchange/helpers/fcn.0801667b_get_kfock_post_cluster3_worker_body.asm`
  and `.rz-ghidra.c`. The tracked slicer now reduces the body to
  `post_cluster3_worker_scale_setup`,
  `post_cluster3_worker_diagonal_scale`,
  `post_cluster3_worker_symmetric_scalar_pair`, and
  `post_cluster3_worker_symmetric_vector_pair`. Production Rust exposes the
  matching safe helpers as `gxtb_get_kfock_post_cluster3_worker_scales()`,
  `gxtb_get_kfock_post_cluster3_worker_apply_diagonal_scale()`, and
  `gxtb_get_kfock_post_cluster3_worker_symmetric_pair_value()`: diagonal slots
  use `-0.5 * worker_scale`, and symmetric pair slots store
  `-0.25 * worker_scale * (left + right)` to both sides.
- [x] Added the first descriptor-view application boundary for `fcn.0801667b`.
  `gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update()` applies
  the recovered diagonal/pair math to an explicit square ndarray view that the
  caller has already selected from the `arg4` descriptor and fixed `arg6`
  loop-index slot. The helper prevalidates shape and finiteness before
  mutation; it does not yet recover or own the descriptor pointer arithmetic.
- [x] Added the first explicit-field selector for the `fcn.0801667b` current
  `arg4` slice. `GxtbKfockPostCluster3WorkerSliceDescriptorInput` and
  `gxtb_get_kfock_post_cluster3_worker_current_slice_view_mut()` select a
  square mutable ndarray view with
  `(fixed_index - fixed_lower_bound) * fixed_stride` relative to the caller data
  slice, then leave row/col strides explicit. The raw Fortran descriptor field
  extraction remains outside this helper and is still a decompile/parity target.
- [x] Lowered the first reviewed x64 descriptor fields for the same
  `fcn.0801667b` slice into safe Rust. The slicer now emits
  `post_cluster3_worker_current_slice_descriptor_fields` for field reads
  `arg4+0x400` (second-dimension byte stride), `arg4+0x418`
  (fixed-dimension byte stride), `arg4+0x420` (fixed lower bound), and
  `arg4+0x3b0` (data base represented by the caller slice). Production Rust
  exposes `GxtbKfockPostCluster3WorkerX64DescriptorFields`,
  `gxtb_get_kfock_post_cluster3_worker_current_slice_descriptor_from_x64_fields()`,
  and `gxtb_get_kfock_post_cluster3_worker_update_from_x64_descriptor_fields()`.
  This composes x64 field lowering, current-slice selection, and the recovered
  symmetric update, but it is not a generic raw-memory descriptor parser and it
  does not yet recover the full optimized row-loop cursor lattice.
- [x] Added the first density/overlap source-producer bridge for finite
  `get_kfock`. `gxtb_get_kfock_recovered_source_stage_from_density_overlap_spin_slice()`
  and `gxtb_get_kfock_recovered_pre_worker_stage_from_density_overlap_spin_slice()`
  encode the runtime/decompile role mapping `density -> var_4a8/var_c80` and
  `overlap -> var_4a0` without enabling the zero-gated Hadamard branch. The
  bridge intentionally still requires an explicit `iStack_920` source factor;
  the next implementation slice must recover that factor's BO/onsite-RI source
  from the decompiled worker/cached descriptors before full water cache parity
  can be unignored.
- [x] Lowered the `iStack_920` source-factor descriptor for that bridge into
  safe Rust. `GxtbKfockSourceFactorDescriptorInput`,
  `gxtb_get_kfock_istack920_source_factor_view()`, and
  `gxtb_get_kfock_istack920_product_source_from_factor_descriptor()` select the
  x64 line-2084/2254 RHS source block by base offset plus row/column strides,
  then feed it through the existing finite-checked product
  `iStack_920 = var_760 * source_factor`. The density/overlap source-stage and
  pre-worker wrappers now accept this descriptor-selected source factor, so the
  next slice can recover the actual source backing data/BO label instead of
  re-solving the descriptor layout.
- [x] Promoted the recovered `var_4a0h` RHS backing for the same product
  blocks. The reviewed x64 C loads the source cursor from `var_4a0h` data and
  strides before the `iStack_920` stores, so
  `gxtb_get_kfock_recovered_source_stage_with_var4a0_source_factor()` and
  `gxtb_get_kfock_recovered_pre_worker_stage_with_var4a0_source_factor()`
  compose the already verified source/pre-worker stages with `var_4a0` as the
  product RHS. This removes another caller-owned matrix from the recovered
  setup path, but the final BO/onsite-RI label and nonzero branch activation
  are still future parity work.
- [x] Anchored the recovered finite `get_kfock` Hadamard literal prefactors.
  `gxtb_get_kfock_hadamard_recovered_literal_prefactors()` records the x64
  `__NLITPACK` values read from `src_tblite_exchange_fock.f90.o`: shell `1.0`,
  cluster-1 atom `-4.0`, onsite-FX `0.5`, onsite-RI `-2.0`, plus the
  cluster-1 onsite-FX integer auxiliary selector `-1`. The new
  `GxtbKfockHadamardScaleViews` boundary and
  `GxtbKfockHadamardClusterScaleSet::from_recovered_literal_prefactors()`
  attach those literals to per-cluster scale/tensor views, replacing arbitrary
  caller-side prefactors without turning on the still-unwired recovered
  Hadamard contribution.
- [x] Added the first table-backed cluster-1 scale-field bridge.
  `GxtbKfockCluster1ScaleFields::from_gxtb_tables()` now owns the known
  primary exchange-object scale slots: BO atom-pair damping `0x350`,
  onsite-FX tensor `0x1a0`, and onsite-RI tensor `0x290`. The bridge can build
  cluster-1 `GxtbKfockHadamardScaleInputs` with recovered literal prefactors,
  but it requires the shell-scale arg4 slot `0x140` as an explicit
  shape-checked input. A follow-up `fcn.08031839` slice corrected the earlier
  coarse wording: `iVar47 + 0x4c` is the shell-helper visible arg1 extent
  descriptor, while the real shell-pair scale is loaded from visible arg4
  (`iStack_d0 + 0x140` for clusters 1 and 3, `iVar55 + 0x140` for cluster 2).
  This moves real BO/onsite-RI scale data toward the recovered Hadamard path
  without guessing the remaining current shell-scale descriptor backing.
- [x] Lowered the shell-helper arg4 scale descriptor arithmetic into safe Rust.
  `GxtbKfockShellScaleArg4DescriptorInput` and
  `gxtb_get_kfock_shell_scale_arg4_view()` select the `nsh x nsh` shell-pair
  scale view used by `fcn.08031839` as
  `base + outer_stride * outer_shell + inner_stride * inner_shell`, with the
  x64 field roles traced to arg4 field 10 for the outer stride and field 7 for
  the inner stride. This is a view-selection boundary only; backing data for
  `iStack_d0 + 0x140` / `iVar55 + 0x140` remains a source-producer parity
  target.
- [ ] Complete binary exchange parity: recover onsite-RI/BO correction fields
  from `get_kfock`, including the BO scalar-vector/source fields for the
  Hadamard helpers, periodic `get_gbocorr_3d`; unignore the water `get_kfock`
  cache fixture, and compare the full finite-branch dense exchange cache. The
  ignored water call-2 test currently shows the default MFX+OFX branch is short
  by `3.8528565368477485e-1 Eh` at AO `(0,0)`, so the next slice must map
  density/overlap/basis into the recovered `get_kfock` source descriptors
  rather than retuning MFX/OFX.
- [x] D4S-rev table-backed model path and tblite constructor.
- [ ] Wire D4S-rev into the public g-xTB calculator with recovered damping
  parameters and molecule-level parity fixtures against the binary/exported
  charge state. The internal prepared SCF runtime and public finite
  `CalculatorBuilder::gxtb` classical-energy path now both evaluate the
  binary-wired D4S-rev object; the remaining work is the end-to-end molecule
  parity layer against exported binary charges/energies.
- [x] SCF dense Fock contribution plumbing.
- [x] Prepared pre-SCF one-electron matrix hook into SCF geometry: when a
  `GxtbPreparedPreScfComponents` bundle is installed, `PreparedSinglepointScfState`
  validates atom numbers, internal CN, and H0 q-vSZP AO layout, then uses
  `H_EHT + H_ACP` for `ScfGeometryCache::h0_matrix`.
- [x] Finite g-xTB singlepoint runtime preparation now builds that bundle from
  `GxtbModel` with `Structure::total_charge`, installs it into the prepared SCF
  state, and rejects basis/layout drift through the same runtime validation.
- [x] Finite g-xTB classical pre-SCF energy now comes from the prepared
  `E_incr` atomwise vector plus charge-dependent g-xTB repulsion atomwise
  vector. This explicitly bypasses generic GFN-style repulsion and non-SC D4
  placeholders for g-xTB.
- [x] Public finite g-xTB classical components are named and fixture-pinned:
  atomic increment matches the printed water binary core increment, repulsion
  matches the finite prepared pre-SCF charge state, and the cached
  `repulsion_energy.json` target remains documented as a later isolated
  `get_energy` charge-state fixture. Do not reuse that fixture as the pre-SCF
  scalar; wire it through the SCF `wfn%qat` potential/energy path instead.
- [x] g-xTB SCF charge-state repulsion is wired through the prepared runtime:
  `PreparedSinglepointScfState` installs `GxtbModel`/cache, the SCC potential
  update adds `repulsion_charge_potential_from_pre_scf_state_with_charges` from
  current `wfn%qat`. The matching decompiled `repulsion_energy` scalar remains
  available through isolated fixtures and `TB_DEBUG_ENERGY`, but the public
  molecule SCF energy excludes it because the cached g-xTB binary stdout does
  not add that scalar to printed electronic/total energies. Singlepoint
  pre-SCF energy also excludes the prepared EEQBC repulsion scalar, so final
  energies do not count either diagnostic pre-SCF or live SCC repulsion
  scalars.
- [x] Finite `CalculatorBuilder::gxtb` runnable integration. The public builder
  uses `gxtb` naming, lowers the H0-adapted q-vSZP basis through the prepared
  substrate, computes public classical energy from prepared g-xTB components,
  auto-enables the open-shell spin-channel request when the structure requests
  unpaired electrons (`num_unpaired > 0`), and runs a one-iteration prepared SCF
  smoke test. The water-cation fixture now gates the public/direct constructor
  boundary against the cached `--chrg 1 --uhf 1` binary input and checks the
  resulting valence alpha/beta split.
- [x] Broadened open-shell public-fixture coverage with a neutral hydroxyl
  radical binary cache generated by `scripts/generate_gxtb_reference_fixtures.py`.
  The Rust gate pins total/electronic energy, Mulliken charges, shell
  populations, shell magnetizations, WBO, shell-population charge
  reconstruction, magnetization conservation, and the public/direct g-xTB
  spin-channel boundary for `--chrg 0 --uhf 1`.
- [ ] End-to-end finite g-xTB molecule parity hardening for public calculator
  runs: broaden charged/spin fixtures, unignore complete `get_kfock` parity,
  compare full final energy/component output against the binary, and keep
  periodic/gradient paths disabled until their explicit-image derivative
  plumbing exists.

## Architecture Notes

- Paper/SI terms that are easier to implement directly than to recover from the
  binary should be implemented in equation-shaped Rust first. If the closed
  binary has not enabled or wired that term yet, keep the branch present but
  multiply it by an explicitly named `0.0` prefactor and document the reason at
  the wiring point. This keeps the full theory visible for debugging while
  preserving binary-parity fixtures until decompile or fixture evidence turns
  the prefactor on.
- Dense exchange follows the same rule: SI-level MFX/OFX equations should stay
  visible at the dense-Fock boundary, while decompile-only `get_kfock` worker
  slices are kept as source/output assembly helpers until enough binary evidence
  exists to assign final chemistry labels and enable a nonzero contribution.
- The current GFN `EffectiveRepulsion` path is not a valid g-xTB integration point
  because it receives only `Structure`. g-xTB repulsion needs the current
  charge-state vector and g-xTB CN every time the cache is updated.
- `crates/tblite/src/xtb/gxtb.rs` is the first model-level wiring point. It owns a
  fixed atom map, validates explicit g-xTB runtime inputs, and calls the safe
  `repulsion::gxtb` implementation.
- `InteractionType` remains useful for atom/shell potential components, but Fock
  exchange will need a dense Fock contribution hook in the SCF loop.
- The detailed component/dependency map is in
  `docs/superpowers/specs/2026-06-10-gxtb-architecture.md`.
