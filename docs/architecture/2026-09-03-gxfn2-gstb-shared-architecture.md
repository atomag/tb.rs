# GXFN2/GSTB shared architecture review

Code checkpoint reviewed: `14ce9f20a9a75df6edc790b086c643a771319f67`

## Executive finding

The current source tree mixes three independent axes: theory, SCF phase, and execution backend. Model-specific WebGPU code appears below generic SCF/WebGPU modules, while model preparation and host orchestration remain below xTB model modules. This produces reverse dependencies, duplicate state packing, and policy branches spread across the driver, hooks, and GPU session code.

The target organization is model-first for equations and data ownership, backend-first for reusable numerical machinery, and SCF-first only for backend-neutral iteration control.

## Observed inventory

- Model-related Rust/WGSL files found: **231**.
- Model-specific WebGPU files located under generic SCF paths: **57**.
- Model-related cross-boundary source references sampled: **214**.
- Repeated item names across model-related files: **276**; these require semantic review before consolidation.

### Model-specific GPU code under generic SCF ownership

- `crates/tb/src/scf/f32_native/gxtb_acp.rs` (149 lines)
- `crates/tb/src/scf/f32_native/gxtb_acp_pipeline.rs` (239 lines)
- `crates/tb/src/scf/f32_native/gxtb_charge.rs` (252 lines)
- `crates/tb/src/scf/f32_native/gxtb_diatomic.rs` (312 lines)
- `crates/tb/src/scf/f32_native/gxtb_eht.rs` (163 lines)
- `crates/tb/src/scf/f32_native/gxtb_h0.rs` (106 lines)
- `crates/tb/src/scf/f32_native/gxtb_h0_pipeline.rs` (302 lines)
- `crates/tb/src/scf/f32_native/gxtb_h1.rs` (141 lines)
- `crates/tb/src/scf/f32_native/gxtb_h1_field.rs` (112 lines)
- `crates/tb/src/scf/f32_native/gxtb_multipole.rs` (430 lines)
- `crates/tb/src/scf/f32_native/gxtb_one_electron.rs` (62 lines)
- `crates/tb/src/scf/f32_native/gxtb_pair.rs` (598 lines)
- `crates/tb/src/scf/f32_native/gxtb_prepared.rs` (709 lines)
- `crates/tb/src/scf/f32_native/gxtb_qvszp.rs` (218 lines)
- `crates/tb/src/scf/f32_native/gxtb_scf.rs` (377 lines)
- `crates/tb/src/scf/f32_native/gxtb_theory.rs` (111 lines)
- `crates/tb/src/scf/f32_native/tests/gxtb_acp.rs` (266 lines)
- `crates/tb/src/scf/f32_native/tests/gxtb_acp_pipeline.rs` (296 lines)
- `crates/tb/src/scf/f32_native/tests/gxtb_charge_pair.rs` (822 lines)
- `crates/tb/src/scf/f32_native/tests/gxtb_diatomic.rs` (228 lines)
- `crates/tb/src/scf/f32_native/tests/gxtb_eht.rs` (349 lines)
- `crates/tb/src/scf/f32_native/tests/gxtb_h0.rs` (199 lines)
- `crates/tb/src/scf/f32_native/tests/gxtb_h0_pipeline.rs` (294 lines)
- `crates/tb/src/scf/f32_native/tests/gxtb_h1.rs` (256 lines)
- `crates/tb/src/scf/f32_native/tests/gxtb_h1_field.rs` (220 lines)
- `crates/tb/src/scf/f32_native/tests/gxtb_multipole.rs` (236 lines)
- `crates/tb/src/scf/f32_native/tests/gxtb_one_electron.rs` (123 lines)
- `crates/tb/src/scf/f32_native/tests/gxtb_prepared.rs` (1114 lines)
- `crates/tb/src/scf/f32_native/tests/gxtb_qvszp.rs` (272 lines)
- `crates/tb/src/scf/f32_native/tests/gxtb_scf.rs` (1661 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_acp.rs` (121 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_acp_pipeline.rs` (403 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_charge.rs` (313 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_diatomic.rs` (131 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_eht.rs` (136 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_fused.rs` (1068 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_h0.rs` (126 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_h0_pipeline.rs` (478 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_h1.rs` (89 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_h1_field.rs` (100 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_kfock.rs` (1549 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_mulliken.rs` (348 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_multipole.rs` (180 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_one_electron.rs` (49 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_pair.rs` (728 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_potential.rs` (867 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_prepared.rs` (386 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_qvszp.rs` (162 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_resident_d4.rs` (318 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_resident_fock.rs` (702 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_resident_repulsion.rs` (338 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_resident_scf.rs` (2403 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_scf.rs` (757 lines)
- `crates/tb/src/scf/f32_native/webgpu/gxtb_theory.rs` (141 lines)
- `crates/tb/src/xtb/gxtb/scf/hooks.rs` (842 lines)
- `crates/tb/src/xtb/gxtb/scf/mod.rs` (8 lines)
- `crates/tb/src/xtb/gxtb/scf/webgpu.rs` (883 lines)

## Ownership rule

A source file belongs to a theory module when changing the theory changes its equations, parameters, term ordering, or state semantics. A source file belongs to a backend module when it implements reusable matrix, reduction, buffer, synchronization, or telemetry machinery independent of the theory. A source file belongs to SCF control when it owns iteration state, convergence decisions, occupations, DIIS policy, or accepted-state selection independent of a specific Hamiltonian.

## Shared contracts

The following contracts should be shared between GXFN2 and GSTB:

1. `BasisLayout`: AO, shell, and atom dimensions; AO-to-shell and shell-to-atom maps; shell AO ranges; pair topology.
2. `ScfControl`: maximum cycles, convergence thresholds, released latches, numerical status, and accepted-state rules.
3. `EnergyComponents`: named energy ownership with one total-energy reduction contract.
4. `MultipoleShape` and component ordering: shell charges, atom charges, dipoles, and quadrupoles.
5. `TheoryCapabilities`: supported execution backends and feature envelope.
6. `TermSet`: active physical terms and their data dependencies.
7. CPU/WebGPU parity fixtures and terminal result reconstruction contracts.

Backend storage should remain separate. CPU arrays and WebGPU buffers have different lifetimes and synchronization semantics; forcing them through one storage abstraction would add indirection and obscure ownership.

## Trait boundary

Use one semantic theory trait and separate execution traits:

```rust
pub(crate) trait Theory {
    type Parameters;
    type PreparedCommon;
    const ID: TheoryId;
    const TERMS: TermSet;
}

pub(crate) trait CpuTheory: Theory {
    type PreparedCpu;
    fn prepare_cpu(/* ... */) -> Result<Self::PreparedCpu>;
}

pub(crate) trait WebGpuTheory: Theory {
    type PreparedWebGpu;
    fn prepare_webgpu(/* ... */) -> Result<Self::PreparedWebGpu>;
}
```

GXFN2 implements `CpuTheory` and `WebGpuTheory`. GSTB implements `WebGpuTheory` only. This makes the backend capability explicit at compile time and removes placeholder CPU implementations for a GPU-only theory.

## Target module layout

```text
crates/tb/src/xtb/
├── shared/
│   ├── basis_layout.rs
│   ├── capabilities.rs
│   ├── convergence.rs
│   ├── energy.rs
│   ├── multipoles.rs
│   └── terms.rs
├── gxfn2/
│   ├── theory.rs
│   ├── parameters.rs
│   ├── prepare.rs
│   └── backend/
│       ├── cpu/
│       └── webgpu/
└── gstb/
    ├── theory.rs
    ├── parameters.rs
    ├── prepare.rs
    └── backend/
        └── webgpu/

crates/tb/src/scf/
├── control/
│   ├── convergence.rs
│   ├── diis.rs
│   ├── occupations.rs
│   └── state_machine.rs
└── backend/
    ├── cpu/
    │   ├── eigensolver.rs
    │   └── matrix.rs
    └── webgpu/
        ├── context.rs
        ├── buffer.rs
        ├── readback.rs
        ├── telemetry.rs
        ├── reduction.rs
        ├── matrix.rs
        ├── diis.rs
        └── eigensolver.rs
```

Model-specific WGSL belongs beside the corresponding theory backend. Generic WGSL matrix/reduction/DIIS/eigensolver kernels remain in `scf/backend/webgpu`.

## Shared SCF cycle contract

Both theories should expose the same logical cycle graph:

```text
density
  -> Mulliken/multipoles
  -> model potentials and scalar energies
  -> base Fock
  -> model exchange/corrections
  -> full Fock
  -> DIIS
  -> eigensolve and occupations
  -> density and energy-weighted density
  -> convergence decision
```

The graph is shared as a dependency contract. CPU executes it immediately. WebGPU encodes it into command passes. Hot-loop dispatch remains statically selected before the first SCF cycle; no trait objects are required in the recurrence.

## Migration phases

### Phase 1 — ownership-only moves
Move model-specific `gxtb`/GSTB Rust and WGSL files out of generic `scf/f32_native/webgpu` paths. Preserve module identity with compatibility re-exports or `#[path]` during this phase. Require release binary or paired timing equivalence.

### Phase 2 — shared semantic contracts
Extract basis layout, term identifiers, energy accounting, multipole ordering, convergence criteria, and backend capability types. Wire existing code through compatibility aliases, then remove duplicate definitions.

### Phase 3 — backend split
Rename generic WebGPU infrastructure around reusable responsibilities: device/context, buffer lifetime, staging/readback, telemetry, reductions, matrix kernels, DIIS, and eigensolver. Keep theory kernels in model modules.

### Phase 4 — typed theory preparation
Create `PreparedCommon`, `PreparedCpu`, and `PreparedWebGpu` per theory. Geometry-static data is built once. SCF-dynamic data is represented once per backend. Eliminate repeated AO/shell/atom packing and overlap conversion.

### Phase 5 — shared SCF control
Use one Rust convergence specification and one backend-neutral observation record. Validate GPU control kernels against the same deterministic CPU trace.

### Phase 6 — remove compatibility debt
Delete old re-exports, path shims, model branches in generic WebGPU code, unused hook methods, and duplicate policy resolution after all callers migrate.

## Dependency constraints

```text
scf::control              -> xtb::shared contracts only
scf::backend::{cpu,gpu}   -> scf::control + xtb::shared
xtb::{gxfn2,gstb}         -> xtb::shared + selected backend primitives
public calculator API     -> model facade + execution policy
```

Forbidden directions after migration: generic SCF backend importing a concrete theory; GXFN2 importing GSTB implementation modules; GSTB importing GXFN2 implementation modules; GPU-only GSTB exposing dummy CPU implementations.

## Performance and correctness gates

Every structural phase must preserve:

\[
|E_{\mathrm{candidate}}-E_{\mathrm{reference}}| \le 2\times10^{-5}\ E_{\mathrm h},
\qquad N_{\mathrm{SCF,candidate}}=N_{\mathrm{SCF,reference}}.
\]

For 66, 132, 198, 264, 330, and 396 AOs, use balanced paired runs and require:

\[
\operatorname{median}\!\left(t_{\mathrm{candidate}}/t_{\mathrm{reference}}\right) \le 1.005,
\]

with nonincreasing submissions, dispatches, waits, uploads, and readbacks unless a separately measured wall-time benefit justifies the change. Peak RSS should remain within the established 5% envelope. Ownership-only moves should ideally produce identical optimized machine code after path/debug metadata is excluded.

## Concrete first implementation slice

1. Move only model-specific GPU source files to the model backend directory while preserving current module paths.
2. Add `xtb::shared::{BasisLayout, TheoryCapabilities, TermSet}` by moving existing definitions, with compatibility re-exports.
3. Move model-specific execution-policy resolution out of generic `scf::types` into the model facade.
4. Add architecture tests that reject new concrete-theory imports from generic backend modules.
5. Run the complete WebGPU library suite and the six-size no-regression tournament before removing any compatibility shim.

## Cross-boundary reference sample

- `crates/tb/src/audit.rs:7` — `pub use crate::xtb::gxtb::audit::fixed_density::{`
- `crates/tb/src/audit.rs:10` — `pub use crate::xtb::gxtb::audit::replay::{`
- `crates/tb/src/audit.rs:13` — `pub use crate::xtb::gxtb::model::GxtbClassicalEnergyComponents;`
- `crates/tb/src/audit.rs:16` — `pub use crate::xtb::gxtb::audit::binary::*;`
- `crates/tb/src/audit.rs:20` — `pub use crate::xtb::gxtb::audit::exchange_recovery::*;`
- `crates/tb/src/coulomb/shell.rs:2619` — `use crate::xtb::gfn2_coulomb_data::{GFN2_HUBBARD_PARAMETER, GFN2_SHELL_HUBBARD_DELTA};`
- `crates/tb/src/coulomb/multipole.rs:110` — `use crate::xtb::gfn2_coulomb_data::{`
- `crates/tb/src/repulsion/effective.rs:37` — `pub use crate::xtb::gfn2::adapters::{gfn2_rep_alpha, gfn2_rep_zeff, gfn2_repulsion_parameters};`
- `crates/tb/src/repulsion/effective.rs:610` — `use crate::xtb::gfn2::adapters::{GFN2_REP_ALPHA, GFN2_REP_ZEFF};`
- `crates/tb/src/scf/shell_coulomb.rs:3` — `pub use crate::xtb::gfn2::shell_coulomb::{shell_coulomb_energy, shell_coulomb_potential};`
- `crates/tb/src/scf/runtime.rs:18` — `use crate::xtb::gfn2::adapters::build_gfn2_third_order_interaction;`
- `crates/tb/src/scf/runtime.rs:19` — `use crate::xtb::gxtb::charge::Expansion;`
- `crates/tb/src/scf/runtime.rs:20` — `use crate::xtb::gxtb::exchange::Fock as ExchangeFock;`
- `crates/tb/src/scf/runtime.rs:21` — `use crate::xtb::gxtb::multipole::Electrostatics;`
- `crates/tb/src/scf/runtime.rs:22` — `use crate::xtb::gxtb::scf::RuntimeCache;`
- `crates/tb/src/scf/runtime.rs:23` — `use crate::xtb::gxtb::spin::Polarization as GxtbPolarization;`
- `crates/tb/src/scf/runtime.rs:24` — `use crate::xtb::gxtb::{Model, PreparedSystem};`
- `crates/tb/src/scf/runtime.rs:1133` — `use crate::xtb::gxtb::Model;`
- `crates/tb/src/scf/runtime.rs:1134` — `use crate::xtb::gxtb_shell_tb::ThirdOrder;`
- `crates/tb/src/scf/fock.rs:1158` — `use crate::xtb::gfn2::adapters::prepare_gfn2_scf_runtime;`
- `crates/tb/src/scf/scc_potential.rs:22` — `use crate::xtb::gfn2::adapters::prepare_gfn2_scf_runtime;`
- `crates/tb/src/scf/scc_potential.rs:23` — `use crate::xtb::gfn2::shell_coulomb::shell_coulomb_potential as legacy_shell_coulomb_potential;`
- `crates/tb/src/scf/scc_potential.rs:25` — `use crate::xtb::gxtb::charge::Expansion;`
- `crates/tb/src/scf/scc_potential.rs:27` — `use crate::xtb::gxtb::multipole::Electrostatics;`
- `crates/tb/src/scf/scc_potential.rs:29` — `use crate::xtb::gxtb::scf::RuntimeCache;`
- `crates/tb/src/scf/scc_potential.rs:31` — `use crate::xtb::gxtb::spin::Polarization as GxtbPolarization;`
- `crates/tb/src/scf/scc_potential.rs:33` — `use crate::xtb::gxtb::{Model, PreparedSystem};`
- `crates/tb/src/scf/scc_potential.rs:86` — `let mut hooks = crate::xtb::gxtb::scf::hooks::standalone_gxtb_hooks(structure, basis, cn)`
- `crates/tb/src/scf/scc_potential.rs:662` — `use crate::xtb::gfn2::adapters::prepare_gfn2_scf_runtime;`
- `crates/tb/src/scf/scc_potential.rs:663` — `use crate::xtb::gxtb::environment::ChargeEquilibrationInput;`
- `crates/tb/src/scf/scc_potential.rs:664` — `use crate::xtb::gxtb::spin::Polarization as GxtbPolarization;`
- `crates/tb/src/scf/scc_potential.rs:665` — `use crate::xtb::gxtb::Model;`
- `crates/tb/src/scf/scc_potential.rs:772` — `crate::xtb::gxtb::environment::AtomicEnvironment,`
- `crates/tb/src/scf/scc_potential.rs:783` — `crate::xtb::gxtb::environment::AtomicEnvironment,`
- `crates/tb/src/scf/driver.rs:68` — `use crate::xtb::gfn2::adapters::prepare_gfn2_scf_runtime;`
- `crates/tb/src/scf/driver.rs:70` — `use crate::xtb::gxtb::charge::Expansion;`
- `crates/tb/src/scf/driver.rs:72` — `use crate::xtb::gxtb::multipole::Electrostatics;`
- `crates/tb/src/scf/driver.rs:73` — `use crate::xtb::gxtb::scf::hooks::GxtbScfHooks;`
- `crates/tb/src/scf/driver.rs:75` — `use crate::xtb::gxtb::scf::RuntimeCache;`
- `crates/tb/src/scf/driver.rs:77` — `use crate::xtb::gxtb::spin::Polarization as GxtbPolarization;`
- `crates/tb/src/scf/driver.rs:79` — `use crate::xtb::gxtb::{Model, PreparedSystem};`
- `crates/tb/src/scf/energy.rs:19` — `use crate::xtb::gfn2::adapters::gfn2_shell_hubbard_derivs;`
- `crates/tb/src/scf/energy.rs:20` — `use crate::xtb::gfn2::shell_coulomb::shell_coulomb_energy as legacy_shell_coulomb_energy;`
- `crates/tb/src/scf/energy.rs:22` — `use crate::xtb::gxtb::charge::{Energy as ChargeEnergy, Expansion};`
- `crates/tb/src/scf/energy.rs:24` — `use crate::xtb::gxtb::multipole::Electrostatics;`
- `crates/tb/src/scf/energy.rs:26` — `use crate::xtb::gxtb::repulsion::Input as RepulsionInput;`
- `crates/tb/src/scf/energy.rs:28` — `use crate::xtb::gxtb::scf::RuntimeCache;`
- `crates/tb/src/scf/energy.rs:30` — `use crate::xtb::gxtb::spin::Polarization as GxtbPolarization;`
- `crates/tb/src/scf/energy.rs:32` — `use crate::xtb::gxtb::{Model, PreparedSystem};`
- `crates/tb/src/scf/energy.rs:2122` — `let base = crate::xtb::gfn2_coulomb_data::GFN2_HUBBARD_DERIVS[z];`
- `crates/tb/src/scf/energy.rs:2132` — `crate::xtb::gfn2_coulomb_data::GFN2_SHELL_HUBBARD_DERIVS`
- `crates/tb/src/scf/energy.rs:2136` — `let shell_factor = crate::xtb::gfn2_coulomb_data::GFN2_SHELL_HUBBARD_DERIVS[l_idx];`
- `crates/tb/src/xtb/gfn2.rs:11` — `use crate::xtb::gfn2_coulomb_data::{GFN2_HUBBARD_PARAMETER, GFN2_SHELL_HUBBARD_DELTA};`
- `crates/tb/src/xtb/gfn2.rs:14` — `use crate::xtb::{gfn2_basis_data, gfn2_h0_data};`
- `crates/tb/src/xtb/fixture.rs:17` — `use crate::xtb::gxtb::GxtbDerivativeCapability;`
- `crates/tb/src/xtb/qvszp.rs:18` — `use crate::xtb::{gxtb_xtb_param_data, qvszp_basis_data, qvszp_ncoord_data, qvszp_param_data};`
- `crates/tb/src/xtb/singlepoint.rs:49` — `use crate::xtb::gxtb::charge::Expansion;`
- `crates/tb/src/xtb/singlepoint.rs:50` — `use crate::xtb::gxtb::environment::{ChargeEquilibrationInput, CoordinationView};`
- `crates/tb/src/xtb/singlepoint.rs:51` — `use crate::xtb::gxtb::exchange::{`
- `crates/tb/src/xtb/singlepoint.rs:54` — `use crate::xtb::gxtb::multipole::electrostatics::{`
- `crates/tb/src/xtb/singlepoint.rs:57` — `use crate::xtb::gxtb::multipole::Electrostatics;`
- `crates/tb/src/xtb/singlepoint.rs:58` — `use crate::xtb::gxtb::repulsion::Input as RepulsionInput;`
- `crates/tb/src/xtb/singlepoint.rs:59` — `use crate::xtb::gxtb::scf::RuntimeCache;`
- `crates/tb/src/xtb/singlepoint.rs:60` — `use crate::xtb::gxtb::spin::Polarization as GxtbPolarization;`
- `crates/tb/src/xtb/singlepoint.rs:61` — `use crate::xtb::gxtb::{`
- `crates/tb/src/xtb/singlepoint.rs:7309` — `use crate::xtb::gxtb::Model;`
- `crates/tb/src/xtb/singlepoint.rs:7486` — `use crate::xtb::gxtb::Model;`
- `crates/tb/src/xtb/singlepoint.rs:8435` — `use crate::xtb::gxtb::ResponseLevel;`
- `crates/tb/src/xtb/h0.rs:32` — `use crate::xtb::{gfn2_basis_data, gfn2_h0_data, gxtb_param_data, gxtb_xtb_param_data};`
- `crates/tb/src/xtb/calculator.rs:28` — `use crate::xtb::gxtb::{`
- `crates/tb/src/xtb/calculator.rs:1544` — `use crate::xtb::gxtb::GxtbModel;`
- `crates/tb/src/xtb/calculator.rs:1689` — `use crate::xtb::gxtb::GxtbModel;`
- `crates/tb/src/xtb/calculator.rs:1745` — `use crate::xtb::gxtb::GxtbModel;`
- `crates/tb/src/xtb/calculator.rs:1790` — `use crate::xtb::gxtb::GxtbModel;`
- `crates/tb/src/xtb/test_hamiltonian.rs:9` — `use crate::xtb::gfn2_basis_data::{ANG_SHELL, NSHELL, PRINCIPAL_QN, ZETA};`
- `crates/tb/src/xtb/acp.rs:25` — `use crate::xtb::gxtb_xtb_param_data;`
- `crates/tb/src/xtb/gfn2/shell_coulomb.rs:12` — `use crate::xtb::gfn2_basis_data;`
- `crates/tb/src/xtb/gfn2/shell_coulomb.rs:13` — `use crate::xtb::gfn2_coulomb_data::{GFN2_HUBBARD_PARAMETER, GFN2_SHELL_HUBBARD_DELTA};`
- `crates/tb/src/xtb/gfn2/adapters.rs:21` — `use crate::xtb::gfn2_basis_data as basis_data;`
- `crates/tb/src/xtb/gfn2/adapters.rs:22` — `use crate::xtb::gfn2_coulomb_data::{GFN2_HUBBARD_DERIVS, GFN2_SHELL_HUBBARD_DERIVS};`
- `crates/tb/src/xtb/gfn2/adapters.rs:24` — `use crate::xtb::{gfn2_basis_data, gfn2_coulomb_data};`
- `crates/tb/src/xtb/singlepoint/fixed_density.rs:737` — `let mut method_hooks = crate::xtb::gxtb::scf::hooks::GxtbScfHooks::new(`
- `crates/tb/src/xtb/singlepoint/final_derivatives.rs:528` — `crate::xtb::acp::GxtbPbcAcpContraction::binary_for_structure(mol),`
- `crates/tb/src/xtb/singlepoint/final_derivatives.rs:529` — `crate::xtb::acp::GxtbPbcAcpContraction::Binary3dStubZero`
- `crates/tb/src/xtb/gxtb/spin.rs:16` — `use crate::xtb::{gxtb_spin_data, gxtb_xtb_param_data};`
- `crates/tb/src/xtb/gxtb/support.rs:4` — `use crate::xtb::{gxtb_param_data, gxtb_xtb_param_data};`
- `crates/tb/src/xtb/gxtb/model.rs:63` — `use crate::xtb::acp::{AcpModel, AcpParameters, AcpProjectorSource, GxtbPbcAcpContraction};`
- `crates/tb/src/xtb/gxtb/model.rs:65` — `use crate::xtb::gfn2::shell_coulomb::shell_coulomb_potential;`
- `crates/tb/src/xtb/gxtb/model.rs:230` — `rep_alpha: crate::xtb::gxtb_param_data::REP_ALPHA.to_vec(),`
- `crates/tb/src/xtb/gxtb/model.rs:231` — `rep_cn: crate::xtb::gxtb_param_data::REP_CN.to_vec(),`
- `crates/tb/src/xtb/gxtb/model.rs:232` — `rep_zeff: crate::xtb::gxtb_param_data::REP_ZEFF.to_vec(),`
- `crates/tb/src/xtb/gxtb/model.rs:233` — `rep_q: crate::xtb::gxtb_param_data::REP_Q.to_vec(),`
- `crates/tb/src/xtb/gxtb/model.rs:234` — `rep_roffset: crate::xtb::gxtb_param_data::REP_ROFFSET.to_vec(),`
- `crates/tb/src/xtb/gxtb/model.rs:235` — `rep_k1: crate::xtb::gxtb_param_data::REP_K1.to_vec(),`
- `crates/tb/src/xtb/gxtb/model.rs:236` — `rep_rvdw_scale: crate::xtb::gxtb_param_data::REP_RVDW_SCALE.to_vec(),`
- `crates/tb/src/xtb/gxtb/model.rs:289` — `|| atomic_number > crate::xtb::gxtb_param_data::MAX_ELEM`
- `crates/tb/src/xtb/gxtb/model.rs:380` — `|| zi > crate::xtb::gxtb_param_data::MAX_ELEM`
- `crates/tb/src/xtb/gxtb/model.rs:381` — `|| zj > crate::xtb::gxtb_param_data::MAX_ELEM`
- `crates/tb/src/xtb/gxtb/model.rs:395` — `crate::xtb::gxtb_param_data::VDW_RAD_PAIR`
- `crates/tb/src/xtb/gxtb/model.rs:822` — `let radius = crate::xtb::gxtb_xtb_param_data::CN_RCOV`
- `crates/tb/src/xtb/gxtb/model.rs:934` — `let radius = crate::xtb::gxtb_xtb_param_data::CN_RCOV`
- `crates/tb/src/xtb/gxtb/model.rs:2612` — `let value = crate::xtb::gxtb_xtb_param_data::SHELL_INCREMENT`
- `crates/tb/src/xtb/h0/anisotropy.rs:161` — `crate::xtb::gxtb::gxtb_lattice_translations(structure, GXTB_H0_BINARY_ANISOTROPY_CUTOFF)`
- `crates/tb/src/xtb/h0/anisotropy.rs:882` — `crate::xtb::gxtb::gxtb_lattice_translations(structure, GXTB_H0_BINARY_ANISOTROPY_CUTOFF)`
- `crates/tb/src/xtb/h0/tests.rs:11` — `use crate::xtb::gfn2::Gfn2Parameters;`
- `crates/tb/src/xtb/h0/tests.rs:12` — `use crate::xtb::qvszp::{gxtb_qvszp_basis_table, QvszpBasisTable};`
- `crates/tb/src/xtb/h0/tests.rs:2497` — `let model = crate::xtb::GxtbModel::from_gxtb_tables(&structure).unwrap();`
- `crates/tb/src/xtb/h0/tests.rs:2864` — `state: &crate::xtb::gxtb::environment::AtomicEnvironment,`
- `crates/tb/src/xtb/h0/tests.rs:2920` — `let model = crate::xtb::GxtbModel::from_gxtb_tables(&structure).unwrap();`
- `crates/tb/src/xtb/h0/tests.rs:2921` — `let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();`
- `crates/tb/src/xtb/h0/tests.rs:3081` — `let model = crate::xtb::GxtbModel::from_gxtb_tables(&structure).unwrap();`
- `crates/tb/src/xtb/h0/tests.rs:3082` — `let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();`
- `crates/tb/src/xtb/h0/tests.rs:3128` — `let model = crate::xtb::GxtbModel::from_gxtb_tables(&structure).unwrap();`
- `crates/tb/src/xtb/h0/tests.rs:3129` — `let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();`
- `crates/tb/src/xtb/h0/tests.rs:3180` — `let model = crate::xtb::GxtbModel::from_gxtb_tables(&structure).unwrap();`
- `crates/tb/src/xtb/h0/tests.rs:3181` — `let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();`
- `crates/tb/src/xtb/h0/tests.rs:3352` — `let model = crate::xtb::GxtbModel::from_gxtb_tables(&structure).unwrap();`
- `crates/tb/src/xtb/h0/tests.rs:3353` — `let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();`
- `crates/tb/src/xtb/h0/tests.rs:3644` — `let model = crate::xtb::GxtbModel::from_gxtb_tables(&structure).unwrap();`
- `crates/tb/src/xtb/h0/tests.rs:3645` — `let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();`

## Decision

Use shared semantic contracts and separate CPU/WebGPU execution traits. Keep GSTB explicitly GPU-only. Move theory equations and model-specific kernels under the theory that owns them. Keep reusable numerical kernels under the backend. Preserve static dispatch and existing buffer layouts throughout the structural migration.
