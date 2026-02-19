# TBLite Fortran-to-Rust Translation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Translate the core tblite tight-binding quantum chemistry library from Fortran to Rust, starting with GFN2-xTB method support.

**Architecture:** Mirror the original Fortran structure (mctc-lib, dftd4, tblite) as separate Rust crates. Each module maps 1:1 to its Fortran equivalent with clear reference comments.

**Tech Stack:** Rust 2021 edition, ndarray for linear algebra, nalgebra for geometry, thiserror for error handling, tracing for logging.

**Testing Strategy:** Unit tests for each function matching Fortran reference values, integration tests for full SCF calculations on small molecules (H2, H2O, CH4).

---

## Phase 1: Foundation (mctc crate)

### Task 1.1: Complete Element and Structure Types

**Files:**
- Modify: `crates/mctc/src/io/element.rs`
- Modify: `crates/mctc/src/io/structure.rs`
- Test: `crates/mctc/src/io/tests.rs` (create)

**Goal:** Complete the Element enum with all 118 elements, implement all Structure methods (distance_matrix, center_of_mass, etc.), add comprehensive tests.

**Reference:** `mctc-lib/src/mctc/io/symbols.f90`, `mctc-lib/src/mctc/io/structure.f90`

---

### Task 1.2: Atomic Data Tables

**Files:**
- Create: `crates/mctc/src/data/covalent_full.rs`
- Create: `crates/mctc/src/data/en_full.rs`
- Modify: `crates/mctc/src/data/mod.rs`

**Goal:** Complete all 118 elements for covalent radii and electronegativities. Add lookup functions with proper error handling.

**Reference:** `mctc-lib/src/mctc/data/covalent.f90`, `mctc-lib/src/mctc/data/en.f90`

---

### Task 1.3: Coordination Number Implementations

**Files:**
- Modify: `crates/mctc/src/ncoord/erf.rs`
- Modify: `crates/mctc/src/ncoord/exp.rs`
- Modify: `crates/mctc/src/ncoord/d4.rs`
- Create: `crates/mctc/src/ncoord/tests.rs`

**Goal:** Implement all three CN functions with derivatives, add comprehensive unit tests comparing to Fortran reference values.

**Reference:** `mctc-lib/src/mctc/ncoord/erf.f90`, `mctc-lib/src/mctc/ncoord/exp.f90`

---

## Phase 2: DFT-D4 Dispersion (dftd4 crate)

### Task 2.1: D4 Model Core

**Files:**
- Create: `crates/dftd4/src/model.rs`
- Create: `crates/dftd4/src/param/elements.rs`

**Goal:** Implement D4Model struct with polarizability, C6, C8 calculations. Load element-specific D4 parameters (reference polarizabilities, van der Waals radii).

**Reference:** `dftd4/src/dftd4/model.f90`, `dftd4/src/dftd4/param.f90`

---

### Task 2.2: EEQ Charge Model

**Files:**
- Create: `crates/dftd4/src/charges.rs`

**Goal:** Implement EEQ (Extended Electronegativity Equalization) charge model for computing atomic charges used in D4 dispersion. Solve linear system for charges given electronegativities and coordination numbers.

**Reference:** `dftd4/src/dftd4/charges.f90`

---

### Task 2.3: Rational Damping

**Files:**
- Create: `crates/dftd4/src/damping.rs`

**Goal:** Implement rational damping function for two-body and three-body dispersion terms. Handle BJ (Becke-Johnson) damping with s6, s8, a1, a2 parameters.

**Reference:** `dftd4/src/dftd4/damping.f90`, `dftd4/src/dftd4/damping/bj.f90`

---

### Task 2.4: Main Dispersion Calculation

**Files:**
- Create: `crates/dftd4/src/dispersion.rs`

**Goal:** Integrate all components to compute D4 dispersion energy and gradients. Handle self-consistent dispersion (SCD) for GFN2 compatibility.

**Reference:** `dftd4/src/dftd4/dispersion.f90`

---

## Phase 3: TBLite Core (tblite crate)

### Task 3.1: GFN2 Parameters and Basis

**Files:**
- Modify: `crates/tblite/src/xtb/gfn2.rs`
- Modify: `crates/tblite/src/basis/type.rs`

**Goal:** Complete GFN2Parameters struct with all Hamiltonian, repulsion, and dispersion parameters. Implement GFN2-specific minimal basis set with polarization functions per element.

**Reference:** `tblite/src/tblite/xtb/gfn2.f90`, `tblite/src/tblite/xtb/h0.f90`

---

### Task 3.2: Core Hamiltonian (H0)

**Files:**
- Modify: `crates/tblite/src/xtb/h0.rs`

**Goal:** Complete CoreHamiltonian struct with all TB parameters (selfenergy, kcn, kq1, kq2, hscale, etc.). Implement Hamiltonian matrix construction from overlap and parameters.

**Reference:** `tblite/src/tblite/xtb/h0.f90`

---

### Task 3.3: Overlap Integrals

**Files:**
- Create: `crates/tblite/src/integral/overlap.rs`
- Create: `crates/tblite/src/integral/cutoff.rs`

**Goal:** Implement analytic overlap integrals for contracted Gaussian type orbitals (CGTOs). Handle s, p, d angular momentum with real spherical harmonics. Implement distance-based integral screening.

**Reference:** `tblite/src/tblite/integral/overlap.f90`, `tblite/src/tblite/integral/cutoff.f90`

---

### Task 3.4: Wavefunction and Occupation

**Files:**
- Create: `crates/tblite/src/wavefunction/type.rs`
- Create: `crates/tblite/src/wavefunction/occupation.rs`

**Goal:** Implement Wavefunction struct with density matrix, coefficients, orbital energies, Fermi occupations. Handle fractional occupation for finite temperature (Fermi-Dirac smearing). Support UHF for open-shell systems.

**Reference:** `tblite/src/tblite/wavefunction/type.f90`, `tblite/src/tblite/wavefunction/occupation.f90`

---

### Task 3.5: SCF Solver and Mixer

**Files:**
- Create: `crates/tblite/src/scf/solver.rs`
- Create: `crates/tblite/src/scf/mixer.rs`

**Goal:** Implement eigensolver for H*C = S*C*E using LAPACK (dsygv). Implement Pulay DIIS mixer with Broyden update for density matrix extrapolation. Handle damping for convergence.

**Reference:** `tblite/src/tblite/scf/solver.f90`, `tblite/src/tblite/scf/mixer.f90`

---

### Task 3.6: SCF Iterator

**Files:**
- Create: `crates/tblite/src/scf/iterator.rs`
- Create: `crates/tblite/src/scf/convergence.rs`

**Goal:** Implement main SCF iteration loop with energy and density convergence checking. Handle potential shifts for level shifting. Integrate all components (Hamiltonian, Coulomb, dispersion) into potential.

**Reference:** `tblite/src/tblite/scf/iterator.f90`, `tblite/src/tblite/scf/convergence.f90`

---

### Task 3.7: Coulomb Interactions

**Files:**
- Create: `crates/tblite/src/coulomb/charge.rs`
- Create: `crates/tblite/src/coulomb/multipole.rs`

**Goal:** Implement charge-charge Coulomb interactions (1/r) with effective operator. Implement dipole-dipole and charge-dipole interactions for GFN2 multipolar treatment.

**Reference:** `tblite/src/tblite/coulomb/charge.f90`, `tblite/src/tblite/coulomb/multipole.f90`

---

### Task 3.8: Repulsion Energy

**Files:**
- Create: `crates/tblite/src/repulsion/effective.rs`

**Goal:** Implement effective repulsion model with element-specific parameters. Handle Pauli repulsion between atomic electron densities.

**Reference:** `tblite/src/tblite/repulsion/effective.f90`

---

### Task 3.9: Complete Single-Point Calculation

**Files:**
- Modify: `crates/tblite/src/xtb/singlepoint.rs`

**Goal:** Integrate all components into complete xtb_singlepoint function. Handle energy calculation workflow: classical terms → SCF → post-processing. Match Fortran reference energies for test molecules (H2, H2O, CH4).

**Reference:** `tblite/src/tblite/xtb/singlepoint.f90`

---

## Success Criteria

### Phase 1 (mctc)
- [ ] All 118 elements defined with correct properties
- [ ] Structure type handles periodic and molecular systems
- [ ] CN functions match Fortran reference values within 1e-10
- [ ] All unit tests passing

### Phase 2 (dftd4)
- [ ] D4Model produces C6 coefficients matching reference
- [ ] EEQ charges match Fortran for test molecules
- [ ] D4 dispersion energy matches Fortran within 1e-8 Hartree
- [ ] All unit tests passing

### Phase 3 (tblite)
- [ ] GFN2 parameters load correctly for all supported elements
- [ ] Overlap integrals match Fortran within 1e-12
- [ ] SCF converges for H2, H2O, CH4 test molecules
- [ ] Total energies match Fortran within 1e-6 Hartree
- [ ] All unit tests passing

## Execution Strategy

Use **superpowers:subagent-driven-development** to execute this plan:

1. Create TodoWrite with all tasks
2. For each task in Phase 1, 2, 3:
   - Dispatch implementer subagent with full Fortran reference context
   - Review for spec compliance
   - Review for code quality
   - Mark task complete
3. After all tasks: final code review
4. Use finishing-a-development-branch skill to wrap up

**Parallelization opportunity:** Tasks 1.1-1.3 (mctc) can start immediately. Tasks 2.1-2.4 (dftd4) need mctc foundation. Tasks 3.x (tblite) need both mctc and dftd4.
