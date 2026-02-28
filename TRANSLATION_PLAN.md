# tblite Rust Translation - Remaining Work Plan

**Last Updated:** 2026-02-27
**Status:** Active Planning
**Order of Execution:** Phase 1 (Stress Tensor) → Phase 2 (Ortho) → Phase 3 (Solvation)

---

## Executive Summary

This plan outlines the translation of three remaining major components from the Fortran tblite library to Rust:

1. **Phase 1: Full Stress Tensor Implementation** - Replace the virial-like approximation with the complete Fortran-equivalent stress tensor calculation
2. **Phase 2: Basis Orthonormalization** - Translate the orthonormalization routines from `basis/ortho.f90`
3. **Phase 3: Solvation Module** - Translate the complete solvation framework including ALPB, C-PCM, and supporting models

---

## Phase 1: Stress Tensor Full Implementation

### Current State
- **Location:** `crates/tblite/src/xtb/singlepoint.rs`
- **Problem:** Uses simplified virial-like approximation from electronic gradient
- **Missing:** Energy-weighted density, CN derivative chain terms, direct Coulomb/dispersion sigma APIs

### Target
- Full Fortran `get_hamiltonian_gradient` path implementation
- Complete stress tensor with all contributions:
  1. Electronic gradient contribution
  2. Energy-weighted density contribution
  3. Coulomb interaction stress
  4. Dispersion stress
  5. Coordination number derivative chain

### Implementation Steps

#### Step 1.1: Analyze Fortran Reference
- **Input:** `tblite/src/tblite/xtb/h0.f90::get_hamiltonian_gradient`
- **Output:** Document all stress contributions and their calculation order
- **Deliverable:** Analysis document in `docs/stress_tensor_analysis.md`

#### Step 1.2: Design Rust API
- Create `crates/tblite/src/xtb/stress.rs` module
- Define `StressTensor` struct to hold all contributions
- Define `StressCalculator` trait for extensibility
- **Deliverable:** API design document

#### Step 1.3: Implement Electronic Gradient Stress
- Port Hamiltonian gradient stress calculation
- Add energy-weighted density contribution
- **Files:** `crates/tblite/src/xtb/stress.rs`
- **Tests:** Unit tests with H2, H2O, CH4

#### Step 1.4: Implement Coulomb Stress
- Add Coulomb interaction stress API to `coulomb` module
- Implement `sigma_coulomb` for charge, multipole contributions
- **Files:** `crates/tblite/src/coulomb/charge.rs`, `multipole.rs`
- **Tests:** Unit tests for point charge systems

#### Step 1.5: Implement Dispersion Stress
- Add dispersion stress API to `disp` module
- Implement `sigma_dispersion` for D4
- **Files:** `crates/tblite/src/disp/d4.rs`
- **Tests:** Unit tests comparing to reference values

#### Step 1.6: Implement CN Derivative Chain
- Add coordination number derivative to `ncoord` module
- Implement chain rule for CN-dependent terms
- **Files:** `crates/tblite/src/ncoord/`
- **Tests:** Finite difference tests

#### Step 1.7: Integrate with Singlepoint
- Replace virial approximation in `singlepoint.rs`
- Call new stress tensor calculation
- **Files:** `crates/tblite/src/xtb/singlepoint.rs`
- **Tests:** Integration tests with full workflow

#### Step 1.8: Add Comprehensive Tests
- Add regression tests against Fortran reference
- Add stress tensor tests to test suite
- **Files:** `crates/tblite/tests/stress_tests.rs`

### Phase 1 Timeline
- **Week 1:** Steps 1.1-1.2 (Analysis and Design)
- **Week 2:** Steps 1.3-1.4 (Electronic + Coulomb)
- **Week 3:** Steps 1.5-1.6 (Dispersion + CN)
- **Week 4:** Steps 1.7-1.8 (Integration + Testing)

---

## Phase 2: Basis Orthonormalization

### Current State
- **Location to create:** `crates/tblite/src/basis/ortho.rs`
- **Original Fortran:** `basis/ortho.f90`
- **Status:** Not implemented in Rust

### Target
- Complete translation of orthonormalization routines
- Integration with existing `basis` module
- Support for all orthonormalization methods used in tblite

### Implementation Steps

#### Step 2.1: Analyze Fortran Reference
- **Input:** `tblite/src/tblite/basis/ortho.f90`
- **Output:** Document all orthonormalization routines
- **Deliverable:** Analysis document in `docs/ortho_analysis.md`

#### Step 2.2: Design Rust API
- Create `crates/tblite/src/basis/ortho.rs` module
- Define `Orthonormalizer` trait
- Define orthonormalization methods enum
- **Deliverable:** API design document

#### Step 2.3: Implement Core Orthonormalization
- Port main orthonormalization routine
- Implement Löwdin symmetric orthogonalization
- Implement canonical orthogonalization
- **Files:** `crates/tblite/src/basis/ortho.rs`
- **Tests:** Unit tests with reference matrices

#### Step 2.4: Implement Basis-Specific Logic
- Add basis set size handling
- Add shell structure awareness
- **Files:** `crates/tblite/src/basis/ortho.rs`
- **Tests:** Unit tests with actual basis sets

#### Step 2.5: Integrate with Basis Module
- Export from `crates/tblite/src/basis/mod.rs`
- Add orthonormalization methods to `Basis` struct
- **Files:** `crates/tblite/src/basis/mod.rs`

#### Step 2.6: Add Comprehensive Tests
- Add regression tests against Fortran
- Add orthonormalization property tests
- **Files:** `crates/tblite/tests/ortho_tests.rs`

### Phase 2 Timeline
- **Week 5:** Steps 2.1-2.2 (Analysis and Design)
- **Week 6:** Steps 2.3-2.4 (Implementation)
- **Week 7:** Steps 2.5-2.6 (Integration and Testing)

---

## Phase 3: Solvation Module

### Current State
- **Location to create:** `crates/tblite/src/solvation/` (new directory)
- **Original Fortran files:**
  - `solvation.f90` - main module
  - `solvation/alpb.f90` - ALPB model
  - `solvation/born.f90` - Born radii
  - `solvation/cds.f90` - CDS terms
  - `solvation/cm5.f90` - CM5 charges
  - `solvation/cpcm.f90` - C-PCM
  - `solvation/cpcm_dd.f90` - C-PCM dd
  - `solvation/data.f90` - data tables
  - Plus parameter files

### Target
- Complete solvation module with all models (ALPB, C-PCM, etc.)
- Integration with calculator
- Support for all solvation-related properties

### Implementation Steps

#### Step 3.1: Analyze Fortran Reference
- **Input:** All `solvation/*.f90` files
- **Output:** Document module structure, data types, algorithms
- **Deliverable:** Analysis document in `docs/solvation_analysis.md`

#### Step 3.2: Design Rust Module Structure
- Create `crates/tblite/src/solvation/` directory
- Design module hierarchy:
  - `mod.rs` - main module, types
  - `alpb.rs` - ALPB model
  - `born.rs` - Born radii
  - `cds.rs` - CDS terms
  - `cm5.rs` - CM5 charges
  - `cpcm.rs` - C-PCM
  - `data.rs` - data tables
- **Deliverable:** API design document

#### Step 3.3: Implement Core Data Types
- Define `SolvationModel` enum
- Define `SolvationParameters` struct
- Define `SolvationState` struct
- **Files:** `crates/tblite/src/solvation/mod.rs`
- **Tests:** Unit tests for data types

#### Step 3.4: Implement Born Radii
- Port `solvation/born.f90`
- Implement Born radii calculation
- Add surface area calculations
- **Files:** `crates/tblite/src/solvation/born.rs`
- **Tests:** Unit tests with reference values

#### Step 3.5: Implement ALPB Model
- Port `solvation/alpb.f90`
- Implement ALPB energy and gradients
- Add parameter loading
- **Files:** `crates/tblite/src/solvation/alpb.rs`
- **Tests:** Unit tests comparing to reference

#### Step 3.6: Implement C-PCM Model
- Port `solvation/cpcm.f90` and `solvation/cpcm_dd.f90`
- Implement C-PCM matrix formation
- Implement ddCOSMO-like discretization
- **Files:** `crates/tblite/src/solvation/cpcm.rs`
- **Tests:** Unit tests with reference systems

#### Step 3.7: Implement CM5 Charges
- Port `solvation/cm5.f90`
- Implement CM5 charge correction
- Add parameter loading
- **Files:** `crates/tblite/src/solvation/cm5.rs`
- **Tests:** Unit tests for charge correction

#### Step 3.8: Implement CDS Terms
- Port `solvation/cds.f90`
- Implement cavity dispersion solvation terms
- Add surface-dependent corrections
- **Files:** `crates/tblite/src/solvation/cds.rs`
- **Tests:** Unit tests for CDS energy

#### Step 3.9: Integrate with Calculator
- Add solvation to `XTBCalculator`
- Wire solvation energy and gradients into SCF
- Add solvation parameters to config
- **Files:** `crates/tblite/src/xtb/calculator.rs`

#### Step 3.10: Add Comprehensive Tests
- Add regression tests against Fortran
- Add tests for each solvation model
- Add integration tests with SCF
- **Files:** `crates/tblite/tests/solvation_tests.rs`

### Phase 3 Timeline (Estimated)
- **Week 8-9:** Steps 3.1-3.3 (Analysis, Design, Data Types)
- **Week 10-11:** Steps 3.4-3.6 (Born, ALPB, C-PCM)
- **Week 12-13:** Steps 3.7-3.8 (CM5, CDS)
- **Week 14-15:** Steps 3.9-3.10 (Integration, Testing)

---

## Summary Timeline

| Phase | Component | Duration | Weeks |
|-------|-----------|----------|-------|
| 1 | Stress Tensor | 4 weeks | 1-4 |
| 2 | Basis Orthonormalization | 3 weeks | 5-7 |
| 3 | Solvation Module | 8 weeks | 8-15 |
| **Total** | | **15 weeks** | |

---

## Dependencies and Ordering

```
Phase 1 (Stress Tensor)
    ↓
Phase 2 (Ortho) - Can theoretically be done in parallel with Phase 1
    ↓
Phase 3 (Solvation) - Depends on core calculator infrastructure from Phase 1
```

## Success Criteria

### Phase 1 Success
- Stress tensor matches Fortran reference values within 1e-6 tolerance
- All stress contributions (electronic, Coulomb, dispersion, CN) are tested
- Integration tests pass with full SCF workflow

### Phase 2 Success
- Orthonormalization produces results matching Fortran within 1e-10 tolerance
- All orthonormalization methods (Löwdin, canonical) are tested
- Integration with basis module is seamless

### Phase 3 Success
- All solvation models (ALPB, C-PCM) match Fortran within 1e-6 tolerance
- Born radii, CM5, and CDS are all tested
- Solvation energy and gradients integrate correctly with SCF

---

*This plan is a living document and will be updated as work progresses.*
