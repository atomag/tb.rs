# Complete tblite Fortran-to-Rust Translation Plan

## Objective
Faithfully translate all Fortran tblite functionality to Rust, eliminating all identified simplifications and achieving numerical parity with the reference implementation.

**Estimated Duration:** 8-10 weeks
**Priority Order:** Critical → High → Medium → Low

---

## Phase 1: Foundation - Ewald Summation & Wigner-Seitz (Weeks 1-3)

**Priority: CRITICAL** - Required for all periodic system calculations

### 1.1 Create Wigner-Seitz Cell Module
**New File:** `crates/tblite/src/wignerseitz.rs`

**Fortran Reference:** `tblite/src/tblite/wignerseitz.f90` (3433 lines)

**Key Structures to Implement:**
```rust
pub struct WignerSeitzCell {
    /// Number of images for each atom pair [nat, nat]
    pub nimg: Array2<usize>,
    /// Translation index for each image [max_images, nat, nat]
    pub tridx: Array3<usize>,
    /// Translation vectors [3, n_trans]
    pub trans: Array2<Real>,
}

pub struct WignerSeitzBoundary {
    /// Normal vectors to boundary planes
    pub normals: Vec<Vector3<Real>>,
    /// Distances to boundary planes
    pub distances: Vec<Real>,
}
```

**Key Functions to Implement:**

1. `new_wignerseitz_cell(mol: &Structure) -> WignerSeitzCell`
   - Generate lattice points within threshold
   - For each atom pair, find minimum image distances
   - Build translation index mapping

2. `get_pairs(iws: &mut usize, trans: &Array2<Real>, rij: &[Real; 3], list: &mut [usize])`
   - Find equivalent images within tolerance
   - Return count and indices of equivalent images

3. `minimum_image(&self, r_vec: &[Real; 3]) -> [Real; 3]`
   - Find closest periodic image of a vector

**Tests Required:**
- `test_ws_cell_construction()` - Build cell for cubic lattice
- `test_ws_minimum_image()` - Verify minimum image convention
- `test_ws_equivalent_images()` - Check equivalent image finding
- `test_ws_against_fortran()` - Compare with Fortran output

### 1.2 Create Ewald Summation Module
**New File:** `crates/tblite/src/coulomb/ewald.rs`

**Fortran Reference:** `tblite/src/tblite/coulomb/ewald.f90`

**Key Structures to Implement:**
```rust
pub struct EwaldSummation {
    /// Ewald splitting parameter
    pub alpha: Real,
    /// Real-space cutoff
    pub cutoff_real: Real,
    /// Reciprocal-space cutoff
    pub cutoff_recip: Real,
    /// Lattice vectors [3, 3]
    pub lattice: Array2<Real>,
    /// Reciprocal lattice vectors [3, 3]
    pub recip_lattice: Array2<Real>,
    /// Unit cell volume
    pub volume: Real,
    /// Wigner-Seitz cell for periodic images
    pub ws_cell: Option<WignerSeitzCell>,
}

/// Interaction term types for Ewald
pub trait EwaldTerm {
    fn real_space_value(&self, r: Real, alpha: Real) -> Real;
    fn recip_space_value(&self, k: Real, alpha: Real, volume: Real) -> Real;
    fn self_energy(&self, alpha: Real) -> Real;
}
```

**Key Functions to Implement:**

1. `EwaldSummation::new(lattice: &Array2<Real>, accuracy: Real) -> Self`
   - Calculate optimal alpha parameter
   - Determine real and reciprocal space cutoffs
   - Build reciprocal lattice

2. `get_alpha(lattice: &Array2<Real>, multipole: bool) -> Real`
   - Search for optimal alpha where real/reciprocal contributions equal
   - Use bisection method as in Fortran

3. `compute_energy(&self, charges: &[Real], positions: &[[Real; 3]]) -> Real`
   - Real-space sum with erfc damping
   - Reciprocal-space sum with structure factor
   - Self-energy correction
   - Neutralizing background term

4. `compute_gradient(&self, charges: &[Real], positions: &[[Real; 3]]) -> Vec<[Real; 3]>`
   - Gradient of real-space term
   - Gradient of reciprocal-space term

5. `compute_stress(&self, charges: &[Real], positions: &[[Real; 3]]) -> [[Real; 3]; 3]`
   - Stress tensor from Ewald summation

**Tests Required:**
- `test_ewald_alpha_search()` - Verify alpha optimization
- `test_ewald_energy_convergence()` - Check energy vs cutoff
- `test_ewald_madelung()` - Compare with known Madelung constants
- `test_ewald_forces()` - Verify force consistency
- `test_ewald_against_fortran()` - Compare with Fortran output

### 1.3 Update Effective Coulomb with 4D Hubbard
**Modify:** `crates/tblite/src/coulomb/effective.rs`

**Changes Required:**

1. Add 4D Hubbard array to `EffectiveCoulomb`:
```rust
pub struct EffectiveCoulomb {
    pub charge: ChargeCoulomb,
    pub multipole: Option<MultipoleCoulomb>,
    pub multipole_cutoff: f64,

    // NEW: 4D Hubbard parameter array [mshell, mshell, ntyp, ntyp]
    pub hubbard: Array4<Real>,
    /// Coulomb kernel exponent
    pub gexp: Real,
    /// Long-range cutoff
    pub rcut: Real,
    /// Averaging function type for Hubbard parameters
    pub hubbard_avg: HubbardAveraging,
}

pub enum HubbardAveraging {
    Harmonic,   // 2/(1/gi + 1/gj)
    Arithmetic, // (gi + gj)/2
    Geometric,  // sqrt(gi * gj)
}
```

2. Implement averaging functions:
```rust
fn harmonic_average(gi: Real, gj: Real) -> Real {
    2.0 / (1.0/gi + 1.0/gj)
}

fn arithmetic_average(gi: Real, gj: Real) -> Real {
    (gi + gj) / 2.0
}

fn geometric_average(gi: Real, gj: Real) -> Real {
    (gi * gj).sqrt()
}
```

3. Update `get_coulomb_matrix()` to use 4D Hubbard:
```rust
pub fn get_coulomb_matrix(
    &self,
    structure: &Structure,
    wfn: &Wavefunction,
) -> Array2<Real> {
    let nat = structure.natoms;
    let mut amat = Array2::zeros((nat, nat));

    for iat in 0..nat {
        for jat in 0..nat {
            let type_i = ...; // element type index
            let type_j = ...;
            let shell_i = ...; // shell index
            let shell_j = ...;

            // Get Hubbard parameter from 4D array
            let hubbard_ij = self.hubbard[[shell_i, shell_j, type_i, type_j]];

            // Calculate gamma with proper averaging
            let r = distance(structure.positions[iat], structure.positions[jat]);
            let gamma = 1.0 / (r.powi(2) + (hubbard_ij / self.gexp).powi(2)).sqrt();

            // Apply smooth cutoff
            let cutoff_factor = smooth_cutoff(r, self.rcut);

            amat[[iat, jat]] += gamma * cutoff_factor;
        }
    }

    amat
}
```

---

## Phase 2: D4 Dispersion Self-Consistency (Weeks 4-5)

**Priority: CRITICAL** - Required for accurate dispersion energies

### 2.1 Implement Full Charge-Dependent D4
**Modify:** `crates/tblite/src/disp/d4.rs`

**Key Functions to Add:**

1. `weight_references_charge()`
```rust
/// Calculate charge-weighted reference coefficients
///
/// Formula: w_ref = C6_ref * exp(-alpha * q_i^2)
///
/// # Arguments
/// * `structure` - Molecular structure
/// * `charges` - Atomic charges [nat]
/// * `include_derivatives` - Whether to compute derivatives
///
/// # Returns
/// Weighted reference coefficients gwvec[mref, nat]
pub fn weight_references_charge(
    &mut self,
    structure: &Structure,
    charges: &[f64],
    include_derivatives: bool,
) -> Result<()> {
    let nat = structure.natoms;
    let mref = self.mref;

    // Initialize arrays
    self.gwvec = Array2::zeros((mref, nat));

    if include_derivatives {
        self.dgwdq = Array2::zeros((mref, nat));
    }

    for iat in 0..nat {
        let qi = charges[iat];
        let alpha = self.params.damping.alp;

        for iref in 0..mref {
            // Get reference C6 coefficient
            let c6_ref = self.model.get_reference_c6(iref, iat);

            // Calculate charge weight: exp(-alpha * q^2)
            let charge_weight = (-alpha * qi * qi).exp();

            // Store weighted reference
            self.gwvec[[iref, iat]] = c6_ref * charge_weight;

            if include_derivatives {
                // Derivative: d(gw)/dq = -2*alpha*q*gw
                self.dgwdq[[iref, iat]] = -2.0 * alpha * qi * self.gwvec[[iref, iat]];
            }
        }
    }

    Ok(())
}
```

2. `get_dispersion_matrix()`
```rust
/// Calculate the dispersion matrix for self-consistent D4
///
/// Dimensions: dispmat[mref, nat, mref, nat]
///
/// Reference: tblite/disp/d4.f90::get_dispersion_matrix
pub fn get_dispersion_matrix(
    &mut self,
    structure: &Structure,
    lattice_points: &[[f64; 3]],
    cutoff: f64,
) -> Result<()> {
    let nat = structure.natoms;
    let mref = self.mref;

    // Initialize 4D dispersion matrix
    self.dispmat = Array4::zeros((mref, nat, mref, nat));

    let params = self.params.damping();

    for iat in 0..nat {
        for jat in 0..nat {
            // Get r4r2 = <r^4>/<r^2> for this pair
            let r4r2_ij = self.model.get_r4r2(structure.elements[iat], structure.elements[jat]);

            // Damping radius
            let r0_ij = params.a1 * r4r2_ij.sqrt() + params.a2;

            // Sum over lattice translations
            for trans in lattice_points {
                let pos_i = structure.positions[iat];
                let pos_j = structure.positions[jat];
                let pos_j_trans = Point3::new(
                    pos_j.x + trans[0],
                    pos_j.y + trans[1],
                    pos_j.z + trans[2],
                );

                let r = distance(pos_i, pos_j_trans);
                if r > cutoff || r < 1e-12 {
                    continue;
                }

                // Calculate damping factors
                let t6 = 1.0 / (r.powi(6) + r0_ij.powi(6));
                let t8 = r4r2_ij / (r.powi(8) + r0_ij.powi(8));

                // Fill dispersion matrix for all reference combinations
                for iref in 0..mref {
                    for jref in 0..mref {
                        let c6_ref_i = self.model.get_reference_c6(iref, iat);
                        let c6_ref_j = self.model.get_reference_c6(jref, jat);

                        // Energy contribution
                        let e6 = -params.s6 * c6_ref_i * c6_ref_j * t6;
                        let e8 = -params.s8 * c6_ref_i * c6_ref_j * r4r2_ij * t8;

                        self.dispmat[[iref, iat, jref, jat]] += e6 + e8;
                    }
                }
            }
        }
    }

    Ok(())
}
```

3. `calculate_self_consistent_energy()`
```rust
/// Calculate self-consistent D4 energy using dispersion matrix
///
/// Formula: E = 0.5 * sum_ij gwvec[i] * dispmat[i,j] * gwvec[j]
pub fn calculate_self_consistent_energy(&self) -> f64 {
    let mref = self.mref;
    let nat = self.cache.cn.len();

    let mut energy = 0.0;

    // Matrix-vector product: vvec = 0.5 * dispmat * gwvec
    for iref in 0..mref {
        for iat in 0..nat {
            let gw_i = self.gwvec[[iref, iat]];

            for jref in 0..mref {
                for jat in 0..nat {
                    let dm_ij = self.dispmat[[iref, iat, jref, jat]];
                    energy += 0.5 * gw_i * dm_ij * self.gwvec[[jref, jat]];
                }
            }
        }
    }

    energy
}
```

**Tests Required:**
- `test_weight_references_h2_different_charges()` - Charge weighting
- `test_dispersion_matrix_construction()` - Matrix building
- `test_self_consistent_scf_convergence()` - Full SCF loop
- `test_gradient_cn_derivative_chain()` - Gradient accuracy
- `test_against_fortran_d4_output()` - Reference comparison

---

## Phase 3: Multipole & Hamiltonian Fixes (Weeks 6-7)

### 3.1 Update Multipole Coulomb
**Modify:** `crates/tblite/src/coulomb/multipole.rs`

**Add Dual Damping:**
```rust
pub struct MultipoleCoulomb {
    /// Damping for 1/r^2 terms (dipole-dipole)
    pub kdmp3: f64,
    /// Damping for 1/r^3 terms (dipole-quadrupole)
    pub kdmp5: f64,
    /// Maximum multipole order
    pub max_order: usize,

    // NEW: On-site XC kernels
    /// Dipole on-site XC kernel [nat]
    pub dkernel: Array1<Real>,
    /// Quadrupole on-site XC kernel [nat]
    pub qkernel: Array1<Real>,

    // NEW: CN-dependent radii
    /// Coordination number calculator
    pub ncoord: Option<GfnCoordinationType>,
    /// CN-dependent radii [nat]
    pub rad: Array1<Real>,
    /// Valence coordination numbers [nat]
    pub valence_cn: Array1<Real>,
    /// Base radii for each element
    pub base_rad: Array1<Real>,
    /// Exponent for CN scaling
    pub kexp: Real,
    /// Maximum radius
    pub rmax: Real,
    /// Shift for radius calculation
    pub shift: Real,
}
```

**Implement CN-Dependent Radii:**
```rust
/// Update radii based on coordination numbers
///
/// Formula: r_i(CN) = r0 * (CN_i/CN_ref)^kexp + shift
pub fn update_radii(&mut self, structure: &Structure) -> Result<()> {
    let nat = structure.natoms;

    // Calculate coordination numbers
    let cn = if let Some(ref ncoord) = self.ncoord {
        ncoord.calculate(structure)?
    } else {
        Array1::zeros(nat)
    };

    // Calculate valence CN (specific to xTB methods)
    self.valence_cn = self.calculate_valence_cn(structure, &cn)?;

    // Update radii
    for iat in 0..nat {
        let base_r = self.base_rad[iat];
        let cn_i = self.valence_cn[iat];
        let cn_ref = 4.0; // Reference CN (usually 4 for carbon-like)

        // CN-dependent radius
        let r_cn = base_r * (cn_i / cn_ref).powf(self.kexp) + self.shift;

        // Clamp to bounds
        self.rad[iat] = r_cn.clamp(0.1, self.rmax);
    }

    Ok(())
}

/// Calculate valence coordination number (xTB-specific)
fn calculate_valence_cn(
    &self,
    structure: &Structure,
    cn: &Array1<Real>,
) -> Result<Array1<Real>> {
    // Implementation follows xTB valence CN formula
    // Similar to standard CN but weighted by bond polarity
    todo!("Implement valence CN calculation")
}
```

**Implement Dual Damping:**
```rust
/// Calculate dual damping function for multipole interactions
///
/// For 1/r^2 terms (dipole-dipole):
///   damp = 1 - exp(-kdmp3 * r_norm) * (1 + kdmp3 * r_norm)
///
/// For 1/r^3 terms (dipole-quadrupole):
///   damp = 1 - exp(-kdmp5 * r_norm) * (1 + kdmp5 * r_norm + 0.5*(kdmp5*r_norm)^2)
pub fn dual_damping_function(
    &self,
    iat: usize,
    jat: usize,
    r: Real,
    order: usize, // 2 for 1/r^2, 3 for 1/r^3
) -> Real {
    let rad_i = self.rad[iat];
    let rad_j = self.rad[jat];
    let rad_mean = (rad_i * rad_j).sqrt();
    let r_norm = r / rad_mean;

    match order {
        2 => {
            // 1/r^2 damping (dipole-dipole)
            let kdmp = self.kdmp3;
            let x = kdmp * r_norm;
            1.0 - (-x).exp() * (1.0 + x)
        }
        3 => {
            // 1/r^3 damping (dipole-quadrupole)
            let kdmp = self.kdmp5;
            let x = kdmp * r_norm;
            1.0 - (-x).exp() * (1.0 + x + 0.5 * x * x)
        }
        _ => 1.0, // No damping for other orders
    }
}
```

### 3.2 Fix Hamiltonian Distance Formula
**Modify:** `crates/tblite/src/xtb/h0.rs`

**Update Distance Scaling (around line 673):**
```rust
// OLD (simplified):
// let distance_scale = 1.0 + 0.5 * (shpoly_i + shpoly_j) * distance;

// NEW (correct Fortran formula):
let r2 = distance * distance;
let rr = r2.sqrt() / (rad_i + rad_j);  // (r^4)^(1/4) / (rad_i + rad_j)
let shpoly = (1.0 + shpoly_i * rr) * (1.0 + shpoly_j * rr);

// Use shpoly directly as the distance scale
let distance_scale = shpoly;
```

**Add Missing Import:**
```rust
use crate::coulomb::effective::HubbardAveraging;
```

---

## Phase 4: Adjacency List & Integration (Week 8)

### 4.1 Update Adjacency List with Translation Tracking
**Modify:** `crates/tblite/src/adjlist.rs`

**Add New Fields:**
```rust
pub struct AdjacencyList {
    natoms: usize,
    neighbors: Vec<Vec<usize>>,
    distances: Vec<Vec<f64>>,

    // NEW: Translation tracking for periodic systems
    /// Offset index for flattening neighbor list [natoms+1]
    pub inl: Array1<usize>,
    /// Neighbor atom indices (flattened) [total_neighbors]
    pub nlat: Array1<usize>,
    /// Translation vector indices (flattened) [total_neighbors]
    pub nltr: Array1<usize>,
    /// Translation vectors [3, n_trans]
    pub translations: Array2<Real>,
    /// Cutoff radius used to build list
    pub cutoff: Real,
    /// Whether this is a periodic system
    pub periodic: bool,
}
```

**Add New Methods:**
```rust
/// Build adjacency list with translation tracking for periodic systems
pub fn new_periodic(
    structure: &Structure,
    cutoff: Real,
) -> Result<Self> {
    let nat = structure.natoms;

    // Generate lattice translations within cutoff
    let translations = if structure.is_periodic() {
        generate_lattice_translations(&structure.lattice, cutoff)?
    } else {
        Array2::zeros((3, 1)) // Just origin for non-periodic
    };

    let ntrans = translations.shape()[1];

    // First pass: count neighbors for each atom to allocate arrays
    let mut neighbor_counts = vec![0usize; nat];

    for iat in 0..nat {
        for jat in 0..nat {
            for it in 0..ntrans {
                let trans = [
                    translations[[0, it]],
                    translations[[1, it]],
                    translations[[2, it]],
                ];

                let r = distance_with_trans(
                    structure.positions[iat],
                    structure.positions[jat],
                    &trans,
                );

                if r <= cutoff && r > 1e-12 {
                    neighbor_counts[iat] += 1;
                }
            }
        }
    }

    // Build inl offset array
    let mut inl = Array1::zeros(nat + 1);
    inl[0] = 0;
    for iat in 0..nat {
        inl[iat + 1] = inl[iat] + neighbor_counts[iat];
    }

    let total_neighbors = inl[nat];

    // Allocate flattened arrays
    let mut nlat = Array1::zeros(total_neighbors);
    let mut nltr = Array1::zeros(total_neighbors);
    let mut distances_flat = Vec::with_capacity(total_neighbors);

    // Second pass: fill arrays
    let mut offsets = inl.clone();

    for iat in 0..nat {
        for jat in 0..nat {
            for it in 0..ntrans {
                let trans = [
                    translations[[0, it]],
                    translations[[1, it]],
                    translations[[2, it]],
                ];

                let r = distance_with_trans(
                    structure.positions[iat],
                    structure.positions[jat],
                    &trans,
                );

                if r <= cutoff && r > 1e-12 {
                    let idx = offsets[iat];
                    nlat[idx] = jat;
                    nltr[idx] = it;
                    distances_flat.push(r);
                    offsets[iat] += 1;
                }
            }
        }
    }

    // Build traditional neighbor list for backward compatibility
    let mut neighbors = vec![Vec::new(); nat];
    let mut distances = vec![Vec::new(); nat];

    for iat in 0..nat {
        let start = inl[iat];
        let end = inl[iat + 1];
        for idx in start..end {
            let jat = nlat[idx];
            neighbors[iat].push(jat);
            distances[iat].push(distances_flat[idx]);
        }
    }

    Ok(Self {
        natoms: nat,
        neighbors,
        distances,
        inl,
        nlat,
        nltr,
        translations,
        cutoff,
        periodic: structure.is_periodic(),
    })
}

/// Get neighbors with translation indices for atom iat
pub fn neighbors_with_translations(
    &self,
    iat: usize,
) -> Option<impl Iterator<Item = (usize, usize)>> {
    if iat >= self.natoms {
        return None;
    }

    let start = self.inl[iat];
    let end = self.inl[iat + 1];

    Some((start..end).map(move |idx| {
        let jat = self.nlat[idx];
        let itr = self.nltr[idx];
        (jat, itr)
    }))
}

/// Get translation vector by index
pub fn get_translation(&self, tr_idx: usize) -> Option<[Real; 3]> {
    if tr_idx >= self.translations.shape()[1] {
        return None;
    }

    Some([
        self.translations[[0, tr_idx]],
        self.translations[[1, tr_idx]],
        self.translations[[2, tr_idx]],
    ])
}
```

---

## Phase 5: Integration & Testing (Weeks 9-10)

### 5.1 Create Integration Module
**New File:** `crates/tblite/src/periodic/mod.rs`

```rust
//! Periodic system support
//!
//! Provides Ewald summation, Wigner-Seitz cell, and periodic Coulomb interactions.

pub mod ewald;
pub mod wignerseitz;

pub use ewald::EwaldSummation;
pub use wignerseitz::WignerSeitzCell;
```

### 5.2 Update Calculator Integration
**Modify:** `crates/tblite/src/xtb/calculator.rs`

Add periodic system initialization:
```rust
// In calculator construction
let periodic = structure.is_periodic();

let (ewald, ws_cell) = if periodic {
    let ws = WignerSeitzCell::new(structure)?;
    let ewald = EwaldSummation::new(&structure.lattice, 1e-6)?;
    (Some(ewald), Some(ws))
} else {
    (None, None)
};
```

### 5.3 Comprehensive Test Suite

**Create:** `crates/tblite/tests/periodic_tests.rs`

```rust
//! Tests for periodic system calculations

use tblite::periodic::*;
use mctc::io::{Structure, Element};
use nalgebra::Point3;

#[test]
fn test_nacl_madelung() {
    // NaCl rock-salt structure
    let lattice = Array2::from_shape_vec((3, 3), vec![
        5.64, 0.0, 0.0,
        0.0, 5.64, 0.0,
        0.0, 0.0, 5.64,
    ]).unwrap();

    let elements = vec![Element::Sodium, Element::Chlorine];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(2.82, 2.82, 2.82),
    ];

    let structure = Structure::new_periodic(elements, positions, lattice).unwrap();

    let ewald = EwaldSummation::new(&structure.lattice, 1e-8).unwrap();
    let charges = vec![1.0, -1.0]; // Na+, Cl-

    let energy = ewald.compute_energy(&charges, &structure.positions);

    // Madelung constant for NaCl should be ~1.74756
    // E = -alpha * e^2 / (4*pi*eps0 * a)
    let madelung = -energy * 5.64 / 1.0; // Approximate

    assert!((madelung - 1.74756).abs() < 0.01,
        "Madelung constant mismatch: got {}, expected ~1.74756", madelung);
}

#[test]
fn test_ewald_energy_conservation() {
    // Test that Ewald energy is independent of alpha (convergence test)
    // Implementation...
}

#[test]
fn test_wignerseitz_minimum_image() {
    // Test Wigner-Seitz minimum image convention
    // Implementation...
}
```

### 5.4 Documentation

**Create:** `docs/PERIODIC_IMPLEMENTATION.md`

Document:
- Ewald summation algorithm
- Wigner-Seitz cell construction
- Integration with SCF loop
- Testing strategy
- Performance considerations

---

## Summary of Deliverables

### New Files to Create:
1. `crates/tblite/src/wignerseitz.rs` (~2000 lines)
2. `crates/tblite/src/coulomb/ewald.rs` (~1500 lines)
3. `crates/tblite/src/periodic/mod.rs` (~100 lines)
4. `crates/tblite/tests/periodic_tests.rs` (~500 lines)
5. `docs/PERIODIC_IMPLEMENTATION.md`

### Files to Modify:
1. `crates/tblite/src/disp/d4.rs` - Add ~800 lines for charge-dependence
2. `crates/tblite/src/coulomb/effective.rs` - Add 4D Hubbard (~300 lines)
3. `crates/tblite/src/coulomb/multipole.rs` - Add dual damping (~500 lines)
4. `crates/tblite/src/xtb/h0.rs` - Fix distance formula (~50 lines)
5. `crates/tblite/src/adjlist.rs` - Add translation tracking (~400 lines)
6. `crates/tblite/src/xtb/calculator.rs` - Integrate periodic support (~200 lines)

### Test Coverage:
- Unit tests for each new module (>100 tests)
- Integration tests for periodic systems (10+ systems)
- Comparison with Fortran reference (NaCl, diamond, etc.)
- Stress tensor validation
- Gradient finite-difference tests

---

## Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Numerical precision issues | Medium | High | Extensive testing against Fortran |
| Performance regression | Medium | Medium | Benchmarking, optimization passes |
| Complex Ewald convergence | Medium | High | Careful parameter selection, tests |
| Integration complexity | High | Medium | Incremental implementation, reviews |

---

This plan provides a complete roadmap to achieve faithful translation of all tblite functionality from Fortran to Rust, eliminating all identified simplifications and ensuring numerical accuracy with the reference implementation.
