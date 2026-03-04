# PBC and TiO2 Testing Plan

## Overview

This plan implements testing for Periodic Boundary Conditions (PBC) and TiO2 (titanium dioxide) systems to extend the parity validation beyond isolated atoms and small molecules.

## Background

From Fortran tblite tests, we have:
- **TiO2 rutile structure**: Ti₂O₄ with 6 atoms, orthorhombic unit cell
- **PBC support**: Lattice vectors, periodic boundary conditions, Ewald summation
- **Reference data**: Expected energies for validation

## Phase 1: Add Titanium (Ti) Atomic Shift

**Objective**: Extend atomic reference system to include Ti (Z=22)

### Steps:
1. **Calculate Ti atomic shift**
   - Get Ti reference energy from Fortran tests
   - Compute Ti isolated atom SCF energy
   - Calculate: shift = E_SCF_isolated - E_reference

2. **Update `atomic_ref.rs`**
   ```rust
   // Add to GFN2_ATOMIC_SHIFTS for Z=22 (Ti)
   // Position 22 in array (index 21)
   pub const GFN2_ATOMIC_SHIFTS: [Real; 86] = [
       // ... existing shifts ...
       0.0,  // Z=22 (Ti) - TODO: compute actual value
       // ... rest of array ...
   ];
   ```

3. **Verify Ti shift**
   - Create test for isolated Ti atom
   - Compare to Fortran reference
   - Ensure exact match (< 1e-6 Ha tolerance)

### Deliverables:
- [ ] Ti atomic shift calculated and added
- [ ] Isolated Ti atom test passes

## Phase 2: Implement TiO2 Rutile Test

**Objective**: Create comprehensive test for TiO2 rutile structure

### Steps:
1. **Define TiO2 structure**
   ```
   System: TiO2 rutile
   Formula: Ti₂O₄ (6 atoms)
   Space group: P4₂/mnm (136)
   
   Unit cell (orthorhombic):
     a = 2.95812 Å
     b = 4.59373 Å  
     c = 4.59373 Å
     α = β = γ = 90°
   
   Fractional coordinates:
     Ti1: (0.00000, 0.00000, 0.00000)
     Ti2: (0.50000, 0.50000, 0.50000)
     O1:  (0.00000, 0.30530, 0.30530)
     O2:  (0.00000, 0.69470, 0.69470)
     O3:  (0.50000, 0.19470, 0.80530)
     O4:  (0.50000, 0.80530, 0.19470)
   ```

2. **Create test file**
   - File: `crates/tblite/tests/tio2_rutile.rs`
   - Test function: `test_gfn2_tio2_rutile_energy()`
   
3. **Implement test**
   ```rust
   #[test]
   fn test_gfn2_tio2_rutile_energy() {
       // Setup TiO2 rutile structure
       let elements = vec![Element::Titanium, Element::Titanium, 
                           Element::Oxygen, Element::Oxygen, 
                           Element::Oxygen, Element::Oxygen];
       
       // Unit cell in Bohr (convert from Å)
       let lattice = Lattice::new(&[
           [5.592, 0.0, 0.0],    // a = 2.958 Å * 1.88973 = 5.592 Bohr
           [0.0, 8.680, 0.0],    // b = 4.594 Å * 1.88973 = 8.680 Bohr
           [0.0, 0.0, 8.680],    // c = 4.594 Å * 1.88973 = 8.680 Bohr
       ]);
       
       // Fractional coordinates
       let positions_frac = vec![
           Point3::new(0.0, 0.0, 0.0),          // Ti1
           Point3::new(0.5, 0.5, 0.5),          // Ti2
           Point3::new(0.0, 0.30530, 0.30530),  // O1
           Point3::new(0.0, 0.69470, 0.69470),  // O2
           Point3::new(0.5, 0.19470, 0.80530),  // O3
           Point3::new(0.5, 0.80530, 0.19470),  // O4
       ];
       
       // Convert to Cartesian
       let positions: Vec<_> = positions_frac.iter()
           .map(|p| lattice.to_cartesian(p))
           .collect();
       
       let mut structure = Structure::new(elements, positions).unwrap();
       structure = structure.with_lattice(lattice);
       structure.set_periodic(PeriodicBoundary::All);
       
       // Run calculation
       let calc = CalculatorBuilder::gfn2(&structure).unwrap();
       let result = calc.single_point(&structure, None).unwrap();
       
       // TODO: Get reference energy from Fortran
       // For now, just verify calculation completes
       assert!(result.converged, "SCF should converge for TiO2");
       println!("TiO2 energy: {} Hartree", result.energy);
   }
   ```

4. **Get Fortran reference energy**
   - Run Fortran tblite on TiO2 rutile
   - Extract total energy
   - Add to test as reference value

### Deliverables:
- [ ] TiO2 rutile test implemented
- [ ] Fortran reference energy obtained
- [ ] Test passes with correct energy

## Phase 3: General PBC Testing

**Objective**: Validate PBC implementation with various periodic systems

### Steps:

1. **Create PBC test suite**
   - File: `crates/tblite/tests/pbc_systems.rs`
   - Test various PBC configurations

2. **Implement PBC tests**
   ```rust
   // Test 1: 1D periodic (chain)
   #[test]
   fn test_pbc_1d_chain() {
       // Polyethylene chain along z-axis
       // Periodic only in z-direction
   }
   
   // Test 2: 2D periodic (slab)
   #[test]
   fn test_pbc_2d_slab() {
       // Graphene sheet
       // Periodic in x and y directions
   }
   
   // Test 3: 3D periodic (bulk)
   #[test]
   fn test_pbc_3d_bulk() {
       // NaCl crystal
       // Full 3D periodicity
   }
   
   // Test 4: TiO2 rutile (already in Phase 2)
   ```

3. **Validate PBC energies**
   - Compare to Fortran references
   - Check lattice sums converge
   - Verify Ewald summation accuracy

4. **Test PBC gradients**
   - Atomic forces
   - Lattice derivatives (stress tensor)
   - Compare to finite differences

### Deliverables:
- [ ] PBC test suite implemented
- [ ] 1D, 2D, 3D periodic tests pass
- [ ] TiO2 rutile test passes
- [ ] Gradients validated

## Phase 4: Extended Validation

**Objective**: Test more complex PBC systems

### Steps:

1. **Test metal oxides**
   - ZnO (zinc oxide)
   - Al₂O₃ (alumina)
   - Fe₂O₃ (hematite)

2. **Test semiconductors**
   - Si (silicon)
   - GaAs (gallium arsenide)

3. **Test layered materials**
   - MoS₂ (molybdenum disulfide)
   - h-BN (hexagonal boron nitride)

4. **Test zeolites**
   - ZSM-5
   - Faujasite

### Deliverables:
- [ ] Metal oxide tests pass
- [ ] Semiconductor tests pass
- [ ] Layered material tests pass

## Summary

This plan extends our parity testing from isolated atoms to:
- **Molecules**: LiO (binding energy) ✓ Already working
- **Solids**: TiO2 rutile with full PBC
- **Extended systems**: 1D, 2D, 3D periodic materials

The atomic reference system we implemented will work for PBC systems too - the shifts are properties of isolated atoms and don't depend on the periodicity of the system.

**Estimated Timeline**:
- Phase 1 (Ti shift): 2 hours
- Phase 2 (TiO2 test): 4 hours  
- Phase 3 (PBC suite): 6 hours
- Phase 4 (Extended): 8 hours

**Total: ~20 hours for comprehensive PBC testing**