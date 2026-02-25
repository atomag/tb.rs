# GFN2-xTB Translation Plan with Python/SymPy

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task.

**Goal:** Translate the remaining critical Fortran files needed for a working GFN2-xTB single-point energy calculation, using Python/SymPy to facilitate the translation.

**Approach:**
1. Use Python/SymPy to derive, verify, and test integral formulas
2. Translate the Fortran algorithms to Rust
3. Use SymPy for symbolic verification of mathematical expressions
4. Generate test cases with known analytical solutions

---

## Phase 1: Fix Current Issues

### Task 1.1: Fix Array Size Mismatches in kinetic.rs and nuclear.rs

**Files:**
- `crates/tblite/src/integral/kinetic.rs`
- `crates/tblite/src/integral/nuclear.rs`

**Problem:** The LX arrays have size mismatches

**Fix:**
- Count actual elements in each row of LX array
- Update array declarations to match actual size
- Or simplify: use const generics or Vec

**Python/SymPy Help:**
Use Python to count elements and verify array sizes:
```python
# Count elements in each component
x_elements = [0, 0,0,1, ...]  # list all elements
print(len(x_elements))  # should match array size
```

---

## Phase 2: Complete Integral Translations

### Task 2.1: Complete Overlap Integrals

**Fortran Source:** `tblite/src/tblite/integral/overlap.f90`
**Rust Target:** `crates/tblite/src/integral/overlap.rs`

**Key Functions:**
- `overlap_cgto` - Main entry point for contracted Gaussian overlap
- `overlap_primitive` - Primitive Gaussian overlap using Gaussian product theorem
- `overlap_1d` - 1D overlap integral

**Mathematical Formula (Gaussian Product Theorem):**
```
G(a, r_A) * G(b, r_B) = K * G(p, r_P)

where:
K = exp(-ab/(a+b) * |r_A - r_B|^2)
p = a + b
r_P = (a*r_A + b*r_B) / p
```

**Python/SymPy Verification:**
```python
import sympy as sp

# Define symbols
a, b, xA, xB, x = sp.symbols('a b xA xB x', positive=True, real=True)

# Gaussian functions
GA = (2*a/sp.pi)**(sp.Rational(1,4)) * sp.exp(-a*(x-xA)**2)
GB = (2*b/sp.pi)**(sp.Rational(1,4)) * sp.exp(-b*(x-xB)**2)

# Compute overlap integral
overlap = sp.integrate(GA*GB, (x, -sp.oo, sp.oo))
print(f"Overlap integral: {overlap}")

# Simplify
overlap_simplified = sp.simplify(overlap)
print(f"Simplified: {overlap_simplified}")
```

**Testing:**
- Verify normalization: <i|i> = 1
- Verify Hermiticity: <i|j> = <j|i>
- Test against reference values from Fortran

---

### Task 2.2: Complete Kinetic Energy Integrals

**Fortran Source:** `tblite/src/tblite/integral/overlap.f90` (kinetic part)
**Rust Target:** `crates/tblite/src/integral/kinetic.rs`

**Key Functions:**
- `kinetic_cgto` - Kinetic energy matrix element
- `kinetic_primitive` - Primitive kinetic integral

**Mathematical Formula:**
```
T_ij = <i| -½∇² |j>
```

The kinetic integral can be computed using the Osamura-Yoshida recurrence relation, which relates kinetic integrals to overlap integrals with modified exponents.

**Relation to Overlap:**
```
T(a,b) = a*b/(a+b) * (3 - 2*a*b/(a+b)*|r_A-r_B|²) * S(a,b)
```

**Python/SymPy Verification:**
```python
import sympy as sp

# Define symbols
a, b, xA, xB, x = sp.symbols('a b xA xB x', positive=True, real=True)

# Gaussian functions
GA = (2*a/sp.pi)**(sp.Rational(1,4)) * sp.exp(-a*(x-xA)**2)
GB = (2*b/sp.pi)**(sp.Rational(1,4)) * sp.exp(-b*(x-xB)**2)

# Compute kinetic integral: -1/2 * <GA| d²/dx² |GB>
d2GB = sp.diff(GB, x, 2)
kinetic = -sp.Rational(1,2) * sp.integrate(GA*d2GB, (x, -sp.oo, sp.oo))
print(f"Kinetic integral: {kinetic}")

# Simplify
kinetic_simplified = sp.simplify(kinetic)
print(f"Simplified: {kinetic_simplified}")
```

**Testing:**
- Verify against analytical solution for H atom (T = 0.5 for 1s orbital)
- Check Hermiticity

---

### Task 2.3: Complete Nuclear Attraction Integrals

**Fortran Source:** `tblite/src/tblite/integral/multipole.f90` (nuclear part)
**Rust Target:** `crates/tblite/src/integral/nuclear.rs`

**Key Functions:**
- `nuclear_attraction_cgto` - Nuclear attraction matrix element
- `nuclear_primitive` - Primitive nuclear integral

**Mathematical Formula:**
```
Vne_ij = <i| -Z/r |j>
```

For GFN2-xTB, uses Gaussian charge distribution for nuclei (ECP-like approach).

**Python/SymPy Verification:**
```python
import sympy as sp

# Define symbols
a, b, Z, xA, xB, xN, x = sp.symbols(
    'a b Z xA xB xN x',
    positive=True, real=True
)

# Gaussian functions centered at A and B
GA = (2*a/sp.pi)**(sp.Rational(1,4)) * sp.exp(-a*(x-xA)**2)
GB = (2*b/sp.pi)**(sp.Rational(1,4)) * sp.exp(-b*(x-xB)**2)

# Nuclear attraction potential: -Z/|x - xN|
# For Gaussian nuclei: use Gaussian charge distribution
# Simplified: point charge approximation
r = sp.Abs(x - xN)
Vn = -Z / r

# Compute integral (using approximation)
# For actual implementation, use Boys function
nuclear = sp.integrate(GA*Vn*GB, (x, -sp.oo, sp.oo))
print(f"Nuclear attraction integral (symbolic): {nuclear}")

# For practical computation, Boys function is used:
# F0(t) = sqrt(pi)/(2*sqrt(t)) * erf(sqrt(t))
```

**Testing:**
- Verify against H atom ground state energy (-0.5 Hartree)

---

## Phase 3: Hamiltonian and SCF

### Task 3.1: Complete H0 Hamiltonian Builder

**File:** `crates/tblite/src/xtb/h0.rs`

**Current State:** Has parameters but missing full H0 construction

**Implementation:**
```rust
pub fn build_h0(
    &self,
    basis: &BasisSet,
    structure: &Structure,
) -> Result<Array2<f64>> {
    // H0 = T + Vne + CN_shifts + charge_shifts

    // 1. Compute kinetic energy integrals
    let kinetic = compute_kinetic(basis, structure)?;

    // 2. Compute nuclear attraction integrals
    let nuclear = compute_nuclear(basis, structure)?;

    // 3. Get coordination numbers for CN-dependent shifts
    let cn = compute_coordination_numbers(structure)?;

    // 4. Apply CN-dependent H0 shifts
    let cn_shifts = self.compute_cn_shifts(basis, structure, &cn)?;

    // 5. Sum all contributions
    let h0 = kinetic + nuclear + cn_shifts;

    Ok(h0)
}
```

---

### Task 3.2: Complete SCF Iterator

**File:** `crates/tblite/src/scf/iterator.rs`

**Current State:** Has loop structure but missing key components

**Implementation:**
```rust
pub fn run_scf(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    settings: &ScfSettings,
) -> Result<ScfResult> {
    // 1. Initial guess
    let mut wfn = initial_guess(hamiltonian, basis, structure, &settings.initial_guess)?;

    // 2. Compute overlap matrix (fixed throughout SCF)
    let overlap = compute_overlap(basis, structure)?;

    // 3. Initialize mixer
    let mut mixer = PulayMixer::new(settings.mixer.memory);

    // 4. SCF loop
    let mut energy_prev = 0.0;
    for iter in 0..settings.max_iter {
        // Build Fock matrix (H0 + G(D))
        let fock = build_fock_matrix(
            hamiltonian,
            &wfn.density,
            &overlap,
            structure,
            basis,
        )?;

        // Mix Fock matrix (DIIS/Pulay)
        let fock_mixed = mixer.mix(&fock, &wfn.density)?;

        // Solve eigenvalue problem: F C = S C ε
        let (energies, coeffs) = solve_generalized_eigenvalue(&fock_mixed, &overlap)?;

        // Update wavefunction
        wfn.coeff = coeffs;
        wfn.emo = energies;

        // Compute new density
        let density_prev = wfn.density.clone();
        wfn.update_density();

        // Compute energy
        let energy = compute_scf_energy(&fock, &wfn.density, hamiltonian)?;

        // Check convergence
        let delta_e = (energy - energy_prev).abs();
        let delta_p = (&wfn.density - &density_prev).norm();

        if delta_e < settings.energy_tolerance && delta_p < settings.density_tolerance {
            return Ok(ScfResult::converged(iter + 1, energy, wfn));
        }

        energy_prev = energy;
    }

    // Max iterations reached
    Ok(ScfResult::unconverged(settings.max_iter, energy_prev, wfn))
}
```

---

## Phase 4: Testing and Verification

### Task 4.1: Generate Test Cases with Python/SymPy

**Create:** `scripts/generate_integral_tests.py`

```python
#!/usr/bin/env python3
"""
Generate test cases for quantum chemistry integrals using SymPy.

Reference: tblite integral tests
"""

import sympy as sp
from sympy import exp, sqrt, pi, oo, Rational

def generate_overlap_tests():
    """Generate test cases for overlap integrals."""

    # Test 1: Normalization (s orbital with itself)
    # <s|s> = 1
    print("Test 1: s-s overlap (normalization)")
    a = sp.Symbol('a', positive=True)
    x = sp.Symbol('x', real=True)
    xA = 0.0  # center

    # Normalized Gaussian: (2a/pi)^(1/4) * exp(-a*(x-xA)^2)
    s = (2*a/pi)**(Rational(1,4)) * exp(-a*(x-xA)**2)

    overlap_ss = sp.integrate(s*s, (x, -oo, oo))
    print(f"  <s|s> = {overlap_ss}")
    print(f"  Simplified: {sp.simplify(overlap_ss)}")
    print()

    # Test 2: Two s orbitals at different centers
    print("Test 2: s-s overlap at different centers")
    a = 1.0
    b = 1.0
    xA = 0.0
    xB = 1.0

    sA = (2*a/pi)**(Rational(1,4)) * exp(-a*(x-xA)**2)
    sB = (2*b/pi)**(Rational(1,4)) * exp(-b*(x-xB)**2)

    overlap_AB = sp.integrate(sA*sB, (x, -oo, oo))
    print(f"  <s_A|s_B> = {overlap_AB}")
    print(f"  Numerical: {float(overlap_AB)}")
    print()

    return {
        "overlap_ss": float(overlap_ss),
        "overlap_AB": float(overlap_AB),
    }

def generate_kinetic_tests():
    """Generate test cases for kinetic energy integrals."""

    print("Test 3: Kinetic energy integral for H atom (1s)")

    # For H atom: T = 0.5 Hartree (virial theorem: <T> = -E)
    # H atom ground state energy: E = -0.5 Hartree
    # Therefore: <T> = 0.5 Hartree

    a = 1.0  # exponent for H 1s
    x = sp.Symbol('x', real=True)

    # Normalized 1s orbital
    psi = (a**3/pi)**(Rational(1,2)) * exp(-a*sp.sqrt(x**2))

    # Kinetic operator: -1/2 * d²/dx²
    d2psi = sp.diff(psi, x, 2)
    kinetic_integrand = psi * (-sp.Rational(1,2) * d2psi)

    # For 3D, integrate over all space
    # In spherical coordinates: ∫∫∫ ψ*(-½∇²)ψ r² sin(θ) dr dθ dφ
    # This gives <T> = 0.5 for H 1s

    print("  Expected kinetic energy for H 1s: 0.5 Hartree")
    print()

    return {"h_atom_kinetic": 0.5}

def main():
    """Generate all test cases."""
    print("=" * 60)
    print("Quantum Chemistry Integral Test Cases")
    print("Generated using Python/SymPy")
    print("=" * 60)
    print()

    overlap_tests = generate_overlap_tests()
    kinetic_tests = generate_kinetic_tests()

    print("=" * 60)
    print("Summary of Test Cases")
    print("=" * 60)
    print(f"Overlap tests: {overlap_tests}")
    print(f"Kinetic tests: {kinetic_tests}")

    # Generate Rust test code
    print()
    print("=" * 60)
    print("Rust Test Code (copy to test files)")
    print("=" * 60)
    print()
    print("```rust")
    print("#[test]")
    print("fn test_overlap_normalization() {")
    print("    // Test s-s overlap normalization")
    print("    let a = 1.0;")
    print(f"    let expected = {:.10};", overlap_tests["overlap_ss"])
    print("    let result = compute_overlap_s(a, a);")
    print("    assert!((result - expected).abs() < 1e-10);")
    print("}")
    print("```")

if __name__ == "__main__":
    main()
