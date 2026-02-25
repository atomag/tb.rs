# GFN2-xTB Translation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task.

**Goal:** Translate the remaining critical Fortran files needed for a working GFN2-xTB single-point energy calculation.

**Architecture:** The translation follows the original tblite Fortran structure, maintaining algorithmic fidelity while adapting to Rust's type system and safety guarantees.

---

## Critical Path Analysis

For a working GFN2-xTB energy calculation, the following must be translated:

1. **Basis Set & Integrals** (Foundation)
2. **Core Hamiltonian Construction** (H0 = T + Vne + shifts)
3. **Fock Matrix Building** (J and K matrices)
4. **SCF Workflow** (Initial guess → Fock → Diagonalize → Density → Converge)
5. **Calculator Integration** (Tie everything together)

---

## Phase 1: Integral Evaluation (Critical Foundation)

### Task 1.1: Translate Overlap Integrals

**Fortran Source:** `tblite/src/tblite/integral/overlap.f90`
**Rust Target:** `crates/tblite/src/integral/overlap.rs`

**Key Functions to Translate:**
- `overlap_cgto` - Compute overlap between two contracted Gaussians
- `overlap_primitive` - Overlap of primitive Gaussians (Gaussian product theorem)
- `overlap_1d` - 1D overlap integral

**Translation Notes:**
- Use Gaussian product theorem: G(a,rA) * G(b,rB) = K * G(p,rP)
- K = exp(-ab/(a+b) * |rA-rB|^2)
- p = a + b
- rP = (a*rA + b*rB) / p

**Testing:**
- Verify normalization: <i|i> = 1
- Check Hermiticity: <i|j> = <j|i>
- Compare against reference values from Fortran

---

### Task 1.2: Translate Kinetic Energy Integrals

**Fortran Source:** `tblite/src/tblite/integral/overlap.f90` (kinetic part)
**Rust Target:** `crates/tblite/src/integral/kinetic.rs` (NEW FILE)

**Key Functions to Translate:**
- `kinetic_cgto` - Kinetic energy matrix element
- `kinetic_primitive` - Primitive kinetic integral

**Mathematical Form:**
T_ij = <i| -½∇² |j>

Can be computed using overlap integrals with modified exponents (Osamura-Yoshida method).

**Testing:**
- Verify against analytical solutions for H atom
- Check Hermiticity

---

### Task 1.3: Translate Nuclear Attraction Integrals

**Fortran Source:** `tblite/src/tblite/integral/multipole.f90` (nuclear part)
**Rust Target:** `crates/tblite/src/integral/nuclear.rs` (NEW FILE)

**Key Functions to Translate:**
- `nuclear_attraction_cgto` - Vne matrix element
- `nuclear_primitive` - Primitive nuclear integral

**Mathematical Form:**
Vne_ij = <i| -Z/r |j>

Uses Gaussian charge distribution for nuclei (ECP-like) for GFN2-xTB.

**Testing:**
- Verify against H atom ground state energy (-0.5 Hartree)

---

## Phase 2: Core Hamiltonian Construction

### Task 2.1: Complete H0 Hamiltonian Builder

**Fortran Source:** `tblite/src/tblite/xtb/h0.f90`
**Rust Target:** `crates/tblite/src/xtb/h0.rs`

**Key Functions to Implement:**
- `build_h0` - Construct full H0 = T + Vne + CN_shifts + charge_shifts

**Current State:** Has parameters but no integral computation.

**Implementation Steps:**
1. Call integral functions from Phase 1
2. Apply coordination number-dependent shifts
3. Apply charge-dependent shifts (q1, q2 for GFN2)
4. Return H0 matrix

---

## Phase 3: Fock Matrix Building

### Task 3.1: Coulomb (J) Matrix Construction

**Fortran Source:** `tblite/src/tblite/coulomb/charge.f90`
**Rust Target:** `crates/tblite/src/coulomb/charge.rs`

**Key Functions:**
- `build_j_matrix` - Coulomb matrix from density

**Mathematical Form:**
J_ij = Σ_kl P_kl * (ij|kl)

Where (ij|kl) is a two-electron integral.

**For GFN2-xTB:** Uses point-charge approximation or multipole expansion.

---

### Task 3.2: Exchange (K) Matrix Construction

**Fortran Source:** `tblite/src/tblite/xtb/h0.f90` (exchange part)
**Rust Target:** `crates/tblite/src/xtb/exchange.rs` (NEW FILE)

**Key Functions:**
- `build_k_matrix` - Exchange matrix from density

**Mathematical Form:**
K_ij = Σ_kl P_kl * (ik|jl)

---

## Phase 4: SCF Workflow

### Task 4.1: Initial Guess Generation

**Fortran Source:** `tblite/src/tblite/wavefunction/guess.f90`
**Rust Target:** `crates/tblite/src/scf/guess.rs` (NEW FILE)

**Methods:**
- `huckel_guess` - Extended Hückel theory initial guess
- `core_guess` - Use H0 eigenvectors
- `read_guess` - Read from file

---

### Task 4.2: Complete SCF Iterator

**Fortran Source:** `tblite/src/tblite/scf/iterator.f90`
**Rust Target:** `crates/tblite/src/scf/iterator.rs`

**Current State:** Has loop structure but missing:
- Actual Fock matrix construction
- Proper density matrix update
- Convergence checking

**Implementation:**
1. Build Fock: F = H0 + J + K + Vxc
2. Diagonalize: FC = SCε
3. Build density: D = C_occ C_occ^T
4. Check convergence: |ΔE| < threshold, |ΔD| < threshold
5. Mix: D_new = f(D_old, D_new)

---

## Phase 5: Calculator Integration

### Task 5.1: Complete XtbCalculator

**Fortran Source:** `tblite/src/tblite/xtb/calculator.f90`
**Rust Target:** `crates/tblite/src/xtb/calculator.rs`

**Current State:** `singlepoint()` returns `todo!()`

**Implementation Steps:**
1. Initialize basis set from GFN2 parameters
2. Compute integrals (S, T, Vne)
3. Build H0
4. Run SCF
5. Compute energy components:
   - Electronic (SCF)
   - Dispersion (D4)
   - Repulsion
   - Coulomb corrections
6. Return Results

---

### Task 5.2: Singlepoint Driver

**Fortran Source:** `tblite/src/tblite/xtb/singlepoint.f90`
**Rust Target:** `crates/tblite/src/xtb/singlepoint.rs`

**Current State:** Partial implementation

**Missing:**
- Proper integral calls
- Complete energy assembly
- Gradient computation (optional for now)

---

## Summary of Critical Files to Translate

### Phase 1: Integrals (Foundation)
| Fortran File | Rust File | Priority |
|--------------|-----------|----------|
| `integral/overlap.f90` | `integral/overlap.rs` | **Critical** |
| `integral/overlap.f90` (kinetic) | `integral/kinetic.rs` | **Critical** |
| `integral/multipole.f90` (nuclear) | `integral/nuclear.rs` | **Critical** |

### Phase 2: Core Hamiltonian
| Fortran File | Rust File | Priority |
|--------------|-----------|----------|
| `xtb/h0.f90` | `xtb/h0.rs` | **Critical** |

### Phase 3: Fock Matrix
| Fortran File | Rust File | Priority |
|--------------|-----------|----------|
| `coulomb/charge.f90` | `coulomb/charge.rs` | **Critical** |
| `xtb/h0.f90` (exchange) | `xtb/exchange.rs` | **Critical** |

### Phase 4: SCF Workflow
| Fortran File | Rust File | Priority |
|--------------|-----------|----------|
| `wavefunction/guess.f90` | `scf/guess.rs` | **High** |
| `scf/iterator.f90` | `scf/iterator.rs` | **Critical** |

### Phase 5: Calculator Integration
| Fortran File | Rust File | Priority |
|--------------|-----------|----------|
| `xtb/calculator.f90` | `xtb/calculator.rs` | **Critical** |
| `xtb/singlepoint.f90` | `xtb/singlepoint.rs` | **Critical** |

---

## Dependencies Between Tasks

```
Phase 1 (Integrals) ─┬─> Phase 2 (H0) ─┬─> Phase 3 (Fock) ─┬─> Phase 4 (SCF) ─┬─> Phase 5 (Calculator)
                     │                  │                   │                  │
                     └─ Basis Set ──────┴─ D4 Dispersion ───┴─ Mixers ─────────┴─ Results
```

**Note:** This plan uses subagent-driven development to translate the critical Fortran files in parallel where possible, following dependencies.