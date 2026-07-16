# Solvation Theory and Implementation

## Overview

This document describes the theoretical background and implementation details of solvation models in tblite. The solvation module implements several implicit solvation models that treat the solvent as a continuum dielectric medium, allowing efficient calculation of solvation effects without explicit solvent molecules.

## Available Models

1. **ALPB (Analytical Linearized Poisson-Boltzmann)** - Analytical approximation to the Generalized Born model
2. **C-PCM (Conductor-like Polarizable Continuum Model)** - Surface-based electrostatic continuum model
3. **CDS (Cavity Dispersion Solvation)** - Non-electrostatic solvation corrections
4. **CM5 (Charge Model 5)** - Charge correction for improved solvation electrostatics

---

## ALPB (Analytical Linearized Poisson-Boltzmann)

### Theory

The ALPB model approximates the electrostatic reaction field of a continuum solvent using an analytical approximation to the Generalized Born (GB) model. It provides a fast alternative to numerical solutions of the Poisson-Boltzmann equation.

#### Born Radii

The Born radii R_i represent the effective distance from each atom to the solvent continuum. For a spherical ion of charge q and radius R in a solvent with dielectric constant ε, the solvation energy is:

```
G_solv = -(1 - 1/ε) * q² / (2R)
```

In molecules, Born radii are modified by neighboring atoms through a descreening function S_ij:

```
1/R_i = sum_{j≠i} (1/r_ij) * S_ij
```

where r_ij is the distance between atoms i and j.

#### Descreening Function

The Onufriev-Bashford-Case (OBC) descreening function accounts for the shielding effect of nearby atoms:

```
S_ij = (r_ij/R_i)^6 / (1 + (r_ij/R_i)^6) * (1 - r_ij/(2R_i))^2
```

This function smoothly varies from 0 (when atoms overlap) to 1 (when atoms are well-separated).

#### ALPB Distance Function

The key innovation in ALPB is the modified distance function for pair interactions:

```
f_alpb(r_ij, R_i, R_j) = sqrt(r_ij² + R_i*R_j * exp(-r_ij²/(4*R_i*R_j)))
```

This function smoothly interpolates between the Born radii product and the actual distance, providing better accuracy than standard GB approximations.

#### Self-Energy and Pair Energy

The total ALPB electrostatic energy consists of self-energy and pair interaction terms:

```
G_self = -(1-1/ε) * sum_i q_i² / R_i

G_pair = -(1-1/ε) * sum_{i<j} 2*q_i*q_j / f_alpb(r_ij, R_i, R_j)

G_ALPB = 0.5 * (G_self + G_pair)
```

### Implementation

#### Born Radii Calculation

```rust
// Born radii calculated from pairwise distances
for i in 0..natoms {
    inv_radius = 0.0
    for j in 0..natoms, j != i {
        r_ij = distance(i, j)
        s_ij = descreening_function(i, j, r_ij)
        inv_radius += s_ij / r_ij
    }
    born_radii[i] = 1.0 / inv_radius
}
```

#### Gradient Formulas

The gradient of ALPB energy with respect to atomic positions requires:

1. Derivative of ALPB distance function:
```
df_alpb/dr = (2r + R_i*R_j * d(exp_term)/dr) / (2*f_alpb)
```

2. Derivative with respect to Born radii (chain rule):
```
dG/dr = dG/dR * dR/dr
```

3. Complete gradient:
```
∇G = ∇G_self + ∇G_pair
```

All gradients are computed analytically for efficiency in geometry optimization.

### Strengths and Limitations

**Strengths:**
- Fast analytical calculation (no numerical integration)
- Smooth, differentiable energy surface
- Good accuracy for many organic molecules
- Analytical gradients available

**Limitations:**
- Assumes spherical cavity around each atom
- Less accurate for highly non-spherical molecules
- No explicit hydrogen bonding terms

---

## C-PCM (Conductor-like Polarizable Continuum Model)

### Theory

C-PCM treats the solvent as a dielectric continuum with a solute-solvent interface discretized into surface points with apparent surface charges (ASCs). The model is more physically rigorous than GB-based approaches but requires a surface discretization.

#### Molecular Surface

The solute-solvent interface is defined as the solvent-accessible surface (SAS), formed by rolling a probe sphere of radius R_probe over the van der Waals spheres of the atoms.

#### Apparent Surface Charges

At each surface point, an apparent surface charge q_i is induced by the solute's electrostatic potential. These charges are determined by solving the linear system:

```
A * q = -V
```

where:
- A is the interaction matrix between surface points
- q is the vector of apparent surface charges
- V is the electrostatic potential at surface points

#### Interaction Matrix

The interaction matrix elements are:

```
A_ij = (1/ε - 1) / |r_i - r_j|  for i≠j
A_ii = (1/ε - 1) / (2*R_i)        for diagonal
```

where ε is the dielectric constant of the solvent.

#### Electrostatic Energy

The solvation energy is computed from the interaction between apparent surface charges and the solute potential:

```
G_CPCM = 0.5 * sum_i q_i * V_i
```

### Implementation

#### Surface Discretization

```rust
// Generate surface points using Lebedev spherical grids
for each atom i:
    radius = born_radii[i] + probe_radius
    for each Lebedev point (theta, phi, weight):
        position = atom.position + radius * (sin(theta)*cos(phi), ...)
        if not buried_by_other_atoms(position):
            add surface point with area = weight * radius²
```

#### Conjugate Gradient Solver

The linear system A*q = -V is solved using the conjugate gradient method:

```rust
x = initial_guess
r = b - A*x
p = r
for iteration in 0..max_iter:
    Ap = A*p
    alpha = (r·r) / (p·Ap)
    x = x + alpha*p
    r_new = r - alpha*Ap
    if |r_new| < tolerance: break
    beta = (r_new·r_new) / (r·r)
    p = r_new + beta*p
    r = r_new
```

#### Switching Functions

To ensure smoothness, C-PCM uses a polynomial switching function at the cavity boundary:

```
S(x) = 6x⁵ - 15x⁴ + 10x³  for 0 ≤ x ≤ 1
```

where x = (r - r_inner) / (r_outer - r_inner).

### Strengths and Limitations

**Strengths:**
- Physically rigorous continuum model
- Handles arbitrary molecular shapes
- Can be systematically converged with grid refinement
- Works well for charged and polar molecules

**Limitations:**
- Requires surface discretization (computationally expensive)
- Convergence can be slow for large molecules
- Sensitive to probe radius choice
- Numerical stability issues for close surface points

---

## CDS (Cavity Dispersion Solvation)

### Theory

CDS accounts for non-electrostatic contributions to solvation that are not captured by continuum electrostatic models. These include cavity formation, dispersion, and Pauli repulsion at the solute-solvent interface.

#### Energy Components

The total CDS energy is:

```
G_CDS = G_cavity + G_dispersion + G_repulsion
```

##### Cavity Formation Energy

Work required to create a cavity in the solvent:

```
G_cavity = γ*A + p*V + κ*∫κ dS
```

where:
- γ = surface tension (kcal/mol/Å²)
- A = solvent-accessible surface area
- p = solvent pressure (kcal/mol/Å³)
- V = cavity volume
- κ = curvature correction

##### Dispersion Energy

Attractive dispersion interactions between solute atoms and solvent:

```
G_dispersion = sum_i sum_σ C_6(i,σ) / R_iσ⁶
```

where:
- C_6(i,σ) is the dispersion coefficient between atom i and solvent type σ
- R_iσ is the atom-solvent distance

##### Repulsion Energy

Pauli repulsion due to overlap of solute and solvent electron densities:

```
G_repulsion = sum_i sum_σ C_12(i,σ) / R_iσ¹²
```

### Implementation

#### Atomic Volumes and Surface Areas

```rust
for each atom i:
    volume[i] = (4/3)*π*R_i³
    surface_area[i] = 4*π*R_i²

// Apply descreening for overlapping atoms
for i, j in atom pairs:
    overlap = calculate_overlap(R_i, R_j, r_ij)
    volume[i] -= overlap * volume[j]
    surface_area[i] -= overlap * surface_area[j]
```

#### Gradient Calculations

Gradients are computed using the chain rule:

```
dG_cavity/dR = γ * dA/dR + p * dV/dR
dG_dispersion/dR = -6 * sum C_6/R⁷ * dR/dR
dG_repulsion/dR = -12 * sum C_12/R¹³ * dR/dR
```

### Strengths and Limitations

**Strengths:**
- Captures important non-electrostatic effects
- Significant contribution for nonpolar solvents
- Systematic parametrization available

**Limitations:**
- Parameters are fitted to specific solvents
- Less transferable than electrostatic models
- Requires careful treatment of overlap

---

## CM5 (Charge Model 5)

### Theory

CM5 corrects atomic charges to better represent electrostatic potential and improve solvation energy predictions. It builds upon Hirshfeld charges with element-specific and bond-type corrections.

#### Hirshfeld Charges

Stockholder partitioning based on atomic densities:

```
Q_H,i = Z_i - ∫ ρ_i(r) / Σ_j ρ_j(r) * ρ_total(r) dr
```

In practice, a simplified coordination-weighted scheme is used:

```
w_i = valence_electrons(i) / coordination_number(i)
Q_H,i = Z_i - w_i * (reference_charge[i] / Σ_j w_j)
```

#### CM5 Mapping

CM5 charges are obtained from reference charges by:

```
Q_CM5,i = d_H,i * Q_ref,i + ΔQ_bond,i
```

where:
- d_H,i is an element-specific scaling parameter
- ΔQ_bond,i is a bond-type dependent correction

#### Bond Corrections

Bond-type corrections account for polarization in different bonding environments:

```
ΔQ_bond,i = sum_{j bonded to i} correction(element_i, element_j)
```

Common corrections include:
- H-C: +0.02
- H-O: +0.03
- C-O: ±0.04 (opposite signs)
- F-H: +0.05 (hydrogen bonding)

### Implementation

#### Charge Conservation

CM5 enforces strict charge conservation:

```
Σ_i Q_CM5,i = Σ_i Q_ref,i = total_charge
```

The correction is distributed proportionally to atomic numbers:

```
ΔQ = Σ_i Q_ref,i - Σ_i (d_H,i * Q_ref,i + ΔQ_bond,i)
Q_CM5,i += ΔQ * Z_i / Σ_j Z_j
```

### Strengths and Limitations

**Strengths:**
- Better electrostatic potential reproduction
- Improved solvation energies
- Reasonable dipole moments
- Charge conserved by construction

**Limitations:**
- Parameters fitted to organic molecules
- May need adjustment for metals
- Depends on reference charge quality

---

## Numerical Considerations

### Convergence Criteria

- **C-PCM charges**: Residual norm < 10⁻¹⁰
- **ALPB energy**: Change < 10⁻⁸ Hartree
- **Born radii**: Change < 10⁻⁶ Å

### Numerical Stability

1. **Distance cutoffs**: Avoid division by zero with small thresholds
2. **Descreening**: Ensure smooth behavior near atomic overlap
3. **Matrix conditioning**: Precondition C-PCM interaction matrix if needed
4. **Gradient checks**: Verify translational invariance for neutral systems

### Accuracy vs Performance Trade-offs

| Model | Typical Cost | Accuracy | Best For |
|--------|--------------|----------|-----------|
| ALPB | O(N²) | Moderate | Large systems, screening |
| C-PCM | O(N*points²) | High | Accurate energetics |
| CDS | O(N²) | Moderate | Nonpolar solvents |
| CM5 | O(N²) | Moderate | Improved charges |

#### Recommended Settings

- **ALPB**: Born scaling = 0.91, OBC descreening
- **C-PCM**: Grid order = 11-23, tolerance = 10⁻¹⁰
- **CDS**: Default CDS parameters
- **CM5**: Use with Hirshfeld reference charges

### Units

All calculations use atomic units internally:
- Energy: Hartree (1 Hartree = 627.509 kcal/mol)
- Distance: Bohr (1 Bohr = 0.529177 Å)
- Charge: Elementary charge e (1 e = 1.0)

Conversion factors are applied at interfaces:
```rust
const KCAL_TO_HARTREE: f64 = 0.00159355;
const ANGSTROM_TO_BOHR: f64 = 1.889726;
const BOHR_TO_ANGSTROM: f64 = 0.529177;
```

---

## References

1. Onufriev, A., Bashford, D., & Case, D. A. (2000). Modification of the Generalized Born Model Suitable for Molecular Dynamics Simulations of Proteins in Water. *Journal of Computational Chemistry*, 21(4), 416-436.

2. Marenich, A. V., Cramer, C. J., & Truhlar, D. G. (2009). Universal solvation model based on solute electron density and on a continuum model of the solvent defined by the bulk dielectric constant and atomic surface tensions. *Journal of Physical Chemistry B*, 113(18), 6378-6396.

3. Cances, E., Mennucci, B., & Tomasi, J. (1997). A new integral equation formalism for the polarizable continuum model: Theoretical background and numerical applications. *International Journal of Quantum Chemistry*, 65(2), 109-130.

4. Marenich, A. V., Olson, R. M., Kelly, C. P., Reilly, L., Gordon, M. S., & Cramer, C. J. (2014). Comprehensive Benchmarks of Core-Independent and Core-Dependent Methods for Doublet States of Transition-Metal Atoms. *Journal of Chemical Theory and Computation*, 10(10), 4265-4271.

5. Hirshfeld, F. (1977). Bonded-atom fragments for describing molecular charge densities. *Theoretica Chimica Acta*, 44(2), 129-138.
