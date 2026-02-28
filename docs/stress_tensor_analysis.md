# Stress Tensor Analysis - Fortran Reference

**Source:** `tblite/src/tblite/xtb/h0.f90::get_hamiltonian_gradient`
**Date:** 2026-02-27

## Overview

The stress tensor (sigma) in tblite is calculated from the Hamiltonian gradient. The key insight is that the stress tensor is the derivative of energy with respect to strain, and it can be computed from the gradient of the Hamiltonian matrix elements with respect to atomic positions.

## Key Formula

The stress tensor is calculated as:
```fortran
sigma = sigma + 0.5_wp * (spread(vec, 1, 3) * spread(dG, 2, 3) &
       + spread(dG, 1, 3) * spread(vec, 2, 3))
```

Where:
- `vec` = displacement vector between atoms (r_i - r_j)
- `dG` = gradient contribution for this atom pair
- The factor of 0.5 accounts for double-counting

This is equivalent to: `sigma += 0.5 * (vec ⊗ dG + dG ⊗ vec)`

## Input Parameters

### Required Inputs
- `mol`: Molecular structure (positions, elements, periodicity)
- `trans`: Lattice translation vectors
- `list`: Neighbor list (adjacency list)
- `bas`: Basis set information
- `h0`: Hamiltonian parameters (hscale, shpoly, rad, etc.)
- `selfenergy`: Diagonal Hamiltonian elements
- `dsedcn`: Derivative of self-energy w.r.t. coordination number
- `pot`: Potential type (vat, vsh, vao, vdp, vqp)
- `pmat`: Density matrix
- `xmat`: Energy-weighted density matrix (wdensity)

### Outputs
- `dEdcn`: Derivative of energy w.r.t. coordination number
- `gradient`: Energy gradient w.r.t. atomic positions
- `sigma`: Stress tensor (3x3)

## Core Algorithm

### 1. Setup and Allocation

```fortran
nspin = size(pmat, 3)
allocate(stmp, dtmp, qtmp, dstmp, ddtmpi, ddtmpj, dqtmpi, dqtmpj)
```

### 2. Main Loop Structure (OpenMP Parallel)

Outer loop over atoms `iat`:
- Get atomic properties (izp, is, inl)
- Inner loop over neighbors `jat`:
  - Get neighbor properties (jzp, js, itr)
  - Calculate displacement `vec` and distance `r2`
  - Calculate `rr` = (r / (rad_i + rad_j))^0.5
  - Loop over shells `ish` on atom i:
    - Loop over shells `jsh` on atom j:
      - Calculate multipole integrals and gradients
      - Calculate Hamiltonian matrix element `hij`
      - Accumulate gradient contribution `dG`

### 3. Multipole Gradient Calculation

The key subroutine is `multipole_grad_cgto` which calculates:
- `stmp`: Overlap integral
- `dtmp`: Dipole integral
- `qtmp`: Quadrupole integral
- `dstmp`: Gradient of overlap integral
- `ddtmpi`, `ddtmpj`: Gradient of dipole integral
- `dqtmpi`, `dqtmpj`: Gradient of quadrupole integral

### 4. Hamiltonian Matrix Element

```fortran
shpolyi = 1.0_wp + h0%shpoly(ish, izp)*rr
shpolyj = 1.0_wp + h0%shpoly(jsh, jzp)*rr
shpoly = shpolyi * shpolyj
dshpoly = (shpolyi * h0%shpoly(jsh, jzp) + shpolyj * h0%shpoly(ish, izp)) &
          * 0.5_wp * rr / r2
hscale = h0%hscale(jsh, ish, jzp, izp)
hs = hscale * shpoly
hij = 0.5_wp * (selfenergy(is+ish) + selfenergy(js+jsh)) * hs
```

### 5. Gradient Accumulation (dG)

The gradient `dG` is accumulated from multiple contributions:

```fortran
! 1. From potential and overlap gradient
sval = - pij * (pot%vao(jj+jao, spin) + pot%vao(ii+iao, spin))
dG = dG + sval * dstmp(:, ij)

! 2. From Hamiltonian and energy-weighted density
sval = 2*hpij - 2*xmat(jj+jao, ii+iao, 1)
dG = dG + sval * dstmp(:, ij)

! 3. From shell polynomial derivative
dG = dG + 2*hpij*stmp(ij) * dsv

! 4. From dipole and quadrupole potentials
dG = dG - pij * matmul(ddtmpi(:, :, ij), pot%vdp(:, iat, 1))
dG = dG - pij * matmul(ddtmpj(:, :, ij), pot%vdp(:, jat, 1))
dG = dG - pij * matmul(dqtmpi(:, :, ij), pot%vqp(:, iat, 1))
dG = dG - pij * matmul(dqtmpj(:, :, ij), pot%vqp(:, jat, 1))
```

### 6. CN Derivative Contribution

```fortran
dhdcni = dsedcn(is+ish) * hs
dhdcnj = dsedcn(js+jsh) * hs
dcni = dcni + dhdcni * pmat(jj+jao, ii+iao, 1) * stmp(ij)
dcnj = dcnj + dhdcnj * pmat(jj+jao, ii+iao, 1) * stmp(ij)
```

### 7. Stress Tensor Assembly

```fortran
sigma = sigma + 0.5_wp * (spread(vec, 1, 3) * spread(dG, 2, 3) &
       + spread(dG, 1, 3) * spread(vec, 2, 3))
```

### 8. Post-Processing CN Contributions

After the main loop, there are additional contributions from CN derivatives:

```fortran
! From CN gradient
call gemv(dcndr, dEdcn, gradient, beta=1.0_wp)
call gemv(dcndL, dEdcn, sigma, beta=1.0_wp)

! From on-site CN contributions
dhdcni = dsedcn(is+ish)
dcni = dcni + dhdcni * pmat(ii+iao, ii+iao, 1)
dEdcn(iat) = dEdcn(iat) + dcni
```

## Additional Stress Contributions

### Coulomb Stress

From `singlepoint.f90`:
```fortran
if (allocated(calc%coulomb)) then
   call calc%coulomb%get_gradient(mol, ccache, wfn, gradient, sigma)
end if
```

### Dispersion Stress

From `singlepoint.f90`:
```fortran
if (allocated(calc%dispersion)) then
   call calc%dispersion%get_gradient(mol, dcache, wfn, gradient, sigma)
end if
```

## Summary of Stress Tensor Components

The total stress tensor is the sum of:

1. **Electronic contribution** (from `get_hamiltonian_gradient`):
   - From overlap gradient and density matrix
   - From energy-weighted density matrix
   - From shell polynomial derivatives
   - From multipole (dipole/quadrupole) gradients

2. **Coulomb contribution** (from `coulomb%get_gradient`):
   - From charge-charge interactions
   - From charge-multipole interactions
   - From multipole-multipole interactions

3. **Dispersion contribution** (from `dispersion%get_gradient`):
   - From D4 dispersion
   - From coordination number derivatives

4. **Coordination number contribution**:
   - Via `dcndL` (CN derivative w.r.t. strain)
   - Via `dEdcn` (energy derivative w.r.t. CN)

Each contribution follows the same pattern: accumulate `dG` for each atom pair, then construct the stress tensor via `sigma += 0.5 * (vec ⊗ dG + dG ⊗ vec)`.
