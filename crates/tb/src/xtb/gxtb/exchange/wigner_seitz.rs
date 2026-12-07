//! Wigner-Seitz regularization of the SI 148/149 Mulliken point kernel.
//!
//! Sundararaman/Arias, PRB 87, 165122 (2013), Sec. II A, Eqs. 10-12:
//! replace the periodized interaction by its single-supercell WS restriction.
//! Here each SI 148 Coulomb endpoint is an atomic monopole. Its periodized
//! WS-restricted interaction is gamma(min_L |R_AB+L|). All four placements in
//! SI 153 use this same symmetric coefficient; the dense algebra is unchanged.
//! This is a finite-size approximation with a cell-dependent support. Increasing
//! the actual electronic supercell remains necessary for bulk convergence.
//!
//! Geometry work occurs during coefficient construction, outside the SCF loop.
//! No image list, additional AO matrix, density transform, or unsafe code is used.
//! Exact WS-face ties have a continuous energy and a generally nonunique
//! derivative. We return the equal-weight branch response there; away from ties
//! the response is the analytic derivative of the unique nearest-image energy.
use super::*;
use nalgebra::{Matrix3, Vector3};

const MAX_PAIR_CANDIDATES: usize = 32_768;

#[derive(Clone, Copy, Default)]
struct Nearest {
    r2: f64,
    vector: Vector3<f64>,
    dyad: Matrix3<f64>,
}

struct Cell {
    vectors: Matrix3<f64>,
    inverse: Matrix3<f64>,
    reciprocal_norm: [f64; 3],
}

impl Cell {
    fn new(s: &Structure) -> Result<Self> {
        if s.periodic != PeriodicBoundary::Bulk
            || s.natoms == 0
            || s.positions.len() != s.natoms
            || s.elements.len() != s.natoms
            || !s.positions.iter().all(|p| p.iter().all(|x| x.is_finite()))
        {
            return Err(Error::InvalidInput(
                "WS exchange requires a finite nonempty bulk geometry".into(),
            ));
        }
        let vectors = s
            .lattice
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("WS exchange requires a lattice".into()))?
            .vectors;
        if !vectors.iter().all(|x| x.is_finite()) {
            return Err(Error::InvalidInput(
                "WS exchange lattice is nonfinite".into(),
            ));
        }
        let inverse = vectors
            .try_inverse()
            .ok_or_else(|| Error::InvalidInput("WS exchange lattice is singular".into()))?;
        let reciprocal_norm = std::array::from_fn(|i| inverse.row(i).norm());
        if !reciprocal_norm.iter().all(|x| x.is_finite() && *x > 0.0) {
            return Err(Error::InvalidInput(
                "WS exchange reciprocal metric is invalid".into(),
            ));
        }
        Ok(Self {
            vectors,
            inverse,
            reciprocal_norm,
        })
    }

    fn nearest<const RESPONSE: bool>(&self, delta: Vector3<f64>) -> Result<Nearest> {
        let mut f = self.inverse * delta;
        if !f
            .iter()
            .all(|x| x.is_finite() && x.abs() < (1_u64 << 40) as f64)
        {
            return Err(Error::InvalidInput(
                "WS exchange coordinates exceed fractional precision budget".into(),
            ));
        }
        // Fractional wrapping supplies an upper bound only. For a skew cell it
        // can be different from the Euclidean closest lattice representative.
        f.apply(|x| *x -= x.round());
        let initial = self.vectors * f;
        let upper2 = initial.norm_squared();
        let tolerance = 64.0 * f64::EPSILON * upper2.max(1.0);
        let radius = (upper2 + tolerance).sqrt();
        let mut lo = [0_i32; 3];
        let mut hi = [0_i32; 3];
        let mut count = 1_usize;
        for a in 0..3 {
            let span = self.reciprocal_norm[a] * radius + 32.0 * f64::EPSILON;
            if !span.is_finite() || span > MAX_PAIR_CANDIDATES as f64 {
                return Err(Error::InvalidInput(
                    "WS exchange cell requires lattice reduction".into(),
                ));
            }
            // If |L(f-n)| <= radius, |f_a-n_a| <= |row_a(L^-1)| radius.
            lo[a] = (f[a] - span).ceil() as i32;
            hi[a] = (f[a] + span).floor() as i32;
            let width = (hi[a] as i64 - lo[a] as i64 + 1).max(0) as usize;
            count = count
                .checked_mul(width)
                .ok_or_else(|| Error::InvalidInput("WS exchange search extent overflow".into()))?;
        }
        if count == 0 || count > MAX_PAIR_CANDIDATES {
            return Err(Error::InvalidInput(
                "WS exchange closest-vector budget exceeded; reduce lattice basis".into(),
            ));
        }
        let mut best = f64::INFINITY;
        let mut sum = Vector3::zeros();
        let mut dyad = Matrix3::zeros();
        let mut ties = 0_usize;
        for x in lo[0]..=hi[0] {
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    let v = self.vectors
                        * Vector3::new(f[0] - x as f64, f[1] - y as f64, f[2] - z as f64);
                    let r2 = v.norm_squared();
                    if r2 < best - tolerance {
                        best = r2;
                        ties = 0;
                        if RESPONSE {
                            sum.fill(0.0);
                            dyad.fill(0.0);
                        }
                    }
                    if (r2 - best).abs() <= tolerance {
                        best = best.min(r2);
                        ties += 1;
                        if RESPONSE {
                            sum += v;
                            for a in 0..3 {
                                for b in 0..3 {
                                    dyad[(a, b)] += v[a] * v[b];
                                }
                            }
                        }
                    }
                }
            }
        }
        if ties == 0 || !best.is_finite() {
            return Err(Error::Numerical(
                "WS exchange closest-vector search failed".into(),
            ));
        }
        if RESPONSE {
            let scale = 1.0 / ties as f64;
            sum *= scale;
            dyad *= scale;
        }
        Ok(Nearest {
            r2: best,
            vector: sum,
            dyad,
        })
    }
}

/// Build shell coefficients and, when requested, their explicit AO-adjoint response.
/// The same scalar primitive owns all four SI 153 gamma placements.
pub fn mfx(
    structure: &Structure,
    basis: &BasisSet,
    adjoint: Option<ArrayView2<'_, f64>>,
) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>)> {
    if let Some(a) = adjoint {
        if a.dim() != (basis.nao, basis.nao) || !a.iter().all(|x| x.is_finite()) {
            return Err(Error::InvalidInput(
                "WS exchange AO adjoint is invalid".into(),
            ));
        }
        build::<true>(structure, basis, Some(a))
    } else {
        build::<false>(structure, basis, None)
    }
}

fn build<const RESPONSE: bool>(
    structure: &Structure,
    basis: &BasisSet,
    adjoint: Option<ArrayView2<'_, f64>>,
) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>)> {
    let cell = Cell::new(structure)?;
    if basis.nsh_at.len() != structure.natoms || basis.ish_at.len() != structure.natoms {
        return Err(Error::InvalidInput(
            "WS exchange structure/basis extent mismatch".into(),
        ));
    }
    let k = mulliken::Kernel::gxtb_2025_defaults();
    let refs = gxtb_mfx_reference_distances_from_tables(structure)?;
    let weights = if let Some(a) = adjoint {
        let mut w = Array2::<f64>::zeros((basis.nsh, basis.nsh));
        for ((i, j), &v) in a.indexed_iter() {
            w[[basis.ao2sh[i], basis.ao2sh[j]]] += v;
        }
        Some(w)
    } else {
        None
    };
    let mut gamma = Array2::zeros((basis.nsh, basis.nsh));
    let mut gradient = Array2::zeros((structure.natoms, 3));
    let mut sigma = Array2::zeros((3, 3));
    // One closest-vector search per unordered atom pair, shared by all shells.
    for ia in 0..structure.natoms {
        for ja in 0..=ia {
            let near = if ia == ja {
                Nearest::default()
            } else {
                cell.nearest::<RESPONSE>(structure.positions[ia] - structure.positions[ja])?
            };
            if ia != ja && near.r2 < 1e-24 {
                return Err(Error::InvalidInput(
                    "WS exchange has overlapping periodic atoms".into(),
                ));
            }
            let r = near.r2.sqrt();
            let r0 = refs[[ia, ja]];
            let mut pair_radial = 0.0;
            for il in 0..basis.nsh_at[ia] {
                let ish = basis.ish_at[ia] + il;
                for jl in 0..basis.nsh_at[ja] {
                    let jsh = basis.ish_at[ja] + jl;
                    if jsh > ish {
                        continue;
                    }
                    let u = super::periodic::pair_hardness(structure, basis, ish, jsh, ia == ja)?;
                    let value = mfx_screened_gamma_from_effective_hardness(r, r0, u, k)?;
                    gamma[[ish, jsh]] = value;
                    gamma[[jsh, ish]] = value;
                    if RESPONSE && r > 1e-12 {
                        let w = weights.as_ref().expect("response weights");
                        let weight = w[[ish, jsh]] + if ish == jsh { 0.0 } else { w[[jsh, ish]] };
                        if weight != 0.0 {
                            pair_radial += weight
                                * mfx_screened_gamma_radial_derivative_from_effective_hardness(
                                    r, r0, u, k,
                                )?
                                / r;
                        }
                    }
                }
            }
            if RESPONSE && pair_radial != 0.0 {
                for a in 0..3 {
                    let g = pair_radial * near.vector[a];
                    gradient[[ia, a]] += g;
                    gradient[[ja, a]] -= g;
                    for b in 0..3 {
                        sigma[[a, b]] += pair_radial * near.dyad[(a, b)];
                    }
                }
            }
        }
    }
    Ok((gamma, gradient, sigma))
}

/// WS-restricted finite BO pair kernel, with zero same-site interaction.
///
/// Radial provenance: released get_gbocorr_0d, constructor slot 0x450,
/// as recovered in mulliken::gxtb_bocorr_damping_matrix_from_tables.
/// The finite-supercell approximation retains one coefficient per ordered
/// atom pair. Equal-distance WS images are branches of that coefficient;
/// their derivative is averaged, and their values are never added.
/// Bond multiplicities in periodic overlap/H0 remain unchanged. This domain
/// prescription requires convergence with the actual electronic supercell.
/// See docs/gxtb-periodic-bo-exchange-diagnosis-2026-10-10.md.
#[allow(dead_code)]
pub fn bocorr(
    structure: &Structure,
    adjoint: Option<ArrayView2<'_, f64>>,
) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>)> {
    if let Some(a) = adjoint {
        if a.dim() != (structure.natoms, structure.natoms)
            || !a.iter().all(|x| x.is_finite())
        {
            return Err(Error::InvalidInput("WS BO adjoint is invalid".into()));
        }
        build_bocorr::<true>(structure, Some(a))
    } else {
        build_bocorr::<false>(structure, None)
    }
}

#[allow(dead_code)]
fn build_bocorr<const RESPONSE: bool>(
    structure: &Structure,
    adjoint: Option<ArrayView2<'_, f64>>,
) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>)> {
    let cell = Cell::new(structure)?;
    let refs = gxtb_mfx_reference_distances_from_tables(structure)?;
    let params = gxtb_mfx_atom_parameters_from_tables(structure)?;
    let strengths = gxtb_bocorr_pair_strength_from_atom_parameters(&params)?;
    let radii = gxtb_bocorr_pair_radius_from_atom_parameters(&params)?;
    let nat = structure.natoms;
    let mut out = Array2::zeros((nat, nat));
    let mut gradient = Array2::zeros((nat, 3));
    let mut sigma = Array2::zeros((3, 3));
    for i in 0..nat {
        for j in 0..i {
            let r0 = refs[[i, j]];
            let strength = strengths[[i, j]];
            let radius = radii[[i, j]];
            if !r0.is_finite() || r0 <= 0.0
                || !strength.is_finite() || !radius.is_finite()
            {
                return Err(Error::InvalidInput("WS BO pair parameters are invalid".into()));
            }
            let near = cell.nearest::<RESPONSE>(structure.positions[i] - structure.positions[j])?;
            if near.r2 < 1e-24 {
                return Err(Error::InvalidInput("WS BO has overlapping periodic atoms".into()));
            }
            let r = near.r2.sqrt();
            let a = GXTB_BOCORR_DAMPING_STEEPNESS / r0;
            let x = a * (r - radius);
            let value = 0.5 * strength * libm::erfc(x);
            if !value.is_finite() {
                return Err(Error::Numerical("WS BO coefficient is nonfinite".into()));
            }
            out[[i, j]] = value;
            out[[j, i]] = value;
            if RESPONSE {
                let w = adjoint.expect("BO response adjoint");
                let weight = w[[i, j]] + w[[j, i]];
                if weight != 0.0 {
                    let radial = -strength * a / std::f64::consts::PI.sqrt()
                        * (-x * x).exp() * weight / r;
                    for u in 0..3 {
                        let g = radial * near.vector[u];
                        gradient[[i, u]] += g;
                        gradient[[j, u]] -= g;
                        for v in 0..3 {
                            sigma[[u, v]] += radial * near.dyad[(u, v)];
                        }
                    }
                }
            }
        }
    }
    Ok((out, gradient, sigma))
}
