//! Translation-resolved, real restricted Mulliken exchange.
//!
//! Provenance: g-xTB SI Eqs. 148b, 151 and 153, as transcribed in
//! papers/gxtb-supporting-information.txt, pp. 75–77. Extend each AO index
//! to (cell, AO) BEFORE contracting. A block A[R] is A_(0,R), hence
//! (AB)[R] = sum_T A[T] B[R-T]. No minimum-image operation or cyclic
//! folding is used. Missing blocks are zero, not repeated images.
//!
//! For real reciprocal P, S and gamma, the per-cell restricted energy is
//! E = -1/8 sum_(R,ij) gamma[R]_ij
//!     ((SP)[R]_ij (PS)[R]_ij + P[R]_ij (SPS)[R]_ij).
//! Reverse differentiation of this scalar supplies all three adjoints.
//! The overlap adjoint must be contracted with image-resolved integral
//! derivatives; the kernel adjoint with image-resolved radial derivatives.
//! Pulay terms still belong to the stationary electronic solver.
//!
//! This audit boundary is not a primitive-Gamma SCF replacement. Inputs must
//! contain resolved density blocks and an explicitly converged support. It
//! does not infer missing P[R] from a folded density or certify a bulk limit.

use super::*;
use std::collections::BTreeMap;

/// Integer translations in the physical cell, with real AO blocks.
pub type Blocks = BTreeMap<[i32; 3], Array2<f64>>;

/// Scalar and unconstrained block adjoints, per physical cell.
pub struct Evaluation {
    pub energy: f64,
    /// dE/dP[R]_ij. Its transpose/reversed block is the Fock operator.
    pub density_adjoint: Blocks,
    /// dE/dS[R]_ij, for the explicit integral response.
    pub overlap_adjoint: Blocks,
    /// dE/dgamma[R]_ij, for coordinate and strain response.
    pub kernel_adjoint: Blocks,
}

/// Image coefficients and their contracted explicit geometry response.
pub struct Geometry {
    pub gamma: Blocks,
    pub gradient: Array2<f64>,
    /// dE/d epsilon_ab under x' = (I + epsilon) x; not divided by volume.
    pub deformation_derivative: Array2<f64>,
}

/// Evaluate the recovered molecular radial primitive at every declared image.
/// `support` is fixed integer topology, not a closest-image or moving cutoff.
/// Same-center hardness applies only to the actual R=0 atomic center.
/// The caller must converge the support together with the density sampling.
pub fn geometry(
    structure: &Structure,
    basis: &BasisSet,
    support: &[[i32; 3]],
    adjoint: Option<&Blocks>,
) -> Result<Geometry> {
    if structure.periodic != PeriodicBoundary::Bulk
        || structure.natoms == 0
        || structure.positions.len() != structure.natoms
        || structure.elements.len() != structure.natoms
        || basis.sh2at.len() != basis.nsh
        || basis.ao2sh.len() != basis.nao
        || basis.nsh_at.len() != structure.natoms
        || basis.ish_at.len() != structure.natoms
        || basis.sh2at.iter().any(|&a| a >= structure.natoms)
        || basis.ao2sh.iter().any(|&s| s >= basis.nsh)
        || structure
            .positions
            .iter()
            .any(|p| p.iter().any(|x| !x.is_finite()))
    {
        return Err(Error::InvalidInput(
            "invalid translation exchange geometry/basis".into(),
        ));
    }
    let cell = &structure
        .lattice
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("translation exchange requires a cell".into()))?
        .vectors;
    if cell.iter().any(|x| !x.is_finite()) || cell.try_inverse().is_none() {
        return Err(Error::InvalidInput(
            "invalid translation exchange cell".into(),
        ));
    }
    let mut gamma: Blocks = support
        .iter()
        .map(|&r| (r, Array2::zeros((basis.nao, basis.nao))))
        .collect();
    if gamma.is_empty() || gamma.len() != support.len() {
        return Err(Error::InvalidInput(
            "empty or duplicate exchange image support".into(),
        ));
    }
    validate(&gamma, basis.nao)?;
    if let Some(a) = adjoint {
        validate(a, basis.nao)?;
        if !a.keys().eq(gamma.keys()) {
            return Err(Error::InvalidInput(
                "exchange geometry adjoint support mismatch".into(),
            ));
        }
    }
    let refs = gxtb_mfx_reference_distances_from_tables(structure)?;
    let kernel = mulliken::Kernel::gxtb_2025_defaults();
    let mut gradient = Array2::<f64>::zeros((structure.natoms, 3));
    let mut sigma = Array2::<f64>::zeros((3, 3));
    for (&r, block) in &mut gamma {
        let shift = cell * nalgebra::Vector3::new(r[0] as f64, r[1] as f64, r[2] as f64);
        for ish in 0..basis.nsh {
            for jsh in 0..basis.nsh {
                let ia = basis.sh2at[ish];
                let ja = basis.sh2at[jsh];
                let v = structure.positions[ja] - structure.positions[ia] + shift;
                let distance = v.norm();
                let central = r == [0; 3] && ia == ja;
                if !distance.is_finite() || (!central && distance < 1e-12) {
                    return Err(Error::InvalidInput(
                        "overlapping/nonfinite exchange image".into(),
                    ));
                }
                let u = super::periodic::pair_hardness(structure, basis, ish, jsh, central)?;
                let value = mfx_screened_gamma_from_effective_hardness(
                    distance,
                    refs[[ia, ja]],
                    u,
                    kernel,
                )?;
                let mut weight = 0.0;
                for mu in 0..basis.nao {
                    if basis.ao2sh[mu] == ish {
                        for nu in 0..basis.nao {
                            if basis.ao2sh[nu] == jsh {
                                block[[mu, nu]] = value;
                                if let Some(a) = adjoint {
                                    weight += a[&r][[mu, nu]];
                                }
                            }
                        }
                    }
                }
                if !central && weight != 0.0 {
                    let radial = weight
                        * mfx_screened_gamma_radial_derivative_from_effective_hardness(
                            distance,
                            refs[[ia, ja]],
                            u,
                            kernel,
                        )?
                        / distance;
                    for a in 0..3 {
                        gradient[[ja, a]] += radial * v[a];
                        gradient[[ia, a]] -= radial * v[a];
                        for b in 0..3 {
                            sigma[[a, b]] += radial * v[a] * v[b];
                        }
                    }
                }
            }
        }
    }
    validate(&gamma, basis.nao)?;
    if gradient.iter().chain(sigma.iter()).any(|x| !x.is_finite()) {
        return Err(Error::Numerical(
            "nonfinite exchange geometry response".into(),
        ));
    }
    Ok(Geometry {
        gamma,
        gradient,
        deformation_derivative: sigma,
    })
}

fn add_translation(a: [i32; 3], b: [i32; 3]) -> Result<[i32; 3]> {
    let mut out = [0; 3];
    for i in 0..3 {
        out[i] = a[i]
            .checked_add(b[i])
            .ok_or_else(|| Error::InvalidInput("exchange translation overflow".into()))?;
    }
    Ok(out)
}

fn validate(blocks: &Blocks, n: usize) -> Result<()> {
    for (&r, a) in blocks {
        if a.dim() != (n, n) || a.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidInput(
                "invalid exchange translation block".into(),
            ));
        }
        let mut reverse = [0; 3];
        for i in 0..3 {
            reverse[i] = r[i]
                .checked_neg()
                .ok_or_else(|| Error::InvalidInput("exchange translation overflow".into()))?;
        }
        let partner = blocks.get(&reverse).ok_or_else(|| {
            Error::InvalidInput("exchange support lacks reverse translation".into())
        })?;
        if partner.dim() != (n, n)
            || a.indexed_iter()
                .any(|((i, j), &x)| (x - partner[[j, i]]).abs() > 1e-12 * (1.0 + x.abs()))
        {
            return Err(Error::InvalidInput(
                "exchange blocks violate reciprocity".into(),
            ));
        }
    }
    Ok(())
}

fn convolution(a: &Blocks, b: &Blocks, n: usize) -> Result<Blocks> {
    let mut out = Blocks::new();
    for (&r, x) in a {
        for (&t, y) in b {
            *out.entry(add_translation(r, t)?)
                .or_insert_with(|| Array2::zeros((n, n))) += &x.dot(y);
        }
    }
    Ok(out)
}

fn zeros_like(a: &Blocks) -> Blocks {
    a.iter()
        .map(|(&r, x)| (r, Array2::zeros(x.dim())))
        .collect()
}

fn reverse_convolution(
    a: &Blocks,
    b: &Blocks,
    adjoint: &Blocks,
    da: &mut Blocks,
    db: &mut Blocks,
) -> Result<()> {
    for (&r, x) in a {
        for (&t, y) in b {
            if let Some(g) = adjoint.get(&add_translation(r, t)?) {
                *da.get_mut(&r).expect("source support") += &g.dot(&y.t());
                *db.get_mut(&t).expect("source support") += &x.t().dot(g);
            }
        }
    }
    Ok(())
}

/// Evaluate the finite-support restriction of the infinite translation scalar.
/// Spin-summed restricted P is used, matching the existing SI153 implementation.
/// Supports are explicit and independent; no density or overlap normalization
/// is imposed here, allowing variational derivative checks off stationarity.
pub fn evaluate(overlap: &Blocks, density: &Blocks, gamma: &Blocks) -> Result<Evaluation> {
    let n = overlap.get(&[0; 3]).map(|a| a.nrows()).unwrap_or(0);
    if n == 0 || density.is_empty() || gamma.is_empty() {
        return Err(Error::InvalidInput(
            "empty exchange translation domain".into(),
        ));
    }
    for blocks in [overlap, density, gamma] {
        validate(blocks, n)?;
    }
    let sp = convolution(overlap, density, n)?;
    let sps = convolution(&sp, overlap, n)?;
    let mut dp = zeros_like(density);
    let mut ds = zeros_like(overlap);
    let mut dg = zeros_like(gamma);
    let mut da = zeros_like(&sp);
    let mut db = zeros_like(&sps);
    let mut energy = 0.0;
    for (&r, g) in gamma {
        for ((i, j), &coefficient) in g.indexed_iter() {
            let a = sp.get(&r).map_or(0.0, |x| x[[i, j]]);
            let ps = sp.get(&r.map(|v| -v)).map_or(0.0, |x| x[[j, i]]);
            let p = density.get(&r).map_or(0.0, |x| x[[i, j]]);
            let b = sps.get(&r).map_or(0.0, |x| x[[i, j]]);
            let weight = -0.125 * (a * ps + p * b);
            energy += coefficient * weight;
            dg.get_mut(&r).expect("kernel support")[[i, j]] = weight;
            if let Some(x) = da.get_mut(&r) {
                x[[i, j]] -= 0.25 * coefficient * ps;
            }
            if let Some(x) = dp.get_mut(&r) {
                x[[i, j]] -= 0.125 * coefficient * b;
            }
            if let Some(x) = db.get_mut(&r) {
                x[[i, j]] -= 0.125 * coefficient * p;
            }
        }
    }
    reverse_convolution(&sp, overlap, &db, &mut da, &mut ds)?;
    reverse_convolution(overlap, density, &da, &mut ds, &mut dp)?;
    // The scalar above uses reciprocity. Project its ambient derivatives onto
    // that linear subspace so the returned density adjoint is the physical Fock.
    for blocks in [&mut dp, &mut ds, &mut dg] {
        let original = blocks.clone();
        for (&r, a) in blocks.iter_mut() {
            let b = &original[&r.map(|v| -v)];
            for ((i, j), x) in a.indexed_iter_mut() {
                *x = 0.5 * (*x + b[[j, i]]);
            }
        }
    }
    if !energy.is_finite()
        || [&dp, &ds, &dg]
            .iter()
            .any(|b| b.values().any(|a| a.iter().any(|x| !x.is_finite())))
    {
        return Err(Error::Numerical(
            "nonfinite translation exchange response".into(),
        ));
    }
    Ok(Evaluation {
        energy,
        density_adjoint: dp,
        overlap_adjoint: ds,
        kernel_adjoint: dg,
    })
}

