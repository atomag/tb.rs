//! Physical WS-regularized Gamma exchange and short-ranged BO geometry.
//!
//! The MFX coefficient and its derivative use wigner_seitz::mfx. The former
//! infinite image-summed MFX is retained only for explicit audit comparisons.
//! BO uses the same WS domain with the unchanged get_gbocorr_0d radial primitive.
//! All dense density-dependent SI153/159 contractions are unchanged.
use super::*;
#[cfg(feature = "gxtb-audit")]
use mctc::lattice::lattice_translations_for_cutoff;
#[cfg(feature = "gxtb-audit")]
use nalgebra::Vector3;

#[cfg(feature = "gxtb-audit")]
const TAIL_TOLERANCE: f64 = 1.0e-14;
#[cfg(feature = "gxtb-audit")]
const SWITCH_WIDTH: f64 = 1.0;
#[cfg(feature = "gxtb-audit")]
const MAX_IMAGES: usize = 2_000_000;

#[cfg(feature = "gxtb-audit")]
struct Geometry {
    images: Vec<[f64; 3]>,
    packing_radius: f64,
}

#[cfg(feature = "gxtb-audit")]
fn geometry(structure: &Structure, cutoff: f64) -> Result<Geometry> {
    if structure.periodic != PeriodicBoundary::Bulk
        || structure.natoms == 0
        || structure.positions.len() != structure.natoms
    {
        return Err(Error::InvalidInput(
            "periodic exchange requires a nonempty bulk structure".into(),
        ));
    }
    let lattice = structure
        .lattice
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("periodic exchange requires a lattice".into()))?;
    let inverse = lattice
        .vectors
        .try_inverse()
        .ok_or_else(|| Error::InvalidInput("periodic exchange lattice is singular".into()))?;
    if !inverse.iter().all(|v| v.is_finite())
        || !structure
            .positions
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite()))
    {
        return Err(Error::InvalidInput(
            "periodic exchange geometry is nonfinite".into(),
        ));
    }
    // ||L*n|| >= ||n||/||L^-1||_F. Balls with this half-radius cannot overlap.
    let packing_radius = 0.5 / inverse.norm();
    let mut low = structure.positions[0].coords;
    let mut high = low;
    for p in &structure.positions {
        for a in 0..3 {
            low[a] = low[a].min(p[a]);
            high[a] = high[a].max(p[a]);
        }
    }
    let search = cutoff + (high - low).norm();
    let mut extent = 1usize;
    for a in 0..3 {
        let bound = (inverse.row(a).norm() * search).ceil() + 1.0;
        if !bound.is_finite() || bound > (usize::MAX / 2 - 1) as f64 {
            return Err(Error::InvalidInput(
                "periodic exchange image extent overflows".into(),
            ));
        }
        extent = extent
            .checked_mul(2 * (bound as usize) + 1)
            .ok_or_else(|| {
                Error::InvalidInput("periodic exchange image extent overflows".into())
            })?;
    }
    if extent > MAX_IMAGES {
        return Err(Error::InvalidInput(format!(
            "periodic exchange requires {extent} candidate images, above {MAX_IMAGES}"
        )));
    }
    let images = lattice_translations_for_cutoff(structure, search)
        .map_err(|e| Error::InvalidInput(format!("periodic exchange images: {e}")))?;
    Ok(Geometry {
        images,
        packing_radius,
    })
}

#[cfg(feature = "gxtb-audit")]
fn packing_radius(structure: &Structure) -> Result<f64> {
    let l = structure
        .lattice
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("periodic exchange requires a lattice".into()))?;
    let inv = l
        .vectors
        .try_inverse()
        .ok_or_else(|| Error::InvalidInput("periodic exchange lattice is singular".into()))?;
    let rho = 0.5 / inv.norm();
    if rho.is_finite() && rho > 0.0 {
        Ok(rho)
    } else {
        Err(Error::InvalidInput(
            "periodic exchange packing bound is invalid".into(),
        ))
    }
}

#[cfg(feature = "gxtb-audit")]
fn support_radius(beta: f64, hardness: f64, rho: f64) -> Result<f64> {
    if !beta.is_finite() || beta >= 0.0 || !hardness.is_finite() || hardness <= 0.0 {
        return Err(Error::InvalidInput("periodic MFX needs a proven exponentially decaying kernel; nonnegative beta requires a separate long-range treatment".into()));
    }
    let b = -beta;
    let mut radius = 2.0 * rho + 40.0 / b;
    // Disjoint packing balls bound the entire omitted lattice sum by
    // 3 U/rho^3 exp[-b(R-2rho)] [(R-rho)^2/b+2(R-rho)/b^2+2/b^3].
    // The switch acts only AFTER that tail is below the declared tolerance.
    for _ in 0..64 {
        let x = radius - rho;
        let log_bound = (3.0 * hardness).ln() - 3.0 * rho.ln() - b * (radius - 2.0 * rho)
            + (x * x / b + 2.0 * x / (b * b) + 2.0 / (b * b * b)).ln();
        if log_bound <= TAIL_TOLERANCE.ln() {
            return Ok(radius.ceil() + SWITCH_WIDTH);
        }
        radius += 1.0 / b;
    }
    Err(Error::Numerical(
        "periodic MFX support bound did not close".into(),
    ))
}

#[cfg(feature = "gxtb-audit")]
fn switch(r: f64, cutoff: f64) -> (f64, f64) {
    if r <= cutoff - SWITCH_WIDTH {
        (1.0, 0.0)
    } else if r >= cutoff {
        (0.0, 0.0)
    } else {
        let x = (cutoff - r) / SWITCH_WIDTH;
        (
            x * x * x * (10.0 + x * (-15.0 + 6.0 * x)),
            -30.0 * x * x * (1.0 - x) * (1.0 - x) / SWITCH_WIDTH,
        )
    }
}

pub(super) fn pair_hardness(
    structure: &Structure,
    basis: &BasisSet,
    ish: usize,
    jsh: usize,
    central: bool,
) -> Result<f64> {
    let ia = basis.sh2at[ish];
    let ja = basis.sh2at[jsh];
    let il = ish - basis.ish_at[ia];
    let jl = jsh - basis.ish_at[ja];
    let zi = structure.elements[ia].atomic_number() as usize;
    let zj = structure.elements[ja].atomic_number() as usize;
    let ui = gxtb_mfx_shell_hardness(zi, il)
        .ok_or_else(|| Error::InvalidInput("missing periodic MFX shell hardness".into()))?;
    let uj = gxtb_mfx_shell_hardness(zj, jl)
        .ok_or_else(|| Error::InvalidInput("missing periodic MFX shell hardness".into()))?;
    let xi = gxtb_mfx_average_exponent(zi, il)
        .ok_or_else(|| Error::InvalidInput("missing periodic MFX average exponent".into()))?;
    let xj = gxtb_mfx_average_exponent(zj, jl)
        .ok_or_else(|| Error::InvalidInput("missing periodic MFX average exponent".into()))?;
    gxtb_mfx_effective_pair_hardness(
        ui,
        uj,
        mfx_pair_average_exponent(xi, xj)?,
        il,
        jl,
        central && ish == jsh,
    )
}

/// Physical periodic shell gamma and its matching geometry derivative.
pub(crate) fn mfx(
    structure: &Structure,
    basis: &BasisSet,
    adjoint: Option<ArrayView2<'_, f64>>,
) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>)> {
    super::wigner_seitz::mfx(structure, basis, adjoint)
}

/// Historical raw finite-BvK image sum for characterization and A/B tests.
/// This path is excluded from production builds and from runtime selection.
#[cfg(feature = "gxtb-audit")]
pub fn mfx_lattice_sum(
    structure: &Structure,
    basis: &BasisSet,
    adjoint: Option<ArrayView2<'_, f64>>,
) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>)> {
    let k = mulliken::Kernel::gxtb_2025_defaults();
    if k.radial_power != 1.0
        || !(0.0..=1.0).contains(&k.fock_exchange_fraction)
        || k.range_separation < 0.0
    {
        return Err(Error::InvalidInput(
            "periodic MFX support proof requires the declared radial-power-one kernel".into(),
        ));
    }
    let refs = gxtb_mfx_reference_distances_from_tables(structure)?;
    let rho = packing_radius(structure)?;
    let mut pair = Vec::with_capacity(basis.nsh * (basis.nsh + 1) / 2);
    let mut radius = 0.0_f64;
    for ish in 0..basis.nsh {
        for jsh in 0..=ish {
            let ia = basis.sh2at[ish];
            let ja = basis.sh2at[jsh];
            let r0 = refs[[ia, ja]];
            let beta = k.screening_intercept + k.screening_reference_distance_slope * r0;
            let u = pair_hardness(structure, basis, ish, jsh, false)?;
            let central = pair_hardness(structure, basis, ish, jsh, true)?;
            let cutoff = support_radius(beta, u.max(central), rho)?;
            radius = radius.max(cutoff);
            pair.push((ish, jsh, ia, ja, r0, beta, u, central, cutoff));
        }
    }
    let geo = geometry(structure, radius)?;
    debug_assert_eq!(geo.packing_radius.to_bits(), rho.to_bits());
    let mut weights = Array2::<f64>::zeros((basis.nsh, basis.nsh));
    if let Some(a) = adjoint {
        if a.dim() != (basis.nao, basis.nao) || !a.iter().all(|v| v.is_finite()) {
            return Err(Error::InvalidInput(
                "periodic MFX AO adjoint is invalid".into(),
            ));
        }
        for ((mu, nu), &value) in a.indexed_iter() {
            weights[[basis.ao2sh[mu], basis.ao2sh[nu]]] += value;
        }
    }
    let mut gamma = Array2::zeros((basis.nsh, basis.nsh));
    let mut gradient = Array2::zeros((structure.natoms, 3));
    let mut sigma = Array2::zeros((3, 3));
    for (ish, jsh, ia, ja, r0, _beta, u, central, cutoff) in pair {
        let mut value = 0.0;
        let delta = structure.positions[ia] - structure.positions[ja];
        let weight = weights[[ish, jsh]] + if ish == jsh { 0.0 } else { weights[[jsh, ish]] };
        for t in &geo.images {
            let v = [delta[0] + t[0], delta[1] + t[1], delta[2] + t[2]];
            let r2 = v.iter().map(|x| x * x).sum::<f64>();
            if r2 >= cutoff * cutoff {
                continue;
            }
            let r = r2.sqrt();
            let self_center = ia == ja && t.iter().all(|&x| x == 0.0);
            if r2 < 1e-24 && !self_center {
                return Err(Error::InvalidInput(
                    "periodic MFX has overlapping distinct atoms".into(),
                ));
            }
            let hard = if self_center { central } else { u };
            let f = mfx_screened_gamma_from_effective_hardness(r, r0, hard, k)?;
            let (s, ds) = switch(r, cutoff);
            value += s * f;
            if weight != 0.0 && r > 1e-12 {
                let df =
                    mfx_screened_gamma_radial_derivative_from_effective_hardness(r, r0, hard, k)?;
                let radial = weight * (s * df + ds * f) / r;
                for a in 0..3 {
                    let g = radial * v[a];
                    gradient[[ia, a]] += g;
                    gradient[[ja, a]] -= g;
                    for b in 0..3 {
                        sigma[[a, b]] += g * v[b];
                    }
                }
            }
        }
        gamma[[ish, jsh]] = value;
        gamma[[jsh, ish]] = value;
    }
    Ok((gamma, gradient, sigma))
}

/// Expand the periodic shell kernel to the existing AO table interface.
pub(crate) fn ao_gamma(structure: &Structure, basis: &BasisSet) -> Result<Array2<f64>> {
    let (shell, _, _) = mfx(structure, basis, None)?;
    Ok(Array2::from_shape_fn((basis.nao, basis.nao), |(i, j)| {
        shell[[basis.ao2sh[i], basis.ao2sh[j]]]
    }))
}

/// WS BO damping and matching coordinate/strain adjoint.
pub(crate) fn bocorr(
    structure: &Structure,
    adjoint: Option<ArrayView2<'_, f64>>,
) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>)> {
    super::wigner_seitz::bocorr(structure, adjoint)
}

/// Historical coherent image-summed BO, retained exclusively for audit.
#[cfg(feature = "gxtb-audit")]
pub fn bocorr_lattice_sum(
    structure: &Structure,
    adjoint: Option<ArrayView2<'_, f64>>,
) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>)> {
    let refs = gxtb_mfx_reference_distances_from_tables(structure)?;
    let params = gxtb_mfx_atom_parameters_from_tables(structure)?;
    let strengths = gxtb_bocorr_pair_strength_from_atom_parameters(&params)?;
    let radii = gxtb_bocorr_pair_radius_from_atom_parameters(&params)?;
    let mut cutoff = 0.0_f64;
    for ((i, j), &r0) in refs.indexed_iter() {
        if r0 <= 0.0 {
            return Err(Error::InvalidInput(
                "periodic BO reference radius is invalid".into(),
            ));
        }
        cutoff = cutoff.max(radii[[i, j]] + 12.0 * r0 / GXTB_BOCORR_DAMPING_STEEPNESS);
    }
    let geo = geometry(structure, cutoff)?;
    let nat = structure.natoms;
    if let Some(a) = adjoint {
        if a.dim() != (nat, nat) || !a.iter().all(|v| v.is_finite()) {
            return Err(Error::InvalidInput("periodic BO adjoint is invalid".into()));
        }
    }
    let mut out = Array2::zeros((nat, nat));
    let mut gradient = Array2::zeros((nat, 3));
    let mut sigma = Array2::zeros((3, 3));
    for i in 0..nat {
        for j in 0..=i {
            let delta = structure.positions[i] - structure.positions[j];
            let a = GXTB_BOCORR_DAMPING_STEEPNESS / refs[[i, j]];
            let weight = adjoint.map_or(0.0, |w| w[[i, j]] + if i == j { 0.0 } else { w[[j, i]] });
            let mut value = 0.0;
            for t in &geo.images {
                if i == j && t.iter().all(|&x| x == 0.0) {
                    continue;
                }
                let v = Vector3::new(delta[0] + t[0], delta[1] + t[1], delta[2] + t[2]);
                let r = v.norm();
                if r >= cutoff {
                    continue;
                }
                if r < 1e-12 {
                    return Err(Error::InvalidInput(
                        "periodic BO has overlapping distinct atoms".into(),
                    ));
                }
                let x = a * (r - radii[[i, j]]);
                value += 0.5 * strengths[[i, j]] * libm::erfc(x);
                if weight != 0.0 {
                    let df = -strengths[[i, j]] * a / std::f64::consts::PI.sqrt()
                        * (-x * x).exp()
                        * weight
                        / r;
                    for u in 0..3 {
                        let g = df * v[u];
                        gradient[[i, u]] += g;
                        gradient[[j, u]] -= g;
                        for w in 0..3 {
                            sigma[[u, w]] += g * v[w];
                        }
                    }
                }
            }
            out[[i, j]] = value;
            out[[j, i]] = value;
        }
    }
    Ok((out, gradient, sigma))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Lattice};
    use nalgebra::{Matrix3, Point3};
    fn fixture() -> (Structure, BasisSet) {
        let s = Structure::new(
            vec![Element::Hydrogen; 2],
            vec![Point3::new(0.2, 0.3, 0.4), Point3::new(2.1, 0.8, 0.6)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(15.0, 0.7, 0.3, 0.0, 16.0, 0.8, 0.0, 0.0, 17.0)),
            PeriodicBoundary::Bulk,
        );
        let b = BasisSet::new_gfn2(&s).unwrap();
        (s, b)
    }
    #[test]
    fn actual_all_element_exchange_tails_are_exponential() {
        let elements = (1..=103)
            .map(|z| Element::from_atomic_number(z).unwrap())
            .collect::<Vec<_>>();
        let s = Structure::new(elements, vec![Point3::origin(); 103]).unwrap();
        let r = gxtb_mfx_reference_distances_from_tables(&s).unwrap();
        let k = mulliken::Kernel::gxtb_2025_defaults();
        let max_beta = r
            .iter()
            .map(|&r0| k.screening_intercept + k.screening_reference_distance_slope * r0)
            .fold(f64::NEG_INFINITY, f64::max);
        println!("MFX_ALL_ELEMENT_MAX_BETA {max_beta:e}");
        assert!(max_beta < 0.0);
    }
    #[test]
    fn periodic_exchange_primitives_differentiate_energy_and_recover_finite_limit() {
        let (s, b) = fixture();
        let a = Array2::from_shape_fn((b.nao, b.nao), |(i, j)| {
            if i == j {
                0.3 + 0.1 * i as f64
            } else {
                0.17
            }
        });
        let ba = ndarray::array![[0.2, 0.1], [0.1, 0.3]];
        let (g, d, ds) = mfx(&s, &b, Some(a.view())).unwrap();
        let (bo, bd, bds) = bocorr(&s, Some(ba.view())).unwrap();
        assert!(g[[0, 1]] > 0.01 && bo[[0, 1]] != 0.0);
        let scalar = |t: &Structure| {
            let ga = ao_gamma(t, &b).unwrap();
            let (bo, _, _) = bocorr(t, None).unwrap();
            (&ga * &a).sum() + (&bo * &ba).sum()
        };
        let h = 1e-5;
        let mut worst = 0.0_f64;
        for atom in 0..s.natoms {
            for axis in 0..3 {
                let mut p = s.clone();
                let mut m = s.clone();
                p.positions[atom][axis] += h;
                m.positions[atom][axis] -= h;
                let fd = (scalar(&p) - scalar(&m)) / (2.0 * h);
                worst = worst.max((fd - d[[atom, axis]] - bd[[atom, axis]]).abs());
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                let deform = |sign: f64| {
                    let mut t = s.clone();
                    let mut f = Matrix3::identity();
                    f[(i, j)] += sign * h;
                    t.lattice = Some(Lattice::new(f * s.lattice.as_ref().unwrap().vectors));
                    for p in &mut t.positions {
                        *p = Point3::from(f * p.coords);
                    }
                    t
                };
                let fd = (scalar(&deform(1.0)) - scalar(&deform(-1.0))) / (2.0 * h);
                worst = worst.max((fd - ds[[i, j]] - bds[[i, j]]).abs());
            }
        }
        println!("PERIODIC_EXCHANGE_PRIMITIVE_DERIVATIVE max_error={worst:e}");
        assert!(worst < 2e-7);
        let mut dilute = s.clone();
        dilute.lattice = Some(Lattice::new(Matrix3::identity() * 300.0));
        let reference = gxtb_mfx_reference_distances_from_tables(&dilute).unwrap();
        let finite = gxtb_mfx_ao_gamma_from_tables(
            &dilute,
            &b,
            reference.view(),
            mulliken::Kernel::gxtb_2025_defaults(),
        )
        .unwrap();
        let periodic = ao_gamma(&dilute, &b).unwrap();
        let error = (&periodic - &finite)
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        println!("PERIODIC_EXCHANGE_MOLECULAR_LIMIT {error:e}");
        assert!(error < 1e-11);
    }
}
