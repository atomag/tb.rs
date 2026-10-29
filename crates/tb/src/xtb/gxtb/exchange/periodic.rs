//! Gamma-only periodic exchange and short-ranged BO geometry.
//!
//! Production Gamma exchange requires fixed real-space truncation radii.
//! The coefficient and geometry response share the C2 kernel in `truncated`.
//! Historical nearest-image and untruncated coefficients remain audit references.
//! BO follows the captured periodic zero-matrix dispatch; get_gbocorr_0d is
//! confined to molecular execution.
//! All dense density-dependent SI153/159 contractions are unchanged.
use super::*;
pub mod truncated;
#[cfg(any(test, feature = "gxtb-audit"))]
use mctc::lattice::lattice_translations_for_cutoff;
#[cfg(feature = "gxtb-audit")]
use nalgebra::Vector3;

#[cfg(any(test, feature = "gxtb-audit"))]
const TAIL_TOLERANCE: f64 = 1.0e-14;
#[cfg(any(test, feature = "gxtb-audit"))]
const SWITCH_WIDTH: f64 = 1.0;
#[cfg(any(test, feature = "gxtb-audit"))]
const MAX_IMAGES: usize = 2_000_000;

#[cfg(any(test, feature = "gxtb-audit"))]
struct Geometry {
    images: Vec<[f64; 3]>,
    packing_radius: f64,
}

#[cfg(any(test, feature = "gxtb-audit"))]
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

#[cfg(any(test, feature = "gxtb-audit"))]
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

#[cfg(any(test, feature = "gxtb-audit"))]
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

#[cfg(any(test, feature = "gxtb-audit"))]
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

/// Historical periodic shell gamma for audit fixtures without explicit radii.
pub(crate) fn mfx(
    structure: &Structure,
    basis: &BasisSet,
    adjoint: Option<ArrayView2<'_, f64>>,
) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>)> {
    #[cfg(test)]
    if GAMMA_LATTICE_CANDIDATE.with(|enabled|enabled.get()) {
        return mfx_lattice_sum(structure,basis,adjoint);
    }
    #[cfg(any(test, feature = "gxtb-audit"))]
    { super::wigner_seitz::mfx(structure, basis, adjoint) }
    #[cfg(not(any(test, feature = "gxtb-audit")))]
    {
        let _ = (structure, basis, adjoint);
        Err(Error::InvalidInput("Gamma exchange requires explicit fixed truncation radii".into()))
    }
}

pub(crate) fn mfx_with_truncation(
    structure: &Structure,
    basis: &BasisSet,
    radii: Option<truncated::Truncation>,
    adjoint: Option<ArrayView2<'_, f64>>,
) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>)> {
    match radii {
        Some(radii) => truncated::mfx(structure, basis, radii, adjoint),
        None => mfx(structure, basis, adjoint),
    }
}

#[cfg(test)]
thread_local! { static GAMMA_LATTICE_CANDIDATE: std::cell::Cell<bool> = const {std::cell::Cell::new(false)}; }

/// Converged radial image sum for characterization and A/B tests.
/// This path is excluded from production builds and from runtime selection.
/// Its smooth response is insufficient for acceptance: the Gamma-only CsCl
/// SCF probe exhibits a large unphysical compression drive (see the repair plan).
#[cfg(any(test, feature = "gxtb-audit"))]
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
    ao_gamma_with_truncation(structure, basis, None)
}

pub(crate) fn ao_gamma_with_truncation(
    structure: &Structure,
    basis: &BasisSet,
    radii: Option<truncated::Truncation>,
) -> Result<Array2<f64>> {
    let (shell, _, _) = mfx_with_truncation(structure, basis, radii, None)?;
    Ok(Array2::from_shape_fn((basis.nao, basis.nao), |(i, j)| {
        shell[[basis.ao2sh[i], basis.ao2sh[j]]]
    }))
}

/// Gamma-only periodic BO contract: the captured get_gbocorr_3d branch is zero.
/// Energy/Fock coefficients and coordinate/strain adjoints must agree on this
/// dispatch. The finite get_gbocorr_0d formula belongs to molecular execution.
pub(crate) fn bocorr(
    structure: &Structure,
    adjoint: Option<ArrayView2<'_, f64>>,
) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>)> {
    if structure.periodic != PeriodicBoundary::Bulk {
        return Err(Error::InvalidInput("periodic BO requires bulk geometry".into()));
    }
    if adjoint.is_some_and(|a| a.dim() != (structure.natoms, structure.natoms)
        || a.iter().any(|v| !v.is_finite())) {
        return Err(Error::InvalidInput("invalid periodic BO adjoint".into()));
    }
    Ok((gxtb_bocorr_periodic_kmatrix(structure)?,
        Array2::zeros((structure.natoms, 3)), Array2::zeros((3, 3))))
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
    // Keep test-only dispatch local to this thread, including on panic.
    struct LatticeCandidate;
    impl LatticeCandidate {
        fn enter() -> Self {
            GAMMA_LATTICE_CANDIDATE.with(|v| assert!(!v.replace(true)));
            Self
        }
    }
    impl Drop for LatticeCandidate {
        fn drop(&mut self) {
            GAMMA_LATTICE_CANDIDATE.with(|v| v.set(false));
        }
    }

    fn cscl(a: f64) -> Structure {
        Structure::new(
            vec![Element::from_atomic_number(55).unwrap(), Element::from_atomic_number(17).unwrap()],
            vec![Point3::origin(), Point3::new(a / 2.0, a / 2.0, a / 2.0)],
        ).unwrap().with_lattice(Lattice::new(Matrix3::identity() * a), PeriodicBoundary::Bulk)
    }

    // Historical operators remain accessible only through an explicit internal audit fixture.
    fn legacy_calculation(structure: Structure) -> crate::xtb::gxtb::GxtbCalculation {
        let system = crate::xtb::gxtb::GxtbSystem::new(
            &structure, crate::xtb::gxtb::ResponseLevel::Gradient,
        ).unwrap();
        crate::xtb::gxtb::GxtbCalculation::from_system(
            crate::xtb::Gxtb::default(), system,
            #[cfg(feature = "webgpu")]
            None,
        )
    }

    /// Explicit integer-cube enumeration does not use production image generation,
    /// support bounds or switching. This validates the sum, not its physical use.
    #[test]
    fn gamma_lattice_candidate_matches_explicit_images_and_fock() {
        let (mut s, b) = fixture();
        s.lattice = Some(Lattice::new(Matrix3::new(8.0, 1.7, 0.3, 0.0, 9.0, 1.2, 0.0, 0.0, 10.0)));
        let refs = gxtb_mfx_reference_distances_from_tables(&s).unwrap();
        let k = mulliken::Kernel::gxtb_2025_defaults();
        let explicit = |extent: i32| {
            let mut out = Array2::<f64>::zeros((b.nsh, b.nsh));
            for ish in 0..b.nsh {
                for jsh in 0..b.nsh {
                    let ia = b.sh2at[ish];
                    let ja = b.sh2at[jsh];
                    let u = pair_hardness(&s, &b, ish, jsh, false).unwrap();
                    let central = pair_hardness(&s, &b, ish, jsh, true).unwrap();
                    for x in -extent..=extent {
                        for y in -extent..=extent {
                            for z in -extent..=extent {
                                let v = s.positions[ia] - s.positions[ja]
                                    + s.lattice.as_ref().unwrap().vectors
                                        * nalgebra::Vector3::new(x as f64, y as f64, z as f64);
                                let hard = if ia == ja && [x, y, z] == [0; 3] { central } else { u };
                                out[[ish, jsh]] += mfx_screened_gamma_from_effective_hardness(v.norm(), refs[[ia, ja]], hard, k).unwrap();
                            }
                        }
                    }
                }
            }
            out
        };
        let reference = explicit(24);
        let refined = explicit(28);
        let candidate = mfx_lattice_sum(&s, &b, None).unwrap().0;
        let max_abs = |a: &Array2<f64>| a.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        assert!(max_abs(&(&reference - &refined)) < 1e-12, "independent image support not converged");
        assert!(max_abs(&(&candidate - &refined)) < 1e-12);

        let expand = |shell: &Array2<f64>| Array2::from_shape_fn((b.nao, b.nao), |(i,j)| shell[[b.ao2sh[i], b.ao2sh[j]]]);
        let gamma = expand(&candidate);
        let reference = expand(&refined);
        let p = ndarray::array![[0.7, 0.13], [0.13, 0.6]];
        let overlap = ndarray::array![[1.0, 0.21], [0.21, 1.0]];
        let fock = mfx_fock_matrix(overlap.view(), p.view(), gamma.view()).unwrap();
        // Independent four-index SI153 contraction with all four placements.
        let mut direct = Array2::<f64>::zeros((b.nao, b.nao));
        for mu in 0..b.nao { for nu in 0..b.nao {
            for lambda in 0..b.nao { for kappa in 0..b.nao {
                direct[[mu,nu]] -= 0.125 * p[[lambda,kappa]] * overlap[[mu,lambda]] * overlap[[kappa,nu]]
                    * (reference[[mu,kappa]] + reference[[mu,nu]] + reference[[lambda,kappa]] + reference[[lambda,nu]]);
            }}
        }}
        assert!(max_abs(&(&fock - &direct)) < 1e-12);
        let scalar = |density: &Array2<f64>| {
            let f = mfx_fock_matrix(overlap.view(), density.view(), gamma.view()).unwrap();
            0.5 * (&f * density).sum()
        };
        let h = 1e-5;
        let mut plus = p.clone(); let mut minus = p.clone();
        plus[[0,1]] += h; plus[[1,0]] += h;
        minus[[0,1]] -= h; minus[[1,0]] -= h;
        assert!(((scalar(&plus) - scalar(&minus)) / (2.0 * h) - 2.0 * direct[[0,1]]).abs() < 1e-10);

        let adjoint = ndarray::array![[0.3, 0.17], [0.17, 0.4]];
        let original = mfx_lattice_sum(&s, &b, Some(adjoint.view())).unwrap();
        s.positions[1] += s.lattice.as_ref().unwrap().vectors * nalgebra::Vector3::new(2.0,-1.0,1.0);
        let wrapped = mfx_lattice_sum(&s, &b, Some(adjoint.view())).unwrap();
        assert!(max_abs(&(&original.0 - &wrapped.0)) < 1e-12);
        assert!(max_abs(&(&original.1 - &wrapped.1)) < 1e-12);
        assert!(max_abs(&(&original.2 - &wrapped.2)) < 1e-12);
    }

    #[test]
    #[ignore = "Historical nearest-image reference: known coordinate cusp"]
    fn gamma_legacy_nearest_cscl_full_scf_continuity() {
        cscl_full_scf_continuity();
    }

    #[test]
    #[ignore = "Historical nearest-image reference: known shear cusp"]
    fn gamma_legacy_nearest_cscl_shear_continuity() {
        cscl_shear_continuity(false);
    }

    #[test]
    #[ignore = "Gamma-only candidate shear consistency; volume acceptance fails"]
    fn gamma_lattice_candidate_cscl_shear_continuity() {
        let _candidate = LatticeCandidate::enter();
        cscl_shear_continuity(false);
    }

    #[test]
    #[ignore = "Gamma-only candidate shear at constant volume; separates pressure from curvature"]
    fn gamma_lattice_candidate_cscl_isochoric_shear() {
        let _candidate = LatticeCandidate::enter();
        cscl_shear_continuity(true);
    }

    fn cscl_shear_continuity(isochoric: bool) {
        let label = if GAMMA_LATTICE_CANDIDATE.with(|v| v.get()) { "LATTICE_CANDIDATE" } else { "DEFAULT" };
        let options = crate::xtb::ScfOptions {
            max_iterations: 250,
            energy_threshold: 1e-10,
            density_threshold: 1e-8,
            electronic_temperature: crate::xtb::ElectronicTemperature::Explicit(0.0),
            temperature_anneal: None,
            ..Default::default()
        };
        let s = cscl(8.5);
        let mut jumps = Vec::new();
        for h in [1e-3, 1e-4, 1e-5, 1e-6] {
            let evaluate = |strain: f64| {
                let mut t = s.clone();
                let mut f = Matrix3::identity();
                let generator = Matrix3::new(0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                let df = if isochoric {
                    // exp(strain * generator) has determinant one. The linear
                    // I+strain*generator path changes volume at second order;
                    // under pressure its curvature is not a shear modulus.
                    f[(0, 0)] = strain.cosh();
                    f[(1, 1)] = strain.cosh();
                    f[(0, 1)] = strain.sinh();
                    f[(1, 0)] = strain.sinh();
                    assert!((f.determinant() - 1.0).abs() < 1e-14);
                    generator * f
                } else {
                    f[(0, 1)] = strain;
                    f[(1, 0)] = strain;
                    generator
                };
                for p in &mut t.positions { *p = Point3::from(f * p.coords); }
                t.lattice = Some(Lattice::new(f * s.lattice.as_ref().unwrap().vectors));
                let mut c = legacy_calculation(t);
                let g = c.gradient(&options).unwrap();
                assert!(g.energy.convergence.converged);
                // The gradient is expressed relative to the deformed cell;
                // convert back to the one-parameter strain of the original cell.
                let sigma = g.deformation_derivative.unwrap();
                let tangent = df * f.try_inverse().unwrap();
                let derivative: f64 = (0..3).flat_map(|i| (0..3).map(move |j| (i,j)))
                    .map(|(i,j)| sigma[[i,j]] * tangent[(i,j)]).sum();
                (g.energy.total, derivative)
            };
            let plus = evaluate(h);
            let minus = evaluate(-h);
            println!("GAMMA_{label}_SHEAR isochoric={isochoric} h={h:e} plus={plus:?} minus={minus:?}");
            assert!((plus.0 - minus.0).abs() < 1e-8);
            assert!((plus.1 + minus.1).abs() < 1e-6);
            jumps.push((plus.1 - minus.1).abs());
        }
        assert!(jumps.windows(2).all(|w| w[1] < 0.2 * w[0]),
            "Gamma shear derivative jump does not vanish: {jumps:?}");
    }

    #[test]
    #[ignore="Gamma-only lattice candidate consistency; physical volume acceptance fails"]
    fn gamma_lattice_candidate_cscl_full_scf() {
        let _candidate = LatticeCandidate::enter();
        legacy_nearest_cscl_exchange_image_boundary_is_smooth();
        periodic_exchange_primitives_differentiate_energy_and_recover_finite_limit();
        cscl_full_scf_continuity();
    }

    fn cscl_full_scf_continuity() {
        let label = if GAMMA_LATTICE_CANDIDATE.with(|v| v.get()) { "LATTICE_CANDIDATE" } else { "DEFAULT" };
        let options=crate::xtb::ScfOptions{max_iterations:250,energy_threshold:1e-10,density_threshold:1e-8,
            electronic_temperature:crate::xtb::ElectronicTemperature::Explicit(0.0),temperature_anneal:None,..Default::default()};
        let structure=cscl;
        let evaluate=|s:Structure|{let mut c=legacy_calculation(s);let g=c.gradient(&options).unwrap();assert!(g.energy.convergence.converged);g};
        for a in [8.0,8.5,9.0] {
            let s=structure(a);let g=evaluate(s.clone());
            println!("GAMMA_{label}_CSCL a={a} energy={:.12} gradient={:?} strain={:?}",g.energy.total,g.gradient,g.deformation_derivative);
            assert!(g.gradient.iter().all(|x|x.abs()<1e-7));
            let sigma=g.deformation_derivative.as_ref().unwrap();
            for i in 0..3{for j in 0..3{if i!=j{assert!(sigma[[i,j]].abs()<1e-7);}else{assert!((sigma[[i,i]]-sigma[[0,0]]).abs()<1e-7);}}}
            if a==8.5 {
                let mut jumps = Vec::new();
                for h in [1e-3,1e-4,1e-5] {
                    let mut plus=s.clone();plus.positions[1].x+=h;let mut minus=s.clone();minus.positions[1].x-=h;
                    let gp=evaluate(plus);let gm=evaluate(minus);
                    println!("GAMMA_{label}_FORCE h={h:e} plus={:e} minus={:e}",gp.gradient[[1,0]],gm.gradient[[1,0]]);
                    assert!((gp.gradient[[1,0]]+gm.gradient[[1,0]]).abs()<1e-6);
                    jumps.push((gp.gradient[[1,0]] - gm.gradient[[1,0]]).abs());
                }
                assert!(jumps[0] > 1e-10, "vacuous full SCF continuity fixture");
                assert!(jumps.windows(2).all(|w|w[1] < 0.2 * w[0]), "Gamma SCF force jump does not vanish: {jumps:?}");
                let mut displaced=s.clone();displaced.positions[1].x+=0.03;let analytic=evaluate(displaced.clone());let h=1e-4;
                let mut plus=displaced.clone();plus.positions[1].x+=h;let mut minus=displaced.clone();minus.positions[1].x-=h;
                let fd=(evaluate(plus).energy.total-evaluate(minus).energy.total)/(2.0*h);
                assert!((fd-analytic.gradient[[1,0]]).abs()<2e-6,"Gamma force {fd:e} != {:e}",analytic.gradient[[1,0]]);
                let strain=|delta:f64|{let mut t=displaced.clone();let mut f=Matrix3::identity();f[(0,0)]+=delta;for p in &mut t.positions{*p=Point3::from(f*p.coords);}t.lattice=Some(Lattice::new(f*s.lattice.as_ref().unwrap().vectors));evaluate(t).energy.total};
                let fd=(strain(h)-strain(-h))/(2.0*h);assert!((fd-analytic.deformation_derivative.as_ref().unwrap()[[0,0]]).abs()<2e-6,"Gamma strain {fd:e}");
            }
        }
    }
    #[test]
    fn gamma_periodic_bo_matches_captured_dispatch_and_zero_response() {
        let (structure, basis)=fixture();
        let molecular=gxtb_bocorr_damping_matrix_from_tables(&structure).unwrap();
        assert!(molecular.iter().any(|v|v.abs()>1e-8),"nonvacuous finite BO fixture");
        let adjoint=Array2::from_elem((2,2),0.17);
        let (bo,g,s)=bocorr(&structure,Some(adjoint.view())).unwrap();
        assert!(bo.iter().chain(g.iter()).chain(s.iter()).all(|&v|v==0.0));
        let installed=super::super::GxtbKfockLocalCorrectionScales::from_gxtb_tables(&structure,&basis).unwrap();
        assert_eq!(installed.atom_bond_order_damping_matrix,bo);
        let mut finite=structure.clone();finite.periodic=PeriodicBoundary::None;finite.lattice=None;
        let installed=super::super::GxtbKfockLocalCorrectionScales::from_gxtb_tables(&finite,&basis).unwrap();
        assert_eq!(installed.atom_bond_order_damping_matrix,molecular);
        assert!(bocorr(&structure,Some(Array2::zeros((1,1)).view())).is_err());
    }
    /// Historical nearest-image defect at fixed reciprocal density.
    /// The production truncation has separate continuity and accuracy tests.
    #[test]
    #[ignore = "historical nearest-image reference has an image-boundary cusp"]
    fn legacy_nearest_cscl_exchange_image_boundary_is_smooth() {
        let structure = Structure::new(
            vec![Element::from_atomic_number(55).unwrap(), Element::from_atomic_number(17).unwrap()],
            vec![Point3::origin(), Point3::new(4.0, 4.0, 4.0)],
        ).unwrap().with_lattice(
            Lattice::new(Matrix3::identity() * 8.0), PeriodicBoundary::Bulk,
        );
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        // Restricted S=I exchange has E=-1/4 sum_ij gamma_ij P_ij^2.
        // Select a symmetric nonzero Cs-Cl density block to expose its branch.
        let density = Array2::from_shape_fn((basis.nao, basis.nao), |(i, j)| {
            if i == j { 0.7 } else if basis.sh2at[basis.ao2sh[i]] != basis.sh2at[basis.ao2sh[j]] {
                0.025
            } else { 0.0 }
        });
        let adjoint = density.mapv(|p| -0.25 * p * p);
        let run = |s: &Structure| {
            let (gamma, gradient, _) = mfx(s, &basis, Some(adjoint.view())).unwrap();
            let energy: f64 = adjoint.indexed_iter().map(|((i, j), w)|
                w * gamma[[basis.ao2sh[i], basis.ao2sh[j]]]).sum();
            (energy, gradient[[1, 0]])
        };
        let (e0, g0) = run(&structure);
        let mut jumps = Vec::new();
        for h in [1e-3, 1e-4, 1e-5, 1e-6] {
            let mut plus = structure.clone(); plus.positions[1].x += h;
            let mut minus = structure.clone(); minus.positions[1].x -= h;
            let (ep, gp) = run(&plus);
            let (em, gm) = run(&minus);
            let jump = (gp - gm).abs();
            println!("PRODUCTION_CSCL_CUSP h_bohr={h:e} gradient_plus={gp:e} gradient_minus={gm:e} gradient_at_tie={g0:e} jump={jump:e} energy_right_slope={:e} energy_left_slope={:e}", (ep-e0)/h, (e0-em)/h);
            jumps.push(jump);
        }
        assert!(jumps[0] > 1e-10, "vacuous exchange fixture");
        assert!(jumps.windows(2).all(|w| w[1] < 0.2 * w[0]),
            "production exchange force jump does not vanish with displacement: {jumps:?}");
    }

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
        assert!(g[[0, 1]] > 0.01);
        assert!(bo.iter().all(|&v|v==0.0));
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
