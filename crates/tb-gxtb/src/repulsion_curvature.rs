use super::*;
use mctc::env::{Error, Result};
use mctc::hyperdual::HyperDual;
use ndarray::{s, ArrayView1};

pub struct GxtbRepulsionCurvature {
    pub energy: Real,
    pub gradient: Array1<Real>,
    pub hessian: Array2<Real>,
    pub coordination_adjoint: Array1<Real>,
}

/// Differentiate the SI Eq. 53 charge law and the released repulsion kernel.
/// Use the physical periodic pair weights of tblite's repulsion/effective.f90.
/// The caller contracts the CN adjoint with the curvature of its CN model.
#[allow(clippy::too_many_arguments)]
pub fn repulsion_cartesian_curvature(
    positions: ArrayView2<'_, Real>,
    translations: ArrayView2<'_, Real>,
    element_ids: &[usize],
    atomic_numbers: &[usize],
    coordination: &[Real],
    coordination_first: ArrayView3<'_, Real>,
    charges: &[Real],
    charge_first: ArrayView2<'_, Real>,
    charge_second: ArrayView3<'_, Real>,
    rep_alpha: &[Real],
    rep_cn: &[Real],
    charge_law: GxtbRepulsionChargeLaw<'_>,
    parameters: &GxtbRepulsionParameters,
) -> Result<GxtbRepulsionCurvature> {
    let n = positions.nrows();
    if charge_second.dim() != (n, 3 * n, 3 * n) {
        return Err(Error::InvalidInput("invalid repulsion charge curvature dimensions".into()));
    }
    let (curvature, _, _, _) = repulsion_cartesian_response(
        positions, translations, element_ids, atomic_numbers, coordination, coordination_first,
        charges, charge_first, rep_alpha, rep_cn, charge_law, parameters,
        |weights, hessian| {
            for (&weight, response) in weights.iter().zip(charge_second.outer_iter()) {
                hessian.scaled_add(weight, &response);
            }
            Ok(())
        },
    )?;
    Ok(curvature)
}

/// Return repulsion curvature, atomic charge potentials, and their derivatives
/// with respect to Cartesian coordinates and atomic charges.
#[allow(clippy::too_many_arguments)]
pub fn repulsion_cartesian_response(
    positions: ArrayView2<'_, Real>,
    translations: ArrayView2<'_, Real>,
    element_ids: &[usize],
    atomic_numbers: &[usize],
    coordination: &[Real],
    coordination_first: ArrayView3<'_, Real>,
    charges: &[Real],
    charge_first: ArrayView2<'_, Real>,
    rep_alpha: &[Real],
    rep_cn: &[Real],
    charge_law: GxtbRepulsionChargeLaw<'_>,
    parameters: &GxtbRepulsionParameters,
    charge_curvature: impl FnOnce(ArrayView1<'_, Real>, &mut Array2<Real>) -> Result<()>,
) -> Result<(GxtbRepulsionCurvature, Array1<Real>, Array2<Real>, Array2<Real>)> {
    repulsion_response_with_pairs(positions, translations, element_ids, atomic_numbers, coordination,
        coordination_first, charges, charge_first, rep_alpha, rep_cn, charge_law, parameters,
        true, charge_curvature, |_,_,_,_,_| {})
}

/// Visit the weighted pair kernel and its derivatives in distance and the two CNs.
#[allow(clippy::too_many_arguments)]
pub fn repulsion_response_with_pairs(
    positions: ArrayView2<'_, Real>,
    translations: ArrayView2<'_, Real>,
    element_ids: &[usize],
    atomic_numbers: &[usize],
    coordination: &[Real],
    coordination_first: ArrayView3<'_, Real>,
    charges: &[Real],
    charge_first: ArrayView2<'_, Real>,
    rep_alpha: &[Real],
    rep_cn: &[Real],
    charge_law: GxtbRepulsionChargeLaw<'_>,
    parameters: &GxtbRepulsionParameters,
    hessian_requested: bool,
    charge_curvature: impl FnOnce(ArrayView1<'_, Real>, &mut Array2<Real>) -> Result<()>,
    mut visit: impl FnMut(usize, usize, [Real; 3], Real, [Real; 3]),
) -> Result<(GxtbRepulsionCurvature, Array1<Real>, Array2<Real>, Array2<Real>)> {
    let n = positions.nrows();
    let dof = 3 * n;
    if positions.ncols() != 3
        || translations.ncols() != 3
        || element_ids.len() != n
        || atomic_numbers.len() != n
        || coordination.len() != n
        || coordination_first.dim() != (3, n, n)
        || charges.len() != n
        || charge_first.dim() != (n, dof)
    {
        return Err(Error::InvalidInput(
            "invalid dimensions for g-xTB repulsion curvature".into(),
        ));
    }

    let mut alpha = Vec::with_capacity(n);
    let mut zeff = Vec::with_capacity(n);
    for (i, &z) in atomic_numbers.iter().enumerate() {
        let z = z
            .checked_sub(1)
            .filter(|&z| z < rep_alpha.len() && z < rep_cn.len())
            .ok_or_else(|| Error::InvalidInput("missing g-xTB repulsion parameters".into()))?;
        let cn = coordination[i];
        let value = coordination_dependent_alpha(rep_alpha[z], rep_cn[z], cn);
        let first = coordination_dependent_alpha_derivative(rep_alpha[z], rep_cn[z], cn);
        alpha.push([value, first, -0.5 * first / (cn + 1.0e-12)]);
        let q = charges[i];
        zeff.push([
            charge_law.scaled_effective_charge(z, q),
            charge_law.scaled_effective_charge_derivative(z, q),
            charge_law.scaled_effective_charge_second_derivative(z),
        ]);
    }

    let mut energy = 0.0;
    let mut first = Array1::zeros(dof + 2 * n);
    let row_start = if hessian_requested { 0 } else { dof + n };
    let mut second = Array2::zeros((dof + 2 * n - row_start, dof + 2 * n));
    let cutoff2 = parameters.cutoff * parameters.cutoff;
    for i in 0..n {
        for j in 0..=i {
            let pair = parameters
                .pairs
                .get((element_ids[j], element_ids[i]))
                .ok_or_else(|| Error::InvalidInput("missing g-xTB repulsion pair".into()))?;
            let delta: [Real; 3] = std::array::from_fn(|a| positions[[i, a]] - positions[[j, a]]);
            let weight = if i == j { 0.5 } else { 1.0 };
            for image in translations.rows() {
                let rvec = std::array::from_fn::<_, 3, _>(|a| delta[a] - image[a]);
                let r2 = rvec.iter().map(|x| x * x).sum::<Real>();
                if r2 == cutoff2 || r2 == 1.0e-12 {
                    return Err(Error::InvalidInput(
                        "g-xTB repulsion curvature is undefined at the cutoff".into(),
                    ));
                }
                if r2 > cutoff2 || r2 < 1.0e-12 {
                    continue;
                }
                let r = r2.sqrt();
                let unit = rvec.map(|x| x / r);
                let mut slots = [[(0, 0.0); 6]; 5];
                if i != j {
                    for (a, &u) in unit.iter().enumerate() {
                        slots[0][2 * a] = (3 * i + a, u);
                        slots[0][2 * a + 1] = (3 * j + a, -u);
                    }
                }
                for (k, index) in [dof + i, dof + j, dof + n + i, dof + n + j]
                    .into_iter()
                    .enumerate()
                {
                    slots[k + 1][0] = (index, 1.0);
                }
                let mut radial_first = [0.0; 3];
                for x in 0..5 {
                    let first_y = if !hessian_requested && x < 3 { x } else { 0 };
                    for y in first_y..=x {
                        let source = |k: usize, [value, dx, dxx]: [Real; 3]| HyperDual {
                            value,
                            x: dx * Real::from(k == x),
                            y: dx * Real::from(k == y),
                            xy: dxx * Real::from(k == x && k == y),
                        };
                        let r_jet = source(0, [r, 1.0, 0.0]);
                        let [ai, aj] = [source(1, alpha[i]), source(2, alpha[j])];
                        let pair_alpha = ai * aj / (ai + aj);
                        let radial = repulsion_kernel_at(r_jet, pair_alpha, *pair);
                        if x == y && x < 3 {
                            radial_first[x] = weight * radial.x;
                            if x == 2 { visit(i,j,unit,weight * radial.value,radial_first); }
                        }
                        let term = radial
                            * source(3, zeff[i])
                            * source(4, zeff[j])
                            * weight;
                        if x == 0 {
                            energy += term.value;
                            if hessian_requested && i != j {
                                for a in 0..3 {
                                    for b in 0..3 {
                                        let h =
                                            term.x * (Real::from(a == b) - unit[a] * unit[b]) / r;
                                        second[[3 * i + a, 3 * i + b]] += h;
                                        second[[3 * j + a, 3 * j + b]] += h;
                                        second[[3 * i + a, 3 * j + b]] -= h;
                                        second[[3 * j + a, 3 * i + b]] -= h;
                                    }
                                }
                            }
                        }
                        let nx = if x == 0 { 6 } else { 1 };
                        let ny = if y == 0 { 6 } else { 1 };
                        for &(a, u) in &slots[x][..nx] {
                            if x == y {
                                first[a] += u * term.x;
                            }
                            for &(b, v) in &slots[y][..ny] {
                                let h = u * v * term.xy;
                                if a >= row_start { second[[a - row_start, b]] += h; }
                                if x != y && b >= row_start {
                                    second[[b - row_start, a]] += h;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let jacobian = Array2::from_shape_fn((dof + 2 * n, dof), |(i, x)| match i {
        i if i < dof => Real::from(i == x),
        i if i < dof + n => coordination_first[[x % 3, x / 3, i - dof]],
        i => charge_first[[i - dof - n, x]],
    });
    let mixed = second.dot(&jacobian);
    let potential = first.slice(s![dof + n..]).to_owned();
    let (gradient, hessian) = if hessian_requested {
        let mut hessian = jacobian.t().dot(&mixed);
        charge_curvature(potential.view(), &mut hessian)?;
        (jacobian.t().dot(&first), hessian)
    } else {
        (Array1::zeros(0), Array2::zeros((0, 0)))
    };
    if !energy.is_finite()
        || gradient
            .iter()
            .chain(hessian.iter())
            .any(|x| !x.is_finite())
    {
        return Err(Error::Numerical(
            "nonfinite g-xTB repulsion curvature".into(),
        ));
    }
    Ok((
        GxtbRepulsionCurvature {
            energy,
            gradient,
            hessian,
            coordination_adjoint: first.slice(s![dof..dof + n]).to_owned(),
        },
        potential,
        mixed.slice(s![dof + n - row_start.., ..]).to_owned(),
        second.slice(s![dof + n - row_start.., dof + n..]).to_owned(),
    ))
}
