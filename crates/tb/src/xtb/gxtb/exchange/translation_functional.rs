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

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (Blocks, Blocks, Blocks) {
        let field = |kind: usize| {
            let mut b = Blocks::new();
            for r in -3_i32..=3 {
                if kind < 2 && r.abs() > 1 {
                    continue;
                }
                let a = Array2::from_shape_fn((2, 2), |(i, j)| {
                    let distance = r as f64 * 2.7 + (j as f64 - i as f64) * 0.8;
                    match kind {
                        0 => {
                            if r == 0 && i == j {
                                1.0
                            } else {
                                0.07 * (-distance * distance).exp()
                            }
                        }
                        1 => {
                            if r == 0 && i == j {
                                0.8
                            } else {
                                0.16 * (-0.3 * distance * distance).exp()
                            }
                        }
                        _ => 0.6 / (1.0 + distance * distance),
                    }
                });
                b.insert([r, 0, 0], a);
            }
            b
        };
        (field(0), field(1), field(2))
    }

    fn pair(a: &Blocks, b: &Blocks) -> f64 {
        a.iter().map(|(r, x)| (x * &b[r]).sum()).sum()
    }

    #[test]
    fn resolved_metal_density_converges_and_gamma_only_aliasing_is_detected() {
        // Independent half-filled 1D band: P(R)=2 sin(pi R/2)/(pi R).
        // Use the recovered C-p radial primitive, as in the existing metal
        // limit audit; the interaction domain is held fixed as k sampling grows.
        use mctc::io::{Element, Structure};
        use nalgebra::Point3;
        let atom = Structure::new(vec![Element::C], vec![Point3::origin()]).unwrap();
        let r0 = gxtb_mfx_reference_distances_from_tables(&atom).unwrap()[[0, 0]];
        let u = gxtb_mfx_shell_hardness(6, 1).unwrap();
        let onsite = gxtb_mfx_effective_pair_hardness(u, u, 1.0, 1, 1, true).unwrap();
        let offsite = gxtb_mfx_effective_pair_hardness(u, u, 1.0, 1, 1, false).unwrap();
        let kernel = mulliken::Kernel::gxtb_2025_defaults();
        let beta = kernel.screening_intercept + kernel.screening_reference_distance_slope * r0;
        let spacing = 2.68;
        assert!(beta < 0.0);
        let gamma: Blocks = (-128_i32..=128)
            .map(|r| {
                let g = mfx_screened_gamma_from_effective_hardness(
                    r.unsigned_abs() as f64 * spacing,
                    r0,
                    if r == 0 { onsite } else { offsite },
                    kernel,
                )
                .unwrap();
                ([r, 0, 0], Array2::from_elem((1, 1), g))
            })
            .collect();
        let s = Blocks::from([([0; 3], Array2::eye(1))]);
        let exact_p = |r: i32| {
            if r == 0 {
                1.0
            } else {
                2.0 * (std::f64::consts::FRAC_PI_2 * r as f64).sin()
                    / (std::f64::consts::PI * r as f64)
            }
        };
        let reference = -0.25
            * gamma
                .iter()
                .map(|(r, g)| g[[0, 0]] * exact_p(r[0]).powi(2))
                .sum::<f64>();
        let tail = 0.5 * offsite * (beta * spacing * 129.0).exp() / (1.0 - (beta * spacing).exp());
        assert!(tail < 1e-12);
        let p: Blocks = gamma
            .keys()
            .map(|&r| (r, Array2::from_elem((1, 1), exact_p(r[0]))))
            .collect();
        assert!((evaluate(&s, &p, &gamma).unwrap().energy - reference).abs() < 1e-13);
        let mut errors = Vec::new();
        for cells in [6, 10, 18, 34, 66] {
            let occupied: Vec<_> = (0..cells)
                .map(|k| std::f64::consts::TAU * k as f64 / cells as f64)
                .filter(|k| k.cos() > 0.0)
                .collect();
            let p: Blocks = gamma
                .keys()
                .map(|&r| {
                    (
                        r,
                        Array2::from_elem(
                            (1, 1),
                            2.0 / cells as f64
                                * occupied
                                    .iter()
                                    .map(|k| (k * r[0] as f64).cos())
                                    .sum::<f64>(),
                        ),
                    )
                })
                .collect();
            let e = evaluate(&s, &p, &gamma).unwrap().energy;
            errors.push((e - reference).abs());
        }
        assert!(errors.windows(2).all(|w| w[1] < w[0]));
        assert!(errors[4] < errors[0] / 50.0);
        // Identical density assigned to every image is the Gamma-only alias.
        // Its error survives enlargement of the interaction image support.
        let aliased: Blocks = gamma.keys().map(|&r| (r, Array2::ones((1, 1)))).collect();
        let alias_error = (evaluate(&s, &aliased, &gamma).unwrap().energy - reference).abs();
        assert!(alias_error > 100.0 * errors[4]);
        println!("translation exchange: mesh errors={errors:?}, Gamma alias={alias_error:e}, tail<={tail:e}");
    }

    #[test]
    fn translation_scalar_matches_unfolded_four_index_energy_and_fock() {
        let (s, p, g) = fixture();
        let result = evaluate(&s, &p, &g).unwrap();
        // Independent open chain of nine cells: every path from the central
        // cell in SI148 fits strictly inside the halo. No cyclic folding.
        let dense = |b: &Blocks| {
            Array2::from_shape_fn((18, 18), |(i, j)| {
                let r = j as i32 / 2 - i as i32 / 2;
                b.get(&[r, 0, 0]).map_or(0.0, |x| x[[i % 2, j % 2]])
            })
        };
        let sd = dense(&s);
        let pd = dense(&p);
        let gd = dense(&g);
        let mut energy = 0.0;
        for mu in 8..10 {
            for nu in 0..18 {
                for la in 0..18 {
                    for ka in 0..18 {
                        energy -= 0.0625
                            * pd[[nu, mu]]
                            * pd[[la, ka]]
                            * sd[[mu, la]]
                            * sd[[ka, nu]]
                            * (gd[[mu, ka]] + gd[[mu, nu]] + gd[[la, ka]] + gd[[la, nu]]);
                    }
                }
            }
        }
        assert!((energy - result.energy).abs() < 1e-13);
        let f = mfx_fock_matrix_compact(sd.view(), pd.view(), gd.view()).unwrap();
        for (&r, a) in &result.density_adjoint {
            for ((i, j), &x) in a.indexed_iter() {
                assert!((x - f[[8 + i, (8 + 2 * r[0]) as usize + j]]).abs() < 1e-13);
            }
        }
        assert!((0.5 * pair(&p, &result.density_adjoint) - result.energy).abs() < 1e-13);
    }

    #[test]
    fn density_overlap_and_kernel_responses_are_derivatives_of_one_scalar() {
        let (s, p, g) = fixture();
        let result = evaluate(&s, &p, &g).unwrap();
        for (which, source, adjoint) in [
            (0, &s, &result.overlap_adjoint),
            (1, &p, &result.density_adjoint),
            (2, &g, &result.kernel_adjoint),
        ] {
            let direction: Blocks = source
                .iter()
                .map(|(&r, a)| {
                    (
                        r,
                        Array2::from_shape_fn(a.dim(), |(i, j)| {
                            0.13 * (r[0] as f64 * 0.7 + (j as f64 - i as f64) * 0.4).cos()
                        }),
                    )
                })
                .collect();
            let expected = pair(&direction, adjoint);
            assert!(expected.abs() > 1e-5);
            for h in [1e-4, 5e-5] {
                let shift = |sign: f64| -> Blocks {
                    source
                        .iter()
                        .map(|(&r, a)| (r, a + &(&direction[&r] * (sign * h))))
                        .collect()
                };
                let scalar = |b: &Blocks| {
                    match which {
                        0 => evaluate(b, &p, &g),
                        1 => evaluate(&s, b, &g),
                        _ => evaluate(&s, &p, b),
                    }
                    .unwrap()
                    .energy
                };
                let fd = (scalar(&shift(1.0)) - scalar(&shift(-1.0))) / (2.0 * h);
                assert!(
                    (fd - expected).abs() < 1e-9,
                    "channel {which}: {fd} != {expected}"
                );
            }
        }
    }

    #[test]
    fn rejects_invalid_blocks_and_recovers_molecular_limit() {
        let (s, p, g) = fixture();
        let central = |b: &Blocks| Blocks::from([([0; 3], b[&[0; 3]].clone())]);
        let (s, p, g) = (central(&s), central(&p), central(&g));
        let actual = evaluate(&s, &p, &g).unwrap();
        let f = mfx_fock_matrix_compact(s[&[0; 3]].view(), p[&[0; 3]].view(), g[&[0; 3]].view())
            .unwrap();
        let e = mfx_energy_from_fock(f.view(), p[&[0; 3]].view()).unwrap();
        assert!((actual.energy - e).abs() < 1e-14);
        let mut bad = p.clone();
        bad.get_mut(&[0; 3]).unwrap()[[0, 0]] = f64::NAN;
        assert!(evaluate(&s, &bad, &g).is_err());
        bad = p.clone();
        bad.insert([1, 0, 0], Array2::eye(2));
        assert!(evaluate(&s, &bad, &g).is_err());
        bad = p.clone();
        bad.get_mut(&[0; 3]).unwrap()[[0, 1]] += 0.1;
        assert!(evaluate(&s, &bad, &g).is_err());
    }

    #[test]
    fn cscl_image_crossing_has_continuous_fixed_density_force_and_correct_strain() {
        use mctc::io::{Element, Lattice};
        use nalgebra::{Matrix3, Point3};
        let structure = Structure::new(
            vec![
                Element::from_atomic_number(55).unwrap(),
                Element::from_atomic_number(17).unwrap(),
            ],
            vec![Point3::origin(), Point3::new(4.0, 4.0, 4.0)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * 8.0),
            PeriodicBoundary::Bulk,
        );
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let n = basis.nao;
        let mut p = Blocks::new();
        // Fixed reciprocal density with equal nonzero coherence to all eight
        // Cs-Cl neighbors. This is a functional derivative fixture, not SCF.
        let ao_atom = |i: usize| basis.sh2at[basis.ao2sh[i]];
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    let r = [x, y, z];
                    let a = Array2::from_shape_fn((n, n), |(i, j)| {
                        if r == [0; 3] && i == j {
                            return 0.7;
                        }
                        let atoms = (ao_atom(i), ao_atom(j));
                        if (atoms == (0, 1) && r.iter().all(|&v| v <= 0))
                            || (atoms == (1, 0) && r.iter().all(|&v| v >= 0))
                        {
                            0.025
                        } else {
                            0.0
                        }
                    });
                    p.insert(r, a);
                }
            }
        }
        let support: Vec<_> = p.keys().copied().collect();
        let s = Blocks::from([([0; 3], Array2::eye(n))]);
        let run = |structure: &Structure| {
            let gamma = geometry(structure, &basis, &support, None).unwrap().gamma;
            let value = evaluate(&s, &p, &gamma).unwrap();
            let response =
                geometry(structure, &basis, &support, Some(&value.kernel_adjoint)).unwrap();
            (value.energy, response)
        };
        let (_, center) = run(&structure);
        assert!(center.gradient.iter().all(|x| x.abs() < 1e-12));
        let mut previous = f64::INFINITY;
        for h in [1e-3, 5e-4, 2.5e-4] {
            let mut plus = structure.clone();
            plus.positions[1].x += h;
            let mut minus = structure.clone();
            minus.positions[1].x -= h;
            let (_, gp) = run(&plus);
            let (_, gm) = run(&minus);
            let jump = (gp.gradient[[1, 0]] - gm.gradient[[1, 0]]).abs();
            assert!(jump > 1e-12 && jump < previous * 0.51);
            previous = jump;
            let mut displaced = structure.clone();
            displaced.positions[1].x += 0.13;
            let (_, response) = run(&displaced);
            let mut plus = displaced.clone();
            plus.positions[1].x += h;
            let mut minus = displaced.clone();
            minus.positions[1].x -= h;
            let fd = (run(&plus).0 - run(&minus).0) / (2.0 * h);
            assert!((fd - response.gradient[[1, 0]]).abs() < 1e-8);
        }
        for (a, b) in [(0, 0), (0, 1), (2, 2)] {
            let mut skew = structure.clone();
            skew.positions[1].x += 0.13;
            let (_, response) = run(&skew);
            let h = 1e-5;
            let strained = |sign: f64| {
                let mut transform = Matrix3::identity();
                transform[(a, b)] += sign * h;
                let mut value = skew.clone();
                value.lattice.as_mut().unwrap().vectors =
                    transform * skew.lattice.as_ref().unwrap().vectors;
                for p in &mut value.positions {
                    *p = Point3::from(transform * p.coords);
                }
                run(&value).0
            };
            let fd = (strained(1.0) - strained(-1.0)) / (2.0 * h);
            assert!((fd - response.deformation_derivative[[a, b]]).abs() < 1e-8);
        }
    }
}
