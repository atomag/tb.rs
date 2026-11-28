use super::*;
use crate::basis::BasisSet;
use crate::electronic::ElectronicState;
use crate::integral::multipole_grad::{multipole_curvature, multipole_grad_cgto_gxtb_ordered};
use crate::periodic_pair::PeriodicPairList;
use crate::xtb::gxtb::orbital_response::NuclearEnergyTerm;
use crate::xtb::h0::{gxtb_h0_anisotropy_field, gxtb_h0_anisotropy_field_curvature};
use crate::xtb::qvszp::{AtomicChargeDerivatives, MolecularBasisDerivatives};
use mctc::hyperdual::HyperDual;
use ndarray::{s, ArrayView2, ArrayView3};

const SOURCES: usize = 11;
const MOMENTS: usize = 9;

impl Electrostatics {
    /// Differentiate SI Eqs. 116 and 117 and the released H1 field term.
    /// Both terms use the same fixed-density directed AO moment derivatives.
    pub(crate) fn molecular_multipole_curvatures(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        density: ArrayView2<'_, Real>,
        state: &ElectronicState,
        moving_basis: &MolecularBasisDerivatives,
        charge: &AtomicChargeDerivatives,
        cn: &[Real],
        cn_first: ArrayView3<'_, Real>,
    ) -> Result<([NuclearEnergyTerm; 2], Array1<Real>)> {
        let n = structure.natoms;
        let d = 3 * n;
        let extent = SOURCES * n;
        let mut term = NuclearEnergyTerm {
            energy: 0.0,
            gradient: Array1::zeros(d),
            hessian: Array2::zeros((d, d)),
        };
        let mut source_gradient = Array1::zeros(extent);
        let mut source_hessian = Array2::zeros((extent, extent));
        let mut source_cartesian = Array2::zeros((extent, d));
        let weights = self.energy_weights;
        let weights = [
            weights.charge_dipole,
            weights.dipole_dipole,
            weights.charge_quadrupole,
            weights.dipole_quadrupole,
            weights.quadrupole_quadrupole,
        ];
        let source = |atom| {
            let dp = dipole_at(&state.dpat[0], atom);
            let qp = quadrupole_at(&state.qpat[0], atom);
            [
                state.qat[0][atom],
                dp[0],
                dp[1],
                dp[2],
                qp[0],
                qp[1],
                qp[2],
                qp[3],
                qp[4],
                qp[5],
                self.dipole_response_scale[atom],
            ]
        };
        let sources: Vec<_> = (0..n).map(source).collect();
        for (i, &left) in sources.iter().enumerate() {
            for (j, &right) in sources.iter().enumerate().skip(i + 1) {
                let pair = self.pair_geometry_with_translation(structure, i, j, [0.0; 3])?;
                let params = self.damping;
                let damp = [
                    (pair.damping.f3, params.k3, params.k3s),
                    (pair.damping.f5, params.k5, params.k5s),
                    (pair.damping.f7, params.k7, params.k7s),
                    (pair.damping.f9, params.k9, params.k9s),
                ]
                .map(|(value, k, ks)| {
                    let first = aes_damping_distance_derivative(
                        k,
                        ks,
                        pair.distance,
                        pair.reference_distance,
                    );
                    let second = -2.0 * ks * ks * (pair.distance - pair.reference_distance) * first;
                    [value, first, second]
                });

                let source_index = |local| {
                    let local = local - 3;
                    if local < SOURCES {
                        SOURCES * i + local
                    } else {
                        SOURCES * j + local - SOURCES
                    }
                };
                for x in 0..3 + 2 * SOURCES {
                    for y in 0..=x {
                        let seed = |value, k| HyperDual {
                            value,
                            x: Real::from(k == x),
                            y: Real::from(k == y),
                            xy: 0.0,
                        };
                        let vector = std::array::from_fn(|a| seed(pair.vec[a], a));
                        let r2 = dot3(vector, vector);
                        let r = r2.sqrt();
                        let moment = |values: [Real; SOURCES], offset| AesMoment {
                            charge: seed(values[0], offset),
                            dipole: std::array::from_fn(|a| seed(values[a + 1], offset + a + 1)),
                            quadrupole: std::array::from_fn(|a| {
                                seed(values[a + 4], offset + a + 4)
                            }),
                            scale: seed(values[10], offset + 10),
                        };
                        let ranks = aes_pair_rank_energy(
                            vector,
                            r2,
                            r,
                            damp.map(|[v, f, h]| r.compose(v, f, h)),
                            [moment(left, 3), moment(right, 3 + SOURCES)],
                        );
                        let e = ranks
                            .into_iter()
                            .zip(weights)
                            .fold(HyperDual::default(), |e, (v, w)| e + v * w);
                        if x == 0 && y == 0 {
                            term.energy += e.value;
                        }
                        if x < 3 {
                            if x == y {
                                term.gradient[3 * i + x] -= e.x;
                                term.gradient[3 * j + x] += e.x;
                            }
                            for (a, sa) in [(i, -1.0), (j, 1.0)] {
                                for (b, sb) in [(i, -1.0), (j, 1.0)] {
                                    term.hessian[[3 * a + x, 3 * b + y]] += e.xy * sa * sb;
                                    if x != y {
                                        term.hessian[[3 * b + y, 3 * a + x]] += e.xy * sa * sb;
                                    }
                                }
                            }
                        } else if y < 3 {
                            let a = source_index(x);
                            source_cartesian[[a, 3 * i + y]] -= e.xy;
                            source_cartesian[[a, 3 * j + y]] += e.xy;
                        } else {
                            let a = source_index(x);
                            let b = source_index(y);
                            source_hessian[[a, b]] += e.xy;
                            if x == y {
                                source_gradient[a] += e.x;
                            } else {
                                source_hessian[[b, a]] += e.xy;
                            }
                        }
                    }
                }
            }
        }

        let field = gxtb_h0_anisotropy_field(structure)?;
        let dipoles = state.dpat[0].t();
        let adjoints = Array2::from_shape_fn((2, n * MOMENTS), |(k, m)| {
            let (atom, component) = (m / MOMENTS, m % MOMENTS);
            if k == 0 {
                source_gradient[atom * SOURCES + component + 1]
            } else if component < 3 {
                field[[atom, component]]
            } else {
                0.0
            }
        });
        let (moments_first, [aes_second, h1_second]) =
            contracted_multipole_response(structure, basis, density, moving_basis, &adjoints)?;
        term.hessian += &aes_second;
        let mut jacobian = Array2::zeros((extent, d));
        let scale_cn = gxtb_aes_dipole_response_scale_cn_derivatives(structure, cn)?;
        let mut cn_adjoint = Array1::zeros(n);
        for i in 0..n {
            let offset = SOURCES * i;
            jacobian.row_mut(offset).assign(&charge.first.row(i));
            jacobian
                .slice_mut(s![offset + 1..offset + 10, ..])
                .assign(&moments_first.slice(s![MOMENTS * i..MOMENTS * (i + 1), ..]));
            term.hessian
                .scaled_add(source_gradient[offset], &charge.second.slice(s![i, .., ..]));
            let grad = source_gradient[offset + 10];
            cn_adjoint[i] = grad * scale_cn[i];
            let second = -0.5 * cn_adjoint[i] / (cn[i] + GXTB_AES_CN_SQRT_EPSILON);
            let cn_x = Array1::from_shape_fn(d, |x| cn_first[[x % 3, x / 3, i]]);
            jacobian.row_mut(offset + 10).assign(&(&cn_x * scale_cn[i]));
            for x in 0..d {
                for y in 0..d {
                    term.hessian[[x, y]] += second * cn_x[x] * cn_x[y];
                }
            }
        }
        term.gradient += &jacobian.t().dot(&source_gradient);
        term.hessian += &jacobian.t().dot(&source_hessian.dot(&jacobian));
        let mixed = jacobian.t().dot(&source_cartesian);
        term.hessian += &mixed;
        term.hessian += &mixed.t();
        if !term.energy.is_finite()
            || term
                .gradient
                .iter()
                .chain(term.hessian.iter())
                .any(|x| !x.is_finite())
        {
            return Err(Error::Numerical(
                "nonfinite molecular g-xTB AES curvature".into(),
            ));
        }
        let h1 = anisotropy_curvature(structure, field, dipoles, &moments_first, h1_second)?;
        Ok(([term, h1], cn_adjoint))
    }
}

fn anisotropy_curvature(
    structure: &Structure,
    field: Array2<Real>,
    dipoles: ArrayView2<'_, Real>,
    moments_first: &Array2<Real>,
    dipole_second: Array2<Real>,
) -> Result<NuclearEnergyTerm> {
    // The half sum of the two local origins gives one Mulliken dipole contraction.
    let (field_first, field_second) = gxtb_h0_anisotropy_field_curvature(structure, dipoles)?;
    let d = 3 * structure.natoms;
    let dipole_first = Array2::from_shape_fn((d, d), |(m, x)| {
        moments_first[[MOMENTS * (m / 3) + m % 3, x]]
    });
    let field = field.into_shape_with_order(d)?;
    let dipole = Array1::from_iter(dipoles.iter().copied());
    let cross = field_first.t().dot(&dipole_first);
    let result = NuclearEnergyTerm {
        energy: field.dot(&dipole),
        gradient: field_first.t().dot(&dipole) + dipole_first.t().dot(&field),
        hessian: field_second + dipole_second + &cross + cross.t(),
    };
    if !result.energy.is_finite()
        || result
            .gradient
            .iter()
            .chain(result.hessian.iter())
            .any(|x| !x.is_finite())
    {
        return Err(Error::Numerical("nonfinite g-xTB H1 curvature".into()));
    }
    Ok(result)
}

/// The Mulliken source is the negative density contraction of the moments
/// measured at its own center. Contract the second derivative with the AES
/// potential before applying the q-vSZP descriptor Jacobian.
fn contracted_multipole_response(
    structure: &Structure,
    basis: &BasisSet,
    density: ArrayView2<'_, Real>,
    moving: &MolecularBasisDerivatives,
    adjoints: &Array2<Real>,
) -> Result<(Array2<Real>, [Array2<Real>; 2])> {
    let n = structure.natoms;
    let d = 3 * n;
    let mut jacobian = Array2::zeros((MOMENTS * n, d));
    let mut hessians = std::array::from_fn(|_| Array2::zeros((d, d)));
    let mut descriptor_gradient = Array2::zeros((2, n));
    let mut descriptor_hessian = [Array2::zeros((n, n)), Array2::zeros((n, n))];
    let mut mixed = [Array2::zeros((n, d)), Array2::zeros((n, d))];
    let cutoff = basis.realspace_cutoff(None);
    let cutoff2 = cutoff.powi(2);
    let descriptors = &moving.descriptors;
    let shell = &moving.shells;
    let pairs = PeriodicPairList::new(structure, cutoff)?;
    for pair in pairs.pairs() {
        let vector = pair.displacement(structure);
        let r2 = vector.iter().map(|v| v * v).sum::<Real>();
        if r2 == cutoff2 {
            return Err(Error::InvalidInput(
                "AO multipole curvature at the pair cutoff".into(),
            ));
        }
        let direct = (pair.jat, pair.iat, vector);
        let reverse = (pair.iat, pair.jat, vector.map(|v| -v));
        for (i, j, delta) in
            std::iter::once(direct).chain((pair.iat != pair.jat).then_some(reverse))
        {
            for bra in basis.ish_at[i]..basis.ish_at[i] + basis.nsh_at[i] {
                let [l, lq, lqq] = &shell[bra];
                let row = basis.iao_sh[bra];
                let moment_weights = adjoints.slice(s![.., MOMENTS * i..MOMENTS * (i + 1)]);
                let weighted = |values: [Real; MOMENTS]| {
                    std::array::from_fn::<_, 2, _>(|k| {
                        values
                            .iter()
                            .zip(moment_weights.row(k))
                            .map(|(v, w)| v * w)
                            .sum::<Real>()
                    })
                };
                for ket in basis.ish_at[j]..basis.ish_at[j] + basis.nsh_at[j] {
                    let [r, rq, rqq] = &shell[ket];
                    let col = basis.iao_sh[ket];
                    let p = density.slice(s![
                        row..row + basis.nao_sh[bra],
                        col..col + basis.nao_sh[ket]
                    ]);
                    let component = |m: usize| {
                        if m < 3 {
                            m
                        } else {
                            3 + FORTRAN_TO_INTERNAL_QPAT_INDEX[m - 3]
                        }
                    };
                    let contract = |dip: &[Array2<Real>; 3], quad: &[Array2<Real>; 6]| {
                        std::array::from_fn::<_, MOMENTS, _>(|m| {
                            let c = component(m);
                            let integral = if m < 3 { &dip[c] } else { &quad[c - 3] };
                            -(&p * integral).sum()
                        })
                    };
                    let integrals =
                        |l, r| multipole_grad_cgto_gxtb_ordered(l, r, r2, &delta, basis.intcut);
                    let mut add_descriptor_derivative = |value: [Real; MOMENTS], atom| {
                        for (m, v) in value.into_iter().enumerate() {
                            jacobian
                                .row_mut(MOMENTS * i + m)
                                .scaled_add(v, &descriptors.first.row(atom));
                        }
                        for (k, v) in weighted(value).into_iter().enumerate() {
                            descriptor_gradient[[k, atom]] += v;
                        }
                    };
                    for (atom, left, right) in [(i, lq, r), (j, l, rq)] {
                        let (_, da, qa, _, _, dr, _, qr) = integrals(left, right);
                        add_descriptor_derivative(contract(&da, &qa), atom);
                        if i != j {
                            for a in 0..3 {
                                for (k, v) in
                                    weighted(contract(&dr[a], &qr[a])).into_iter().enumerate()
                                {
                                    mixed[k][[atom, 3 * j + a]] += v;
                                    mixed[k][[atom, 3 * i + a]] -= v;
                                }
                            }
                        }
                    }
                    for (a, b, left, right, cross) in [
                        (i, i, lqq, r, false),
                        (j, j, l, rqq, false),
                        (i, j, lq, rq, true),
                    ] {
                        let (_, da, qa, ..) = integrals(left, right);
                        for (k, v) in weighted(contract(&da, &qa)).into_iter().enumerate() {
                            descriptor_hessian[k][[a, b]] += v;
                            if cross {
                                descriptor_hessian[k][[b, a]] += v;
                            }
                        }
                    }
                    if i != j {
                        let (_, _, _, _, _, dr, _, qr) = integrals(l, r);
                        let rr = multipole_curvature(l, r, delta, basis.intcut)
                            .map_err(|message| Error::InvalidInput(message.into()))?;
                        for a in 0..3 {
                            for (m, v) in contract(&dr[a], &qr[a]).into_iter().enumerate() {
                                jacobian[[MOMENTS * i + m, 3 * j + a]] += v;
                                jacobian[[MOMENTS * i + m, 3 * i + a]] -= v;
                            }
                            for b in 0..3 {
                                let moments = std::array::from_fn(|m| {
                                    -(&p * &rr.slice(s![a, b, 1 + component(m), .., ..])).sum()
                                });
                                for (hessian, v) in hessians.iter_mut().zip(weighted(moments)) {
                                    hessian[[3 * i + a, 3 * i + b]] += v;
                                    hessian[[3 * j + a, 3 * j + b]] += v;
                                    hessian[[3 * i + a, 3 * j + b]] -= v;
                                    hessian[[3 * j + a, 3 * i + b]] -= v;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for (k, hessian) in hessians.iter_mut().enumerate() {
        *hessian += &descriptors
            .first
            .t()
            .dot(&descriptor_hessian[k].dot(&descriptors.first));
        let mixed = descriptors.first.t().dot(&mixed[k]);
        *hessian += &mixed;
        *hessian += &mixed.t();
        for (i, &v) in descriptor_gradient.row(k).iter().enumerate() {
            hessian.scaled_add(v, &descriptors.second.slice(s![i, .., ..]));
        }
    }
    Ok((jacobian, hessians))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integral::multipole::{image_multipole_basis_response, image_multipole_response};
    use crate::multicharge::eeqbc2025::Eeqbc2025PeriodicSolveInput;
    use crate::xtb::gxtb::Model;
    use crate::xtb::h0::gxtb_h0_anisotropy_field_gradient;
    use crate::xtb::qvszp::{descriptor_response, molecular_shell_derivatives};
    use mctc::io::{Element, Lattice};
    use mctc::lattice::lattice_array;
    use nalgebra::Matrix3;

    #[test]
    fn periodic_h1_curvature_matches_the_analytical_field_and_integral_gradient() {
        let structure = Structure::new(
            vec![Element::O, Element::H, Element::H],
            vec![
                [0.14, 0.24, 0.17].into(),
                [1.5, 0.1, 1.2].into(),
                [-1.0, 0.4, 1.1].into(),
            ],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(7.1, 0.2, 0.3, 0.0, 8.1, 0.4, 0.0, 0.0, 8.8)),
            PeriodicBoundary::Bulk,
        );
        let model = Model::from_gxtb_tables(&structure).unwrap();
        let prepared = model
            .prepare_periodic_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .unwrap();
        let basis = &prepared.acp_basis;
        let lattice = lattice_array(structure.lattice.as_ref().unwrap());
        let charges = model
            .eeqbc2025()
            .periodic_cartesian_charge_response(
                Eeqbc2025PeriodicSolveInput {
                    positions: prepared.state.positions(),
                    lattice: lattice.view(),
                    periodic: [true; 3],
                    external_potential: None,
                    total_charge: 0.0,
                },
                model.eeqbc2025_parameters(),
            )
            .unwrap();
        let [descriptors, _] =
            descriptor_response(&structure, prepared.state.translations(), &charges).unwrap();
        let shells = molecular_shell_derivatives(&structure, basis, &descriptors, false).unwrap();
        let moving = MolecularBasisDerivatives {
            descriptors,
            shells,
        };
        let density =
            Array2::from_shape_fn((basis.nao, basis.nao), |(i, j)| (1 + i + j) as Real * 0.047);
        let state = model
            .fixed_density_wavefunction_from_density_channels(
                &structure,
                basis,
                &prepared.scf_integrals,
                std::slice::from_ref(&density),
            )
            .unwrap();
        let field = gxtb_h0_anisotropy_field(&structure).unwrap();
        let weights = Array2::from_shape_fn((2, structure.natoms * MOMENTS), |(k, m)| {
            let component = m % MOMENTS;
            if k == 1 && component < 3 {
                field[[m / MOMENTS, component]]
            } else {
                0.0
            }
        });
        let (first, [_, second]) =
            contracted_multipole_response(&structure, basis, density.view(), &moving, &weights)
                .unwrap();
        let dipoles = state.dpat[0].t();
        let energy = (&density * &prepared.one_electron.h_h1_anisotropy).sum();
        let weight = |_, i, j| {
            let mut w = [0.0; 10];
            for a in 0..3 {
                w[1 + a] = -density[[i, j]] * field[[basis.ao2at[j], a]];
            }
            w
        };
        let (integral, _) = image_multipole_response(basis, &structure, weight).unwrap();
        let field_response = gxtb_h0_anisotropy_field_gradient(&structure, dipoles).unwrap();
        let coefficients = (0..structure.natoms)
            .map(|atom| {
                let start = basis.ish_at[atom];
                moving.shells[start..start + basis.nsh_at[atom]]
                    .iter()
                    .map(|shell| shell[1].clone())
                    .collect()
            })
            .collect::<Vec<Vec<_>>>();
        let basis_response =
            image_multipole_basis_response(basis, &structure, &coefficients, weight)
                .unwrap()
                .dot(&moving.descriptors.first);
        let term = anisotropy_curvature(&structure, field, dipoles, &first, second).unwrap();
        assert!((term.energy - energy).abs() < 1.0e-13);
        assert!(term.hessian.iter().any(|x| x.abs() > 1.0e-5));
        for x in 0..9 {
            let i = x / 3;
            let a = x % 3;
            let expected = field_response.gradient[[i, a]] + integral[[i, a]] + basis_response[x];
            assert!((term.gradient[x] - expected).abs() < 1.0e-12);
            for b in 0..3 {
                let sum = (0..3).map(|j| term.hessian[[x, 3 * j + b]]).sum::<Real>();
                assert!(sum.abs() < 1.0e-12);
            }
            for y in 0..x {
                assert!((term.hessian[[x, y]] - term.hessian[[y, x]]).abs() < 1.0e-12);
            }
        }
    }
}
