use super::periodic_higher::HigherRankCurvature;
use super::*;
use crate::basis::BasisSet;
use crate::coulomb::multipole::{for_each_periodic_multipole_curvature, MultipoleKernelDerivative};
use crate::electronic::ElectronicState;
use crate::xtb::gxtb::calculation::{RamanWeights, RAMAN_PAIRS};
use crate::integral::multipole::{multipole_cgto_into, MultipoleCgtoWorkspace};
use crate::integral::multipole_grad::{multipole_curvature, multipole_grad_cgto_gxtb_ordered};
use crate::periodic_pair::PeriodicPairList;
use crate::scf::potential::ScfPotentialScratch;
use crate::xtb::gxtb::orbital_response::NuclearEnergyTerm;
use crate::xtb::gxtb::response::nuclear::LocalFockTangents;
use crate::xtb::h0::{gxtb_h0_anisotropy_field, gxtb_h0_anisotropy_field_curvature};
use crate::xtb::qvszp::{AtomicChargeDerivatives, MolecularBasisDerivatives};
use mctc::hyperdual::HyperDual;
use ndarray::{s, ArrayView1, ArrayView2, ArrayView3, ArrayViewMut1};

const SOURCES: usize = 11;
const MOMENTS: usize = 9;

pub(crate) struct MultipoleNuclearResponse {
    pub(crate) dipole_derivatives: Array2<Real>,
    pub(crate) anisotropy_integrals: LocalFockTangents<4>,
    pub(crate) anisotropy_field: Array2<Real>,
    pub(crate) aes_integrals: LocalFockTangents<4>,
    pub(crate) aes_potential: Array2<Real>,
    pub(crate) aes_base: Array1<Real>,
    aes_kernel: Array2<Real>,
}

impl MultipoleNuclearResponse {
    pub(crate) fn atomic_base(&self) -> ndarray::ArrayView1<'_, Real> {
        self.aes_base.slice(s![..;SOURCES])
    }

    pub(crate) fn atomic_first(&self) -> ArrayView2<'_, Real> {
        self.aes_potential.slice(s![..;SOURCES, ..])
    }

    pub(crate) fn write_moment_potential(&self, x: usize, potential: &mut ScfPotentialScratch) {
        for atom in 0..potential.nat {
            let start = SOURCES * atom + 1;
            for a in 0..3 {
                potential.vdp[[a, atom, 0]] = self.aes_potential[[start + a, x]]
                    + self.anisotropy_field[[3 * atom + a, x]];
            }
            for (a, slot) in FORTRAN_TO_INTERNAL_QPAT_INDEX.into_iter().enumerate() {
                potential.vqp[[slot, atom, 0]] = self.aes_potential[[start + 3 + a, x]];
            }
        }
    }

    pub(crate) fn contract_moment_potential(&self, response: &ElectronicState) -> Array1<Real> {
        let mut weights = Array1::zeros(self.aes_potential.nrows());
        let mut dipole = Array1::zeros(self.anisotropy_field.nrows());
        for atom in 0..response.qat[0].len() {
            let offset = SOURCES * atom;
            // The atomic potentials are already included in the shell contraction.
            for (a, v) in dipole_at(&response.dpat[0], atom).into_iter().enumerate() {
                dipole[3 * atom + a] = v;
                weights[offset + 1 + a] = v;
            }
            for (a, v) in quadrupole_at(&response.qpat[0], atom).into_iter().enumerate() {
                weights[offset + 4 + a] = v;
            }
        }
        self.aes_potential.t().dot(&weights) + self.anisotropy_field.t().dot(&dipole)
    }

    pub(crate) fn apply_density_kernel(
        &self,
        response: &ElectronicState,
        potential: &mut ScfPotentialScratch,
    ) {
        let mut sources = Array1::zeros(self.aes_kernel.ncols());
        self.write_density_sources(response, sources.view_mut());
        let result = algebra::blas::gemv(&self.aes_kernel, &sources)
            .expect("compatible AES response sources");
        self.write_density_potential(result.view(), potential);
    }

    pub(crate) fn density_kernel(&self) -> &Array2<Real> {
        &self.aes_kernel
    }

    pub(crate) fn write_density_sources(
        &self,
        response: &ElectronicState,
        mut sources: ArrayViewMut1<'_, Real>,
    ) {
        for atom in 0..response.qat[0].len() {
            let start = SOURCES * atom;
            sources[start] = response.qat[0][atom];
            for (a, v) in dipole_at(&response.dpat[0], atom).into_iter().enumerate() {
                sources[start + 1 + a] = v;
            }
            for (a, v) in quadrupole_at(&response.qpat[0], atom).into_iter().enumerate() {
                sources[start + 4 + a] = v;
            }
        }
    }

    pub(crate) fn write_density_potential(
        &self,
        result: ArrayView1<'_, Real>,
        potential: &mut ScfPotentialScratch,
    ) {
        for atom in 0..potential.nat {
            let start = SOURCES * atom;
            potential.vat[[atom, 0]] = result[start];
            for a in 0..3 {
                potential.vdp[[a, atom, 0]] = result[start + 1 + a];
            }
            for (a, slot) in FORTRAN_TO_INTERNAL_QPAT_INDEX.into_iter().enumerate() {
                potential.vqp[[slot, atom, 0]] = result[start + 4 + a];
            }
        }
    }
}

impl Electrostatics {
    /// Differentiate SI Eqs. 116 and 117 and the released H1 field term.
    /// Both terms use the same fixed-density directed AO moment derivatives.
    pub(in crate::xtb::gxtb) fn multipole_curvatures(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        density: ArrayView2<'_, Real>,
        state: &ElectronicState,
        moving_basis: &MolecularBasisDerivatives,
        charge: &AtomicChargeDerivatives,
        charge_curvature: impl FnOnce(ndarray::ArrayView1<'_, Real>, &mut Array2<Real>) -> Result<()>,
        cn: &[Real],
        cn_first: ArrayView3<'_, Real>,
        mut raman: Option<&mut RamanWeights>,
        hessian_requested: bool,
    ) -> Result<([NuclearEnergyTerm; 2], Array1<Real>, MultipoleNuclearResponse)> {
        let n = structure.natoms;
        let d = 3 * n;
        let extent = SOURCES * n;
        let mut term = NuclearEnergyTerm {
            energy: 0.0,
            gradient: Array1::zeros(d),
            hessian: Array2::zeros(if hessian_requested { (d, d) } else { (0, 0) }),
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
        let mut add_pair = |i: usize,
                            j: usize,
                            ranks: &dyn Fn(
            usize,
            usize,
            [AesMoment<HyperDual>; 2],
        ) -> [HyperDual; 5]| {
            let factor = if i == j { 0.5 } else { 1.0 };
            let source_index = |local| {
                let local = local - 3;
                if local < SOURCES {
                    SOURCES * i + local
                } else {
                    SOURCES * j + local - SOURCES
                }
            };
            let start = if hessian_requested { 0 } else { 3 };
            for x in start..3 + 2 * SOURCES {
                for y in 0..=x {
                    if i == j && y < 3 && (x != 0 || y != 0) {
                        continue;
                    }
                    let seed = |value, k| HyperDual {
                        value,
                        x: Real::from(k == x),
                        y: Real::from(k == y),
                        xy: 0.0,
                    };
                    let moment = |values: [Real; SOURCES], offset| AesMoment {
                        charge: seed(values[0], offset),
                        dipole: std::array::from_fn(|a| seed(values[a + 1], offset + a + 1)),
                        quadrupole: std::array::from_fn(|a| seed(values[a + 4], offset + a + 4)),
                        scale: seed(values[10], offset + 10),
                    };
                    let e = ranks(
                        x,
                        y,
                        [moment(sources[i], 3), moment(sources[j], 3 + SOURCES)],
                    )
                    .into_iter()
                    .zip(weights)
                    .fold(HyperDual::default(), |e, (v, w)| e + v * (w * factor));
                    if x == 0 && y == 0 {
                        term.energy += e.value;
                    }
                    if x < 3 {
                        if i == j {
                            continue;
                        }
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
        };
        let params = self.damping;
        let mut scale_weights = raman.as_ref().map(|_| Array2::<Real>::zeros((n,6)));
        if structure.periodic == PeriodicBoundary::None {
            for i in 0..n {
                for j in i + 1..n {
                    let pair = self.pair_geometry_with_translation(structure, i, j, [0.0; 3])?;
                    if let Some(w) = raman.as_deref_mut() {
                        let moments = std::array::from_fn(|k| sources[[i,j][k/10]][k%10]);
                        let tangents = w.states.each_ref().map(|field| {
                            let mut values = [0.0;20];
                            for (atom, dst) in [i,j].into_iter().zip(values.chunks_exact_mut(10)) {
                                dst[0] = field.qat[0][atom];
                                dst[1..4].copy_from_slice(&dipole_at(&field.dpat[0],atom));
                                dst[4..].copy_from_slice(&quadrupole_at(&field.qpat[0],atom));
                            }
                            values
                        });
                        let [x,y,z] = pair.vec;
                        let mut geometry = [[0.0;5];6];
                        tb_gxtb_scalar::multipole::gxtb_raman_aes(&moments,
                            &[x,y,z,sources[i][10],sources[j][10]],
                            &[params.k3,params.k5,params.k7,params.k9,params.k3s,params.k5s,params.k7s,params.k9s,
                                pair.reference_distance,weights[0],weights[1],weights[2],weights[3],weights[4]],
                            &tangents,&mut [[0.0;20];6],&mut geometry);
                        for (lane,v) in geometry.into_iter().enumerate() {
                            for a in 0..3 {
                                w.cartesian[[3*i+a,lane]] -= v[a];
                                w.cartesian[[3*j+a,lane]] += v[a];
                            }
                            let scales = scale_weights.as_mut().unwrap();
                            scales[[i,lane]] += v[3];
                            scales[[j,lane]] += v[4];
                        }
                    }
                    let damp = [
                        (pair.damping.f3, params.k3, params.k3s),
                        (pair.damping.f5, params.k5, params.k5s),
                        (pair.damping.f7, params.k7, params.k7s),
                        (pair.damping.f9, params.k9, params.k9s),
                    ]
                    .map(|(v, k, ks)| {
                        damping_curvature(v, k, ks, pair.distance, pair.reference_distance)
                    });
                    add_pair(i, j, &|x, y, moments| {
                        let vector = std::array::from_fn(|a| HyperDual {
                            value: pair.vec[a],
                            x: Real::from(a == x),
                            y: Real::from(a == y),
                            xy: 0.0,
                        });
                        let r2 = dot3(vector, vector);
                        let r = r2.sqrt();
                        aes_pair_rank_energy(
                            vector,
                            r2,
                            r,
                            damp.map(|[v, f, h]| r.compose(v, f, h)),
                            moments,
                        )
                    });
                }
            }
        } else {
            let mut visit = |i: usize, j: usize, lower: &[MultipoleKernelDerivative; 6], higher: &HigherRankCurvature| {
                if let Some(w)=raman.as_deref_mut() {
                    let factor=if i==j {0.5} else {1.0};
                    for (lane,(a,b)) in RAMAN_PAIRS.into_iter().enumerate() {
                        for x in 0..5 {
                            let moment=|atom:usize,axis:usize,slot:usize| {
                                let state=&w.states[axis];
                                AesMoment {
                                    charge:HyperDual::constant(state.qat[0][atom]),
                                    dipole:dipole_at(&state.dpat[0],atom).map(HyperDual::constant),
                                    quadrupole:quadrupole_at(&state.qpat[0],atom).map(HyperDual::constant),
                                    scale:HyperDual {value:sources[atom][10],x:f64::from(x==slot),..Default::default()},
                                }
                            };
                            let value=[(a,b),(b,a)].into_iter().map(|(u,v)|
                                periodic_pair_ranks(lower,higher,x,x,[moment(i,u,3),moment(j,v,4)])
                                    .into_iter().zip(weights).map(|(rank,weight)|rank.x*weight).sum::<Real>()
                            ).sum::<Real>()*factor;
                            if x<3 {
                                w.cartesian[[3*i+x,lane]]-=value;
                                w.cartesian[[3*j+x,lane]]+=value;
                            } else {scale_weights.as_mut().unwrap()[[if x==3{i}else{j},lane]]+=value;}
                        }
                    }
                }
                add_pair(i, j, &|x, y, moments| {
                    periodic_pair_ranks(lower, higher, x, y, moments)
                });
            };
            if hessian_requested {
                self.for_each_periodic_pair_curvature(structure, &mut visit)?;
            } else {
                self.for_each_periodic_pair_derivatives(structure, false, &mut visit)?;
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
        let moment_fields = raman.as_ref().map(|w| w.states.each_ref().map(|field| {
            let mut source = Array1::zeros(extent);
            for i in 0..n {
                let offset = SOURCES*i;
                source[offset] = field.qat[0][i];
                for (k,v) in dipole_at(&field.dpat[0],i).into_iter()
                    .chain(quadrupole_at(&field.qpat[0],i)).enumerate() {
                    source[offset+1+k] = v;
                }
            }
            source_hessian.dot(&source)
        }));
        let (moments_first, [aes_second, h1_second], [aes_integrals, anisotropy_integrals]) =
            contracted_multipole_response(structure, basis, density, moving_basis, &adjoints,
                raman.as_deref_mut().zip(moment_fields.as_ref()),hessian_requested)?;
        if hessian_requested { term.hessian += &aes_second; }
        let mut jacobian = Array2::zeros((extent, d));
        let scale_cn = gxtb_aes_dipole_response_scale_cn_derivatives(structure, cn)?;
        let mut cn_adjoint = Array1::zeros(n);
        let mut cn_jacobian = Array2::zeros((n, d));
        let mut cn_second = Array1::zeros(n);
        for i in 0..n {
            let offset = SOURCES * i;
            jacobian.row_mut(offset).assign(&charge.first.row(i));
            jacobian
                .slice_mut(s![offset + 1..offset + 10, ..])
                .assign(&moments_first.slice(s![MOMENTS * i..MOMENTS * (i + 1), ..]));
            let grad = source_gradient[offset + 10];
            cn_adjoint[i] = grad * scale_cn[i];
            cn_second[i] = -0.5 * cn_adjoint[i] / (cn[i] + GXTB_AES_CN_SQRT_EPSILON);
            for (x, value) in cn_jacobian.row_mut(i).iter_mut().enumerate() {
                *value = cn_first[[x % 3, x / 3, i]];
                jacobian[[offset + 10, x]] = *value * scale_cn[i];
            }
        }
        if hessian_requested {
            term.hessian += &cn_jacobian.t().dot(&(&cn_jacobian * &cn_second.insert_axis(ndarray::Axis(1))));
            let atomic_weights = source_gradient.slice(s![..;SOURCES]);
            charge_curvature(atomic_weights, &mut term.hessian)?;
            term.gradient += &jacobian.t().dot(&source_gradient);
        }
        if let (Some(w),Some(mut scales)) = (raman,scale_weights) {
            for (mut row, slope) in scales.rows_mut().into_iter().zip(scale_cn) { row *= slope; }
            w.cartesian += &cn_jacobian.t().dot(&scales);
        }
        let potential = source_hessian.dot(&jacobian);
        if hessian_requested {
            term.hessian += &jacobian.t().dot(&potential);
            let mixed = jacobian.t().dot(&source_cartesian);
            term.hessian += &mixed;
            term.hessian += &mixed.t();
        }
        if !term.energy.is_finite()
            || term
                .gradient
                .iter()
                .chain(term.hessian.iter())
                .any(|x| !x.is_finite())
        {
            return Err(Error::Numerical("nonfinite g-xTB AES curvature".into()));
        }
        let (h1, anisotropy_field) = if hessian_requested {
            anisotropy_curvature(structure, field, dipoles, &moments_first, h1_second)?
        } else {
            (NuclearEnergyTerm::default(), gxtb_h0_anisotropy_field_curvature(structure, None)?.0)
        };
        // The cell dipole is origin-dependent in bulk. Only the molecular field
        // contracts the atomic charge and dipole Jacobians in this form.
        let dipole_derivatives = if structure.periodic == mctc::io::PeriodicBoundary::None {
            let mut gradient = Array2::zeros((d, 3));
            for i in 0..n {
                for a in 0..3 {
                    let mut column = gradient.column_mut(a);
                    column.scaled_add(structure.positions[i][a], &charge.first.row(i));
                    column += &moments_first.row(MOMENTS * i + a);
                    column[3 * i + a] += state.qat[0][i];
                }
            }
            gradient
        } else {
            Array2::zeros((0, 3))
        };
        let response = MultipoleNuclearResponse {
            dipole_derivatives,
            anisotropy_integrals,
            anisotropy_field,
            aes_integrals,
            aes_potential: potential + source_cartesian,
            aes_base: source_gradient,
            aes_kernel: source_hessian,
        };
        Ok(([term, h1], cn_adjoint, response))
    }

    fn for_each_periodic_pair_curvature(
        &self,
        structure: &Structure,
        emit: impl FnMut(usize, usize, &[MultipoleKernelDerivative; 6], &HigherRankCurvature),
    ) -> Result<()> {
        self.for_each_periodic_pair_derivatives(structure, true, emit)
    }

    fn for_each_periodic_pair_derivatives(
        &self,
        structure: &Structure,
        hessian_requested: bool,
        mut emit: impl FnMut(usize, usize, &[MultipoleKernelDerivative; 6], &HigherRankCurvature),
    ) -> Result<()> {
        if self.periodic_convention != GxtbAesPeriodicConvention::Variational {
            return Err(Error::UnsupportedProperty(
                "AES curvature requires variational periodic electrostatics".into(),
            ));
        }
        let images = self.higher_rank_images(structure)?;
        let (c3, c5) = self.periodic_ewald_asymptotes();
        let params = self.damping;
        for_each_periodic_multipole_curvature(
            structure,
            &self.reference_distances,
            [c3, c5],
            hessian_requested,
            |r, reference| {
                let damping = params.damping_values(r, reference);
                [
                    damping_curvature(damping.f3, params.k3, params.k3s, r, reference),
                    damping_curvature(damping.f5, params.k5, params.k5s, r, reference),
                ]
            },
            |i, j, lower| {
                let higher = self.higher_rank_pair_curvature(structure, i, j, &images, hessian_requested)?;
                emit(i, j, lower, &higher);
                Ok(())
            },
        )
    }
}

pub(super) fn damping_curvature(
    value: Real,
    k: Real,
    ks: Real,
    distance: Real,
    reference: Real,
) -> [Real; 3] {
    let first = aes_damping_distance_derivative(k, ks, distance, reference);
    [
        value,
        first,
        -2.0 * ks * ks * (distance - reference) * first,
    ]
}

fn periodic_pair_ranks(
    lower: &[MultipoleKernelDerivative; 6],
    higher: &HigherRankCurvature,
    x: usize,
    y: usize,
    [left, right]: [AesMoment<HyperDual>; 2],
) -> [HyperDual; 5] {
    let index = if x < 3 {
        x * (x + 1) / 2 + y
    } else if y < 3 {
        y * (y + 3) / 2
    } else {
        0
    };
    let select = |jet: HyperDual| {
        if x < 3 {
            jet
        } else if y < 3 {
            HyperDual {
                value: jet.value,
                x: 0.0,
                y: jet.x,
                xy: 0.0,
            }
        } else {
            HyperDual::constant(jet.value)
        }
    };
    let sdq = &lower[index];
    let (dq, qq) = &higher[index];
    let li = left.dipole.map(|m| left.scale * m);
    let rj = right.dipole.map(|m| right.scale * m);
    let mut ranks = [HyperDual::default(); 5];
    for a in 0..3 {
        ranks[0] = ranks[0] + select(sdq.sd[a]) * (right.charge * li[a] - left.charge * rj[a]);
        for b in 0..3 {
            ranks[1] = ranks[1] + select(sdq.dd[a][b]) * li[a] * rj[b];
        }
        for b in 0..6 {
            ranks[3] = ranks[3]
                + select(dq[6 * a + b])
                    * (li[a] * right.quadrupole[b] - rj[a] * left.quadrupole[b]);
        }
    }
    for a in 0..6 {
        ranks[2] = ranks[2]
            + select(sdq.sq[a])
                * (left.charge * right.quadrupole[a] + right.charge * left.quadrupole[a]);
        for b in 0..6 {
            ranks[4] = ranks[4] + select(qq[6 * a + b]) * left.quadrupole[a] * right.quadrupole[b];
        }
    }
    ranks
}

fn anisotropy_curvature(
    structure: &Structure,
    field: Array2<Real>,
    dipoles: ArrayView2<'_, Real>,
    moments_first: &Array2<Real>,
    dipole_second: Array2<Real>,
) -> Result<(NuclearEnergyTerm, Array2<Real>)> {
    // The half sum of the two local origins gives one Mulliken dipole contraction.
    let (field_first, field_second) = gxtb_h0_anisotropy_field_curvature(structure, Some(dipoles))?;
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
    Ok((result, field_first))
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
    mut raman: Option<(&mut RamanWeights,&[Array1<Real>;3])>,
    hessian_requested: bool,
) -> Result<(Array2<Real>, [Array2<Real>; 2], [LocalFockTangents<4>; 2])> {
    let n = structure.natoms;
    let d = 3 * n;
    let mut jacobian = Array2::zeros((MOMENTS * n, d));
    let mut descriptor_jacobian = Array2::zeros((MOMENTS * n, n));
    let mut hessians = std::array::from_fn(|_| Array2::zeros(if hessian_requested { (d,d) } else { (0,0) }));
    let mut descriptor_gradient = Array2::zeros((2, n));
    let hn = if hessian_requested { n } else { 0 };
    let mut descriptor_hessian = std::array::from_fn::<_, 2, _>(|_| Array2::zeros((hn, hn)));
    let mut mixed = std::array::from_fn::<_, 2, _>(|_| Array2::zeros((hn, 3 * hn)));
    let mut tangents = std::array::from_fn(|_| LocalFockTangents::new(basis));
    let mut moments = MultipoleCgtoWorkspace::default();
    let cutoff = basis.realspace_cutoff(None);
    let cutoff2 = cutoff.powi(2);
    let descriptors = &moving.descriptors;
    let mut descriptor_weights = raman.as_ref().map(|_| Array2::<Real>::zeros((n,6)));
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
                let (l, lq) = (&shell[bra][0], &shell[bra][1]);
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
                    let (r, rq) = (&shell[ket][0], &shell[ket][1]);
                    if crate::integral::overlap::cgto_pair_screened(l, r, r2, basis.intcut) {
                        continue;
                    }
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
                    let density_contract = |integral: ArrayView2<'_, Real>| {
                        -ndarray::Zip::from(&p).and(integral)
                            .fold(0.0, |sum, &weight, &value| sum + weight * value)
                    };
                    let contract = |dip: &[Array2<Real>; 3], quad: &[Array2<Real>; 6], transpose| {
                        std::array::from_fn::<_, MOMENTS, _>(|m| {
                            let c = component(m);
                            let integral = if m < 3 { &dip[c] } else { &quad[c - 3] };
                            density_contract(if transpose { integral.t() } else { integral.view() })
                        })
                    };
                    let mut emit = |atom, slot, dip: &[Array2<Real>; 3], quad: &[Array2<Real>; 6], scale| {
                        if let Some((w, potentials)) = &mut raman {
                            let field_moments = w.states.each_ref().map(|state| std::array::from_fn::<_, MOMENTS,_>(|m| {
                                let c = component(m);
                                let integral = if m < 3 { &dip[c] } else { &quad[c-3] };
                                state.density.iter().map(|p| {
                                    let tile = p.slice(s![row..row+integral.nrows(),col..col+integral.ncols()]);
                                    -ndarray::Zip::from(tile).and(integral).fold(0.0,|s,&p,&v| s+p*v)
                                }).sum::<Real>()
                            }));
                            for (lane,(a,b)) in RAMAN_PAIRS.into_iter().enumerate() {
                                let mut value = if structure.periodic==PeriodicBoundary::None {
                                    -field_moments[a][b]-field_moments[b][a]
                                } else { 0.0 };
                                for m in 0..MOMENTS {
                                    value += field_moments[a][m]*potentials[b][i*SOURCES+1+m]
                                           + field_moments[b][m]*potentials[a][i*SOURCES+1+m];
                                }
                                if slot == 3 { descriptor_weights.as_mut().unwrap()[[atom,lane]] += scale*value; }
                                else { w.cartesian[[3*atom+slot,lane]] += scale*value; }
                            }
                        }
                        let symmetry = if i == j { 1.0 } else { 0.5 };
                        for (k, target) in tangents.iter_mut().enumerate() {
                            let mut block = Array2::zeros(p.dim());
                            for (m, &v) in moment_weights.row(k).iter().enumerate() {
                                if v != 0.0 {
                                    let c = component(m);
                                    let integral = if m < 3 { &dip[c] } else { &quad[c - 3] };
                                    block.scaled_add(-v, integral);
                                }
                            }
                            target.add(atom, slot, row, col, block.view(), symmetry * scale);
                        }
                    };
                    let integrals =
                        |l, r| multipole_grad_cgto_gxtb_ordered(l, r, r2, &delta, basis.intcut);
                    let mut add_descriptor_derivative = |value: [Real; MOMENTS], atom| {
                        for (m, v) in value.into_iter().enumerate() {
                            descriptor_jacobian[[MOMENTS * i + m, atom]] += v;
                        }
                        for (k, v) in weighted(value).into_iter().enumerate() {
                            descriptor_gradient[[k, atom]] += v;
                        }
                    };
                    for (atom, left, right) in [(i, lq, r), (j, l, rq)] {
                        if !hessian_requested {
                            // The value kernel centers the operator on its second shell.
                            multipole_cgto_into(right, left, r2, &delta.map(|v| -v), basis.intcut, &mut moments);
                            let da = moments.dipole.each_ref().map(|m| m.t().to_owned());
                            let qa = moments.quadrupole.each_ref().map(|m| m.t().to_owned());
                            add_descriptor_derivative(contract(&da, &qa, false), atom);
                            emit(atom, 3, &da, &qa, 1.0);
                            continue;
                        }
                        let (_, da, qa, _, _, dr, _, qr) = integrals(left, right);
                        add_descriptor_derivative(contract(&da, &qa, false), atom);
                        emit(atom, 3, &da, &qa, 1.0);
                        if hessian_requested && i != j {
                            for a in 0..3 {
                                for (k, v) in
                                    weighted(contract(&dr[a], &qr[a], false)).into_iter().enumerate()
                                {
                                    mixed[k][[atom, 3 * j + a]] += v;
                                    mixed[k][[atom, 3 * i + a]] -= v;
                                }
                            }
                        }
                    }
                    if hessian_requested {
                        for (a, b, left, right, cross) in [
                            (i, i, &shell[bra][2], r, false),
                            (j, j, l, &shell[ket][2], false),
                            (i, j, lq, rq, true),
                        ] {
                            // The value kernel centers moments on its second shell.
                            multipole_cgto_into(right, left, r2, &delta.map(|v| -v), basis.intcut, &mut moments);
                            for (k, v) in weighted(contract(&moments.dipole, &moments.quadrupole, true))
                                .into_iter().enumerate()
                            {
                                descriptor_hessian[k][[a, b]] += v;
                                if cross {
                                    descriptor_hessian[k][[b, a]] += v;
                                }
                            }
                        }
                    }
                    if i != j {
                        let (_, _, _, _, _, dr, _, qr) = integrals(l, r);
                        let rr = hessian_requested.then(||multipole_curvature(l, r, delta, basis.intcut))
                            .transpose().map_err(|message| Error::InvalidInput(message.into()))?;
                        for a in 0..3 {
                            emit(j, a, &dr[a], &qr[a], 1.0);
                            emit(i, a, &dr[a], &qr[a], -1.0);
                            for (m, v) in contract(&dr[a], &qr[a], false).into_iter().enumerate() {
                                jacobian[[MOMENTS * i + m, 3 * j + a]] += v;
                                jacobian[[MOMENTS * i + m, 3 * i + a]] -= v;
                            }
                            let Some(rr)=&rr else {continue};
                            for b in 0..3 {
                                let moments = std::array::from_fn(|m| {
                                    density_contract(rr.slice(s![a, b, 1 + component(m), .., ..]))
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
    jacobian += &descriptor_jacobian.dot(&descriptors.first);
    if let (Some((w,_)),Some(q)) = (raman,descriptor_weights) {
        w.cartesian += &descriptors.first.t().dot(&q);
    }
    if !hessian_requested {return Ok((jacobian,hessians,tangents));}
    for (k, hessian) in hessians.iter_mut().enumerate() {
        *hessian += &descriptors
            .first
            .t()
            .dot(&descriptor_hessian[k].dot(&descriptors.first));
        let mixed = descriptors.first.t().dot(&mixed[k]);
        *hessian += &mixed;
        *hessian += &mixed.t();
        descriptors.add_curvature(descriptor_gradient.row(k), hessian)?;
    }
    Ok((jacobian, hessians, tangents))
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
    fn periodic_aes_curvature_preserves_each_rank_and_its_analytical_gradient() {
        let structure = Structure::new(
            vec![Element::O, Element::C],
            vec![[0.15, 0.25, 0.35].into(), [2.7, 1.1, 0.6].into()],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(7.1, 0.4, 0.2, 0.0, 8.2, 0.3, 0.0, 0.0, 9.3)),
            PeriodicBoundary::Bulk,
        );
        let aes =
            Electrostatics::from_gxtb_tables_with_coordination_numbers(&structure, &[1.1, 2.3])
                .unwrap()
                .with_periodic_higher_rank_cutoff(15.0, 4.0)
                .unwrap();
        let charges = [-0.42, 0.42];
        let dipoles = Array2::from_shape_fn((3, 2), |(a, i)| 0.18 - 0.11 * (a + 2 * i) as Real);
        let quadrupoles = Array2::from_shape_fn((6, 2), |(a, i)| 0.23 - 0.09 * (a + 3 * i) as Real);
        let moment = |atom: usize, scale_derivative: bool| AesMoment {
            charge: HyperDual::constant(charges[atom]),
            dipole: dipole_at(&dipoles, atom).map(HyperDual::constant),
            quadrupole: quadrupole_at(&quadrupoles, atom).map(HyperDual::constant),
            scale: HyperDual {
                value: aes.dipole_response_scale[atom],
                x: Real::from(scale_derivative),
                y: 0.0,
                xy: 0.0,
            },
        };
        let expected_energy = aes
            .variational_energy_terms(&structure, &charges, &dipoles, &quadrupoles)
            .unwrap();
        let expected = aes
            .periodic_rank_gradient_sigma_and_scale_adjoints(
                &structure,
                &charges,
                &dipoles,
                &quadrupoles,
            )
            .unwrap();
        let mut energy = [0.0; 5];
        let mut gradient = [[[0.0; 3]; 2]; 5];
        let mut scale = [[0.0; 2]; 5];
        aes.for_each_periodic_pair_curvature(&structure, |i, j, lower, higher| {
            let weight = if i == j { 0.5 } else { 1.0 };
            for a in 0..3 {
                let ranks =
                    periodic_pair_ranks(lower, higher, a, a, [moment(i, false), moment(j, false)]);
                for (rank, value) in ranks.into_iter().enumerate() {
                    if a == 0 {
                        energy[rank] += weight * value.value;
                    }
                    gradient[rank][i][a] -= weight * value.x;
                    gradient[rank][j][a] += weight * value.x;
                    if i != j {
                        assert!(value.xy.is_finite());
                    }
                }
            }
            for (atom, moments) in [
                (i, [moment(i, true), moment(j, false)]),
                (j, [moment(i, false), moment(j, true)]),
            ] {
                let ranks = periodic_pair_ranks(lower, higher, 3, 3, moments);
                for (rank, value) in ranks.into_iter().enumerate() {
                    scale[rank][atom] += weight * value.x;
                }
            }
        })
        .unwrap();
        let expected_energy = [
            expected_energy.charge_dipole,
            expected_energy.dipole_dipole,
            expected_energy.charge_quadrupole,
            expected_energy.dipole_quadrupole,
            expected_energy.quadrupole_quadrupole,
        ];
        for rank in 0..5 {
            assert!(expected_energy[rank].abs() > 1.0e-7);
            assert!(
                (energy[rank] - expected_energy[rank]).abs() < 1.0e-13,
                "rank {rank}"
            );
            for i in 0..2 {
                assert!((scale[rank][i] - expected.scale_adjoint[rank][i]).abs() < 1.0e-13);
                for a in 0..3 {
                    let error = (gradient[rank][i][a] - expected.gradient[rank][[i, a]]).abs();
                    assert!(
                        error < 1.0e-13,
                        "rank {rank}, atom {i}, axis {a}, error {error}"
                    );
                }
            }
        }
    }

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
        let shells = molecular_shell_derivatives(&structure, basis, &descriptors.effective, false).unwrap();
        let moving = MolecularBasisDerivatives {
            descriptors: descriptors.into(),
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
        let (first, [_, second], _) =
            contracted_multipole_response(&structure, basis, density.view(), &moving, &weights,None,true)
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
        let (term, _) = anisotropy_curvature(&structure, field, dipoles, &first, second).unwrap();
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
