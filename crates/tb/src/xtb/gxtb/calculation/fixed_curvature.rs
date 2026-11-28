//! Fixed-AO-density molecular energy curvature. The derivatives act on
//! the same moving AO metric as the occupied-space and CP-SCF contributions.

use super::*;
use crate::multicharge::eeqbc2025::Eeqbc2025SolveInput;
use crate::repulsion::gxtb::{repulsion_cartesian_curvature, GxtbRepulsionChargeLaw};
use crate::scf::dense_fock::DenseFockInput;
use crate::xtb::acp::{AcpModel, AcpParameters};
use crate::xtb::gxtb::{
    charge::*,
    model::{
        gxtb_h0_shell_selfenergy_from_internal_cn,
        gxtb_internal_coordination_numbers_with_derivatives, gxtb_internal_erf_count,
        gxtb_internal_erf_count_derivative, INTERNAL_CN_CUTOFF, INTERNAL_CN_KCN,
    },
    multipole::Electrostatics,
    orbital_response::NuclearEnergyTerm,
    spin::Polarization,
    Model, PreparedSystem,
};
use crate::xtb::gxtb_xtb_param_data::{CN_RCOV, TB4_KSHELL_GLOBAL};
use crate::xtb::h0::gxtb_eht_molecular_curvature;
use crate::xtb::qvszp::{
    molecular_descriptor_response, molecular_shell_derivatives, AtomicChargeDerivatives,
    MolecularBasisDerivatives,
};
use mctc::hyperdual::HyperDual as Jet;
use ndarray::{Array1, Array3, ArrayView2};
use std::collections::BTreeMap;

struct Pair {
    i: usize,
    j: usize,
    unit: [f64; 3],
    distance: f64,
}

impl Pair {
    fn distance_response(&self, x: usize, y: usize) -> Jet {
        let sign = |a| f64::from(a == self.i) - f64::from(a == self.j);
        let dx = sign(x / 3) * self.unit[x % 3];
        let dy = sign(y / 3) * self.unit[y % 3];
        Jet {
            value: self.distance,
            x: dx,
            y: dy,
            xy: (sign(x / 3) * sign(y / 3) * f64::from(x % 3 == y % 3) - dx * dy) / self.distance,
        }
    }
}

struct Shell {
    atom: usize,
    hardness: [f64; 3],
    chemical_potential: [f64; 3],
    reference_charge: f64,
    cubic: f64,
    quartic: f64,
}

// Both local shell parameters are affine in sqrt(CN + epsilon).
fn cn_derivatives(value: Option<f64>, slope: Option<f64>, cn: f64, eps: f64) -> Result<[f64; 3]> {
    let (v, f) = value
        .zip(slope)
        .ok_or_else(|| Error::InvalidInput("missing shell charge parameters".into()))?;
    Ok([v, f, -0.5 * f / (cn + eps)])
}

const TERMS: [&str; 4] = ["tb1", "tb3", "tb4", "spin"];

fn internal_cn_radial_derivatives(r: Real, rc: Real) -> [Real; 3] {
    let first = gxtb_internal_erf_count_derivative(r, rc);
    [
        gxtb_internal_erf_count(r, rc),
        first,
        -2.0 * (INTERNAL_CN_KCN / rc).powi(2) * (r - rc) * first,
    ]
}

fn add_internal_cn_curvature(
    structure: &Structure,
    translations: ArrayView2<'_, Real>,
    terms: &mut [(&mut Array2<Real>, &Array1<Real>)],
) -> Result<()> {
    internal_cn_pair_curvature(structure, translations, |i, j, block| {
        for (hessian, adjoint) in terms.iter_mut() {
            let weight = adjoint[i] + adjoint[j];
            add_pair_curvature(hessian.view_mut(), i, j, block, weight);
        }
    })
}

fn add_pair_curvature(
    mut hessian: ndarray::ArrayViewMut2<'_, Real>,
    i: usize,
    j: usize,
    block: [[Real; 3]; 3],
    weight: Real,
) {
    for a in 0..3 {
        for b in 0..3 {
            let v = weight * block[a][b];
            hessian[[3 * i + a, 3 * i + b]] += v;
            hessian[[3 * j + a, 3 * j + b]] += v;
            hessian[[3 * i + a, 3 * j + b]] -= v;
            hessian[[3 * j + a, 3 * i + b]] -= v;
        }
    }
}

fn internal_cn_pair_curvature(
    structure: &Structure,
    translations: ArrayView2<'_, Real>,
    mut emit: impl FnMut(usize, usize, [[Real; 3]; 3]),
) -> Result<()> {
    let central = Array2::zeros((1, 3));
    let translations = if translations.nrows() == 0 {
        central.view()
    } else {
        translations
    };
    let cutoff2 = INTERNAL_CN_CUTOFF * INTERNAL_CN_CUTOFF;
    for (i, &zi) in structure.elements.iter().enumerate() {
        for (j, &zj) in structure.elements[..i].iter().enumerate() {
            let delta = structure.positions[i] - structure.positions[j];
            let rc =
                CN_RCOV[zi.atomic_number() as usize - 1] + CN_RCOV[zj.atomic_number() as usize - 1];
            for image in translations.rows() {
                let vector = delta - nalgebra::Vector3::new(image[0], image[1], image[2]);
                let r2 = vector.norm_squared();
                if r2 == cutoff2 || r2 == 1.0e-12 {
                    return Err(Error::InvalidInput(
                        "internal CN curvature is undefined at the cutoff".into(),
                    ));
                }
                if r2 > cutoff2 || r2 < 1.0e-12 {
                    continue;
                }
                let r = r2.sqrt();
                let [_, first, second] = internal_cn_radial_derivatives(r, rc);
                let unit = vector / r;
                let tangent = first / r;
                let block = std::array::from_fn(|a| {
                    std::array::from_fn(|b| {
                        (second - tangent) * unit[a] * unit[b] + tangent * Real::from(a == b)
                    })
                });
                emit(i, j, block);
            }
        }
    }
    Ok(())
}

impl GxtbCalculation {
    pub(in crate::xtb::gxtb) fn add_basis_curvatures(
        &self,
        moving_basis: &MolecularBasisDerivatives,
        charges: &AtomicChargeDerivatives,
        overlap_first: &[Array2<Real>],
        terms: &mut BTreeMap<&'static str, NuclearEnergyTerm>,
    ) -> Result<()> {
        let structure = self.system.prepared_structure();
        let prepared = self
            .system
            .prepared_components(structure, super::super::ResponseLevel::Energy)?
            .ok_or_else(|| Error::InvalidInput("missing molecular ACP geometry".into()))?;
        let acp = AcpModel::new(AcpParameters::from_gxtb_tables())?;
        let source = prepared
            .acp_source
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("missing prepared molecular ACP source".into()))?;
        let state = self
            .state()?
            .ok_or_else(|| Error::InvalidInput("missing g-xTB ACP density".into()))?;
        let density = match state.density.as_slice() {
            [p] => std::borrow::Cow::Borrowed(p),
            [pa, pb] => std::borrow::Cow::Owned(pa + pb),
            _ => return Err(Error::InvalidInput("invalid ACP density channels".into())),
        };
        let cn_first;
        let derivatives = if let Some(bundle) = &prepared.internal_coordination_derivatives {
            bundle.cartesian_derivatives()
        } else {
            (_, cn_first, _) = gxtb_internal_coordination_numbers_with_derivatives(
                structure,
                prepared.state.translations(),
            )?;
            cn_first.view()
        };
        let (mut acp, acp_cn) = acp.fixed_density_curvature(
            structure,
            &prepared.acp_basis,
            source,
            density.view(),
            moving_basis,
            derivatives,
        )?;
        let model = self.method.model_for_structure(structure)?;
        let basis = &prepared.acp_basis;
        let mut exchange = model.mfx_ofx_dense_fock_from_pre_scf_state_with_gxtb_defaults(
            structure,
            basis,
            &prepared.state,
        )?;
        let exchange = exchange.molecular_curvature(
            DenseFockInput {
                structure,
                basis,
                overlap: self.overlap()?,
                density: &state.density,
                nspin: state.density.len(),
                charge_shell_charges: Some(state.qsh[0].view()),
            },
            moving_basis,
            overlap_first,
        )?;
        terms.insert("combined_exchange", exchange);
        let eeqbc = model.eeqbc2025().molecular_charge_response(
            Eeqbc2025SolveInput {
                positions: prepared.state.positions(),
                translations: prepared.state.translations(),
                external_potential: None,
                total_charge: structure.total_charge,
            },
            model.eeqbc2025_parameters(),
        )?;
        let [_, h0_descriptors] = molecular_descriptor_response(structure, &eeqbc)?;
        let h0_basis = &prepared.h0_basis;
        let h0_basis_response = MolecularBasisDerivatives {
            shells: molecular_shell_derivatives(structure, h0_basis, &h0_descriptors, true)?,
            descriptors: h0_descriptors,
        };
        let h0 = CoreHamiltonian::new_gxtb(structure, h0_basis)?;
        let levels =
            gxtb_h0_shell_selfenergy_from_internal_cn(&h0, h0_basis, structure, &prepared.state)?;
        let (mut eht, eht_cn) = gxtb_eht_molecular_curvature(
            &h0,
            structure,
            h0_basis,
            &h0_basis_response,
            density.view(),
            derivatives,
            &levels,
        )?;
        let cn = prepared.state.coordination_numbers().internal();
        let aes = Electrostatics::from_gxtb_tables_with_coordination_numbers(structure, cn)?;
        let ([mut aes, h1], aes_cn) = aes.molecular_multipole_curvatures(
            structure,
            &prepared.acp_basis,
            density.view(),
            state,
            moving_basis,
            charges,
            cn,
            derivatives,
        )?;
        let rep = model.repulsion();
        let mut repulsion = repulsion_cartesian_curvature(
            prepared.state.positions(),
            prepared.state.translations(),
            model.element_ids(),
            model.atomic_numbers(),
            cn,
            derivatives,
            state.qat[0].as_slice().ok_or_else(|| {
                Error::InvalidInput("g-xTB repulsion curvature requires contiguous charges".into())
            })?,
            charges.first.view(),
            charges.second.view(),
            &rep.element.rep_alpha,
            &rep.element.rep_cn,
            GxtbRepulsionChargeLaw::linear(&rep.element.rep_zeff, &rep.element.rep_q),
            &rep.parameters,
        )?;
        add_internal_cn_curvature(
            structure,
            prepared.state.translations(),
            &mut [
                (&mut acp.hessian, &acp_cn),
                (&mut aes.hessian, &aes_cn),
                (&mut eht.hessian, &eht_cn),
                (&mut repulsion.hessian, &repulsion.coordination_adjoint),
            ],
        )?;
        terms.insert(
            "current_charge_repulsion",
            NuclearEnergyTerm {
                energy: repulsion.energy,
                gradient: repulsion.gradient,
                hessian: repulsion.hessian,
            },
        );
        terms.insert("acp", acp);
        terms.insert("aes", aes);
        terms.insert("h1_static", h1);
        terms.insert("eht", eht);
        Ok(())
    }

    pub(in crate::xtb::gxtb) fn add_dispersion_curvature(
        &self,
        first: &Array2<Real>,
        second: &Array3<Real>,
        terms: &mut BTreeMap<&'static str, NuclearEnergyTerm>,
    ) -> Result<()> {
        let Some(dispersion) = self.system.dispersion.scf_d4() else {
            return Ok(());
        };
        let state = self
            .state()?
            .ok_or_else(|| Error::InvalidInput("missing g-xTB dispersion charge state".into()))?;
        let values = dispersion.rev_nuclear_curvature(
            self.system.prepared_structure(),
            &state.qat[0],
            first,
            second,
        )?;
        for (label, (energy, gradient, hessian)) in ["d4_pair", "d4_atm"].into_iter().zip(values) {
            terms.insert(
                label,
                NuclearEnergyTerm {
                    energy,
                    gradient,
                    hessian,
                },
            );
        }
        Ok(())
    }
}

/// Differentiate the released scalar kernels. Reference populations are constant.
/// At fixed AO density, the shell charge derivatives come entirely from S(R).
pub(super) fn charge_energy_terms(
    model: &Model,
    structure: &Structure,
    prepared: &PreparedSystem,
    state: &ElectronicState,
    density: &[Array2<f64>],
    metric_first: &[Array2<f64>],
    shell_second: &[Array3<f64>],
) -> Result<BTreeMap<&'static str, NuclearEnergyTerm>> {
    let basis = &prepared.acp_basis;
    let n = structure.natoms;
    let d = n * 3;
    let cn0 = prepared.state.coordination_numbers().internal();
    let mut pairs = Vec::with_capacity(n * (n - 1) / 2);
    let numbers = model.atomic_numbers();
    for i in 0..n {
        for j in 0..i {
            let delta = structure.positions[i] - structure.positions[j];
            let r = delta.norm();
            if r * r <= 1e-12 {
                return Err(Error::InvalidInput(
                    "undefined charge curvature at coincident centers".into(),
                ));
            }
            pairs.push(Pair {
                i,
                j,
                unit: (delta / r).into(),
                distance: r,
            });
        }
    }
    let shells = (0..basis.nsh)
        .map(|s| {
            let i = basis.sh2at[s];
            let l = s - basis.ish_at[i];
            let z = numbers[i];
            let cn = cn0[i];
            Ok(Shell {
                atom: i,
                hardness: cn_derivatives(
                    gxtb_tb2_shell_hardness(z, l, cn),
                    gxtb_tb2_shell_hardness_cn_derivative(z, l, cn),
                    cn,
                    GXTB_TB2_CN_SQRT_EPS,
                )?,
                chemical_potential: cn_derivatives(
                    gxtb_tb1_onsite_chemical_potential(z, l, cn),
                    gxtb_tb1_onsite_chemical_potential_cn_derivative(z, l, cn),
                    cn,
                    GXTB_TB1_CN_SQRT_EPS,
                )?,
                reference_charge: gxtb_tb1_reference_shell_charge(z, l)
                    .ok_or_else(|| Error::InvalidInput("missing shell reference charge".into()))?,
                cubic: gxtb_tb3_shell_hubbard_derivative(z, l)
                    .ok_or_else(|| Error::InvalidInput("missing cubic shell coefficient".into()))?,
                quartic: GXTB_TB4_GLOBAL_SECOND_DERIVATIVE * TB4_KSHELL_GLOBAL[l],
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let spin = Polarization::from_gxtb_tables(structure, basis)?;
    let qfirst = density
        .iter()
        .map(|p| {
            let mut out = Array2::zeros((basis.nsh, d));
            for (x, sx) in metric_first.iter().enumerate() {
                for ((mu, nu), &v) in sx.indexed_iter() {
                    out[[basis.ao2sh[nu], x]] -= p[[mu, nu]] * v;
                }
            }
            out
        })
        .collect::<Vec<_>>();
    let second_order = SecondOrder::from_gxtb_tables(structure, basis, cn0)?;
    let screened = ScreenedCoulombCache::new(&second_order, structure, basis)?;
    let translations = prepared.state.translations();
    let (_, cn_gradient, _) =
        gxtb_internal_coordination_numbers_with_derivatives(structure, translations)?;
    let cn_first = Array2::from_shape_fn((n, d), |(i, x)| cn_gradient[[x % 3, x / 3, i]]);
    let mut cn_second = Array3::zeros((n, d, d));
    internal_cn_pair_curvature(structure, translations, |i, j, block| {
        for atom in [i, j] {
            add_pair_curvature(
                cn_second.index_axis_mut(ndarray::Axis(0), atom),
                i,
                j,
                block,
                1.0,
            );
        }
    })?;
    let reference = Array1::from_iter(shells.iter().map(|shell| shell.reference_charge));
    let screened_term = screened.cartesian_curvature(
        &second_order,
        structure,
        basis,
        cn0,
        cn_first.view(),
        cn_second.view(),
        state.qsh[0].view(),
        qfirst[0].view(),
        shell_second[0].view(),
        reference.view(),
    )?;
    let mut result = TERMS.map(|_| NuclearEnergyTerm {
        energy: 0.,
        gradient: Array1::zeros(d),
        hessian: Array2::zeros((d, d)),
    });
    let mut distance = vec![Jet::default(); n * n];
    let compose = |v: Jet, f: [f64; 3]| v.compose(f[0], f[1], f[2]);
    for x in 0..d {
        for y in 0..=x {
            let cn: Vec<_> = cn0
                .iter()
                .enumerate()
                .map(|(i, &value)| Jet {
                    value,
                    x: cn_first[[i, x]],
                    y: cn_first[[i, y]],
                    xy: cn_second[[i, x, y]],
                })
                .collect();
            for p in &pairs {
                let r = p.distance_response(x, y);
                distance[p.i * n + p.j] = r;
                distance[p.j * n + p.i] = r;
            }
            let shell_charge = |channel: usize, s: usize| Jet {
                value: state.qsh[channel][s],
                x: qfirst[channel][[s, x]],
                y: qfirst[channel][[s, y]],
                xy: shell_second[channel][[s, x, y]],
            };
            let q: Vec<_> = (0..basis.nsh).map(|s| shell_charge(0, s)).collect();
            let mut qat = vec![Jet::default(); n];
            let mut u = Vec::with_capacity(basis.nsh);
            for (s, shell) in shells.iter().enumerate() {
                qat[shell.atom] = qat[shell.atom] + q[s];
                u.push(compose(cn[shell.atom], shell.hardness));
            }
            let discont: Vec<_> = qat
                .iter()
                .map(|a| {
                    a.compose(
                        gxtb_tb1_discontinuity_switch(a.value),
                        gxtb_tb1_discontinuity_derivative(a.value),
                        gxtb_tb1_discontinuity_second_derivative(a.value),
                    )
                })
                .collect();
            let mut energies = [Jet::default(); TERMS.len()];
            for (s, sh) in shells.iter().enumerate() {
                let i = sh.atom;
                energies[0] =
                    energies[0] + compose(cn[i], sh.chemical_potential) * discont[i] * q[s];
                let qi2 = q[s] * q[s];
                energies[2] = energies[2] + qi2 * qi2 * (sh.quartic / 24.);
                for t in 0..=s {
                    let j = shells[t].atom;
                    let r = distance[i * n + j];
                    let tau = if i == j {
                        gxtb_tb3_onsite_tau(u[s], u[t])
                    } else {
                        gxtb_tb3_offsite_tau(u[s], u[t], r)
                    };
                    let multiplicity = if s == t { 0.5 } else { 1. };
                    energies[1] = energies[1]
                        + q[s]
                            * q[t]
                            * tau
                            * (q[s] * sh.cubic + q[t] * shells[t].cubic)
                            * (multiplicity / 3.);
                    if density.len() == 2 && i == j {
                        let w =
                            spin.atom_wll(i).unwrap()[[s - basis.ish_at[i], t - basis.ish_at[i]]];
                        energies[3] = energies[3]
                            + shell_charge(1, s) * shell_charge(1, t) * (multiplicity * w);
                    }
                }
            }
            for (target, e) in result.iter_mut().zip(energies) {
                if !e.value.is_finite() || !e.x.is_finite() || !e.xy.is_finite() {
                    return Err(Error::Numerical(
                        "nonfinite fixed-density charge curvature".into(),
                    ));
                }
                target.energy = e.value;
                target.gradient[x] = e.x;
                target.hessian[[x, y]] = e.xy;
                target.hessian[[y, x]] = e.xy;
            }
        }
    }
    let mut terms: BTreeMap<_, _> = TERMS.into_iter().zip(result).collect();
    terms.insert("tb2", screened_term);
    Ok(terms)
}
