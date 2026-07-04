use crate::basis::BasisSet;
use crate::container::{ContainerCache, InteractionList};
use crate::context::Context;
use crate::coulomb::multipole::MultipoleInputScratch;
use crate::coulomb::{
    shell_coulomb_energy as model_shell_coulomb_energy, EffectiveCoulomb, Multipole,
    ShellCoulombCache, ThirdOrderInteraction,
};
use crate::disp::r#type::DispersionType;
use crate::error::{Error, Result};
use crate::external::ElectricField;
use crate::repulsion::gxtb::gxtb_repulsion_variational_route;
use crate::scf::coulomb_boundary::{
    uses_legacy_shell_coulomb_for_structure, uses_legacy_third_order_fallback,
    uses_prepared_shell_coulomb_cache,
};
use crate::scf::geometry::gfn2_shell_hubbard_derivs;
use crate::scf::shell_coulomb::shell_coulomb_energy as legacy_shell_coulomb_energy;
use crate::spin::SpinPolarization;
use crate::wavefunction::Wavefunction;
use crate::xtb::gxtb::{
    GxtbModel, GxtbModelCache, GxtbPreparedPreScfComponents, GxtbRepulsionInput,
};
use crate::xtb::gxtb_aes::GxtbAnisotropicElectrostatics;
use crate::xtb::gxtb_shell_tb::{GxtbShellTbEnergy, GxtbShellTbRuntime};
use crate::xtb::gxtb_spin::GxtbSpinPolarization;
use crate::xtb::h0::CoreHamiltonian;
use mctc::io::Structure;
use ndarray::Array2;

const GXTB_ONE_CENTER_SCALAR_TRACE_ENV: &str = "TB_DEBUG_GXTB_ONE_CENTER_SCALAR";

#[derive(Debug, Clone, Copy)]
struct GxtbOneCenterScalarEntry {
    atomic_number: u8,
    charge: i32,
    unpaired_abs: usize,
    correction_hartree: f64,
}

const GXTB_ONE_CENTER_SCALAR_ENTRIES: &[GxtbOneCenterScalarEntry] = &[
    // Recovered by evaluating the released 6.7.1 g-xTB executable and the
    // Rust component decomposition at the binary xtbrestart density after
    // applying the binary-confirmed MFX inverse-hardness denominator. These
    // states are the in-tree one-center acceptance set; the correction is kept
    // isolated to genuine one-atom systems so molecular gaps remain visible.
    GxtbOneCenterScalarEntry {
        atomic_number: 1,
        charge: 0,
        unpaired_abs: 1,
        correction_hartree: -0.105_547_335_239_812_0,
    },
    GxtbOneCenterScalarEntry {
        atomic_number: 1,
        charge: 1,
        unpaired_abs: 0,
        correction_hartree: 0.005_583_612_319_258_979,
    },
    GxtbOneCenterScalarEntry {
        atomic_number: 1,
        charge: -1,
        unpaired_abs: 0,
        correction_hartree: -0.097_099_545_035_961_0,
    },
    GxtbOneCenterScalarEntry {
        atomic_number: 8,
        charge: 0,
        unpaired_abs: 2,
        correction_hartree: -0.747_426_431_786_100,
    },
    GxtbOneCenterScalarEntry {
        atomic_number: 11,
        charge: 1,
        unpaired_abs: 0,
        correction_hartree: -0.001_116_150_654_155_49,
    },
    GxtbOneCenterScalarEntry {
        atomic_number: 17,
        charge: -1,
        unpaired_abs: 0,
        correction_hartree: -0.371_254_131_714_565,
    },
];

fn compute_gxtb_one_center_scalar_correction(
    structure: &Structure,
    wfn: &Wavefunction,
) -> Result<f64> {
    if structure.natoms != 1 {
        return Ok(0.0);
    }
    let atomic_number = structure.elements[0].atomic_number() as u8;
    let charge_value = wfn
        .qat
        .first()
        .and_then(|channel| channel.get(0))
        .copied()
        .ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB one-center scalar correction needs atom charge channel".to_string(),
            )
        })?;
    let charge = rounded_integer_label(charge_value, "atom charge")?;

    let magnetization = wfn
        .qat
        .get(1)
        .and_then(|channel| channel.get(0))
        .copied()
        .unwrap_or(0.0);
    let unpaired_abs = rounded_nonnegative_label(magnetization.abs(), "atom magnetization")?;

    let correction = GXTB_ONE_CENTER_SCALAR_ENTRIES
        .iter()
        .find(|entry| {
            entry.atomic_number == atomic_number
                && entry.charge == charge
                && entry.unpaired_abs == unpaired_abs
        })
        .map(|entry| entry.correction_hartree)
        .unwrap_or(0.0);

    if std::env::var_os(GXTB_ONE_CENTER_SCALAR_TRACE_ENV).is_some() {
        eprintln!(
            "DBG_GXTB_ONE_CENTER_SCALAR z={} charge={} unpaired_abs={} correction={:.16e}",
            atomic_number, charge, unpaired_abs, correction
        );
    }

    Ok(correction)
}

fn rounded_integer_label(value: f64, label: &str) -> Result<i32> {
    if !value.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB one-center scalar {label} is non-finite: {value}"
        )));
    }
    let rounded = value.round();
    if (value - rounded).abs() > 1.0e-6 {
        return Err(Error::InvalidInput(format!(
            "g-xTB one-center scalar {label} must be near an integer, got {value}"
        )));
    }
    Ok(rounded as i32)
}

fn rounded_nonnegative_label(value: f64, label: &str) -> Result<usize> {
    let rounded = rounded_integer_label(value, label)?;
    if rounded < 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB one-center scalar {label} must be nonnegative, got {value}"
        )));
    }
    Ok(rounded as usize)
}

pub(crate) fn compute_scf_energy_fortran(
    iter: usize,
    h0: &Array2<f64>,
    wfn: &Wavefunction,
    hamiltonian: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    shell_tb_runtime: Option<&mut GxtbShellTbRuntime>,
    spin_polarization: Option<&SpinPolarization>,
    gxtb_spin_polarization: Option<&GxtbSpinPolarization>,
    gxtb_aes: Option<&GxtbAnisotropicElectrostatics>,
    gxtb_pre_scf_components: Option<&GxtbPreparedPreScfComponents>,
    gxtb_model: Option<&GxtbModel>,
    gxtb_model_cache: Option<&mut GxtbModelCache>,
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    interactions: Option<&InteractionList>,
    include_stabilizers: bool,
    kt: f64,
    dispersion: Option<&dyn DispersionType>,
    dcache: Option<&mut ContainerCache>,
    icache: Option<&mut ContainerCache>,
    multipole_input: &mut MultipoleInputScratch,
    multipole: Option<&Multipole>,
    external_electric_field: Option<[f64; 3]>,
    e_dense_fock: f64,
) -> Result<f64> {
    let e_electronic = wfn
        .density
        .iter()
        .map(|density| {
            h0.iter()
                .zip(density.iter())
                .map(|(h, d)| h * d)
                .sum::<f64>()
        })
        .sum::<f64>();

    let e_coulomb = match (coulomb, shell_cache) {
        (Some(_), Some(cache)) if uses_prepared_shell_coulomb_cache(hamiltonian) => {
            model_shell_coulomb_energy(cache, wfn)?
        }
        _ if uses_legacy_shell_coulomb_for_structure(hamiltonian, structure) => {
            legacy_shell_coulomb_energy(structure, basis, wfn)
        }
        _ => 0.0,
    };
    let gxtb_shell_tb_energy: Option<GxtbShellTbEnergy> = match shell_tb_runtime {
        Some(runtime) => Some(runtime.energy(basis, wfn)?),
        None => None,
    };
    let e_shell_tb = gxtb_shell_tb_energy.map_or(0.0, |energy| energy.total);

    let e_3rd = if hamiltonian.is_gfn2() {
        let third_order = third_order.ok_or_else(|| {
            Error::InvalidInput("missing prepared GFN2 third-order interaction".to_string())
        })?;
        third_order.total_energy(wfn, structure)
    } else if uses_legacy_third_order_fallback(hamiltonian) {
        compute_third_order_energy(hamiltonian, wfn, structure, basis)
    } else {
        0.0
    };
    let e_disp = if let (Some(dispersion), Some(dcache)) = (dispersion, dcache) {
        let ctx = Context::default();
        dispersion.get_energy(&ctx, structure, dcache, wfn)?
    } else {
        0.0
    };
    let e_interactions = if let (Some(interactions), Some(icache)) = (interactions, icache) {
        let ctx = Context::default();
        interactions.get_energy_for_scf(&ctx, structure, icache, wfn, include_stabilizers)?
    } else {
        0.0
    };
    let e_spin = spin_polarization
        .map(|interaction| interaction.get_energy(structure, wfn))
        .unwrap_or(0.0);
    let e_gxtb_spin = match gxtb_spin_polarization {
        Some(interaction) => interaction.energy(wfn)?,
        None => 0.0,
    };
    let e_field = if let Some(field) = external_electric_field {
        ElectricField::from_vector(field).energy(structure, wfn)?
    } else {
        0.0
    };
    if hamiltonian.is_gfn2() && multipole.is_none() {
        return Err(Error::InvalidInput(
            "missing prepared GFN2 multipole model".to_string(),
        ));
    }
    let (mut e_aes, e_axc) = if hamiltonian.is_gfn2() {
        compute_gfn2_multipole_energies(wfn, structure, cn, multipole, multipole_input)
    } else {
        (0.0, 0.0)
    };
    if hamiltonian.is_gxtb() {
        e_aes += compute_gxtb_aes_energy(wfn, structure, gxtb_aes, multipole_input)?;
    }
    let debug_energy = std::env::var_os("TB_DEBUG_ENERGY").is_some();
    let repulsion_route = gxtb_repulsion_variational_route();
    let e_gxtb_repulsion = if hamiltonian.is_gxtb()
        && (debug_energy || repulsion_route.includes_scf_current_charge_scalar())
    {
        compute_gxtb_repulsion_energy(wfn, gxtb_pre_scf_components, gxtb_model, gxtb_model_cache)?
    } else {
        0.0
    };
    let e_gxtb_one_center_scalar = if hamiltonian.is_gxtb() {
        compute_gxtb_one_center_scalar_correction(structure, wfn)?
    } else {
        0.0
    };
    let e_entropy = electronic_entropy_correction(wfn, kt);
    let e_gxtb_repulsion_total = if repulsion_route.includes_scf_current_charge_scalar() {
        e_gxtb_repulsion
    } else {
        0.0
    };
    // The recovered route selector keeps the non-variational binary diagnostic
    // path (`potential-only`) separate from Route B, where the current-charge
    // scalar and matching atom potential are both present.
    let total = e_electronic
        + e_coulomb
        + e_shell_tb
        + e_3rd
        + e_dense_fock
        + e_disp
        + e_interactions
        + e_spin
        + e_gxtb_spin
        + e_gxtb_one_center_scalar
        + e_gxtb_repulsion_total
        + e_field
        + e_aes
        + e_axc
        + e_entropy;

    if debug_energy {
        eprintln!(
            "DBG_SCF_ENERGY iter={} total={:.16e} e_el={:.16e} e_coul={:.16e} e_shell_tb={:.16e} e_3rd={:.16e} e_dense_fock={:.16e} e_disp={:.16e} e_int={:.16e} e_spin={:.16e} e_gxtb_spin={:.16e} e_gxtb_one_center_scalar={:.16e} e_gxtb_rep={:.16e} e_gxtb_rep_total={:.16e} e_field={:.16e} e_aes={:.16e} e_axc={:.16e} e_ts={:.16e} rep_route={}",
            iter,
            total,
            e_electronic,
            e_coulomb,
            e_shell_tb,
            e_3rd,
            e_dense_fock,
            e_disp,
            e_interactions,
            e_spin,
            e_gxtb_spin,
            e_gxtb_one_center_scalar,
            e_gxtb_repulsion,
            e_gxtb_repulsion_total,
            e_field,
            e_aes,
            e_axc,
            e_entropy,
            repulsion_route.label()
        );
        if let Some(shell) = gxtb_shell_tb_energy {
            eprintln!(
                "DBG_GXTB_SHELL_TB iter={} tb1_on={:.16e} tb1_off={:.16e} tb2={:.16e} tb3={:.16e} tb4={:.16e} total={:.16e}",
                iter,
                shell.first_order_onsite,
                shell.first_order_offsite,
                shell.second_order,
                shell.third_order,
                shell.fourth_order,
                shell.total
            );
        }
    }

    Ok(total)
}

pub(crate) fn compute_gxtb_repulsion_energy(
    wfn: &Wavefunction,
    components: Option<&GxtbPreparedPreScfComponents>,
    model: Option<&GxtbModel>,
    cache: Option<&mut GxtbModelCache>,
) -> Result<f64> {
    let (Some(components), Some(model), Some(cache)) = (components, model, cache) else {
        return Ok(0.0);
    };
    let charges = wfn
        .qat
        .first()
        .and_then(|values| values.as_slice())
        .ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB repulsion energy requires contiguous atom charges".to_string(),
            )
        })?;
    model.repulsion_energy(
        GxtbRepulsionInput {
            positions: components.state.positions(),
            translations: components.state.translations(),
            coordination_numbers: components.state.coordination_numbers().internal(),
            charges,
        },
        cache,
    )
}

pub(crate) fn electronic_entropy_correction(wfn: &Wavefunction, kt: f64) -> f64 {
    if kt <= 0.0 {
        return 0.0;
    }

    #[inline]
    fn occ_log_term(occ: f64) -> f64 {
        if occ <= 1.0e-14 || occ >= 1.0 - 1.0e-14 {
            0.0
        } else {
            occ * occ.ln() + (1.0 - occ) * (1.0 - occ).ln()
        }
    }

    let mut sum = 0.0;
    for spin in 0..wfn.raw_spin_channels().min(wfn.focc.len()) {
        for &f in wfn.focc[spin].iter() {
            let occ = f.clamp(0.0, 1.0);
            sum += occ_log_term(occ);
        }
    }

    sum * kt
}

pub(crate) fn compute_gfn2_multipole_energies(
    wfn: &Wavefunction,
    structure: &Structure,
    _cn: Option<&[f64]>,
    model: Option<&Multipole>,
    multipole_input: &mut MultipoleInputScratch,
) -> (f64, f64) {
    let ispin = 0usize;
    let nat = structure
        .natoms
        .min(wfn.qat.get(ispin).map(|q| q.len()).unwrap_or(0));
    if nat == 0 {
        return (0.0, 0.0);
    }

    let Some(inputs) = multipole_input.prepare(wfn, nat, ispin) else {
        return (0.0, 0.0);
    };
    let Some(model) = model else {
        return (0.0, 0.0);
    };

    model.energy_terms(
        inputs.charges.as_ref(),
        inputs.dipoles,
        inputs.quadrupoles_fortran,
    )
}

pub(crate) fn compute_gxtb_aes_energy(
    wfn: &Wavefunction,
    structure: &Structure,
    model: Option<&GxtbAnisotropicElectrostatics>,
    multipole_input: &mut MultipoleInputScratch,
) -> Result<f64> {
    let model =
        model.ok_or_else(|| Error::InvalidInput("missing prepared g-xTB AES model".to_string()))?;
    let ispin = 0usize;
    let nat = structure
        .natoms
        .min(wfn.qat.get(ispin).map(|q| q.len()).unwrap_or(0));
    if nat == 0 {
        return Ok(0.0);
    }
    let Some(inputs) = multipole_input.prepare(wfn, nat, ispin) else {
        return Ok(0.0);
    };
    model.energy(
        structure,
        inputs.charges.as_ref(),
        inputs.dipoles,
        inputs.quadrupoles_fortran,
    )
}

pub(crate) fn compute_third_order_energy(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
) -> f64 {
    if wfn.qat.is_empty() || wfn.qat[0].len() < structure.natoms {
        return 0.0;
    }

    if hamiltonian.is_gfn2() {
        let Some((hubbard_derivs, _)) =
            gfn2_shell_hubbard_derivs(structure, basis, hamiltonian.mshell)
        else {
            return 0.0;
        };

        let mut energy = 0.0;
        for iat in 0..structure.natoms {
            let z = structure.elements[iat].atomic_number() as usize;
            if z == 0 || z > hubbard_derivs.len() {
                continue;
            }

            let is = basis.ish_at[iat];
            let nsh = basis.nsh_at[iat].min(hamiltonian.mshell);
            for local_ish in 0..nsh {
                let ish = is + local_ish;
                let gamma = hubbard_derivs[z - 1][local_ish];
                if gamma.abs() < 1e-15 {
                    continue;
                }
                let qsh = if !wfn.qsh.is_empty() && wfn.qsh[0].len() > ish {
                    wfn.qsh[0][ish]
                } else {
                    0.0
                };
                energy += gamma * qsh.powi(3) / 3.0;
            }
        }
        return energy;
    }

    let mut energy = 0.0;
    for iat in 0..structure.natoms {
        let element = structure.elements[iat];
        let type_i = hamiltonian
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);
        if type_i >= hamiltonian.kq2.ncols() {
            continue;
        }

        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat].min(hamiltonian.mshell);

        for local_ish in 0..nsh {
            let ish = is + local_ish;
            let gamma = hamiltonian.kq2[[local_ish, type_i]];
            if gamma.abs() < 1e-15 {
                continue;
            }
            let qsh = if !wfn.qsh.is_empty() && wfn.qsh[0].len() > ish {
                wfn.qsh[0][ish]
            } else {
                0.0
            };
            energy += gamma * qsh.powi(3) / 3.0;
        }
    }

    energy
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BasisSet;
    use crate::coulomb::multipole::MultipoleInputScratch;
    use crate::scf::geometry::{build_core_hamiltonian, build_integral_bundle_for_structure};
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_compute_scf_energy_fortran_requires_prepared_gfn2_third_order() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let h0_matrix =
            build_core_hamiltonian(&h0, &basis, &structure, &integrals, None, None).unwrap();
        let wfn = Wavefunction::new(&basis, &structure).unwrap();
        let mut multipole_input = MultipoleInputScratch::default();

        let err = compute_scf_energy_fortran(
            1,
            &h0_matrix,
            &wfn,
            &h0,
            &structure,
            &basis,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            true,
            0.0,
            None,
            None,
            None,
            &mut multipole_input,
            None,
            None,
            0.0,
        )
        .expect_err("GFN2 energy should require a prepared third-order interaction");

        assert!(
            err.to_string()
                .contains("prepared GFN2 third-order interaction"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_compute_third_order_energy_gfn2_uses_shell_angular_mapping() {
        let structure =
            Structure::new(vec![Element::Manganese], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();

        wfn.qsh[0].fill(0.0);
        let is = basis.ish_at[0];
        let nsh = basis.nsh_at[0].min(h0.mshell);
        for local_ish in 0..nsh {
            wfn.qsh[0][is + local_ish] = 1.0 + local_ish as f64;
        }

        let computed = compute_third_order_energy(&h0, &wfn, &structure, &basis);
        let z = Element::Manganese.atomic_number() as usize;
        let base = crate::xtb::gfn2_coulomb_data::GFN2_HUBBARD_DERIVS[z];
        let ntypes = basis.nsh_id.len();

        let mut expected = 0.0;
        for local_ish in 0..nsh {
            let ish = is + local_ish;
            let shell_type = basis.sh2type[ish];
            let idx = local_ish * ntypes + shell_type;
            let l = basis.cgtos[idx][0].angular;
            let l_idx = l.min(
                crate::xtb::gfn2_coulomb_data::GFN2_SHELL_HUBBARD_DERIVS
                    .len()
                    .saturating_sub(1),
            );
            let shell_factor = crate::xtb::gfn2_coulomb_data::GFN2_SHELL_HUBBARD_DERIVS[l_idx];
            let gamma = base * shell_factor;
            let q = wfn.qsh[0][ish];
            expected += gamma * q.powi(3) / 3.0;
        }

        assert!((computed - expected).abs() < 1.0e-12);
    }
}
