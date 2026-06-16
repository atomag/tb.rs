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
use crate::scf::geometry::gfn2_shell_hubbard_derivs;
use crate::scf::shell_coulomb::shell_coulomb_energy as legacy_shell_coulomb_energy;
use crate::spin::SpinPolarization;
use crate::wavefunction::Wavefunction;
use crate::xtb::gxtb::{
    GxtbModel, GxtbModelCache, GxtbPreparedPreScfComponents, GxtbRepulsionInput,
};
use crate::xtb::gxtb_aes::GxtbAnisotropicElectrostatics;
use crate::xtb::gxtb_shell_tb::GxtbShellTbRuntime;
use crate::xtb::gxtb_spin::GxtbSpinPolarization;
use crate::xtb::h0::CoreHamiltonian;
use mctc::io::Structure;
use ndarray::Array2;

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
        (Some(_), Some(cache)) if hamiltonian.is_gfn2() => model_shell_coulomb_energy(cache, wfn)?,
        _ => legacy_shell_coulomb_energy(structure, basis, wfn),
    };
    let e_shell_tb = match shell_tb_runtime {
        Some(runtime) => runtime.energy(basis, wfn)?.total,
        None => 0.0,
    };

    let e_3rd = if hamiltonian.is_gfn2() {
        let third_order = third_order.ok_or_else(|| {
            Error::InvalidInput("missing prepared GFN2 third-order interaction".to_string())
        })?;
        third_order.total_energy(wfn, structure)
    } else {
        compute_third_order_energy(hamiltonian, wfn, structure, basis)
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
    let e_gxtb_repulsion = if hamiltonian.is_gxtb() && debug_energy {
        compute_gxtb_repulsion_energy(wfn, gxtb_pre_scf_components, gxtb_model, gxtb_model_cache)?
    } else {
        0.0
    };
    let e_entropy = electronic_entropy_correction(wfn, kt);
    // The closed g-xTB binary calls the decompiled repulsion get_potential path
    // during SCC, but its printed electronic and total energies do not add the
    // matching get_energy scalar. Keep the scalar available in debug output and
    // isolated fixtures, while excluding it from public molecule energies.
    let total = e_electronic
        + e_coulomb
        + e_shell_tb
        + e_3rd
        + e_dense_fock
        + e_disp
        + e_interactions
        + e_spin
        + e_gxtb_spin
        + e_field
        + e_aes
        + e_axc
        + e_entropy;

    if debug_energy {
        eprintln!(
            "DBG_SCF_ENERGY iter={} total={:.16e} e_el={:.16e} e_coul={:.16e} e_shell_tb={:.16e} e_3rd={:.16e} e_dense_fock={:.16e} e_disp={:.16e} e_int={:.16e} e_spin={:.16e} e_gxtb_spin={:.16e} e_gxtb_rep={:.16e} e_field={:.16e} e_aes={:.16e} e_axc={:.16e} e_ts={:.16e}",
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
            e_gxtb_repulsion,
            e_field,
            e_aes,
            e_axc,
            e_entropy
        );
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
