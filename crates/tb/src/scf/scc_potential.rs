use crate::basis::BasisSet;
use crate::container::ContainerCache;
use crate::context::Context;
use crate::coulomb::multipole::MultipoleInputScratch;
use crate::coulomb::{
    shell_coulomb_potential_into as model_shell_coulomb_potential_into, EffectiveCoulomb,
    Multipole, ShellCoulombCache, ThirdOrderInteraction,
};
use crate::disp::r#type::DispersionType;
use crate::error::{Error, Result};
use crate::external::ElectricField;
use crate::scf::coulomb_boundary::{
    uses_legacy_shell_coulomb_for_structure, uses_legacy_third_order_fallback,
    uses_prepared_shell_coulomb_cache,
};
use crate::scf::fock::prepare_shell_potential_for_fock;
use crate::scf::model::{ScfMethodHooks, ScfMethodInput};
use crate::scf::potential::{materialize_ao_overlap_potential, Potential, ScfPotentialScratch};
use crate::scf::runtime::{prepare_disp_vat_buffer, ScfScratch};
use crate::spin::SpinPolarization;
use crate::wavefunction::Wavefunction;
use crate::xtb::gfn2::adapters::prepare_gfn2_scf_runtime;
use crate::xtb::gfn2::shell_coulomb::shell_coulomb_potential as legacy_shell_coulomb_potential;
#[cfg(test)]
use crate::xtb::gxtb::charge::Expansion;
#[cfg(test)]
use crate::xtb::gxtb::multipole::Electrostatics;
#[cfg(test)]
use crate::xtb::gxtb::scf::RuntimeCache;
#[cfg(test)]
use crate::xtb::gxtb::spin::Polarization as GxtbPolarization;
#[cfg(test)]
use crate::xtb::gxtb::{Model, PreparedSystem};
use crate::xtb::h0::CoreHamiltonian;
use mctc::io::Structure;

pub fn build_scc_potential(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
    cn: Option<&[f64]>,
) -> Potential {
    let mut multipole_input = MultipoleInputScratch::default();
    build_scc_potential_with_scratch(hamiltonian, wfn, structure, basis, cn, &mut multipole_input)
}

pub fn build_scc_potential_with_scratch(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
    cn: Option<&[f64]>,
    multipole_input: &mut MultipoleInputScratch,
) -> Potential {
    let mut potential = ScfPotentialScratch::new(structure, basis, wfn.nspin.max(1));
    let prepared_gfn2 = if hamiltonian.is_gfn2() {
        Some(
            prepare_gfn2_scf_runtime(structure, basis, hamiltonian, cn)
                .expect("GFN2 SCC potential preparation should not fail"),
        )
    } else {
        None
    };
    let (third_order, multipole) = match prepared_gfn2.as_ref() {
        Some(prepared) => (Some(&prepared.third_order), Some(&prepared.multipole)),
        None => (None, None),
    };
    build_common_scc_potential_with_coulomb(
        hamiltonian,
        wfn,
        structure,
        basis,
        None,
        None,
        None,
        cn,
        third_order,
        multipole,
        &mut potential,
        multipole_input,
    )
    .expect("legacy shell Coulomb path should not fail");
    if hamiltonian.is_gxtb() {
        let cn = cn.expect("g-xTB SCC potential needs internal coordination numbers");
        let mut hooks = crate::xtb::gxtb::scf::hooks::standalone_gxtb_hooks(structure, basis, cn)
            .expect("g-xTB SCC method preparation should not fail");
        let mut atom_buffer = ndarray::Array1::zeros(structure.natoms);
        hooks
            .add_potential(
                ScfMethodInput {
                    structure,
                    basis,
                    wavefunction: wfn,
                },
                &mut potential,
                multipole_input,
                &mut atom_buffer,
            )
            .expect("g-xTB SCC method potential assembly should not fail");
    }
    prepare_shell_potential_for_fock(&mut potential, basis, structure);
    materialize_ao_overlap_potential(&potential, structure, basis)
}

pub(crate) fn build_common_scc_potential_with_coulomb(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    spin_polarization: Option<&SpinPolarization>,
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    multipole: Option<&Multipole>,
    potential: &mut ScfPotentialScratch,
    multipole_input: &mut MultipoleInputScratch,
) -> Result<()> {
    potential.reset();

    match (coulomb, shell_cache) {
        (Some(_), Some(cache)) if uses_prepared_shell_coulomb_cache(hamiltonian) => {
            model_shell_coulomb_potential_into(cache, wfn, potential.vsh.column_mut(0))?;
        }
        _ if uses_legacy_shell_coulomb_for_structure(hamiltonian, structure) => {
            let vsh = legacy_shell_coulomb_potential(structure, basis, wfn);
            let ncopy = basis.nsh.min(vsh.len());
            for ish in 0..ncopy {
                potential.vsh[[ish, 0]] += vsh[ish];
            }
        }
        _ => {}
    }

    if hamiltonian.is_gfn2() {
        let third_order = third_order.ok_or_else(|| {
            Error::InvalidInput("missing prepared GFN2 third-order interaction".to_string())
        })?;
        third_order.potential(wfn, structure, potential);
    } else if uses_legacy_third_order_fallback(hamiltonian) {
        let max_z = structure
            .elements
            .iter()
            .map(|e| e.atomic_number() as usize)
            .max()
            .unwrap_or(0);
        if max_z > 0 {
            let mut hubbard_derivs = vec![vec![0.0_f64; hamiltonian.mshell]; max_z];
            let mut nshell_by_z = vec![0usize; max_z];

            for (iat, element) in structure.elements.iter().enumerate() {
                let z = element.atomic_number() as usize;
                if z == 0 || z > max_z {
                    continue;
                }
                let type_i = hamiltonian
                    .element_map
                    .iter()
                    .position(|&e| e == *element)
                    .unwrap_or(0);
                if type_i >= hamiltonian.kq2.ncols() {
                    continue;
                }

                let nsh_local = basis
                    .nsh_at
                    .get(iat)
                    .copied()
                    .unwrap_or(0)
                    .min(hamiltonian.mshell);
                if nsh_local > 0 {
                    nshell_by_z[z - 1] = nshell_by_z[z - 1].max(nsh_local);
                }
                for ish in 0..hamiltonian.mshell {
                    hubbard_derivs[z - 1][ish] = hamiltonian.kq2[[ish, type_i]];
                }
            }

            let nshell_opt = if nshell_by_z.iter().any(|&n| n > 0) {
                Some(nshell_by_z.as_slice())
            } else {
                None
            };
            let third_order = crate::coulomb::thirdorder::ThirdOrderInteraction::new(
                structure,
                hubbard_derivs,
                nshell_opt,
            );
            third_order.potential(wfn, structure, potential);
        }
    }

    if hamiltonian.is_gfn2() {
        let multipole = multipole.ok_or_else(|| {
            Error::InvalidInput("missing prepared GFN2 multipole model".to_string())
        })?;
        add_gfn2_multipole_potential_terms(
            wfn,
            structure,
            cn,
            multipole,
            potential,
            multipole_input,
        )?;
    }
    if let Some(interaction) = spin_polarization {
        interaction.add_potential(structure, wfn, potential);
    }

    Ok(())
}

#[cfg(test)]
pub fn build_scc_potential_with_coulomb(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    spin_polarization: Option<&SpinPolarization>,
    gxtb_spin_polarization: Option<&GxtbPolarization>,
    gxtb_aes: Option<&Electrostatics>,
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    multipole: Option<&Multipole>,
    potential: &mut ScfPotentialScratch,
    multipole_input: &mut MultipoleInputScratch,
) -> Result<()> {
    build_common_scc_potential_with_coulomb(
        hamiltonian,
        wfn,
        structure,
        basis,
        coulomb,
        shell_cache,
        spin_polarization,
        cn,
        third_order,
        multipole,
        potential,
        multipole_input,
    )?;
    if let Some(interaction) = gxtb_spin_polarization {
        interaction.add_potential_into(wfn, potential)?;
    }
    if let Some(interaction) = gxtb_aes {
        add_gxtb_aes_potential_terms(wfn, structure, interaction, potential, multipole_input)?;
    }
    Ok(())
}

pub(crate) fn add_gfn2_multipole_potential_terms(
    wfn: &Wavefunction,
    structure: &Structure,
    _cn: Option<&[f64]>,
    model: &Multipole,
    potential: &mut ScfPotentialScratch,
    multipole_input: &mut MultipoleInputScratch,
) -> Result<()> {
    let ispin = 0usize;
    let nat = structure.natoms;
    if nat == 0 {
        return Ok(());
    }
    if potential.vat.nrows() != nat {
        return Err(Error::InvalidInput(format!(
            "GFN2 multipole potential needs {nat} atom rows, got {}",
            potential.vat.nrows()
        )));
    }
    let inputs = multipole_input.prepare(wfn, nat, ispin)?;

    model.accumulate_potential_into(
        inputs.charges.as_ref(),
        inputs.dipoles,
        inputs.quadrupoles_fortran,
        potential,
        ispin,
    );
    Ok(())
}

#[cfg(test)]
pub(crate) fn add_gxtb_aes_potential_terms(
    wfn: &Wavefunction,
    structure: &Structure,
    model: &Electrostatics,
    potential: &mut ScfPotentialScratch,
    multipole_input: &mut MultipoleInputScratch,
) -> Result<()> {
    let ispin = 0usize;
    let nat = structure.natoms;
    if nat == 0 {
        return Ok(());
    }
    if potential.vat.nrows() != nat {
        return Err(Error::InvalidInput(format!(
            "g-xTB AES potential needs {nat} atom rows, got {}",
            potential.vat.nrows()
        )));
    }
    let inputs = multipole_input.prepare(wfn, nat, ispin)?;
    model.accumulate_potential_into(
        structure,
        inputs.charges.as_ref(),
        inputs.dipoles,
        inputs.quadrupoles_fortran,
        potential,
        ispin,
    )
}

pub(crate) fn update_scc_potential_for_fock_with_method_hooks(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    spin_polarization: Option<&SpinPolarization>,
    method_hooks: &mut dyn ScfMethodHooks,
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    multipole: Option<&Multipole>,
    interactions: Option<&crate::container::InteractionList>,
    include_stabilizers: bool,
    dispersion: Option<&dyn DispersionType>,
    external_electric_field: Option<[f64; 3]>,
    dcache: Option<&mut ContainerCache>,
    icache: Option<&mut ContainerCache>,
    scratch: &mut ScfScratch,
) -> Result<()> {
    let collect_timing = diagnostic_env_var_os!("TB_DEBUG_SCC_POTENTIAL_TIMING").is_some();
    let total_started = collect_timing.then(crate::time::Instant::now);
    let stage_started = collect_timing.then(crate::time::Instant::now);
    scratch.ensure_scc_potential(structure, basis, wfn.nspin.max(1));
    let multipole = scratch.multipole.as_ref().or(multipole);
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCC_POTENTIAL_BUCKET name=ensure_scratch total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    let stage_started = collect_timing.then(crate::time::Instant::now);
    {
        let scc_potential = &mut scratch.scc_potential;
        let multipole_input = &mut scratch.multipole_input;
        build_common_scc_potential_with_coulomb(
            hamiltonian,
            wfn,
            structure,
            basis,
            coulomb,
            shell_cache,
            spin_polarization,
            cn,
            third_order,
            multipole,
            scc_potential,
            multipole_input,
        )?;
    }
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCC_POTENTIAL_BUCKET name=base_and_aes total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    let scc_potential = &mut scratch.scc_potential;
    let disp_vat = &mut scratch.disp_vat;
    let stage_started = collect_timing.then(crate::time::Instant::now);
    method_hooks.add_potential(
        ScfMethodInput {
            structure,
            basis,
            wavefunction: wfn,
        },
        scc_potential,
        &mut scratch.multipole_input,
        disp_vat,
    )?;
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCC_POTENTIAL_BUCKET name=method_hooks total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    let stage_started = collect_timing.then(crate::time::Instant::now);
    if let (Some(dispersion), Some(dcache)) = (dispersion, dcache) {
        let ctx = Context::default();
        prepare_disp_vat_buffer(disp_vat, structure.natoms);
        dispersion.get_potential_into(&ctx, structure, dcache, wfn, disp_vat)?;
        for (iat, v) in disp_vat.iter().copied().enumerate().take(structure.natoms) {
            scc_potential.vat[[iat, 0]] += v;
        }
    }
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCC_POTENTIAL_BUCKET name=dispersion total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    let stage_started = collect_timing.then(crate::time::Instant::now);
    if let (Some(interactions), Some(icache)) = (interactions, icache) {
        let ctx = Context::default();
        interactions.get_potential_for_scf(
            &ctx,
            structure,
            icache,
            wfn,
            scc_potential,
            include_stabilizers,
        )?;
    }
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCC_POTENTIAL_BUCKET name=interactions total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    let stage_started = collect_timing.then(crate::time::Instant::now);
    if let Some(field) = external_electric_field {
        ElectricField::from_vector(field).apply_potential(structure, scc_potential)?;
    }
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCC_POTENTIAL_BUCKET name=field total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    let stage_started = collect_timing.then(crate::time::Instant::now);
    prepare_shell_potential_for_fock(scc_potential, basis, structure);
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCC_POTENTIAL_BUCKET name=prepare_shell total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    if let Some(started) = total_started {
        eprintln!(
            "DBG_SCC_POTENTIAL_TIMING total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn update_scc_potential_for_fock(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    spin_polarization: Option<&SpinPolarization>,
    gxtb_spin_polarization: Option<&GxtbPolarization>,
    gxtb_aes: Option<&Electrostatics>,
    gxtb_pre_scf_components: Option<&PreparedSystem>,
    gxtb_model: Option<&Model>,
    gxtb_model_cache: Option<&mut RuntimeCache>,
    shell_tb_runtime: Option<&mut Expansion>,
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    multipole: Option<&Multipole>,
    interactions: Option<&crate::container::InteractionList>,
    include_stabilizers: bool,
    dispersion: Option<&dyn DispersionType>,
    external_electric_field: Option<[f64; 3]>,
    dcache: Option<&mut ContainerCache>,
    icache: Option<&mut ContainerCache>,
    scratch: &mut ScfScratch,
) -> Result<()> {
    let collect_timing = diagnostic_env_var_os!("TB_DEBUG_SCC_POTENTIAL_TIMING").is_some();
    let total_started = collect_timing.then(crate::time::Instant::now);
    let stage_started = collect_timing.then(crate::time::Instant::now);
    scratch.ensure_scc_potential(structure, basis, wfn.nspin.max(1));
    let multipole = scratch.multipole.as_ref().or(multipole);
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCC_POTENTIAL_BUCKET name=ensure_scratch total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    let stage_started = collect_timing.then(crate::time::Instant::now);
    {
        let scc_potential = &mut scratch.scc_potential;
        let multipole_input = &mut scratch.multipole_input;
        build_scc_potential_with_coulomb(
            hamiltonian,
            wfn,
            structure,
            basis,
            coulomb,
            shell_cache,
            spin_polarization,
            gxtb_spin_polarization,
            gxtb_aes,
            cn,
            third_order,
            multipole,
            scc_potential,
            multipole_input,
        )?;
    }
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCC_POTENTIAL_BUCKET name=base_and_aes total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    let scc_potential = &mut scratch.scc_potential;
    let disp_vat = &mut scratch.disp_vat;
    let stage_started = collect_timing.then(crate::time::Instant::now);
    if let Some(runtime) = shell_tb_runtime {
        runtime.add_potential_into(structure, basis, wfn, scc_potential)?;
    }
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCC_POTENTIAL_BUCKET name=shell_tb total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    let stage_started = collect_timing.then(crate::time::Instant::now);
    add_gxtb_repulsion_potential_terms(
        hamiltonian,
        wfn,
        structure,
        gxtb_pre_scf_components,
        gxtb_model,
        gxtb_model_cache,
        scc_potential,
        disp_vat,
    )?;
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCC_POTENTIAL_BUCKET name=gxtb_repulsion total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    let stage_started = collect_timing.then(crate::time::Instant::now);
    if let (Some(dispersion), Some(dcache)) = (dispersion, dcache) {
        let ctx = Context::default();
        prepare_disp_vat_buffer(disp_vat, structure.natoms);
        dispersion.get_potential_into(&ctx, structure, dcache, wfn, disp_vat)?;
        for (iat, v) in disp_vat.iter().copied().enumerate().take(structure.natoms) {
            scc_potential.vat[[iat, 0]] += v;
        }
    }
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCC_POTENTIAL_BUCKET name=dispersion total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    let stage_started = collect_timing.then(crate::time::Instant::now);
    if let (Some(interactions), Some(icache)) = (interactions, icache) {
        let ctx = Context::default();
        interactions.get_potential_for_scf(
            &ctx,
            structure,
            icache,
            wfn,
            scc_potential,
            include_stabilizers,
        )?;
    }
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCC_POTENTIAL_BUCKET name=interactions total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    let stage_started = collect_timing.then(crate::time::Instant::now);
    if let Some(field) = external_electric_field {
        ElectricField::from_vector(field).apply_potential(structure, scc_potential)?;
    }
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCC_POTENTIAL_BUCKET name=field total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    let stage_started = collect_timing.then(crate::time::Instant::now);
    prepare_shell_potential_for_fock(scc_potential, basis, structure);
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCC_POTENTIAL_BUCKET name=prepare_shell total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    if let Some(started) = total_started {
        eprintln!(
            "DBG_SCC_POTENTIAL_TIMING total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn add_gxtb_repulsion_potential_terms(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    structure: &Structure,
    components: Option<&PreparedSystem>,
    model: Option<&Model>,
    cache: Option<&mut RuntimeCache>,
    potential: &mut ScfPotentialScratch,
    atom_buffer: &mut ndarray::Array1<f64>,
) -> Result<()> {
    if !hamiltonian.is_gxtb() {
        return Ok(());
    }
    let (Some(components), Some(model), Some(cache)) = (components, model, cache) else {
        return Ok(());
    };
    let charges = wfn
        .qat
        .first()
        .and_then(|values| values.as_slice())
        .ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB repulsion potential requires contiguous atom charges".to_string(),
            )
        })?;

    prepare_disp_vat_buffer(atom_buffer, structure.natoms);
    let buffer = atom_buffer.as_slice_mut().ok_or_else(|| {
        Error::InvalidInput(
            "g-xTB repulsion potential scratch buffer is not contiguous".to_string(),
        )
    })?;
    model.repulsion_charge_potential_from_pre_scf_state_with_charges(
        &components.state,
        charges,
        cache,
        buffer,
    )?;
    for (iat, value) in buffer.iter().copied().enumerate().take(structure.natoms) {
        potential.vat[[iat, 0]] += value;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BasisSet;
    use crate::container::{ContainerCache, InteractionList, InteractionType};
    use crate::scf::fock::apply_prepared_density_dependent_potential_from_scratch_integrals;
    use crate::scf::geometry::{build_core_hamiltonian, build_integral_bundle_for_structure};
    use crate::scf::info::PotentialInfo;
    use crate::scf::runtime::ScfScratch;
    use crate::wavefunction::Wavefunction;
    use crate::xtb::gfn2::adapters::prepare_gfn2_scf_runtime;
    use crate::xtb::gxtb::environment::ChargeEquilibrationInput;
    use crate::xtb::gxtb::spin::Polarization as GxtbPolarization;
    use crate::xtb::gxtb::Model;
    use crate::xtb::h0::CoreHamiltonian;
    use mctc::env::Real;
    use mctc::io::Element;
    use mctc::io::Structure;
    use nalgebra::Point3;
    use ndarray::{array, Array1};
    use serde::Deserialize;
    use std::fs;
    use std::path::PathBuf;

    #[derive(Debug, Deserialize)]
    struct GxtbShellTbFirstOrderPotentialFixture {
        atomic_charges: Vec<Real>,
        shell_charges: Vec<Real>,
        atom_potential_delta: Vec<Real>,
        shell_potential_delta: Vec<Real>,
    }

    #[derive(Debug, Deserialize)]
    struct GxtbShellTbChargeTypePotentialFixture {
        atomic_charges: Vec<Real>,
        shell_charges: Vec<Real>,
        shell_potential_delta: Vec<Real>,
    }

    struct MockAtomPotentialSolvation {
        vat: Array1<Real>,
    }

    impl MockAtomPotentialSolvation {
        fn new(vat: Vec<Real>) -> Self {
            Self {
                vat: Array1::from_vec(vat),
            }
        }
    }

    impl InteractionType for MockAtomPotentialSolvation {
        fn label(&self) -> &'static str {
            "mock atom potential interaction"
        }

        fn variable_info(&self) -> PotentialInfo {
            PotentialInfo::atom_resolved()
        }

        fn get_potential(
            &self,
            _ctx: &Context,
            structure: &Structure,
            _cache: &mut ContainerCache,
            _wavefunction: &Wavefunction,
            potential: &mut ScfPotentialScratch,
        ) -> Result<()> {
            if self.vat.len() != structure.natoms {
                return Err(Error::InvalidInput(
                    "mock interaction vat dimension mismatch".to_string(),
                ));
            }
            for (iat, value) in self.vat.iter().copied().enumerate().take(structure.natoms) {
                potential.vat[[iat, 0]] += value;
            }
            Ok(())
        }
    }

    fn gxtb_fixture_root(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/gxtb")
            .join(name)
    }

    fn load_gxtb_json<T: serde::de::DeserializeOwned>(path: PathBuf) -> T {
        let payload = fs::read_to_string(path).unwrap();
        serde_json::from_str(&payload).unwrap()
    }

    fn assert_slice_close(actual: &[Real], expected: &[Real], tolerance: Real, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label} length");
        let mut max_diff = 0.0;
        let mut max_pos = 0;
        for (idx, (&actual, &expected)) in actual.iter().zip(expected.iter()).enumerate() {
            let diff = (actual - expected).abs();
            if diff > max_diff {
                max_diff = diff;
                max_pos = idx;
            }
        }
        assert!(
            max_diff <= tolerance,
            "{label}: max diff {max_diff:.16e} at {max_pos}, actual={:.16e}, expected={:.16e}, tolerance={tolerance:.1e}",
            actual[max_pos],
            expected[max_pos]
        );
    }

    fn assert_close(label: &str, actual: Real, expected: Real, tolerance: Real) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{label}: actual={actual:.16e}, expected={expected:.16e}, tolerance={tolerance:.1e}"
        );
    }

    fn gxtb_water_prescf_h0_basis() -> (
        Structure,
        Model,
        crate::xtb::gxtb::environment::AtomicEnvironment,
        BasisSet,
    ) {
        gxtb_water_prescf_h0_basis_with_charge(0.0)
    }

    fn gxtb_water_prescf_h0_basis_with_charge(
        total_charge: Real,
    ) -> (
        Structure,
        Model,
        crate::xtb::gxtb::environment::AtomicEnvironment,
        BasisSet,
    ) {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let model = Model::from_gxtb_tables(&structure).expect("build g-xTB model");
        let positions = model
            .positions_from_structure(&structure)
            .expect("lower g-xTB positions");
        let translations = array![[0.0, 0.0, 0.0]];
        let mut cache = model.new_cache();
        model
            .solve_eeqbc2025(
                ChargeEquilibrationInput {
                    positions: positions.view(),
                    translations: translations.view(),
                    external_potential: None,
                    total_charge,
                },
                &mut cache,
            )
            .expect("solve closed g-xTB EEQBC");
        let d4s_rev_coordination_numbers = vec![0.0; structure.natoms];
        let state = model
            .pre_scf_state_from_solved_eeqbc_with_source_qvszp_and_internal_cn(
                &structure,
                translations.view(),
                &d4s_rev_coordination_numbers,
                &cache,
            )
            .expect("build production pre-SCF state");
        let basis = model
            .h0_qvszp_basis_set_from_pre_scf_state_with_gxtb_defaults(&structure, &state)
            .expect("lower generated H0 q-vSZP basis");

        (structure, model, state, basis)
    }

    #[test]
    fn test_build_scc_potential_couples_effective_and_thirdorder_terms() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();

        wfn.qat[0][0] = 0.3;
        wfn.qat[0][1] = -0.3;
        wfn.qsh[0][0] = 0.3;
        wfn.qsh[0][1] = -0.3;
        wfn.dpat[0][(0, 1)] = 0.2;

        let pot = build_scc_potential(&h0, &wfn, &structure, &basis, None);
        let charge_only = crate::coulomb::charge::ChargeCoulomb::from_gfn2()
            .potential(&[0.3, -0.3], &structure.positions);

        assert!((pot.vat[[0, 0]] - charge_only[0]).abs() > 1e-6);
        assert!(pot.vsh[[basis.ish_at[0], 0]].abs() > 0.0);
    }

    #[test]
    fn test_build_scc_potential_adds_gxtb_shell_tb_binary_fixture_delta() {
        let root = gxtb_fixture_root("water");
        let first_order: GxtbShellTbFirstOrderPotentialFixture =
            load_gxtb_json(root.join("shell_tb_firstorder_potential.json"));
        let charge_type: GxtbShellTbChargeTypePotentialFixture =
            load_gxtb_json(root.join("shell_tb_charge_type_potential.json"));
        let (structure, model, state, basis) = gxtb_water_prescf_h0_basis();
        assert_eq!(first_order.atomic_charges, charge_type.atomic_charges);
        assert_eq!(first_order.shell_charges, charge_type.shell_charges);
        assert_eq!(structure.natoms, first_order.atom_potential_delta.len());
        assert_eq!(basis.nsh, first_order.shell_potential_delta.len());
        assert_eq!(basis.nsh, charge_type.shell_potential_delta.len());

        let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).expect("build g-xTB H0");
        let mut wfn = Wavefunction::new(&basis, &structure).expect("build wavefunction");
        wfn.qat[0] = Array1::from(first_order.atomic_charges.clone());
        wfn.qsh[0] = Array1::from(first_order.shell_charges.clone());

        let actual = build_scc_potential(
            &h0,
            &wfn,
            &structure,
            &basis,
            Some(state.coordination_numbers().internal()),
        );

        let mut expected_scratch = ScfPotentialScratch::new(&structure, &basis, 1);
        let mut multipole_input = MultipoleInputScratch::default();
        let gxtb_aes = Electrostatics::from_gxtb_tables(&structure).expect("build g-xTB AES");
        build_scc_potential_with_coulomb(
            &h0,
            &wfn,
            &structure,
            &basis,
            None,
            None,
            None,
            None,
            Some(&gxtb_aes),
            Some(state.coordination_numbers().internal()),
            None,
            None,
            &mut expected_scratch,
            &mut multipole_input,
        )
        .expect("build baseline g-xTB SCC potential");
        let mut runtime = model
            .shell_tb_runtime_from_pre_scf_state(&structure, &basis, &state)
            .expect("build recovered g-xTB shell-TB runtime");
        runtime
            .add_potential_into(&structure, &basis, &wfn, &mut expected_scratch)
            .expect("accumulate recovered g-xTB shell-TB source");
        prepare_shell_potential_for_fock(&mut expected_scratch, &basis, &structure);
        let expected = materialize_ao_overlap_potential(&expected_scratch, &structure, &basis);

        assert_slice_close(
            actual.vat.column(0).as_slice().unwrap(),
            expected.vat.column(0).as_slice().unwrap(),
            3.0e-12,
            "g-xTB public SCC atom potential with binary shell-TB delta",
        );
        assert_slice_close(
            actual.vsh.column(0).as_slice().unwrap(),
            expected.vsh.column(0).as_slice().unwrap(),
            3.0e-12,
            "g-xTB public SCC shell potential with binary shell-TB delta",
        );
        assert_slice_close(
            actual.vao.column(0).as_slice().unwrap(),
            expected.vao.column(0).as_slice().unwrap(),
            3.0e-12,
            "g-xTB public SCC AO potential with binary shell-TB delta",
        );
    }

    #[test]
    fn test_build_scc_potential_adds_gxtb_spin_polarization_magnetization_channel() {
        let (structure, _model, state, basis) = gxtb_water_prescf_h0_basis_with_charge(1.0);
        let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).expect("build g-xTB H0");
        let mut wfn = Wavefunction::new(&basis, &structure).expect("build wavefunction");
        wfn.initialize_occupation(structure.nelectrons(), 2);
        wfn.qsh[1] = Array1::from(vec![0.025435, 1.159212, -0.092323, -0.092323]);

        let actual = build_scc_potential(
            &h0,
            &wfn,
            &structure,
            &basis,
            Some(state.coordination_numbers().internal()),
        );
        let expected_spin =
            GxtbPolarization::from_gxtb_tables(&structure, &basis).expect("build g-xTB spin");
        let expected_vsh = expected_spin
            .potential_from_shell_magnetizations(wfn.qsh[1].as_slice().unwrap())
            .expect("evaluate g-xTB spin potential");
        let actual_vsh = actual.vsh.column(1).iter().copied().collect::<Vec<_>>();

        assert_slice_close(
            &actual_vsh,
            &expected_vsh,
            1.0e-14,
            "g-xTB SCC magnetization-channel shell potential",
        );
        for ish in 0..basis.nsh {
            let iao = basis.iao_sh[ish];
            for iao_local in 0..basis.nao_sh[ish] {
                assert_close(
                    "g-xTB SCC magnetization-channel AO potential",
                    actual.vao[[iao + iao_local, 1]],
                    expected_vsh[ish],
                    1.0e-14,
                );
            }
        }
    }

    #[test]
    fn test_build_fock_from_h0_injects_solvation_atom_potential() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.8, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        h0.kcn.fill(0.0);
        h0.kcn_en.fill(0.0);
        h0.kq1.fill(0.0);
        h0.kq2.fill(0.0);

        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let h0_matrix =
            build_core_hamiltonian(&h0, &basis, &structure, &integrals, None, None).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.qat[0].fill(0.0);
        wfn.qsh[0].fill(0.0);
        wfn.dpat[0].fill(0.0);
        wfn.qpat[0].fill(0.0);

        let mut interactions = InteractionList::new();
        interactions.push(Box::new(MockAtomPotentialSolvation::new(vec![0.25, -0.10])));
        let mut interaction_cache = ContainerCache::new();
        let prepared_runtime = prepare_gfn2_scf_runtime(&structure, &basis, &h0, None).unwrap();
        let mut scratch = ScfScratch::new(&structure, &basis, basis.nao(), wfn.nspin);
        update_scc_potential_for_fock(
            &h0,
            &wfn,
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
            Some(&prepared_runtime.third_order),
            Some(&prepared_runtime.multipole),
            Some(&interactions),
            true,
            None,
            None,
            None,
            Some(&mut interaction_cache),
            &mut scratch,
        )
        .unwrap();
        let potential = &scratch.scc_potential;
        let mut fock = h0_matrix.clone();
        apply_prepared_density_dependent_potential_from_scratch_integrals(
            &mut fock,
            &integrals.overlap,
            potential,
            &basis,
            0,
            1.0,
            &integrals,
        );

        assert!((potential.vat[[0, 0]] - 0.25).abs() < 1.0e-12);
        assert!((potential.vat[[1, 0]] + 0.10).abs() < 1.0e-12);

        let ao0 = basis
            .ao2at
            .iter()
            .position(|&at| at == 0)
            .expect("atom 0 AO not found");
        let ao1 = basis
            .ao2at
            .iter()
            .position(|&at| at == 1)
            .expect("atom 1 AO not found");

        let delta00 = fock[[ao0, ao0]] - h0_matrix[[ao0, ao0]];
        let delta11 = fock[[ao1, ao1]] - h0_matrix[[ao1, ao1]];
        assert!(delta00 < -1.0e-8);
        assert!(delta11 > 1.0e-8);
    }

    #[test]
    fn test_build_scc_potential_with_coulomb_requires_prepared_gfn2_models() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let wfn = Wavefunction::new(&basis, &structure).unwrap();
        let mut potential = ScfPotentialScratch::new(&structure, &basis, wfn.nspin.max(1));
        let mut multipole_input = MultipoleInputScratch::default();

        let err = build_scc_potential_with_coulomb(
            &h0,
            &wfn,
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
            &mut potential,
            &mut multipole_input,
        )
        .expect_err("GFN2 SCC potential should require prepared models");

        assert!(
            err.to_string()
                .contains("prepared GFN2 third-order interaction"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_multipole_input_scratch_uses_fortran_quadrupole_order() {
        let structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.qat[0][0] = 1.25;
        wfn.dpat[0][[0, 0]] = 2.0;
        wfn.dpat[0][[1, 0]] = 3.0;
        wfn.dpat[0][[2, 0]] = 4.0;
        wfn.qpat[0][[0, 0]] = 10.0;
        wfn.qpat[0][[1, 0]] = 11.0;
        wfn.qpat[0][[2, 0]] = 12.0;
        wfn.qpat[0][[3, 0]] = 13.0;
        wfn.qpat[0][[4, 0]] = 14.0;
        wfn.qpat[0][[5, 0]] = 15.0;

        let mut scratch = MultipoleInputScratch::default();
        let inputs = scratch
            .prepare(&wfn, structure.natoms, 0)
            .expect("valid multipole");

        assert_eq!(inputs.charges.as_ref(), &[1.25]);
        assert_eq!(inputs.dipoles[[0, 0]], 2.0);
        assert_eq!(inputs.dipoles[[1, 0]], 3.0);
        assert_eq!(inputs.dipoles[[2, 0]], 4.0);
        assert_eq!(inputs.quadrupoles_fortran[[0, 0]], 10.0);
        assert_eq!(inputs.quadrupoles_fortran[[1, 0]], 11.0);
        assert_eq!(inputs.quadrupoles_fortran[[2, 0]], 12.0);
        assert_eq!(inputs.quadrupoles_fortran[[3, 0]], 13.0);
        assert_eq!(inputs.quadrupoles_fortran[[4, 0]], 14.0);
        assert_eq!(inputs.quadrupoles_fortran[[5, 0]], 15.0);
    }
}
