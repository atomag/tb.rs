use std::sync::Arc;

use mctc::env::Real;
use mctc::io::PeriodicBoundary;
use ndarray::Array2;

use super::super::charge::Expansion;
use super::super::multipole::electrostatics::MomentPotential;
use super::super::multipole::Electrostatics;
use super::super::spin::Polarization;
use super::super::{Model, PreparedSystem};
use super::RuntimeCache;
use crate::error::{Error, Result};
use crate::scf::model::{ScfMethodEnergy, ScfMethodHooks, ScfMethodInput, ScfMethodResponseInput};
use crate::scf::runtime::prepare_disp_vat_buffer;

#[path = "density_response.rs"]
mod density_response;

/// Borrowed g-xTB method state used by the production CPU SCF loop.
pub(crate) struct GxtbScfHooks<'a> {
    aes: &'a Electrostatics,
    shell_charge: &'a mut Expansion,
    spin: &'a Polarization,
    pre_scf: Option<&'a PreparedSystem>,
    model: &'a Model,
    model_cache: &'a mut RuntimeCache,
    include_repulsion: bool,
    /// AES potential formed by the last energy, reused by the next Fock.
    aes_potential: Option<MomentPotential>,
}

impl<'a> GxtbScfHooks<'a> {
    pub(crate) fn new(
        aes: &'a Electrostatics,
        shell_charge: &'a mut Expansion,
        spin: &'a Polarization,
        pre_scf: Option<&'a PreparedSystem>,
        model: &'a Model,
        model_cache: &'a mut RuntimeCache,
    ) -> Self {
        Self {
            aes,
            shell_charge,
            spin,
            pre_scf,
            model,
            model_cache,
            include_repulsion: true,
            aes_potential: None,
        }
    }

    pub(crate) fn without_repulsion(mut self) -> Self {
        self.include_repulsion = false;
        self
    }
}

struct StandaloneGxtbScfHooks {
    aes: Electrostatics,
    shell_charge: Expansion,
    spin: Polarization,
    aes_potential: Option<MomentPotential>,
}

pub(crate) fn standalone_gxtb_hooks(
    structure: &mctc::io::Structure,
    basis: &crate::basis::BasisSet,
    coordination_numbers: &[Real],
) -> Result<Box<dyn ScfMethodHooks>> {
    Ok(Box::new(StandaloneGxtbScfHooks {
        aes: Electrostatics::from_gxtb_tables_with_coordination_numbers(
            structure,
            coordination_numbers,
        )?,
        shell_charge: Expansion::from_gxtb_tables(structure, basis, coordination_numbers)?,
        spin: Polarization::from_gxtb_tables(structure, basis)?,
        aes_potential: None,
    }))
}

struct OwnedGxtbScfHooks {
    aes: Electrostatics,
    shell_charge: Expansion,
    spin: Polarization,
    pre_scf: Option<Arc<PreparedSystem>>,
    model: Model,
    model_cache: RuntimeCache,
    include_repulsion: bool,
    aes_potential: Option<MomentPotential>,
}

#[inline]
fn initial_charge_seed(pre_scf: Option<&PreparedSystem>) -> Option<&[Real]> {
    pre_scf.map(|prepared| prepared.state.eeqbc_charges())
}

fn add_gxtb_repulsion_potential(
    pre_scf: Option<&PreparedSystem>,
    model: &Model,
    model_cache: &mut RuntimeCache,
    include_repulsion: bool,
    input: ScfMethodInput<'_>,
    potential: &mut crate::scf::potential::ScfPotentialScratch,
    atom_buffer: &mut ndarray::Array1<Real>,
) -> Result<()> {
    if include_repulsion {
        if let Some(prepared) = pre_scf {
            let charges = input
                .wavefunction
                .qat
                .first()
                .and_then(|values| values.as_slice())
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "g-xTB repulsion potential requires contiguous atom charges".to_string(),
                    )
                })?;
            prepare_disp_vat_buffer(atom_buffer, input.structure.natoms);
            let buffer = atom_buffer.as_slice_mut().ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB repulsion potential scratch buffer is not contiguous".to_string(),
                )
            })?;
            model.repulsion_charge_potential_from_pre_scf_state_with_charges(
                &prepared.state,
                charges,
                model_cache,
                buffer,
            )?;
            for (iat, value) in buffer
                .iter()
                .copied()
                .enumerate()
                .take(input.structure.natoms)
            {
                potential.vat[[iat, 0]] += value;
            }
        }
    }
    Ok(())
}

fn add_gxtb_potential(
    aes: &Electrostatics,
    aes_potential: &mut Option<MomentPotential>,
    shell_charge: &mut Expansion,
    spin: &Polarization,
    pre_scf: Option<&PreparedSystem>,
    model: &Model,
    model_cache: &mut RuntimeCache,
    include_repulsion: bool,
    input: ScfMethodInput<'_>,
    potential: &mut crate::scf::potential::ScfPotentialScratch,
    multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
    atom_buffer: &mut ndarray::Array1<Real>,
) -> Result<()> {
    // Preserve the released runtime ordering: spin, AES, shell charge terms,
    // then the charge-dependent semi-classical repulsion potential.
    spin.add_potential_into(input.wavefunction, potential)?;
    add_aes_potential(aes, aes_potential, input, potential, multipole_input)?;
    shell_charge.add_potential_into(input.structure, input.basis, input.wavefunction, potential)?;

    add_gxtb_repulsion_potential(
        pre_scf,
        model,
        model_cache,
        include_repulsion,
        input,
        potential,
        atom_buffer,
    )
}

/// Add the AES potential of the current moments, reusing the potential the
/// preceding energy formed when the moments are bitwise unchanged.
fn add_aes_potential(
    aes: &Electrostatics,
    aes_potential: &mut Option<MomentPotential>,
    input: ScfMethodInput<'_>,
    potential: &mut crate::scf::potential::ScfPotentialScratch,
    multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
) -> Result<()> {
    let nat = input.structure.natoms;
    if nat == 0 {
        return Ok(());
    }
    if potential.vat.nrows() != nat {
        return Err(Error::InvalidInput(format!(
            "g-xTB AES potential needs {nat} atom rows, got {}",
            potential.vat.nrows()
        )));
    }
    let multipoles = multipole_input.prepare(input.wavefunction, nat, 0)?;
    let (charges, dipoles, quadrupoles) = (
        multipoles.charges.as_ref(),
        multipoles.dipoles,
        multipoles.quadrupoles_fortran,
    );
    match aes_potential.take() {
        Some(cached) if cached.matches(charges, dipoles, quadrupoles) => {
            cached.add_into(potential, 0);
            Ok(())
        }
        _ => aes.accumulate_potential_into(
            input.structure,
            charges,
            dipoles,
            quadrupoles,
            potential,
            0,
        ),
    }
}

/// AES energy as `1/2 M.V` from one pair pass whose potential is kept for
/// the next Fock build; the pair-sum energy remains for periodic cells.
fn aes_energy(
    aes: &Electrostatics,
    aes_potential: &mut Option<MomentPotential>,
    input: ScfMethodInput<'_>,
    multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
) -> Result<Real> {
    *aes_potential = None;
    let nat = input.structure.natoms;
    if nat == 0 {
        return Ok(0.0);
    }
    let multipoles = multipole_input.prepare(input.wavefunction, nat, 0)?;
    let (charges, dipoles, quadrupoles) = (
        multipoles.charges.as_ref(),
        multipoles.dipoles,
        multipoles.quadrupoles_fortran,
    );
    match aes.moment_potential(input.structure, charges, dipoles, quadrupoles)? {
        Some(shared) => {
            let energy = shared.energy();
            *aes_potential = Some(shared);
            Ok(energy)
        }
        None => aes.energy(input.structure, charges, dipoles, quadrupoles),
    }
}

fn gxtb_energy(
    aes: &Electrostatics,
    aes_potential: &mut Option<MomentPotential>,
    shell_charge: &mut Expansion,
    spin: &Polarization,
    pre_scf: Option<&PreparedSystem>,
    model: &Model,
    model_cache: &mut RuntimeCache,
    include_repulsion: bool,
    input: ScfMethodInput<'_>,
    multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
) -> Result<ScfMethodEnergy> {
    let shell = shell_charge.energy(input.basis, input.wavefunction)?;
    let spin_energy = spin.energy(input.wavefunction)?;
    let anisotropic_electrostatics = aes_energy(aes, aes_potential, input, multipole_input)?;

    let repulsion = if include_repulsion {
        match pre_scf {
            None => 0.0,
            Some(prepared) => {
                let charges = input
                    .wavefunction
                    .qat
                    .first()
                    .and_then(|values| values.as_slice())
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "g-xTB repulsion energy requires contiguous atom charges".to_string(),
                        )
                    })?;
                model.repulsion_energy(
                    super::super::repulsion::Input {
                        positions: prepared.state.positions(),
                        translations: prepared.state.translations(),
                        coordination_numbers: prepared.state.coordination_numbers().internal(),
                        charges,
                    },
                    model_cache,
                )?
            }
        }
    } else {
        0.0
    };

    Ok(ScfMethodEnergy {
        shell_charge: shell.total,
        spin: spin_energy,
        repulsion,
        anisotropic_electrostatics,
    })
}

fn build_shell_charge_runtime(
    input: ScfMethodResponseInput<'_>,
    pre_scf: Option<&PreparedSystem>,
) -> Result<Expansion> {
    let cn = input.coordination_numbers.ok_or_else(|| {
        Error::InvalidInput("g-xTB TRAH AO sigma response requires CN state".to_string())
    })?;
    match pre_scf {
        Some(prepared) => Expansion::from_gxtb_tables_with_translations(
            input.structure,
            input.basis,
            cn,
            prepared.state.translations(),
        ),
        None if input.structure.periodic == PeriodicBoundary::None => {
            Expansion::from_gxtb_tables(input.structure, input.basis, cn)
        }
        None => Err(Error::InvalidInput(
            "periodic g-xTB TRAH response requires the shared pre-SCF lattice translations"
                .to_string(),
        )),
    }
}


impl ScfMethodHooks for StandaloneGxtbScfHooks {
    fn has_shell_charge_state(&self) -> bool {
        true
    }
    fn has_anisotropic_state(&self) -> bool {
        true
    }

    fn add_potential(
        &mut self,
        input: ScfMethodInput<'_>,
        potential: &mut crate::scf::potential::ScfPotentialScratch,
        multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
        _atom_buffer: &mut ndarray::Array1<Real>,
    ) -> Result<()> {
        self.spin
            .add_potential_into(input.wavefunction, potential)?;
        add_aes_potential(&self.aes, &mut self.aes_potential, input, potential, multipole_input)?;
        self.shell_charge.add_potential_into(
            input.structure,
            input.basis,
            input.wavefunction,
            potential,
        )
    }

    fn energy(
        &mut self,
        input: ScfMethodInput<'_>,
        multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
    ) -> Result<ScfMethodEnergy> {
        let shell = self.shell_charge.energy(input.basis, input.wavefunction)?;
        let spin = self.spin.energy(input.wavefunction)?;
        let aes = aes_energy(&self.aes, &mut self.aes_potential, input, multipole_input)?;
        Ok(ScfMethodEnergy {
            shell_charge: shell.total,
            spin,
            repulsion: 0.0,
            anisotropic_electrostatics: aes,
        })
    }
}


impl ScfMethodHooks for GxtbScfHooks<'_> {
    fn supports_returned_state_fock_check(&self) -> bool {
        true
    }

    fn supports_density_energy_difference(&self) -> bool {
        true
    }

    fn initial_charge_seed(&self) -> Option<&[Real]> {
        initial_charge_seed(self.pre_scf)
    }

    fn has_shell_charge_state(&self) -> bool {
        true
    }

    fn has_anisotropic_state(&self) -> bool {
        true
    }

    fn add_potential(
        &mut self,
        input: ScfMethodInput<'_>,
        potential: &mut crate::scf::potential::ScfPotentialScratch,
        multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
        atom_buffer: &mut ndarray::Array1<Real>,
    ) -> Result<()> {
        add_gxtb_potential(
            self.aes,
            &mut self.aes_potential,
            self.shell_charge,
            self.spin,
            self.pre_scf,
            self.model,
            self.model_cache,
            self.include_repulsion,
            input,
            potential,
            multipole_input,
            atom_buffer,
        )
    }

    fn energy(
        &mut self,
        input: ScfMethodInput<'_>,
        multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
    ) -> Result<ScfMethodEnergy> {
        gxtb_energy(
            self.aes,
            &mut self.aes_potential,
            self.shell_charge,
            self.spin,
            self.pre_scf,
            self.model,
            self.model_cache,
            self.include_repulsion,
            input,
            multipole_input,
        )
    }

    fn fork_for_response(
        &self,
        input: ScfMethodResponseInput<'_>,
    ) -> Result<Box<dyn ScfMethodHooks>> {
        let shell_charge = build_shell_charge_runtime(input, self.pre_scf)?;
        Ok(Box::new(OwnedGxtbScfHooks {
            aes: self.aes.clone(),
            shell_charge,
            spin: self.spin.clone(),
            pre_scf: self.pre_scf.map(|prepared| Arc::new(prepared.clone())),
            model: self.model.clone(),
            model_cache: self.model.new_cache(),
            include_repulsion: self.include_repulsion,
            aes_potential: None,
        }))
    }

    #[cfg(feature = "runtime-diagnostics")]
    fn emit_energy_diagnostics(&self, iteration: usize, _energy: ScfMethodEnergy) {
        // Detailed shell decomposition is emitted by the shell-charge object on
        // its own diagnostic path. Keep the generic SCF layer method agnostic.
        let _ = iteration;
    }
}


impl ScfMethodHooks for OwnedGxtbScfHooks {
    density_response::density_response_methods!();

    fn supports_returned_state_fock_check(&self) -> bool {
        true
    }

    fn supports_density_energy_difference(&self) -> bool {
        true
    }

    fn initial_charge_seed(&self) -> Option<&[Real]> {
        initial_charge_seed(self.pre_scf.as_deref())
    }

    fn has_shell_charge_state(&self) -> bool {
        true
    }

    fn has_anisotropic_state(&self) -> bool {
        true
    }

    fn add_potential(
        &mut self,
        input: ScfMethodInput<'_>,
        potential: &mut crate::scf::potential::ScfPotentialScratch,
        multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
        atom_buffer: &mut ndarray::Array1<Real>,
    ) -> Result<()> {
        add_gxtb_potential(
            &self.aes,
            &mut self.aes_potential,
            &mut self.shell_charge,
            &self.spin,
            self.pre_scf.as_deref(),
            &self.model,
            &mut self.model_cache,
            self.include_repulsion,
            input,
            potential,
            multipole_input,
            atom_buffer,
        )
    }

    fn energy(
        &mut self,
        input: ScfMethodInput<'_>,
        multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
    ) -> Result<ScfMethodEnergy> {
        gxtb_energy(
            &self.aes,
            &mut self.aes_potential,
            &mut self.shell_charge,
            &self.spin,
            self.pre_scf.as_deref(),
            &self.model,
            &mut self.model_cache,
            self.include_repulsion,
            input,
            multipole_input,
        )
    }

    fn fork_for_response(
        &self,
        input: ScfMethodResponseInput<'_>,
    ) -> Result<Box<dyn ScfMethodHooks>> {
        let shell_charge = build_shell_charge_runtime(input, self.pre_scf.as_deref())?;
        Ok(Box::new(Self {
            aes: self.aes.clone(),
            shell_charge,
            spin: self.spin.clone(),
            pre_scf: self.pre_scf.clone(),
            model: self.model.clone(),
            model_cache: self.model.new_cache(),
            include_repulsion: self.include_repulsion,
            aes_potential: None,
        }))
    }
}
