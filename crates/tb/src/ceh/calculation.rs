//! Concrete CEH method and calculation lifecycle.

use crate::basis::BasisSet;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::xtb::{ConvergenceReport, EnergyResult, ScfOptions, StateReuse};
use mctc::io::Structure;

use super::calculator::CehCalculator;
use super::singlepoint::ceh_singlepoint_with_solver;

/// Geometry-independent CEH method configuration.
#[derive(Debug, Default, Clone, Copy)]
pub struct Ceh;

impl Ceh {
    /// Prepare CEH for one structure.
    pub fn prepare(self, structure: Structure) -> Result<CehCalculation> {
        CehCalculation::new(structure)
    }
}

/// Prepared CEH calculation with an accepted electronic state.
pub struct CehCalculation {
    system: CehCalculator,
    structure: Structure,
    state: Option<ElectronicState>,
}

impl CehCalculation {
    fn new(structure: Structure) -> Result<Self> {
        let system = CehCalculator::new(&structure)?;
        Ok(Self {
            system,
            structure,
            state: None,
        })
    }

    /// Evaluate the CEH electronic energy.
    pub fn energy(&mut self, options: &ScfOptions) -> Result<EnergyResult> {
        if matches!(
            options.initial_guess,
            Some(crate::scf::types::InitialGuess::Restart { .. })
        ) {
            return Err(Error::InvalidInput(
                "restart input requires an xTB calculation".to_string(),
            ));
        }
        let result = ceh_singlepoint_with_solver(
            &self.system,
            &self.structure,
            options.integral_cutoff,
            options.eigensolver,
        )?;
        self.state = Some(result.wavefunction);
        Ok(EnergyResult {
            total: result.energy,
            pre_scf: 0.0,
            electronic: result.energy,
            convergence: ConvergenceReport {
                converged: true,
                iterations: 1,
                trah_steps: 0,
                trah_accepted_steps: 0,
            },
            solvation: None,
        })
    }

    /// Replace the prepared geometry.
    pub fn replace_structure(&mut self, structure: Structure, reuse: StateReuse) -> Result<()> {
        if self.structure.natoms != structure.natoms
            || self.structure.elements != structure.elements
            || self.structure.periodic != structure.periodic
        {
            return Err(Error::InvalidInput(
                "CEH geometry replacement requires identical atom topology".to_string(),
            ));
        }
        if reuse == StateReuse::Preserve
            && (self.structure.total_charge != structure.total_charge
                || self.structure.num_unpaired != structure.num_unpaired)
        {
            return Err(Error::InvalidInput(
                "CEH state preservation requires unchanged charge and spin".to_string(),
            ));
        }
        let next_system = CehCalculator::new(&structure)?;
        let next_state = if reuse == StateReuse::Preserve {
            self.state
                .as_ref()
                .map(|state| {
                    let mut next = ElectronicState::new(&next_system.basis, &structure)?;
                    if next.ao_to_atom != state.ao_to_atom
                        || next.ao_to_shell != state.ao_to_shell
                        || next.shell_to_atom != state.shell_to_atom
                    {
                        return Err(Error::InvalidInput(
                            "CEH replacement changed the electronic-state layout".to_string(),
                        ));
                    }
                    next.copy_from_compatible(state);
                    Ok(next)
                })
                .transpose()?
        } else {
            None
        };
        self.system = next_system;
        self.structure = structure;
        self.state = next_state;
        Ok(())
    }

    /// Stable method label.
    pub fn method_name(&self) -> &'static str {
        "CEH"
    }

    /// Number of atomic orbitals.
    pub fn nao(&self) -> usize {
        self.system.nao()
    }

    /// Number of shells.
    pub fn nsh(&self) -> usize {
        self.system.nsh()
    }

    /// Return the prepared structure.
    pub fn structure(&self) -> &Structure {
        &self.structure
    }

    /// Return the CEH AO basis.
    pub fn basis(&self) -> &BasisSet {
        &self.system.basis
    }

    /// Borrow the accepted electronic state.
    pub fn state(&self) -> Option<&ElectronicState> {
        self.state.as_ref()
    }

    /// Move the accepted electronic state out of the calculation.
    pub fn take_state(&mut self) -> Result<ElectronicState> {
        self.state.take().ok_or_else(|| {
            Error::InvalidInput("CEH calculation has no accepted electronic state".to_string())
        })
    }

    /// Drop the accepted state.
    pub fn reset_state(&mut self) {
        self.state = None;
    }
}
