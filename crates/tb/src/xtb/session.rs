//! Shared invariants and execution helpers for concrete xTB sessions.

use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::xtb::common::PreparedXtbSystem;
use crate::xtb::singlepoint::{
    xtb_singlepoint_with_runtime, AtomEnergyMode, ScfOptions, SinglepointExecutionRuntime,
};
use crate::xtb::{
    atomic_energies_from_raw, energy_from_raw, gradient_from_raw, AtomicEnergyResult, EnergyResult,
    GradientResult,
};
use mctc::io::Structure;

/// Electronic-state policy for replacing a prepared geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateReuse {
    /// Preserve a layout-compatible accepted state.
    Preserve,
    /// Drop the accepted state and create a fresh guess on the next operation.
    Reset,
}

/// Validate channel shapes and basis identity without allocating any AO matrices.
pub(crate) fn validate_state(
    state: &ElectronicState,
    basis: &crate::basis::BasisSet,
    structure: &Structure,
) -> Result<()> {
    let nao = basis.nao();
    let nsh = basis.nsh();
    let nat = structure.natoms;
    let nspin = state.nspin;
    let layout_matches = matches!(nspin, 1 | 2)
        && state.ao_to_atom == basis.ao2at
        && state.ao_to_shell == basis.ao2sh
        && state.shell_to_atom == basis.sh2at
        && state.atomic_numbers.len() == nat
        && state
            .atomic_numbers
            .iter()
            .zip(&structure.elements)
            .all(|(&number, element)| number == f64::from(element.atomic_number()))
        && state.n0at.len() == nat
        && state.n0sh.len() == nsh
        && state.nel.len() == 2
        && state.density.len() == nspin
        && state
            .density
            .iter()
            .all(|matrix| matrix.dim() == (nao, nao))
        && state.coeff.len() == nspin
        && state.coeff.iter().all(|matrix| matrix.dim() == (nao, nao))
        && state.emo.len() == nspin
        && state.emo.iter().all(|values| values.len() == nao)
        && state.focc.len() == 2
        && state.focc.iter().all(|values| values.len() == nao)
        && state.qat.len() == nspin
        && state.qat.iter().all(|values| values.len() == nat)
        && state.qsh.len() == nspin
        && state.qsh.iter().all(|values| values.len() == nsh)
        && state.dpat.len() == nspin
        && state.dpat.iter().all(|matrix| matrix.dim() == (3, nat))
        && state.qpat.len() == nspin
        && state.qpat.iter().all(|matrix| matrix.dim() == (6, nat));
    if !layout_matches {
        return Err(Error::InvalidInput(format!(
            "electronic state does not match the prepared layout: {nao} AOs, {nsh} shells, {nat} atoms, {nspin} spin channels"
        )));
    }
    // C- and Fortran-order matrices are both contiguous and can be borrowed
    // directly. Strided owned slices with holes require an explicit caller-side
    // conversion; accepting them would hide a packing allocation in the hot path.
    let contiguous = state
        .density
        .iter()
        .chain(&state.coeff)
        .chain(&state.dpat)
        .chain(&state.qpat)
        .all(|matrix| matrix.as_slice_memory_order().is_some())
        && state
            .emo
            .iter()
            .chain(&state.focc)
            .chain(&state.qat)
            .chain(&state.qsh)
            .all(|values| values.as_slice().is_some());
    if !contiguous {
        return Err(Error::InvalidInput(
            "electronic state channels must have contiguous storage".to_string(),
        ));
    }
    Ok(())
}

pub(crate) fn validate_replacement_topology(
    current: &Structure,
    replacement: &Structure,
    reuse: StateReuse,
) -> Result<()> {
    if current.natoms != replacement.natoms
        || current.elements != replacement.elements
        || current.periodic != replacement.periodic
        || current.lattice.is_some() != replacement.lattice.is_some()
    {
        return Err(Error::InvalidInput(
            "geometry replacement requires identical elements and periodic topology".to_string(),
        ));
    }
    if reuse == StateReuse::Preserve
        && (current.total_charge != replacement.total_charge
            || current.num_unpaired != replacement.num_unpaired)
    {
        return Err(Error::InvalidInput(
            "state preservation requires unchanged charge and unpaired-electron count".to_string(),
        ));
    }
    Ok(())
}

pub(crate) fn validate_replacement_state(
    current: Option<&ElectronicState>,
    calculator: &impl PreparedXtbSystem,
    structure: &Structure,
    reuse: StateReuse,
) -> Result<()> {
    if reuse == StateReuse::Preserve {
        if let Some(current) = current {
            validate_state(current, calculator.basis(), structure)?;
        }
    }
    Ok(())
}

fn run_raw(
    calculator: &impl PreparedXtbSystem,
    structure: &Structure,
    state: &mut Option<ElectronicState>,
    work: &mut SinglepointExecutionRuntime,
    options: ScfOptions,
) -> Result<crate::xtb::singlepoint::SinglepointOutput> {
    #[cfg(feature = "webgpu")]
    if state.is_none() && structure.periodic == mctc::io::PeriodicBoundary::None
        && calculator.h0.is_gxtb() && options.gxtb_execution.scf.uses_resident_scf()
    {
        // The driver allocates the destinations once it knows the spin layout.
        // Only an existing state can contain external edits that need validation.
        let mut cold = ElectronicState::default();
        let result = xtb_singlepoint_with_runtime(structure, calculator, &mut cold, options, work)?;
        *state = Some(cold);
        return Ok(result);
    }
    if state.is_none() {
        *state = Some(ElectronicState::new(calculator.basis(), structure)?);
    }
    // In-place external edits must be rejected before the numerical pipeline.
    // This checks only channel metadata and mapping; it copies no AO matrices.
    validate_state(
        state.as_ref().expect("state was initialized above"),
        calculator.basis(),
        structure,
    )?;
    xtb_singlepoint_with_runtime(
        structure,
        calculator,
        state
            .as_mut()
            .expect("state was installed immediately before execution"),
        options,
        work,
    )
}

pub(crate) fn run_energy(
    calculator: &impl PreparedXtbSystem,
    structure: &Structure,
    state: &mut Option<ElectronicState>,
    work: &mut SinglepointExecutionRuntime,
    options: &ScfOptions,
) -> Result<EnergyResult> {
    let mut options = options.clone();
    options.compute_gradient = work.defer_gradient;
    options.atom_energy_mode = AtomEnergyMode::Off;
    run_raw(calculator, structure, state, work, options).map(energy_from_raw)
}

pub(crate) fn run_gradient(
    calculator: &impl PreparedXtbSystem,
    structure: &Structure,
    state: &mut Option<ElectronicState>,
    work: &mut SinglepointExecutionRuntime,
    options: &ScfOptions,
) -> Result<GradientResult> {
    let mut options = options.clone();
    options.compute_gradient = true;
    options.atom_energy_mode = AtomEnergyMode::Off;
    gradient_from_raw(
        run_raw(calculator, structure, state, work, options)?,
        structure,
    )
}

pub(crate) fn run_atomic_energies(
    calculator: &impl PreparedXtbSystem,
    structure: &Structure,
    state: &mut Option<ElectronicState>,
    work: &mut SinglepointExecutionRuntime,
    options: &ScfOptions,
) -> Result<AtomicEnergyResult> {
    let mut options = options.clone();
    options.compute_gradient = false;
    options.atom_energy_mode = AtomEnergyMode::Atomwise;
    run_raw(calculator, structure, state, work, options).map(atomic_energies_from_raw)
}
