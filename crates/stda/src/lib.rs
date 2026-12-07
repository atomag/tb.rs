// Reference parameter tables are transcribed verbatim from the Fortran
// sources and published parametrisations; their digits must not be shortened.
#![allow(clippy::excessive_precision)]
//! sTDA-xTB excited-state backend.
//!
//! This module is a clean Rust implementation of the molecular sTDA-xTB path.
//! It uses typed in-memory wavefunction data and does not route
//! through the legacy `wfn.xtb` file format.

// The translated sTDA kernels retain source-defined work arrays and active
// spaces at their call boundaries so the reference equations stay auditable.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
mod basis;
mod geometry;
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
mod ground;
mod gxtb;
mod input;
mod prepared;
pub use prepared::{PreparedResponse, ResponseWorkStats};

pub use basis::StdaBasis;
pub use input::{ResponseInput, StdaOrbitals, StdaSpinState};
#[cfg(test)]
mod gxtb_kernel;
mod parameters;
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
mod tda;

pub use parameters::StdaParameterSet;

use mctc::io::{PeriodicBoundary, Structure};

use tb::basis::BasisSet;
use tb::electronic::ElectronicState;
use tb::error::{Error, Result};
use tb::properties::{
    ExcitationMethod, ExcitationRequest, PropertyResult, TransitionResponseMethod,
    TransitionResponseRequest,
};
use tb::scf::spin::validate_spin_occupation_model;
use tb::xtb::ConvergenceReport;
use tb::xtb::{Gfn2Calculation, GxtbCalculation};

/// Prepare reusable xTB4sTDA ground-state data, without a g-xTB session.
///
/// Coordinates are in Bohr. The returned input owns its basis, orbitals and
/// electric-dipole integrals and can serve multiple response requests.
pub fn prepare_xtb_ground_state(structure: &Structure) -> Result<ResponseInput<'static>> {
    validate_request(
        structure,
        ExcitationRequest {
            method: ExcitationMethod::StdaXtb,
            nstates: 1,
            include_transition_vectors: false,
        },
    )?;
    ground::compute_ground_state(structure)
}

/// Prepare reusable sTDA input from caller-verified converged g-xTB data.
///
/// Borrows the coefficient and energy arrays from `state`; the response basis
/// and electric-dipole integrals are prepared once and owned by the result.
/// Restricted alpha/beta occupations are combined in one `O(nao)` array.
/// The structure, basis and state must describe the same geometry and AO order.
/// Convergence is the caller's responsibility; malformed arrays return errors.
pub fn prepare_gxtb_response<'a>(
    structure: &Structure,
    basis: &BasisSet,
    state: &'a ElectronicState,
) -> Result<ResponseInput<'a>> {
    validate_gxtb_structure(structure)?;
    gxtb::ground_state_from_converged_gxtb_state(structure, basis, state)
}

/// Import a converged GFN2 ground state using an explicitly selected response model.
///
/// `response_model` must be `StdaXtb` or `StdaGxtb`. This is an orbital/integral
/// adapter for those established models; it does not define a separately fitted
/// GFN2 response method. Coefficients and energies remain borrowed. Restricted
/// open-shell spatial orbitals are shared by the logical alpha/beta channels.
/// The convergence report must come from this session's current geometry/state.
/// Unconverged input is rejected before any integral preparation.
pub fn prepare_gfn2_response(
    calculation: &Gfn2Calculation,
    convergence: ConvergenceReport,
    response_model: ExcitationMethod,
) -> Result<ResponseInput<'_>> {
    if !convergence.converged {
        return Err(Error::Convergence(
            "STDA requires a converged GFN2 single point".into(),
        ));
    }
    if !matches!(
        response_model,
        ExcitationMethod::StdaXtb | ExcitationMethod::StdaGxtb
    ) {
        return Err(Error::UnsupportedProperty(
            "GFN2 orbital adapter requires an explicit supported STDA response model".into(),
        ));
    }
    let state = calculation
        .state()
        .ok_or_else(|| Error::InvalidInput("GFN2 session has no electronic state".into()))?;
    validate_periodic_cell(calculation.structure())?;
    gxtb::ground_state_from_converged_state(
        calculation.structure(),
        calculation.basis(),
        state,
        response_model,
        true,
    )
}

/// Compute a molecular sTDA-xTB excitation spectrum.
pub fn compute_spectrum(
    structure: &Structure,
    request: ExcitationRequest,
) -> Result<PropertyResult> {
    validate_request(structure, request)?;
    let ground = ground::compute_ground_state(structure)?;
    let spectrum = ground.spectrum(structure, request)?;
    Ok(PropertyResult::Excitations(spectrum))
}

/// Compute a molecular sTDA-xTB excitation spectrum with explicit parameter files.
pub fn compute_spectrum_with_parameters(
    structure: &Structure,
    request: ExcitationRequest,
    parameters: &StdaParameterSet,
) -> Result<PropertyResult> {
    validate_request_with_parameters(structure, request, parameters)?;
    let ground = ground::compute_ground_state_with_parameters(structure, parameters)?;
    let spectrum = ground.spectrum(structure, request)?;
    Ok(PropertyResult::Excitations(spectrum))
}

/// Compute a molecular sTDA-xTB transition response.
pub fn compute_transition_response(
    structure: &Structure,
    request: TransitionResponseRequest,
) -> Result<PropertyResult> {
    validate_response_request(structure, &request)?;
    let ground = ground::compute_ground_state(structure)?;
    let response = ground.transition_response(structure, request)?;
    Ok(PropertyResult::TransitionResponse(response))
}

/// Compute a molecular sTDA-xTB transition response with explicit parameter files.
pub fn compute_transition_response_with_parameters(
    structure: &Structure,
    request: TransitionResponseRequest,
    parameters: &StdaParameterSet,
) -> Result<PropertyResult> {
    validate_response_request_with_parameters(structure, &request, parameters)?;
    let ground = ground::compute_ground_state_with_parameters(structure, parameters)?;
    let response = ground.transition_response(structure, request)?;
    Ok(PropertyResult::TransitionResponse(response))
}

/// Compute sTDA excitations from an accepted, converged g-xTB state.
pub fn compute_gxtb_spectrum(
    calculation: &GxtbCalculation,
    convergence: ConvergenceReport,
    request: ExcitationRequest,
) -> Result<PropertyResult> {
    validate_gxtb_request(calculation.structure(), request)?;
    let ground = gxtb::ground_state_from_gxtb(calculation, convergence)?;
    let spectrum = ground.spectrum(calculation.structure(), request)?;
    Ok(PropertyResult::Excitations(spectrum))
}

/// Compute sTDA excitations from a caller-verified converged g-xTB state.
pub fn compute_gxtb_spectrum_from_converged_state(
    structure: &Structure,
    basis: &BasisSet,
    state: &ElectronicState,
    request: ExcitationRequest,
) -> Result<PropertyResult> {
    validate_gxtb_request(structure, request)?;
    let ground = gxtb::ground_state_from_converged_gxtb_state(structure, basis, state)?;
    let spectrum = ground.spectrum(structure, request)?;
    Ok(PropertyResult::Excitations(spectrum))
}

/// Validate the current source-derived g-xTB TDA scope and report that the
/// response kernel is still unavailable.
pub fn compute_gxtb_tda_spectrum(
    calculation: &GxtbCalculation,
    convergence: ConvergenceReport,
    request: ExcitationRequest,
) -> Result<PropertyResult> {
    validate_gxtb_tda_request(calculation, convergence, request)?;
    Err(Error::UnsupportedProperty(
        "g-xTB TDA response kernel is unavailable until its source-derived owner inventory is complete"
            .to_string(),
    ))
}

/// Compute sTDA transition response from an accepted, converged g-xTB state.
pub fn compute_gxtb_transition_response(
    calculation: &GxtbCalculation,
    convergence: ConvergenceReport,
    request: TransitionResponseRequest,
) -> Result<PropertyResult> {
    validate_gxtb_response_request(calculation.structure(), &request)?;
    let ground = gxtb::ground_state_from_gxtb(calculation, convergence)?;
    let response = ground.transition_response(calculation.structure(), request)?;
    Ok(PropertyResult::TransitionResponse(response))
}

fn validate_gxtb_request(structure: &Structure, request: ExcitationRequest) -> Result<()> {
    if request.method != ExcitationMethod::StdaGxtb {
        return Err(Error::UnsupportedProperty(format!(
            "STDA-g-xTB spectrum cannot compute {:?}",
            request.method
        )));
    }
    if request.nstates == 0 {
        return Err(Error::InvalidInput(
            "STDA-g-xTB request must ask for at least one state".to_string(),
        ));
    }
    validate_gxtb_structure(structure)
}

fn validate_gxtb_tda_request(
    calculation: &GxtbCalculation,
    convergence: ConvergenceReport,
    request: ExcitationRequest,
) -> Result<()> {
    let structure = calculation.structure();
    let state = calculation.state()?.ok_or_else(|| {
        Error::InvalidInput(
            "g-xTB TDA requires an accepted electronic state in the calculation session"
                .to_string(),
        )
    })?;
    if request.method != ExcitationMethod::GxtbTda {
        return Err(Error::UnsupportedProperty(format!(
            "g-xTB TDA spectrum cannot compute {:?}",
            request.method
        )));
    }
    if request.nstates == 0 {
        return Err(Error::InvalidInput(
            "g-xTB TDA request must ask for at least one state".to_string(),
        ));
    }
    if structure.periodic != PeriodicBoundary::None {
        return Err(Error::UnsupportedProperty(
            "g-xTB TDA currently supports finite molecules only".to_string(),
        ));
    }
    if !structure.total_charge.is_finite() || structure.total_charge.fract().abs() > 1.0e-8 {
        return Err(Error::UnsupportedProperty(
            "g-xTB TDA currently requires a finite integral total charge".to_string(),
        ));
    }
    if structure.num_unpaired != 0
        || state.nspin != 1
        || !state.nuhf.is_finite()
        || state.nuhf.abs() > 1.0e-8
    {
        return Err(Error::UnsupportedProperty(
            "g-xTB TDA currently supports restricted closed-shell states only".to_string(),
        ));
    }
    if calculation.has_solvation() {
        return Err(Error::UnsupportedProperty(
            "g-xTB TDA does not yet include a solvation response kernel".to_string(),
        ));
    }
    if calculation.has_interactions() {
        return Err(Error::UnsupportedProperty(
            "g-xTB TDA does not yet include calculator-owned interaction response kernels"
                .to_string(),
        ));
    }
    if !convergence.converged {
        return Err(Error::Convergence(
            "g-xTB TDA requires a converged g-xTB single point".to_string(),
        ));
    }

    let occupation = state.logical_occupation(0).ok_or_else(|| {
        Error::InvalidInput("g-xTB TDA restricted wavefunction is missing occupations".to_string())
    })?;
    if occupation.iter().any(|&value| {
        !value.is_finite() || (value.abs() > 1.0e-10 && (value - 2.0).abs() > 1.0e-10)
    }) {
        return Err(Error::UnsupportedProperty(
            "g-xTB TDA currently requires integer restricted occupations (0 or 2)".to_string(),
        ));
    }

    Ok(())
}

fn validate_gxtb_response_request(
    structure: &Structure,
    request: &TransitionResponseRequest,
) -> Result<()> {
    if !matches!(
        request.method,
        TransitionResponseMethod::StdaGxtbSos | TransitionResponseMethod::StdaGxtbLinearResponse
    ) {
        return Err(Error::UnsupportedProperty(format!(
            "STDA-g-xTB response cannot compute {:?}",
            request.method
        )));
    }
    if request.nstates == 0 {
        return Err(Error::InvalidInput(
            "STDA-g-xTB response must ask for at least one state".to_string(),
        ));
    }
    if request.frequencies_ev.is_empty() {
        return Err(Error::InvalidInput(
            "STDA-g-xTB response must include at least one frequency".to_string(),
        ));
    }
    for &frequency in &request.frequencies_ev {
        if !frequency.is_finite() || frequency < 0.0 {
            return Err(Error::InvalidInput(format!(
                "STDA-g-xTB response frequency must be finite and non-negative, got {frequency}"
            )));
        }
    }
    validate_gxtb_structure(structure)
}

fn validate_gxtb_structure(structure: &Structure) -> Result<()> {
    validate_periodic_cell(structure)?;
    if !structure.total_charge.is_finite() || structure.total_charge.fract().abs() > 1.0e-8 {
        return Err(Error::InvalidInput(
            "STDA-g-xTB requires a finite integral total charge".to_string(),
        ));
    }
    Ok(())
}

fn validate_request(structure: &Structure, request: ExcitationRequest) -> Result<()> {
    if request.method != ExcitationMethod::StdaXtb {
        return Err(Error::UnsupportedProperty(format!(
            "sTDA-xTB backend cannot compute {:?}",
            request.method
        )));
    }
    if request.nstates == 0 {
        return Err(Error::InvalidInput(
            "sTDA-xTB request must ask for at least one state".to_string(),
        ));
    }
    validate_periodic_cell(structure)?;
    if structure.total_charge.fract().abs() > 1.0e-8 {
        return Err(Error::InvalidInput(
            "sTDA-xTB requires an integral total charge".to_string(),
        ));
    }

    parameters::validate_complete_parameter_coverage(structure)?;
    let electrons = parameters::total_valence_electrons(structure)?;
    validate_spin_occupation_model(structure, electrons, true)?;

    Ok(())
}

fn validate_request_with_parameters(
    structure: &Structure,
    request: ExcitationRequest,
    parameters: &StdaParameterSet,
) -> Result<()> {
    if request.method != ExcitationMethod::StdaXtb {
        return Err(Error::UnsupportedProperty(format!(
            "sTDA-xTB backend cannot compute {:?}",
            request.method
        )));
    }
    if request.nstates == 0 {
        return Err(Error::InvalidInput(
            "sTDA-xTB request must ask for at least one state".to_string(),
        ));
    }
    validate_periodic_cell(structure)?;
    if structure.total_charge.fract().abs() > 1.0e-8 {
        return Err(Error::InvalidInput(
            "sTDA-xTB requires an integral total charge".to_string(),
        ));
    }

    parameters::validate_complete_parameter_coverage_with_params(structure, parameters)?;
    let electrons = parameters::total_valence_electrons(structure)?;
    validate_spin_occupation_model(structure, electrons, true)?;

    Ok(())
}

fn validate_response_request(
    structure: &Structure,
    request: &TransitionResponseRequest,
) -> Result<()> {
    match request.method {
        TransitionResponseMethod::StdaXtbSos | TransitionResponseMethod::StdaXtbLinearResponse => {}
        TransitionResponseMethod::StdaGxtbSos
        | TransitionResponseMethod::StdaGxtbLinearResponse => {
            return Err(Error::UnsupportedProperty(
                "standalone sTDA-xTB response cannot consume a g-xTB request".to_string(),
            ));
        }
    }
    if request.nstates == 0 {
        return Err(Error::InvalidInput(
            "sTDA-xTB response request must ask for at least one state".to_string(),
        ));
    }
    if request.frequencies_ev.is_empty() {
        return Err(Error::InvalidInput(
            "sTDA-xTB response request must include at least one frequency".to_string(),
        ));
    }
    for &frequency in &request.frequencies_ev {
        if !frequency.is_finite() || frequency < 0.0 {
            return Err(Error::InvalidInput(format!(
                "sTDA-xTB response frequency must be finite and non-negative, got {frequency}"
            )));
        }
    }
    validate_periodic_cell(structure)?;
    if structure.total_charge.fract().abs() > 1.0e-8 {
        return Err(Error::InvalidInput(
            "sTDA-xTB response requires an integral total charge".to_string(),
        ));
    }

    parameters::validate_complete_parameter_coverage(structure)?;
    let electrons = parameters::total_valence_electrons(structure)?;
    validate_spin_occupation_model(structure, electrons, true)?;

    Ok(())
}

fn validate_response_request_with_parameters(
    structure: &Structure,
    request: &TransitionResponseRequest,
    parameters: &StdaParameterSet,
) -> Result<()> {
    match request.method {
        TransitionResponseMethod::StdaXtbSos | TransitionResponseMethod::StdaXtbLinearResponse => {}
        TransitionResponseMethod::StdaGxtbSos
        | TransitionResponseMethod::StdaGxtbLinearResponse => {
            return Err(Error::UnsupportedProperty(
                "parameterized standalone sTDA-xTB response cannot consume a g-xTB request"
                    .to_string(),
            ));
        }
    }
    if request.nstates == 0 {
        return Err(Error::InvalidInput(
            "sTDA-xTB response request must ask for at least one state".to_string(),
        ));
    }
    if request.frequencies_ev.is_empty() {
        return Err(Error::InvalidInput(
            "sTDA-xTB response request must include at least one frequency".to_string(),
        ));
    }
    for &frequency in &request.frequencies_ev {
        if !frequency.is_finite() || frequency < 0.0 {
            return Err(Error::InvalidInput(format!(
                "sTDA-xTB response frequency must be finite and non-negative, got {frequency}"
            )));
        }
    }
    validate_periodic_cell(structure)?;
    if structure.total_charge.fract().abs() > 1.0e-8 {
        return Err(Error::InvalidInput(
            "sTDA-xTB response requires an integral total charge".to_string(),
        ));
    }

    parameters::validate_complete_parameter_coverage_with_params(structure, parameters)?;
    let electrons = parameters::total_valence_electrons(structure)?;
    validate_spin_occupation_model(structure, electrons, true)?;

    Ok(())
}

fn validate_periodic_cell(structure: &Structure) -> Result<()> {
    if structure.periodic == PeriodicBoundary::None {
        return Ok(());
    }

    let lattice = structure
        .lattice
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("sTDA-xTB PBC requires a lattice".to_string()))?;
    if !lattice.volume.is_finite() || lattice.volume <= 0.0 {
        return Err(Error::InvalidInput(
            "sTDA-xTB PBC requires a finite non-singular lattice".to_string(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
    use nalgebra::Matrix3;
    use tb::container::InteractionType;
    use tb::electronic::ElectronicState;
    use tb::solvation::{MethodFamily, ShiftInput, SolvationInput, Solvent};
    use tb::xtb::ConvergenceReport;
    use tb::xtb::{Gxtb, GxtbCalculation};
    use tb::ScfOptions;

    #[derive(Debug)]
    struct DummyInteraction;

    impl InteractionType for DummyInteraction {
        fn label(&self) -> &'static str {
            "g-xTB TDA scope-test interaction"
        }
    }

    fn hydrogen_pair() -> Structure {
        Structure::new(
            vec![Element::H, Element::H],
            vec![[0.0, 0.0, 0.0].into(), [1.4, 0.0, 0.0].into()],
        )
        .unwrap()
    }

    fn convergence() -> ConvergenceReport {
        ConvergenceReport {
            converged: true,
            iterations: 1,
            trah_steps: 0,
            trah_accepted_steps: 0,
        }
    }

    fn install_synthetic_state(calculation: &mut GxtbCalculation) {
        let mut state = ElectronicState::new(calculation.basis(), calculation.structure()).unwrap();
        state.initialize_occupation(calculation.structure().nelectrons(), 1);
        calculation.replace_state(state).unwrap();
    }

    fn synthetic_gxtb_calculation(structure: &Structure) -> GxtbCalculation {
        let mut calculation = Gxtb::default().prepare(structure.clone()).unwrap();
        install_synthetic_state(&mut calculation);
        calculation
    }

    fn gxtb_tda_request() -> ExcitationRequest {
        ExcitationRequest {
            method: ExcitationMethod::GxtbTda,
            nstates: 1,
            include_transition_vectors: false,
        }
    }

    #[test]
    fn gxtb_tda_scope_accepts_only_vacuum_closed_shell_integer_occupation_molecules() {
        let structure = hydrogen_pair();
        let calculation = synthetic_gxtb_calculation(&structure);
        validate_gxtb_tda_request(&calculation, convergence(), gxtb_tda_request()).unwrap();

        let legacy = ExcitationRequest {
            method: ExcitationMethod::StdaGxtb,
            ..gxtb_tda_request()
        };
        assert!(matches!(
            validate_gxtb_tda_request(&calculation, convergence(), legacy),
            Err(Error::UnsupportedProperty(_))
        ));

        let mut periodic = structure.clone().with_lattice(
            Lattice::new(Matrix3::new(20.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 20.0)),
            PeriodicBoundary::Bulk,
        );
        let mut periodic_calculation = Gxtb::default()
            .with_gamma_exchange_truncation(2.0, 4.0)
            .unwrap()
            .prepare(periodic.clone())
            .unwrap();
        install_synthetic_state(&mut periodic_calculation);
        assert!(matches!(
            validate_gxtb_tda_request(&periodic_calculation, convergence(), gxtb_tda_request(),),
            Err(Error::UnsupportedProperty(_))
        ));

        periodic.periodic = PeriodicBoundary::None;
        periodic.lattice = None;
        periodic.num_unpaired = 2;
        let mut open_shell = synthetic_gxtb_calculation(&periodic);
        open_shell.state_mut().unwrap().unwrap().nspin = 2;
        open_shell.state_mut().unwrap().unwrap().nuhf = 2.0;
        assert!(matches!(
            validate_gxtb_tda_request(&open_shell, convergence(), gxtb_tda_request()),
            Err(Error::UnsupportedProperty(_))
        ));

        let mut fractional = synthetic_gxtb_calculation(&structure);
        fractional.state_mut().unwrap().unwrap().focc[0][0] = 0.75;
        assert!(matches!(
            validate_gxtb_tda_request(&fractional, convergence(), gxtb_tda_request()),
            Err(Error::UnsupportedProperty(_))
        ));

        let solvation = SolvationInput::new(MethodFamily::Gfn2)
            .with_shift(ShiftInput::new(MethodFamily::Gfn2, Solvent::water()));
        let mut solvated = Gxtb::default()
            .with_solvation(solvation)
            .prepare(structure.clone())
            .unwrap();
        install_synthetic_state(&mut solvated);
        assert!(matches!(
            validate_gxtb_tda_request(&solvated, convergence(), gxtb_tda_request()),
            Err(Error::UnsupportedProperty(_))
        ));

        let mut interaction_bearing = Gxtb::default().prepare(structure).unwrap();
        interaction_bearing.add_interaction(Box::new(DummyInteraction));
        install_synthetic_state(&mut interaction_bearing);
        assert!(matches!(
            validate_gxtb_tda_request(&interaction_bearing, convergence(), gxtb_tda_request(),),
            Err(Error::UnsupportedProperty(_))
        ));
    }

    #[test]
    fn rejects_inconsistent_open_shell_request() {
        let mut structure = Structure::new(vec![Element::O], vec![[0.0, 0.0, 0.0].into()]).unwrap();
        structure.num_unpaired = 1;

        let err = validate_request(
            &structure,
            ExcitationRequest {
                method: ExcitationMethod::StdaXtb,
                nstates: 1,
                include_transition_vectors: false,
            },
        )
        .unwrap_err();

        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn accepts_molecular_open_shell_request() {
        let mut structure = Structure::new(
            vec![Element::O, Element::H],
            vec![[0.0, 0.0, 0.0].into(), [0.0, 0.0, 1.8].into()],
        )
        .unwrap();
        structure.num_unpaired = 1;

        validate_request(
            &structure,
            ExcitationRequest {
                method: ExcitationMethod::StdaXtb,
                nstates: 1,
                include_transition_vectors: false,
            },
        )
        .unwrap();
    }

    #[test]
    fn rejects_elements_without_complete_upstream_parameter_pair() {
        let structure =
            Structure::new(vec![Element::Helium], vec![[0.0, 0.0, 0.0].into()]).unwrap();

        let err = validate_request(
            &structure,
            ExcitationRequest {
                method: ExcitationMethod::StdaXtb,
                nstates: 1,
                include_transition_vectors: false,
            },
        )
        .unwrap_err();

        assert!(
            matches!(err, Error::Parameter(ref message) if message.contains("Z=2")),
            "expected missing complete parameter coverage for helium, got {err:?}"
        );
    }

    #[test]
    fn custom_parameters_allow_spectrum_for_extended_element_pair() {
        let mut vtb_text = String::from(include_str!("param_stda1.xtb"));
        vtb_text.push_str(
            "\n$Z=18 test extension\n ao=3s3p\n lev=  -34.753000  -19.897056\n exp=    2.579600    2.498225\n EN=     4.500000\n$end\n",
        );
        let params =
            StdaParameterSet::from_texts(&vtb_text, include_str!("param_stda2.xtb")).unwrap();
        let structure = Structure::new(vec![Element::Argon], vec![[0.0, 0.0, 0.0].into()]).unwrap();

        let result = compute_spectrum_with_parameters(
            &structure,
            ExcitationRequest {
                method: ExcitationMethod::StdaXtb,
                nstates: 1,
                include_transition_vectors: false,
            },
            &params,
        )
        .unwrap();

        let PropertyResult::Excitations(spectrum) = result else {
            panic!("expected excitation spectrum");
        };
        assert_eq!(spectrum.states.len(), 1);
        assert!(spectrum.states[0].energy_ev.is_finite());
        assert!(spectrum.states[0].energy_ev > 0.0);
    }

    #[test]
    fn custom_parameters_allow_transition_response() {
        let params = StdaParameterSet::from_texts(
            include_str!("param_stda1.xtb"),
            include_str!("param_stda2.xtb"),
        )
        .unwrap();
        let structure = Structure::new(
            vec![Element::O, Element::H, Element::H],
            vec![
                [0.0, 0.0, 0.0].into(),
                [0.0, 1.432336, 1.107152].into(),
                [0.0, -1.432336, 1.107152].into(),
            ],
        )
        .unwrap();

        let result = compute_transition_response_with_parameters(
            &structure,
            TransitionResponseRequest {
                method: TransitionResponseMethod::StdaXtbSos,
                frequencies_ev: vec![0.0],
                nstates: 16,
            },
            &params,
        )
        .unwrap();

        let PropertyResult::TransitionResponse(response) = result else {
            panic!("expected transition response");
        };
        assert_eq!(response.tensors_au.len(), 1);
        assert!(response.tensors_au[0].isotropic_au.is_finite());
    }

    #[test]
    fn accepts_bulk_gamma_point_periodic_request() {
        let structure = Structure::new(
            vec![Element::H, Element::H],
            vec![[0.0, 0.0, 0.0].into(), [0.0, 0.0, 1.4].into()],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(20.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 20.0)),
            PeriodicBoundary::Bulk,
        );

        validate_request(
            &structure,
            ExcitationRequest {
                method: ExcitationMethod::StdaXtb,
                nstates: 1,
                include_transition_vectors: false,
            },
        )
        .unwrap();
    }

    #[test]
    fn accepts_lower_dimensional_periodic_requests() {
        for periodic in [PeriodicBoundary::Chain, PeriodicBoundary::Slab] {
            let structure = Structure::new(
                vec![Element::H, Element::H],
                vec![[0.0, 0.0, 0.0].into(), [0.0, 0.0, 1.4].into()],
            )
            .unwrap()
            .with_lattice(
                Lattice::new(Matrix3::new(20.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 20.0)),
                periodic,
            );

            validate_request(
                &structure,
                ExcitationRequest {
                    method: ExcitationMethod::StdaXtb,
                    nstates: 1,
                    include_transition_vectors: false,
                },
            )
            .unwrap();
        }
    }

    #[test]
    fn builds_parameterized_xbs_basis_for_water() {
        let structure = Structure::new(
            vec![Element::O, Element::H, Element::H],
            vec![
                [0.0, 0.0, 0.0].into(),
                [0.0, 1.432336, 1.107152].into(),
                [0.0, -1.432336, 1.107152].into(),
            ],
        )
        .unwrap();
        let params = parameters::load(parameters::ParameterKind::Xtb).unwrap();
        let q = vec![0.0; structure.natoms];
        let cn = vec![0.0; structure.natoms];
        let basis = basis::StdaBasis::new(&structure, params, &q, &cn).unwrap();

        assert_eq!(basis.nao(), 18);
        assert_eq!(basis.ao_atom().len(), basis.nao());
    }

    #[test]
    fn converged_gxtb_water_runs_spectrum_and_sos_response_end_to_end() {
        let structure = Structure::new(
            vec![Element::O, Element::H, Element::H],
            vec![
                [0.000000, 0.000000, 0.000000].into(),
                [0.000000, 1.432336, 1.107152].into(),
                [0.000000, -1.432336, 1.107152].into(),
            ],
        )
        .unwrap();
        let mut calculation = Gxtb::default().prepare(structure).unwrap();
        let energy = calculation.energy(&ScfOptions::default()).unwrap();
        assert!(energy.convergence.converged);

        let PropertyResult::Excitations(spectrum) = compute_gxtb_spectrum(
            &calculation,
            energy.convergence.clone(),
            ExcitationRequest {
                method: ExcitationMethod::StdaGxtb,
                nstates: 3,
                include_transition_vectors: true,
            },
        )
        .unwrap() else {
            panic!("expected an STDA-g-xTB spectrum");
        };
        assert_eq!(spectrum.method, ExcitationMethod::StdaGxtb);
        assert_eq!(spectrum.states.len(), 3);
        assert!(spectrum.states.iter().all(|state| state.energy_ev > 0.0));

        let PropertyResult::TransitionResponse(response) = compute_gxtb_transition_response(
            &calculation,
            energy.convergence,
            TransitionResponseRequest {
                method: TransitionResponseMethod::StdaGxtbSos,
                frequencies_ev: vec![0.0],
                nstates: 3,
            },
        )
        .unwrap() else {
            panic!("expected an STDA-g-xTB response");
        };
        assert_eq!(response.method, TransitionResponseMethod::StdaGxtbSos);
        assert_eq!(response.tensors_au.len(), 1);
        assert!(response.tensors_au[0].isotropic_au.is_finite());
    }

    #[test]
    fn fixed_density_response_boundary_reprojects_the_accepted_gxtb_density_exactly() {
        let structure = Structure::new(
            vec![Element::O, Element::H, Element::H],
            vec![
                [0.000000, 0.000000, 0.000000].into(),
                [0.000000, 1.432336, 1.107152].into(),
                [0.000000, -1.432336, 1.107152].into(),
            ],
        )
        .unwrap();
        let mut calculation = Gxtb::default().prepare(structure).unwrap();
        let energy = calculation.energy(&ScfOptions::default()).unwrap();
        assert!(energy.convergence.converged);
        let electronic_state = calculation.state().unwrap().expect("accepted g-xTB state");
        let accepted = calculation
            .fixed_density_full_ledger(electronic_state, &ScfOptions::default())
            .unwrap();
        let rebuilt = calculation
            .fixed_density_full_ledger_from_density(
                electronic_state.density[0].view(),
                &ScfOptions::default(),
            )
            .unwrap();

        let accepted_fock = accepted.matrices.hamiltonian.unwrap().remove(0);
        let rebuilt_fock = rebuilt.matrices.hamiltonian.unwrap().remove(0);
        let max_error = accepted_fock
            .iter()
            .zip(rebuilt_fock.iter())
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_error <= 2.0e-12,
            "fixed-density response boundary changed the accepted Fock by {max_error:.3e}"
        );
    }
}
