//! sTDA-xTB excited-state backend.
//!
//! This module is a clean Rust implementation of the molecular sTDA-xTB path.
//! It uses typed in-memory wavefunction data and does not route
//! through the legacy `wfn.xtb` file format.

mod basis;
mod cartesian;
mod geometry;
mod ground;
mod gxtb;
#[cfg(test)]
mod gxtb_kernel;
mod parameters;
mod tda;
mod xstda_gxtb;
mod xstda_integrals;

pub use parameters::StdaParameterSet;

use mctc::io::{PeriodicBoundary, Structure};
use std::time::{Duration, Instant};

use tb::calculator::SinglePointResult;
use tb::error::{Error, Result};
use tb::properties::{
    ExcitationMethod, ExcitationRequest, PropertyResult, TransitionResponseMethod,
    TransitionResponseRequest,
};
use tb::scf::spin::validate_spin_occupation_model;
use tb::xtb::calculator::XtbCalculator;

const INTEGER_OCCUPATION_TOLERANCE: f64 = 1.0e-8;

/// Diagnostic stage timings for the source-derived XsTDA/g-xTB response.
///
/// These timings expose the existing production stages; they do not select a
/// different algorithm or introduce a fallback path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XsTdaGxtbTimings {
    pub ground_import: Duration,
    pub cartesian_lowdin: Duration,
    pub selection: Duration,
    pub density_integrals: Duration,
    pub matrix_assembly: Duration,
    pub solve_report: Duration,
}

/// Compute a molecular sTDA-xTB excitation spectrum.
pub fn compute_spectrum(
    structure: &Structure,
    request: ExcitationRequest,
) -> Result<PropertyResult> {
    validate_request(structure, request)?;
    let ground = ground::compute_ground_state(structure)?;
    let spectrum = tda::compute_spectrum(structure, &ground, request)?;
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
    let spectrum = tda::compute_spectrum(structure, &ground, request)?;
    Ok(PropertyResult::Excitations(spectrum))
}

/// Compute a molecular sTDA-xTB transition response.
pub fn compute_transition_response(
    structure: &Structure,
    request: TransitionResponseRequest,
) -> Result<PropertyResult> {
    validate_response_request(structure, &request)?;
    let ground = ground::compute_ground_state(structure)?;
    let response = tda::compute_transition_response(structure, &ground, request)?;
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
    let response = tda::compute_transition_response(structure, &ground, request)?;
    Ok(PropertyResult::TransitionResponse(response))
}

/// Compute STDA excitations from an already converged g-xTB single point.
///
/// This consumes the calculator-owned q-vSZP basis and the returned MO
/// coefficients, energies, occupations, and spin channels directly. It never
/// substitutes the standalone sTDA-xTB ground-state model.
pub fn compute_gxtb_spectrum(
    structure: &Structure,
    calculator: &XtbCalculator,
    ground_state: &SinglePointResult,
    request: ExcitationRequest,
) -> Result<PropertyResult> {
    validate_gxtb_request(structure, request)?;
    let ground = gxtb::ground_state_from_gxtb(structure, calculator, ground_state, request.method)?;
    let spectrum = tda::compute_spectrum(structure, &ground, request)?;
    Ok(PropertyResult::Excitations(spectrum))
}

/// Compute the source-derived molecular g-xTB Tamm-Dancoff spectrum.
///
/// This route is deliberately distinct from [`compute_gxtb_spectrum`], which
/// evaluates the legacy sTDA-xTB interaction kernel on g-xTB orbitals. The
/// implementation is enabled only after the complete released g-xTB response
/// owner inventory has been pinned by equation-level tests.
pub fn compute_gxtb_tda_spectrum(
    structure: &Structure,
    calculator: &XtbCalculator,
    ground_state: &SinglePointResult,
    request: ExcitationRequest,
) -> Result<PropertyResult> {
    validate_gxtb_tda_request(structure, calculator, ground_state, request)?;
    Err(Error::UnsupportedProperty(
        "g-xTB TDA response kernel is not enabled until its source-derived owner inventory is complete"
            .to_string(),
    ))
}

/// Compute the checked-in std2 `-wB97MV` XsTDA spectrum on an accepted g-xTB state.
///
/// The source-derived response is kept distinct from both the legacy
/// [`compute_gxtb_spectrum`] interaction and the incomplete native
/// [`compute_gxtb_tda_spectrum`] route. It never falls back to either method.
pub fn compute_gxtb_xstda_spectrum(
    structure: &Structure,
    calculator: &XtbCalculator,
    ground_state: &SinglePointResult,
    request: ExcitationRequest,
) -> Result<PropertyResult> {
    compute_gxtb_xstda_spectrum_profiled(structure, calculator, ground_state, request)
        .map(|(result, _)| result)
}

/// Compute XsTDA/g-xTB while reporting timings for its literal source stages.
///
/// The returned spectrum is bit-for-bit the normal
/// [`compute_gxtb_xstda_spectrum`] result because both APIs share this single
/// implementation.
pub fn compute_gxtb_xstda_spectrum_profiled(
    structure: &Structure,
    calculator: &XtbCalculator,
    ground_state: &SinglePointResult,
    request: ExcitationRequest,
) -> Result<(PropertyResult, XsTdaGxtbTimings)> {
    validate_gxtb_xstda_request(structure, calculator, ground_state, request)?;
    let import_started = Instant::now();
    let ground = gxtb::ground_state_from_gxtb(structure, calculator, ground_state, request.method)?;
    let ground_import = import_started.elapsed();
    let (spectrum, mut timings) =
        xstda_gxtb::compute_spectrum_profiled(structure, &ground, request)?;
    timings.ground_import = ground_import;
    Ok((PropertyResult::Excitations(spectrum), timings))
}

/// Compute STDA transition response from an already converged g-xTB single point.
pub fn compute_gxtb_transition_response(
    structure: &Structure,
    calculator: &XtbCalculator,
    ground_state: &SinglePointResult,
    request: TransitionResponseRequest,
) -> Result<PropertyResult> {
    validate_gxtb_response_request(structure, &request)?;
    let ground = gxtb::ground_state_from_gxtb(
        structure,
        calculator,
        ground_state,
        ExcitationMethod::StdaGxtb,
    )?;
    let response = tda::compute_transition_response(structure, &ground, request)?;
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
    structure: &Structure,
    calculator: &XtbCalculator,
    ground_state: &SinglePointResult,
    request: ExcitationRequest,
) -> Result<()> {
    validate_strict_gxtb_response_request(
        structure,
        calculator,
        ground_state,
        request,
        ExcitationMethod::GxtbTda,
        "g-xTB TDA",
    )
}

fn validate_gxtb_xstda_request(
    structure: &Structure,
    calculator: &XtbCalculator,
    ground_state: &SinglePointResult,
    request: ExcitationRequest,
) -> Result<()> {
    validate_strict_gxtb_response_request(
        structure,
        calculator,
        ground_state,
        request,
        ExcitationMethod::XsTdaGxtb,
        "std2 -wB97MV XsTDA/g-xTB",
    )
}

fn validate_strict_gxtb_response_request(
    structure: &Structure,
    calculator: &XtbCalculator,
    ground_state: &SinglePointResult,
    request: ExcitationRequest,
    expected_method: ExcitationMethod,
    label: &str,
) -> Result<()> {
    if request.method != expected_method {
        return Err(Error::UnsupportedProperty(format!(
            "{label} spectrum cannot compute {:?}",
            request.method
        )));
    }
    if request.nstates == 0 {
        return Err(Error::InvalidInput(format!(
            "{label} request must ask for at least one state"
        )));
    }
    if calculator.method != "g-xTB" || !calculator.h0.is_gxtb() {
        return Err(Error::UnsupportedProperty(format!(
            "{label} requires an exact g-xTB calculator boundary, got {}",
            calculator.method
        )));
    }
    if structure.periodic != PeriodicBoundary::None {
        return Err(Error::UnsupportedProperty(format!(
            "{label} currently supports finite molecules only"
        )));
    }
    if !structure.total_charge.is_finite() || structure.total_charge.fract().abs() > 1.0e-8 {
        return Err(Error::UnsupportedProperty(format!(
            "{label} currently requires a finite integral total charge"
        )));
    }
    if structure.num_unpaired != 0
        || ground_state.wfn.nspin != 1
        || !ground_state.wfn.nuhf.is_finite()
        || ground_state.wfn.nuhf.abs() > 1.0e-8
    {
        return Err(Error::UnsupportedProperty(format!(
            "{label} currently supports restricted closed-shell states only"
        )));
    }
    if calculator.solvation_model_type.is_some() || calculator.solvation_model_label.is_some() {
        return Err(Error::UnsupportedProperty(format!(
            "{label} does not include a solvation response kernel"
        )));
    }
    if !calculator.interactions.is_empty() {
        return Err(Error::UnsupportedProperty(format!(
            "{label} does not include calculator-owned interaction response kernels"
        )));
    }
    if !ground_state.converged {
        return Err(Error::Convergence(format!(
            "{label} requires a converged g-xTB single point"
        )));
    }

    let occupation = ground_state.wfn.logical_occupation(0).ok_or_else(|| {
        Error::InvalidInput(format!(
            "{label} restricted wavefunction is missing occupations"
        ))
    })?;
    if occupation.iter().any(|&value| {
        !value.is_finite()
            || !(0.0..=2.0).contains(&value)
            || !(value.abs() <= INTEGER_OCCUPATION_TOLERANCE
                || (2.0 - value).abs() <= INTEGER_OCCUPATION_TOLERANCE)
    }) {
        return Err(Error::UnsupportedProperty(format!(
            "{label} requires restricted 0/2 occupations within {INTEGER_OCCUPATION_TOLERANCE:e}"
        )));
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
    use tb::calculator::{Calculator, SinglePointResult};
    use tb::container::InteractionType;
    use tb::results::Results;
    use tb::solvation::Solvent;
    use tb::wavefunction::Wavefunction;
    use tb::xtb::calculator::XtbCalculator;
    use tb::xtb::singlepoint::{
        xtb_gxtb_fixed_density_full_ledger, xtb_gxtb_fixed_density_full_ledger_from_density,
        AccuracySettings,
    };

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

    fn synthetic_gxtb_result(
        calculator: &XtbCalculator,
        structure: &Structure,
    ) -> SinglePointResult {
        let mut wfn = Wavefunction::new(&calculator.basis, structure).unwrap();
        wfn.initialize_occupation(structure.nelectrons(), 1);
        SinglePointResult {
            energy: -1.0,
            classical_energy: 0.0,
            scf_energy: -1.0,
            wfn,
            results: Results::new(structure.natoms),
            converged: true,
            iterations: 1,
        }
    }

    fn gxtb_tda_request() -> ExcitationRequest {
        ExcitationRequest {
            method: ExcitationMethod::GxtbTda,
            nstates: 1,
            include_transition_vectors: false,
        }
    }

    fn xstda_gxtb_request() -> ExcitationRequest {
        ExcitationRequest {
            method: ExcitationMethod::XsTdaGxtb,
            nstates: 1,
            include_transition_vectors: false,
        }
    }

    #[test]
    fn xstda_wb97mv_constants_are_distinct_from_gxtb_ground_mfx() {
        let parameters = xstda_gxtb::STD2_WB97MV;
        assert_eq!(parameters.alpha_sr, 0.15_f32);
        assert_eq!(parameters.omega, 0.30);
        assert_eq!(parameters.beta_lr, 0.85_f32);
        assert!(parameters.rsh_sub);
        assert!(!parameters.k_shift);
        assert_eq!(parameters.screening_ax, 0.51);
        assert_eq!(parameters.screening_alpha, 4.51);
        assert_eq!(parameters.screening_beta, 8.0);

        let gxtb_ground = tb::xtb::gxtb_exchange::GxtbMfxKernelParameters::gxtb_2025_defaults();
        assert_eq!(gxtb_ground.fock_exchange_fraction, 0.15);
        assert_eq!(gxtb_ground.range_separation, 0.20);
        assert_ne!(parameters.omega, gxtb_ground.range_separation);
    }

    #[test]
    fn xstda_gxtb_scope_uses_the_strict_molecular_response_boundary() {
        let structure = hydrogen_pair();
        let calculator = XtbCalculator::gxtb(&structure).unwrap();
        let result = synthetic_gxtb_result(&calculator, &structure);
        validate_gxtb_xstda_request(&structure, &calculator, &result, xstda_gxtb_request())
            .unwrap();

        let wrong_method = ExcitationRequest {
            method: ExcitationMethod::StdaGxtb,
            ..xstda_gxtb_request()
        };
        assert!(matches!(
            validate_gxtb_xstda_request(&structure, &calculator, &result, wrong_method),
            Err(Error::UnsupportedProperty(_))
        ));

        let no_states = ExcitationRequest {
            nstates: 0,
            ..xstda_gxtb_request()
        };
        assert!(matches!(
            validate_gxtb_xstda_request(&structure, &calculator, &result, no_states),
            Err(Error::InvalidInput(_))
        ));

        let mut unconverged = synthetic_gxtb_result(&calculator, &structure);
        unconverged.converged = false;
        assert!(matches!(
            validate_gxtb_xstda_request(
                &structure,
                &calculator,
                &unconverged,
                xstda_gxtb_request(),
            ),
            Err(Error::Convergence(_))
        ));

        let mut fractional = synthetic_gxtb_result(&calculator, &structure);
        fractional.wfn.focc[0][0] = 0.75;
        assert!(matches!(
            validate_gxtb_xstda_request(&structure, &calculator, &fractional, xstda_gxtb_request(),),
            Err(Error::UnsupportedProperty(_))
        ));

        let mut near_integer_fractional = synthetic_gxtb_result(&calculator, &structure);
        near_integer_fractional.wfn.focc[0][0] = 1.995;
        near_integer_fractional.wfn.focc[0][1] = 0.005;
        assert!(matches!(
            validate_gxtb_xstda_request(
                &structure,
                &calculator,
                &near_integer_fractional,
                xstda_gxtb_request(),
            ),
            Err(Error::UnsupportedProperty(_))
        ));
    }

    #[test]
    fn gxtb_tda_scope_accepts_only_vacuum_closed_shell_integer_occupation_molecules() {
        let structure = hydrogen_pair();
        let calculator = XtbCalculator::gxtb(&structure).unwrap();
        let result = synthetic_gxtb_result(&calculator, &structure);
        validate_gxtb_tda_request(&structure, &calculator, &result, gxtb_tda_request()).unwrap();

        let legacy = ExcitationRequest {
            method: ExcitationMethod::StdaGxtb,
            ..gxtb_tda_request()
        };
        assert!(matches!(
            validate_gxtb_tda_request(&structure, &calculator, &result, legacy),
            Err(Error::UnsupportedProperty(_))
        ));

        let mut periodic = structure.clone().with_lattice(
            Lattice::new(Matrix3::new(20.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 20.0)),
            PeriodicBoundary::Bulk,
        );
        let periodic_calculator = XtbCalculator::gxtb(&periodic).unwrap();
        let periodic_result = synthetic_gxtb_result(&periodic_calculator, &periodic);
        assert!(matches!(
            validate_gxtb_tda_request(
                &periodic,
                &periodic_calculator,
                &periodic_result,
                gxtb_tda_request(),
            ),
            Err(Error::UnsupportedProperty(_))
        ));

        periodic.periodic = PeriodicBoundary::None;
        periodic.lattice = None;
        periodic.num_unpaired = 2;
        let open_shell_calculator = XtbCalculator::gxtb(&periodic).unwrap();
        let mut open_shell_result = synthetic_gxtb_result(&open_shell_calculator, &periodic);
        open_shell_result.wfn.nspin = 2;
        open_shell_result.wfn.nuhf = 2.0;
        assert!(matches!(
            validate_gxtb_tda_request(
                &periodic,
                &open_shell_calculator,
                &open_shell_result,
                gxtb_tda_request(),
            ),
            Err(Error::UnsupportedProperty(_))
        ));

        let mut fractional = synthetic_gxtb_result(&calculator, &structure);
        fractional.wfn.focc[0][0] = 0.75;
        assert!(matches!(
            validate_gxtb_tda_request(&structure, &calculator, &fractional, gxtb_tda_request(),),
            Err(Error::UnsupportedProperty(_))
        ));

        let mut near_integer_fractional = synthetic_gxtb_result(&calculator, &structure);
        near_integer_fractional.wfn.focc[0][0] = 1.995;
        near_integer_fractional.wfn.focc[0][1] = 0.005;
        assert!(matches!(
            validate_gxtb_tda_request(
                &structure,
                &calculator,
                &near_integer_fractional,
                gxtb_tda_request(),
            ),
            Err(Error::UnsupportedProperty(_))
        ));

        let solvated = XtbCalculator::gxtb(&structure)
            .unwrap()
            .with_shift_solvation(Solvent::water())
            .unwrap();
        assert!(matches!(
            validate_gxtb_tda_request(&structure, &solvated, &result, gxtb_tda_request()),
            Err(Error::UnsupportedProperty(_))
        ));

        let interaction_bearing = XtbCalculator::gxtb(&structure)
            .unwrap()
            .with_interaction(Box::new(DummyInteraction));
        assert!(matches!(
            validate_gxtb_tda_request(
                &structure,
                &interaction_bearing,
                &result,
                gxtb_tda_request(),
            ),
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
        let basis = basis::StdaBasis::new(&structure, &params, &q, &cn).unwrap();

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
        let calculator = XtbCalculator::gxtb(&structure).unwrap();
        let single_point = calculator.single_point(&structure, None).unwrap();
        assert!(single_point.converged);

        let PropertyResult::Excitations(spectrum) = compute_gxtb_spectrum(
            &structure,
            &calculator,
            &single_point,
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
            &structure,
            &calculator,
            &single_point,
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
        let calculator = XtbCalculator::gxtb(&structure).unwrap();
        let single_point = calculator.single_point(&structure, None).unwrap();
        let accepted = xtb_gxtb_fixed_density_full_ledger(
            &structure,
            &calculator,
            &single_point.wfn,
            AccuracySettings::default(),
        )
        .unwrap();
        let rebuilt = xtb_gxtb_fixed_density_full_ledger_from_density(
            &structure,
            &calculator,
            single_point.wfn.density[0].view(),
            AccuracySettings::default(),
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
