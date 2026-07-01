//! sTDA-xTB excited-state backend.
//!
//! This module is a clean Rust implementation of the molecular sTDA-xTB path.
//! It uses typed in-memory wavefunction data and does not route
//! through the legacy `wfn.xtb` file format.

mod basis;
mod geometry;
mod ground;
mod parameters;
mod tda;

use mctc::io::{PeriodicBoundary, Structure};

use tblite::error::{Error, Result};
use tblite::properties::{
    ExcitationMethod, ExcitationRequest, PropertyResult, TransitionResponseMethod,
    TransitionResponseRequest,
};
use tblite::scf::spin::validate_spin_occupation_model;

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

fn validate_response_request(
    structure: &Structure,
    request: &TransitionResponseRequest,
) -> Result<()> {
    match request.method {
        TransitionResponseMethod::StdaXtbSos | TransitionResponseMethod::StdaXtbLinearResponse => {}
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
}
