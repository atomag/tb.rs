//! sTDA-xTB excited-state backend.
//!
//! This module is a clean Rust implementation of the molecular closed-shell
//! sTDA-xTB path. It uses typed in-memory wavefunction data and does not route
//! through the legacy `wfn.xtb` file format.

mod basis;
mod ground;
mod parameters;
mod tda;

use mctc::io::{PeriodicBoundary, Structure};

use crate::error::{Error, Result};
use crate::properties::{ExcitationMethod, ExcitationRequest, PropertyResult};

/// Compute a closed-shell molecular sTDA-xTB excitation spectrum.
pub fn compute_spectrum(
    structure: &Structure,
    request: ExcitationRequest,
) -> Result<PropertyResult> {
    validate_request(structure, request)?;
    let ground = ground::compute_ground_state(structure)?;
    let spectrum = tda::compute_spectrum(structure, &ground, request)?;
    Ok(PropertyResult::Excitations(spectrum))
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
    if structure.periodic != PeriodicBoundary::None {
        return Err(Error::UnsupportedProperty(
            "sTDA-xTB is implemented for molecular, non-periodic structures".to_string(),
        ));
    }
    if structure.num_unpaired != 0 {
        return Err(Error::UnsupportedProperty(
            "sTDA-xTB backend currently supports closed-shell systems only".to_string(),
        ));
    }
    if structure.total_charge.fract().abs() > 1.0e-8 {
        return Err(Error::InvalidInput(
            "sTDA-xTB requires an integral total charge".to_string(),
        ));
    }

    let electrons = parameters::total_valence_electrons(structure)?;
    if electrons % 2 != 0 {
        return Err(Error::UnsupportedProperty(format!(
            "sTDA-xTB closed-shell backend got an odd valence electron count ({electrons})"
        )));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Structure};

    #[test]
    fn rejects_open_shell_request() {
        let mut structure = Structure::new(
            vec![Element::O, Element::H],
            vec![[0.0, 0.0, 0.0].into(), [0.0, 0.0, 1.8].into()],
        )
        .unwrap();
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

        assert!(matches!(err, Error::UnsupportedProperty(_)));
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
