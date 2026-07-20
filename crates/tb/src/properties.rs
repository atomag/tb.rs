//! Optional response and analysis property contracts.
//!
//! These types describe properties that are not part of the ordinary
//! ground-state single-point path. Calculators opt in through explicit
//! capability flags and fail loudly for unsupported requests.

use dftd4::charges::solve_eeq_charges;
use dftd4::model::{D4Model, D4QMod};
use dftd4::ncoord::get_coordination_number_d4;
use mctc::env::Real;
use mctc::io::Structure;

use crate::error::{Error, Result};

const D4_CN_CUTOFF: Real = 30.0;

/// Optional property capabilities advertised by a calculator.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PropertyCapabilities {
    /// D4 reference atomic static polarizabilities can be computed.
    pub atomic_d4_reference_polarizability: bool,
    /// Molecular polarizability can be computed by finite-field dipoles.
    pub finite_field_molecular_polarizability: bool,
    /// Electronic excited-state spectrum can be computed.
    pub excitations: bool,
    /// Frequency-dependent transition response can be computed.
    pub transition_response: bool,
}

/// Optional property request.
#[derive(Debug, Clone, PartialEq)]
pub enum PropertyRequest {
    /// Molecular static polarizability tensor.
    MolecularPolarizability(PolarizabilityRequest),
    /// Per-atom static polarizabilities from a named model.
    AtomicPolarizabilities(AtomicPolarizabilityMethod),
    /// Electronic excitation spectrum.
    Excitations(ExcitationRequest),
    /// Frequency-dependent transition response.
    TransitionResponse(TransitionResponseRequest),
}

/// Optional property result.
#[derive(Debug, Clone, PartialEq)]
pub enum PropertyResult {
    /// Molecular static polarizability tensor.
    MolecularPolarizability(MolecularPolarizability),
    /// Per-atom static polarizabilities.
    AtomicPolarizabilities(AtomicPolarizabilities),
    /// Electronic excitation spectrum.
    Excitations(ExcitationSpectrum),
    /// Frequency-dependent transition response.
    TransitionResponse(TransitionResponse),
}

/// Molecular polarizability request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolarizabilityRequest {
    /// Requested molecular polarizability method.
    pub method: PolarizabilityMethod,
}

/// Molecular polarizability method.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PolarizabilityMethod {
    /// Central finite difference of the molecular dipole under +/- field.
    FiniteFieldDipole { field_au: Real },
}

/// Atomic polarizability method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomicPolarizabilityMethod {
    /// D4 reference static polarizabilities, weighted by CN and charge.
    D4Reference,
}

/// Per-atom static polarizabilities.
#[derive(Debug, Clone, PartialEq)]
pub struct AtomicPolarizabilities {
    /// Values in atomic units, ordered like the input atoms.
    pub values_au: Vec<Real>,
    /// Source model.
    pub method: AtomicPolarizabilityMethod,
    /// Calculator method that supplied the D4 reference setup.
    pub calculator_method: String,
}

/// Molecular polarizability tensor and invariants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MolecularPolarizability {
    /// Raw tensor in atomic units, alpha_ij = d mu_i / d F_j.
    pub tensor_au: [[Real; 3]; 3],
    /// Isotropic average, trace(alpha) / 3.
    pub isotropic_au: Real,
    /// Rotationally invariant anisotropy from the symmetrized tensor.
    pub anisotropy_au: Real,
    /// Field strength used for finite-field evaluation.
    pub field_au: Real,
    /// Maximum |alpha_ij - alpha_ji| across off-diagonal pairs.
    pub max_asymmetry_au: Real,
}

impl MolecularPolarizability {
    /// Build a molecular polarizability result and derived invariants.
    pub fn from_tensor(tensor_au: [[Real; 3]; 3], field_au: Real) -> Self {
        let isotropic_au = (tensor_au[0][0] + tensor_au[1][1] + tensor_au[2][2]) / 3.0;
        let max_asymmetry_au = max_tensor_asymmetry(tensor_au);
        let sym_xy = 0.5 * (tensor_au[0][1] + tensor_au[1][0]);
        let sym_xz = 0.5 * (tensor_au[0][2] + tensor_au[2][0]);
        let sym_yz = 0.5 * (tensor_au[1][2] + tensor_au[2][1]);
        let anisotropy_au = 0.5_f64.sqrt()
            * ((tensor_au[0][0] - tensor_au[1][1]).powi(2)
                + (tensor_au[1][1] - tensor_au[2][2]).powi(2)
                + (tensor_au[2][2] - tensor_au[0][0]).powi(2)
                + 6.0 * (sym_xy * sym_xy + sym_xz * sym_xz + sym_yz * sym_yz))
                .sqrt();

        Self {
            tensor_au,
            isotropic_au,
            anisotropy_au,
            field_au,
            max_asymmetry_au,
        }
    }
}

/// Excited-state method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExcitationMethod {
    /// Simplified Tamm-Dancoff approximation using xTB ingredients.
    StdaXtb,
    /// Experimental sTDA-xTB response kernel evaluated on a converged g-xTB ground state.
    StdaGxtb,
    /// Source-derived std2 XsTDA response evaluated on a converged g-xTB ground state.
    XsTdaGxtb,
    /// Source-derived Tamm-Dancoff response of the accepted molecular g-xTB state.
    GxtbTda,
    /// Linear-response TD-DFTB.
    TdDftb,
    /// Long-range-corrected linear-response TD-DFTB.
    LongRangeCorrectedTdDftb,
    /// Delta-SCF excited-state construction.
    DeltaScf,
}

/// Frequency-dependent transition-response method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransitionResponseMethod {
    /// Sum-over-states response from sTDA-xTB excitation energies and length-gauge dipoles.
    StdaXtbSos,
    /// Real undamped sTD-DFT linear response using sTDA-xTB ingredients.
    StdaXtbLinearResponse,
    /// Experimental sum-over-states response using a converged g-xTB ground state.
    StdaGxtbSos,
    /// Experimental real undamped linear response using a converged g-xTB ground state.
    StdaGxtbLinearResponse,
}

/// Excited-state request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExcitationRequest {
    /// Requested excited-state method.
    pub method: ExcitationMethod,
    /// Number of requested states.
    pub nstates: usize,
    /// Whether transition-vector details should be retained.
    pub include_transition_vectors: bool,
}

/// Excited-state spectrum.
#[derive(Debug, Clone, PartialEq)]
pub struct ExcitationSpectrum {
    /// Method that produced the states.
    pub method: ExcitationMethod,
    /// Excited states sorted by increasing energy unless the backend says otherwise.
    pub states: Vec<ExcitedState>,
}

/// Frequency-dependent transition-response request.
#[derive(Debug, Clone, PartialEq)]
pub struct TransitionResponseRequest {
    /// Requested response backend.
    pub method: TransitionResponseMethod,
    /// Photon frequencies in eV. Include 0.0 for the static limit.
    pub frequencies_ev: Vec<Real>,
    /// Number of roots or selected transitions used by the response backend.
    pub nstates: usize,
}

/// Frequency-dependent transition-response result.
#[derive(Debug, Clone, PartialEq)]
pub struct TransitionResponse {
    /// Method that produced the response tensors.
    pub method: TransitionResponseMethod,
    /// Frequencies in eV, ordered like `tensors_au`.
    pub frequencies_ev: Vec<Real>,
    /// Polarizability tensor for each requested frequency.
    pub tensors_au: Vec<FrequencyPolarizability>,
    /// Number of roots or selected transitions used by the response backend.
    pub nstates: usize,
}

/// Frequency-dependent molecular polarizability tensor and invariants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrequencyPolarizability {
    /// Photon frequency in eV.
    pub frequency_ev: Real,
    /// Real polarizability tensor in atomic units.
    pub tensor_au: [[Real; 3]; 3],
    /// Isotropic average, trace(alpha) / 3.
    pub isotropic_au: Real,
    /// Maximum |alpha_ij - alpha_ji| across off-diagonal pairs.
    pub max_asymmetry_au: Real,
}

impl FrequencyPolarizability {
    /// Build a frequency-dependent polarizability tensor and derived invariants.
    pub fn from_tensor(frequency_ev: Real, tensor_au: [[Real; 3]; 3]) -> Self {
        let isotropic_au = (tensor_au[0][0] + tensor_au[1][1] + tensor_au[2][2]) / 3.0;
        let max_asymmetry_au = max_tensor_asymmetry(tensor_au);
        Self {
            frequency_ev,
            tensor_au,
            isotropic_au,
            max_asymmetry_au,
        }
    }
}

/// Electronic excited state.
#[derive(Debug, Clone, PartialEq)]
pub struct ExcitedState {
    /// Excitation energy in eV.
    pub energy_ev: Real,
    /// Oscillator strength, if available.
    pub oscillator_strength: Option<Real>,
    /// Transition dipole in atomic units, if available.
    pub transition_dipole_au: Option<[Real; 3]>,
    /// Dominant orbital transitions, if requested and available.
    pub dominant_transitions: Vec<OrbitalTransition>,
}

/// Dominant orbital transition contribution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitalTransition {
    /// Spin channel for unrestricted transitions; absent for restricted transitions.
    pub spin: Option<OrbitalSpin>,
    /// Occupied orbital index.
    pub occupied: usize,
    /// Virtual orbital index.
    pub virtual_orbital: usize,
    /// Signed transition amplitude or backend-specific weight.
    pub weight: Real,
}

/// Spin channel for an unrestricted orbital transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrbitalSpin {
    /// Alpha-spin channel.
    Alpha,
    /// Beta-spin channel.
    Beta,
}

/// Compute D4 reference atomic polarizabilities without constructing C6 matrices.
pub fn d4_reference_atomic_polarizabilities(
    structure: &Structure,
    calculator_method: &str,
) -> Result<AtomicPolarizabilities> {
    let qmod = match calculator_method {
        "GFN2-xTB" => Some(D4QMod::Gfn2),
        "GFN1-xTB" | "IPEA1-xTB" => None,
        method => {
            return Err(Error::UnsupportedProperty(format!(
                "D4 reference atomic polarizabilities are not defined for {method}"
            )));
        }
    };

    let model = D4Model::new(structure, qmod);
    let cn = get_coordination_number_d4(structure, &model, D4_CN_CUTOFF);
    let charges = solve_eeq_charges(structure, &cn, structure.total_charge)
        .ok_or_else(|| Error::Numerical("D4 EEQ charge solve failed".to_string()))?
        .charges;
    let values_au = model.get_polarizabilities(structure, &cn, &charges);

    Ok(AtomicPolarizabilities {
        values_au,
        method: AtomicPolarizabilityMethod::D4Reference,
        calculator_method: calculator_method.to_string(),
    })
}

fn max_tensor_asymmetry(tensor: [[Real; 3]; 3]) -> Real {
    let mut max_value = 0.0;
    for i in 0..3 {
        for j in i + 1..3 {
            let diff = (tensor[i][j] - tensor[j][i]).abs();
            if diff > max_value {
                max_value = diff;
            }
        }
    }
    max_value
}

#[cfg(test)]
mod tests {
    use super::{ExcitationMethod, TransitionResponseMethod};

    #[test]
    fn exposes_explicit_stda_gxtb_method_identities() {
        assert_ne!(ExcitationMethod::StdaGxtb, ExcitationMethod::StdaXtb);
        assert_ne!(ExcitationMethod::GxtbTda, ExcitationMethod::StdaGxtb);
        assert_ne!(ExcitationMethod::XsTdaGxtb, ExcitationMethod::StdaGxtb);
        assert_ne!(ExcitationMethod::XsTdaGxtb, ExcitationMethod::GxtbTda);
        assert_ne!(
            TransitionResponseMethod::StdaGxtbSos,
            TransitionResponseMethod::StdaXtbSos
        );
        assert_ne!(
            TransitionResponseMethod::StdaGxtbLinearResponse,
            TransitionResponseMethod::StdaXtbLinearResponse
        );
    }
}
