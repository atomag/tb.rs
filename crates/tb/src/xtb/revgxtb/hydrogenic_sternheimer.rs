//! Exact one-electron, external-AO polarization in a point-Coulomb atom.
//!
//! This opt-in physical prototype solves the Sternheimer equation for the
//! *omitted* p-like response of a hydrogenic 1s orbital. It uses the exact
//! Schrödinger operator H = -∇²/2 - Z/r, with no fitted polarizabilities,
//! learned density tables or uncalibrated long-range truncations.
//!
//! With psi_0 = (Z³/pi)^(1/2) exp(-Z r), E_0 = -Z²/2, define
//! chi_i = r_i * (Z^(-2) + r/(2 Z)) * psi_0.
//! Then (H-E_0) chi_i = r_i psi_0 exactly (Dalgarno-Lewis).
//!
//! Each chi_i is an external p-like mode and is orthogonal to the 1s orbital.
//! The full continuum contribution to *linear static* polarization is thus
//! represented by one analytic response function per Cartesian component.
//! The three response modes are eliminated through the existing variational
//! quadratic model. Molecular/charged multicenter response, spin coupling,
//! nuclear gradients and avoidance of double counting remain separate work.
//!
//! This physical atomic model is independent of the g-xTB parameterization:
//! it cannot be added directly to the existing g-xTB energy for molecules.
use super::{RevGxtbResponse, StableSchurDownfold};
use crate::error::{Error, Result};

/// Exact nonrelativistic response for a one-electron Coulomb atom or ion.
///
/// Only one active electron and one point nucleus at the coordinate origin
/// are supported. The input `Z` is the integer nuclear charge and uses
/// atomic units (electron mass, elementary charge and hbar equal to one).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HydrogenicSternheimer {
    z: f64,
}

fn invalid(message: &str) -> Error {
    Error::InvalidInput(format!("revgxtb hydrogenic external space: {message}"))
}

impl HydrogenicSternheimer {
    /// Construct one-electron Schrödinger Coulomb physics for integer Z=1..103.
    ///
    /// The nonrelativistic approximation has larger physical error for
    /// heavy nuclei; its mathematical response identity remains well defined.
    pub fn new(nuclear_charge: u32) -> Result<Self> {
        if !(1..=103).contains(&nuclear_charge) {
            return Err(invalid("point-nucleus Z must be between 1 and 103"));
        }
        Ok(Self {
            z: nuclear_charge as f64,
        })
    }

    /// Exact hydrogenic ground-state energy, Hartree.
    pub fn ground_energy_hartree(&self) -> f64 {
        -0.5 * self.z * self.z
    }

    /// Squared L2 norm of one unnormalized external Sternheimer orbital.
    ///
    /// ⟨chi_i|chi_j⟩ = 43/(8 Z⁶) delta_ij.
    pub fn external_norm_squared(&self) -> f64 {
        43.0 / (8.0 * self.z.powi(6))
    }

    /// Coulomb-operator coupling ⟨1s|r_i|chi_i⟩ = 9/(4 Z⁴).
    pub fn transition_moment_unnormalized(&self) -> f64 {
        9.0 / (4.0 * self.z.powi(4))
    }

    /// Excitation energy in the normalized response-adapted orbital subspace.
    ///
    /// ⟨u_i|(H-E0)|u_i⟩ = 18 Z²/43, with u_i=chi_i/||chi_i||.
    /// This is a Ritz value for the physical response function; it is
    /// distinct from the hydrogenic 2p spectral gap (3 Z²/8).
    pub fn external_ritz_gap_hartree(&self) -> f64 {
        18.0 * self.z * self.z / 43.0
    }

    /// Exact static polarizability tensor diagonal, Bohr³.
    ///
    /// Alpha_ii = 9/(2 Z⁴). The three eigenvalues are equal because the
    /// Coulomb Hamiltonian is rotationally invariant.
    pub fn static_polarizability_bohr3(&self) -> f64 {
        4.5 / self.z.powi(4)
    }

    /// Prepare the physical 3-mode quadratic orbital-rotation energy in an
    /// external homogeneous *electron potential* +F·r, field in Hartree/Bohr.
    ///
    /// Uses the exact ground orbital and three analytically normalized
    /// external response orbitals. The same H_1s/p and dipole matrix
    /// elements define the scalar, orbital gradient and response Hessian.
    /// No SCF state or external reference data are required.
    pub fn quadratic_under_field(&self, field: [f64; 3]) -> Result<RevGxtbResponse> {
        if field.iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite external electric-field components"));
        }
        let moment = self.transition_moment_unnormalized() / self.external_norm_squared().sqrt();
        let g: Vec<f64> = field.into_iter().map(|f| 2.0 * moment * f).collect();
        let stiffness = 2.0 * self.external_ritz_gap_hartree();
        let h = vec![
            stiffness, 0.0, 0.0, 0.0, stiffness, 0.0, 0.0, 0.0, stiffness,
        ];
        RevGxtbResponse::new(self.ground_energy_hartree(), g, h)
    }

    /// Optionally retain one or two Cartesian directions and eliminate the
    /// remaining stable physical external modes with the Schur complement.
    ///
    /// The recovered eliminated modes give the exact linear-response
    /// minimum of this atomic quadratic energy.
    pub fn downfold_field(
        &self,
        field: [f64; 3],
        retained_axes: &[usize],
    ) -> Result<StableSchurDownfold> {
        self.quadratic_under_field(field)?
            .downfold_stable(retained_axes)
    }

    /// Lowest finite-field energy within the *same* `[1s,chi_x,chi_y,chi_z]`
    /// four-orbital variational subspace, Hartree.
    ///
    /// This evaluates the reduced 2-by-2 active Hamiltonian exactly, avoiding
    /// cancellation for small fields. Higher nonlinear response lies beyond
    /// the static Sternheimer guarantee.
    pub fn finite_field_variational_energy_hartree(&self, field: [f64; 3]) -> Result<f64> {
        Ok(self.ground_energy_hartree() + self.finite_field_relaxation_hartree(field)?)
    }

    /// Finite-field energy difference relative to the unperturbed ground atom.
    /// The shift is calculated directly to avoid subtracting two large total
    /// energies when verifying weak-field second derivatives.
    pub fn finite_field_relaxation_hartree(&self, field: [f64; 3]) -> Result<f64> {
        if field.iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite external electric-field components"));
        }
        let f = field[0].hypot(field[1]).hypot(field[2]);
        let gap = self.external_ritz_gap_hartree();
        let dipole = self.transition_moment_unnormalized() / self.external_norm_squared().sqrt();
        let strength = 2.0 * dipole * f;
        let shift = -strength * strength / (2.0 * (gap.hypot(strength) + gap));
        if !shift.is_finite() {
            return Err(Error::Numerical(
                "revgxtb hydrogenic external space: finite-field energy overflow".into(),
            ));
        }
        Ok(shift)
    }

    /// Exact first-order occupied-orbital change at a displacement from the
    /// nucleus, given an applied field +F·r, in Bohr^(-3/2).
    ///
    /// delta psi = -sum_i F_i chi_i, with
    /// chi_i=(r_i/Z² + r_i r/(2Z)) psi_1s. This unnormalized tangent is
    /// linear in the field and includes continuum response algebraically.
    pub fn first_order_orbital_change(&self, r_bohr: [f64; 3], field: [f64; 3]) -> Result<f64> {
        if r_bohr.iter().chain(field.iter()).any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite position or electric field"));
        }
        let r = r_bohr[0].hypot(r_bohr[1]).hypot(r_bohr[2]);
        let psi_0 = (self.z.powi(3) / std::f64::consts::PI).sqrt() * (-self.z * r).exp();
        let f_dot_r: f64 = r_bohr.iter().zip(field).map(|(&x, f)| x * f).sum();
        let value = -psi_0 * f_dot_r * (1.0 / self.z.powi(2) + r / (2.0 * self.z));
        if !value.is_finite() {
            return Err(Error::Numerical(
                "revgxtb hydrogenic external space: orbital response overflow".into(),
            ));
        }
        Ok(value)
    }
}
