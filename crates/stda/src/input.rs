//! Data-only boundary between ground-state preparation and sTDA response.
#![deny(missing_docs)]

use std::borrow::Cow;

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};
use tb::error::{Error, Result};
use tb::properties::{
    ExcitationMethod, ExcitationRequest, ExcitationSpectrum, TransitionResponse,
    TransitionResponseRequest,
};

use crate::basis::StdaBasis;

/// One spatial-orbital channel used by the sTDA response solver.
///
/// Coefficients have shape `(nao, nao)`, with AO rows and MO columns. Energies
/// are in Hartree and occupations count electrons per spatial orbital. Both
/// row-major and column-major ndarray storage are accepted without repacking.
/// A borrowed channel keeps all three caller allocations alive and unchanged.
#[derive(Debug, Clone)]
pub struct StdaOrbitals<'a> {
    pub(crate) coeff: Cow<'a, Array2<Real>>,
    pub(crate) energies_ha: Cow<'a, Array1<Real>>,
    pub(crate) occ: Cow<'a, Array1<Real>>,
}

impl<'a> StdaOrbitals<'a> {
    /// Borrow a coefficient matrix, Hartree energies and logical occupations.
    ///
    /// Shape, finite-value and occupation-range validation occurs when the
    /// channel is installed in [`ResponseInput::new`]. No allocation is made.
    pub fn borrowed(
        coeff: &'a Array2<Real>,
        energies_ha: &'a Array1<Real>,
        occupations: &'a Array1<Real>,
    ) -> Self {
        Self {
            coeff: Cow::Borrowed(coeff),
            energies_ha: Cow::Borrowed(energies_ha),
            occ: Cow::Borrowed(occupations),
        }
    }

    /// Borrow the `(nao, nao)` coefficient matrix in its original layout.
    pub fn coefficients(&self) -> &Array2<Real> {
        &self.coeff
    }

    /// Borrow the `nao` orbital energies, in Hartree.
    pub fn energies_hartree(&self) -> &Array1<Real> {
        &self.energies_ha
    }

    /// Borrow the `nao` logical occupations: restricted `[0, 2]` or spin `[0, 1]`.
    pub fn occupations(&self) -> &Array1<Real> {
        &self.occ
    }

    pub(crate) fn validate(&self, nao: usize, max_occupation: Real) -> Result<()> {
        if self.coeff.dim() != (nao, nao) || self.energies_ha.len() != nao || self.occ.len() != nao
        {
            return Err(Error::InvalidInput(format!(
                "sTDA orbital shapes must be ({nao}, {nao})/{nao}/{nao}"
            )));
        }
        if self.coeff.iter().any(|value| !value.is_finite())
            || self.energies_ha.iter().any(|value| !value.is_finite())
            || self.occ.iter().any(|&value| {
                !value.is_finite() || value < -1.0e-10 || value > max_occupation + 1.0e-10
            })
        {
            return Err(Error::InvalidInput(
                "sTDA orbital input contains non-finite values or invalid occupations".into(),
            ));
        }
        Ok(())
    }
}

/// Restricted or unrestricted logical orbital channels.
#[derive(Debug, Clone)]
pub enum StdaSpinState<'a> {
    /// A restricted closed-shell channel with occupations in `[0, 2]`.
    Closed(StdaOrbitals<'a>),
    /// Distinct alpha and beta orbitals with occupations in `[0, 1]`.
    Open {
        /// Alpha channel; no averaging with the beta coefficients is performed.
        alpha: StdaOrbitals<'a>,
        /// Beta channel in the same AO basis.
        beta: StdaOrbitals<'a>,
        /// Positive number of unpaired electrons, matching the structure.
        nuhf: usize,
    },
}

/// Reusable sTDA response input, independent of a calculation session.
///
/// [`Self::new`] borrows the basis, coefficients, energies, occupations and
/// three electric-dipole integral matrices. Ground-state adapters may own the
/// prepared basis and integrals instead. Restricted raw alpha/beta occupations
/// require one `O(nao)` sum; coefficient matrices remain borrowed.
///
/// The caller must supply a converged state, a basis for the same geometry and
/// AO ordering, and electric-dipole integrals in atomic units about the common
/// molecular origin. Each Cartesian matrix has shape `(nao, nao)`. Atomic
/// positions passed to the solver are in Bohr. This type cannot establish SCF
/// convergence or the physical provenance of externally supplied integrals.
///
/// Response construction allocates its own active-space work arrays. The
/// existing std2-compatible linear-response gauge uses copy-on-write coefficients
/// when rotating a degenerate pair; it never modifies the caller's orbitals.
#[derive(Debug, Clone)]
pub struct ResponseInput<'a> {
    pub(crate) method: ExcitationMethod,
    pub(crate) basis: Cow<'a, StdaBasis>,
    pub(crate) orbitals: StdaSpinState<'a>,
    pub(crate) dipole: Cow<'a, [Array2<Real>; 3]>,
}

impl<'a> ResponseInput<'a> {
    /// Validate and borrow the complete input for an existing sTDA model.
    ///
    /// `StdaXtb` and `StdaGxtb` select their established response models.
    /// This constructor supplies no GFN2-specific response parametrization and
    /// does not implement the distinct `GxtbTda` kernel. Invalid dimensions,
    /// non-finite arrays, out-of-range occupations and zero-UHF open-shell
    /// channels return an error before the response solver is entered.
    pub fn new(
        method: ExcitationMethod,
        basis: &'a StdaBasis,
        orbitals: StdaSpinState<'a>,
        electric_dipoles: &'a [Array2<Real>; 3],
    ) -> Result<Self> {
        let input = Self {
            method,
            basis: Cow::Borrowed(basis),
            orbitals,
            dipole: Cow::Borrowed(electric_dipoles),
        };
        input.validate()?;
        Ok(input)
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if !matches!(
            self.method,
            ExcitationMethod::StdaXtb | ExcitationMethod::StdaGxtb
        ) {
            return Err(Error::UnsupportedProperty(
                "response input requires an established sTDA model".into(),
            ));
        }
        let nao = self.basis.nao();
        if nao == 0 {
            return Err(Error::InvalidInput("sTDA response basis is empty".into()));
        }
        match &self.orbitals {
            StdaSpinState::Closed(orbitals) => orbitals.validate(nao, 2.0)?,
            StdaSpinState::Open { alpha, beta, nuhf } => {
                if *nuhf == 0 {
                    return Err(Error::InvalidInput(
                        "sTDA unrestricted response requires a positive UHF count".into(),
                    ));
                }
                alpha.validate(nao, 1.0)?;
                beta.validate(nao, 1.0)?;
            }
        }
        if self.dipole.iter().any(|matrix| {
            matrix.dim() != (nao, nao) || matrix.iter().any(|value| !value.is_finite())
        }) {
            return Err(Error::InvalidInput(
                "sTDA electric dipoles must be three finite (nao, nao) matrices".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn validate_structure(&self, structure: &Structure) -> Result<()> {
        crate::validate_periodic_cell(structure)?;
        if !structure.total_charge.is_finite() || structure.total_charge.fract().abs() > 1.0e-8 {
            return Err(Error::InvalidInput(
                "sTDA requires a finite integral charge".into(),
            ));
        }
        let nuhf = match &self.orbitals {
            StdaSpinState::Closed(_) => 0,
            StdaSpinState::Open { nuhf, .. } => *nuhf,
        };
        if structure.natoms != self.basis.natoms()
            || !self.basis.matches_elements(structure)
            || structure.elements.len() != structure.natoms
            || structure.positions.len() != structure.natoms
            || structure
                .positions
                .iter()
                .any(|position| position.iter().any(|x| !x.is_finite()))
            || structure.num_unpaired != nuhf
        {
            return Err(Error::InvalidInput(
                "sTDA structure, basis and orbital spin boundary are inconsistent".into(),
            ));
        }
        Ok(())
    }

    /// Solve excitation roots without preparing or modifying a ground state.
    ///
    /// Returns excitation energies in eV and electric transition dipoles in
    /// atomic units. Request/model mismatch, unsupported scope and numerical
    /// failures are returned explicitly. All input allocations are retained.
    pub fn spectrum(
        &self,
        structure: &Structure,
        request: ExcitationRequest,
    ) -> Result<ExcitationSpectrum> {
        self.validate_spectrum_request(&request)?;
        self.prepare(structure)?.spectrum(request)
    }

    /// Solve SOS or linear response using frequencies in eV.
    ///
    /// Polarizability tensors are returned in atomic units. The established
    /// linear-response implementation supports closed-shell inputs only and
    /// reports unsupported open-shell requests and resonances as errors.
    pub fn transition_response(
        &self,
        structure: &Structure,
        request: TransitionResponseRequest,
    ) -> Result<TransitionResponse> {
        self.validate_response_request(&request)?;
        self.prepare(structure)?.transition_response(request)
    }

    /// Prepare geometry products and reusable spectrum/linear-response storage.
    ///
    /// The returned owner borrows this immutable input, snapshots the structure
    /// in Bohr, and reuses its Cartesian overlap and Löwdin factor across calls.
    /// Use its explicit replacement methods when the input or geometry changes.
    pub fn prepare<'input>(
        &'input self,
        structure: &Structure,
    ) -> Result<crate::PreparedResponse<'input, 'a>> {
        crate::PreparedResponse::new(self, structure)
    }

    pub(crate) fn validate_spectrum_request(&self, request: &ExcitationRequest) -> Result<()> {
        if request.nstates == 0 {
            return Err(Error::InvalidInput(
                "sTDA requires at least one root".into(),
            ));
        }
        if request.method != self.method {
            return Err(Error::UnsupportedProperty(format!(
                "sTDA input for {:?} cannot compute {:?}",
                self.method, request.method
            )));
        }
        Ok(())
    }

    pub(crate) fn validate_response_request(
        &self,
        request: &TransitionResponseRequest,
    ) -> Result<()> {
        self.validate_spectrum_request(&ExcitationRequest {
            method: crate::tda::spectrum_method_for_response(request.method),
            nstates: request.nstates,
            include_transition_vectors: false,
        })?;
        if request.frequencies_ev.is_empty()
            || request
                .frequencies_ev
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0 || *v > (f32::MAX as f64).sqrt())
        {
            return Err(Error::InvalidInput(
                "sTDA response requires finite non-negative frequencies in the f32 solver range"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Borrow the prepared response basis and its unchanged AO ordering.
    pub fn basis(&self) -> &StdaBasis {
        &self.basis
    }

    /// Borrow the logical orbital channels.
    pub fn orbitals(&self) -> &StdaSpinState<'a> {
        &self.orbitals
    }

    /// Borrow the three common-origin electric-dipole matrices, in atomic units.
    pub fn electric_dipoles(&self) -> &[Array2<Real>; 3] {
        &self.dipole
    }
}
