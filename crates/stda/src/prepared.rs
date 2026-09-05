//! Reusable response preparation, independent of ground-state calculation sessions.
#![deny(missing_docs)]
use crate::tda::{self, LinearResponseProblem, LinearResponseWorkspace, ResponseGeometry};
use crate::{ResponseInput, StdaSpinState};
use mctc::io::Structure;
use tb::error::{Error, Result};
use tb::properties::{
    ExcitationRequest, ExcitationSpectrum, TransitionResponse, TransitionResponseMethod,
    TransitionResponseRequest,
};

/// Completed preparation/solver operations belonging to one response workspace.
///
/// These counters exclude allocator/driver internals. Matrix scratch bytes count
/// retained factor, pivot and RHS capacity, excluding immutable geometry and results.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ResponseWorkStats {
    /// Cartesian overlap constructions (one per successful geometry preparation).
    pub overlap_builds: u64,
    /// Löwdin decompositions (one per successful geometry preparation).
    pub lowdin_builds: u64,
    /// Successful complete excitation-spectrum builds.
    pub spectrum_builds: u64,
    /// Successful linear-response active-space and A+B/A-B preparations.
    pub linear_builds: u64,
    /// Completed inversions of a prepared A-B matrix.
    pub inverse_builds: u64,
    /// Completed frequency-dependent packed matrix factorizations.
    pub factorizations: u64,
    /// Growth/replacement allocations for factor, pivot and RHS scratch arrays.
    pub scratch_allocations: u64,
    /// Retained factor, pivot and RHS scratch capacity in bytes.
    pub scratch_bytes: usize,
    /// Retained A+B, A-B or A-B inverse capacity, excluding scratch and dipoles.
    pub packed_matrix_bytes: usize,
    /// Explicit input/geometry replacements invalidating electronic products.
    pub electronic_invalidations: u64,
}

/// Prepared response calculations borrowing immutable orbitals and integrals.
///
/// The structure snapshot owns O(natoms) metadata in Bohr. Cartesian response
/// overlap, its Löwdin factor and interaction kernels are built once. The cache
/// retains at most one spectrum and one linear-response active space; requesting
/// new root counts replaces these entries. Different frequencies reuse A+B/A-B,
/// the A-B inverse, and factor/pivot/RHS capacity. The original A-B storage is
/// released after inversion. The static tensor and eight dynamic 3x3 tensors
/// are cached by their actual f32 frequency operator; new frequencies are
/// factorized in reusable storage. Replacing electronic input clears all tensors.
///
/// Input orbitals and dipoles remain borrowed through `ResponseInput`. To change
/// them, call [`Self::replace_input`] or [`Self::replace_geometry`]. Immutable
/// lifetimes prevent unnoticed mutation. Callers remain responsible for associating
/// their input with the correct geometry and a converged ground state.
#[derive(Debug)]
pub struct PreparedResponse<'input, 'data> {
    input: &'input ResponseInput<'data>,
    structure: Structure,
    geometry: ResponseGeometry,
    spectrum: Option<(usize, bool, ExcitationSpectrum)>,
    linear: Option<(usize, LinearResponseProblem)>,
    work: LinearResponseWorkspace,
    stats: ResponseWorkStats,
}

impl<'input, 'data> PreparedResponse<'input, 'data> {
    pub(crate) fn new(input: &'input ResponseInput<'data>, structure: &Structure) -> Result<Self> {
        input.validate()?;
        input.validate_structure(structure)?;
        let geometry = ResponseGeometry::new(input.basis(), structure)?;
        Ok(Self {
            input,
            structure: structure.clone(),
            geometry,
            spectrum: None,
            linear: None,
            work: LinearResponseWorkspace::default(),
            stats: ResponseWorkStats {
                overlap_builds: 1,
                lowdin_builds: 1,
                ..Default::default()
            },
        })
    }

    /// Read counters without allocating, resetting or solving any response.
    pub fn stats(&self) -> ResponseWorkStats {
        ResponseWorkStats {
            inverse_builds: self.work.inversions,
            factorizations: self.work.factorizations,
            scratch_allocations: self.work.allocations,
            scratch_bytes: self.work.retained_bytes(),
            packed_matrix_bytes: self
                .linear
                .as_ref()
                .map_or(0, |(_, p)| p.packed_matrix_bytes()),
            ..self.stats
        }
    }

    /// Borrow the authoritative response geometry in Bohr.
    pub fn structure(&self) -> &Structure {
        &self.structure
    }

    /// Replace electronic inputs for the same geometry.
    ///
    /// Identical AO functions retain the geometry products. Changed AO functions
    /// trigger a fresh Cartesian overlap and Löwdin factor. State-dependent caches
    /// are invalidated; reusable solver storage is retained. Validation/preparation
    /// errors leave the previous input and caches intact. Convergence is supplied
    /// by the input's provider and cannot be inferred from orbital arrays alone.
    pub fn replace_input(&mut self, input: &'input ResponseInput<'data>) -> Result<()> {
        input.validate()?;
        input.validate_structure(&self.structure)?;
        if std::ptr::eq(input, self.input) {
            return Ok(());
        }
        let geometry = if self.input.basis().same_functions(input.basis()) {
            None
        } else {
            Some(ResponseGeometry::new(input.basis(), &self.structure)?)
        };
        if let Some(geometry) = geometry {
            self.geometry = geometry;
            self.stats.overlap_builds += 1;
            self.stats.lowdin_builds += 1;
        }
        self.input = input;
        self.invalidate_electronic();
        Ok(())
    }

    /// Atomically replace geometry and its matching immutable response input.
    ///
    /// This operation rebuilds geometry products even for equal coordinates.
    /// The new basis, orbitals and dipoles must use the new atom/AO ordering.
    /// Errors leave the previous prepared response usable. The numerical scratch
    /// allocations survive successful replacement and resize lazily when needed.
    pub fn replace_geometry(
        &mut self,
        input: &'input ResponseInput<'data>,
        structure: &Structure,
    ) -> Result<()> {
        input.validate()?;
        input.validate_structure(structure)?;
        let geometry = ResponseGeometry::new(input.basis(), structure)?;
        self.structure = structure.clone();
        self.geometry = geometry;
        self.input = input;
        self.stats.overlap_builds += 1;
        self.stats.lowdin_builds += 1;
        self.invalidate_electronic();
        Ok(())
    }

    fn invalidate_electronic(&mut self) {
        self.spectrum = None;
        self.linear = None;
        self.stats.electronic_invalidations += 1;
    }

    fn ensure_spectrum(&mut self, request: ExcitationRequest) -> Result<()> {
        self.input.validate_spectrum_request(&request)?;
        let reusable = self.spectrum.as_ref().is_some_and(|(roots, vectors, _)| {
            *roots == request.nstates && (!request.include_transition_vectors || *vectors)
        });
        if !reusable {
            let spectrum = tda::compute_spectrum_prepared(
                &self.structure,
                self.input,
                request,
                &self.geometry,
            )?;
            self.spectrum = Some((
                request.nstates,
                request.include_transition_vectors,
                spectrum,
            ));
            self.stats.spectrum_builds += 1;
        }
        Ok(())
    }

    /// Return excitation energies in eV and electric transition moments in atomic units.
    ///
    /// Identical requests reuse the prepared spectrum. The returned value owns
    /// its result arrays; input matrices and cached results remain unchanged.
    pub fn spectrum(&mut self, request: ExcitationRequest) -> Result<ExcitationSpectrum> {
        self.ensure_spectrum(request)?;
        let mut result = self
            .spectrum
            .as_ref()
            .expect("spectrum preparation succeeded")
            .2
            .clone();
        if !request.include_transition_vectors {
            for state in &mut result.states {
                state.dominant_transitions.clear();
            }
        }
        Ok(result)
    }

    /// Return SOS/linear-response tensors in atomic units for frequencies in eV.
    ///
    /// SOS directly borrows a cached spectrum, including a spectrum prepared by
    /// [`Self::spectrum`]. Linear response reuses geometry, active-space matrices,
    /// A-B inversion and scratch storage. Nonfinite inputs and singular solves
    /// return errors; the supported linear-response scope is closed-shell only.
    pub fn transition_response(
        &mut self,
        request: TransitionResponseRequest,
    ) -> Result<TransitionResponse> {
        self.input.validate_response_request(&request)?;
        let method = tda::spectrum_method_for_response(request.method);
        let tensors_au = match request.method {
            TransitionResponseMethod::StdaXtbSos | TransitionResponseMethod::StdaGxtbSos => {
                self.ensure_spectrum(ExcitationRequest {
                    method,
                    nstates: request.nstates,
                    include_transition_vectors: false,
                })?;
                let spectrum = &self
                    .spectrum
                    .as_ref()
                    .expect("SOS spectrum preparation succeeded")
                    .2;
                request
                    .frequencies_ev
                    .iter()
                    .map(|&f| tda::sos_response_tensor(spectrum, f))
                    .collect::<Result<Vec<_>>>()?
            }
            TransitionResponseMethod::StdaXtbLinearResponse
            | TransitionResponseMethod::StdaGxtbLinearResponse => {
                if !matches!(self.input.orbitals(), StdaSpinState::Closed(_)) {
                    return Err(Error::UnsupportedProperty(
                        "sTDA linear response supports closed-shell inputs only".into(),
                    ));
                }
                if !self
                    .linear
                    .as_ref()
                    .is_some_and(|(roots, _)| *roots == request.nstates)
                {
                    let problem = LinearResponseProblem::new(
                        &self.structure,
                        self.input,
                        request.nstates,
                        &self.geometry,
                    )?;
                    self.linear = Some((request.nstates, problem));
                    self.stats.linear_builds += 1;
                }
                self.linear
                    .as_mut()
                    .expect("linear response preparation succeeded")
                    .1
                    .tensors(&request.frequencies_ev, &mut self.work)?
            }
        };
        Ok(TransitionResponse {
            method: request.method,
            frequencies_ev: request.frequencies_ev,
            tensors_au,
            nstates: request.nstates,
        })
    }
}
