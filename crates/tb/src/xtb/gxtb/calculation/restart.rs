//! Common-reference SCF seeds for derivative and force workflows.
use super::{ElectronicState, Error, GxtbCalculation, Result};
#[cfg(feature = "webgpu")]
use ndarray::{Array1, Array2};

#[derive(Clone)]
pub(super) enum IndependentState {
    Host(ElectronicState),
    #[cfg(feature = "webgpu")]
    Device {
        density: crate::fields::ResidentDensity,
        populations: PopulationSeed,
    },
}

impl IndependentState {
    /// Seed private work without copying any device matrix through the host.
    pub(super) fn install_initial_state(self, target: &mut GxtbCalculation) {
        match self {
            Self::Host(state) => {
                target.state = std::sync::OnceLock::from(state);
            }
            #[cfg(feature = "webgpu")]
            Self::Device {
                density,
                populations,
            } => {
                target.state = std::sync::OnceLock::from(
                    populations.initial_state(&target.system.basis, &target.system.structure),
                );
                target.independent_reference = Some(Self::Device {
                    density,
                    populations,
                });
                target.independent_restore = true;
            }
        }
    }
}

/// Linear-size metadata used by the existing resident SCF bootstrap.
#[cfg(feature = "webgpu")]
#[derive(Clone)]
pub(super) struct PopulationSeed {
    kt: f64,
    nocc: f64,
    nuhf: f64,
    nspin: usize,
    nel: Vec<f64>,
    n0at: Vec<f64>,
    n0sh: Vec<f64>,
    emo: Vec<Array1<f64>>,
    focc: Vec<Array1<f64>>,
    qat: Vec<Array1<f64>>,
    qsh: Vec<Array1<f64>>,
    dpat: Vec<Array2<f64>>,
    qpat: Vec<Array2<f64>>,
}

#[cfg(feature = "webgpu")]
impl PopulationSeed {
    fn capture(state: &ElectronicState) -> Self {
        Self {
            kt: state.kt,
            nocc: state.nocc,
            nuhf: state.nuhf,
            nspin: state.nspin,
            nel: state.nel.clone(),
            n0at: state.n0at.clone(),
            n0sh: state.n0sh.clone(),
            emo: state.emo.clone(),
            focc: state.focc.clone(),
            qat: state.qat.clone(),
            qsh: state.qsh.clone(),
            dpat: state.dpat.clone(),
            qpat: state.qpat.clone(),
        }
    }

    /// Allocate the private destination matrices once. Their contents remain
    /// placeholders until SCF publication; the restart consumes device density.
    fn initial_state(
        &self,
        basis: &crate::basis::BasisSet,
        structure: &mctc::io::Structure,
    ) -> ElectronicState {
        let nao = basis.size();
        ElectronicState::from_loaded_channels(
            basis,
            structure,
            self.kt,
            self.nocc,
            self.nuhf,
            self.nspin,
            self.nel.clone(),
            self.n0at.clone(),
            self.n0sh.clone(),
            (0..self.nspin).map(|_| Array2::zeros((nao, nao))).collect(),
            (0..self.nspin).map(|_| Array2::eye(nao)).collect(),
            self.emo.clone(),
            self.focc.clone(),
            self.qat.clone(),
            self.qsh.clone(),
            self.dpat.clone(),
            self.qpat.clone(),
        )
    }

    fn restore(&self, state: &mut ElectronicState) -> Result<()> {
        if state.nspin != self.nspin
            || state.n0at.len() != self.n0at.len()
            || state.n0sh.len() != self.n0sh.len()
        {
            return Err(Error::InvalidInput(
                "independent g-xTB seed changed its electronic layout".into(),
            ));
        }
        state.kt = self.kt;
        state.nocc = self.nocc;
        state.nuhf = self.nuhf;
        state.nel.clone_from(&self.nel);
        state.n0at.clone_from(&self.n0at);
        state.n0sh.clone_from(&self.n0sh);
        copy_channels(&mut state.emo, &self.emo);
        copy_channels(&mut state.focc, &self.focc);
        copy_channels(&mut state.qat, &self.qat);
        copy_channels(&mut state.qsh, &self.qsh);
        copy_channels(&mut state.dpat, &self.dpat);
        copy_channels(&mut state.qpat, &self.qpat);
        Ok(())
    }
}

#[cfg(feature = "webgpu")]
fn copy_channels<D: ndarray::Dimension>(
    target: &mut Vec<ndarray::Array<f64, D>>,
    source: &[ndarray::Array<f64, D>],
) {
    if target.len() != source.len()
        || target
            .iter()
            .zip(source)
            .any(|(a, b)| a.raw_dim() != b.raw_dim())
    {
        *target = source.to_vec();
    } else {
        for (target, source) in target.iter_mut().zip(source) {
            target.assign(source);
        }
    }
}

/// Electronic guess for another image with the same model and orbital layout.
#[derive(Clone)]
pub struct GxtbImageRestart(ImageDensity);

#[derive(Clone)]
enum ImageDensity {
    Host(Vec<ndarray::Array2<f64>>),
    #[cfg(feature = "webgpu")]
    Gamma(IndependentState),
    Sampled(Vec<super::super::exchange::bloch::Matrix>),
}

impl GxtbCalculation {
    /// Copy the accepted density. Resident Gamma matrices stay on the device.
    pub fn image_restart(&self) -> Result<GxtbImageRestart> {
        let density = if let Some(periodic) = &self.periodic {
            ImageDensity::Sampled(periodic.image_density()?.to_vec())
        } else {
            if self.last_total_energy().is_none() {
                return Err(Error::InvalidInput(
                    "an image restart requires a converged g-xTB state".into(),
                ));
            }
            #[cfg(feature = "webgpu")]
            if let Some(state) = self.resident_reference()? {
                return Ok(GxtbImageRestart(ImageDensity::Gamma(state)));
            }
            let state = self.state()?.ok_or_else(|| Error::InvalidInput("no accepted g-xTB image state".into()))?;
            ImageDensity::Host(state.density.clone())
        };
        Ok(GxtbImageRestart(density))
    }

    /// Install an image guess after preparing the target geometry.
    pub fn start_image(&mut self, seed: GxtbImageRestart, moments: Option<&[f64]>) -> Result<()> {
        match (seed.0, &mut self.periodic) {
            (ImageDensity::Sampled(blocks), Some(periodic)) => periodic.start_image(blocks),
            (ImageDensity::Host(density), None) => self.set_initial_density(&density, moments),
            #[cfg(feature = "webgpu")]
            (
                ImageDensity::Gamma(IndependentState::Device {
                    density,
                    populations,
                }),
                None,
            ) => {
                if density.nao != self.basis().nao() {
                    return Err(Error::InvalidInput(
                        "image density has a different AO count".into(),
                    ));
                }
                self.reset_state();
                self.independent_reference = Some(IndependentState::Device {
                    density,
                    populations,
                });
                self.restore_independent_evaluation_state()
            }
            _ => Err(Error::InvalidInput("g-xTB image sampling changed".into())),
        }
    }

    /// Save one converged common SCF seed for independent geometry evaluations.
    ///
    /// A resident solve copies its density on the owning device and retains only
    /// linear-size host populations. This does not publish orbital matrices.
    /// CPU solves retain one host state and reuse its destination allocations.
    /// The caller must have completed a converged energy or gradient evaluation.
    pub fn begin_independent_evaluations(&mut self) -> Result<()> {
        self.end_independent_evaluations();
        self.require_gamma_state()?;
        if self.last_total_energy().is_none() {
            return Err(Error::InvalidInput(
                "independent g-xTB evaluations require a converged reference".into(),
            ));
        }
        self.independent_reference = Some(
            self.capture_independent_state()?
                .ok_or_else(|| Error::InvalidInput("g-xTB reference state is empty".into()))?,
        );
        Ok(())
    }

    /// Capture the current guess without publishing resident matrices. A private
    /// derivative session first converges this guess before saving its common seed.
    pub(super) fn capture_independent_state(&self) -> Result<Option<IndependentState>> {
        #[cfg(feature = "webgpu")]
        if let Some(seed) = self.resident_reference()? {
            return Ok(Some(seed));
        }
        Ok(self.state()?.cloned().map(IndependentState::Host))
    }

    #[cfg(feature = "webgpu")]
    fn resident_reference(&self) -> Result<Option<IndependentState>> {
        if let Some(context) = self.work.gxtb_preparation_context() {
            if let Some(density) = context.density_snapshot()? {
                let pending = self
                    .pending_state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let state = self.state.get().or(pending.as_ref()).ok_or_else(|| {
                    Error::InvalidInput("resident g-xTB reference lost its state metadata".into())
                })?;
                return Ok(Some(IndependentState::Device {
                    density,
                    populations: PopulationSeed::capture(state),
                }));
            }
        }
        Ok(None)
    }

    /// Use the common seed for the next energy or gradient evaluation.
    ///
    /// Geometry preparation may occur after this call. The seed is installed
    /// after that preparation and cannot be replaced by the previous displacement.
    /// Existing accepted observables remain readable until the next calculation.
    pub fn restore_independent_evaluation_state(&mut self) -> Result<()> {
        if self.independent_reference.is_none() {
            return Err(Error::InvalidInput(
                "no saved independent g-xTB seed".into(),
            ));
        }
        self.independent_restore = true;
        Ok(())
    }

    /// Release the common seed and cancel any pending independent restart.
    pub fn end_independent_evaluations(&mut self) {
        self.independent_reference = None;
        self.independent_restore = false;
        self.clear_independent_density();
    }

    pub(super) fn clear_independent_density(&self) {
        #[cfg(feature = "webgpu")]
        if let Some(context) = self.work.gxtb_preparation_context() {
            context.clear_independent_density();
        }
    }

    pub(super) fn take_evaluation_state(&mut self) -> Result<(Option<ElectronicState>, bool)> {
        let pending = self
            .pending_state
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        let mut resident_restart = pending.is_some();
        let mut state = self.state.take().or(pending);
        if std::mem::take(&mut self.independent_restore) {
            match self.independent_reference.as_ref().ok_or_else(|| {
                Error::InvalidInput("independent g-xTB seed was invalidated".into())
            })? {
                IndependentState::Host(reference) => {
                    if let Some(state) = state.as_mut() {
                        state.copy_from_compatible(reference);
                    } else {
                        state = Some(reference.clone());
                    }
                    resident_restart = false;
                }
                #[cfg(feature = "webgpu")]
                IndependentState::Device {
                    density,
                    populations,
                } => {
                    if let Some(current) = state.as_mut() {
                        populations.restore(current)?;
                    } else {
                        state = Some(populations.initial_state(&self.system.basis, &self.system.structure));
                    }
                    let context = self.work.gxtb_preparation_context().ok_or_else(|| {
                        Error::InvalidInput("independent g-xTB seed lost its owning device".into())
                    })?;
                    context.install_independent_density(density)?;
                    resident_restart = true;
                }
            }
        }
        Ok((state, resident_restart))
    }
}
