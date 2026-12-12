// Reusable single-point execution state and scratch ownership.

use crate::xtb::gxtb;
#[derive(Debug)]
struct FinalDerivativeOutput {
    gradient: Array2<Real>,
    sigma: Array2<Real>,
    #[cfg(feature = "gxtb-audit")]
    periodic_trace: Vec<GxtbPeriodicDerivativeBoundary>,
}

#[derive(Debug)]
struct CoordinationDerivatives {
    dcndr: Array3<Real>,
    dcnd_l: Array3<Real>,
}

struct ClassicalPreScfOutput {
    energy: Real,
    energies: Array1<Real>,
    gradient: Option<Array2<Real>>,
    sigma: Option<Array2<Real>>,
}

#[derive(Debug, Default)]
pub(crate) struct FinalDerivativeScratch {
    multipole_input: MultipoleInputScratch,
    gradient: Array2<Real>,
    sigma: Array2<Real>,
    d_edcn: Array1<Real>,
    shell_dadr: Array3<Real>,
    shell_dad_l: Array3<Real>,
    lazy_zero_xmat: Array2<Real>,
    final_potential_vao: Array2<Real>,
}

impl FinalDerivativeScratch {
    fn take_gradient_sigma(&mut self, nat: usize) -> (Array2<Real>, Array2<Real>) {
        let mut gradient = std::mem::take(&mut self.gradient);
        if gradient.dim() != (nat, 3) {
            gradient = Array2::zeros((nat, 3));
        } else {
            gradient.fill(0.0);
        }

        let mut sigma = std::mem::take(&mut self.sigma);
        if sigma.dim() != (3, 3) {
            sigma = Array2::zeros((3, 3));
        } else {
            sigma.fill(0.0);
        }

        (gradient, sigma)
    }

    fn take_d_edcn(&mut self, nat: usize) -> Array1<Real> {
        let mut d_edcn = std::mem::take(&mut self.d_edcn);
        if d_edcn.len() != nat {
            d_edcn = Array1::zeros(nat);
        } else {
            d_edcn.fill(0.0);
        }
        d_edcn
    }

    fn cache_d_edcn(&mut self, d_edcn: &Array1<Real>) {
        if self.d_edcn.len() != d_edcn.len() {
            self.d_edcn = Array1::zeros(d_edcn.len());
        }
        self.d_edcn.assign(d_edcn);
    }

    fn cache_gradient_sigma(&mut self, gradient: &Array2<Real>, sigma: &Array2<Real>) {
        if self.gradient.dim() != gradient.dim() {
            self.gradient = Array2::zeros(gradient.dim());
        }
        self.gradient.assign(gradient);

        if self.sigma.dim() != sigma.dim() {
            self.sigma = Array2::zeros(sigma.dim());
        }
        self.sigma.assign(sigma);
    }
}

#[derive(Debug, Default, Clone)]
struct FinalDerivativeTimingSummary {
    total_time: Duration,
    shell_coulomb_time: Duration,
    multipole_coulomb_time: Duration,
    gxtb_aes_time: Duration,
    dispersion_time: Duration,
    interactions_time: Duration,
    dense_exchange_time: Duration,
    route_b_repulsion_time: Duration,
    interaction_list_time: Duration,
    hamiltonian_time: Duration,
    hamiltonian_context_time: Duration,
    acp_time: Duration,
    fused_h0_time: Duration,
    fixed_field_time: Duration,
    anisotropy_time: Duration,
    tb_writer_time: Duration,
    qvszp_time: Duration,
    cn_chain_time: Duration,
}

impl FinalDerivativeTimingSummary {
    fn from_env() -> Option<Self> {
        diagnostic_env_var_os!("TB_DEBUG_FINAL_DERIV_TIMING").map(|_| Self::default())
    }

    fn emit(&self) {
        eprintln!(
            "DBG_FINAL_DERIV_TIMING total_ms={:.3}",
            1_000.0 * self.total_time.as_secs_f64()
        );
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=shell_coulomb total_ms={:.3}",
            1_000.0 * self.shell_coulomb_time.as_secs_f64()
        );
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=multipole_coulomb total_ms={:.3}",
            1_000.0 * self.multipole_coulomb_time.as_secs_f64()
        );
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=gxtb_aes_explicit total_ms={:.3}",
            1_000.0 * self.gxtb_aes_time.as_secs_f64()
        );
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=dispersion total_ms={:.3}",
            1_000.0 * self.dispersion_time.as_secs_f64()
        );
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=interactions total_ms={:.3}",
            1_000.0 * self.interactions_time.as_secs_f64()
        );
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=hamiltonian total_ms={:.3}",
            1_000.0 * self.hamiltonian_time.as_secs_f64()
        );
        for (name, duration) in [
            ("interactions.dense_exchange", self.dense_exchange_time),
            (
                "interactions.route_b_repulsion",
                self.route_b_repulsion_time,
            ),
            ("interactions.list", self.interaction_list_time),
        ] {
            eprintln!(
                "DBG_FINAL_DERIV_BUCKET name={name} total_ms={:.3}",
                1_000.0 * duration.as_secs_f64()
            );
        }
        for (name, duration) in [
            ("hamiltonian.context", self.hamiltonian_context_time),
            ("hamiltonian.acp", self.acp_time),
            ("hamiltonian.fused_h0", self.fused_h0_time),
            ("hamiltonian.fixed_field", self.fixed_field_time),
            ("hamiltonian.anisotropy", self.anisotropy_time),
            ("hamiltonian.tb_writer", self.tb_writer_time),
            ("hamiltonian.qvszp", self.qvszp_time),
        ] {
            eprintln!(
                "DBG_FINAL_DERIV_BUCKET name={name} total_ms={:.3}",
                1_000.0 * duration.as_secs_f64()
            );
        }
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=cn_chain total_ms={:.3}",
            1_000.0 * self.cn_chain_time.as_secs_f64()
        );
    }
}

/// Options affecting prepared geometry products, independent of electronic state.
#[derive(Clone, Copy)]
struct PreparationKey {
    derivatives: bool,
    integral_cutoff: Real,
    scf: gxtb::scf::IterationPolicy,
}

impl PreparationKey {
    fn supports(self, requested: Self) -> bool {
        (!requested.derivatives || self.derivatives)
            && self.integral_cutoff == requested.integral_cutoff
            && self.scf == requested.scf
    }
}

pub(crate) struct SinglepointExecutionRuntime {
    // Enabled only by concrete sessions whose private system can change solely
    // through replace_geometry. Low-level mutable fixtures retain eager preparation.
    retain_geometry: bool,
    pub(crate) defer_resident_state: bool,
    pub(crate) defer_gradient: bool,
    retained_potential: Option<(ScfPotentialScratch, ScfOptions)>,
    pub(crate) resident_restart: bool,
    preparation: Option<PreparationKey>,
    preparations: u64,
    scf: PreparedSinglepointScfState,
    coord: Option<CoordinationDerivatives>,
    derivative_context: Option<HamiltonianDerivativeContext>,
    hamiltonian_workspace: HamiltonianGradientWorkspace,
    classical_prescf: Option<ClassicalPreScfOutput>,
    dispersion_cache: ContainerCache,
    interaction_cache: ContainerCache,
    final_derivative_scratch: FinalDerivativeScratch,
    #[cfg(feature = "webgpu")]
    pub(crate) webgpu: Option<crate::scf::f32_native::WebGpuContext>,
    // Only explicit molecular Fock operators bind the validated density ledger.
    #[cfg(feature = "webgpu")]
    pub(crate) response_geometry: Option<Arc<PreparedSystem>>,
    // Host decode of the device integrals, running while the resident SCF owns the GPU.
    #[cfg(feature = "webgpu")]
    pending_host_integrals: Option<std::thread::JoinHandle<Result<Arc<PreparedSystem>>>>,
}

impl SinglepointExecutionRuntime {
    /// Wait for the host view of the device integrals that was decoded while the
    /// GPU ran the SCF, and install it as the prepared g-xTB geometry.
    pub(crate) fn join_host_integrals(&mut self) -> Result<()> {
        #[cfg(feature = "webgpu")]
        if let Some(handle) = self.pending_host_integrals.take() {
            let host = match handle.join() {
                Ok(result) => result?,
                Err(payload) => std::panic::resume_unwind(payload),
            };
            self.scf.set_gxtb_pre_scf_components(Some(host));
        }
        Ok(())
    }

    pub(crate) fn interaction_cache_mut(&mut self) -> &mut ContainerCache {
        &mut self.interaction_cache
    }

    /// Work owned by a concrete session with explicit geometry invalidation.
    pub(crate) fn for_session() -> Self {
        Self {
            retain_geometry: true,
            ..Self::default()
        }
    }

    #[cfg(feature = "webgpu")]
    pub(crate) fn gxtb_preparation_context(
        &self,
    ) -> Option<&crate::scf::f32_native::WebGpuContext> {
        self.scf.gxtb_webgpu_context().or(self.webgpu.as_ref())
    }

    pub(crate) fn resident_state_pending(&self) -> bool {
        self.scf
            .gxtb_runtime()
            .is_some_and(|runtime| runtime.resident_state_pending)
    }

    #[cfg(feature = "webgpu")]
    pub(crate) fn resident_nuclear_gradient(&self, structure: &Structure) -> Result<gxtb::ResidentNuclearGradient> {
        let owner = self.scf.gxtb_runtime().ok_or_else(|| Error::InvalidInput("missing g-xTB force runtime".into()))?;
        let context = owner.webgpu.as_ref().ok_or_else(|| Error::InvalidInput("missing g-xTB force device".into()))?;
        let prepared = owner.pre_scf_components.as_deref().ok_or_else(|| Error::InvalidInput("missing g-xTB force geometry".into()))?;
        let d4 = owner.resident_d4.as_ref().ok_or_else(|| Error::InvalidInput("missing g-xTB force dispersion".into()))?;
        let key = self.preparation.ok_or_else(|| Error::InvalidInput("missing g-xTB preparation settings".into()))?;
        context.gxtb_device_nuclear_gradient(&owner.model, prepared, structure, key.integral_cutoff, d4)
    }

    #[cfg(feature="webgpu")]
    pub(crate) fn bind_trial(&self,trial:&wgpu::Buffer,failure:&wgpu::Buffer)->Result<crate::scf::f32_native::PeriodicTrialIntegrals> {
        let owner=self.scf.gxtb_runtime().ok_or_else(||Error::InvalidInput("missing trajectory runtime".into()))?;
        let one=owner.pre_scf_components.as_ref().and_then(|p|p.device_one_electron.as_ref()).ok_or_else(||Error::InvalidInput("missing trajectory integral buffers".into()))?;
        one.bind_trial_integrals(owner.webgpu.as_ref().ok_or_else(||Error::InvalidInput("missing trajectory GPU".into()))?,trial,failure)
    }

    #[cfg(feature="webgpu")]
    pub(crate) fn take_force_context(&mut self)->Result<(Box<crate::scf::f32_native::WebGpuContext>,crate::scf::f32_native::PeriodicD4)> {
        let owner=self.scf.gxtb_runtime_mut().ok_or_else(||Error::InvalidInput("missing trajectory runtime".into()))?;
        let Some(crate::scf::f32_native::ScfDispersion::Bulk(d4))=owner.resident_d4.take() else {
            return Err(Error::InvalidInput("missing bulk trajectory dispersion".into()));
        };
        let context=owner.webgpu.take().ok_or_else(||Error::InvalidInput("missing trajectory device".into()))?;
        Ok((Box::new(context),d4))
    }

    pub(crate) fn gpu_telemetry(&self) -> Option<crate::diagnostics::WebGpuTelemetrySnapshot> {
        #[cfg(feature = "webgpu")]
        {
            self.scf
                .gxtb_webgpu_context()
                .or(self.webgpu.as_ref())
                .and_then(|context| context.lifetime_telemetry())
        }
        #[cfg(not(feature = "webgpu"))]
        {
            None
        }
    }

    #[cfg(test)]
    pub(crate) fn preparations(&self) -> u64 {
        self.preparations
    }

    // A derivative upgrade can replace the SCF owner without changing the public system.
    #[cfg(all(test, feature = "webgpu"))]
    pub(crate) fn prepared_gxtb_for_test(&self) -> Option<&PreparedSystem> {
        self.scf.gxtb_pre_scf_components()
    }

    /// Drop interaction-dependent values while retaining geometry and device storage.
    pub(crate) fn invalidate_interactions(&mut self) {
        self.classical_prescf = None;
        self.interaction_cache = ContainerCache::new();
    }

    /// Discard geometry products while retaining the device and reusable work buffers.
    pub(crate) fn replace_geometry(&mut self, interaction_cache: ContainerCache) {
        self.retained_potential = None;
        self.preparation = None;
        #[cfg(feature = "webgpu")]
        {
            self.response_geometry = None;
            if let Some(context) = self.scf.take_gxtb_webgpu_context() {
                self.webgpu = Some(context);
            }
        }
        self.scf = PreparedSinglepointScfState::default();
        self.coord = None;
        self.derivative_context = None;
        self.classical_prescf = None;
        self.interaction_cache = interaction_cache;
    }

    pub(crate) fn prepared_overlap(&self) -> Option<&Array2<Real>> {
        self.scf
            .geometry()
            .map(|geometry| &geometry.integrals.overlap)
    }
}

impl Default for SinglepointExecutionRuntime {
    fn default() -> Self {
        Self {
            retain_geometry: false,
            defer_resident_state: false,
            defer_gradient: false,
            retained_potential: None,
            resident_restart: false,
            preparation: None,
            preparations: 0,
            scf: PreparedSinglepointScfState::default(),
            coord: None,
            derivative_context: None,
            hamiltonian_workspace: HamiltonianGradientWorkspace::default(),
            classical_prescf: None,
            dispersion_cache: ContainerCache::new(),
            interaction_cache: ContainerCache::new(),
            final_derivative_scratch: FinalDerivativeScratch::default(),
            #[cfg(feature = "webgpu")]
            webgpu: None,
            #[cfg(feature = "webgpu")]
            response_geometry: None,
            #[cfg(feature = "webgpu")]
            pending_host_integrals: None,
        }
    }
}

#[derive(Debug, Default, Clone)]
struct SolvationSummary {
    model: Option<String>,
    energy: Option<Real>,
    energy_elec: Option<Real>,
    energy_cds: Option<Real>,
    energy_cm5: Option<Real>,
    energy_shift: Option<Real>,
}

#[cfg(test)]
fn zero_final_potential(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    wfn: &ElectronicState,
) -> Result<Potential> {
    let xtb_calc = calc;
    Ok(Potential::new(
        mol,
        &xtb_calc.basis,
        wfn.nspin.max(1),
        false,
    ))
}
