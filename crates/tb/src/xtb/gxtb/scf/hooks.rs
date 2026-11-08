use crate::xtb::gxtb;
use std::sync::Arc;

use mctc::env::Real;
use mctc::io::PeriodicBoundary;
use ndarray::Array2;

use super::super::charge::Expansion;
use super::super::multipole::Electrostatics;
use super::super::spin::Polarization;
use super::super::{Model, PreparedSystem};
use super::RuntimeCache;
use crate::error::{Error, Result};
use crate::scf::execution::{PendingScfFockChannels, ScfExecutionFockInput, ScfExecutionHooks};
use crate::scf::model::{ScfMethodEnergy, ScfMethodHooks, ScfMethodInput, ScfMethodResponseInput};
use crate::scf::runtime::prepare_disp_vat_buffer;

/// Cross-cycle Fock prefetch amortizes a blocking readback once the AO matrix
/// reaches one 64-thread scheduling quantum.
const GENERATION_FOCK_PIPELINE_MIN_NAO: usize = 64;
/// The retained direct KFOCK graph is specialized for the compact resident Fock path.
const GENERATION_DENSE_KFOCK_MAX_NAO: usize = 1024;

/// Borrowed g-xTB method state used by the production SCF loop.
pub(crate) struct GxtbScfHooks<'a> {
    aes: &'a Electrostatics,
    shell_charge: &'a mut Expansion,
    spin: &'a Polarization,
    pre_scf: Option<&'a PreparedSystem>,
    model: &'a Model,
    model_cache: &'a mut RuntimeCache,
    include_repulsion: bool,
    #[cfg_attr(any(not(feature = "webgpu"), target_arch = "wasm32"), allow(dead_code))]
    webgpu_policy: gxtb::scf::IterationPolicy,
    #[cfg(feature = "webgpu")]
    webgpu: Option<&'a mut crate::scf::f32_native::WebGpuContext>,
    #[cfg(feature = "webgpu")]
    fused_dynamic: super::webgpu::GxtbFusedDynamicInputs,
    #[cfg(feature = "webgpu")]
    fused_dynamic_ready: bool,
    #[cfg(feature = "webgpu")]
    fused_fock_scratch: super::webgpu::GxtbFockDynamicScratch,
    #[cfg(feature = "webgpu")]
    fused_kfock_scratch: super::webgpu::GxtbKfockDynamicScratch,
}

impl<'a> GxtbScfHooks<'a> {
    pub(crate) fn new(
        aes: &'a Electrostatics,
        shell_charge: &'a mut Expansion,
        spin: &'a Polarization,
        pre_scf: Option<&'a PreparedSystem>,
        model: &'a Model,
        model_cache: &'a mut RuntimeCache,
        webgpu_policy: gxtb::scf::IterationPolicy,
        #[cfg(feature = "webgpu")] mut webgpu: Option<
            &'a mut crate::scf::f32_native::WebGpuContext,
        >,
    ) -> Self {
        #[cfg(feature = "webgpu")]
        if let Some(context) = webgpu.as_deref_mut() {
            context.reset_telemetry();
        }
        Self {
            aes,
            shell_charge,
            spin,
            pre_scf,
            model,
            model_cache,
            include_repulsion: true,
            webgpu_policy,
            #[cfg(feature = "webgpu")]
            webgpu,
            #[cfg(feature = "webgpu")]
            fused_dynamic: super::webgpu::GxtbFusedDynamicInputs::default(),
            #[cfg(feature = "webgpu")]
            fused_dynamic_ready: false,
            #[cfg(feature = "webgpu")]
            fused_fock_scratch: super::webgpu::GxtbFockDynamicScratch::default(),
            #[cfg(feature = "webgpu")]
            fused_kfock_scratch: super::webgpu::GxtbKfockDynamicScratch::default(),
        }
    }

    pub(crate) fn without_repulsion(mut self) -> Self {
        self.include_repulsion = false;
        self
    }
}

impl GxtbScfHooks<'_> {
    /// Exact Jacobian-vector product of the g-xTB SCC potential (restricted or
    /// unrestricted charge + magnetization channels) along the charge/moment
    /// change carried by `response`.
    ///
    /// `input.wavefunction` supplies the base charges. AES and collinear spin
    /// polarization are homogeneous and quadratic in the atomic moments and
    /// shell magnetizations respectively, so their tangents are the same linear
    /// potential maps applied to `response`. The shell-TB and repulsion
    /// tangents use their analytic second derivatives on the charge channel.
    pub(crate) fn add_potential_response(
        &mut self,
        input: ScfMethodInput<'_>,
        response: &crate::electronic::ElectronicState,
        potential: &mut crate::scf::potential::ScfPotentialScratch,
        multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
        atom_buffer: &mut ndarray::Array1<Real>,
    ) -> Result<()> {
        let nspin = input.wavefunction.nspin.max(1);
        if (nspin != 1 && nspin != 2) || response.nspin.max(1) != nspin {
            return Err(Error::InvalidInput(
                "g-xTB analytic potential response requires matching nspin in {1, 2}"
                    .to_string(),
            ));
        }
        let nat = input.structure.natoms;
        if nat > 0 {
            let moments = multipole_input.prepare(response, nat, 0)?;
            self.aes.accumulate_potential_into(
                input.structure,
                moments.charges.as_ref(),
                moments.dipoles,
                moments.quadrupoles_fortran,
                potential,
                0,
            )?;
        }
        self.shell_charge.add_potential_response_into(
            input.basis,
            input.wavefunction,
            response,
            potential,
        )?;
        if nspin == 2 {
            self.spin.add_potential_into(response, potential)?;
        }
        if self.include_repulsion {
            if let Some(prepared) = self.pre_scf {
                let charges = input.wavefunction.qat[0].as_slice().ok_or_else(|| {
                    Error::InvalidInput("g-xTB repulsion response needs contiguous charges".into())
                })?;
                let dq = response.qat[0].as_slice().ok_or_else(|| {
                    Error::InvalidInput("g-xTB repulsion response needs contiguous charge change".into())
                })?;
                prepare_disp_vat_buffer(atom_buffer, nat);
                let buffer = atom_buffer.as_slice_mut().ok_or_else(|| {
                    Error::InvalidInput("g-xTB repulsion response scratch is not contiguous".into())
                })?;
                self.model
                    .repulsion_charge_potential_response_from_pre_scf_state_with_charges(
                        &prepared.state,
                        charges,
                        dq,
                        self.model_cache,
                        buffer,
                    )?;
                for (iat, value) in buffer.iter().copied().enumerate().take(nat) {
                    potential.vat[[iat, 0]] += value;
                }
            }
        }
        Ok(())
    }
}

impl Drop for GxtbScfHooks<'_> {
    fn drop(&mut self) {
        #[cfg(feature = "webgpu")]
        if let Some(context) = self.webgpu.as_deref() {
            context.emit_telemetry("gxtb_scf");
        }
    }
}

struct StandaloneGxtbScfHooks {
    aes: Electrostatics,
    shell_charge: Expansion,
    spin: Polarization,
}

pub(crate) fn standalone_gxtb_hooks(
    structure: &mctc::io::Structure,
    basis: &crate::basis::BasisSet,
    coordination_numbers: &[Real],
) -> Result<Box<dyn ScfMethodHooks>> {
    Ok(Box::new(StandaloneGxtbScfHooks {
        aes: Electrostatics::from_gxtb_tables_with_coordination_numbers(
            structure,
            coordination_numbers,
        )?,
        shell_charge: Expansion::from_gxtb_tables(structure, basis, coordination_numbers)?,
        spin: Polarization::from_gxtb_tables(structure, basis)?,
    }))
}

struct OwnedGxtbScfHooks {
    aes: Electrostatics,
    shell_charge: Expansion,
    spin: Polarization,
    pre_scf: Option<Arc<PreparedSystem>>,
    model: Model,
    model_cache: RuntimeCache,
    include_repulsion: bool,
}

#[inline]
fn initial_charge_seed(pre_scf: Option<&PreparedSystem>) -> Option<&[Real]> {
    pre_scf.map(|prepared| prepared.state.eeqbc_charges())
}

fn add_gxtb_repulsion_potential(
    pre_scf: Option<&PreparedSystem>,
    model: &Model,
    model_cache: &mut RuntimeCache,
    include_repulsion: bool,
    input: ScfMethodInput<'_>,
    potential: &mut crate::scf::potential::ScfPotentialScratch,
    atom_buffer: &mut ndarray::Array1<Real>,
) -> Result<()> {
    if include_repulsion {
        if let Some(prepared) = pre_scf {
            let charges = input
                .wavefunction
                .qat
                .first()
                .and_then(|values| values.as_slice())
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "g-xTB repulsion potential requires contiguous atom charges".to_string(),
                    )
                })?;
            prepare_disp_vat_buffer(atom_buffer, input.structure.natoms);
            let buffer = atom_buffer.as_slice_mut().ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB repulsion potential scratch buffer is not contiguous".to_string(),
                )
            })?;
            model.repulsion_charge_potential_from_pre_scf_state_with_charges(
                &prepared.state,
                charges,
                model_cache,
                buffer,
            )?;
            for (iat, value) in buffer
                .iter()
                .copied()
                .enumerate()
                .take(input.structure.natoms)
            {
                potential.vat[[iat, 0]] += value;
            }
        }
    }
    Ok(())
}

fn add_gxtb_potential(
    aes: &Electrostatics,
    shell_charge: &mut Expansion,
    spin: &Polarization,
    pre_scf: Option<&PreparedSystem>,
    model: &Model,
    model_cache: &mut RuntimeCache,
    include_repulsion: bool,
    input: ScfMethodInput<'_>,
    potential: &mut crate::scf::potential::ScfPotentialScratch,
    multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
    atom_buffer: &mut ndarray::Array1<Real>,
) -> Result<()> {
    // Preserve the released runtime ordering: spin, AES, shell charge terms,
    // then the charge-dependent semi-classical repulsion potential.
    spin.add_potential_into(input.wavefunction, potential)?;

    let nat = input.structure.natoms;
    if nat > 0 {
        if potential.vat.nrows() != nat {
            return Err(Error::InvalidInput(format!(
                "g-xTB AES potential needs {nat} atom rows, got {}",
                potential.vat.nrows()
            )));
        }
        let multipoles = multipole_input.prepare(input.wavefunction, nat, 0)?;
        aes.accumulate_potential_into(
            input.structure,
            multipoles.charges.as_ref(),
            multipoles.dipoles,
            multipoles.quadrupoles_fortran,
            potential,
            0,
        )?;
    }

    shell_charge.add_potential_into(input.structure, input.basis, input.wavefunction, potential)?;

    add_gxtb_repulsion_potential(
        pre_scf,
        model,
        model_cache,
        include_repulsion,
        input,
        potential,
        atom_buffer,
    )
}

fn gxtb_energy(
    aes: &Electrostatics,
    shell_charge: &mut Expansion,
    spin: &Polarization,
    pre_scf: Option<&PreparedSystem>,
    model: &Model,
    model_cache: &mut RuntimeCache,
    include_repulsion: bool,
    input: ScfMethodInput<'_>,
    multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
) -> Result<ScfMethodEnergy> {
    let shell = shell_charge.energy(input.basis, input.wavefunction)?;
    let spin_energy = spin.energy(input.wavefunction)?;

    let anisotropic_electrostatics = if input.structure.natoms == 0 {
        0.0
    } else {
        let multipoles = multipole_input.prepare(input.wavefunction, input.structure.natoms, 0)?;
        aes.energy(
            input.structure,
            multipoles.charges.as_ref(),
            multipoles.dipoles,
            multipoles.quadrupoles_fortran,
        )?
    };

    let repulsion = if include_repulsion {
        match pre_scf {
            None => 0.0,
            Some(prepared) => {
                let charges = input
                    .wavefunction
                    .qat
                    .first()
                    .and_then(|values| values.as_slice())
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "g-xTB repulsion energy requires contiguous atom charges".to_string(),
                        )
                    })?;
                model.repulsion_energy(
                    super::super::repulsion::Input {
                        positions: prepared.state.positions(),
                        translations: prepared.state.translations(),
                        coordination_numbers: prepared.state.coordination_numbers().internal(),
                        charges,
                    },
                    model_cache,
                )?
            }
        }
    } else {
        0.0
    };

    Ok(ScfMethodEnergy {
        shell_charge: shell.total,
        spin: spin_energy,
        repulsion,
        anisotropic_electrostatics,
    })
}

fn build_shell_charge_runtime(
    input: ScfMethodResponseInput<'_>,
    pre_scf: Option<&PreparedSystem>,
) -> Result<Expansion> {
    let cn = input.coordination_numbers.ok_or_else(|| {
        Error::InvalidInput("g-xTB TRAH AO sigma response requires CN state".to_string())
    })?;
    match pre_scf {
        Some(prepared) => Expansion::from_gxtb_tables_with_translations(
            input.structure,
            input.basis,
            cn,
            prepared.state.translations(),
        ),
        None if input.structure.periodic == PeriodicBoundary::None => {
            Expansion::from_gxtb_tables(input.structure, input.basis, cn)
        }
        None => Err(Error::InvalidInput(
            "periodic g-xTB TRAH response requires the shared pre-SCF lattice translations"
                .to_string(),
        )),
    }
}

impl ScfExecutionHooks for StandaloneGxtbScfHooks {}

impl ScfMethodHooks for StandaloneGxtbScfHooks {
    fn has_shell_charge_state(&self) -> bool {
        true
    }
    fn has_anisotropic_state(&self) -> bool {
        true
    }

    fn add_potential(
        &mut self,
        input: ScfMethodInput<'_>,
        potential: &mut crate::scf::potential::ScfPotentialScratch,
        multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
        _atom_buffer: &mut ndarray::Array1<Real>,
    ) -> Result<()> {
        self.spin
            .add_potential_into(input.wavefunction, potential)?;
        let nat = input.structure.natoms;
        if nat > 0 {
            let multipoles = multipole_input.prepare(input.wavefunction, nat, 0)?;
            self.aes.accumulate_potential_into(
                input.structure,
                multipoles.charges.as_ref(),
                multipoles.dipoles,
                multipoles.quadrupoles_fortran,
                potential,
                0,
            )?;
        }
        self.shell_charge.add_potential_into(
            input.structure,
            input.basis,
            input.wavefunction,
            potential,
        )
    }

    fn energy(
        &mut self,
        input: ScfMethodInput<'_>,
        multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
    ) -> Result<ScfMethodEnergy> {
        let shell = self.shell_charge.energy(input.basis, input.wavefunction)?;
        let spin = self.spin.energy(input.wavefunction)?;
        let aes = if input.structure.natoms == 0 {
            0.0
        } else {
            let multipoles =
                multipole_input.prepare(input.wavefunction, input.structure.natoms, 0)?;
            self.aes.energy(
                input.structure,
                multipoles.charges.as_ref(),
                multipoles.dipoles,
                multipoles.quadrupoles_fortran,
            )?
        };
        Ok(ScfMethodEnergy {
            shell_charge: shell.total,
            spin,
            repulsion: 0.0,
            anisotropic_electrostatics: aes,
        })
    }
}

impl ScfExecutionHooks for GxtbScfHooks<'_> {
    fn uses_generation_fock_pipeline(&self, basis: &crate::basis::BasisSet) -> bool {
        self.webgpu_policy.uses_generation_pipeline()
            && basis.nao() >= GENERATION_FOCK_PIPELINE_MIN_NAO
    }

    fn settles_generation_fock_for_energy(
        &self,
        basis: &crate::basis::BasisSet,
        nspin: usize,
    ) -> bool {
        self.webgpu_policy.uses_generation_pipeline()
            && nspin == 1
            && (GENERATION_FOCK_PIPELINE_MIN_NAO..=GENERATION_DENSE_KFOCK_MAX_NAO)
                .contains(&basis.nao())
    }

    fn begin_fock_channels(
        &mut self,
        input: ScfExecutionFockInput<'_>,
        channels: &mut [Array2<f64>],
        dense_fock: Option<&mut dyn crate::scf::dense_fock::DenseFockContribution>,
    ) -> Result<Option<Box<dyn PendingScfFockChannels>>> {
        #[cfg(feature = "webgpu")]
        {
            if self.webgpu_policy.uses_async_fock_overlap()
                && input.basis.nao() >= GENERATION_FOCK_PIPELINE_MIN_NAO
            {
                let context = self.webgpu.as_deref().ok_or_else(|| {
                    Error::InvalidInput(
                        "required fused-overlap g-xTB WebGPU Fock context is absent".to_string(),
                    )
                })?;
                if !self.fused_dynamic_ready {
                    return Err(Error::InvalidInput(
                        "fused-overlap g-xTB Fock was requested without current-cycle dynamic state"
                            .to_string(),
                    ));
                }
                let pending = if input.nspin == 1
                    && input.basis.nao() <= GENERATION_DENSE_KFOCK_MAX_NAO
                {
                    let dense_fock = dense_fock.ok_or_else(|| {
                        Error::InvalidInput(
                            "restricted resident generation pipeline requires the dense-exchange owner"
                                .to_string(),
                        )
                    })?;
                    super::webgpu::begin_fused_generation_fock_channels(
                        context,
                        &self.fused_dynamic,
                        input,
                        channels,
                        &mut self.fused_fock_scratch,
                        &mut self.fused_kfock_scratch,
                        dense_fock,
                    )?
                } else {
                    super::webgpu::begin_fused_fock_channels(
                        context,
                        &self.fused_dynamic,
                        input,
                        channels,
                        &mut self.fused_fock_scratch,
                    )?
                };
                self.fused_dynamic_ready = false;
                return Ok(Some(Box::new(pending)));
            }

            if std::env::var_os("TB_GXTB_WEBGPU_ASYNC_FOCK_OVERLAP").is_some()
                && self.webgpu_policy == gxtb::scf::IterationPolicy::WebGpuF32Required
            {
                let context = self.webgpu.as_deref().ok_or_else(|| {
                    Error::InvalidInput(
                        "required asynchronous g-xTB WebGPU Fock context is absent".to_string(),
                    )
                })?;
                let pending = super::webgpu::begin_build_fock_channels(context, input, channels)?;
                return Ok(Some(Box::new(pending)));
            }
            return Ok(None);
        }
        #[cfg(not(feature = "webgpu"))]
        {
            let _ = (input, channels, dense_fock);
            if self.webgpu_policy.uses_fused_hybrid() {
                return Err(Error::InvalidInput(
                    "required fused-hybrid g-xTB WebGPU execution is unavailable on this build or target"
                        .to_string(),
                ));
            }
            Ok(None)
        }
    }

    #[allow(unused_variables)]
    fn build_fock_channels(
        &mut self,
        input: ScfExecutionFockInput<'_>,
        channels: &mut [ndarray::Array2<Real>],
    ) -> Result<bool> {
        #[cfg(feature = "webgpu")]
        {
            if self.webgpu_policy.uses_fused_hybrid() {
                let context = self.webgpu.as_deref().ok_or_else(|| {
                    Error::InvalidInput(
                        "required fused-hybrid g-xTB WebGPU Fock context is absent".to_string(),
                    )
                })?;
                if !self.fused_dynamic_ready {
                    return Err(Error::InvalidInput(
                        "fused-hybrid synchronous Fock was requested without current-cycle dynamic state"
                            .to_string(),
                    ));
                }
                super::webgpu::build_fused_fock_channels(
                    context,
                    &self.fused_dynamic,
                    input,
                    channels,
                    &mut self.fused_fock_scratch,
                )?;
                self.fused_dynamic_ready = false;
                return Ok(true);
            }

            if self.webgpu_policy.uses_gpu_density_and_xmat() {
                if let Some(context) = self.webgpu.as_deref() {
                    return match super::webgpu::build_fock_channels(context, input, channels) {
                        Ok(()) => Ok(true),
                        Err(_error)
                            if self.webgpu_policy == gxtb::scf::IterationPolicy::WebGpuF32WithCpuFallback =>
                        {
                            self.webgpu_policy = gxtb::scf::IterationPolicy::CpuF64;
                            Ok(false)
                        }
                        Err(error) => Err(error),
                    };
                }
            }
        }
        Ok(false)
    }

    #[allow(unused_variables)]
    fn update_density(
        &mut self,
        wavefunction: &mut crate::electronic::ElectronicState,
    ) -> Result<bool> {
        #[cfg(feature = "webgpu")]
        if self.webgpu_policy.uses_gpu_density_and_xmat() {
            if let Some(context) = self.webgpu.as_deref() {
                return match super::webgpu::update_density(context, wavefunction) {
                    Ok(()) => Ok(true),
                    Err(_error)
                        if self.webgpu_policy == gxtb::scf::IterationPolicy::WebGpuF32WithCpuFallback =>
                    {
                        self.webgpu_policy = gxtb::scf::IterationPolicy::CpuF64;
                        Ok(false)
                    }
                    Err(error) => Err(error),
                };
            }
        }
        Ok(false)
    }

    #[allow(unused_variables)]
    fn update_energy_weighted_density(
        &mut self,
        wavefunction: &mut crate::electronic::ElectronicState,
    ) -> Result<bool> {
        #[cfg(feature = "webgpu")]
        if self.webgpu_policy.uses_gpu_density_and_xmat() {
            if let Some(context) = self.webgpu.as_deref() {
                return match super::webgpu::update_energy_weighted_density(context, wavefunction) {
                    Ok(()) => Ok(true),
                    Err(_error)
                        if self.webgpu_policy == gxtb::scf::IterationPolicy::WebGpuF32WithCpuFallback =>
                    {
                        self.webgpu_policy = gxtb::scf::IterationPolicy::CpuF64;
                        Ok(false)
                    }
                    Err(error) => Err(error),
                };
            }
        }
        Ok(false)
    }
}

impl ScfMethodHooks for GxtbScfHooks<'_> {
    fn supports_returned_state_fock_check(&self) -> bool {
        self.webgpu_policy == gxtb::scf::IterationPolicy::CpuF64
    }

    fn supports_density_energy_difference(&self) -> bool {
        self.webgpu_policy == gxtb::scf::IterationPolicy::CpuF64
    }

    fn initial_charge_seed(&self) -> Option<&[Real]> {
        initial_charge_seed(self.pre_scf)
    }

    fn has_shell_charge_state(&self) -> bool {
        true
    }

    fn has_anisotropic_state(&self) -> bool {
        true
    }

    fn add_potential(
        &mut self,
        input: ScfMethodInput<'_>,
        potential: &mut crate::scf::potential::ScfPotentialScratch,
        multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
        atom_buffer: &mut ndarray::Array1<Real>,
    ) -> Result<()> {
        #[cfg(feature = "webgpu")]
        {
            self.fused_dynamic_ready = false;
            if self.webgpu_policy.uses_fused_hybrid() {
                let context = self.webgpu.as_deref().ok_or_else(|| {
                    Error::InvalidInput(
                        "required fused-hybrid g-xTB WebGPU context is absent".to_string(),
                    )
                })?;
                super::webgpu::prepare_fused_dynamic_inputs_into(
                    context,
                    self.aes,
                    self.shell_charge,
                    self.spin,
                    input,
                    multipole_input,
                    &mut self.fused_dynamic,
                )?;
                self.fused_dynamic_ready = true;
                return add_gxtb_repulsion_potential(
                    self.pre_scf,
                    self.model,
                    self.model_cache,
                    self.include_repulsion,
                    input,
                    potential,
                    atom_buffer,
                );
            }

            if self.webgpu_policy.uses_gpu_density_and_xmat() {
                if let Some(context) = self.webgpu.as_deref() {
                    let mut method_potential = crate::scf::potential::ScfPotentialScratch::new(
                        input.structure,
                        input.basis,
                        input.wavefunction.nspin.max(1),
                    );
                    match super::webgpu::add_potential(
                        context,
                        self.aes,
                        self.shell_charge,
                        self.spin,
                        input,
                        &mut method_potential,
                        multipole_input,
                    ) {
                        Ok(()) => {
                            potential.vat += &method_potential.vat;
                            potential.vsh += &method_potential.vsh;
                            potential.vdp += &method_potential.vdp;
                            potential.vqp += &method_potential.vqp;
                            return add_gxtb_repulsion_potential(
                                self.pre_scf,
                                self.model,
                                self.model_cache,
                                self.include_repulsion,
                                input,
                                potential,
                                atom_buffer,
                            );
                        }
                        Err(_error)
                            if self.webgpu_policy == gxtb::scf::IterationPolicy::WebGpuF32WithCpuFallback =>
                        {
                            self.webgpu_policy = gxtb::scf::IterationPolicy::CpuF64;
                        }
                        Err(error) => return Err(error),
                    }
                }
            }
        }

        add_gxtb_potential(
            self.aes,
            self.shell_charge,
            self.spin,
            self.pre_scf,
            self.model,
            self.model_cache,
            self.include_repulsion,
            input,
            potential,
            multipole_input,
            atom_buffer,
        )
    }

    fn energy(
        &mut self,
        input: ScfMethodInput<'_>,
        multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
    ) -> Result<ScfMethodEnergy> {
        gxtb_energy(
            self.aes,
            self.shell_charge,
            self.spin,
            self.pre_scf,
            self.model,
            self.model_cache,
            self.include_repulsion,
            input,
            multipole_input,
        )
    }

    fn fork_for_response(
        &self,
        input: ScfMethodResponseInput<'_>,
    ) -> Result<Box<dyn ScfMethodHooks>> {
        let shell_charge = build_shell_charge_runtime(input, self.pre_scf)?;
        Ok(Box::new(OwnedGxtbScfHooks {
            aes: self.aes.clone(),
            shell_charge,
            spin: self.spin.clone(),
            pre_scf: self.pre_scf.map(|prepared| Arc::new(prepared.clone())),
            model: self.model.clone(),
            model_cache: self.model.new_cache(),
            include_repulsion: self.include_repulsion,
        }))
    }

    #[cfg(feature = "runtime-diagnostics")]
    fn emit_energy_diagnostics(&self, iteration: usize, _energy: ScfMethodEnergy) {
        // Detailed shell decomposition is emitted by the shell-charge object on
        // its own diagnostic path. Keep the generic SCF layer method agnostic.
        let _ = iteration;
    }
}

impl ScfExecutionHooks for OwnedGxtbScfHooks {}

impl ScfMethodHooks for OwnedGxtbScfHooks {
    fn supports_returned_state_fock_check(&self) -> bool {
        true
    }

    fn supports_density_energy_difference(&self) -> bool {
        true
    }

    fn initial_charge_seed(&self) -> Option<&[Real]> {
        initial_charge_seed(self.pre_scf.as_deref())
    }

    fn has_shell_charge_state(&self) -> bool {
        true
    }

    fn has_anisotropic_state(&self) -> bool {
        true
    }

    fn add_potential(
        &mut self,
        input: ScfMethodInput<'_>,
        potential: &mut crate::scf::potential::ScfPotentialScratch,
        multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
        atom_buffer: &mut ndarray::Array1<Real>,
    ) -> Result<()> {
        add_gxtb_potential(
            &self.aes,
            &mut self.shell_charge,
            &self.spin,
            self.pre_scf.as_deref(),
            &self.model,
            &mut self.model_cache,
            self.include_repulsion,
            input,
            potential,
            multipole_input,
            atom_buffer,
        )
    }

    fn energy(
        &mut self,
        input: ScfMethodInput<'_>,
        multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
    ) -> Result<ScfMethodEnergy> {
        gxtb_energy(
            &self.aes,
            &mut self.shell_charge,
            &self.spin,
            self.pre_scf.as_deref(),
            &self.model,
            &mut self.model_cache,
            self.include_repulsion,
            input,
            multipole_input,
        )
    }

    fn fork_for_response(
        &self,
        input: ScfMethodResponseInput<'_>,
    ) -> Result<Box<dyn ScfMethodHooks>> {
        let shell_charge = build_shell_charge_runtime(input, self.pre_scf.as_deref())?;
        Ok(Box::new(Self {
            aes: self.aes.clone(),
            shell_charge,
            spin: self.spin.clone(),
            pre_scf: self.pre_scf.clone(),
            model: self.model.clone(),
            model_cache: self.model.new_cache(),
            include_repulsion: self.include_repulsion,
        }))
    }
}
