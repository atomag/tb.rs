//! WGSL omegaB97M-V and resident default wgxtb relaxation with RCCSD(T).
//! The CPU model owns the physical coefficients and validation reference.

use super::*;
use crate::scf::f32_native::WgxtbGpu;
use std::sync::Arc;

#[cfg(all(test, feature = "diagnostic-tests"))]
mod audit_tests;
mod cc;
mod resident;
#[cfg(test)]
mod tests;
pub use resident::WgxtbGpuReport;

impl Wb97mVExternalSpace {
    /// Enable full WGSL omegaB97M-V and device-resident default wgxtb relaxation.
    ///
    /// Reuses the g-xTB device, pipeline cache, readback pool and double-single
    /// arithmetic. Zero-field minimization with `grad_tol >= 1e-5` keeps orbital
    /// optimization, semilocal XC, VV10, RCCSD(T), and the density correction on GPU.
    /// Geometry, integral and native-anchor preparation precede the resident solve.
    /// Finite-field and tighter coupled-polish calls retain their existing host
    /// optimizer; their physical omegaB97M-V evaluations execute entirely on GPU.
    /// Host integrals are released. Keep a CPU-space clone before activation to use
    /// the dense [`PhysicalWb97mV::energy_fock`] reference on that clone.
    /// Use `from_native_for_webgpu` to stream CC blocks without a full AO ERI tensor.
    /// GPU errors propagate without fallback. Rebuild the space for new geometry.
    pub fn with_webgpu(self) -> Result<Self> {
        self.with_webgpu_progress(None)
    }

    /// Upload geometry buffers and report completed upload stages.
    pub fn with_webgpu_progress(
        mut self,
        progress: Option<&super::super::WgxtbProgressCallback>,
    ) -> Result<Self> {
        if self.physical.gpu.is_none() {
            let n = self.physical.dimension();
            let ngrids = self.physical.ao_grid.ngrids;
            let gpu = WgxtbGpu::from_host(
                n,
                ngrids,
                &self.physical.ao_grid,
                &mut self.physical.ri,
                progress,
            )?;
            self.physical.gpu = Some(Arc::new(gpu));
        }
        Ok(self)
    }
}

impl PhysicalWb97mV {
    /// Retain accepted corrected density and its exact Cartesian AO polynomials.
    pub fn resident_density(
        &self,
        accepted: &Array2<f64>,
    ) -> Result<(
        crate::fields::ResidentDensity,
        Vec<crate::fields::GaussianPrimitive>,
    )> {
        if accepted.dim() != (self.dimension(), self.dimension()) {
            return Err(invalid("corrected density dimensions differ"));
        }
        let gpu = self
            .gpu
            .as_ref()
            .ok_or_else(|| invalid("corrected density requires a prepared GPU space"))?;
        let density = match gpu.density_snapshot() {
            Some(density) => density,
            // Tight orbital solves already produce the corrected matrix on the host.
            None => gpu.upload_density(accepted)?,
        };
        let mut geometry = Vec::new();
        for shell in self.ao_grid.shells.iter() {
            let nao = shell.components.len();
            let powers = shell
                .components
                .iter()
                .map(|p| p.map(|v| v as u32))
                .collect::<Vec<_>>();
            for (&exponent, &coefficient) in shell.exponents.iter().zip(&shell.coefficients) {
                geometry.push(crate::fields::GaussianPrimitive {
                    center: shell.center,
                    exponent,
                    ao_start: shell.ao_offset,
                    nao,
                    powers: powers.clone(),
                    transform: (0..nao * nao)
                        .map(|i| if i / nao == i % nao { coefficient } else { 0.0 })
                        .collect(),
                });
            }
        }
        Ok((density, geometry))
    }

    pub(super) fn resident_input(
        &self,
    ) -> Result<crate::scf::f32_native::ResidentPhysicalInput<'_>> {
        Ok(crate::scf::f32_native::ResidentPhysicalInput {
            hcore: self
                .hcore
                .as_slice()
                .ok_or_else(|| invalid("non-contiguous core Hamiltonian"))?,
            weights: &self.grid.weights,
            vv_plan: &self.vv10_plan,
            vv_indices: &self.vv10_indices,
            vv_weights: &self.vv10_weights,
            nuclear: self.nuclear,
        })
    }

    /// Hardware adapter used by occupied-orbital contractions, or `None` for CPU.
    #[cfg(feature = "webgpu")]
    pub fn webgpu_adapter_name(&self) -> Option<&str> {
        self.gpu.as_ref().map(|gpu| gpu.adapter_name())
    }

    pub(super) fn energy_fock_occ_webgpu(
        &self,
        gpu: &WgxtbGpu,
        c_occ: &DMatrix<f64>,
        p: &Array2<f64>,
        potential: Option<&Array2<f64>>,
    ) -> Result<(f64, f64, DMatrix<f64>, Array2<f64>)> {
        let n = self.dimension();
        let nocc = c_occ.ncols();
        if c_occ.nrows() != n || p.dim() != (n, n) || !symmetric(p) {
            return Err(invalid("invalid WebGPU occupied orbitals or density"));
        }
        if let Some(v) = potential {
            if v.dim() != (n, n) || !symmetric(v) {
                return Err(invalid("invalid WebGPU physical perturbation"));
            }
        }
        let probe = potential
            .map(|v| {
                v.as_slice()
                    .ok_or_else(|| invalid("non-contiguous physical probe"))
            })
            .transpose()?;
        let (energy, probe_energy, action, fock, _) =
            gpu.evaluate_resident_physical(&self.resident_input()?, nocc, c_occ.as_slice(), probe)?;
        Ok((
            energy,
            probe_energy,
            DMatrix::from_column_slice(n, nocc, &action),
            Array2::from_shape_vec((n, n), fock)
                .map_err(|_| invalid("GPU physical Fock layout"))?,
        ))
    }
}
