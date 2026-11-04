//! WGSL omegaB97M-V and resident default revgxtb relaxation with RCCSD(T).
//! The CPU model owns the physical coefficients and validation reference.

use super::*;
use crate::scf::f32_native::RevgxtbGpu;
use std::sync::Arc;

#[cfg(test)]
mod audit_tests;
mod cc;
mod resident;
#[cfg(test)]
mod tests;
pub use resident::RevGxtbGpuReport;

impl Wb97mVExternalSpace {
    /// Enable full WGSL omegaB97M-V and device-resident default revgxtb relaxation.
    ///
    /// Reuses the g-xTB device, pipeline cache, readback pool and double-single
    /// arithmetic. Zero-field minimization with `grad_tol >= 1e-5` keeps orbital
    /// optimization, semilocal XC, VV10, RCCSD(T), and the density correction on GPU.
    /// Geometry, integral and native-anchor preparation precede the resident solve.
    /// Finite-field and tighter coupled-polish calls retain their existing host
    /// optimizer; their physical omegaB97M-V evaluations execute entirely on GPU.
    /// Host integrals are released. Keep a CPU-space clone before activation to use
    /// the dense [`PhysicalWb97mV::energy_fock`] reference on that clone.
    /// GPU errors propagate without fallback. Rebuild the space for new geometry.
    pub fn with_webgpu(mut self) -> Result<Self> {
        if self.physical.gpu.is_none() {
            let n = self.physical.dimension();
            let ngrids = self.physical.ao_grid.ngrids;
            let gpu = RevgxtbGpu::from_host(
                n,
                ngrids,
                &self.physical.ao_grid,
                &mut self.physical.g_kernel,
                &mut self.physical.eri,
            )?;
            self.physical.grid_cache = cache::GridCache::new(0);
            self.physical.gpu = Some(Arc::new(gpu));
        }
        Ok(self)
    }
}

impl PhysicalWb97mV {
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
        gpu: &RevgxtbGpu,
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
