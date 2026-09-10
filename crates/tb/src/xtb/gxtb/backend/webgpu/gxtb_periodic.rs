//! Geometry-static periodic lowering. SCF-dependent contractions stay on device.
#[cfg(test)]
#[path = "pbc_kernel_tests.rs"]
mod tests;
use super::gxtb_prepared::GxtbOneElectronResident;
use super::*;
use crate::error::{Error, Result};
use crate::xtb::gxtb::{Model, PreparedSystem};

fn narrow(values: impl IntoIterator<Item = f64>, label: &str) -> Result<Vec<f32>> {
    values.into_iter().map(|value| {
        let packed = value as f32;
        if packed.is_finite() { Ok(packed) } else {
            Err(Error::InvalidInput(format!("periodic {label} exceeds finite f32 range")))
        }
    }).collect()
}

impl WebGpuContext {
    /// Upload the maintained image-complete Gamma-point geometry exactly once.
    /// The explicit CPU geometry producer owns lattice sums; no SCF density is
    /// passed to this boundary and no device matrix is read back here.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn upload_gxtb_periodic_one_electron(
        &self, prepared: &PreparedSystem,
    ) -> Result<GxtbOneElectronResident> {
        let integrals = &prepared.scf_integrals;
        let h0 = &prepared.one_electron.hamiltonian;
        let n = prepared.acp_basis.nao();
        let square = n.checked_mul(n).ok_or_else(|| Error::InvalidInput(
            "periodic one-electron extent overflows usize".into()))?;
        if n == 0 || h0.dim() != (n, n) || integrals.overlap.dim() != (n, n) {
            return Err(Error::InvalidInput("periodic one-electron geometry shapes disagree".into()));
        }
        let h0 = narrow(h0.iter().copied(), "Hamiltonian")?;
        let overlap = narrow(integrals.overlap.iter().copied(), "overlap")?;
        let dipole = integrals.materialize_dipole_dense(n);
        let quadrupole = integrals.materialize_quadrupole_dense(n);
        let mut packed = vec![[0.0_f32; 16]; square];
        for row in 0..n { for col in 0..n {
            let out = &mut packed[row * n + col];
            out[0] = integrals.overlap[[row, col]] as f32;
            for axis in 0..3 { out[4 + axis] = dipole[axis][[row, col]] as f32; }
            for axis in 0..6 { out[8 + axis] = quadrupole[axis][[row, col]] as f32; }
            if out.iter().any(|value| !value.is_finite()) {
                return Err(Error::InvalidInput("periodic multipole integral exceeds finite f32 range".into()));
            }
        }}
        Ok(GxtbOneElectronResident {
            nao: n,
            hamiltonian: self.create_mutable_readback_storage("periodic image-complete H0", &h0)?,
            overlap: self.create_mutable_readback_storage("periodic image-complete overlap", &overlap)?,
            integrals: self.create_mutable_readback_storage("periodic image-complete integrals", &packed)?,
        })
    }

    /// Use the same complete lattice-image repulsion matrix as the CPU owner.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn upload_gxtb_periodic_repulsion(
        &self, model: &Model, prepared: &PreparedSystem,
    ) -> Result<wgpu::Buffer> {
        use crate::repulsion::gxtb::{GxtbRepulsionCache, update_repulsion_cache};
        let input = prepared.state.repulsion_input();
        let parameters = model.repulsion();
        let mut cache = GxtbRepulsionCache::new(model.atomic_numbers().len());
        update_repulsion_cache(input.positions, model.element_ids(), model.atomic_numbers(),
            input.coordination_numbers, &parameters.element.rep_alpha, &parameters.element.rep_cn,
            input.translations, &parameters.parameters, &mut cache);
        let matrix = narrow(cache.matrix.iter().copied(), "repulsion lattice kernel")?;
        self.create_storage("periodic image-complete repulsion kernel", &matrix)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn install_gxtb_periodic_aes(&self, kernel: &[f32], nat: usize) -> Result<()> {
        let extent = nat.checked_mul(nat).and_then(|value| value.checked_mul(18))
            .ok_or_else(|| Error::InvalidInput("periodic AES extent overflows usize".into()))?;
        if nat == 0 || kernel.len() != extent || kernel.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidInput("periodic AES kernel extent or values are invalid".into()));
        }
        let mut retained = self.gxtb_potential.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let potential = retained.as_mut().ok_or_else(|| Error::InvalidInput(
            "periodic AES requires a prepared potential owner".into()))?;
        if potential.atom_count != nat {
            return Err(Error::InvalidInput("periodic AES atom count disagrees with potential".into()));
        }
        potential.periodic_aes = Some(self.create_storage("periodic Ewald AES operator", kernel)?);
        Ok(())
    }
}
