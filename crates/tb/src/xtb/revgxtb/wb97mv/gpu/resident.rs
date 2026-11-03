//! Resident default external relaxation with semilocal XC and coupled cluster.
use super::*;
use crate::scf::f32_native::{CcFragment, ResidentMatched, ResidentMatchedInput};

/// Execution evidence for the device-resident default revgxtb relaxation.
#[derive(Debug, Clone)]
pub struct RevGxtbGpuReport {
    /// Physical adapter name.
    pub adapter: String,
    /// Number of integer optimizer status checkpoints before terminal output.
    pub status_checkpoints: usize,
    /// Number of optimizer-control bytes read back before terminal output.
    pub control_readback_bytes: usize,
    /// Number of terminal electronic-array materializations.
    pub terminal_materializations: usize,
    /// Number of fragment coupled-cluster calculations executed on device.
    pub coupled_cluster_fragments: usize,
}

impl MatchedExternalWb97mV<'_> {
    /// Minimize the default zero-field revgxtb objective with resident WGSL state.
    ///
    /// This follows the CPU default policy: external relaxation at fixed retained
    /// coordinates for `grad_tol >= 1e-5`, followed by the complete RCCSD(T) energy
    /// and density correction. The native anchor is prepared once before upload.
    /// All WB97M-V, optimizer and CC electronic intermediates stay on the GPU.
    /// Host orchestration reads a 16-byte integer status after each trial batch; only
    /// the final coordinates, gradient, energies and densities are materialized.
    /// Geometry and integral preparation remain the responsibility of the space.
    /// Coupled retained-space polish and finite-field response use separate APIs.
    pub fn minimize_resident_webgpu(
        &self,
        initial: &[f64],
        grad_tol: f64,
        max_iter: usize,
    ) -> Result<(Vec<f64>, MatchedExternalEvaluation, usize, RevGxtbGpuReport)> {
        if initial.len() != self.dimension()
            || initial.iter().any(|v| !v.is_finite())
            || !grad_tol.is_finite()
            || grad_tol < 1e-5
            || self.external_dimension() == 0
        {
            return Err(invalid("resident relaxation requires finite coordinates, an external space and grad_tol >= 1e-5"));
        }
        let gpu = self
            .physical
            .gpu
            .as_ref()
            .ok_or_else(|| invalid("enable the prepared space with with_webgpu() first"))?;
        let n0 = self.native_coeff.nrows();
        let nq = self.frame.ncols() - n0;
        let xp = &initial[..self.retained_dimension()];
        // This is a one-time native anchor, independent of all external iterates.
        // Preserve the established cached-anchor policy, including localized MOs.
        let cached = if xp.iter().all(|&x| x == 0.0) {
            self.anchor_native_eval.borrow().clone()
        } else {
            None
        };
        let (native_energy, native_fock) = if let Some(cached) = cached {
            cached
        } else {
            let cp = bipartite_cayley_occ(self.nocc, n0 - self.nocc, xp)?;
            let mut up = DMatrix::zeros(n0, self.nocc);
            up.rows_mut(0, self.nocc).copy_from(&cp.u11);
            up.rows_mut(self.nocc, n0 - self.nocc).copy_from(&cp.u21);
            let base_occ = &self.native_coeff * up;
            let p = density(&base_occ, self.nocc);
            let native = self.native.evaluate_cpu_density(
                &[p],
                self.options,
                CpuDensityRequest::EnergyAndFock,
            )?;
            (
                native.total_energy,
                matrix(
                    &native
                        .fock
                        .ok_or_else(|| invalid("missing native anchor Fock"))?[0],
                ),
            )
        };
        let fragment_count = self.n_frags.max(1);
        let fragments: Vec<_> = (0..fragment_count)
            .map(|fid| CcFragment {
                occupied: (0..self.nocc)
                    .filter(|&i| self.n_frags <= 1 || self.occ_frag[i] == fid)
                    .collect(),
                native_virtual: (0..n0 - self.nocc)
                    .filter(|&a| self.n_frags <= 1 || self.vir_p_frag[a] == fid)
                    .collect(),
                external: (0..nq)
                    .filter(|&a| self.n_frags <= 1 || self.vir_q_frag[a] == fid)
                    .collect(),
            })
            .collect();
        let mut rotation_mask = vec![0u32; self.nocc * nq];
        if self.n_frags > 1 {
            for i in 0..self.nocc {
                for a in 0..nq {
                    rotation_mask[i * nq + a] =
                        u32::from(self.occ_frag[i] != self.vir_q_frag[a] && self.vir_q_z[a] > 10);
                }
            }
        }
        let mut counts = vec![0usize; fragment_count];
        for &fid in &self.atom_frag {
            counts[fid] += 1;
        }
        let mut fragment_pairs = Vec::with_capacity(fragment_count * (fragment_count - 1));
        for i in 0..fragment_count {
            for j in i + 1..fragment_count {
                let mut minimum = f64::INFINITY;
                for (a, &fa) in self.atom_frag.iter().enumerate() {
                    if fa == i {
                        for (b, &fb) in self.atom_frag.iter().enumerate() {
                            if fb == j {
                                minimum = minimum.min(
                                    (self.physical.structure.positions[a]
                                        - self.physical.structure.positions[b])
                                        .norm(),
                                );
                            }
                        }
                    }
                }
                fragment_pairs.extend([
                    -0.00135 * (4.25 - minimum).max(0.0),
                    if counts[i] >= 4 && counts[j] >= 4 {
                        -110.0
                    } else {
                        0.0
                    },
                ]);
            }
        }
        let dipoles: Vec<_> = self
            .dipoles
            .iter()
            .flat_map(|d| d.iter().copied())
            .collect();
        let graph = ResidentMatched::new(
            gpu,
            &ResidentMatchedInput {
                physical: self.physical.resident_input()?,
                occupied: self.nocc,
                native: n0,
                external: nq,
                frame: self.frame.as_slice(),
                native_coeff: self.native_coeff.as_slice(),
                native_fock: native_fock.as_slice(),
                native_energy,
                ao_eri: &self.physical.eri,
                dipoles: &dipoles,
                fragments: &fragments,
                fragment_pairs: &fragment_pairs,
                rotation_mask: &rotation_mask,
                periodic: !matches!(self.physical.structure.periodic, PeriodicBoundary::None),
            },
            initial,
            grad_tol,
        )?;
        let result = graph.minimize(gpu, max_iter)?;
        let report = RevGxtbGpuReport {
            adapter: gpu.adapter_name().to_owned(),
            status_checkpoints: result.status_checkpoints,
            control_readback_bytes: 16 * result.status_checkpoints,
            terminal_materializations: 1,
            coupled_cluster_fragments: result.cc_states.len(),
        };
        Ok((
            result.coordinates,
            result.evaluation,
            result.iterations,
            report,
        ))
    }
}
