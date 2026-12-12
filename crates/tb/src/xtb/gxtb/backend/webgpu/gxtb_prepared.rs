#[path = "integral_tiles.rs"]
pub(super) mod integral_tiles;
use super::*;
use crate::error::{Error, Result};
use integral_tiles::IntegralTiles;
use std::sync::Arc;

/// An in-flight integral readback. It owns its staging buffer and device
/// handles, so it may be finished on any thread while the GPU keeps working.
pub(crate) struct GxtbIntegralReadback {
    ticket: ReadbackTicket,
}

impl GxtbIntegralReadback {
    pub(crate) fn finish(
        self,
        basis: &crate::basis::BasisSet,
        resident: &GxtbOneElectronResident,
    ) -> Result<crate::electronic::integrals::HamiltonianIntegrals> {
        self.ticket.finish(|slices| {
            WebGpuContext::decode_gxtb_integral_records(basis, resident, slices[0])
        })
    }
}

#[derive(Debug, Clone)]
pub(crate) struct GxtbOneElectronResident {
    pub(super) periodic_geometry: Option<Arc<super::gxtb_periodic::PeriodicResponseGeometry>>,
    pub(crate) nao: usize,
    pub(crate) hamiltonian: wgpu::Buffer,
    pub(crate) overlap: wgpu::Buffer,
    pub(crate) integrals: wgpu::Buffer,
    pub(crate) integral_tiles: Option<Arc<IntegralTiles>>,
}

impl GxtbOneElectronResident {
    pub(crate) fn integral_record_count(&self) -> usize {
        self.integral_tiles
            .as_ref()
            .map_or(self.nao * self.nao, |tiles| tiles.record_count)
    }
}

impl WebGpuContext {
    pub(crate) fn materialize_gxtb_overlap(
        &self,
        resident: &GxtbOneElectronResident,
    ) -> Result<ndarray::Array2<f64>> {
        let n = resident.nao;
        let square = n
            .checked_mul(n)
            .ok_or_else(|| Error::InvalidInput("device overlap matrix extent overflow".into()))?;
        self.readback_many(
            &[(&resident.overlap, square * size_of::<f32>())],
            "device overlap host view",
            |slices| {
                let values = pod_vec_from_bytes::<f32>(slices[0], square, "device overlap")?;
                let mut overlap = ndarray::Array2::from_shape_vec(
                    (n, n),
                    values.into_iter().map(f64::from).collect(),
                )
                .map_err(|error| Error::InvalidInput(format!("reshape device overlap: {error}")))?;
                symmetrize_device_matrix(&mut overlap);
                Ok(overlap)
            },
        )
    }

    fn decode_gxtb_integral_records(
        basis: &crate::basis::BasisSet,
        resident: &GxtbOneElectronResident,
        bytes: &[u8],
    ) -> Result<crate::electronic::integrals::HamiltonianIntegrals> {
        use crate::electronic::integrals::HamiltonianIntegrals;
        let packed = pod_slice_from_bytes::<[f32; 10]>(
            bytes,
            resident.integral_record_count(),
            "device integrals",
        )?;
        let mut integrals = if let Some(tiles) = resident.integral_tiles.as_ref() {
            HamiltonianIntegrals::from_record_reader(basis, |row, col, c| {
                tiles.component(packed, row, col, c)
            })?
        } else {
            HamiltonianIntegrals::from_interleaved_f32(basis, packed, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])?
        };
        symmetrize_device_matrix(&mut integrals.overlap);
        Ok(integrals)
    }

    /// Queue the device-to-staging copy of the overlap and multipole integral
    /// records. The copy runs in queue order on the GPU; decoding is deferred to
    /// `GxtbIntegralReadback::finish`, which can run on another host thread.
    pub(crate) fn begin_gxtb_integral_readback(
        &self,
        basis: &crate::basis::BasisSet,
        resident: &GxtbOneElectronResident,
    ) -> Result<GxtbIntegralReadback> {
        if basis.nao() != resident.nao {
            return Err(Error::InvalidInput("device integral basis mismatch".into()));
        }
        let ticket = self.begin_readback_many_after_submit(
            &[(
                &resident.integrals,
                resident.integral_record_count() * size_of::<[f32; 10]>(),
            )],
            "device integral host view",
        )?;
        Ok(GxtbIntegralReadback { ticket })
    }

    pub(crate) fn materialize_gxtb_one_electron(
        &self,
        basis: &crate::basis::BasisSet,
        resident: &GxtbOneElectronResident,
    ) -> Result<(
        crate::xtb::gxtb::one_electron::Hamiltonian,
        crate::electronic::integrals::HamiltonianIntegrals,
    )> {
        use ndarray::Array2;
        let n = resident.nao;
        if basis.nao() != n {
            return Err(Error::InvalidInput(
                "device one-electron basis mismatch".into(),
            ));
        }
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("device one-electron matrix extent overflow".into())
        })?;
        self.readback_many(
            &[
                (&resident.hamiltonian, square * size_of::<f32>()),
                (
                    &resident.integrals,
                    resident.integral_record_count() * size_of::<[f32; 10]>(),
                ),
            ],
            "device one-electron host view",
            |slices| {
                let h0 = pod_slice_from_bytes::<f32>(slices[0], square, "device H0")?;
                let integrals = Self::decode_gxtb_integral_records(basis, resident, slices[1])?;
                let one_electron = crate::xtb::gxtb::one_electron::Hamiltonian {
                    h_eht: Array2::zeros((0, 0)),
                    h_h1_anisotropy: Array2::zeros((0, 0)),
                    h_acp: Array2::zeros((0, 0)),
                    hamiltonian: Array2::from_shape_fn((n, n), |(row, col)| {
                        f64::from(h0[row * n + col])
                    }),
                };
                Ok((one_electron, integrals))
            },
        )
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::xtb::gxtb::Model;
    use mctc::io::{read_structure, CoordinateUnit};
    use std::path::Path;

    #[test]
    fn lowdin_reports_rank_deficient_overlap() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        let overlap = context
            .create_mutable_readback_storage("singular overlap", &[1.0_f32; 4])
            .unwrap();
        let (matrix, status) = context.lowdin_from_overlap_f32(&overlap, 2).unwrap();
        assert_eq!(
            context
                .readback::<u32>(&status, 2, "singular Löwdin status")
                .unwrap(),
            [5, 1]
        );
        assert_eq!(
            context
                .readback::<f32>(&matrix, 4, "singular Löwdin matrix")
                .unwrap(),
            [0.0; 4]
        );
    }

    #[test]
    fn resident_one_electron_integrals_match_cpu() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        context.assert_sparse_eeqbc_descriptors();
        for fixture in [
            "tests/fixtures/gxtb/water/water.xyz",
            "tests/fixtures/gxtb/h2s_bent/h2s_bent.xyz",
            "tests/fixtures/gxtb/fecl2_high_spin/fecl2.xyz",
            "../../bench_data/caffeine.xyz",
        ] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(fixture);
            let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
            let model = Model::from_gxtb_tables(&structure).unwrap();
            let prepared = model
                .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
                .unwrap();
            let before = context.telemetry.snapshot();
            let device_prepared = model
                .prepare_resident_pre_scf_components(
                    &structure,
                    crate::xtb::gxtb::ResponseLevel::Energy,
                    &context,
                )
                .unwrap();
            assert!(device_prepared.repulsion_energies.is_none());
            assert!(device_prepared.repulsion_energy.is_none());
            assert!(device_prepared.scf_integrals.overlap.is_empty());
            assert!(device_prepared.one_electron.hamiltonian.is_empty());
            let resident = device_prepared.device_one_electron.as_ref().unwrap();
            assert_eq!(
                resident.integrals.size(),
                (40 * resident.nao * resident.nao) as u64
            );
            let after = context.telemetry.snapshot();
            assert_eq!(
                after.readback_calls, before.readback_calls,
                "device producer must retain its outputs"
            );
            let n = resident.nao;
            let (orthogonalizer, status) = context
                .lowdin_from_overlap_f32(&resident.overlap, n)
                .unwrap();
            let state = context
                .readback::<u32>(&status, 2, "test Löwdin status")
                .unwrap();
            assert_eq!(state, [0, n as u32], "{fixture} Löwdin status");
            let x = context
                .readback::<f32>(&orthogonalizer, n * n, "test Löwdin matrix")
                .unwrap();
            let x = ndarray::Array2::from_shape_vec((n, n), x.into_iter().map(f64::from).collect())
                .unwrap();
            let metric = x.t().dot(&prepared.scf_integrals.overlap.dot(&x));
            let metric_error = metric
                .indexed_iter()
                .map(|((row, col), value)| (value - if row == col { 1.0 } else { 0.0 }).abs())
                .fold(0.0_f64, f64::max);
            let s = context
                .readback::<f32>(&resident.overlap, n * n, "test device overlap")
                .unwrap();
            let s = ndarray::Array2::from_shape_vec((n, n), s.into_iter().map(f64::from).collect())
                .unwrap();
            let device_metric = x.t().dot(&s.dot(&x));
            let device_metric_error = device_metric
                .indexed_iter()
                .map(|((row, col), value)| (value - if row == col { 1.0 } else { 0.0 }).abs())
                .fold(0.0_f64, f64::max);
            let overlap_diagonal_error = (0..n)
                .map(|ao| (s[[ao, ao]] - prepared.scf_integrals.overlap[[ao, ao]]).abs())
                .fold(0.0_f64, f64::max);
            eprintln!("DEVICE_LOWDIN {fixture} metric_error={metric_error:e} device_metric_error={device_metric_error:e} overlap_diagonal_error={overlap_diagonal_error:e}");
            assert!(
                metric_error < 2.0e-5,
                "{fixture} metric error {metric_error:e}"
            );
            assert!(
                device_metric_error <= 5.0e-7,
                "{fixture} device metric error {device_metric_error:e}"
            );
            let actual = context
                .readback::<[f32; 10]>(&resident.integrals, n * n, "test device integrals")
                .unwrap();
            let dipole = prepared.scf_integrals.materialize_dipole_dense(n);
            let quadrupole = prepared.scf_integrals.materialize_quadrupole_dense(n);
            let mut max_error = [0.0_f64; 10];
            let mut max_reference = [0.0_f64; 10];
            for row in 0..n {
                for col in 0..n {
                    let value = actual[row * n + col];
                    let expected = std::iter::once(prepared.scf_integrals.overlap[[row, col]])
                        .chain(dipole.iter().map(|matrix| matrix[[row, col]]))
                        .chain(quadrupole.iter().map(|matrix| matrix[[row, col]]));
                    for (component, reference) in expected.enumerate() {
                        let index = component;
                        assert!(value[index].is_finite());
                        max_error[component] =
                            max_error[component].max((f64::from(value[index]) - reference).abs());
                        max_reference[component] = max_reference[component].max(reference.abs());
                    }
                }
            }
            eprintln!("DEVICE_INTEGRALS {fixture} error={max_error:?}");
            for component in 0..10 {
                assert!(
                    max_error[component] <= 2.0e-5 * (1.0 + max_reference[component]),
                    "{fixture} component {component}: error={}, scale={}",
                    max_error[component],
                    max_reference[component]
                );
            }
        }
    }
}
