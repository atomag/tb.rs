//! Occupied-factor physical residual and gauge-invariant Pulay source.
use super::resident_dispatch::{resident_dispatch, ResidentDispatch};
use super::*;

pub(super) struct OccupiedGraph {
    cycle: Vec<ResidentDispatch>,
    weighted: Vec<ResidentDispatch>,
    pub(super) density: wgpu::Buffer,
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use ndarray::{Array2, ArrayView2};

    #[test]
    fn occupied_factor_residual_and_pulay_match_noncanonical_f64() {
        let context = WebGpuContext::request_blocking().expect("GPU required");
        // Noncanonical occupied block plus occupied/virtual coupling ensures
        // the residual is nonzero and diagonal eigenvalue weighting is wrong.
        let n = 5;
        let r = 2;
        let s = Array2::from_diag(&ndarray::arr1(&[1.0_f64, 2.0, 3.0, 4.0, 5.0]));
        let c = Array2::from_diag(&s.diag().mapv(|v| 1.0 / v.sqrt()));
        let f = Array2::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                (i + 1) as f64 * -0.4
            } else {
                0.03 * (i + j + 1) as f64
            }
        });
        let cb = context
            .create_storage(
                "test occupied C",
                &c.iter().map(|v| *v as f32).collect::<Vec<_>>(),
            )
            .unwrap();
        let sb = context
            .create_storage(
                "test occupied S",
                &s.iter().map(|v| *v as f32).collect::<Vec<_>>(),
            )
            .unwrap();
        let fb = context
            .create_storage(
                "test occupied F",
                &f.iter().map(|v| *v as f32).collect::<Vec<_>>(),
            )
            .unwrap();
        let state = context
            .create_mutable_readback_storage("test occupied state", &[0_u32; 8])
            .unwrap();
        let graph = OccupiedGraph::new(&context, n, r, &cb, &fb, &sb, &state, 0.0).unwrap();
        let mut encoder = context.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            graph.encode_cycle(&context, &mut pass, &mut ResidentDispatchCursor::direct());
        }
        graph.encode_weighted(&context, &mut encoder);
        let (actual, residual) = context
            .begin_readback_many(
                encoder,
                &[(&graph.density, n * n * 4), (&state, 32)],
                "occupied oracle",
            )
            .unwrap()
            .wait_decode(|b| {
                Ok((
                    pod_vec_from_bytes::<f32>(b[0], n * n, "W")?,
                    pod_slice_from_bytes::<f32>(b[1], 8, "state")?[5],
                ))
            })
            .unwrap();
        let co = c.slice(ndarray::s![.., ..r]);
        let ho = co.t().dot(&f.dot(&co));
        let expected = co.dot(&ho).dot(&co.t()) * 2.0;
        let actual = ArrayView2::from_shape((n, n), &actual).unwrap();
        assert!(actual
            .iter()
            .zip(expected.iter())
            .all(|(a, b)| (f64::from(*a) - b).abs() < 2e-7));
        let expected_r = crate::scf::orbital_gradient::occupied_stationarity_max(
            f.view(),
            c.view(),
            s.view(),
            r,
        )
        .unwrap();
        assert!(expected_r > 0.05 && (f64::from(residual) - expected_r).abs() < 2e-7);
    }
}

impl OccupiedGraph {
    pub(super) fn new(
        context: &WebGpuContext,
        n: usize,
        occupied: usize,
        coefficients: &wgpu::Buffer,
        fock: &wgpu::Buffer,
        overlap: &wgpu::Buffer,
        state: &wgpu::Buffer,
        density_threshold: f32,
    ) -> Result<Self> {
        if occupied == 0 || occupied >= n {
            return Err(Error::InvalidInput(
                "occupied force graph requires occupied and virtual orbitals".into(),
            ));
        }
        let params =
            context.create_uniform(
            "occupied force params",
            &[n as u32, occupied as u32, 0, density_threshold.to_bits()],
        );
        let fc = context.create_output::<[f32; 2]>("occupied F C", n * occupied)?;
        let sc = context.create_output::<[f32; 2]>("occupied S C", n * occupied)?;
        let h = context.create_output::<[f32; 2]>("occupied projected F", occupied * occupied)?;
        let residual = context.create_output::<f32>("occupied residual", n * occupied)?;
        let density = context.create_output::<f32>("occupied weighted density", n * n)?;
        let rectangle = linear_workgroups_2d(div_ceil((n * occupied) as u32, 64));
        let cycle = vec![
            resident_dispatch(
                context,
                "occupied products",
                "occupied_products_main",
                &[
                    (0, &params),
                    (1, coefficients),
                    (2, fock),
                    (3, overlap),
                    (4, &fc),
                    (5, &sc),
                    (8, state),
                ],
                rectangle,
            )?,
            resident_dispatch(
                context,
                "occupied projection",
                "occupied_projection_main",
                &[(0, &params), (1, coefficients), (4, &fc), (6, &h), (8, state)],
                linear_workgroups_2d(div_ceil((occupied * occupied) as u32, 64)),
            )?,
            resident_dispatch(
                context,
                "occupied residual",
                "occupied_residual_main",
                &[(0, &params), (4, &fc), (5, &sc), (6, &h), (7, &residual), (8, state)],
                rectangle,
            )?,
            resident_dispatch(
                context,
                "occupied residual reduction",
                "occupied_residual_reduce_main",
                &[(0, &params), (7, &residual), (8, state)],
                [1, 1, 1],
            )?,
        ];
        let weighted = vec![
            resident_dispatch(
                context,
                "occupied weighted factor",
                "occupied_weighted_factor_main",
                &[(0, &params), (1, coefficients), (4, &fc), (6, &h)],
                rectangle,
            )?,
            resident_dispatch(
                context,
                "occupied weighted density",
                "occupied_weighted_density_main",
                &[(0, &params), (1, coefficients), (4, &fc), (9, &density)],
                linear_workgroups_2d(div_ceil((n * n) as u32, 64)),
            )?,
        ];
        Ok(Self {
            cycle,
            weighted,
            density,
        })
    }
    pub(super) fn append_dispatches(&self, target: &mut Vec<ResidentDispatchIndirectArgs>) {
        target.extend(self.cycle.iter().map(|p| ResidentDispatchIndirectArgs::from(p.workgroups)));
    }
    pub(super) fn encode_cycle(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        for p in &self.cycle {
            pass.set_pipeline(&p.pipeline);
            pass.set_bind_group(0, &p.bind_group, &[]);
            cursor.dispatch(pass, p.workgroups);
            context.telemetry.record_dispatch();
        }
    }
    pub(super) fn encode_weighted(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for p in &self.weighted {
            pass.set_pipeline(&p.pipeline);
            pass.set_bind_group(0, &p.bind_group, &[]);
            pass.dispatch_workgroups(p.workgroups[0], p.workgroups[1], p.workgroups[2]);
            context.telemetry.record_dispatch();
        }
    }
}
