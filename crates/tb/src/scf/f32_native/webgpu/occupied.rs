//! Occupied-factor physical residual and gauge-invariant Pulay source.
use super::resident_dispatch::{resident_dispatch, ResidentDispatch};
use super::*;

pub(super) struct OccupiedGraph {
    cycle: Vec<ResidentDispatch>,
    weighted: Vec<ResidentDispatch>,
    pub(super) density: wgpu::Buffer,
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
        max_cycles: usize,
    ) -> Result<Self> {
        if occupied == 0 || occupied >= n {
            return Err(Error::InvalidInput(
                "occupied force graph requires occupied and virtual orbitals".into(),
            ));
        }
        let params = context.create_uniform(
            "occupied force params",
            &[n as u32, occupied as u32, 0, density_threshold.to_bits(),
              to_u32(max_cycles, "occupied force cycle limit")?],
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
    pub(super) fn cycle_dispatch_count(&self) -> usize {
        self.cycle.len()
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
    /// Force acceptance requires the current projection. Inactive cycles
    /// leave it intact. The weighted factor overwrites FC but preserves H
    /// and the coefficients for deferred or repeated materialization.
    pub(super) fn encode_weighted_from_projection(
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
