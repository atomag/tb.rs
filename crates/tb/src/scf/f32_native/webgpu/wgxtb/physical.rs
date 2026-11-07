//! Complete omegaB97M-V electronic evaluation in persistent GPU buffers.
use super::vv10_resident::ResidentVv10;
use super::*;
use crate::xtb::wgxtb::{Vv10Parameters, Vv10Plan};

/// Geometry-only data. No electronic intermediates are evaluated by this input packer.
pub(crate) struct ResidentPhysicalInput<'a> {
    pub(crate) hcore: &'a [f64],
    pub(crate) weights: &'a [f64],
    pub(crate) vv_plan: &'a Vv10Plan,
    pub(crate) vv_indices: &'a [usize],
    pub(crate) vv_weights: &'a [f64],
    pub(crate) nuclear: f64,
}

const GRID_TILE_POINTS: usize = 1024;

pub(super) struct ResidentPhysical {
    parameters: wgpu::Buffer,
    geometry: wgpu::Buffer,
    zero_probe: wgpu::Buffer,
    val_grad_tile: wgpu::Buffer,
    mo_tile: wgpu::Buffer,
    moments: wgpu::Buffer,
    semilocal: wgpu::Buffer,
    vv10: ResidentVv10,
    packed_density: wgpu::Buffer,
    packed_fock: wgpu::Buffer,
    factors: wgpu::Buffer,
    grid_energy: wgpu::Buffer,
    one_two_action: wgpu::Buffer,
    xc_action: wgpu::Buffer,
    pub(super) density: wgpu::Buffer,
    pub(super) fock: wgpu::Buffer,
    pub(super) action: wgpu::Buffer,
    pub(super) energy: wgpu::Buffer,
    occupied: usize,
    keep_density: bool,
}

impl ResidentPhysical {
    pub(super) fn new(
        gpu: &WgxtbGpu,
        occupied: usize,
        input: &ResidentPhysicalInput<'_>,
    ) -> Result<Self> {
        let (n, ng) = (gpu.n, gpu.grids);
        let c = &gpu.context;
        if occupied == 0
            || occupied > n
            || input.hcore.len() != n * n
            || input.weights.len() != ng
            || input.vv_indices.len() != input.vv_weights.len()
            || input.vv_indices.iter().any(|&g| g >= ng)
        {
            return Err(invalid("resident physical input shape mismatch"));
        }
        let mut geometry = input.hcore.to_vec();
        geometry.extend_from_slice(input.weights);
        let mut vv_weights = vec![0.0; ng];
        for (&g, &w) in input.vv_indices.iter().zip(input.vv_weights) {
            vv_weights[g] = w;
        }
        geometry.extend(vv_weights);
        geometry.extend([input.nuclear, 1e-12]);
        let output = |label, len| -> Result<wgpu::Buffer> {
            WgxtbGpu::check_len(c, len, 1)?;
            c.create_output::<Ds>(label, len)
        };
        let tile_points = ng.min(GRID_TILE_POINTS);
        WgxtbGpu::check_len(c, geometry.len(), 1)?;
        Ok(Self {
            parameters: c.create_uniform(
                "wgxtb physical shape",
                &[
                    to_u32(n, "AO count")?,
                    to_u32(occupied, "occupied count")?,
                    to_u32(ng, "grid count")?,
                    0,
                ],
            ),
            geometry: upload_ds(c, "wgxtb physical geometry", &geometry)?,
            zero_probe: output("wgxtb zero physical probe", n * n)?,
            val_grad_tile: output(
                "wgxtb resident AO tile",
                (4 * tile_points * n).max(n * occupied.max(1)),
            )?,
            mo_tile: output("wgxtb resident grid orbital tile", 4 * tile_points * occupied)?,
            moments: output("wgxtb resident grid moments", 6 * ng)?,
            semilocal: output("wgxtb resident semilocal potential", 4 * ng)?,
            vv10: ResidentVv10::new(
                gpu,
                input.vv_plan,
                input.vv_weights,
                input.vv_indices,
                ng,
                Vv10Parameters::WB97M_V,
                1e-10,
            )?,
            packed_density: output("wgxtb resident packed density", gpu.pairs)?,
            packed_fock: output("wgxtb resident packed Fock", gpu.pairs)?,
            factors: output("wgxtb resident XC factors", 5 * ng)?,
            grid_energy: output("wgxtb resident grid energy", ng)?,
            one_two_action: output("wgxtb resident one/two action", n * occupied)?,
            xc_action: output("wgxtb resident XC action", n * occupied)?,
            density: output("wgxtb resident density", n * n)?,
            fock: output("wgxtb resident Fock", n * n)?,
            action: output("wgxtb resident occupied action", n * occupied)?,
            energy: output("wgxtb resident physical energy", 2)?,
            occupied,
            keep_density: false,
        })
    }

    pub(super) fn take_density(mut self) -> wgpu::Buffer {
        self.keep_density = true;
        self.density.clone()
    }

    fn dispatch(
        &self,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
        entry: &str,
        bindings: &[(u32, &wgpu::Buffer)],
        groups: u32,
    ) -> Result<()> {
        if groups > gpu.context.limits().max_compute_workgroups_per_dimension {
            return Err(invalid("resident physical dispatch exceeds device limit"));
        }
        let mut all = Vec::with_capacity(bindings.len() + 1);
        all.push((0, &self.parameters));
        all.extend_from_slice(bindings);
        encoder.dispatch(&gpu.context, find_kernel(entry)?, &all, [groups, 1, 1]);
        Ok(())
    }

    pub(super) fn encode(
        &self,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
        occupied: &wgpu::Buffer,
        probe: Option<&wgpu::Buffer>,
    ) -> Result<()> {
        let (n, ng, no) = (gpu.n, gpu.grids, self.occupied);
        let probe = probe.unwrap_or(&self.zero_probe);
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_physical_density_main",
            &[(1, occupied), (6, &self.density), (7, &self.packed_density)],
            n.pow(2).div_ceil(64) as u32,
        )?;
        if let Some(ri) = &gpu.ri {
            let tile_points = GRID_TILE_POINTS.min(ng).max(1);
            let aux_tile = (4 * tile_points / no.max(1)).clamp(1, 64);
            gpu.encode_ri_fock_1e2e(
                encoder,
                ri,
                occupied,
                no,
                &self.packed_density,
                &self.geometry,
                probe,
                &self.val_grad_tile,
                aux_tile,
                &self.fock,
                0,
            )?;
        } else {
            gpu.encode(
                encoder,
                "wgxtb_matmul_main",
                [gpu.pairs, 1, gpu.pairs, 16],
                &gpu.g_kernel,
                Some(&self.packed_density),
                &self.packed_fock,
            )?;
            self.dispatch(
                gpu,
                encoder,
                "wgxtb_physical_fock_main",
                &[
                    (1, &self.packed_fock),
                    (2, probe),
                    (5, &self.geometry),
                    (6, &self.fock),
                ],
                n.pow(2).div_ceil(64) as u32,
            )?;
        }
        for g0 in (0..ng).step_by(GRID_TILE_POINTS) {
            let clen = (ng - g0).min(GRID_TILE_POINTS);
            gpu.encode_ao_tile(encoder, g0, clen, &self.val_grad_tile)?;
            gpu.encode(
                encoder,
                "wgxtb_matmul_main",
                [4 * clen, no, n, 2],
                &self.val_grad_tile,
                Some(occupied),
                &self.mo_tile,
            )?;
            gpu.encode(
                encoder,
                "wgxtb_grid_density_main",
                [clen, no, 0, 8 | (g0 << 8)],
                &self.mo_tile,
                None,
                &self.moments,
            )?;
        }
        gpu.encode_wb97mv(encoder, ng, &self.moments, &self.semilocal)?;
        self.vv10.encode(gpu, encoder, &self.moments)?;
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_physical_factors_main",
            &[
                (1, &self.moments),
                (2, &self.semilocal),
                (3, &self.vv10.output),
                (5, &self.geometry),
                (6, &self.factors),
                (7, &self.grid_energy),
            ],
            ng.div_ceil(64) as u32,
        )?;
        let multi_tile = ng > GRID_TILE_POINTS;
        for (tile_idx, g0) in (0..ng).step_by(GRID_TILE_POINTS).enumerate() {
            let clen = (ng - g0).min(GRID_TILE_POINTS);
            if multi_tile {
                gpu.encode_ao_tile(encoder, g0, clen, &self.val_grad_tile)?;
                gpu.encode(
                    encoder,
                    "wgxtb_matmul_main",
                    [4 * clen, no, n, 2],
                    &self.val_grad_tile,
                    Some(occupied),
                    &self.mo_tile,
                )?;
            }
            gpu.encode(
                encoder,
                "wgxtb_grid_weight_main",
                [clen, no, 0, g0 << 8],
                &self.factors,
                None,
                &self.mo_tile,
            )?;
            let flags = if tile_idx == 0 { 1 } else { 1 | 32 };
            gpu.encode(
                encoder,
                "wgxtb_matmul_main",
                [no, n, 4 * clen, flags],
                &self.mo_tile,
                Some(&self.val_grad_tile),
                &self.xc_action,
            )?;
        }
        gpu.encode(
            encoder,
            "wgxtb_matmul_main",
            [no, n, n, 0],
            occupied,
            Some(&self.fock),
            &self.one_two_action,
        )?;
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_physical_add_main",
            &[
                (1, &self.one_two_action),
                (2, &self.xc_action),
                (6, &self.action),
            ],
            (n * no).div_ceil(64) as u32,
        )?;
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_physical_energy_main",
            &[
                (1, &self.density),
                (2, &self.fock),
                (3, probe),
                (4, &self.grid_energy),
                (5, &self.geometry),
                (8, &self.energy),
            ],
            1,
        )?;
        Ok(())
    }
}

impl Drop for ResidentPhysical {
    fn drop(&mut self) {
        self.geometry.destroy();
        self.zero_probe.destroy();
        self.val_grad_tile.destroy();
        self.mo_tile.destroy();
        self.moments.destroy();
        self.semilocal.destroy();
        self.packed_density.destroy();
        self.packed_fock.destroy();
        self.factors.destroy();
        self.grid_energy.destroy();
        self.one_two_action.destroy();
        self.xc_action.destroy();
        if !self.keep_density {
            self.density.destroy();
        }
        self.fock.destroy();
        self.action.destroy();
        self.energy.destroy();
    }
}

impl WgxtbGpu {
    pub(crate) fn evaluate_resident_physical(
        &self,
        input: &ResidentPhysicalInput<'_>,
        occupied: usize,
        coefficients: &[f64],
        potential: Option<&[f64]>,
    ) -> Result<(f64, f64, Vec<f64>, Vec<f64>, Vec<f64>)> {
        if coefficients.len() != Self::check_len(&self.context, self.n, occupied)?
            || potential.is_some_and(|v| v.len() != self.n * self.n)
        {
            return Err(invalid("resident physical electronic input shape mismatch"));
        }
        let graph = ResidentPhysical::new(self, occupied, input)?;
        let c = upload_ds(&self.context, "wgxtb occupied orbitals", coefficients)?;
        let probe = potential
            .map(|v| upload_ds(&self.context, "wgxtb physical probe", v))
            .transpose()?;
        let mut commands = RecordedCommands::default();
        graph.encode(self, &mut commands, &c, probe.as_ref())?;
        let mut encoder = self
            .context
            .device
            .create_command_encoder(&Default::default());
        commands.encode(&self.context, &mut encoder);
        drop(commands);
        let ticket = self.context.begin_readback_many(
            encoder,
            &[
                (&graph.energy, 16),
                (&graph.action, self.n * occupied * 8),
                (&graph.fock, self.n * self.n * 8),
                (&graph.density, self.n * self.n * 8),
            ],
            "resident physical terminal result",
        )?;
        let out = ticket.finish(|s| {
            let e = unpack(s[0], 2)?;
            Ok((
                e[0],
                e[1],
                unpack(s[1], self.n * occupied)?,
                unpack(s[2], self.n * self.n)?,
                unpack(s[3], self.n * self.n)?,
            ))
        });
        c.destroy();
        if let Some(probe) = &probe {
            probe.destroy();
        }
        drop(graph);
        self.context.reclaim_resources();
        out
    }
}
