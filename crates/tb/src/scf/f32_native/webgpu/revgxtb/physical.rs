//! Complete omegaB97M-V electronic evaluation in persistent GPU buffers.
use super::vv10_resident::ResidentVv10;
use super::*;
use crate::xtb::revgxtb::{Vv10Parameters, Vv10Plan};

/// Geometry-only data. No electronic intermediates are evaluated by this input packer.
pub(crate) struct ResidentPhysicalInput<'a> {
    pub(crate) hcore: &'a [f64],
    pub(crate) weights: &'a [f64],
    pub(crate) vv_plan: &'a Vv10Plan,
    pub(crate) vv_indices: &'a [usize],
    pub(crate) vv_weights: &'a [f64],
    pub(crate) nuclear: f64,
}

pub(super) struct ResidentPhysical {
    parameters: wgpu::Buffer,
    geometry: wgpu::Buffer,
    zero_probe: wgpu::Buffer,
    mo: wgpu::Buffer,
    moments: wgpu::Buffer,
    semilocal: wgpu::Buffer,
    vv10: ResidentVv10,
    packed_density: wgpu::Buffer,
    packed_fock: wgpu::Buffer,
    factors: wgpu::Buffer,
    weighted: wgpu::Buffer,
    grid_energy: wgpu::Buffer,
    one_two_action: wgpu::Buffer,
    xc_action: wgpu::Buffer,
    partials: Option<wgpu::Buffer>,
    pub(super) density: wgpu::Buffer,
    pub(super) fock: wgpu::Buffer,
    pub(super) action: wgpu::Buffer,
    pub(super) energy: wgpu::Buffer,
    occupied: usize,
    chunks: usize,
}

impl ResidentPhysical {
    pub(super) fn new(
        gpu: &RevgxtbGpu,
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
            RevgxtbGpu::check_len(c, len, 1)?;
            c.create_output::<Ds>(label, len)
        };
        let chunks = (4 * ng).div_ceil(GRID_CONTRACTION_CHUNK);
        let partial_len = n
            .checked_mul(occupied)
            .and_then(|v| v.checked_mul(chunks))
            .ok_or_else(|| invalid("resident physical partial size overflow"))?;
        RevgxtbGpu::check_len(c, geometry.len(), 1)?;
        Ok(Self {
            parameters: c.create_uniform(
                "revgxtb physical shape",
                &[
                    to_u32(n, "AO count")?,
                    to_u32(occupied, "occupied count")?,
                    to_u32(ng, "grid count")?,
                    0,
                ],
            ),
            geometry: c.create_storage("revgxtb physical geometry", &pack(&geometry)?)?,
            zero_probe: output("revgxtb zero physical probe", n * n)?,
            mo: output("revgxtb resident grid orbitals", 4 * ng * occupied)?,
            moments: output("revgxtb resident grid moments", 6 * ng)?,
            semilocal: output("revgxtb resident semilocal potential", 4 * ng)?,
            vv10: ResidentVv10::new(
                gpu,
                input.vv_plan,
                input.vv_weights,
                input.vv_indices,
                ng,
                Vv10Parameters::WB97M_V,
                1e-10,
            )?,
            packed_density: output("revgxtb resident packed density", gpu.pairs)?,
            packed_fock: output("revgxtb resident packed Fock", gpu.pairs)?,
            factors: output("revgxtb resident XC factors", 5 * ng)?,
            weighted: output("revgxtb resident weighted orbitals", 4 * ng * occupied)?,
            grid_energy: output("revgxtb resident grid energy", ng)?,
            one_two_action: output("revgxtb resident one/two action", n * occupied)?,
            xc_action: output("revgxtb resident XC action", n * occupied)?,
            partials: if chunks > 1 {
                Some(output("revgxtb resident XC partials", partial_len)?)
            } else {
                None
            },
            density: output("revgxtb resident density", n * n)?,
            fock: output("revgxtb resident Fock", n * n)?,
            action: output("revgxtb resident occupied action", n * occupied)?,
            energy: output("revgxtb resident physical energy", 2)?,
            occupied,
            chunks,
        })
    }

    fn dispatch(
        &self,
        gpu: &RevgxtbGpu,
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
        gpu: &RevgxtbGpu,
        encoder: &mut impl CommandSink,
        occupied: &wgpu::Buffer,
        probe: Option<&wgpu::Buffer>,
    ) -> Result<()> {
        let (n, ng, no) = (gpu.n, gpu.grids, self.occupied);
        let probe = probe.unwrap_or(&self.zero_probe);
        self.dispatch(
            gpu,
            encoder,
            "revgxtb_physical_density_main",
            &[(1, occupied), (6, &self.density), (7, &self.packed_density)],
            n.pow(2).div_ceil(64) as u32,
        )?;
        gpu.encode(
            encoder,
            "revgxtb_matmul_main",
            [gpu.pairs, 1, gpu.pairs, 0],
            &gpu.g_kernel,
            Some(&self.packed_density),
            &self.packed_fock,
        )?;
        self.dispatch(
            gpu,
            encoder,
            "revgxtb_physical_fock_main",
            &[
                (1, &self.packed_fock),
                (2, probe),
                (5, &self.geometry),
                (6, &self.fock),
            ],
            n.pow(2).div_ceil(64) as u32,
        )?;
        gpu.encode(
            encoder,
            "revgxtb_matmul_main",
            [4 * ng, no, n, 2],
            &gpu.val_grad,
            Some(occupied),
            &self.mo,
        )?;
        gpu.encode(
            encoder,
            "revgxtb_grid_density_main",
            [ng, no, 0, 8],
            &self.mo,
            None,
            &self.moments,
        )?;
        gpu.encode_wb97mv(encoder, ng, &self.moments, &self.semilocal)?;
        self.vv10.encode(gpu, encoder, &self.moments)?;
        self.dispatch(
            gpu,
            encoder,
            "revgxtb_physical_factors_main",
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
        gpu.encode(
            encoder,
            "revgxtb_grid_weight_main",
            [ng, no, 0, 0],
            &self.mo,
            Some(&self.factors),
            &self.weighted,
        )?;
        gpu.encode(
            encoder,
            "revgxtb_matmul_main",
            [no, n, 4 * ng, if self.chunks > 1 { 5 } else { 1 }],
            &self.weighted,
            Some(&gpu.val_grad),
            self.partials.as_ref().unwrap_or(&self.xc_action),
        )?;
        if let Some(partials) = &self.partials {
            gpu.encode(
                encoder,
                "revgxtb_grid_reduce_main",
                [no, n, self.chunks, 0],
                partials,
                None,
                &self.xc_action,
            )?;
        }
        gpu.encode(
            encoder,
            "revgxtb_matmul_main",
            [no, n, n, 0],
            occupied,
            Some(&self.fock),
            &self.one_two_action,
        )?;
        self.dispatch(
            gpu,
            encoder,
            "revgxtb_physical_add_main",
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
            "revgxtb_physical_energy_main",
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

impl RevgxtbGpu {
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
        let c = self
            .context
            .create_storage("resident occupied orbitals", &pack(coefficients)?)?;
        let probe = potential
            .map(|v| {
                self.context
                    .create_storage("resident physical probe", &pack(v)?)
            })
            .transpose()?;
        let mut commands = RecordedCommands::default();
        graph.encode(self, &mut commands, &c, probe.as_ref())?;
        let mut encoder = self
            .context
            .device
            .create_command_encoder(&Default::default());
        commands.encode(&self.context, &mut encoder);
        self.context
            .begin_readback_many(
                encoder,
                &[
                    (&graph.energy, 16),
                    (&graph.action, self.n * occupied * 8),
                    (&graph.fock, self.n * self.n * 8),
                    (&graph.density, self.n * self.n * 8),
                ],
                "resident physical terminal result",
            )?
            .finish(|s| {
                let e = unpack(s[0], 2)?;
                Ok((
                    e[0],
                    e[1],
                    unpack(s[1], self.n * occupied)?,
                    unpack(s[2], self.n * self.n)?,
                    unpack(s[3], self.n * self.n)?,
                ))
            })
    }
}
