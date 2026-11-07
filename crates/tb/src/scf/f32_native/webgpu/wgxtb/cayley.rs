//! Resident Cayley chart and analytic pullback, using existing DS GEMM kernels.
use super::*;

pub(super) struct ResidentCayley {
    parameters: wgpu::Buffer,
    gram: wgpu::Buffer,
    factors: wgpu::Buffer,
    rhs: wgpu::Buffer,
    w1: wgpu::Buffer,
    bw1: wgpu::Buffer,
    pub(super) coordinates: wgpu::Buffer,
    pub(super) inverse: wgpu::Buffer,
    pub(super) chart: wgpu::Buffer,
    pub(super) status: wgpu::Buffer,
    pub(super) occupied: usize,
    pub(super) virtuals: usize,
    offset: usize,
    keep_coordinates: bool,
    keep_status: bool,
}
impl ResidentCayley {
    pub(super) fn new(
        gpu: &WgxtbGpu,
        occupied: usize,
        virtuals: usize,
        offset: usize,
    ) -> Result<Self> {
        if occupied == 0 {
            return Err(invalid("empty occupied Cayley space"));
        }
        let c = &gpu.context;
        let output = |label: &str, len: usize| -> Result<wgpu::Buffer> {
            WgxtbGpu::check_len(c, len.max(1), 1)?;
            c.create_output::<Ds>(label, len.max(1))
        };
        WgxtbGpu::check_len(c, occupied, occupied + virtuals)?;
        Ok(Self {
            parameters: c.create_uniform(
                "wgxtb Cayley shape",
                &[
                    to_u32(occupied, "Cayley occupied")?,
                    to_u32(virtuals, "Cayley virtual")?,
                    to_u32(offset, "Cayley offset")?,
                    0,
                ],
            ),
            gram: output("wgxtb Cayley Gram", occupied * occupied)?,
            factors: output("wgxtb Cayley Cholesky", occupied * occupied)?,
            rhs: output("wgxtb Cayley pullback RHS", occupied * occupied)?,
            w1: output("wgxtb Cayley pullback W1", occupied * occupied)?,
            bw1: output("wgxtb Cayley pullback BW1", virtuals * occupied)?,
            coordinates: output("wgxtb Cayley coordinates", virtuals * occupied)?,
            inverse: output("wgxtb Cayley inverse", occupied * occupied)?,
            chart: output(
                "wgxtb Cayley occupied chart",
                (occupied + virtuals) * occupied,
            )?,
            status: c.create_output::<u32>("wgxtb Cayley status", 1)?,
            occupied,
            virtuals,
            offset,
            keep_coordinates: false,
            keep_status: false,
        })
    }
    pub(super) fn take_coordinates(mut self) -> wgpu::Buffer {
        self.keep_coordinates = true;
        self.coordinates.clone()
    }
    pub(super) fn take_status(mut self) -> wgpu::Buffer {
        self.keep_status = true;
        self.status.clone()
    }
    fn dispatch(
        &self,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
        entry: &str,
        bindings: &[(u32, &wgpu::Buffer)],
        groups: usize,
    ) -> Result<()> {
        if groups > gpu.context.limits().max_compute_workgroups_per_dimension as usize {
            return Err(invalid("Cayley dispatch exceeds device limit"));
        }
        let mut all = Vec::with_capacity(bindings.len() + 1);
        all.push((0, &self.parameters));
        all.extend_from_slice(bindings);
        encoder.dispatch(
            &gpu.context,
            find_kernel(entry)?,
            &all,
            [groups as u32, 1, 1],
        );
        Ok(())
    }
    pub(super) fn encode(
        &self,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
        coordinates: &wgpu::Buffer,
        check_rank: bool,
    ) -> Result<()> {
        let (o, v) = (self.occupied, self.virtuals);
        encoder.clear_buffer(&self.status, 0, None);
        if v > 0 {
            encoder.copy_buffer_to_buffer(
                coordinates,
                (self.offset * 8) as u64,
                &self.coordinates,
                0,
                (o * v * 8) as u64,
            );
            gpu.encode(
                encoder,
                "wgxtb_matmul_main",
                [o, o, v, 2],
                &self.coordinates,
                Some(&self.coordinates),
                &self.gram,
            )?;
        }
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_cayley_cholesky_main",
            &[(2, &self.gram), (4, &self.factors), (8, &self.status)],
            1,
        )?;
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_cayley_inverse_main",
            &[(4, &self.factors), (5, &self.inverse), (8, &self.status)],
            o.div_ceil(64),
        )?;
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_cayley_chart_main",
            &[
                (1, &self.coordinates),
                (5, &self.inverse),
                (6, &self.chart),
                (8, &self.status),
            ],
            ((o + v) * o).div_ceil(64),
        )?;
        if check_rank {
            self.dispatch(
                gpu,
                encoder,
                "wgxtb_cayley_rank_main",
                &[
                    (1, &self.coordinates),
                    (4, &self.factors),
                    (6, &self.chart),
                    (8, &self.status),
                ],
                1,
            )?;
        }
        Ok(())
    }
    pub(super) fn encode_frame(
        &self,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
        frame: &wgpu::Buffer,
        ao: usize,
        occupied: &wgpu::Buffer,
    ) -> Result<()> {
        gpu.encode(
            encoder,
            "wgxtb_matmul_main",
            [self.occupied, ao, self.occupied + self.virtuals, 1],
            &self.chart,
            Some(frame),
            occupied,
        )
    }
    pub(super) fn encode_pullback(
        &self,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
        stacked_m: &wgpu::Buffer,
        gradient: &wgpu::Buffer,
    ) -> Result<()> {
        let (o, v) = (self.occupied, self.virtuals);
        if v == 0 {
            return Ok(());
        }
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_cayley_rhs_main",
            &[(1, &self.coordinates), (2, stacked_m), (4, &self.rhs)],
            (o * o).div_ceil(64),
        )?;
        gpu.encode(
            encoder,
            "wgxtb_matmul_main",
            [o, o, o, 0],
            &self.inverse,
            Some(&self.rhs),
            &self.w1,
        )?;
        gpu.encode(
            encoder,
            "wgxtb_matmul_main",
            [v, o, o, 1],
            &self.coordinates,
            Some(&self.w1),
            &self.bw1,
        )?;
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_cayley_pullback_main",
            &[
                (2, stacked_m),
                (3, &self.w1),
                (4, &self.bw1),
                (5, &self.inverse),
                (6, &self.chart),
                (7, gradient),
            ],
            (o * v).div_ceil(64),
        )
    }
}

impl Drop for ResidentCayley {
    fn drop(&mut self) {
        self.gram.destroy();
        self.factors.destroy();
        self.rhs.destroy();
        self.w1.destroy();
        self.bw1.destroy();
        if !self.keep_coordinates {
            self.coordinates.destroy();
        }
        self.inverse.destroy();
        self.chart.destroy();
        if !self.keep_status {
            self.status.destroy();
        }
    }
}

#[cfg(test)]
impl WgxtbGpu {
    pub(crate) fn test_resident_cayley(
        &self,
        o: usize,
        v: usize,
        x: &[f64],
        m: &[f64],
        rank: bool,
    ) -> Result<(Vec<f64>, Vec<f64>, u32)> {
        let graph = ResidentCayley::new(self, o, v, 3)?;
        let mut data = vec![0.0; 3];
        data.extend_from_slice(x);
        let input = self
            .context
            .create_mutable_readback_storage("Cayley test input", &pack(&data)?)?;
        let mr = self
            .context
            .create_storage("Cayley test pullback input", &pack(m)?)?;
        let gradient = self
            .context
            .create_output::<Ds>("Cayley test gradient", 3 + o * v)?;
        let mut encoder = self
            .context
            .device
            .create_command_encoder(&Default::default());
        graph.encode(self, &mut encoder, &input, rank)?;
        graph.encode_pullback(self, &mut encoder, &mr, &gradient)?;
        self.context
            .begin_readback_many(
                encoder,
                &[
                    (&graph.chart, (o + v) * o * 8),
                    (&gradient, (3 + o * v) * 8),
                    (&graph.status, 4),
                ],
                "Cayley terminal test result",
            )?
            .finish(|s| {
                Ok((
                    unpack(s[0], (o + v) * o)?,
                    unpack(s[1], 3 + o * v)?[3..].to_vec(),
                    pod_vec_from_bytes::<u32>(s[2], 1, "Cayley status")?[0],
                ))
            })
    }
}
