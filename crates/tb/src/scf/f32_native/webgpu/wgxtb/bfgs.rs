//! GPU-owned L-BFGS state. The host only submits work and observes integer status.
use super::*;

const LBFGS_HISTORY: usize = 8;

pub(super) struct ResidentBfgs {
    parameters: wgpu::Buffer,
    settings: wgpu::Buffer,
    mask: wgpu::Buffer,
    history: wgpu::Buffer,
    vectors: wgpu::Buffer,
    scalars: wgpu::Buffer,
    pub(super) control: wgpu::Buffer,
    pub(super) accepted_x: wgpu::Buffer,
    pub(super) trial_x: wgpu::Buffer,
    pub(super) accepted_g: wgpu::Buffer,
    dim: usize,
    full: usize,
    keep_accepted_x: bool,
}

impl ResidentBfgs {
    pub(super) fn new(
        gpu: &WgxtbGpu,
        initial: &[f64],
        offset: usize,
        mask: &[u32],
        tolerance: f64,
    ) -> Result<Self> {
        let full = initial.len();
        let dim = full
            .checked_sub(offset)
            .ok_or_else(|| invalid("BFGS coordinate offset"))?;
        if dim == 0 || mask.len() != dim || !tolerance.is_finite() || tolerance <= 0.0 {
            return Err(invalid("invalid resident BFGS controls"));
        }
        let c = &gpu.context;
        let output = |label, len| -> Result<wgpu::Buffer> {
            WgxtbGpu::check_len(c, len, 1)?;
            c.create_output::<Ds>(label, len)
        };
        let history_len = WgxtbGpu::check_len(c, 2 * LBFGS_HISTORY, dim)?;
        Ok(Self {
            parameters: c.create_uniform(
                "wgxtb BFGS shape",
                &[
                    to_u32(dim, "BFGS dimension")?,
                    to_u32(offset, "BFGS offset")?,
                    to_u32(full, "BFGS full dimension")?,
                    0,
                ],
            ),
            settings: c.create_uniform(
                "wgxtb BFGS controls",
                &<[Ds; 6]>::try_from(pack(&[tolerance, 0.3, 1e-14, 1e-4, 2e-13, 0.0])?)
                    .map_err(|_| invalid("BFGS control layout"))?,
            ),
            mask: c.create_storage("wgxtb fragment rotation mask", mask)?,
            history: output("wgxtb resident L-BFGS history", history_len)?,
            vectors: output("wgxtb resident BFGS vectors", 3 * dim)?,
            scalars: output("wgxtb resident BFGS scalars", 24)?,
            control: c.create_output::<u32>("wgxtb resident optimizer status", 8)?,
            accepted_x: output("wgxtb resident accepted coordinates", full)?,
            trial_x: c.create_mutable_readback_storage(
                "wgxtb resident trial coordinates",
                &pack(initial)?,
            )?,
            accepted_g: output("wgxtb resident accepted gradient", full)?,
            dim,
            full,
            keep_accepted_x: false,
        })
    }
    pub(super) fn take_accepted_x(mut self) -> wgpu::Buffer {
        self.keep_accepted_x = true;
        self.accepted_x.clone()
    }
    fn dispatch(
        &self,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
        entry: &str,
        bindings: &[(u32, &wgpu::Buffer)],
        len: usize,
    ) -> Result<()> {
        let kernel = find_kernel(entry)?;
        let groups = to_u32(
            len.div_ceil(kernel.workgroup_size[0] as usize),
            "BFGS dispatch",
        )?;
        let limit = gpu.context.limits().max_compute_workgroups_per_dimension;
        let columns = groups.min(limit);
        let rows = groups.div_ceil(columns.max(1));
        if rows > limit {
            return Err(invalid("BFGS dispatch exceeds device limit"));
        }
        let mut all = Vec::with_capacity(bindings.len() + 1);
        all.push((0, &self.parameters));
        all.extend_from_slice(bindings);
        encoder.dispatch(&gpu.context, kernel, &all, [columns, rows, 1]);
        Ok(())
    }
    pub(super) fn initialize(
        &self,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
        _diagonal: &wgpu::Buffer,
        gradient: &wgpu::Buffer,
        energy: &wgpu::Buffer,
        status: &wgpu::Buffer,
    ) -> Result<()> {
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_bfgs_initialize_main",
            &[
                (1, &self.accepted_x),
                (2, &self.trial_x),
                (3, &self.accepted_g),
                (4, gradient),
            ],
            self.full,
        )?;
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_bfgs_init_main",
            &[
                (4, gradient),
                (8, &self.scalars),
                (9, &self.control),
                (10, &self.mask),
                (11, &self.settings),
                (12, energy),
                (13, status),
            ],
            64,
        )
    }
    pub(super) fn direction(
        &self,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
        diagonal: &wgpu::Buffer,
    ) -> Result<()> {
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_bfgs_dir_main",
            &[
                (3, &self.accepted_g),
                (5, diagonal),
                (6, &self.history),
                (7, &self.vectors),
                (8, &self.scalars),
                (9, &self.control),
                (10, &self.mask),
                (11, &self.settings),
            ],
            64,
        )
    }
    pub(super) fn trial(&self, gpu: &WgxtbGpu, encoder: &mut impl CommandSink) -> Result<()> {
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_bfgs_trial_main",
            &[
                (1, &self.accepted_x),
                (2, &self.trial_x),
                (7, &self.vectors),
                (8, &self.scalars),
            ],
            self.full,
        )
    }
    pub(super) fn decide(
        &self,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
        gradient: &wgpu::Buffer,
        energy: &wgpu::Buffer,
        status: &wgpu::Buffer,
    ) -> Result<()> {
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_bfgs_decide_main",
            &[
                (4, gradient),
                (8, &self.scalars),
                (9, &self.control),
                (11, &self.settings),
                (12, energy),
                (13, status),
            ],
            64,
        )?;
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_bfgs_secant_main",
            &[
                (1, &self.accepted_x),
                (2, &self.trial_x),
                (3, &self.accepted_g),
                (4, gradient),
                (7, &self.vectors),
                (8, &self.scalars),
                (9, &self.control),
                (10, &self.mask),
                (11, &self.settings),
            ],
            64,
        )?;
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_bfgs_update_main",
            &[
                (6, &self.history),
                (7, &self.vectors),
                (9, &self.control),
            ],
            self.dim,
        )?;
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_bfgs_commit_main",
            &[
                (1, &self.accepted_x),
                (2, &self.trial_x),
                (3, &self.accepted_g),
                (4, gradient),
                (8, &self.scalars),
                (9, &self.control),
                (12, energy),
            ],
            self.full,
        )
    }
    pub(super) fn checkpoint(
        &self,
        gpu: &WgxtbGpu,
        encoder: wgpu::CommandEncoder,
    ) -> Result<[u32; 4]> {
        let out = gpu
            .context
            .begin_readback_many(
                encoder,
                &[(&self.control, 16)],
                "wgxtb optimizer integer status",
            )?
            .finish(|s| {
                let words = pod_vec_from_bytes::<u32>(s[0], 4, "wgxtb optimizer status")?;
                Ok([words[0], words[1], words[2], words[3]])
            });
        gpu.context.reclaim_resources();
        out
    }
}

impl Drop for ResidentBfgs {
    fn drop(&mut self) {
        self.mask.destroy();
        self.history.destroy();
        self.vectors.destroy();
        self.scalars.destroy();
        self.control.destroy();
        if !self.keep_accepted_x {
            self.accepted_x.destroy();
        }
        self.trial_x.destroy();
        self.accepted_g.destroy();
    }
}
