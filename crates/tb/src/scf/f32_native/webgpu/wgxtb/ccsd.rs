//! Resident restricted CCSD, retaining the wgxtb spatial-orbital conventions.
use super::*;
use crate::xtb::wgxtb::RccsdOptions;
mod post;
mod prepare;
mod transform;
pub(super) use prepare::ResidentCcPreparation;
pub(crate) use prepare::{CcFragment, ResidentCcInput, ResidentCcOutput};

#[derive(Clone)]
pub(super) struct CcLayout {
    pub(super) words: [u32; 40],
    pub(super) eri_len: usize,
}
impl CcLayout {
    fn new(
        gpu: &WgxtbGpu,
        o: usize,
        v: usize,
        native_virtual: usize,
        options: &RccsdOptions,
    ) -> Result<Self> {
        if o == 0 || v == 0 || native_virtual > v {
            return Err(invalid("empty or invalid CC active space"));
        }
        let n1 = o
            .checked_mul(v)
            .ok_or_else(|| invalid("CC amplitude size overflow"))?;
        let n2 = n1
            .checked_mul(n1)
            .ok_or_else(|| invalid("CC amplitude size overflow"))?;
        let m = o
            .checked_add(v)
            .ok_or_else(|| invalid("CC orbital count overflow"))?;
        WgxtbGpu::check_len(&gpu.context, m.pow(2), m.pow(2))?;
        let mut w = [0u32; 40];
        let mut put = |i, value| -> Result<()> {
            w[i] = to_u32(value, "CC layout")?;
            Ok(())
        };
        put(0, o)?;
        put(1, v)?;
        put(2, n1)?;
        put(3, n2)?;
        put(4, n1 + n2)?;
        put(6, n1 + n1 * (n1 + 1) / 2)?;
        put(30, native_virtual)?;
        put(31, gpu.n)?;
        let mut eri_len = 0usize;
        for (field, len) in [
            (8, m * m),
            (9, m),
            (10, o.pow(4)),
            (11, o.pow(3) * v),
            (12, n2),
            (13, n2),
            (14, n2),
            (15, o * v.pow(3)),
            (7, v.pow(4)),
        ] {
            put(field, eri_len)?;
            eri_len = eri_len
                .checked_add(len)
                .ok_or_else(|| invalid("CC integral size overflow"))?;
        }
        let mut work_len = 0;
        for (field, len) in [
            (16, o * o),
            (17, v * v),
            (18, n1),
            (19, o * o),
            (20, v * v),
            (21, o.pow(4)),
            (22, n2),
            (23, n2),
        ] {
            put(field, work_len)?;
            work_len += len;
        }
        put(5, work_len)?;
        put(25, options.diis_space)?;
        for (i, value) in [
            options.level_shift,
            options.iterative_damping,
            options.conv_tol,
            options.conv_tol_normt,
        ]
        .into_iter()
        .enumerate()
        {
            let split = pack(&[value])?[0];
            w[32 + 2 * i] = split[0].to_bits();
            w[33 + 2 * i] = split[1].to_bits();
        }
        WgxtbGpu::check_len(&gpu.context, eri_len, 1)?;
        Ok(Self { words: w, eri_len })
    }
    fn at(&self, i: usize) -> usize {
        self.words[i] as usize
    }
}

pub(super) struct ResidentRccsd {
    pub(super) layout: CcLayout,
    parameters: wgpu::Buffer,
    pub(super) eris: wgpu::Buffer,
    pub(super) amplitudes: wgpu::Buffer,
    next: wgpu::Buffer,
    work: wgpu::Buffer,
    tau: wgpu::Buffer,
    virtual_action: wgpu::Buffer,
    ovvv_action: wgpu::Buffer,
    pub(super) state: wgpu::Buffer,
    vectors: wgpu::Buffer,
    history: wgpu::Buffer,
    diis: wgpu::Buffer,
    mapping: wgpu::Buffer,
    cycles: Vec<wgpu::Buffer>,
    post: post::CcPost,
}
impl ResidentRccsd {
    pub(super) fn new(
        gpu: &WgxtbGpu,
        o: usize,
        v: usize,
        native_virtual: usize,
        options: &RccsdOptions,
    ) -> Result<Self> {
        if options.diis_space == 0 || options.diis_space > 8 || options.mbpt2 {
            return Err(invalid(
                "resident wgxtb CC requires DIIS capacity 1..8 and iterative RCCSD",
            ));
        }
        let l = CcLayout::new(gpu, o, v, native_virtual, options)?;
        let c = &gpu.context;
        let mut mapping = Vec::<[u32; 2]>::with_capacity(l.at(6));
        for q in 0..o * v {
            mapping.push([q as u32, q as u32]);
        }
        for ia in 0..o * v {
            for jb in 0..=ia {
                let (i, a) = (ia / v, ia % v);
                let (j, b) = (jb / v, jb % v);
                mapping.push([
                    (o * v + ((i * o + j) * v + a) * v + b) as u32,
                    (o * v + ((j * o + i) * v + b) * v + a) as u32,
                ]);
            }
        }
        let cycles = (0..options.max_cycles)
            .map(|step| {
                let mut words = l.words;
                words[27] = (step + 1) as u32;
                if options.diis && step >= options.diis_start_cycle {
                    let used = step - options.diis_start_cycle;
                    words[28] = 1;
                    words[26] = used.min(options.diis_space) as u32;
                    words[24] = used.saturating_sub(1).rem_euclid(options.diis_space) as u32;
                }
                c.create_uniform("wgxtb CC iteration control", &words)
            })
            .collect();
        let output = |label, len| -> Result<wgpu::Buffer> {
            WgxtbGpu::check_len(c, len, 1)?;
            c.create_output::<Ds>(label, len)
        };
        Ok(Self {
            parameters: c.create_uniform("wgxtb CC shape", &l.words),
            eris: output("wgxtb resident CC integrals", l.eri_len)?,
            amplitudes: output("wgxtb resident CC amplitudes", l.at(4))?,
            next: output("wgxtb resident CC next amplitudes", l.at(4))?,
            work: output("wgxtb resident CC intermediates", l.at(5))?,
            tau: output("wgxtb resident CC tau", l.at(3))?,
            virtual_action: output("wgxtb resident CC virtual ladder", l.at(3))?,
            ovvv_action: output("wgxtb resident CC mixed ladder", o.pow(3) * v)?,
            state: output("wgxtb resident CC state", 16)?,
            vectors: output("wgxtb resident CC independent vectors", 3 * l.at(6))?,
            history: output(
                "wgxtb resident CC DIIS history",
                2 * options.diis_space * l.at(6),
            )?,
            diis: output("wgxtb resident CC DIIS matrix", 16 + 81)?,
            mapping: c.create_storage("wgxtb CC amplitude mapping", &mapping)?,
            cycles,
            post: post::CcPost::new(gpu, &l)?,
            layout: l,
        })
    }
    fn dispatch(
        &self,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
        entry: &str,
        parameters: &wgpu::Buffer,
        bindings: &[(u32, &wgpu::Buffer)],
        len: usize,
    ) -> Result<()> {
        let groups = to_u32(len.div_ceil(64), "CC dispatch")?;
        if groups > gpu.context.limits().max_compute_workgroups_per_dimension {
            return Err(invalid("CC dispatch exceeds device limit"));
        }
        let mut all = Vec::with_capacity(bindings.len() + 1);
        all.push((0, parameters));
        all.extend_from_slice(bindings);
        encoder.dispatch(&gpu.context, find_kernel(entry)?, &all, [groups, 1, 1]);
        Ok(())
    }
    fn encode_initialize(&self, gpu: &WgxtbGpu, encoder: &mut impl CommandSink) -> Result<()> {
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_ccsd_initialize_main",
            &self.parameters,
            &[(1, &self.eris), (5, &self.amplitudes)],
            self.layout.at(4),
        )
    }
    pub(super) fn encode_solve(
        &self,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
    ) -> Result<()> {
        encoder.clear_buffer(&self.state, 0, None);
        self.encode_initialize(gpu, encoder)?;
        self.encode_energy(gpu, encoder, &self.parameters)?;
        for parameters in &self.cycles {
            self.encode_update(gpu, encoder)?;
            self.dispatch(
                gpu,
                encoder,
                "wgxtb_ccsd_damp_main",
                parameters,
                &[
                    (2, &self.amplitudes),
                    (3, &self.next),
                    (4, &self.vectors),
                    (5, &self.history),
                    (7, &self.state),
                    (8, &self.mapping),
                ],
                self.layout.at(6),
            )?;
            // Zero-history and disabled DIIS stages preserve the damped vector.
            self.dispatch(
                gpu,
                encoder,
                "wgxtb_diis_gram_main",
                parameters,
                &[(5, &self.history), (6, &self.diis), (7, &self.state)],
                81,
            )?;
            self.dispatch(
                gpu,
                encoder,
                "wgxtb_diis_solve_main",
                parameters,
                &[(6, &self.diis), (7, &self.state)],
                1,
            )?;
            self.dispatch(
                gpu,
                encoder,
                "wgxtb_ccsd_extrapolate_main",
                parameters,
                &[
                    (2, &self.amplitudes),
                    (4, &self.vectors),
                    (5, &self.history),
                    (6, &self.diis),
                    (7, &self.state),
                    (8, &self.mapping),
                ],
                self.layout.at(6),
            )?;
            self.encode_energy(gpu, encoder, parameters)?;
        }
        Ok(())
    }
    pub(super) fn encode_post(
        &self,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
    ) -> Result<()> {
        self.post.encode(self, gpu, encoder)
    }
    pub(super) fn encode_density_ao(
        &self,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
        mo: &wgpu::Buffer,
    ) -> Result<()> {
        let m = self.layout.at(0) + self.layout.at(1);
        gpu.encode(
            encoder,
            "wgxtb_matmul_main",
            [gpu.n, m, m, 0],
            mo,
            Some(&self.post.rdm),
            &self.post.density_temp,
        )?;
        gpu.encode(
            encoder,
            "wgxtb_matmul_main",
            [gpu.n, gpu.n, m, 2],
            &self.post.density_temp,
            Some(mo),
            &self.post.density_ao,
        )
    }
    pub(super) fn density_ao(&self) -> &wgpu::Buffer {
        &self.post.density_ao
    }
    fn encode_energy(
        &self,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
        parameters: &wgpu::Buffer,
    ) -> Result<()> {
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_ccsd_energy_main",
            parameters,
            &[
                (1, &self.eris),
                (2, &self.amplitudes),
                (4, &self.vectors),
                (7, &self.state),
            ],
            1,
        )
    }
    fn encode_update(&self, gpu: &WgxtbGpu, encoder: &mut impl CommandSink) -> Result<()> {
        let l = &self.layout;
        let o = l.at(0);
        let v = l.at(1);
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_ccsd_tau_main",
            &self.parameters,
            &[(2, &self.amplitudes), (4, &self.tau), (8, &self.state)],
            l.at(3),
        )?;
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_ccsd_f_main",
            &self.parameters,
            &[
                (1, &self.eris),
                (2, &self.amplitudes),
                (3, &self.work),
                (4, &self.tau),
                (8, &self.state),
            ],
            (o * o).max(v * v).max(o * v),
        )?;
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_ccsd_w_main",
            &self.parameters,
            &[
                (1, &self.eris),
                (2, &self.amplitudes),
                (3, &self.work),
                (4, &self.tau),
                (8, &self.state),
            ],
            o.pow(4).max(l.at(3)),
        )?;
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_ccsd_ladder_main",
            &self.parameters,
            &[
                (1, &self.eris),
                (4, &self.tau),
                (6, &self.virtual_action),
                (7, &self.ovvv_action),
                (8, &self.state),
            ],
            l.at(3).max(o.pow(3) * v),
        )?;
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_ccsd_singles_main",
            &self.parameters,
            &[
                (1, &self.eris),
                (2, &self.amplitudes),
                (3, &self.work),
                (4, &self.tau),
                (5, &self.next),
                (8, &self.state),
            ],
            l.at(2),
        )?;
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_ccsd_doubles_main",
            &self.parameters,
            &[
                (1, &self.eris),
                (2, &self.amplitudes),
                (3, &self.work),
                (4, &self.tau),
                (5, &self.next),
                (6, &self.virtual_action),
                (7, &self.ovvv_action),
                (8, &self.state),
            ],
            l.at(3),
        )
    }
}

impl Drop for ResidentRccsd {
    fn drop(&mut self) {
        self.eris.destroy();
        self.amplitudes.destroy();
        self.next.destroy();
        self.work.destroy();
        self.tau.destroy();
        self.virtual_action.destroy();
        self.ovvv_action.destroy();
        self.state.destroy();
        self.vectors.destroy();
        self.history.destroy();
        self.diis.destroy();
        self.mapping.destroy();
    }
}

#[cfg(test)]
mod tests;
