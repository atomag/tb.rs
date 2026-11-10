//! Resident zero-field external relaxation and complete wgxtb CC correction.
//! Geometry/native-anchor preparation precedes this graph. During optimization
//! only a 16-byte integer control record crosses back to the host.
use super::ccsd::{ResidentCcPreparation, ResidentRccsd};
use super::gate::GatedCommands;
use super::*;
use super::{bfgs::ResidentBfgs, cayley::ResidentCayley, physical::ResidentPhysical};
use crate::xtb::wgxtb::{MatchedExternalEvaluation, RccsdOptions};
use crate::xtb::wgxtb::{WgxtbProgress, WgxtbProgressCallback};
use ndarray::Array2;

pub(crate) struct ResidentMatchedInput<'a> {
    pub(crate) physical: ResidentPhysicalInput<'a>,
    pub(crate) occupied: usize,
    pub(crate) native: usize,
    pub(crate) external: usize,
    pub(crate) frame: &'a [f64],
    pub(crate) native_coeff: &'a [f64],
    pub(crate) native_fock: &'a [f64],
    pub(crate) native_energy: f64,
    pub(crate) ao_eri: &'a [f64],
    pub(crate) fragments: &'a [CcFragment],
    pub(crate) rotation_mask: &'a [u32],
    pub(crate) periodic: bool,
}

pub(crate) struct ResidentMatchedResult {
    pub(crate) coordinates: Vec<f64>,
    pub(crate) evaluation: MatchedExternalEvaluation,
    pub(crate) iterations: usize,
    pub(crate) status_checkpoints: usize,
    pub(crate) cc_states: Vec<Vec<f64>>,
    pub(crate) spectra: Vec<f64>,
}

pub(crate) struct ResidentMatched<'a> {
    parameters: wgpu::Buffer,
    constants: wgpu::Buffer,
    frame: wgpu::Buffer,
    native_coeff: wgpu::Buffer,
    native_fock: wgpu::Buffer,
    native_occ: wgpu::Buffer,
    native_density: wgpu::Buffer,
    reference_occ: wgpu::Buffer,
    full_occ: wgpu::Buffer,
    q_frame: wgpu::Buffer,
    base_minus_ref: wgpu::Buffer,
    retained_projection: wgpu::Buffer,
    retained_m: wgpu::Buffer,
    external_m: wgpu::Buffer,
    spectra: wgpu::Buffer,
    diagonal: wgpu::Buffer,
    gradient: wgpu::Buffer,
    energy: wgpu::Buffer,
    reference_energy: wgpu::Buffer,
    retained: Option<ResidentCayley>,
    external: Option<ResidentCayley>,
    physical: Option<ResidentPhysical>,
    optimizer: Option<ResidentBfgs>,
    shape: [u32; 8],
    ao_eri: &'a [f64],
    fragments: &'a [CcFragment],
    periodic: bool,
    n: usize,
    native: usize,
    occupied: usize,
    nq: usize,
    dimension: usize,
    fragment_count: usize,
    tolerance: f64,
}

impl Drop for ResidentMatched<'_> {
    fn drop(&mut self) {
        self.constants.destroy();
        self.frame.destroy();
        self.native_coeff.destroy();
        self.native_fock.destroy();
        self.native_occ.destroy();
        self.native_density.destroy();
        self.reference_occ.destroy();
        self.full_occ.destroy();
        self.q_frame.destroy();
        self.base_minus_ref.destroy();
        self.retained_projection.destroy();
        self.retained_m.destroy();
        self.external_m.destroy();
        self.spectra.destroy();
        self.diagonal.destroy();
        self.gradient.destroy();
        self.energy.destroy();
        self.reference_energy.destroy();
    }
}

impl<'a> ResidentMatched<'a> {
    pub(crate) fn new(
        gpu: &WgxtbGpu,
        input: &'a ResidentMatchedInput<'a>,
        initial: &[f64],
        tolerance: f64,
    ) -> Result<Self> {
        let (n, n0, o, nq) = (gpu.n, input.native, input.occupied, input.external);
        if o == 0 || o > n0 || n0 + nq > n || nq == 0 || input.fragments.is_empty() {
            return Err(invalid("invalid resident matched orbital dimensions"));
        }
        let retained = o * (n0 - o);
        let dimension = retained + o * nq;
        if initial.len() != dimension
            || input.frame.len() != n * (n0 + nq)
            || input.native_coeff.len() != n0 * n0
            || input.native_fock.len() != n0 * n0
            || (gpu.ao_eri.is_none() && gpu.eri_source.is_none() && gpu.ri.is_none() && input.ao_eri.len() != gpu.quartets)
            || (gpu.ao_eri.is_some()
                && !input.ao_eri.is_empty()
                && input.ao_eri.len() != gpu.quartets)
            || input.rotation_mask.len() != o * nq
            || !input.native_energy.is_finite()
            || !tolerance.is_finite()
            || tolerance < 1e-5
        {
            return Err(invalid(
                "resident matched input shape or default-relaxation controls",
            ));
        }
        let c = &gpu.context;
        let output = |label: &str, len: usize| -> Result<wgpu::Buffer> {
            WgxtbGpu::check_len(c, len.max(1), 1)?;
            c.create_output::<Ds>(label, len.max(1))
        };
        let upload = |label, data: &[f64]| -> Result<wgpu::Buffer> {
            WgxtbGpu::check_len(c, data.len().max(1), 1)?;
            upload_ds(c, label, data)
        };
        let shape = [
            to_u32(n, "matched AO")?,
            to_u32(n0, "matched native")?,
            to_u32(o, "matched occupied")?,
            to_u32(nq, "matched external")?,
            to_u32(input.fragments.len(), "fragment count")?,
            0,
            u32::from(input.periodic),
            0,
        ];
        for fragment in input.fragments {
            if fragment.occupied.is_empty() {
                continue;
            }
            let vp = fragment.native_virtual.len().min(8);
            let vq = fragment.external.len().min(10);
            if vp + vq == 0
                || fragment.occupied.iter().any(|&i| i >= o)
                || fragment.native_virtual.iter().any(|&a| a >= n0 - o)
                || fragment.external.iter().any(|&a| a >= nq)
            {
                return Err(invalid("CC fragment topology mismatch"));
            }
        }
        Ok(Self {
            parameters: c.create_uniform("wgxtb matched shape", &shape),
            constants: upload("wgxtb matched constants", &[input.native_energy, 1.2])?,
            frame: upload("wgxtb resident complete frame", input.frame)?,
            native_coeff: upload("wgxtb resident native coefficients", input.native_coeff)?,
            native_fock: upload("wgxtb resident native anchor Fock", input.native_fock)?,
            native_occ: output("wgxtb resident native occupied", n0 * o)?,
            native_density: output("wgxtb resident native density", n0 * n0)?,
            reference_occ: output("wgxtb resident reference occupied", n * o)?,
            full_occ: output("wgxtb resident full occupied", n * o)?,
            q_frame: output("wgxtb resident external frame", n * (o + nq))?,
            base_minus_ref: output("wgxtb resident native-reference action", n0 * o)?,
            retained_projection: output("wgxtb resident retained projection", n0 * o)?,
            retained_m: output("wgxtb resident retained pullback", n0 * o)?,
            external_m: output("wgxtb resident external pullback", (o + nq) * o)?,
            spectra: output("wgxtb resident matched spectra", n0 + o + nq)?,
            diagonal: output("wgxtb resident preconditioner", dimension)?,
            gradient: output("wgxtb resident full gradient", dimension)?,
            energy: output("wgxtb resident matched energy", 4)?,
            reference_energy: output("wgxtb resident reference energy", 2)?,
            retained: Some(ResidentCayley::new(gpu, o, n0 - o, 0)?),
            external: Some(ResidentCayley::new(gpu, o, nq, retained)?),
            physical: Some(ResidentPhysical::new(gpu, o, &input.physical)?),
            optimizer: Some(ResidentBfgs::new(gpu, initial, retained, input.rotation_mask, tolerance)?),
            shape,
            ao_eri: input.ao_eri,
            fragments: input.fragments,
            periodic: input.periodic,
            n,
            native: n0,
            occupied: o,
            nq,
            dimension,
            fragment_count: input.fragments.len(),
            tolerance,
        })
    }
    fn dispatch(
        &self,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
        entry: &str,
        shape: Option<&wgpu::Buffer>,
        bindings: &[(u32, &wgpu::Buffer)],
        len: usize,
    ) -> Result<()> {
        let kernel = find_kernel(entry)?;
        let groups = to_u32(
            len.div_ceil(kernel.workgroup_size[0] as usize),
            "matched dispatch",
        )?;
        if groups > gpu.context.limits().max_compute_workgroups_per_dimension {
            return Err(invalid("matched dispatch exceeds device limit"));
        }
        let mut all = Vec::with_capacity(bindings.len() + 1);
        all.push((0, shape.unwrap_or(&self.parameters)));
        all.extend_from_slice(bindings);
        encoder.dispatch(&gpu.context, kernel, &all, [groups, 1, 1]);
        Ok(())
    }
    fn initialize(&self, gpu: &WgxtbGpu, encoder: &mut impl CommandSink) -> Result<()> {
        let retained = self.retained.as_ref().expect("retained");
        let physical = self.physical.as_ref().expect("physical");
        let optimizer = self.optimizer.as_ref().expect("optimizer");
        retained
            .encode(gpu, encoder, &optimizer.trial_x, false)?;
        retained.encode_frame(
            gpu,
            encoder,
            &self.native_coeff,
            self.native,
            &self.native_occ,
        )?;
        retained
            .encode_frame(gpu, encoder, &self.frame, self.n, &self.reference_occ)?;
        physical
            .encode(gpu, encoder, &self.reference_occ, None)?;
        encoder.copy_buffer_to_buffer(&physical.energy, 0, &self.reference_energy, 0, 16);
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_matched_native_main",
            None,
            &[
                (1, &self.native_coeff),
                (2, &self.native_occ),
                (3, &self.native_fock),
                (6, &self.base_minus_ref),
                (7, &self.spectra),
                (8, &self.native_density),
            ],
            self.native * self.native,
        )?;
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_matched_reference_main",
            None,
            &[
                (1, &self.frame),
                (2, &self.reference_occ),
                (3, &physical.action),
                (4, &physical.fock),
                (6, &self.base_minus_ref),
                (7, &self.spectra),
                (8, &self.q_frame),
            ],
            (self.n * (self.occupied + self.nq)).max(self.native * self.occupied),
        )?;
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_matched_diagonal_main",
            None,
            &[(7, &self.spectra), (9, &self.diagonal)],
            self.dimension,
        )
    }
    fn evaluate(&self, gpu: &WgxtbGpu, encoder: &mut impl CommandSink) -> Result<()> {
        let (n, n0, o, nq) = (self.n, self.native, self.occupied, self.nq);
        let retained = self.retained.as_ref().expect("retained");
        let external = self.external.as_ref().expect("external");
        let physical = self.physical.as_ref().expect("physical");
        let optimizer = self.optimizer.as_ref().expect("optimizer");
        external
            .encode(gpu, encoder, &optimizer.trial_x, true)?;
        external
            .encode_frame(gpu, encoder, &self.q_frame, n, &self.full_occ)?;
        physical.encode(gpu, encoder, &self.full_occ, None)?;
        gpu.encode(
            encoder,
            "wgxtb_matmul_main",
            [o + nq, o, n, 2],
            &self.q_frame,
            Some(&physical.action),
            &self.external_m,
        )?;
        external
            .encode_pullback(gpu, encoder, &self.external_m, &self.gradient)?;
        if n0 > o {
            gpu.encode(
                encoder,
                "wgxtb_matmul_main",
                [n0, o, n, 2],
                &self.frame,
                Some(&physical.action),
                &self.retained_projection,
            )?;
            self.dispatch(
                gpu,
                encoder,
                "wgxtb_matched_retained_main",
                None,
                &[
                    (1, &self.retained_projection),
                    (2, &external.chart),
                    (3, &self.base_minus_ref),
                    (6, &self.retained_m),
                ],
                n0 * o,
            )?;
            retained
                .encode_pullback(gpu, encoder, &self.retained_m, &self.gradient)?;
        }
        self.dispatch(
            gpu,
            encoder,
            "wgxtb_matched_energy_main",
            None,
            &[
                (1, &physical.energy),
                (2, &self.reference_energy),
                (3, &external.coordinates),
                (5, &self.constants),
                (6, &self.energy),
            ],
            64,
        )
    }
    pub(crate) fn minimize(
        mut self,
        gpu: &WgxtbGpu,
        max_iter: usize,
        progress: Option<&WgxtbProgressCallback>,
    ) -> Result<ResidentMatchedResult> {
        let mut direction = RecordedCommands::default();
        self.optimizer
            .as_ref()
            .expect("optimizer")
            .direction(gpu, &mut direction, &self.diagonal)?;
        let mut trial = RecordedCommands::default();
        self.optimizer
            .as_ref()
            .expect("optimizer")
            .trial(gpu, &mut trial)?;
        self.evaluate(gpu, &mut trial)?;
        self.optimizer.as_ref().expect("optimizer").decide(
            gpu,
            &mut trial,
            &self.gradient,
            &self.energy,
            &self.external.as_ref().expect("external").status,
        )?;
        let control_buf = &self.optimizer.as_ref().expect("optimizer").control;
        let direction = GatedCommands::new(
            gpu,
            direction,
            control_buf,
            0,
            max_iter,
            self.tolerance >= 1e-4,
        )?;
        let trial = GatedCommands::new(
            gpu,
            trial,
            control_buf,
            1,
            max_iter,
            self.tolerance >= 1e-4,
        )?;
        let attempts = max_iter
            .checked_mul(18)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| invalid("resident trial budget overflow"))?;
        let mut ref_commands = RecordedCommands::default();
        self.initialize(gpu, &mut ref_commands)?;
        ref_commands.submit(&gpu.context);
        drop(ref_commands);
        let mut init_commands = RecordedCommands::default();
        self.evaluate(gpu, &mut init_commands)?;
        self.optimizer.as_ref().expect("optimizer").initialize(
            gpu,
            &mut init_commands,
            &self.diagonal,
            &self.gradient,
            &self.energy,
            &self.external.as_ref().expect("external").status,
        )?;
        let mut encoder = gpu
            .context
            .device
            .create_command_encoder(&Default::default());
        init_commands.encode(&gpu.context, &mut encoder);
        drop(init_commands);
        let mut status = self.optimizer.as_ref().expect("optimizer").checkpoint(gpu, encoder)?;
        let mut checkpoints = 1;
        for _ in 0..attempts {
            if status[0] >= 2 {
                break;
            }
            let mut dir_encoder = gpu
                .context
                .device
                .create_command_encoder(&Default::default());
            direction.encode(gpu, &mut dir_encoder);
            gpu.context.queue.submit([dir_encoder.finish()]);
            let mut encoder = gpu
                .context
                .device
                .create_command_encoder(&Default::default());
            // Each trial can contain a complete hybrid DFT evaluation. Observe its
            // status before recording another trial, including after convergence.
            trial.encode(gpu, &mut encoder);
            status = self.optimizer.as_ref().expect("optimizer").checkpoint(gpu, encoder)?;
            checkpoints += 1;
            if let Some(progress) = progress {
                progress.emit(WgxtbProgress {
                    stage: "orbitals",
                    iteration: status[1] as usize,
                    total: max_iter,
                    energy_hartree: None,
                    gradient_norm: None,
                });
            }
            if status[0] >= 2 {
                break;
            }
        }
        drop((direction, trial));
        match status[0] {
            2 | 3 => {}
            4 => {
                drop(self);
                gpu.context.reclaim_resources();
                return Err(invalid("resident orbital-chart line search failed"));
            }
            5 => {
                drop(self);
                gpu.context.reclaim_resources();
                return Err(invalid(
                    "nonfinite or rank-deficient initial resident evaluation",
                ));
            }
            _ => {
                let encoder = gpu
                    .context
                    .device
                    .create_command_encoder(&Default::default());
                let residual = gpu
                    .context
                    .begin_readback_many(
                        encoder,
                        &[(&self.optimizer.as_ref().expect("optimizer").accepted_g, self.dimension * 8)],
                        "wgxtb exhausted optimizer gradient",
                    )?
                    .finish(|s| {
                        let gradient = unpack(s[0], self.dimension)?;
                        Ok(gradient[self.occupied * (self.native - self.occupied)..]
                            .iter()
                            .map(|g| g * g)
                            .sum::<f64>()
                            .sqrt())
                    })?;
                drop(self);
                gpu.context.reclaim_resources();
                return Err(invalid(&format!(
                    "resident orbital-chart minimization exceeded max_iter: status={}, iterations={}, residual={residual:.6e}",
                    status[0], status[1],
                )));
            }
        }
        let shape = self.shape;
        let ao_eri = self.ao_eri;
        let fragments = self.fragments;
        let periodic = self.periodic;
        let n = self.n;
        let n0 = self.native;
        let o = self.occupied;
        let nq = self.nq;
        let dimension = self.dimension;
        let fragment_count = self.fragment_count;
        self.native_coeff.destroy();
        self.native_fock.destroy();
        self.native_occ.destroy();
        self.q_frame.destroy();
        self.base_minus_ref.destroy();
        self.retained_projection.destroy();
        self.retained_m.destroy();
        self.external_m.destroy();
        self.diagonal.destroy();
        self.reference_energy.destroy();
        let corrected_density = self.physical.take().expect("physical").take_density();
        let accepted_x = self.optimizer.take().expect("optimizer").take_accepted_x();
        let retained_status = self.retained.take().expect("retained").take_status();
        let ext_coords = self.external.take().expect("external").take_coordinates();
        gpu.context.reclaim_resources();

        let c = &gpu.context;
        let output = |label: &str, len: usize| -> Result<wgpu::Buffer> {
            WgxtbGpu::check_len(c, len.max(1), 1)?;
            c.create_output::<Ds>(label, len.max(1))
        };
        let upload = |label, data: &[f64]| -> Result<wgpu::Buffer> {
            WgxtbGpu::check_len(c, data.len().max(1), 1)?;
            upload_ds(c, label, data)
        };
        let fragment_results = output("wgxtb resident fragment results", 6 * fragment_count)?;
        let uploaded_ao_eri = if gpu.ao_eri.is_none() && gpu.eri_source.is_none() && gpu.ri.is_none() {
            Some(upload("wgxtb resident CC AO integrals", ao_eri)?)
        } else {
            None
        };
        let ao_eri_buf = gpu
            .ao_eri
            .as_ref()
            .or(uploaded_ao_eri.as_ref());
        let options = RccsdOptions {
            max_cycles: 4,
            conv_tol: 2e-4,
            conv_tol_normt: 5e-3,
            iterative_damping: 0.85,
            level_shift: 0.08,
            compute_diagnostics: false,
            ..Default::default()
        };
        let dispatch_stage = |encoder: &mut wgpu::CommandEncoder,
                              entry: &str,
                              shape_buf: Option<&wgpu::Buffer>,
                              bindings: &[(u32, &wgpu::Buffer)],
                              len: usize|
         -> Result<()> {
            let kernel = find_kernel(entry)?;
            let groups = to_u32(
                len.div_ceil(kernel.workgroup_size[0] as usize),
                "matched dispatch",
            )?;
            if groups > c.limits().max_compute_workgroups_per_dimension {
                return Err(invalid("matched dispatch exceeds device limit"));
            }
            let mut all = Vec::with_capacity(bindings.len() + 1);
            all.push((0, shape_buf.unwrap_or(&self.parameters)));
            all.extend_from_slice(bindings);
            encoder.dispatch(c, kernel, &all, [groups, 1, 1]);
            Ok(())
        };
        let mut encoder = c.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&fragment_results, 0, None);
        let mut cc_states = Vec::new();
        let mut cc_graphs = Vec::new();
        let mut retired_cc = Vec::new();
        let mut retired_orbital_cc = Vec::new();
        let streamed = gpu.eri_source.is_some();
        let mut preparations = Vec::new();
        if streamed {
            preparations = (0..fragments.len()).map(|_| None).collect();
            let largest = fragments.iter().enumerate().filter(|(_, f)| !f.occupied.is_empty())
                .max_by_key(|(_, f)| f.occupied.len().min(6) + f.native_virtual.len().min(8) + f.external.len().min(10))
                .map(|(i,_)| i);
            let mut orbital_cc: Option<((usize,usize,usize), ResidentRccsd)> = None;
            for fid in largest.into_iter().chain((0..fragments.len()).filter(|&i| Some(i) != largest)) {
                let fragment = &fragments[fid];
                if fragment.occupied.is_empty() { continue; }
                let fo = fragment.occupied.len().min(6);
                let vp = fragment.native_virtual.len().min(8);
                let vq = fragment.external.len().min(10);
                let dims = (fo, vp + vq, vp);
                if orbital_cc.as_ref().is_none_or(|(d,_)| *d != dims) {
                    if let Some((_, old_cc)) = orbital_cc.take() {
                        retired_orbital_cc.push(old_cc);
                    }
                    orbital_cc = Some((dims, ResidentRccsd::new(gpu, fo, vp + vq, vp, &options)?));
                }
                let cc = &orbital_cc.as_ref().unwrap().1;
                let shared = largest.and_then(|i| preparations[i].as_ref());
                let prep = ResidentCcPreparation::with_scratch(gpu, cc, o, n0, nq, fragment, periodic, shared)?;
                prep.encode_orbitals(cc, gpu, &mut encoder, &self.frame, &self.reference_occ,
                    &self.full_occ, &ext_coords, &self.spectra)?;
                CommandSink::submit(&mut encoder, c);
                preparations[fid] = Some(prep);
            }
            if let Some((_, old_cc)) = orbital_cc.take() {
                retired_orbital_cc.push(old_cc);
            }
            // One integral stream supplies every active fragment. Retain the
            // smaller AO/MO half transforms until each CC solve consumes them.
            if let Some(progress) = progress { progress.stage("cc-transform", 0, 1); }
            ResidentCcPreparation::encode_streamed_many(gpu, &mut encoder, &preparations)?;
            if let Some(progress) = progress { progress.stage("cc-transform", 1, 1); }
        }
        let mut reusable_cc: Option<((usize, usize, usize), ResidentRccsd, Option<ResidentCcPreparation>)> =
            None;
        for (fid, fragment) in fragments.iter().enumerate() {
            if let Some(progress) = progress {
                progress.emit(WgxtbProgress {
                    stage: "correlation",
                    iteration: fid,
                    total: fragments.len(),
                    energy_hartree: None,
                    gradient_norm: None,
                });
            }
            if fragment.occupied.is_empty() {
                continue;
            }
            let fo = fragment.occupied.len().min(6);
            let vp = fragment.native_virtual.len().min(8);
            let vq = fragment.external.len().min(10);
            let dims = (fo, vp + vq, vp);
            if let Some((prev_dims, cc, prepare)) = &mut reusable_cc {
                if *prev_dims == dims {
                    if let Some(prepare) = prepare {
                        let old_meta = prepare.rebind(gpu, cc, o, n0, nq, fragment, periodic)?;
                        cc_graphs.push(old_meta);
                    }
                } else {
                    if let Some(old_entry) = reusable_cc.take() {
                        retired_cc.push(old_entry);
                    }
                    let new_cc = ResidentRccsd::new(gpu, fo, vp + vq, vp, &options)?;
                    let new_prep = if streamed { None } else { Some(
                        ResidentCcPreparation::new(gpu, &new_cc, o, n0, nq, fragment, periodic)?) };
                    reusable_cc = Some((dims, new_cc, new_prep));
                }
            } else {
                let new_cc = ResidentRccsd::new(gpu, fo, vp + vq, vp, &options)?;
                let new_prep = if streamed { None } else { Some(
                    ResidentCcPreparation::new(gpu, &new_cc, o, n0, nq, fragment, periodic)?) };
                reusable_cc = Some((dims, new_cc, new_prep));
            }
            let (_, cc, prepare) = reusable_cc.as_ref().expect("CC graph initialized above");
            let prepare = if streamed { preparations[fid].as_ref() } else { prepare.as_ref() }
                .expect("active fragment preparation");
            let mut fragment_shape = shape;
            fragment_shape[5] = fid as u32;
            let frag_params = c.create_uniform("wgxtb fragment shape", &fragment_shape);
            let mut cc_commands = RecordedCommands::default();
            if streamed {
                prepare.encode_blocks(cc, gpu, &mut cc_commands, &self.spectra)?;
            } else {
                prepare.encode(
                    cc,
                    gpu,
                    &mut cc_commands,
                    ao_eri_buf,
                    &self.frame,
                    &self.reference_occ,
                    &self.full_occ,
                    &ext_coords,
                    &self.spectra,
                )?;
            }
            cc.encode_solve(gpu, &mut cc_commands)?;
            cc.encode_post(gpu, &mut cc_commands)?;
            prepare.encode_unnormalized_orbitals_if_periodic(
                cc,
                gpu,
                &mut cc_commands,
                &self.frame,
                &self.reference_occ,
                &self.full_occ,
                &ext_coords,
            )?;
            cc.encode_density_ao(gpu, &mut cc_commands, &prepare.mo)?;
            cc_commands.encode(c, &mut encoder);
            drop(cc_commands);
            dispatch_stage(
                &mut encoder,
                "wgxtb_cc_density_main",
                None,
                &[
                    (1, cc.density_ao()),
                    (5, &self.constants),
                    (6, &corrected_density),
                ],
                n * n,
            )?;
            dispatch_stage(
                &mut encoder,
                "wgxtb_cc_fragment_main",
                Some(&frag_params),
                &[(1, &cc.state), (6, &fragment_results)],
                1,
            )?;
            let state_out = output("wgxtb fragment CC state", 16)?;
            encoder.copy_buffer_to_buffer(&cc.state, 0, &state_out, 0, 128);
            CommandSink::submit(&mut encoder, c);
            cc_states.push((state_out, frag_params));
        }
        dispatch_stage(
            &mut encoder,
            "wgxtb_cc_finalize_main",
            None,
            &[(1, &fragment_results), (6, &self.energy)],
            1,
        )?;
        let spectra_len = n0 + o + nq;
        let matrix = c.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wgxtb accepted density analysis"), size: (n * n * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&corrected_density, 0, &matrix, 0, (n * n * 8) as u64);
        let mut sources = vec![
            (&accepted_x, dimension * 8),
            (&self.gradient, dimension * 8),
            (&self.energy, 32),
            (&corrected_density, n * n * 8),
            (&self.native_density, n0 * n0 * 8),
            (&retained_status, 4),
            (&fragment_results, 6 * fragment_count * 8),
            (&self.spectra, spectra_len * 8),
        ];
        for (state, _) in &cc_states {
            sources.push((state, 128));
        }
        let ticket = c.begin_readback_many(encoder, &sources, "wgxtb complete terminal result")?;
        let out = ticket.finish(|s| {
            if pod_vec_from_bytes::<u32>(s[5], 1, "retained chart status")?[0] != 0 {
                return Err(invalid("retained chart factorization failed"));
            }
            let fragments = unpack(s[6], 6 * fragment_count)?;
            if fragments.chunks_exact(6).any(|row| row[5] != 0.0) {
                return Err(invalid("resident coupled-cluster evaluation failed"));
            }
            let e = unpack(s[2], 4)?;
            Ok(ResidentMatchedResult {
                coordinates: unpack(s[0], dimension)?,
                iterations: status[1] as usize,
                status_checkpoints: checkpoints,
                evaluation: MatchedExternalEvaluation {
                    energy_hartree: e[0],
                    native_energy_hartree: e[1],
                    external_increment_hartree: e[2],
                    probe_energy_hartree: e[3],
                    gradient: unpack(s[1], dimension)?,
                    density: Array2::from_shape_vec((n, n), unpack(s[3], n * n)?)
                        .map_err(|_| invalid("terminal density layout"))?,
                    native_density: Array2::from_shape_vec((n0, n0), unpack(s[4], n0 * n0)?)
                        .map_err(|_| invalid("terminal native density layout"))?,
                },
                spectra: unpack(s[7], spectra_len)?,
                cc_states: s[8..]
                    .iter()
                    .map(|s| unpack(s, 16))
                    .collect::<Result<_>>()?,
            })
        });
        for (_, old_topology) in cc_graphs.drain(..) {
            old_topology.destroy();
        }
        ext_coords.destroy();
        if let Some(buf) = &uploaded_ao_eri {
            buf.destroy();
        }
        *gpu.density_snapshot.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = if out.is_ok() {
            Some(crate::fields::ResidentDensity { device: c.device.clone(), queue: c.queue.clone(),
                adapter: c.adapter_info.clone(), device_local_bytes: c.device_local_bytes(), matrices: vec![matrix], nao: n, interleaved: true })
        } else { None };
        corrected_density.destroy();
        accepted_x.destroy();
        retained_status.destroy();
        fragment_results.destroy();
        for (state, _) in &cc_states {
            state.destroy();
        }
        drop((
            retired_orbital_cc,
            retired_cc,
            reusable_cc,
            preparations,
            cc_graphs,
            uploaded_ao_eri,
            self,
        ));
        c.reclaim_resources();
        out
    }
}
