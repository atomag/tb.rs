//! Resident zero-field external relaxation and complete revgxtb CC correction.
//! Geometry/native-anchor preparation precedes this graph. During optimization
//! only a 16-byte integer control record crosses back to the host.
use super::ccsd::{ResidentCcPreparation, ResidentRccsd};
use super::gate::GatedCommands;
use super::*;
use super::{bfgs::ResidentBfgs, cayley::ResidentCayley, physical::ResidentPhysical};
use crate::xtb::revgxtb::{MatchedExternalEvaluation, RccsdOptions};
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
    pub(crate) dipoles: &'a [f64],
    pub(crate) fragments: &'a [CcFragment],
    pub(crate) fragment_pairs: &'a [f64],
    pub(crate) rotation_mask: &'a [u32],
    pub(crate) periodic: bool,
}

pub(crate) struct ResidentMatchedResult {
    pub(crate) coordinates: Vec<f64>,
    pub(crate) evaluation: MatchedExternalEvaluation,
    pub(crate) iterations: usize,
    pub(crate) status_checkpoints: usize,
    pub(crate) cc_states: Vec<Vec<f64>>,
}

struct FragmentGraph {
    parameters: wgpu::Buffer,
    cc: ResidentRccsd,
    prepare: ResidentCcPreparation,
}

pub(crate) struct ResidentMatched {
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
    corrected_density: wgpu::Buffer,
    fragment_results: wgpu::Buffer,
    ao_eri: wgpu::Buffer,
    dipoles: wgpu::Buffer,
    fragment_pairs: wgpu::Buffer,
    retained: ResidentCayley,
    external: ResidentCayley,
    reference: ResidentPhysical,
    full: ResidentPhysical,
    optimizer: ResidentBfgs,
    fragments: Vec<FragmentGraph>,
    n: usize,
    native: usize,
    occupied: usize,
    nq: usize,
    dimension: usize,
    fragment_count: usize,
    tolerance: f64,
}

impl ResidentMatched {
    pub(crate) fn new(
        gpu: &RevgxtbGpu,
        input: &ResidentMatchedInput<'_>,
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
            || input.ao_eri.len() != gpu.pairs * gpu.pairs
            || input.dipoles.len() != 3 * n * n
            || input.fragment_pairs.len() != input.fragments.len() * (input.fragments.len() - 1)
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
            RevgxtbGpu::check_len(c, len.max(1), 1)?;
            c.create_output::<Ds>(label, len.max(1))
        };
        let upload = |label, data: &[f64]| -> Result<wgpu::Buffer> {
            RevgxtbGpu::check_len(c, data.len().max(1), 1)?;
            if data.is_empty() {
                c.create_storage(label, &[[0.0f32; 2]])
            } else {
                c.create_storage(label, &pack(data)?)
            }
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
        let options = RccsdOptions {
            max_cycles: 4,
            conv_tol: 2e-4,
            conv_tol_normt: 5e-3,
            iterative_damping: 0.85,
            level_shift: 0.08,
            compute_diagnostics: false,
            ..Default::default()
        };
        let mut fragments = Vec::new();
        for (fid, fragment) in input.fragments.iter().enumerate() {
            if fragment.occupied.is_empty() {
                continue;
            }
            let vp = fragment.native_virtual.len().min(8);
            let vq = fragment.external.len().min(10);
            let cc =
                ResidentRccsd::new(gpu, fragment.occupied.len().min(6), vp + vq, vp, &options)?;
            let prepare =
                ResidentCcPreparation::new(gpu, &cc, o, n0, nq, fragment, input.periodic)?;
            let mut fragment_shape = shape;
            fragment_shape[5] = fid as u32;
            fragments.push(FragmentGraph {
                parameters: c.create_uniform("revgxtb fragment shape", &fragment_shape),
                cc,
                prepare,
            });
        }
        Ok(Self {
            parameters: c.create_uniform("revgxtb matched shape", &shape),
            constants: upload(
                "revgxtb matched constants",
                &[input.native_energy, 1.2, -6.2],
            )?,
            frame: upload("revgxtb resident complete frame", input.frame)?,
            native_coeff: upload("revgxtb resident native coefficients", input.native_coeff)?,
            native_fock: upload("revgxtb resident native anchor Fock", input.native_fock)?,
            native_occ: output("revgxtb resident native occupied", n0 * o)?,
            native_density: output("revgxtb resident native density", n0 * n0)?,
            reference_occ: output("revgxtb resident reference occupied", n * o)?,
            full_occ: output("revgxtb resident full occupied", n * o)?,
            q_frame: output("revgxtb resident external frame", n * (o + nq))?,
            base_minus_ref: output("revgxtb resident native-reference action", n0 * o)?,
            retained_projection: output("revgxtb resident retained projection", n0 * o)?,
            retained_m: output("revgxtb resident retained pullback", n0 * o)?,
            external_m: output("revgxtb resident external pullback", (o + nq) * o)?,
            spectra: output("revgxtb resident matched spectra", n0 + o + nq)?,
            diagonal: output("revgxtb resident preconditioner", dimension)?,
            gradient: output("revgxtb resident full gradient", dimension)?,
            energy: output("revgxtb resident matched energy", 4)?,
            corrected_density: output("revgxtb resident corrected density", n * n)?,
            fragment_results: output(
                "revgxtb resident fragment results",
                6 * input.fragments.len(),
            )?,
            ao_eri: upload("revgxtb resident CC AO integrals", input.ao_eri)?,
            dipoles: upload("revgxtb resident dipole operators", input.dipoles)?,
            fragment_pairs: upload("revgxtb fragment geometry", input.fragment_pairs)?,
            retained: ResidentCayley::new(gpu, o, n0 - o, 0)?,
            external: ResidentCayley::new(gpu, o, nq, retained)?,
            reference: ResidentPhysical::new(gpu, o, &input.physical)?,
            full: ResidentPhysical::new(gpu, o, &input.physical)?,
            optimizer: ResidentBfgs::new(gpu, initial, retained, input.rotation_mask, tolerance)?,
            fragments,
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
        gpu: &RevgxtbGpu,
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
    fn initialize(&self, gpu: &RevgxtbGpu, encoder: &mut impl CommandSink) -> Result<()> {
        self.retained
            .encode(gpu, encoder, &self.optimizer.trial_x, false)?;
        self.retained.encode_frame(
            gpu,
            encoder,
            &self.native_coeff,
            self.native,
            &self.native_occ,
        )?;
        self.retained
            .encode_frame(gpu, encoder, &self.frame, self.n, &self.reference_occ)?;
        self.reference
            .encode(gpu, encoder, &self.reference_occ, None)?;
        self.dispatch(
            gpu,
            encoder,
            "revgxtb_matched_native_main",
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
            "revgxtb_matched_reference_main",
            None,
            &[
                (1, &self.frame),
                (2, &self.reference_occ),
                (3, &self.reference.action),
                (4, &self.reference.fock),
                (6, &self.base_minus_ref),
                (7, &self.spectra),
                (8, &self.q_frame),
            ],
            (self.n * (self.occupied + self.nq)).max(self.native * self.occupied),
        )?;
        self.dispatch(
            gpu,
            encoder,
            "revgxtb_matched_diagonal_main",
            None,
            &[(7, &self.spectra), (9, &self.diagonal)],
            self.dimension,
        )
    }
    fn evaluate(&self, gpu: &RevgxtbGpu, encoder: &mut impl CommandSink) -> Result<()> {
        let (n, n0, o, nq) = (self.n, self.native, self.occupied, self.nq);
        self.external
            .encode(gpu, encoder, &self.optimizer.trial_x, true)?;
        self.external
            .encode_frame(gpu, encoder, &self.q_frame, n, &self.full_occ)?;
        self.full.encode(gpu, encoder, &self.full_occ, None)?;
        gpu.encode(
            encoder,
            "revgxtb_matmul_main",
            [o + nq, o, n, 2],
            &self.q_frame,
            Some(&self.full.action),
            &self.external_m,
        )?;
        self.external
            .encode_pullback(gpu, encoder, &self.external_m, &self.gradient)?;
        if n0 > o {
            gpu.encode(
                encoder,
                "revgxtb_matmul_main",
                [n0, o, n, 2],
                &self.frame,
                Some(&self.full.action),
                &self.retained_projection,
            )?;
            self.dispatch(
                gpu,
                encoder,
                "revgxtb_matched_retained_main",
                None,
                &[
                    (1, &self.retained_projection),
                    (2, &self.external.chart),
                    (3, &self.base_minus_ref),
                    (6, &self.retained_m),
                ],
                n0 * o,
            )?;
            self.retained
                .encode_pullback(gpu, encoder, &self.retained_m, &self.gradient)?;
        }
        self.dispatch(
            gpu,
            encoder,
            "revgxtb_matched_energy_main",
            None,
            &[
                (1, &self.full.energy),
                (2, &self.reference.energy),
                (3, &self.external.coordinates),
                (5, &self.constants),
                (6, &self.energy),
            ],
            1,
        )
    }
    fn correct(&self, gpu: &RevgxtbGpu, encoder: &mut impl CommandSink) -> Result<()> {
        encoder.copy_buffer_to_buffer(
            &self.full.density,
            0,
            &self.corrected_density,
            0,
            (self.n * self.n * 8) as u64,
        );
        encoder.clear_buffer(&self.fragment_results, 0, None);
        for fragment in &self.fragments {
            fragment.prepare.encode(
                &fragment.cc,
                gpu,
                encoder,
                &self.ao_eri,
                &self.frame,
                &self.reference_occ,
                &self.full_occ,
                &self.external.coordinates,
                &self.spectra,
            )?;
            fragment.cc.encode_solve(gpu, encoder)?;
            fragment.cc.encode_post(gpu, encoder)?;
            fragment
                .cc
                .encode_density_ao(gpu, encoder, &fragment.prepare.mo)?;
            self.dispatch(
                gpu,
                encoder,
                "revgxtb_cc_density_main",
                None,
                &[
                    (1, fragment.cc.density_ao()),
                    (5, &self.constants),
                    (6, &self.corrected_density),
                ],
                self.n * self.n,
            )?;
            self.dispatch(
                gpu,
                encoder,
                "revgxtb_cc_fragment_main",
                Some(&fragment.parameters),
                &[
                    (1, &fragment.cc.state),
                    (2, fragment.cc.density_ao()),
                    (3, &self.dipoles),
                    (5, &self.constants),
                    (6, &self.fragment_results),
                ],
                1,
            )?;
        }
        self.dispatch(
            gpu,
            encoder,
            "revgxtb_cc_finalize_main",
            None,
            &[
                (1, &self.fragment_results),
                (2, &self.fragment_pairs),
                (5, &self.constants),
                (6, &self.energy),
            ],
            1,
        )
    }
    pub(crate) fn minimize(
        &self,
        gpu: &RevgxtbGpu,
        max_iter: usize,
    ) -> Result<ResidentMatchedResult> {
        let mut initial = RecordedCommands::default();
        self.initialize(gpu, &mut initial)?;
        self.evaluate(gpu, &mut initial)?;
        self.optimizer.initialize(
            gpu,
            &mut initial,
            &self.diagonal,
            &self.gradient,
            &self.energy,
            &self.external.status,
        )?;
        let mut direction = RecordedCommands::default();
        self.optimizer
            .direction(gpu, &mut direction, &self.diagonal)?;
        let mut trial = RecordedCommands::default();
        self.optimizer.trial(gpu, &mut trial)?;
        self.evaluate(gpu, &mut trial)?;
        self.optimizer.decide(
            gpu,
            &mut trial,
            &self.gradient,
            &self.energy,
            &self.external.status,
        )?;
        let mut correction = RecordedCommands::default();
        self.correct(gpu, &mut correction)?;
        let direction = GatedCommands::new(
            gpu,
            direction,
            &self.optimizer.control,
            0,
            max_iter,
            self.tolerance >= 1e-4,
        )?;
        let trial = GatedCommands::new(
            gpu,
            trial,
            &self.optimizer.control,
            1,
            max_iter,
            self.tolerance >= 1e-4,
        )?;
        let attempts = max_iter
            .checked_mul(18)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| invalid("resident trial budget overflow"))?;
        let mut status = [0u32; 4];
        let mut checkpoints = 0;
        for first in (0..attempts).step_by(8) {
            let mut encoder = gpu
                .context
                .device
                .create_command_encoder(&Default::default());
            if first == 0 {
                initial.encode(&gpu.context, &mut encoder);
            }
            for _ in first..(first + 8).min(attempts) {
                direction.encode(gpu, &mut encoder);
                trial.encode(gpu, &mut encoder);
            }
            status = self.optimizer.checkpoint(gpu, encoder)?;
            checkpoints += 1;
            if status[0] >= 2 {
                break;
            }
        }
        match status[0] {
            2 | 3 => {}
            4 => return Err(invalid("resident orbital-chart line search failed")),
            5 => {
                return Err(invalid(
                    "nonfinite or rank-deficient initial resident evaluation",
                ))
            }
            _ => {
                return Err(invalid(
                    "resident orbital-chart minimization exceeded max_iter",
                ))
            }
        }
        let mut encoder = gpu
            .context
            .device
            .create_command_encoder(&Default::default());
        correction.encode(&gpu.context, &mut encoder);
        let mut sources = vec![
            (&self.optimizer.accepted_x, self.dimension * 8),
            (&self.gradient, self.dimension * 8),
            (&self.energy, 32),
            (&self.corrected_density, self.n * self.n * 8),
            (&self.native_density, self.native * self.native * 8),
            (&self.retained.status, 4),
            (&self.fragment_results, 6 * self.fragment_count * 8),
        ];
        for fragment in &self.fragments {
            sources.push((&fragment.cc.state, 128));
        }
        gpu.context
            .begin_readback_many(encoder, &sources, "revgxtb complete terminal result")?
            .finish(|s| {
                if pod_vec_from_bytes::<u32>(s[5], 1, "retained chart status")?[0] != 0 {
                    return Err(invalid("retained chart factorization failed"));
                }
                let fragments = unpack(s[6], 6 * self.fragment_count)?;
                if fragments.chunks_exact(6).any(|row| row[5] != 0.0) {
                    return Err(invalid("resident coupled-cluster evaluation failed"));
                }
                let e = unpack(s[2], 4)?;
                Ok(ResidentMatchedResult {
                    coordinates: unpack(s[0], self.dimension)?,
                    iterations: status[1] as usize,
                    status_checkpoints: checkpoints,
                    evaluation: MatchedExternalEvaluation {
                        energy_hartree: e[0],
                        native_energy_hartree: e[1],
                        external_increment_hartree: e[2],
                        probe_energy_hartree: e[3],
                        gradient: unpack(s[1], self.dimension)?,
                        density: Array2::from_shape_vec(
                            (self.n, self.n),
                            unpack(s[3], self.n * self.n)?,
                        )
                        .map_err(|_| invalid("terminal density layout"))?,
                        native_density: Array2::from_shape_vec(
                            (self.native, self.native),
                            unpack(s[4], self.native * self.native)?,
                        )
                        .map_err(|_| invalid("terminal native density layout"))?,
                    },
                    cc_states: s[7..]
                        .iter()
                        .map(|s| unpack(s, 16))
                        .collect::<Result<_>>()?,
                })
            })
    }
}
