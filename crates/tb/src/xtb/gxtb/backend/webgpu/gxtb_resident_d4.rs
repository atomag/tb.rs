use super::*;
use crate::error::{Error, Result};
use crate::xtb::gxtb_xtb_param_data::SHELL_INCREMENT;
use bytemuck::{Pod, Zeroable};

// D4 binds whole buffers. Shader array indices are u32 even on 64-bit hosts.
pub(super) struct D4Storage(u64);

impl D4Storage {
    pub(super) fn new(context: &WebGpuContext) -> Self {
        let limits = context.device.limits();
        Self(limits.max_storage_buffer_binding_size.min(limits.max_buffer_size))
    }

    pub(super) fn bytes<T>(&self, label: &str, count: usize) -> Result<u64> {
        let bytes = count.checked_mul(size_of::<T>())
            .filter(|_| count != 0 && u32::try_from(count).is_ok())
            .ok_or_else(|| Error::InvalidInput(format!("invalid D4 {label} extent {count}")))? as u64;
        if bytes > self.0 {
            return Err(Error::InvalidInput(format!(
                "D4 {label} requires {bytes} bytes, device binding limit is {}", self.0
            )));
        }
        Ok(bytes)
    }

    fn require<T>(&self, label: &str, buffer: &wgpu::Buffer, count: usize) -> Result<()> {
        let bytes = self.bytes::<T>(label, count)?;
        if buffer.size() < bytes || buffer.size() > self.0
            || !buffer.usage().contains(wgpu::BufferUsages::STORAGE)
        {
            return Err(Error::InvalidInput(format!("invalid D4 {label} binding")));
        }
        Ok(())
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbResidentD4ParamsGpu {
    atom_count: u32,
    energy_slot: u32,
    accumulate_output: u32,
    reserved1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GxtbResidentClassicalParamsGpu {
    counts: [u32; 4],
    damping: [f32; 4],
    screening: [f32; 4],
    cutoff: [f32; 4],
}

pub(crate) enum ScfDispersion {
    Bulk(PeriodicD4),
    Finite {
        matrix: wgpu::Buffer,
        atm: wgpu::Buffer,
        charge_parameters: Vec<[f32; 4]>,
        status: wgpu::Buffer,
        derivatives: Option<FiniteD4Geometry>,
    },
}

pub(crate) struct FiniteD4Geometry {
    pub(super) atoms: wgpu::Buffer,
    pub(super) radii: wgpu::Buffer,
    pub(super) images: wgpu::Buffer,
    pub(super) cn_cutoff: f32,
    pub(super) params: wgpu::Buffer,
    pub(super) tasks: wgpu::Buffer,
    pub(super) factors: wgpu::Buffer,
}

pub(super) struct FiniteD4Response {
    pub(super) steps: Vec<super::gxtb_resident_response::Step>,
    pub(super) status: wgpu::Buffer,
    pub(super) output: wgpu::Buffer,
    pub(super) rows: usize,
    #[cfg(test)]
    pub(super) values: Vec<f32>,
}

#[cfg(test)]
impl FiniteD4Response {
    // Status and exchange follow the strain rows in the same readback range.
    pub(super) fn encode<'a>(
        &'a self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        exchange: &'a wgpu::Buffer,
        shells: usize,
    ) -> Result<(&'a wgpu::Buffer, usize)> {
        let end = self.rows * size_of::<[f32; 2]>();
        let bytes = shells.checked_mul(size_of::<f32>())
            .ok_or_else(|| Error::InvalidInput("D4 exchange size overflow".into()))?;
        let total = (end + 4).checked_add(bytes)
            .ok_or_else(|| Error::InvalidInput("D4 handoff size overflow".into()))?;
        if total as u64 > self.output.size() || bytes as u64 > exchange.size() {
            return Err(Error::InvalidInput("invalid finite D4 derivative handoff".into()));
        }
        if !self.values.is_empty() {
            return Ok((exchange, bytes));
        }
        encoder.clear_buffer(&self.status, 0, None);
        for step in &self.steps {
            step.encode(context, encoder);
        }
        encoder.copy_buffer_to_buffer(&self.status, 0, &self.output, end as u64, 4);
        encoder.copy_buffer_to_buffer(exchange, 0, &self.output, (end + 4) as u64, bytes as u64);
        Ok((&self.output, total))
    }

    pub(super) fn decode<'a>(&mut self, data: &'a [u8]) -> Result<&'a [u8]> {
        if !self.values.is_empty() {
            return Ok(data);
        }
        let end = self.rows * size_of::<[f32; 2]>();
        if data.len() < end + 4 {
            return Err(Error::InvalidInput("truncated D4 derivative handoff".into()));
        }
        let status = pod_slice_from_bytes::<u32>(&data[end..end + 4], 1, "finite D4 status")?[0];
        if status != 0 {
            return Err(Error::Numerical(format!("finite D4 derivative status {status}")));
        }
        let rows = pod_slice_from_bytes::<[f32; 2]>(&data[..end], self.rows, "finite D4 derivatives")?;
        self.values.extend(rows.iter().map(|v| v[0] + v[1]));
        if self.values.iter().any(|v| !v.is_finite()) {
            self.values.clear();
            return Err(Error::Numerical("nonfinite D4 derivatives".into()));
        }
        Ok(&data[end + 4..])
    }
}

// Model::atomic_increment_energies uses this immutable table. Split each entry
// at compile time to preserve the low word without runtime f64 arithmetic.
const INCREMENT_WORDS: [[f32; 2]; SHELL_INCREMENT.len()] = {
    let mut words = [[0.0; 2]; SHELL_INCREMENT.len()];
    let mut i = 0;
    while i < words.len() {
        let value = SHELL_INCREMENT[i];
        let high = value as f32;
        words[i] = [high, (value - high as f64) as f32];
        i += 1;
    }
    words
};

impl ScfDispersion {
    // The scheduler copies this word into external_status[1] after each SCF reset.
    pub(super) fn finite_status(&self) -> Option<&wgpu::Buffer> {
        match self {
            Self::Finite { status, .. } => Some(status),
            Self::Bulk(_) => None,
        }
    }

    pub(super) fn input(&self)->GxtbResidentD4InputF32<'_> {
        let (kernel_matrix,charge_parameters)=match self {
            Self::Bulk(plan)=>(&plan.matrix,&plan.charge_parameters),
            Self::Finite { matrix, charge_parameters, .. } => (matrix, charge_parameters),
        };
        GxtbResidentD4InputF32 {kernel_matrix,charge_parameters,atom_count:charge_parameters.len()}
    }
    pub(super) fn classical(
        &self,
        ctx: &WebGpuContext,
        energy: &wgpu::Buffer,
        atomic_numbers: &[usize],
        increments: &[f64],
    ) -> Result<GxtbResidentClassicalGraph> {
        let atm = match self {
            Self::Bulk(plan) => &plan.atm,
            Self::Finite { atm, .. } => atm,
        };
        if increments.len() != atomic_numbers.len() || increments.len() != self.input().atom_count {
            return Err(Error::InvalidInput("invalid resident D4 increment extent".into()));
        }
        let mut words = Vec::with_capacity(increments.len());
        for (&z, &value) in atomic_numbers.iter().zip(increments) {
            let i = z.wrapping_sub(1);
            if SHELL_INCREMENT.get(i).map(|x| x.to_bits()) != Some(value.to_bits()) {
                return Err(Error::InvalidInput("inconsistent g-xTB atomic increment".into()));
            }
            words.push(INCREMENT_WORDS[i]);
        }
        GxtbResidentClassicalGraph::from_atm(ctx, energy, atm, &words)
    }
}
pub(super) struct GxtbResidentClassicalGraph {
    pub(super) energy: wgpu::Buffer,
    pub(super) atom_energy: wgpu::Buffer,
    atom: super::gxtb_resident_response::Step,
    total: super::gxtb_resident_response::Step,
}

impl GxtbResidentClassicalGraph {
    #[cfg(test)]
    pub(super) fn new(
        context: &WebGpuContext,
        electronic_energy: &wgpu::Buffer,
        d4: &crate::disp::d4::GxtbD4SRevResidentF32,
        increments: &[f64],
    ) -> Result<Self> {
        let n = d4.atm_atoms.len();
        let matrix_len = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("resident ATM matrix extent overflows usize".into())
        })?;
        // The first two words per atom hold energy. The remaining words hold neighbor indices.
        let word_count = n.checked_mul(2).and_then(|v| matrix_len.checked_add(v))
            .ok_or_else(|| Error::InvalidInput("resident ATM scratch extent overflow".into()))?;
        let storage = D4Storage::new(context);
        storage.bytes::<u32>("ATM scratch", word_count)?;
        storage.bytes::<[f32; 4]>("ATM atoms", n)?;
        storage.require::<[f32; 2]>("electronic energy", electronic_energy, 1)?;
        if d4.atm_c6.len() != matrix_len
            || increments.len() != n
            || !d4
                .atm_atoms
                .iter()
                .flatten()
                .chain(&d4.atm_c6)
                .chain(&d4.atm_damping)
                .chain(&d4.atm_screening)
                .all(|x| x.is_finite())
            || d4.atm_atoms.iter().any(|atom| atom[3] <= 0.0)
            || d4.atm_damping[0] <= 0.0
            || !d4.direct_cutoffs[3].is_finite()
            || d4.direct_cutoffs[3] < 0.0
            || (d4.direct_cutoffs[3] > 0.0
                && (!d4.direct_cutoffs[1].is_finite()
                    || d4.direct_cutoffs[3] > d4.direct_cutoffs[1]))
            || increments
                .iter()
                .any(|x| !x.is_finite() || !(*x as f32).is_finite())
            || d4.periodic_atm.as_ref().is_some_and(|values| {
                values.len() != n
                    || values
                        .iter()
                        .any(|x| !x.is_finite() || !(*x as f32).is_finite())
            })
        {
            return Err(Error::InvalidInput(
                "resident classical inputs are inconsistent or non-finite".into(),
            ));
        }
        // The periodic ATM image sum is geometry-only. Combine it with the
        // static energy plane before narrowing; dynamic D4 remains device-owned.
        let increments: Vec<[f32; 2]> = increments
            .iter()
            .enumerate()
            .map(|(atom, &value)| {
                let value = value + d4.periodic_atm.as_ref().map_or(0.0, |values| values[atom]);
                let hi = value as f32;
                [hi, (value - f64::from(hi)) as f32]
            })
            .collect();
        let mut damping = d4.atm_damping;
        if d4.periodic_atm.is_some() {
            damping[1] = 0.0;
        }
        let params = context.create_uniform(
            "resident classical params",
            &GxtbResidentClassicalParamsGpu {
                counts: [n as u32, 0, 0, 0],
                damping,
                screening: d4.atm_screening,
                cutoff: [d4.direct_cutoffs[1], d4.direct_cutoffs[3], 0.0, 0.0],
            },
        );
        let atoms = context.create_storage("resident ATM atoms", &d4.atm_atoms)?;
        let c6 = context.create_storage("resident ATM C6", &d4.atm_c6)?;
        let increments = context.create_storage("resident atomic increments", &increments)?;
        let atom_energy = context.create_output::<u32>(
            "resident classical atom energies and compact neighbors", word_count)?;
        let atom = super::gxtb_resident_response::Step::new(
            context, "gxtb_resident_classical_main",
            &[(0, &params), (1, &atoms), (2, &c6), (3, &increments), (4, &atom_energy)],
            [n as u32, 1, 1],
        )?;
        Self::finish(context, electronic_energy, params, atom_energy, atom)
    }
    fn from_atm(
        context: &WebGpuContext,
        electronic_energy: &wgpu::Buffer,
        atm: &wgpu::Buffer,
        increments: &[[f32; 2]],
    ) -> Result<Self> {
        let n = increments.len();
        let storage = D4Storage::new(context);
        storage.require::<[f32; 2]>("electronic energy", electronic_energy, 1)?;
        if atm.size() != storage.bytes::<[[f32; 32]; 2]>("ATM records", n)?
            || !atm.usage().contains(wgpu::BufferUsages::STORAGE)
        {
            return Err(Error::InvalidInput("invalid resident D4 energy buffers".into()));
        }
        let inc=context.create_storage("resident atomic increments",increments)?;
        let params=context.create_uniform("resident classical energy parameters",&GxtbResidentClassicalParamsGpu{
            counts:[n as u32,0,0,0],damping:[0.0;4],screening:[0.0;4],cutoff:[0.0;4],
        });
        let atom_energy=context.create_output::<[f32;2]>("resident classical energy",n)?;
        let atom=super::gxtb_resident_response::Step::new(context,"gxtb_d4_lattice_energy_main",&[
            (0,&params),(3,&inc),(4,&atom_energy),(7,atm)
        ],[(n as u32).div_ceil(64),1,1])?;
        Self::finish(context,electronic_energy,params,atom_energy,atom)
    }
    fn finish(context:&WebGpuContext,electronic_energy:&wgpu::Buffer,params:wgpu::Buffer,
        atom_energy:wgpu::Buffer,atom:super::gxtb_resident_response::Step)->Result<Self> {
        let energy=context.create_output::<[f32;4]>("resident final energy",1)?;
        let total=super::gxtb_resident_response::Step::new(context,"gxtb_resident_final_energy_main",
            &[(0,&params),(4,&atom_energy),(5,electronic_energy),(6,&energy)],[1,1,1])?;
        Ok(Self { energy, atom_energy, atom, total })
    }
    pub(super) fn encode_static(&self,context:&WebGpuContext,encoder:&mut wgpu::CommandEncoder) {
        self.atom.encode(context,encoder);
    }
    pub(super) fn encode_total(&self,context:&WebGpuContext,encoder:&mut wgpu::CommandEncoder) {
        self.total.encode(context,encoder);
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct GxtbResidentD4InputF32<'a> {
    pub(super) kernel_matrix: &'a wgpu::Buffer,
    pub(super) charge_parameters: &'a [[f32; 4]],
    pub(super) atom_count: usize,
}

pub(super) struct GxtbResidentD4Graph {
    _params: wgpu::Buffer,
    _kernel_matrix: wgpu::Buffer,
    _charge_parameters: wgpu::Buffer,
    _atom_output: wgpu::Buffer,
    _extra_energy: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
}

impl GxtbResidentD4Graph {
    pub(super) fn new(
        context: &WebGpuContext,
        atom_state: &wgpu::Buffer,
        atom_output: &wgpu::Buffer,
        extra_energy: &wgpu::Buffer,
        energy_slot: usize,
        accumulate_output: bool,
        input: GxtbResidentD4InputF32<'_>,
    ) -> Result<Self> {
        let matrix_len = input
            .atom_count
            .checked_mul(input.atom_count)
            .ok_or_else(|| {
                Error::InvalidInput("resident D4 matrix extent overflows usize".to_string())
            })?;
        let storage = D4Storage::new(context);
        let matrix_bytes = storage.bytes::<f32>("pair matrix", matrix_len)?;
        storage.bytes::<[f32; 4]>("charge parameters", input.atom_count)?;
        storage.require::<super::gxtb_mulliken::AtomMullikenStateGpu>(
            "atom state", atom_state, input.atom_count,
        )?;
        storage.require::<[f32; 2]>("atom output", atom_output, input.atom_count)?;
        let slots = energy_slot.checked_add(1)
            .ok_or_else(|| Error::InvalidInput("resident D4 energy slot overflow".into()))?;
        storage.require::<[f32; 2]>("extra energy", extra_energy, slots)?;
        if !input.kernel_matrix.usage().contains(wgpu::BufferUsages::STORAGE)
            || input.kernel_matrix.size() != matrix_bytes
            || input.charge_parameters.len() != input.atom_count
            || !input.charge_parameters.iter().flatten()
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "resident g-xTB D4 inputs are inconsistent or non-finite".to_string(),
            ));
        }

        let params = context.create_uniform(
            "resident g-xTB D4 params",
            &GxtbResidentD4ParamsGpu {
                atom_count: to_u32(input.atom_count, "resident D4 atom count")?,
                energy_slot: to_u32(energy_slot, "resident D4 energy slot")?,
                accumulate_output: u32::from(accumulate_output),
                reserved1: 0,
            },
        );
        let kernel_matrix = input.kernel_matrix.clone();
        let charge_parameters = context.create_storage(
            "resident g-xTB D4 charge parameters",
            input.charge_parameters,
        )?;
        let pipeline = context.pipeline(find_kernel("gxtb_resident_d4_main")?);
        let layout = pipeline.get_bind_group_layout(0);
        let bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("resident g-xTB D4"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: atom_state.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: kernel_matrix.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: charge_parameters.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: atom_output.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: extra_energy.as_entire_binding(),
                    },
                ],
            });
        Ok(Self {
            _params: params,
            _kernel_matrix: kernel_matrix,
            _charge_parameters: charge_parameters,
            _atom_output: atom_output.clone(),
            _extra_energy: extra_energy.clone(),
            pipeline,
            bind_group,
        })
    }

    pub(super) fn append_dispatches(&self, target: &mut Vec<ResidentDispatchIndirectArgs>) {
        target.push([1, 1, 1].into());
    }

    pub(super) fn encode_in_pass_with_cursor(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        cursor.dispatch(pass, [1, 1, 1]);
        context.telemetry.record_dispatch();
    }

    #[cfg(test)]
    pub(super) fn encode_with_cursor(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("resident g-xTB D4"),
            ..Default::default()
        });
        self.encode_in_pass_with_cursor(context, &mut pass, cursor);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_atom_reductions_cover_strided_tail_atoms() {
        use super::super::gxtb_resident_repulsion::{
            GxtbResidentRepulsionGraph, GxtbResidentRepulsionInputF32,
        };

        let context = WebGpuContext::request_blocking().expect("GPU for atom reduction boundaries");
        for n in [257, 288, 1024, 1025] {
            let charges = (0..n)
                .map(|i| (i % 13) as f32 * 0.02 - 0.12)
                .collect::<Vec<_>>();
            let states = charges
                .iter()
                .map(|&q| {
                    let mut state = TestAtomMullikenStateGpu::zeroed();
                    state.charge_magnet[0] = q;
                    state
                })
                .collect::<Vec<_>>();
            let matrix = (0..n * n)
                .map(|i| {
                    let row = i / n;
                    let col = i % n;
                    if row == col {
                        0.0
                    } else {
                        -(((row + col) % 11 + 1) as f32) * 1.0e-5
                    }
                })
                .collect::<Vec<_>>();
            let repulsion_matrix = matrix.iter().map(|&v| -v).collect::<Vec<_>>();
            let d4_parameters = vec![[1.05_f32, 0.21, 0.8, -0.1]; n];
            let repulsion_parameters = vec![[2.0_f32, 0.2, 0.03, 0.0]; n];
            let states = context
                .create_storage("atom boundary states", &states)
                .unwrap();
            let kernel = context
                .create_storage("atom boundary repulsion kernel", &repulsion_matrix)
                .unwrap();
            let d4_output = context
                .create_output::<[f32; 2]>("atom boundary D4", n)
                .unwrap();
            let repulsion_output = context
                .create_output::<[f32; 2]>("atom boundary repulsion", n)
                .unwrap();
            let energies = context
                .create_output::<[f32; 2]>("atom boundary totals", 2)
                .unwrap();
            let d4 = GxtbResidentD4Graph::new(
                &context,
                &states,
                &d4_output,
                &energies,
                0,
                false,
                GxtbResidentD4InputF32 {
                    kernel_matrix: &context.create_storage("test D4 kernel",&matrix).unwrap(),
                    charge_parameters: &d4_parameters,
                    atom_count: n,
                },
            )
            .unwrap();
            let repulsion = GxtbResidentRepulsionGraph::new(
                &context,
                &states,
                &repulsion_output,
                &energies,
                1,
                GxtbResidentRepulsionInputF32 {
                    kernel_matrix: &kernel,
                    charge_parameters: &repulsion_parameters,
                    atom_count: n,
                },
            )
            .unwrap();
            let mut encoder = context.device.create_command_encoder(&Default::default());
            d4.encode_with_cursor(
                &context,
                &mut encoder,
                &mut ResidentDispatchCursor::direct(),
            );
            repulsion.encode(&context, &mut encoder);
            let (outputs, totals) = context
                .begin_readback_many(
                    encoder,
                    &[
                        (&d4_output, n * size_of::<[f32; 2]>()),
                        (&repulsion_output, n * size_of::<[f32; 2]>()),
                        (&energies, 2 * size_of::<[f32; 2]>()),
                    ],
                    "atom boundary outputs",
                )
                .unwrap()
                .wait_decode(|slices| {
                    Ok((
                        [
                            pod_vec_from_bytes::<[f32; 2]>(slices[0], n, "atom boundary D4")?,
                            pod_vec_from_bytes::<[f32; 2]>(
                                slices[1],
                                n,
                                "atom boundary repulsion",
                            )?,
                        ],
                        pod_vec_from_bytes::<[f32; 2]>(slices[2], 2, "atom boundary totals")?,
                    ))
                })
                .unwrap();
            let mut scales = Vec::with_capacity(n);
            let mut derivatives = Vec::with_capacity(n);
            for atom in 0..n {
                let q = f64::from(charges[atom]);
                let p = d4_parameters[atom].map(f64::from);
                let r = repulsion_parameters[atom].map(f64::from);
                let t = (p[2] * q + p[3]).tanh();
                scales.push([p[0] + p[1] * t, r[0] * (1.0 - r[1] * q + r[2] * q * q)]);
                derivatives.push([p[1] * p[2] * (1.0 - t * t), r[0] * (-r[1] + 2.0 * r[2] * q)]);
            }
            let mut expected_total = [0.0_f64; 2];
            let mut max_error = [0.0_f64; 2];
            for atom in 0..n {
                let mut matvec = [0.0_f64; 2];
                for source in 0..n {
                    let value = f64::from(matrix[atom * n + source]);
                    matvec[0] += value * scales[source][0];
                    matvec[1] -= value * scales[source][1];
                }
                for kind in 0..2 {
                    let expected = [
                        0.5 * scales[atom][kind] * matvec[kind],
                        derivatives[atom][kind] * matvec[kind],
                    ];
                    for component in 0..2 {
                        let error =
                            (f64::from(outputs[kind][atom][component]) - expected[component]).abs();
                        max_error[kind] = max_error[kind].max(error);
                        assert!(
                            error < 2.0e-6,
                            "n={n} kind={kind} atom={atom} component={component} error={error:e}"
                        );
                    }
                    expected_total[kind] += expected[0];
                }
            }
            for kind in 0..2 {
                assert!(outputs[kind][n - 1][0].abs() > 1.0e-4);
                assert!(outputs[kind][n - 1][1].abs() > 1.0e-4);
                let error = (f64::from(totals[kind][0]) + f64::from(totals[kind][1])
                    - expected_total[kind])
                    .abs();
                assert!(error < 2.0e-6 * expected_total[kind].abs().max(1.0));
                eprintln!(
                    "ATOM_REDUCTION n={n} kind={kind} max_error={:e} total_error={error:e}",
                    max_error[kind]
                );
            }
        }
    }

    #[test]
    fn resident_classical_reduction_includes_tail_increment_and_triangle() {
        use crate::disp::d4::GxtbD4SRevResidentF32;

        let context = WebGpuContext::request_blocking().expect("GPU for classical boundary");
        let electronic = context
            .create_storage("classical boundary electronic", &[[0.0_f32; 2]])
            .unwrap();
        // 1056 atoms also exercise ATM streaming beyond 1024 atoms.
        for n in [257, 1024, 1056] {
            let mut atoms = (0..n)
                .map(|i| [1000.0 * (i + 1) as f32, 0.0, 0.0, 1.0])
                .collect::<Vec<_>>();
            atoms[n - 3..].copy_from_slice(&[
                [0.0, 0.0, 0.0, 1.0],
                [2.0, 0.0, 0.0, 1.0],
                [1.0, 3.0_f32.sqrt(), 0.0, 1.0],
            ]);
            let triangle = n != 1024;
            let input = GxtbD4SRevResidentF32 {
                direct_coordination_numbers: Vec::new(),
                kernel_matrix: Vec::new(),
                charge_parameters: Vec::new(),
                direct_atom_species: Vec::new(),
                direct_atom_r4r2: Vec::new(),
                direct_species: Vec::new(),
                direct_species_charge: Vec::new(),
                direct_references: Vec::new(),
                direct_wf: Vec::new(),
                direct_reference_c6: Vec::new(),
                direct_max_reference_count: 0,
                direct_pair_damping: [0.0; 4],
                direct_atm_damping: [0.0; 4],
                direct_cutoffs: [0.0; 4],
                periodic_atm: None,
                atm_c6: vec![8.0; n * n],
                atm_atoms: atoms,
                atm_damping: [100.0, if triangle { 2.0 } else { 0.0 }, 0.0, 2.0],
                atm_screening: [0.0, 0.0, 16.0 / 3.0, 0.0],
            };
            let mut increments = vec![0.0; n];
            increments[0] = -1234.567890123;
            increments[n / 2] = 5.0000000001;
            increments[n - 1] = 2345.678901234;
            let graph = GxtbResidentClassicalGraph::new(&context, &electronic, &input, &increments)
                .unwrap();
            let mut encoder = context.device.create_command_encoder(&Default::default());
            graph.encode_static(&context, &mut encoder);
            graph.encode_total(&context, &mut encoder);
            let actual = context
                .begin_readback_many(
                    encoder,
                    &[(&graph.energy, size_of::<[f32; 4]>())],
                    "classical boundary output",
                )
                .unwrap()
                .wait_decode(|slices| {
                    Ok(pod_vec_from_bytes::<[f32; 4]>(slices[0], 1, "classical boundary")?[0])
                })
                .unwrap();
            let expected = increments.iter().sum::<f64>()
                + if triangle {
                    512.0_f64.sqrt() * 11.0 / 4096.0 * 2.0 / 7.0
                } else {
                    0.0
                };
            let energy = f64::from(actual[2]) + f64::from(actual[3]);
            let error = (energy - expected).abs();
            assert!(error < 2.0e-7, "n={n} actual={energy:e} expected={expected:e} error={error:e}");
            assert_eq!(&actual[..2], &actual[2..]);
            eprintln!("CLASSICAL_REDUCTION n={n} error={error:e}");
        }
        translated_triangle_response(&context);
    }

    fn translated_triangle_response(context: &WebGpuContext) {
        use mctc::io::{Element, Structure};
        use nalgebra::Point3;

        // The CPU reference sees one triangle. The GPU copies are farther
        // apart than the CN, pair and ATM cutoffs.
        let triangle = Structure::new(
            vec![Element::Carbon; 3],
            vec![Point3::origin(), Point3::new(1.0, 0.0, 0.0), Point3::new(3.0, 3.0, -1.0)],
        ).unwrap();
        // Atoms 1 and 1025 share a CN lane. At B and B+1 even the middle
        // words coincide. The last two copies cross high and middle boundaries.
        let n = 1027;
        let shift = (1_u64 << 52) as f64;
        let b = shift + (1_u64 << 27) as f64;
        let copies = [
            ([1, n - 2, n - 1], Point3::new(16_777_216.0, shift, -shift)),
            ([2, 3, 4], Point3::new(b, shift, -shift)),
            ([5, 6, 7], Point3::new(shift - 1.0, shift - 1.0, -shift + 1.0)),
            ([8, 9, 10], Point3::new(-b - 1.0, b - 1.0, -b + 1.0)),
        ];
        compare_triangle_response(context, &triangle, &copies, n, None, true);

        // The long edge is j-k for owner zero. Its transverse components
        // distinguish the CPU's two rounded additions from one exact dot product.
        let eps = 1.0 / (1_u64 << 24) as f64;
        let narrow = 1.0 / (1_u64 << 16) as f64;
        let radius = 3.0 + eps + 1.0 / (1_u64 << 51) as f64;
        let below = 1.0 - 1.0 / (1_u64 << 30) as f64;
        let minimum = eps / 4.0;
        for (x, y, z, cutoff, widths, included) in [
            (3.0 + eps, 0.0, 0.0, 3.0, [0.0; 2], false),
            (3.0, 0.0, 1.0 / 2048.0, 3.0, [0.0; 2], false),
            (3.0, eps / 4.0, 0.0, 3.0, [0.0; 2], true),
            // Both additions individually tie at 9. The even result is 9 each time.
            (3.0, eps / 2.0, eps / 2.0, 3.0, [0.0; 2], true),
            (3.0, 0.0, 0.0, 3.0, [eps; 2], false),
            // The ATM onset rounds to the outer radius. Keep the pair cutoff hard.
            (3.0, 0.0, 0.0, 3.0, [0.0, 1.0 / (1_u64 << 54) as f64], true),
            (radius, 0.0, 0.0, radius, [0.0; 2], true),
            (3.0 - eps / 2.0, 0.0, 0.0, 3.0, [eps; 2], true),
            // The switch argument is 0.49609375 despite the rounded f32 midpoint.
            (3.0 - narrow / 2.0 + eps, 0.0, 0.0, 3.0, [narrow; 2], true),
            // The f32 squared distances match the lower bounds. The CPU excludes them.
            (1.0e-6 * below, 0.0, 0.0, 2.0, [0.0; 2], false),
            (minimum * below, 0.0, 0.0, 3.0, [0.0; 2], false),
            // The pair at exactly 2^-26 is valid. Exclude the distant third atom.
            (minimum, 0.0, 0.0, 2.0, [0.0; 2], false),
        ] {
            let boundary = Structure::new(
                vec![Element::Carbon; 3],
                vec![Point3::new(1.5, 2.0, 0.0), Point3::origin(), Point3::new(x, y, z)],
            ).unwrap();
            compare_triangle_response(
                context, &boundary, &[([0, 1, 2], Point3::origin())], 3,
                Some((cutoff, widths)), included,
            );
        }
    }

    fn compare_triangle_response(
        context: &WebGpuContext,
        triangle: &mctc::io::Structure,
        copies: &[([usize; 3], nalgebra::Point3<f64>)],
        n: usize,
        boundary: Option<(f64, [f64; 2])>,
        expect_atm: bool,
    ) {
        use crate::container::ContainerCache;
        use crate::disp::d4::{D4Dispersion, RealspaceCutoff};
        use mctc::io::{Element, Structure};
        use nalgebra::Point3;

        let shift = (1_u64 << 52) as f64;
        let charges = ndarray::array![0.25, -0.125, -0.125];
        let mut positions = (0..n)
            .map(|i| Point3::new(1000.0 * i as f64, shift, -shift))
            .collect::<Vec<_>>();
        let mut states = vec![TestAtomMullikenStateGpu::zeroed(); n];
        for (active, origin) in copies {
            for (local, &i) in active.iter().enumerate() {
                positions[i] = *origin + triangle.positions[local].coords;
                states[i].charge_magnet[0] = charges[local] as f32;
            }
        }
        let structure = Structure::new(vec![Element::Carbon; n], positions).unwrap();
        let mut model = context.resident_d4_references(&structure).unwrap();
        let mut reference = D4Dispersion::from_gxtb(triangle);
        if let Some((radius, widths)) = boundary {
            model.cutoff = RealspaceCutoff { cn: radius, disp2: radius, disp3: radius };
            model.widths = widths;
            reference = reference.with_cutoff(model.cutoff).unwrap()
                .with_cutoff_widths(model.widths).unwrap();
        }
        let cpu = reference.d4srev_fixed_charge_derivative_components(triangle, &charges).unwrap();
        let kernel = reference.prepare_d4srev_resident_f32(triangle, &mut ContainerCache::new()).unwrap();
        let gradient = &cpu.two_body_pair_gradient + &cpu.two_body_cn_gradient + &cpu.atm_gradient;
        let sigma = &cpu.two_body_pair_sigma + &cpu.two_body_cn_sigma + &cpu.atm_sigma;
        let plan = context.finite_scf_dispersion(&structure, &model, true).unwrap();
        let ScfDispersion::Finite { matrix, atm, status, derivatives: Some(d4), .. } = &plan
            else { unreachable!() };
        let state = context.create_storage("translated D4 charges", &states).unwrap();
        let exchange = context.create_mutable_readback_storage("D4 exchange", &vec![0.5_f32; n]).unwrap();
        let mut response = plan.finite_response(context, &state, n).unwrap();
        let mut encoder = context.device.create_command_encoder(&Default::default());
        let handoff = response.encode(context, &mut encoder, &exchange, n).unwrap();
        let ticket = context.begin_readback_many(
            encoder,
            &[handoff, (status, 4), (matrix, 4 * n * n), (atm, 2 * n * 128), (&d4.atoms, 64 * n)],
            "translated D4 triangle",
        ).unwrap();
        ticket.wait_decode(|data| {
            let tail = response.decode(data[0])?;
            assert_eq!(pod_slice_from_bytes::<f32>(tail, n, "exchange")?, vec![0.5; n]);
            assert_eq!(pod_slice_from_bytes::<u32>(data[1], 1, "geometry status")?, &[0]);
            let pair = pod_slice_from_bytes::<f32>(data[2], n * n, "pair matrix")?;
            let records = pod_slice_from_bytes::<[f32; 32]>(data[3], 2 * n, "ATM")?;
            let atoms = pod_slice_from_bytes::<[f32; 16]>(data[4], n, "D4 atoms")?;
            assert_eq!(cpu.atm_energy != 0.0, expect_atm, "{boundary:?} CPU ATM={:e}", cpu.atm_energy);
            for (active, origin) in copies {
                let mut energy = 0.0;
                for (a, &i) in active.iter().enumerate() {
                    let cn = f64::from(atoms[i][4]);
                    let expected_cn = cpu.coordination_numbers[a];
                    let cn_error = (cn - expected_cn).abs();
                    assert!(cn_error <= 2e-6,
                        "CN {i} at {origin:?}, {boundary:?} actual={cn:e} expected={expected_cn:e} error={cn_error:e}");
                    energy += f64::from(records[i][11]) + f64::from(records[n + i][11]);
                    for (b, &j) in active.iter().enumerate() {
                        let expected = kernel.kernel_matrix[3 * a + b];
                        let actual = pair[n * i + j];
                        let error = (actual - expected).abs();
                        assert!(error <= 5e-5 * expected.abs(),
                            "pair {i},{j} at {origin:?}, {boundary:?} actual={actual:e} expected={expected:e} error={error:e} CN=({:e},{:e}) expected CN=({:e},{:e})",
                            atoms[i][4], atoms[j][4], expected_cn, cpu.coordination_numbers[b]);
                    }
                }
                let error = (energy - cpu.atm_energy).abs();
                assert!(error <= 1e-4 * cpu.atm_energy.abs(),
                    "ATM at {origin:?}, {boundary:?} actual={energy:e} expected={:e} error={error:e}", cpu.atm_energy);
            }
            Ok(())
        }).unwrap();
        for (row, &value) in response.values.iter().enumerate() {
            let expected = if row < 3 * n {
                copies.iter()
                    .find_map(|(active, _)| active.iter().position(|&i| i == row / 3))
                    .map_or(0.0, |a| gradient[[a, row % 3]])
            } else {
                copies.len() as f64 * sigma[[row / 3 - n, row % 3]]
            };
            let error = (f64::from(value) - expected).abs();
            assert!(error <= 5e-8 + 5e-5 * expected.abs(),
                "D4 row {row}, {boundary:?} actual={value:e} expected={expected:e} error={error:e}");
        }
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Pod, Zeroable)]
    struct TestAtomMullikenStateGpu {
        charge_magnet: [f32; 4],
        dipole_charge: [f32; 4],
        dipole_magnet: [f32; 4],
        quadrupole_charge0: [f32; 4],
        quadrupole_charge1: [f32; 4],
        quadrupole_magnet0: [f32; 4],
        quadrupole_magnet1: [f32; 4],
    }

}
