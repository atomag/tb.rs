use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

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
    Finite {source:crate::disp::d4::GxtbD4SRevResidentF32, matrix:wgpu::Buffer},
}
impl WebGpuContext {
    pub(crate) fn finite_scf_dispersion(&self, source:crate::disp::d4::GxtbD4SRevResidentF32)->Result<ScfDispersion> {
        let matrix=self.create_storage("finite D4 geometry matrix",&source.kernel_matrix)?;
        Ok(ScfDispersion::Finite{source,matrix})
    }
}
impl ScfDispersion {
    pub(crate) fn bulk(&self)->Result<&PeriodicD4> {
        match self {Self::Bulk(plan)=>Ok(plan),_=>Err(Error::InvalidInput("bulk gradient requires a periodic D4 plan".into()))}
    }
    pub(super) fn input(&self)->GxtbResidentD4InputF32<'_> {
        let (kernel_matrix,charge_parameters)=match self {
            Self::Bulk(plan)=>(&plan.matrix,&plan.charge_parameters),
            Self::Finite{matrix,source}=>(matrix,&source.charge_parameters),
        };
        GxtbResidentD4InputF32 {kernel_matrix,charge_parameters,atom_count:charge_parameters.len()}
    }
    pub(super) fn classical(&self,ctx:&WebGpuContext,energy:&wgpu::Buffer,increments:&[f64])->Result<GxtbResidentClassicalGraph> {
        match self {
            Self::Bulk(plan)=>GxtbResidentClassicalGraph::periodic(ctx,energy,plan,increments),
            Self::Finite{source,..}=>GxtbResidentClassicalGraph::new(ctx,energy,source,increments),
        }
    }
}
pub(super) struct GxtbResidentClassicalGraph {
    pub(super) energy: wgpu::Buffer,
    atom: super::gxtb_resident_response::Step,
    total: super::gxtb_resident_response::Step,
}

impl GxtbResidentClassicalGraph {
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
        let max_words = context.device.limits().max_storage_buffer_binding_size as usize
            / size_of::<u32>();
        if n == 0
            || matrix_len > max_words
            || d4.atm_c6.len() != matrix_len
            || increments.len() != n
            || electronic_energy.size() < size_of::<[f32; 2]>() as u64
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
        // Preserve the first n [f32; 2] energies, followed by integer-only
        // scratch: a contiguous [atom, neighbor_slot] array of ordered indices.
        let word_count = n.checked_mul(2 + n)
            .filter(|&count| count <= max_words)
            .ok_or_else(|| Error::InvalidInput("resident ATM scratch exceeds device capacity".into()))?;
        let atom_energy = context.create_output::<u32>(
            "resident classical atom energies and compact neighbors", word_count)?;
        let atom = super::gxtb_resident_response::Step::new(
            context, "gxtb_resident_classical_main",
            &[(0, &params), (1, &atoms), (2, &c6), (3, &increments), (4, &atom_energy)],
            [n as u32, 1, 1],
        )?;
        Self::finish(context, electronic_energy, params, atom_energy, atom)
    }
    fn periodic(context:&WebGpuContext,electronic_energy:&wgpu::Buffer,plan:&PeriodicD4,increments:&[f64])->Result<Self> {
        let n=plan.charge_parameters.len();
        if increments.len()!=n || increments.iter().any(|&x|!(x as f32).is_finite()) {
            return Err(Error::InvalidInput("invalid periodic D4 atomic increments".into()));
        }
        let inc=increments.iter().map(|&x|[x as f32,(x-f64::from(x as f32)) as f32]).collect::<Vec<_>>();
        let inc=context.create_storage("periodic atomic increments",&inc)?;
        let params=context.create_uniform("periodic classical energy parameters",&GxtbResidentClassicalParamsGpu{
            counts:[n as u32,0,0,0],damping:[0.0;4],screening:[0.0;4],cutoff:[0.0;4],
        });
        let atom_energy=context.create_output::<[f32;2]>("periodic classical energy",n)?;
        let atom=super::gxtb_resident_response::Step::new(context,"gxtb_d4_lattice_energy_main",&[
            (0,&params),(3,&inc),(4,&atom_energy),(7,&plan.atm)
        ],[(n as u32).div_ceil(64),1,1])?;
        Self::finish(context,electronic_energy,params,atom_energy,atom)
    }
    fn finish(context:&WebGpuContext,electronic_energy:&wgpu::Buffer,params:wgpu::Buffer,
        atom_energy:wgpu::Buffer,atom:super::gxtb_resident_response::Step)->Result<Self> {
        let energy=context.create_output::<[f32;4]>("resident final energy",1)?;
        let total=super::gxtb_resident_response::Step::new(context,"gxtb_resident_final_energy_main",
            &[(0,&params),(4,&atom_energy),(5,electronic_energy),(6,&energy)],[1,1,1])?;
        Ok(Self{energy,atom,total})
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
        let atom_state_bytes = input
            .atom_count
            .checked_mul(7 * size_of::<[f32; 4]>())
            .ok_or_else(|| {
                Error::InvalidInput("resident D4 atom-state bytes overflow usize".to_string())
            })? as u64;
        let atom_output_bytes = input
            .atom_count
            .checked_mul(size_of::<[f32; 2]>())
            .ok_or_else(|| {
                Error::InvalidInput("resident D4 output bytes overflow usize".to_string())
            })? as u64;
        let energy_bytes = energy_slot
            .checked_add(1)
            .and_then(|slots| slots.checked_mul(size_of::<[f32; 2]>()))
            .ok_or_else(|| {
                Error::InvalidInput("resident D4 energy-slot bytes overflow usize".to_string())
            })? as u64;
        if input.atom_count == 0
            || input.atom_count > 1024
            || !input.kernel_matrix.usage().contains(wgpu::BufferUsages::STORAGE)
            || input.kernel_matrix.size() != (4*matrix_len) as u64
            || input.charge_parameters.len() != input.atom_count
            || !input.charge_parameters.iter().flatten()
                .all(|value| value.is_finite())
            || atom_state.size() < atom_state_bytes
            || atom_output.size() < atom_output_bytes
            || extra_energy.size() < energy_bytes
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
        for n in [257, 288, 1024] {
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
            let error = (f64::from(actual[2]) + f64::from(actual[3]) - expected).abs();
            assert!(error < 2.0e-7, "n={n} error={error:e}");
            assert_eq!(&actual[..2], &actual[2..]);
            eprintln!("CLASSICAL_REDUCTION n={n} error={error:e}");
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
