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
    atom_count: usize,
    _params: wgpu::Buffer,
    _kernel_matrix: wgpu::Buffer,
    _charge_parameters: wgpu::Buffer,
    atom_output: wgpu::Buffer,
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
            atom_count: input.atom_count,
            _params: params,
            _kernel_matrix: kernel_matrix,
            _charge_parameters: charge_parameters,
            atom_output: atom_output.clone(),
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

    pub(super) fn atom_output(&self) -> &wgpu::Buffer {
        &self.atom_output
    }

    pub(super) fn atom_count(&self) -> usize {
        self.atom_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Compiled only by tests. Production has one ATM entry and no dense route.
    struct DenseAtmReference {
        energy: wgpu::Buffer,
        pipeline: wgpu::ComputePipeline,
        bind_group: wgpu::BindGroup,
        total: super::super::gxtb_resident_response::Step,
        groups: [u32; 3],
    }
    impl DenseAtmReference {
        fn new(
            context: &WebGpuContext,
            electronic: &wgpu::Buffer,
            input: &crate::disp::d4::GxtbD4SRevResidentF32,
            increments: &[f64],
        ) -> Result<Self> {
            let n = input.atm_atoms.len();
            let params = context.create_uniform("dense ATM oracle params", &GxtbResidentClassicalParamsGpu {
                counts: [n as u32, 0, 0, 0], damping: input.atm_damping,
                screening: input.atm_screening,
                cutoff: [input.direct_cutoffs[1], input.direct_cutoffs[3], 0.0, 0.0],
            });
            let atoms = context.create_storage("dense ATM oracle atoms", &input.atm_atoms)?;
            let c6 = context.create_storage("dense ATM oracle C6", &input.atm_c6)?;
            let increments = increments.iter().map(|&value| {
                let hi = value as f32;
                [hi, (value - f64::from(hi)) as f32]
            }).collect::<Vec<_>>();
            let increments = context.create_storage("dense ATM oracle increments", &increments)?;
            let atom_energy = context.create_output::<[f32; 2]>("dense ATM oracle energies", n)?;
            let module = context.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("test-only dense ATM reference"),
                source: wgpu::ShaderSource::Wgsl(include_str!("atm_dense_reference.wgsl").into()),
            });
            let pipeline = context.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("test-only dense ATM reference"), layout: None, module: &module,
                entry_point: Some("gxtb_resident_classical_main"),
                compilation_options: Default::default(), cache: None,
            });
            let entries = [(0, &params), (1, &atoms), (2, &c6), (3, &increments), (4, &atom_energy)]
                .into_iter().map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding, resource: buffer.as_entire_binding(),
                }).collect::<Vec<_>>();
            let bind_group = context.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("dense ATM oracle bindings"),
                layout: &pipeline.get_bind_group_layout(0), entries: &entries,
            });
            let energy = context.create_output::<[f32; 4]>("dense ATM oracle final energy", 1)?;
            let total = super::super::gxtb_resident_response::Step::new(
                context, "gxtb_resident_final_energy_main",
                &[(0, &params), (4, &atom_energy), (5, electronic), (6, &energy)], [1, 1, 1],
            )?;
            // The unchanged oracle uses one invocation per atom.
            Ok(Self { energy, pipeline, bind_group, total,
                groups: [(n as u32).div_ceil(64), 1, 1] })
        }
        fn encode_static(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("test-only dense ATM reference"), ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(self.groups[0], self.groups[1], self.groups[2]);
            context.telemetry.record_dispatch();
        }
        fn encode_total(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
            self.total.encode(context, encoder);
        }
    }

    #[test]
    fn resident_classical_streaming_dense_boundaries() {
        let context = WebGpuContext::request_blocking().expect("GPU for dense ATM boundaries");
        let electronic = context.create_storage("dense boundary electronic", &[[0.0_f32; 2]]).unwrap();
        for n in [31, 32, 33, 65] {
            let mut input = dense_atm_fixture(n);
            for (atom, position) in input.atm_atoms.iter_mut().enumerate() {
                position[3] = 1.0 + (atom % 7) as f32 * 0.25;
            }
            let increments = vec![0.0; n];
            let reference = DenseAtmReference::new(&context, &electronic, &input, &increments).unwrap();
            let actual = GxtbResidentClassicalGraph::new(&context, &electronic, &input, &increments).unwrap();
            assert_eq!(actual.atom.workgroups(), [n as u32, 1, 1]);
            assert_eq!(reference.groups, [(n as u32).div_ceil(64), 1, 1]);
            let mut encoder = context.device.create_command_encoder(&Default::default());
            reference.encode_static(&context, &mut encoder);
            reference.encode_total(&context, &mut encoder);
            actual.encode_static(&context, &mut encoder);
            actual.encode_total(&context, &mut encoder);
            let values = context.begin_readback_many(encoder,
                &[(&reference.energy, 16), (&actual.energy, 16)], "dense ATM boundaries")
                .unwrap().wait_decode(|slices| {
                    Ok([pod_vec_from_bytes::<[f32; 4]>(slices[0], 1, "dense ATM")?[0],
                        pod_vec_from_bytes::<[f32; 4]>(slices[1], 1, "streaming ATM")?[0]])
                }).unwrap();
            assert_eq!(values[0].map(f32::to_bits), values[1].map(f32::to_bits), "n={n}");
        }
    }

    #[test]
    fn resident_classical_real_element_dense_oracle_parity() {
        use crate::container::ContainerCache;
        use crate::disp::d4::D4Dispersion;
        use mctc::io::{read_structure, CoordinateUnit};

        let context = WebGpuContext::request_blocking().expect("GPU for real-element ATM parity");
        let electronic = context.create_storage("real-element ATM electronic", &[[0.0_f32; 2]]).unwrap();
        let mut mismatches = Vec::new();
        for fixture in ["caffeine.xyz", "caffeine8_dense.xyz"] {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../bench_data").join(fixture);
            let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
            let dispersion = D4Dispersion::from_gxtb(&structure);
            let mut cache = ContainerCache::new();
            let input = dispersion.prepare_d4srev_resident_f32(&structure, &mut cache).unwrap();
            let increments = vec![0.0; input.atm_atoms.len()];
            let reference = DenseAtmReference::new(&context, &electronic, &input, &increments).unwrap();
            let actual = GxtbResidentClassicalGraph::new(&context, &electronic, &input, &increments).unwrap();
            let mut encoder = context.device.create_command_encoder(&Default::default());
            reference.encode_static(&context, &mut encoder);
            reference.encode_total(&context, &mut encoder);
            actual.encode_static(&context, &mut encoder);
            actual.encode_total(&context, &mut encoder);
            let values = context.begin_readback_many(encoder,
                &[(&reference.energy, 16), (&actual.energy, 16)], "real-element ATM parity")
                .unwrap().wait_decode(|slices| {
                    Ok([pod_vec_from_bytes::<[f32; 4]>(slices[0], 1, "dense ATM")?[0],
                        pod_vec_from_bytes::<[f32; 4]>(slices[1], 1, "streaming ATM")?[0]])
                }).unwrap();
            let energies = values.map(|value| f64::from(value[0]) + f64::from(value[1]));
            eprintln!("ATM_REAL_PARITY fixture={fixture} atoms={} reference={:.17e} actual={:.17e} delta={:.17e} bits={:?}",
                structure.natoms, energies[0], energies[1], energies[1] - energies[0],
                values.map(|value| value.map(f32::to_bits)));
            if values[0].map(f32::to_bits) != values[1].map(f32::to_bits) {
                mismatches.push(fixture);
            }
        }
        assert!(mismatches.is_empty(), "real-element ATM differs from unchanged dense oracle: {mismatches:?}");
    }

    #[test]
    fn resident_classical_streaming_exceeds_1024_atoms() {
        let context = WebGpuContext::request_blocking().expect("GPU for unbounded ATM neighbor lists");
        let electronic = context.create_storage("unbounded ATM electronic", &[[0.0_f32; 2]]).unwrap();
        let reference = DenseAtmReference::new(&context, &electronic, &sparse_atm_fixture(3), &[0.0; 3]).unwrap();
        let n = 1056;
        let mut input = sparse_atm_fixture(n);
        input.atm_c6.fill(0.0);
        for i in 0..3 { for j in 0..3 { input.atm_c6[i * n + j] = 8.0; } }
        let actual = GxtbResidentClassicalGraph::new(&context, &electronic, &input, &vec![0.0; n]).unwrap();
        let mut encoder = context.device.create_command_encoder(&Default::default());
        reference.encode_static(&context, &mut encoder);
        reference.encode_total(&context, &mut encoder);
        actual.encode_static(&context, &mut encoder);
        actual.encode_total(&context, &mut encoder);
        let values = context.begin_readback_many(encoder, &[(&reference.energy, 16), (&actual.energy, 16)],
            "unbounded ATM parity").unwrap().wait_decode(|slices| {
                Ok([pod_vec_from_bytes::<[f32; 4]>(slices[0], 1, "reference ATM")?[0],
                    pod_vec_from_bytes::<[f32; 4]>(slices[1], 1, "unbounded ATM")?[0]])
            }).unwrap();
        assert_eq!(values[0].map(f32::to_bits), values[1].map(f32::to_bits));
    }

    fn sparse_atm_fixture(n: usize) -> crate::disp::d4::GxtbD4SRevResidentF32 {
        use crate::disp::d4::GxtbD4SRevResidentF32;
        let atm_atoms = (0..n).map(|atom| {
            let x = (atom / 3) as f32 * 80.0;
            match atom % 3 {
                0 => [x, 0.0, 0.0, 1.0],
                1 => [x + 2.0, 0.0, 0.0, 1.0],
                _ => [x + 1.0, 3.0_f32.sqrt(), 0.0, 1.0],
            }
        }).collect();
        GxtbD4SRevResidentF32 {
            direct_coordination_numbers: Vec::new(), kernel_matrix: Vec::new(),
            charge_parameters: Vec::new(), direct_atom_species: Vec::new(),
            direct_atom_r4r2: Vec::new(), direct_species: Vec::new(),
            direct_species_charge: Vec::new(), direct_references: Vec::new(),
            direct_wf: Vec::new(), direct_reference_c6: Vec::new(),
            direct_max_reference_count: 0, direct_pair_damping: [0.0; 4],
            direct_atm_damping: [0.0; 4], direct_cutoffs: [50.0, 25.0, 0.0, 0.0],
            periodic_atm: None, atm_c6: vec![8.0; n * n], atm_atoms,
            atm_damping: [625.0, 2.0, 0.0, 2.0],
            atm_screening: [0.539_521_94, 0.654, 16.0 / 3.0, 1.0],
        }
    }


    fn dense_atm_fixture(n: usize) -> crate::disp::d4::GxtbD4SRevResidentF32 {
        let mut input = sparse_atm_fixture(n);
        for (atom, position) in input.atm_atoms.iter_mut().enumerate() {
            position[0] = 2.0 * (atom % 8) as f32;
            position[1] = 2.0 * ((atom / 8) % 8) as f32;
            position[2] = 2.0 * (atom / 64) as f32;
        }
        input
    }

    #[test]
    fn resident_classical_neighbors_preserve_dense_energy_and_cutoff() {
        let context = WebGpuContext::request_blocking().expect("GPU for exact ATM neighbors");
        let electronic = context.create_storage("neighbor electronic", &[[0.0_f32; 2]]).unwrap();
        for n in [96, 129] {
            for screened in [0.0, 1.0] {
                for radius in [f32::from_bits(25.0_f32.to_bits() - 1), 25.0,
                    f32::from_bits(25.0_f32.to_bits() + 1)] {
                    let mut input = sparse_atm_fixture(n);
                    input.atm_screening[3] = screened;
                    // Axis-aligned cutoff edges exercise adjacent f32 values.
                    input.atm_atoms[1][0] = radius;
                    input.atm_atoms[2][0] = radius * 0.5;
                    input.atm_atoms[2][1] = 2.0;
                    // Isolate this triangle so other clusters cannot hide its cutoff switch.
                    input.atm_c6.fill(0.0);
                    for i in 0..3 { for j in 0..3 { input.atm_c6[i * n + j] = 8.0; } }
                    let increments = vec![0.0; n];
                    let dense = DenseAtmReference::new(
                        &context, &electronic, &input, &increments).unwrap();
                    let sparse = GxtbResidentClassicalGraph::new(
                        &context, &electronic, &input, &increments).unwrap();
                    let mut encoder = context.device.create_command_encoder(&Default::default());
                    dense.encode_static(&context, &mut encoder);
                    dense.encode_total(&context, &mut encoder);
                    sparse.encode_static(&context, &mut encoder);
                    sparse.encode_total(&context, &mut encoder);
                    let values = context.begin_readback_many(encoder,
                        &[(&dense.energy, 16), (&sparse.energy, 16)], "ATM dense-neighbor parity")
                        .unwrap().wait_decode(|slices| {
                            Ok([pod_vec_from_bytes::<[f32; 4]>(slices[0], 1, "dense ATM")?[0],
                                pod_vec_from_bytes::<[f32; 4]>(slices[1], 1, "neighbor ATM")?[0]])
                        }).unwrap();
                    assert_eq!(values[0].map(f32::to_bits), values[1].map(f32::to_bits),
                        "n={n} screened={screened} radius={radius}");
                    let energy = f64::from(values[0][0]) + f64::from(values[0][1]);
                    if radius <= 25.0 {
                        assert!(energy.abs() > 1.0e-12, "cutoff triangle must be active: {energy:e}");
                    } else {
                        assert_eq!(energy, 0.0, "cutoff triangle must be inactive");
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "explicit GPU ATM work and timing comparison"]
    fn resident_classical_neighbor_reduction_benchmark() {
        use std::time::Instant;
        let context = WebGpuContext::request_blocking().expect("GPU for ATM timings");
        let electronic = context.create_storage("ATM timing electronic", &[[0.0_f32; 2]]).unwrap();
        for (n, separated) in [(2, false), (3, false), (24, false), (192, false),
            (96, true), (192, true), (384, true)] {
            let input = if separated { sparse_atm_fixture(n) } else { dense_atm_fixture(n) };
            let increments = vec![0.0; n];
            let dense = DenseAtmReference::new(
                &context, &electronic, &input, &increments).unwrap();
            let sparse = GxtbResidentClassicalGraph::new(
                &context, &electronic, &input, &increments).unwrap();
            let mut timings = [Vec::new(), Vec::new()];
            let mut result = [[0.0_f32; 4]; 2];
            for sample in 0..8 {
                for mode in [sample % 2, 1 - sample % 2] {
                    let start = Instant::now();
                    let mut encoder = context.device.create_command_encoder(&Default::default());
                    for _ in 0..8 {
                        if mode == 0 {
                            dense.encode_static(&context, &mut encoder);
                            dense.encode_total(&context, &mut encoder);
                        } else {
                            sparse.encode_static(&context, &mut encoder);
                            sparse.encode_total(&context, &mut encoder);
                        }
                    }
                    let energy = if mode == 0 { &dense.energy } else { &sparse.energy };
                    result[mode] = context.begin_readback_many(encoder, &[(energy, 16)],
                        "ATM timing output").unwrap().wait_decode(|slices| {
                            Ok(pod_vec_from_bytes::<[f32; 4]>(slices[0], 1, "ATM timing")?[0])
                        }).unwrap();
                    if sample != 0 { timings[mode].push(start.elapsed().as_secs_f64() / 8.0); }
                }
            }
            assert_eq!(result[0].map(f32::to_bits), result[1].map(f32::to_bits));
            for values in &mut timings { values.sort_by(f64::total_cmp); }
            let dense_triples = n * (n - 1) * (n - 2) / 2;
            let wedges = input.atm_atoms.iter().enumerate().map(|(i, a)| {
                let neighbors = input.atm_atoms.iter().enumerate().filter(|(j, b)| {
                    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                    i != *j && d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= input.atm_damping[0]
                }).count();
                neighbors * neighbors.saturating_sub(1) / 2
            }).sum::<usize>();
            let shape = if separated { "separated" } else { "dense" };
            eprintln!("ATM_WORK_GPU atoms={n} shape={shape} dense_triples={dense_triples} streaming_wedges={wedges} dense_s={:.9} streaming_s={:.9} energy_error=0",
                timings[0][3], timings[1][3]);
        }
    }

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
        for n in [257, 1024] {
            let mut atoms = (0..n)
                .map(|i| [1000.0 * (i + 1) as f32, 0.0, 0.0, 1.0])
                .collect::<Vec<_>>();
            atoms[n - 3..].copy_from_slice(&[
                [0.0, 0.0, 0.0, 1.0],
                [2.0, 0.0, 0.0, 1.0],
                [1.0, 3.0_f32.sqrt(), 0.0, 1.0],
            ]);
            let triangle = n == 257;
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

    #[test]
    fn resident_classical_energy_matches_cpu_and_preserves_low_words() {
        use crate::container::ContainerCache;
        use crate::disp::d4::D4Dispersion;
        use mctc::io::{read_structure, CoordinateUnit};

        let context = WebGpuContext::request_blocking().expect("GPU for resident classical test");
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench_data/caffeine.xyz");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let dispersion = D4Dispersion::from_gxtb(&structure);
        let mut cache = ContainerCache::new();
        let input = dispersion
            .prepare_d4srev_resident_f32(&structure, &mut cache)
            .unwrap();
        let expected_atm = dispersion.non_scf_energy(&structure, &mut cache).unwrap();
        assert!(expected_atm.abs() > 1.0e-6);
        let increments = vec![-1234.567890123; input.atm_atoms.len()];
        let electronic = 12345.678901234_f64;
        let electronic_hi = electronic as f32;
        let electronic_buffer = context
            .create_storage(
                "classical test electronic energy",
                &[[
                    electronic_hi,
                    (electronic - f64::from(electronic_hi)) as f32,
                ]],
            )
            .unwrap();

        for cutoff in [false, true] {
            let mut input = input.clone();
            if cutoff {
                input.atm_damping[0] = 1.0e-10;
            }
            let graph =
                GxtbResidentClassicalGraph::new(&context, &electronic_buffer, &input, &increments)
                    .unwrap();
            context.reset_telemetry();
            let mut encoder = context.device.create_command_encoder(&Default::default());
            graph.encode_static(&context, &mut encoder);
            graph.encode_total(&context, &mut encoder);
            let actual = context
                .begin_readback_many(
                    encoder,
                    &[(&graph.energy, size_of::<[f32; 4]>())],
                    "classical test energy",
                )
                .unwrap()
                .wait_decode(|slices| {
                    Ok(pod_vec_from_bytes::<[f32; 4]>(slices[0], 1, "classical test")?[0])
                })
                .unwrap();
            let classical =
                increments.iter().sum::<f64>() + if cutoff { 0.0 } else { expected_atm };
            assert!(
                (f64::from(actual[0]) + f64::from(actual[1]) - classical).abs() < 2.0e-7,
                "cutoff={cutoff} actual={actual:?} expected_classical={classical:.15e}"
            );
            assert!(
                (f64::from(actual[2]) + f64::from(actual[3]) - classical - electronic).abs()
                    < 2.0e-7
            );
            let telemetry = context.telemetry_snapshot();
            assert_eq!(telemetry.dispatches, 2);
            assert_eq!(telemetry.submissions, 1);
            assert_eq!(telemetry.readback_calls, 1);
            assert_eq!(telemetry.hard_waits, 1);
        }
    }

    #[test]
    fn resident_classical_revd4_cutoff_boundaries_match_cpu() {
        use crate::container::ContainerCache;
        use crate::disp::d4::{D4Dispersion, RealspaceCutoff};
        use mctc::io::{Element, Structure};
        use nalgebra::Point3;

        let context = WebGpuContext::request_blocking().expect("GPU for revD4 cutoff");
        let electronic = context.create_storage("cutoff electronic", &[[0.0_f32; 2]]).unwrap();
        for radius in [3.0_f64, 4.998, 5.002] {
            let structure = Structure::new(vec![Element::Carbon; 3], vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(radius, 0.0, 0.0),
                Point3::new(radius/2.0, radius*3.0_f64.sqrt()/2.0, 0.0),
            ]).unwrap();
            for width in [0.0_f64, 2.0, 8.0] {
                let dispersion = D4Dispersion::from_gxtb(&structure)
                    .with_cutoff(RealspaceCutoff { cn: 30.0, disp2: 5.0, disp3: 5.0 }).unwrap()
                    .with_cutoff_widths([width, width]).unwrap();
                let mut cache = ContainerCache::new();
                let input = dispersion.prepare_d4srev_resident_f32(&structure, &mut cache).unwrap();
                assert_eq!(input.direct_cutoffs[3], width.min(5.0) as f32);
                let expected = dispersion.non_scf_energy(&structure, &mut cache).unwrap();
                if radius == 3.0 { assert!(expected.abs() > 1e-10, "active ATM scalar"); }
                let graph = GxtbResidentClassicalGraph::new(&context, &electronic, &input, &[0.0; 3]).unwrap();
                let mut encoder = context.device.create_command_encoder(&Default::default());
                graph.encode_static(&context, &mut encoder);
                graph.encode_total(&context, &mut encoder);
                let actual = context.begin_readback_many(encoder, &[(&graph.energy, 16)], "cutoff ATM output")
                    .unwrap().wait_decode(|s| {
                        let v = pod_vec_from_bytes::<[f32; 4]>(s[0], 1, "cutoff ATM")?[0];
                        Ok(f64::from(v[0])+f64::from(v[1]))
                    }).unwrap();
                let error = (actual-expected).abs();
                eprintln!("MOLECULAR_D4_CUTOFF radius={radius} width={width} energy={expected:e} error={error:e}");
                assert!(error < 2e-13+3e-5*expected.abs());
                if radius > 5.0 { assert_eq!(actual, 0.0); }
                for invalid in [f32::NAN, -1.0] {
                    let mut bad = input.clone();
                    bad.direct_cutoffs[3] = invalid;
                    assert!(GxtbResidentClassicalGraph::new(&context, &electronic, &bad, &[0.0; 3]).is_err());
                }
            }
        }
    }

    #[test]
    fn resident_classical_energy_triangle_and_single_atom_limits() {
        use crate::disp::d4::GxtbD4SRevResidentF32;

        let context = WebGpuContext::request_blocking().expect("GPU for resident classical limits");
        let electronic = context
            .create_storage("classical limits electronic", &[[0.0_f32; 2]])
            .unwrap();
        for (n, width) in [(1, 0.0_f32), (2, 0.0), (3, 0.0), (3, 1.0)] {
            let atoms = [
                [0.0, 0.0, 0.0, 1.0],
                [2.0, 0.0, 0.0, 1.0],
                [1.0, 3.0_f32.sqrt(), 0.0, 1.0],
            ];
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
                direct_cutoffs: [0.0, 2.5, 0.0, width],
                periodic_atm: None,
                atm_c6: vec![8.0; n * n],
                atm_atoms: atoms[..n].to_vec(),
                atm_damping: [6.25, 2.0, 0.0, 2.0],
                atm_screening: [0.0, 0.0, 16.0 / 3.0, 0.0],
            };
            let graph =
                GxtbResidentClassicalGraph::new(&context, &electronic, &input, &vec![0.0; n])
                    .unwrap();
            let mut encoder = context.device.create_command_encoder(&Default::default());
            graph.encode_static(&context, &mut encoder);
            graph.encode_total(&context, &mut encoder);
            let actual = context
                .begin_readback_many(
                    encoder,
                    &[(&graph.energy, size_of::<[f32; 4]>())],
                    "classical limits",
                )
                .unwrap()
                .wait_decode(|slices| {
                    Ok(pod_vec_from_bytes::<[f32; 4]>(slices[0], 1, "classical limits")?[0])
                })
                .unwrap();
            // Equilateral triangle: (1 + 3 cos^3(pi/3))/R^9 and damping s9/7.
            let expected = if n == 3 {
                512.0_f64.sqrt() * 11.0 / 4096.0 * 2.0 / 7.0
            } else {
                0.0
            };
            // At R=2, cutoff=2.5, width=1, every edge switch is 1/2.
            let expected = expected * if width > 0.0 { 0.125 } else { 1.0 };
            assert!((f64::from(actual[2]) + f64::from(actual[3]) - expected).abs() < 1.0e-8,
                "n={n} width={width} actual={actual:?} expected={expected:e}");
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

    #[test]
    fn resident_d4_matches_cpu_factorization_and_uses_one_join() {
        let context = match WebGpuContext::request_blocking() {
            Ok(context) => context,
            Err(error) => {
                eprintln!("skipping resident D4 test: {error}");
                return;
            }
        };
        let charges = [0.35_f32, -0.22, 0.08];
        let atom_state = charges
            .iter()
            .map(|&charge| TestAtomMullikenStateGpu {
                charge_magnet: [charge, 0.0, 0.0, 0.0],
                dipole_charge: [0.0; 4],
                dipole_magnet: [0.0; 4],
                quadrupole_charge0: [0.0; 4],
                quadrupole_charge1: [0.0; 4],
                quadrupole_magnet0: [0.0; 4],
                quadrupole_magnet1: [0.0; 4],
            })
            .collect::<Vec<_>>();
        let matrix = [0.0_f32, -0.11, -0.03, -0.11, 0.0, -0.07, -0.03, -0.07, 0.0];
        let parameters = [
            [1.05_f32, 0.21, 0.8, -0.1],
            [0.92_f32, -0.14, 1.1, 0.2],
            [1.12_f32, 0.08, 0.7, -0.3],
        ];
        let scale = std::array::from_fn::<_, 3, _>(|atom| {
            let p = parameters[atom];
            p[0] + p[1] * (p[2] * charges[atom] + p[3]).tanh()
        });
        let derivative = std::array::from_fn::<_, 3, _>(|atom| {
            let p = parameters[atom];
            let tangent = (p[2] * charges[atom] + p[3]).tanh();
            p[1] * p[2] * (1.0 - tangent * tangent)
        });
        let mut expected_atom = [[0.0_f32; 2]; 3];
        let mut expected_energy = 0.0_f32;
        for atom in 0..3 {
            let matvec = (0..3)
                .map(|source| matrix[atom * 3 + source] * scale[source])
                .sum::<f32>();
            expected_atom[atom] = [0.5 * scale[atom] * matvec, derivative[atom] * matvec];
            expected_energy += expected_atom[atom][0];
        }

        let atom_state_buffer = context
            .create_storage("resident D4 test atom state", &atom_state)
            .expect("create resident D4 atom state");
        let atom_output = context
            .create_output::<[f32; 2]>("resident D4 test atom output", 3)
            .expect("create resident D4 atom output");
        let extra_energy = context
            .create_output::<[f32; 2]>("resident D4 test extra energy", 4)
            .expect("create resident D4 extra energy");
        let graph = GxtbResidentD4Graph::new(
            &context,
            &atom_state_buffer,
            &atom_output,
            &extra_energy,
            1,
            false,
            GxtbResidentD4InputF32 {
                kernel_matrix: &context.create_storage("test D4 kernel",&matrix).unwrap(),
                charge_parameters: &parameters,
                atom_count: 3,
            },
        )
        .expect("prepare resident D4 graph");

        context.reset_telemetry();
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident D4 test"),
            });
        let mut cursor = ResidentDispatchCursor::direct();
        graph.encode_with_cursor(&context, &mut encoder, &mut cursor);
        let (actual_atom, actual_energy) = context
            .begin_readback_many(
                encoder,
                &[
                    (&atom_output, 3 * size_of::<[f32; 2]>()),
                    (&extra_energy, 4 * size_of::<[f32; 2]>()),
                ],
                "resident D4 test outputs",
            )
            .expect("begin resident D4 readback")
            .wait_decode(|slices| {
                Ok((
                    pod_vec_from_bytes::<[f32; 2]>(slices[0], 3, "resident D4 atom output")?,
                    pod_vec_from_bytes::<[f32; 2]>(slices[1], 4, "resident D4 energy output")?,
                ))
            })
            .expect("finish resident D4 readback");
        for (atom, (actual, expected)) in actual_atom.iter().zip(expected_atom).enumerate() {
            for component in 0..2 {
                assert!(
                    (actual[component] - expected[component]).abs() <= 2.0e-5,
                    "resident D4 atom {atom} component {component}: actual={} expected={}",
                    actual[component],
                    expected[component]
                );
            }
        }
        let reduced = actual_energy[1][0] + actual_energy[1][1];
        assert!((reduced - expected_energy).abs() <= 2.0e-5);
        assert_eq!(cursor.count(), 1);
        let telemetry = context.telemetry_snapshot();
        assert_eq!(telemetry.submissions, 1);
        assert_eq!(telemetry.dispatches, 1);
        assert_eq!(telemetry.hard_waits, 1);
        assert_eq!(telemetry.readback_calls, 1);
        assert_eq!(telemetry.upload_calls, 0);
    }
}
