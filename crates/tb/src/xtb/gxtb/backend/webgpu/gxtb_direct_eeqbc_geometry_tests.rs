//! No CPU matrix, solution or coordinate Jacobian is uploaded to this graph.
use super::*;
use crate::multicharge::eeqbc2025::{
    Eeqbc2025Model, Eeqbc2025Parameters, Eeqbc2025PeriodicSolveInput,
};
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3, Vector3};
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EeqParams {
    counts: [u32; 4],
    ranges: [u32; 4],
    global_values: [f32; 4],
    options: [f32; 4],
    cell: [[f32; 4]; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EeqAtom {
    position: [f32; 4],
    p0: [f32; 4],
    p1: [f32; 4],
    p2: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EeqPair {
    topology: [u32; 4],
    values: [f32; 4],
}
struct Fixture {
    params: EeqParams,
    atoms: Vec<EeqAtom>,
    pairs: Vec<EeqPair>,
    images: Vec<[i32; 4]>,
    bar: Vec<f32>,
    model: Eeqbc2025Model,
    parameters: Eeqbc2025Parameters,
}
fn image_cube(rep: [i32; 3]) -> Vec<[i32; 4]> {
    let mut out = Vec::new();
    for i in -rep[0]..=rep[0] {
        for j in -rep[1]..=rep[1] {
            for k in -rep[2]..=rep[2] {
                out.push([i, j, k, 0]);
            }
        }
    }
    out
}
impl Fixture {
    fn cell(&self) -> Matrix3<f64> {
        Matrix3::from_columns(
            &self
                .params
                .cell
                .map(|c| Vector3::new(f64::from(c[0]), f64::from(c[1]), f64::from(c[2]))),
        )
    }
    fn positions(&self) -> Array2<f64> {
        Array2::from_shape_fn((self.atoms.len(), 3), |(i, c)| {
            f64::from(self.atoms[i].position[c])
        })
    }
    fn new() -> Self {
        let elements = vec![
            Element::Hydrogen,
            Element::Carbon,
            Element::Nitrogen,
            Element::Oxygen,
        ];
        let numbers = [1, 6, 7, 8];
        let structure = Structure::new(
            elements,
            vec![
                Point3::new(0.17, 0.2, 0.31),
                Point3::new(1.8, -0.4, 0.5),
                Point3::new(3.1, 1.2, -0.2),
                Point3::new(0.41, 2.9, 1.1),
            ],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(8.0, 1.3, 0.2, 0.0, 9.5, -0.7, 0.0, 0.0, 10.0)),
            PeriodicBoundary::Bulk,
        );
        let model = Eeqbc2025Model::from_structure(&structure).unwrap();
        let mut parameters = Eeqbc2025Parameters::gxtb_2025();
        // Bound this explicit fixture's CN stencil; the CPU oracle uses the same cutoff.
        parameters.global.coordination_cutoff = 9.0;
        let g = parameters.global;
        let atoms = numbers
            .iter()
            .enumerate()
            .map(|(i, &z)| {
                let p = parameters.element(z).unwrap();
                let r = structure.positions[i];
                EeqAtom {
                    position: [r.x as f32, r.y as f32, r.z as f32, 0.013 * (i as f32 - 1.0)],
                    p0: [
                        p.hardness as f32,
                        p.hardness_charge as f32,
                        p.radius as f32,
                        p.average_coordination_number as f32,
                    ],
                    p1: [
                        p.electronegativity as f32,
                        p.electronegativity_cn as f32,
                        p.electronegativity_charge as f32,
                        p.capacitance as f32,
                    ],
                    p2: [
                        p.covalent_radius as f32,
                        (mctc::data::pauling_en(z) / 3.98) as f32,
                        0.0,
                        0.0,
                    ],
                }
            })
            .collect::<Vec<_>>();
        let mut fixture = Self {
            params: EeqParams {
                counts: [4, 0, 0, 0],
                ranges: [0; 4],
                global_values: [
                    g.radius_cn_scale as f32,
                    g.bond_capacity_decay as f32,
                    g.coordination_cutoff as f32,
                    g.coordination_steepness as f32,
                ],
                options: [g.coordination_norm_exp as f32, 0.23, 0.0, 0.0],
                cell: [
                    [8.0, 0.0, 0.0, 0.0],
                    [1.3, 9.5, 0.0, 0.0],
                    [0.2, -0.7, 10.0, 0.0],
                ],
            },
            atoms,
            pairs: Vec::new(),
            images: Vec::new(),
            bar: vec![0.21, -0.37, 0.13, 0.41],
            model,
            parameters,
        };
        let cell = fixture.cell();
        let inverse = cell.try_inverse().unwrap();
        let repetitions = std::array::from_fn(|a| {
            (f64::from(fixture.params.global_values[2]) * inverse.row(a).norm()).ceil() as i32
        });
        fixture.images = image_cube(repetitions);
        fixture.params.counts[3] = fixture.images.len() as u32;
        fixture.params.ranges[0] = fixture.images.len() as u32;
        fixture.params.ranges[1] = 125;
        fixture.images.extend(image_cube([2; 3]));
        let candidates = image_cube([1; 3]);
        let first = fixture.images.len() as u32;
        fixture.images.extend_from_slice(&candidates);
        for i in 0..4 {
            for j in 0..4 {
                let displacement = Vector3::new(
                    f64::from(fixture.atoms[i].position[0])
                        - f64::from(fixture.atoms[j].position[0]),
                    f64::from(fixture.atoms[i].position[1])
                        - f64::from(fixture.atoms[j].position[1]),
                    f64::from(fixture.atoms[i].position[2])
                        - f64::from(fixture.atoms[j].position[2]),
                );
                let distances = candidates
                    .iter()
                    .map(|v| {
                        (displacement
                            - cell
                                * Vector3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2])))
                        .norm_squared()
                    })
                    .collect::<Vec<_>>();
                let minimum = distances
                    .iter()
                    .copied()
                    .filter(|&v| v >= 1.4901161193847656e-8)
                    .fold(f64::INFINITY, f64::min);
                let nearest = distances.iter().position(|&d| d == minimum).unwrap();
                let mut mask = 0u32;
                for (index, &d) in distances.iter().enumerate() {
                    if d >= 1.4901161193847656e-8 && (d - minimum).abs() <= 0.01 {
                        mask |= 1 << index;
                    }
                }
                let pi = fixture.parameters.element(numbers[i]).unwrap();
                let pj = fixture.parameters.element(numbers[j]).unwrap();
                let radius = mctc::data::vdw_pair_radius(numbers[i], numbers[j]).unwrap()
                    * 0.5
                    * (pi.vdw_radius_scale + pj.vdw_radius_scale);
                fixture.pairs.push(EeqPair {
                    topology: [first, mask.count_ones(), nearest as u32, mask & !(1 << nearest)],
                    values: [radius as f32, 0.0, 0.0, 0.0],
                });
            }
        }
        fixture.params.counts[1] = fixture.images.len() as u32;
        fixture
    }
    fn oracle(&self) -> crate::multicharge::eeqbc2025::Eeqbc2025ContractedChargeDerivatives {
        let positions = self.positions();
        let matrix = self.cell();
        let lattice = Array2::from_shape_fn((3, 3), |(r, c)| matrix[(r, c)]);
        let external = self
            .atoms
            .iter()
            .map(|a| f64::from(a.position[3]))
            .collect::<Vec<_>>();
        let bar = Array1::from_iter(self.bar.iter().copied().map(f64::from));
        self.model
            .solve_charges_periodic_with_contracted_derivatives(
                Eeqbc2025PeriodicSolveInput {
                    positions: positions.view(),
                    lattice: lattice.view(),
                    periodic: [true; 3],
                    external_potential: Some(&external),
                    total_charge: f64::from(self.params.options[1]),
                },
                &self.parameters,
                bar.view(),
                &mut self.model.new_cache(),
            )
            .unwrap()
    }
    fn scalar(&self, positions: &Array2<f64>, matrix: Matrix3<f64>) -> f64 {
        let lattice = Array2::from_shape_fn((3, 3), |(r, c)| matrix[(r, c)]);
        let external = self
            .atoms
            .iter()
            .map(|a| f64::from(a.position[3]))
            .collect::<Vec<_>>();
        let mut cache = self.model.new_cache();
        self.model
            .solve_charges_periodic(
                Eeqbc2025PeriodicSolveInput {
                    positions: positions.view(),
                    lattice: lattice.view(),
                    periodic: [true; 3],
                    external_potential: Some(&external),
                    total_charge: f64::from(self.params.options[1]),
                },
                &self.parameters,
                &mut cache,
            )
            .unwrap();
        cache
            .charges
            .iter()
            .zip(&self.bar)
            .map(|(x, &b)| x * f64::from(b))
            .sum()
    }
}
struct EeqGraph<'a> {
    context: &'a WebGpuContext,
    params: wgpu::Buffer,
    atoms: wgpu::Buffer,
    states: wgpu::Buffer,
    response: wgpu::Buffer,
    status: wgpu::Buffer,
    primal: Vec<Step>,
    reverse: Vec<Step>,
    lu: LuGraph,
    _keep: Vec<wgpu::Buffer>,
    n: usize,
}
impl<'a> EeqGraph<'a> {
    fn new(context: &'a WebGpuContext, f: &Fixture) -> Self {
        let n = f.atoms.len();
        let m = n + 1;
        assert_eq!(size_of::<EeqParams>(), 112);
        assert_eq!(size_of::<EeqAtom>(), 64);
        assert_eq!(size_of::<EeqPair>(), 32);
        let params = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("EEQBC mutable geometry"),
            size: 112,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        context.write_buffer(&params, 0, bytemuck::bytes_of(&f.params));
        let atoms = context
            .create_output::<EeqAtom>("EEQBC input positions and tables", n)
            .unwrap();
        context.write_buffer(&atoms, 0, bytemuck::cast_slice(&f.atoms));
        let pairs = context
            .create_storage("EEQBC topology and VdW tables", &f.pairs)
            .unwrap();
        let images = context
            .create_storage("EEQBC integer images", &f.images)
            .unwrap();
        let states = context
            .create_output::<EeqState>("EEQBC resident descriptors and solutions", m)
            .unwrap();
        let mut input = vec![EeqState::zeroed(); m];
        for i in 0..n {
            input[i].solve[1] = f.bar[i];
        }
        context.write_buffer(&states, 0, bytemuck::cast_slice(&input));
        let couplings = context
            .create_output::<[f32; 2]>("EEQBC resident coupling", n * n)
            .unwrap();
        let matrix = context
            .create_output::<f32>("EEQBC constrained matrix", m * m)
            .unwrap();
        let response = context
            .create_output::<[f32; 32]>("EEQBC reverse response", n)
            .unwrap();
        let status = context
            .create_output::<u32>("EEQBC shared error status", 1)
            .unwrap();
        let bindings = [
            (0, &params),
            (1, &atoms),
            (2, &pairs),
            (3, &images),
            (4, &states),
            (5, &couplings),
            (6, &matrix),
            (7, &response),
            (8, &status),
        ];
        let primal = [
            ("gxtb_eeqbc_descriptors_main", n),
            ("gxtb_eeqbc_couplings_main", n * n),
            ("gxtb_eeqbc_system_main", m),
        ]
        .map(|(entry, count)| {
            shader_step(
                context,
                entry,
                &bindings,
                [2, count.div_ceil(128) as u32, 1],
            )
        })
        .into();
        let reverse = [
            "gxtb_response_eeqbc_reverse_main",
            "gxtb_response_eeqbc_cn_reverse_main",
        ]
        .map(|entry| shader_step(context, entry, &bindings, [2, n.div_ceil(128) as u32, 1]))
        .into();
        let lu = LuGraph::new(context, m, &matrix, &states, &status);
        Self {
            context,
            params,
            atoms,
            states,
            response,
            status,
            primal,
            reverse,
            lu,
            _keep: vec![pairs, images, couplings, matrix],
            n,
        }
    }
    fn run(&self) -> (Vec<[f32; 32]>, Vec<EeqState>, u32) {
        let mut encoder = self
            .context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.clear_buffer(&self.status, 0, None);
        for s in &self.primal {
            s.encode(self.context, &mut encoder);
        }
        self.lu.encode(self.context, &mut encoder);
        for s in &self.reverse {
            s.encode(self.context, &mut encoder);
        }
        self.context
            .begin_readback_many(
                encoder,
                &[
                    (&self.response, self.n * 128),
                    (&self.states, (self.n + 1) * 64),
                    (&self.status, 4),
                ],
                "EEQBC terminal test observables",
            )
            .unwrap()
            .wait_decode(|s| {
                Ok((
                    pod_slice_from_bytes::<[f32; 32]>(s[0], self.n, "EEQBC response")?.to_vec(),
                    pod_slice_from_bytes::<EeqState>(s[1], self.n + 1, "EEQBC state")?.to_vec(),
                    pod_slice_from_bytes::<u32>(s[2], 1, "EEQBC status")?[0],
                ))
            })
            .unwrap()
    }
}
fn check_cpu(f: &Fixture, actual: &[[f32; 32]], states: &[EeqState]) {
    let reference = f.oracle();
    let mut dg = 0.0_f64;
    let mut ds = 0.0_f64;
    let mut dq = 0.0_f64;
    for i in 0..f.atoms.len() {
        dq = dq.max((f64::from(states[i].solve[2]) - reference.charges[i]).abs());
        for c in 0..3 {
            dg = dg.max((f64::from(actual[i][c]) - reference.gradient[[i, c]]).abs());
        }
    }
    for r in 0..3 {
        for c in 0..3 {
            let sigma = actual
                .iter()
                .map(|x| f64::from(x[12 + 4 * r + c]))
                .sum::<f64>();
            ds = ds.max((sigma - reference.sigma[[r, c]]).abs());
        }
    }
    eprintln!("DIRECT_WGSL eeqbc_cpu charges={dq:e} gradient={dg:e} sigma={ds:e}");
    assert!(reference.gradient.iter().any(|v| v.abs() > 1e-4));
    assert!(dq < 3e-6 && dg < 4e-6 && ds < 7e-6);
    let charge = states
        .iter()
        .take(f.atoms.len())
        .map(|s| f64::from(s.solve[2]))
        .sum::<f64>();
    assert!((charge - f64::from(f.params.options[1])).abs() < 1e-6);
}
#[test]
fn direct_wgsl_eeqbc_complete_device_chain_matches_cpu_and_energy_fd() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let f = Fixture::new();
    let graph = EeqGraph::new(&context, &f);
    let (actual, states, status) = graph.run();
    assert_eq!(status, 0);
    let positions = f.positions();
    let cm = f.cell();
    let lattice = Array2::from_shape_fn((3, 3), |(r, c)| cm[(r, c)]);
    let ext = f
        .atoms
        .iter()
        .map(|a| f64::from(a.position[3]))
        .collect::<Vec<_>>();
    let mut cache = f.model.new_cache();
    f.model
        .solve_charges_periodic(
            Eeqbc2025PeriodicSolveInput {
                positions: positions.view(),
                lattice: lattice.view(),
                periodic: [true; 3],
                external_potential: Some(&ext),
                total_charge: f64::from(f.params.options[1]),
            },
            &f.parameters,
            &mut cache,
        )
        .unwrap();
    eprintln!(
        "EEQ_CPU cn={:?} qloc={:?} potential={:?} rhs={:?} matrix={:?}",
        cache.coordination_numbers, cache.local_charges, cache.potential, cache.xvec, cache.amat
    );
    eprintln!(
        "EEQ_GPU states={states:?} matrix={:?}",
        context
            .readback::<f32>(&graph._keep[3], 25, "EEQ debug matrix")
            .unwrap()
    );
    check_cpu(&f, &actual, &states);
    let positions = f.positions();
    let cell = f.cell();
    let h = 2e-5;
    let mut maximum = 0.0_f64;
    for i in 0..f.atoms.len() {
        for c in 0..3 {
            let mut plus = positions.clone();
            let mut minus = positions.clone();
            plus[[i, c]] += h;
            minus[[i, c]] -= h;
            let fd = (f.scalar(&plus, cell) - f.scalar(&minus, cell)) / (2.0 * h);
            maximum = maximum.max((f64::from(actual[i][c]) - fd).abs());
        }
    }
    for r in 0..3 {
        for c in 0..3 {
            let mut plus = positions.clone();
            let mut minus = positions.clone();
            for i in 0..f.atoms.len() {
                plus[[i, r]] += h * positions[[i, c]];
                minus[[i, r]] -= h * positions[[i, c]];
            }
            let mut cp = cell;
            let mut cm = cell;
            for col in 0..3 {
                cp[(r, col)] += h * cell[(c, col)];
                cm[(r, col)] -= h * cell[(c, col)];
            }
            let fd = (f.scalar(&plus, cp) - f.scalar(&minus, cm)) / (2.0 * h);
            let sigma = actual
                .iter()
                .map(|x| f64::from(x[12 + 4 * r + c]))
                .sum::<f64>();
            maximum = maximum.max((sigma - fd).abs());
        }
    }
    assert!(maximum < 7e-6);
    eprintln!("DIRECT_WGSL eeqbc_all_coordinate_strain_fd max_abs_error={maximum:e}");
    let before = context.telemetry.snapshot();
    assert_eq!(graph.run(), (actual, states, 0));
    let io = context.telemetry.snapshot().delta_since(before);
    assert_eq!(io.buffer_allocations, 0);
    assert_eq!(io.upload_bytes, 0);
    assert_eq!(io.pipeline_compilations, 0);
    assert_eq!(io.readback_bytes, (4 * 128 + 5 * 64 + 4) as u64);
}
#[test]
fn direct_wgsl_eeqbc_coordinate_cell_refresh_invalid_input_and_recovery() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let mut f = Fixture::new();
    let graph = EeqGraph::new(&context, &f);
    let first = graph.run();
    assert_eq!(first.2, 0);
    let saved = f.atoms[0];
    f.atoms[0].p0[2] = f32::NAN;
    context.write_buffer(&graph.atoms, 0, bytemuck::cast_slice(&f.atoms));
    let failed = graph.run();
    assert_ne!(failed.2, 0);
    assert!(failed.0.iter().flatten().all(|&v| v == 0.0));
    f.atoms[0] = saved;
    context.write_buffer(&graph.atoms, 0, bytemuck::cast_slice(&f.atoms));
    assert_eq!(graph.run(), first);
    f.atoms[1].position[2] += 0.17;
    f.params.cell[1][0] += 0.03;
    context.write_buffer(&graph.atoms, 0, bytemuck::cast_slice(&f.atoms));
    context.write_buffer(&graph.params, 0, bytemuck::bytes_of(&f.params));
    let (actual, states, status) = graph.run();
    assert_eq!(status, 0);
    check_cpu(&f, &actual, &states);
}
