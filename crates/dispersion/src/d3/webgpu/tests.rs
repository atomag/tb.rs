use super::*;

#[test]
fn wgsl_graph_validates_without_optional_capabilities() {
    let module =
        naga::front::wgsl::parse_str(WGSL).unwrap_or_else(|e| panic!("{}", e.emit_to_string(WGSL)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
    assert_eq!(module.entry_points.len(), 5);
    assert_eq!(std::mem::size_of::<Config>(), 80);
    assert_eq!(std::mem::size_of::<Atom>(), 64);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn molecular_and_periodic_bj_match_cpu() {
    use crate::d3::D3Dispersion;
    use mctc::io::{Element, Lattice};
    use nalgebra::{Matrix3, Point3};

    let context = pollster::block_on(GpuD3Context::request()).unwrap();
    let molecule = Structure::new(
        vec![Element::Carbon, Element::Oxygen, Element::Nitrogen],
        vec![
            Point3::origin(),
            Point3::new(3.2, 0.1, 0.0),
            Point3::new(-1.1, 3.0, 0.4),
        ],
    )
    .unwrap();
    let cell = molecule.clone().with_lattice(
        Lattice::new(Matrix3::identity() * 9.0),
        PeriodicBoundary::Bulk,
    );
    let cutoff = D3Cutoff::new(10.0, 12.0, 8.0);
    let chain = molecule.clone().with_lattice(
        Lattice::new(Matrix3::new(7., 0., 0., 0.5, 0., 0., 0., 0., 0.)),
        PeriodicBoundary::Chain,
    );
    let slab = molecule.clone().with_lattice(
        Lattice::new(Matrix3::new(7., 1., 0., 0.5, 8., 0., 0., 0.4, 0.)),
        PeriodicBoundary::Slab,
    );
    // Owner 64 starts a second ATM batch and contributes nonzero image terms.
    let wire = Structure::new(
        vec![Element::Carbon; 65],
        (0..65)
            .map(|i| Point3::new(0., 3.75 * f64::from(i), 0.))
            .collect(),
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::new(7., 0., 0., 0., 0., 0., 0., 0., 0.)),
        PeriodicBoundary::Chain,
    );
    for structure in [&molecule, &cell, &chain, &slab, &wire] {
        let reference = D3Dispersion::pbe_bj(structure)
            .unwrap()
            .with_cutoff(cutoff)
            .unwrap();
        let (energy, gradient, sigma) = reference.energy_gradient_sigma(structure).unwrap();
        let result = if structure.periodic == PeriodicBoundary::None {
            let gpu = GpuD3::new(context.clone(), structure, D3Parameters::PBE_BJ, cutoff).unwrap();
            gpu.submit();
            gpu.readback().unwrap()
        } else {
            let gpu = pollster::block_on(GpuPeriodicD3::new(
                context.clone(),
                structure,
                D3Parameters::PBE_BJ,
                cutoff,
            ))
            .unwrap();
            assert_eq!(
                gpu.allocated_bytes(),
                GpuPeriodicD3::resident_bytes(
                    &context,
                    structure,
                    D3DampingParameters::Bj(D3Parameters::PBE_BJ),
                    cutoff,
                )
                .unwrap()
            );
            // A device producer supplies zero open columns without basis completion.
            let lattice = structure.lattice.as_ref().unwrap().vectors;
            let columns: [[f32; 4]; 3] = std::array::from_fn(|i| {
                [
                    lattice[(0, i)] as f32,
                    lattice[(1, i)] as f32,
                    lattice[(2, i)] as f32,
                    0.,
                ]
            });
            context
                .queue()
                .write_buffer(gpu.cell_buffer(), 0, bytemuck::bytes_of(&columns));
            gpu.submit();
            let result = gpu.readback().unwrap();
            if structure.periodic == PeriodicBoundary::Chain && structure.natoms == 3 {
                // Shrinking the device cell to three bohr gives four self images
                // per atom and five images per directed distinct pair.
                let axis = [3.0f32, 0., 0., 0.];
                context
                    .queue()
                    .write_buffer(gpu.cell_buffer(), 0, bytemuck::bytes_of(&axis));
                gpu.submit();
                let bytes = read_buffer(&context, gpu.result_buffer()).unwrap();
                let header: &[f32] = bytemuck::cast_slice(&bytes);
                assert!(header[3] < 0.0);
                assert_eq!([header[7], header[11], header[15]], [42., 0., 0.]);
            }
            result
        };
        assert_ne!(result.three_body_energy, 0.0);
        let check = |property: &str, i: usize, j: usize, actual: f32, expected: f64| {
            assert!(
                (f64::from(actual) - expected).abs() < 1e-7,
                "{:?} N={} {property}[{i},{j}] GPU={actual} CPU={expected}, max CN error={:e}, ATM energy error={:e}",
                structure.periodic,
                structure.natoms,
                reference
                    .coordination_numbers(structure)
                    .unwrap()
                    .iter()
                    .zip(&result.coordination_numbers)
                    .map(|(&cpu, &gpu)| (cpu - f64::from(gpu)).abs())
                    .fold(0.0, f64::max),
                f64::from(result.three_body_energy)
                    - reference.pairwise_energies(structure).unwrap().1.sum()
            );
        };
        check("energy", 0, 0, result.energy, energy);
        for ((i, j), &value) in gradient.indexed_iter() {
            check("gradient", i, j, result.gradient[i][j], value);
        }
        for ((i, j), &value) in sigma.indexed_iter() {
            check("sigma", i, j, result.sigma[i][j], value);
        }
    }
}
