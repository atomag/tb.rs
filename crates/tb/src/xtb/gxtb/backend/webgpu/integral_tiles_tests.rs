use super::*;

#[test]
fn sparse_gpu_integrals_match_dense_producer_fock_mulliken_and_decode() {
    use crate::basis::BasisSet;
    use mctc::io::Element;
    use nalgebra::Point3;
    let n = std::env::var("TB_MEMORY_N").map_or(273usize, |v| v.parse().expect("TB_MEMORY_N")); // Default covers a partial tile.
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let positions: Vec<_> = (0..n)
        .map(|i| [i as f32 * 2.5, (i % 3) as f32 * 0.2, 0.1, 0.0])
        .collect();
    let starts: Vec<_> = (0..n).collect();
    let tiles = IntegralTiles::from_shells(n, &starts, &vec![1; n], &vec![0.7; n], 25.0, |r, c| {
        (0..3)
            .map(|k| (f64::from(positions[r][k]) - f64::from(positions[c][k])).powi(2))
            .sum()
    })
    .unwrap()
    .unwrap();
    let shells: Vec<_> = (0..n).map(|i| [i as u32, 1, 0, i as u32]).collect();
    let params = context.create_uniform(
        "tile parity parameters",
        &[n as u32, (n * n) as u32, 25.0_f32.to_bits(), n as u32],
    );
    let shells = context
        .create_storage("tile parity shells", &shells)
        .unwrap();
    let primitives = context
        .create_storage("tile parity primitives", &vec![[0.7_f32, 1.0, 0.0, 0.0]; n])
        .unwrap();
    let starts = context
        .create_storage("tile parity starts", &(0..n as u32).collect::<Vec<_>>())
        .unwrap();
    let positions_buffer = context
        .create_storage("tile parity positions", &positions)
        .unwrap();
    let mut residents = Vec::new();
    for layout in [None, Some(Arc::new(tiles.clone()))] {
        let count = layout.as_ref().map_or(n * n, |t| t.record_count);
        let integrals = context
            .create_output::<[f32; 10]>("tile parity integrals", count)
            .unwrap();
        let overlap = context
            .create_output::<f32>("tile parity overlap", n * n)
            .unwrap();
        let hamiltonian = context
            .create_mutable_readback_storage("tile parity H0", &vec![0.125_f32; n * n])
            .unwrap();
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.clear_buffer(&overlap, 0, None);
        if let Some(t) = layout.as_ref() {
            context.write_buffer(&integrals, 0, bytemuck::cast_slice(&t.prefix()));
            encoder.clear_buffer(&integrals, (t.header_records * 40) as u64, None);
        }
        context.encode_dispatch(
            &mut encoder,
            find_kernel("gxtb_overlap_dipole_dense_shell_pair_main").unwrap(),
            &[
                (0, &params),
                (1, &shells),
                (2, &primitives),
                (3, &starts),
                (4, &positions_buffer),
                (5, &overlap),
                (7, &integrals),
            ],
            linear_workgroups_2d((n * n) as u32),
        );
        context.submit(encoder.finish());
        residents.push(GxtbOneElectronResident {
            nao: n,
            hamiltonian,
            overlap,
            integrals,
            integral_tiles: layout,
        });
    }
    let dense = context
        .readback::<[f32; 10]>(&residents[0].integrals, n * n, "dense oracle")
        .unwrap();
    let sparse = context
        .readback::<[f32; 10]>(&residents[1].integrals, tiles.record_count, "tile oracle")
        .unwrap();
    for r in 0..n {
        for c in 0..n {
            for k in 0..10 {
                assert_eq!(
                    dense[r * n + c][k],
                    tiles.component(&sparse, r, c, k),
                    "row={r} col={c} component={k}"
                );
            }
        }
    }
    assert!(dense.iter().any(|v| v[1] != 0.0));
    assert!(dense.iter().any(|v| v[4] != 0.0));
    let structure = Structure::new(
        vec![Element::Hydrogen; n],
        positions
            .iter()
            .map(|p| Point3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2])))
            .collect(),
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let (_, dense_host) = context
        .materialize_gxtb_one_electron(&basis, &residents[0])
        .unwrap();
    let (_, sparse_host) = context
        .materialize_gxtb_one_electron(&basis, &residents[1])
        .unwrap();
    assert_eq!(dense_host.overlap, sparse_host.overlap);
    assert_eq!(dense_host.multipole_values, sparse_host.multipole_values);
    assert_eq!(
        dense_host.multipole_blocks.len(),
        sparse_host.multipole_blocks.len()
    );
    for (a, b) in dense_host
        .multipole_blocks
        .iter()
        .zip(&sparse_host.multipole_blocks)
    {
        assert_eq!(
            (
                a.span.row_start,
                a.span.col_start,
                a.span.nrows,
                a.span.ncols,
                a.value_start,
                a.reverse_block
            ),
            (
                b.span.row_start,
                b.span.col_start,
                b.span.nrows,
                b.span.ncols,
                b.value_start,
                b.reverse_block
            )
        );
    }

    let owners: Vec<_> = (0..n).map(|i| [i as u32, i as u32, 0, 0]).collect();
    let owners = context.create_storage("tile Fock owners", &owners).unwrap();
    let shell = context
        .create_storage("tile shell potential", &vec![[0.2_f32, 0.1, 0.0, 0.0]; n])
        .unwrap();
    let atom = context
        .create_storage(
            "tile atom potential",
            &vec![[[0.01_f32, 0.02, 0.03, 0.04]; 6]; n],
        )
        .unwrap();
    let fparams = context.create_uniform("tile Fock params", &[n as u32, 2, 0, 0]);
    let mut focks = Vec::new();
    for resident in &residents {
        let alpha = context.create_output::<f32>("tile alpha", n * n).unwrap();
        let beta = context.create_output::<f32>("tile beta", n * n).unwrap();
        context.dispatch(
            find_kernel("gxtb_scf_fock_main").unwrap(),
            &[
                (0, &fparams),
                (1, &resident.hamiltonian),
                (2, &resident.integrals),
                (3, &owners),
                (4, &shell),
                (5, &atom),
                (6, &alpha),
                (7, &beta),
            ],
            [div_ceil(n as u32, 8), div_ceil(n as u32, 8), 1],
        );
        focks.push((
            context
                .readback::<f32>(&alpha, n * n, "alpha oracle")
                .unwrap(),
            context
                .readback::<f32>(&beta, n * n, "beta oracle")
                .unwrap(),
        ));
    }
    assert_eq!(focks[0], focks[1]);
    let density: Vec<_> = (0..n * n)
        .map(|i| (1 + (i / n).min(i % n) % 7) as f32 * 0.0078125)
        .collect();
    let density = context.create_storage("tile density", &density).unwrap();
    let owners: Vec<_> = (0..n).map(|i| [i as u32, i as u32]).collect();
    let owners = context
        .create_storage("tile Mulliken owners", &owners)
        .unwrap();
    let reference = context
        .create_storage("tile reference", &vec![1.0_f32; n])
        .unwrap();
    let mparams = context.create_uniform(
        "tile Mulliken params",
        &[n as u32, n as u32, n as u32, 2, 0, 0, 0, 0],
    );
    let mut populations = Vec::new();
    for resident in &residents {
        let shell_out = context
            .create_output::<[f32; 4]>("tile shell population", n)
            .unwrap();
        let atom_out = context
            .create_output::<[[f32; 4]; 7]>("tile atom population", n)
            .unwrap();
        context.dispatch(
            find_kernel("gxtb_resident_mulliken_main").unwrap(),
            &[
                (0, &mparams),
                (1, &density),
                (2, &density),
                (3, &resident.integrals),
                (4, &owners),
                (5, &reference),
                (6, &reference),
                (7, &shell_out),
                (8, &atom_out),
            ],
            [n as u32, 1, 1],
        );
        populations.push((
            context
                .readback::<[f32; 4]>(&shell_out, n, "shell oracle")
                .unwrap(),
            context
                .readback::<[[f32; 4]; 7]>(&atom_out, n, "atom oracle")
                .unwrap(),
        ));
    }
    assert_eq!(populations[0], populations[1]);
    let expected = 40 * tiles.record_count;
    assert_eq!(residents[1].integrals.size(), expected as u64);
    println!(
        "MEMORY345 {}",
        serde_json::json!({"phase":3,"n":n,"dense_bytes":40*n*n,
        "actual_bytes":residents[1].integrals.size(),"header_bytes":40*tiles.header_records,
        "active_tiles":tiles.offsets.iter().filter(|&&x|x!=0).count(),"numerical_parity":true})
    );
}

#[test]
#[ignore = "opt-in real-geometry GPU memory measurement"]
fn memory345_real_gpu_integral_layout() {
    use crate::xtb::gxtb::{Model, ResponseLevel};
    use mctc::io::{read_structure, CoordinateUnit};
    let path = std::env::var("TB_MEMORY_INPUT").expect("TB_MEMORY_INPUT");
    let structure =
        read_structure(std::path::Path::new(&path), None, CoordinateUnit::Angstrom).unwrap();
    let model = Model::from_gxtb_tables(&structure).unwrap();
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let before = context.telemetry.snapshot();
    let prepared = model
        .prepare_resident_pre_scf_components(&structure, ResponseLevel::Energy, &context)
        .unwrap();
    let resident = prepared.device_one_electron.as_ref().unwrap();
    let n = resident.nao;
    let actual = resident.integrals.size();
    let (header, tiles) = resident.integral_tiles.as_ref().map_or((0, 0), |t| {
        (
            40 * t.header_records,
            t.offsets.iter().filter(|&&x| x != 0).count(),
        )
    });
    let telemetry = context.telemetry.snapshot().delta_since(before);
    assert_eq!(actual, 40 * resident.integral_record_count() as u64);
    println!(
        "MEMORY345 {}",
        serde_json::json!({"phase":3,"input":path,"n":n,"nat":structure.natoms,
        "dense_bytes":40*n*n,"actual_bytes":actual,"sparse":resident.integral_tiles.is_some(),
        "header_bytes":header,"active_tiles":tiles,"initialization_bytes":telemetry.initialization_bytes})
    );
}
