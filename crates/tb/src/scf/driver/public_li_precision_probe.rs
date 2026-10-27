// Opt-in full-functional diagnostic; never modifies the accepted GPU state.
fn frozen_probe_atomli_lithium_structure(strain: f64) -> Structure {
    let poscar = "public Li\n1.0\n3.4732716825826597 1.4622257623012275e-07 2.7671620462001e-07\n-1.4622259872948738e-07 3.4732716825826584 2.824063244469298e-07\n-2.767161927308783e-07 -2.824063360965103e-07 3.4732716825826504\nLi\n2\nCartesian\n0 0 0\n1.736635629821934 1.736635773199449 1.7366361208525896\n";
    let mut structure = mctc::io::read_poscar(
        std::io::Cursor::new(poscar), CoordinateUnit::Bohr,
    ).unwrap();
    // Match Atomli atoms_api::to_bohr and flat_to_cell_bohr exactly.
    let scale = 1.0 / 0.529_177_210_92_f64;
    for position in &mut structure.positions { position.coords *= scale; }
    structure.lattice = Some(mctc::io::Lattice::new(
        structure.lattice.as_ref().unwrap().vectors * scale,
    ));
    let convert = |v: f64| {
        let core = if strain == 0.0 { v } else {
            ((v * 0.529_177_210_92) * (1.0 + strain)) * scale
        };
        // The separately loaded plugin resolves foreign atomli._core.Atoms
        // through getters, then atoms_new converts to Bohr again.
        (core * 0.529_177_210_92) * scale
    };
    for position in &mut structure.positions {
        for value in position.coords.iter_mut() { *value = convert(*value); }
    }
    structure.lattice = Some(mctc::io::Lattice::new(
        structure.lattice.as_ref().unwrap().vectors.map(convert),
    ));
    structure
}

#[test]
#[ignore = "explicit captured GPU density full-f64 energy decomposition"]
fn public_li_gpu_frozen_density_precision_decomposition() {
    use serde_json::json;
    for strain in [0.0, -1e-4, 1e-4, -5e-5, 5e-5, -1.25e-5, 1.25e-5, -6.25e-6, 6.25e-6] {
        let structure = frozen_probe_atomli_lithium_structure(strain);
        let mut gpu = crate::xtb::Gxtb::default()
            .with_execution(crate::xtb::gxtb::scf::ExecutionPolicy::resident_webgpu_required())
            .with_response_level(crate::xtb::gxtb::ResponseLevel::NuclearDerivatives)
            .prepare(structure.clone()).unwrap();
        let gpu_result = gpu.gradient(&crate::xtb::ScfOptions::default()).unwrap();
        let gpu_state = gpu.state().unwrap().unwrap();
        let gpu_overlap = gpu.overlap().unwrap();
        let mut cpu = crate::xtb::Gxtb::default().prepare(structure).unwrap();
        let tight = crate::xtb::ScfOptions {
            energy_threshold: 1e-10, density_threshold: 1e-8,
            ..crate::xtb::ScfOptions::default()
        };
        let cpu_result = cpu.energy(&tight).unwrap();
        assert!(gpu_result.energy.convergence.converged && cpu_result.convergence.converged);
        let cpu_state = cpu.state().unwrap().unwrap();
        let cpu_overlap = cpu.overlap().unwrap();
        let s = cpu.structure();
        let (basis, h0, mut prepared) = prepare_gxtb_trace_state(s);
        let (_, frozen_gpu) = lic12_probe_spin_energy(
            s, &basis, &h0, &mut prepared, &gpu_state.density);
        let (_, frozen_cpu) = lic12_probe_spin_energy(
            s, &basis, &h0, &mut prepared, &cpu_state.density);
        let n = basis.nao();
        let metric = |overlap: &Array2<f64>| {
            let e = gpu_state.coeff[0].t().dot(&overlap.dot(&gpu_state.coeff[0]))
                - Array2::<f64>::eye(n);
            e.iter().map(|v|v.abs()).fold(0.0_f64, f64::max)
        };
        let trace = |overlap: &Array2<f64>| {
            (0..n).map(|i|(0..n).map(|j|gpu_state.density[0][[i,j]]*overlap[[j,i]])
                .sum::<f64>()).sum::<f64>()
        };
        println!("FROZEN_LI {}", json!({
            "strain":strain, "gpu_electronic":gpu_result.energy.electronic,
            "cpu_electronic":cpu_result.electronic, "frozen_gpu":frozen_gpu,
            "frozen_cpu":frozen_cpu, "calibration_error":frozen_cpu-cpu_result.electronic,
            "operator_error":gpu_result.energy.electronic-frozen_gpu,
            "represented_state_error":frozen_gpu-frozen_cpu,
            "trace_p_s_cpu":trace(cpu_overlap), "trace_p_s_gpu":trace(gpu_overlap),
            "metric_cpu":metric(cpu_overlap), "metric_gpu":metric(gpu_overlap),
            "density":gpu_state.density[0].iter().copied().collect::<Vec<_>>(),
            "coeff":gpu_state.coeff[0].iter().copied().collect::<Vec<_>>(),
            "s_cpu":cpu_overlap.iter().copied().collect::<Vec<_>>(),
            "s_gpu":gpu_overlap.iter().copied().collect::<Vec<_>>(),
            "occupations":gpu_state.focc.iter().map(|v|v.to_vec()).collect::<Vec<_>>()
        }));
        assert!((frozen_cpu-cpu_result.electronic).abs() < 1e-10,
            "full-functional oracle must reproduce CPU converged energy before attribution");
    }
}
