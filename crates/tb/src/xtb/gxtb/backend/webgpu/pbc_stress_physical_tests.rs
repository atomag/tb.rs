//! Public stress must differentiate the implemented periodic scalar energy.
use super::*;

#[test]
fn resident_scalar_diagnostics_track_generation_and_invalidation() {
    let structure = atomli_lithium_structure(0.0);
    let options = ScfOptions::default();
    let mut gpu = resident_method().prepare(structure.clone()).unwrap();
    assert!(gpu.resident_scf_diagnostics().unwrap().is_none());
    assert!(gpu.energy(&options).unwrap().convergence.converged);
    let before = gpu.gpu_telemetry();
    let first = gpu.resident_scf_diagnostics().unwrap().unwrap();
    if let (Some(before), Some(after)) = (before, gpu.gpu_telemetry()) {
        let io = after.delta_since(before);
        assert_eq!(io.readback_bytes, 112);
        assert_eq!(io.dispatches, 0);
    }
    assert_eq!(first.solve_generation, 1);
    assert!(first.terminal.as_ref().unwrap().canonical_residual.is_none());
    let mut independent = resident_method().prepare(structure.clone()).unwrap();
    independent.energy(&options).unwrap();
    assert_eq!(gpu.resident_scf_diagnostics().unwrap().unwrap(), first);
    gpu.state().unwrap().unwrap();
    let canonical = gpu.resident_scf_diagnostics().unwrap().unwrap();
    assert_eq!(canonical.solve_generation, first.solve_generation);
    assert!(canonical.terminal.unwrap().canonical_residual.unwrap().passed);
    gpu.state_mut().unwrap();
    assert!(gpu.resident_scf_diagnostics().unwrap().is_none());
    gpu.reset_state();
    assert!(gpu.resident_scf_diagnostics().unwrap().is_none());
    gpu.energy(&options).unwrap();
    assert_eq!(gpu.resident_scf_diagnostics().unwrap().unwrap().solve_generation, 2);
    gpu.replace_structure(structure, StateReuse::Preserve).unwrap();
    assert!(gpu.resident_scf_diagnostics().unwrap().is_none());
    gpu.energy(&options).unwrap();
    let invalid = ScfOptions { max_iterations:0, ..options };
    assert!(gpu.energy(&invalid).is_err());
    assert!(gpu.resident_scf_diagnostics().unwrap().is_none());
}

#[test]
#[ignore = "explicit read-only GPU returned-state contract diagnostic"]
fn resident_returned_state_contract_probe() {
    let case = std::env::var("CTB_TEST_CONTRACT_CASE").unwrap();
    let structure = if case.starts_with("finite") {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench_data/caffeine.xyz");
        mctc::io::read_structure(&path, None, CoordinateUnit::Angstrom).unwrap()
    } else {
        atomli_lithium_structure(0.0)
    };
    let options = if case.ends_with("tight") {
        ScfOptions {energy_threshold:1e-10,density_threshold:1e-8,..ScfOptions::default()}
    } else { ScfOptions::default() };
    let mut gpu = resident_method().prepare(structure).unwrap();
    let result = gpu.energy(&options);
    eprintln!("RETURNED_CONTRACT_RESULT case={case} result={result:?}");
    assert!(result.is_ok(), "probe must complete; convergence is reported separately");
    let metadata = gpu.resident_scf_diagnostics().unwrap().unwrap();
    eprintln!("RETURNED_METADATA {}", serde_json::to_string(&metadata).unwrap());
    assert_eq!(metadata.converged, result.unwrap().convergence.converged);
    if case.starts_with("finite") { assert!(metadata.terminal.is_none()); }
}

#[test]
fn periodic_resident_smooth_d4_cutoff_survives_geometry_replacement() {
    use crate::disp::d4::RealspaceCutoff;
    let poscar = "bcc Li\n1.0\n3.47327168258 0 0\n0 3.47327168258 0\n0 0 3.47327168258\nLi\n2\nDirect\n0 0 0\n0.5 0.5 0.5\n";
    let original = mctc::io::read_poscar(std::io::Cursor::new(poscar), CoordinateUnit::Angstrom).unwrap();
    let policy = |method: Gxtb| method.with_dispersion_cutoff(
        RealspaceCutoff { cn: 30.0, disp2: 8.0, disp3: 8.0 }, [3.0, 3.0]
    ).unwrap();
    let options = ScfOptions { energy_threshold: 1e-10, density_threshold: 1e-8, ..ScfOptions::default() };
    let mut gpu = policy(resident_method().with_response_level(ResponseLevel::NuclearDerivatives))
        .prepare(original.clone()).unwrap();
    let mut maximum_sigma = 0.0_f64;
    for scale in [1.0, 1.003] {
        let mut structure = original.clone();
        for position in &mut structure.positions { position.coords *= scale; }
        structure.lattice = Some(mctc::io::Lattice::new(
            structure.lattice.as_ref().unwrap().vectors * scale,
        ));
        if scale != 1.0 {
            gpu.replace_structure(structure.clone(), StateReuse::Preserve).unwrap();
            assert_eq!(gpu.gpu_response_storage_bytes(), None);
        }
        let actual = gpu.gradient(&options).unwrap();
        let mut cpu = policy(Gxtb::default()).prepare(structure.clone()).unwrap();
        let expected = cpu.gradient(&options).unwrap();
        assert!(actual.energy.convergence.converged && expected.energy.convergence.converged);
        let ds = actual.deformation_derivative.as_ref().unwrap().iter()
            .zip(expected.deformation_derivative.as_ref().unwrap())
            .map(|(a,b)| (a-b).abs()).fold(0.0_f64, f64::max);
        let dg = actual.gradient.iter().zip(&expected.gradient)
            .map(|(a,b)| (a-b).abs()).fold(0.0_f64, f64::max);
        maximum_sigma = maximum_sigma.max(ds);
        eprintln!("PBC_D4_POLICY_PARITY scale={scale} cpu_energy={:e} gpu_energy={:e} gradient_error={dg:e} sigma_error={ds:e}", expected.energy.total, actual.energy.total);
        assert!((actual.energy.total-expected.energy.total).abs() < 2e-5);
        assert!(dg < 3e-5 && ds < 1e-4);
        let mut hard = Gxtb::default().with_dispersion_cutoff(
            RealspaceCutoff { cn: 30.0, disp2: 8.0, disp3: 8.0 }, [0.0, 0.0]
        ).unwrap().prepare(structure.clone()).unwrap();
        let hard_energy = hard.energy(&options).unwrap();
        let policy_effect = (hard_energy.total-expected.energy.total).abs();
        assert!(policy_effect > 1e-5, "nonvacuous explicit cutoff policy");
        let energy = |strain: f64| {
            let mut changed = structure.clone();
            for position in &mut changed.positions { position.coords *= 1.0+strain; }
            changed.lattice = Some(mctc::io::Lattice::new(
                changed.lattice.as_ref().unwrap().vectors * (1.0 + strain),
            ));
            let result = policy(Gxtb::default()).prepare(changed).unwrap().energy(&options).unwrap();
            assert!(result.convergence.converged);
            result.total
        };
        let h = 1e-4;
        let fd = (energy(h)-energy(-h))/(2.0*h);
        let sigma = actual.deformation_derivative.as_ref().unwrap();
        let trace = sigma[[0,0]]+sigma[[1,1]]+sigma[[2,2]];
        assert!((trace-fd).abs() < 3e-4);
        eprintln!("PBC_D4_CUTOFF scale={scale} policy_effect={policy_effect:e} sigma_error={ds:e} fd_error={:e}", (trace-fd).abs());
    }
    eprintln!("PBC_D4_CUTOFF maximum_sigma_error={maximum_sigma:e}");
}

#[test]
fn periodic_resident_lithium_physical_stress_matches_cpu_and_energy_fd() {
    use mctc::io::read_poscar;
    let poscar = "bcc Li\n1.0\n3.47327168258 0 0\n0 3.47327168258 0\n0 0 3.47327168258\nLi\n2\nDirect\n0 0 0\n0.5 0.5 0.5\n";
    let structure = read_poscar(std::io::Cursor::new(poscar), CoordinateUnit::Angstrom).unwrap();
    check_physical_stress("Li", structure, true);
}

#[test]
fn periodic_resident_lic12_closed_shell_stress_matches_cpu_and_energy_fd() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives/lic12.poscar");
    let primitive = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
    // One LiC12 primitive has an odd electron count, which the restricted
    // resident GPU backend explicitly rejects. Two copies preserve the
    // stoichiometry while providing an even-electron acceptance fixture.
    let mut cell = primitive.lattice.as_ref().unwrap().vectors;
    let shift = cell.column(0).into_owned();
    let mut positions = primitive.positions.clone();
    positions.extend(primitive.positions.iter().map(|position| position + shift));
    let mut elements = primitive.elements.clone();
    elements.extend_from_slice(&primitive.elements);
    cell.column_mut(0).scale_mut(2.0);
    let structure = Structure::new(elements, positions).unwrap()
        .with_lattice(mctc::io::Lattice::new(cell), mctc::io::PeriodicBoundary::Bulk);
    check_physical_stress("LiC12_2x1x1", structure, false);
}

fn check_physical_stress(label: &str, structure: Structure, zero_force: bool) {
    let options = ScfOptions {
        energy_threshold: 1.0e-10,
        density_threshold: 1.0e-8,
        ..ScfOptions::default()
    };
    let mut cpu = Gxtb::default().prepare(structure.clone()).unwrap();
    let reference = cpu.gradient(&options).unwrap();
    eprintln!("PBC_PHYSICAL_SCF {label} backend=CPU converged={} cycles={} energy={:e}",
        reference.energy.convergence.converged, reference.energy.convergence.iterations, reference.energy.total);
    let mut gpu = resident_method().with_response_level(ResponseLevel::NuclearDerivatives)
        .prepare(structure.clone()).unwrap();
    let actual = gpu.gradient(&options).unwrap();
    eprintln!("PBC_PHYSICAL_SCF {label} backend=GPU converged={} cycles={} energy={:e}",
        actual.energy.convergence.converged, actual.energy.convergence.iterations, actual.energy.total);
    assert!(reference.energy.convergence.converged);
    assert!(actual.energy.convergence.converged);
    let cpu_sigma = reference.deformation_derivative.as_ref().unwrap();
    let gpu_sigma = actual.deformation_derivative.as_ref().unwrap();
    let max_sigma = cpu_sigma.iter().zip(gpu_sigma).map(|(a, b)| (a-b).abs()).fold(0.0, f64::max);
    let max_gradient = reference.gradient.iter().zip(&actual.gradient).map(|(a, b)| (a-b).abs()).fold(0.0, f64::max);
    let volume = structure.lattice.as_ref().unwrap().vectors.determinant().abs();
    for ((sigma, stress), cpu_stress) in gpu_sigma.iter().zip(actual.stress.as_ref().unwrap()).zip(reference.stress.as_ref().unwrap()) {
        assert!((sigma - volume * stress).abs() < 1.0e-12);
        assert!((stress - cpu_stress).abs() < 1.0e-4);
    }
    let cpu_trace = cpu_sigma[[0,0]] + cpu_sigma[[1,1]] + cpu_sigma[[2,2]];
    let gpu_trace = gpu_sigma[[0,0]] + gpu_sigma[[1,1]] + gpu_sigma[[2,2]];
    assert!(cpu_trace.abs() > 1.0e-2, "non-vacuous periodic self-image virial");
    if zero_force {
        assert!(reference.gradient.iter().all(|x| x.abs() < 1.0e-6), "zero-force cell isolates strain");
    }
    eprintln!("PBC_PHYSICAL {label} energy_error={:e} gradient_error={max_gradient:e} sigma_error={max_sigma:e} cpu_trace={cpu_trace:e} gpu_trace={gpu_trace:e}",
        (actual.energy.total-reference.energy.total).abs());
    assert!((actual.energy.total-reference.energy.total).abs() < 2.0e-5);
    assert!(max_gradient < 3.0e-5 && max_sigma < 1.0e-4);
    for h in [1.0e-4, 5.0e-5] {
        let energy = |epsilon: f64| {
            let mut strained = structure.clone();
            for position in &mut strained.positions { position.coords *= 1.0 + epsilon; }
            strained.lattice = Some(mctc::io::Lattice::new(
                strained.lattice.as_ref().unwrap().vectors * (1.0 + epsilon),
            ));
            let mut calc = Gxtb::default().prepare(strained).unwrap();
            let result = calc.energy(&options).unwrap();
            assert!(result.convergence.converged);
            result.total
        };
        let fd = (energy(h)-energy(-h))/(2.0*h);
        eprintln!("PBC_PHYSICAL_FD {label} step={h:e} fd={fd:e} cpu_error={:e} gpu_error={:e}",
            (cpu_trace-fd).abs(), (gpu_trace-fd).abs());
        assert!((cpu_trace-fd).abs() < 2.0e-5);
        assert!((gpu_trace-fd).abs() < 3.0e-4);
    }
}

// Exact public Atomli Li fixture, including its small rotation and displacement.
// Provenance: qc.rs-evidence/battery-completion-20261002/fixtures.json,
// SHA256 928a67cf329139557c99e77708f8004ba1b49ba2cc0fe7c3bf6de8694d989a29.
fn public_lithium_structure(scale: f64) -> Structure {
    let poscar = "public Li\n1.0\n3.4732716825826597 1.4622257623012275e-07 2.7671620462001e-07\n-1.4622259872948738e-07 3.4732716825826584 2.824063244469298e-07\n-2.767161927308783e-07 -2.824063360965103e-07 3.4732716825826504\nLi\n2\nCartesian\n0 0 0\n1.736635629821934 1.736635773199449 1.7366361208525896\n";
    let mut structure = mctc::io::read_poscar(
        std::io::Cursor::new(poscar), CoordinateUnit::Angstrom,
    ).unwrap();
    for position in &mut structure.positions { position.coords *= scale; }
    structure.lattice = Some(mctc::io::Lattice::new(
        structure.lattice.as_ref().unwrap().vectors * scale,
    ));
    structure
}

fn atomli_lithium_structure(strain: f64) -> Structure {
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
#[ignore = "release acceptance: all fresh public Atomli Li geometries"]
fn periodic_resident_atomli_lithium_all_public_strains() {
    let mut failed = Vec::new();
    for strain in [0.0, -1e-4, 1e-4, -5e-5, 5e-5, -1.25e-5, 1.25e-5, -6.25e-6, 6.25e-6] {
        let structure = atomli_lithium_structure(strain);
        let mut gpu = resident_method().with_response_level(ResponseLevel::NuclearDerivatives)
            .prepare(structure).unwrap();
        match gpu.gradient(&ScfOptions::default()) {
            Ok(result) => {
                eprintln!("ATOMLI_LI_STRAIN strain={strain:e} energy={:e} cycles={}",
                    result.energy.total, result.energy.convergence.iterations);
                assert!(result.energy.convergence.converged && result.energy.total.is_finite());
            }
            Err(error) => {
                eprintln!("ATOMLI_LI_STRAIN strain={strain:e} error={error}");
                failed.push(strain);
            }
        }
    }
    assert!(failed.is_empty(), "public geometries failed: {failed:?}");
}

#[test]
#[ignore = "release diagnostic: fresh CPU/GPU energy components and strain scaling"]
fn periodic_resident_atomli_lithium_energy_precision_components() {
    let mut complete = 0;
    for strain in [0.0, -1e-4, 1e-4, -5e-5, 5e-5, -1.25e-5, 1.25e-5, -6.25e-6, 6.25e-6] {
        let structure = atomli_lithium_structure(strain);
        for (label, method, options) in [
            ("gpu_default", resident_method(), ScfOptions::default()),
            ("cpu_default", Gxtb::default(), ScfOptions::default()),
            ("cpu_tight", Gxtb::default(), ScfOptions {
                energy_threshold: 1e-10, density_threshold: 1e-8, ..ScfOptions::default()
            }),
        ] {
            let mut calculation = method.with_response_level(ResponseLevel::NuclearDerivatives)
                .prepare(structure.clone()).unwrap();
            match calculation.gradient(&options) {
                Ok(result) => {
                    let sigma = result.deformation_derivative.as_ref().unwrap();
                    let trace = sigma[[0,0]] + sigma[[1,1]] + sigma[[2,2]];
                    eprintln!("LI_ENERGY_COMPONENTS strain={strain:e} backend={label} total={:e} pre_scf={:e} electronic={:e} trace={trace:e} cycles={}",
                        result.energy.total, result.energy.pre_scf, result.energy.electronic,
                        result.energy.convergence.iterations);
                    assert!(result.energy.convergence.converged && result.energy.total.is_finite());
                    complete += 1;
                }
                Err(error) => eprintln!("LI_ENERGY_COMPONENTS strain={strain:e} backend={label} error={error}"),
            }
        }
    }
    assert_eq!(complete, 27, "component panel must not silently skip failed samples");
}

#[test]
fn periodic_resident_atomli_lithium_fresh_center_default_scf() {
    let structure = atomli_lithium_structure(0.0);
    eprintln!("ATOMLI_CENTER_BOHR positions={:?} cell={:?}", structure.positions, structure.lattice.as_ref().unwrap().vectors);
    let mut gpu = resident_method().with_response_level(ResponseLevel::NuclearDerivatives)
        .prepare(structure).unwrap();
    let result = gpu.gradient(&ScfOptions::default())
        .expect("fresh Atomli-unit public Li must certify");
    assert!(result.energy.convergence.converged && result.energy.total.is_finite());
}

#[test]
fn periodic_resident_public_lithium_fresh_center_default_scf() {
    let mut gpu = resident_method().prepare(public_lithium_structure(1.0)).unwrap();
    let result = gpu.energy(&ScfOptions::default())
        .expect("fresh unstrained public Li must certify");
    assert!(result.convergence.converged && result.total.is_finite());
}

#[test]
fn periodic_resident_public_lithium_fresh_compression_default_scf() {
    // Match the public probe's fresh state rather than reusing a center-state guess.
    let options = ScfOptions::default();
    let mut gpu = resident_method().prepare(public_lithium_structure(1.0 - 1.0e-4)).unwrap();
    let result = gpu.energy(&options).expect("fresh compressed public Li must certify");
    assert!(result.convergence.converged && result.total.is_finite());
    eprintln!("PUBLIC_LI_FRESH energy={:e} cycles={}",
        result.total, result.convergence.iterations);
}

#[test]
#[ignore = "release acceptance: fresh GPU finite-difference energy audit"]
fn periodic_resident_public_lithium_fresh_self_energy_fd() {
    let options = ScfOptions::default();
    let mut gpu = resident_method().with_response_level(ResponseLevel::NuclearDerivatives)
        .prepare(public_lithium_structure(1.0)).unwrap();
    let actual = gpu.gradient(&options).expect("public Li center");
    let sigma = actual.deformation_derivative.as_ref().unwrap();
    let trace = sigma[[0,0]] + sigma[[1,1]] + sigma[[2,2]];
    let tight = ScfOptions {
        energy_threshold: 1e-10, density_threshold: 1e-8, ..ScfOptions::default()
    };
    for h in [1e-4, 5e-5] {
        let mut gpu_values = [0.0; 2];
        let mut cpu_values = [0.0; 2];
        for (index, sign) in [-1.0, 1.0].into_iter().enumerate() {
            let structure = public_lithium_structure(1.0 + sign*h);
            let gpu_energy = resident_method().prepare(structure.clone()).unwrap()
                .energy(&options).expect("fresh public GPU strained energy");
            let cpu_energy = Gxtb::default().prepare(structure).unwrap()
                .energy(&tight).expect("tight CPU strained energy");
            assert!(gpu_energy.convergence.converged && cpu_energy.convergence.converged);
            gpu_values[index] = gpu_energy.total;
            cpu_values[index] = cpu_energy.total;
        }
        let gpu_fd = (gpu_values[1] - gpu_values[0])/(2.0*h);
        let cpu_fd = (cpu_values[1] - cpu_values[0])/(2.0*h);
        eprintln!("PUBLIC_LI_SELF_FD h={h:e} analytic={trace:e} gpu_fd={gpu_fd:e} cpu_fd={cpu_fd:e} gpu_error={:e} cpu_error={:e}",
            (trace-gpu_fd).abs(), (trace-cpu_fd).abs());
        // Same established derivative gate as the physical stress audit.
        assert!((trace-cpu_fd).abs() < 3e-4);
        assert!((trace-gpu_fd).abs() < 3e-4);
    }
}

#[test]
fn periodic_public_lithium_fresh_compression_tight_cpu_scf() {
    let tight = ScfOptions {
        energy_threshold: 1e-10,
        density_threshold: 1e-8,
        ..ScfOptions::default()
    };
    let center = Gxtb::default()
        .prepare(public_lithium_structure(1.0))
        .unwrap()
        .gradient(&tight)
        .expect("tight CPU Li center");
    assert!(center.energy.convergence.converged);
    let sigma = center.deformation_derivative.as_ref().unwrap();
    let trace = sigma[[0, 0]] + sigma[[1, 1]] + sigma[[2, 2]];
    for h in [1e-4, 5e-5] {
        let mut values = [0.0; 2];
        for (index, sign) in [-1.0, 1.0].into_iter().enumerate() {
            let result = Gxtb::default()
                .prepare(public_lithium_structure(1.0 + sign * h))
                .unwrap()
                .energy(&tight)
                .expect("fresh strained Li tight CPU SCF");
            assert!(result.convergence.converged && result.total.is_finite());
            values[index] = result.total;
            eprintln!(
                "PUBLIC_LI_TIGHT_CPU strain={:e} energy={:e} cycles={}",
                sign * h, result.total, result.convergence.iterations
            );
        }
        let fd = (values[1] - values[0]) / (2.0 * h);
        eprintln!(
            "PUBLIC_LI_TIGHT_CPU_FD h={h:e} trace={trace:e} fd={fd:e} error={:e}",
            (trace - fd).abs()
        );
        // Existing independent CPU physical-stress accuracy gate.
        assert!((trace - fd).abs() < 2e-5);
    }
}
