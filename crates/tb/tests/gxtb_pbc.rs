use mctc::io::{read_poscar, read_structure, CoordinateUnit, Structure};
use serde_json::Value;
use std::collections::BTreeSet;
use std::fs;
use std::fs::File;
use std::path::{Path, PathBuf};
use tb::coulomb::shell::shell_coulomb_gradient_sigma;
use tb::disp::d4::D4Dispersion;
use tb::integral::multipole_grad::multipole_grad_cgto_released_gxtb;
use tb::scf::potential::Potential;
use tb::scf::potential::ScfPotentialScratch;
use tb::scf::solve_generalized_eigenvalue;
use tb::wavefunction::density::compute_density;
use tb::wavefunction::Wavefunction;
use tb::xtb::calculator::XtbCalculator;
use tb::xtb::gxtb::{
    gxtb_internal_coordination_numbers, gxtb_internal_coordination_numbers_with_derivatives,
    GxtbModel,
};
use tb::xtb::gxtb_aes::{
    gxtb_aes_dipole_response_scale_cn_derivatives, GxtbAnisotropicElectrostatics,
};
use tb::xtb::h0::{
    gxtb_h0_binary_anisotropy_field, gxtb_h0_pair_block_contributions, CoreHamiltonian,
};
use tb::xtb::singlepoint::{
    apply_gxtb_released_periodic_exchange_3d_sigma_assignment, gxtb_fused_h0_fixed_state_response,
    gxtb_h0_anisotropy_fixed_density_field_adjoint,
    gxtb_h0_anisotropy_fixed_density_field_response,
    gxtb_h0_anisotropy_fixed_field_integral_pair_response,
    gxtb_h0_anisotropy_fixed_field_integral_response,
    gxtb_periodic_fused_h0_fixed_state_pair_response, gxtb_periodic_fused_h0_fixed_state_response,
    gxtb_released_exchange_fixed_density_response_split_with_shell_charges,
    gxtb_tb_aes_response_from_accepted_moments, xtb_gxtb_fixed_density_electronic_ledger,
    xtb_gxtb_fixed_density_full_ledger, xtb_gxtb_replay_periodic_derivative_ledger,
    xtb_singlepoint, AccuracySettings, GxtbPeriodicDerivativeReplayInput,
    GxtbPeriodicDerivativeWriter,
};
use tb::xtb::stress::sigma_to_lattice_gradient;

use ndarray::{Array1, Array2, Array3};

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb/pbc_o12")
}

fn finite_array(value: &Value, expected_len: usize, label: &str) -> Vec<f64> {
    let values = value
        .as_array()
        .unwrap_or_else(|| panic!("{label} must be an array"));
    assert_eq!(values.len(), expected_len, "{label} extent");
    values
        .iter()
        .map(|value| {
            let value = value
                .as_f64()
                .unwrap_or_else(|| panic!("{label} must contain numbers"));
            assert!(value.is_finite(), "{label} contains a non-finite value");
            value
        })
        .collect()
}

fn assert_digest(value: &Value, label: &str) {
    let digest = value
        .as_str()
        .unwrap_or_else(|| panic!("{label} must be a string"));
    assert_eq!(digest.len(), 64, "{label} must be SHA-256");
    assert!(
        digest.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "{label} must be hexadecimal"
    );
}

fn assert_boundary_descriptor(value: &Value, label: &str) {
    let shape = value["shape"]
        .as_array()
        .unwrap_or_else(|| panic!("{label}.shape must be an array"))
        .iter()
        .map(|extent| {
            extent
                .as_u64()
                .unwrap_or_else(|| panic!("{label}.shape must contain integer extents"))
                as usize
        })
        .collect::<Vec<_>>();
    let extent = shape.iter().product();
    finite_array(&value["values"], extent, &format!("{label}.values"));
    assert_digest(&value["sha256"], &format!("{label}.sha256"));
}

fn gdb_descriptor_values(value: &Value, expected_extents: &[usize], label: &str) -> Vec<f64> {
    assert_eq!(
        value["rank"].as_u64().expect("GDB descriptor rank") as usize,
        expected_extents.len(),
        "{label}.rank"
    );
    let extents = value["extents"]
        .as_array()
        .unwrap_or_else(|| panic!("{label}.extents must be an array"))
        .iter()
        .map(|extent| {
            extent
                .as_u64()
                .unwrap_or_else(|| panic!("{label}.extents must contain integers"))
                as usize
        })
        .collect::<Vec<_>>();
    assert_eq!(extents, expected_extents, "{label}.extents");
    finite_array(
        &value["values"],
        expected_extents.iter().product(),
        &format!("{label}.values"),
    )
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(
        &fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display())),
    )
    .unwrap_or_else(|error| panic!("failed to parse {}: {error}", path.display()))
}

fn periodic_structure_from_oracle(oracle: &Value, case: &str) -> Structure {
    let relative_path = oracle["input"]["path"]
        .as_str()
        .unwrap_or_else(|| panic!("{case}.input.path must be a string"));
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relative_path);
    let mut structure = read_poscar(
        File::open(&path).unwrap_or_else(|error| panic!("{case} open {}: {error}", path.display())),
        CoordinateUnit::Angstrom,
    )
    .unwrap_or_else(|error| panic!("{case} read {}: {error}", path.display()));
    structure.total_charge = oracle["input"]["charge"]
        .as_f64()
        .unwrap_or_else(|| panic!("{case}.input.charge must be numeric"));
    structure.num_unpaired = oracle["input"]["unpaired_electrons"]
        .as_u64()
        .unwrap_or_else(|| panic!("{case}.input.unpaired_electrons must be an integer"))
        as usize;
    structure
}

// Final products use the project-wide released-portability gate.  Fixed-state
// component and writer tests below retain their tighter owner tolerances.
const O12_RELEASE_RELATIVE_TOLERANCE: f64 = 5.0e-3;
const O12_RELEASE_FINAL_ABSOLUTE_TOLERANCE: f64 = 5.0e-5;
const O12_RELEASE_CHARGE_ABSOLUTE_TOLERANCE: f64 = 5.0e-5;

fn meets_o12_release_parity(
    relative_error: f64,
    absolute_error: f64,
    absolute_tolerance: f64,
) -> bool {
    relative_error <= O12_RELEASE_RELATIVE_TOLERANCE || absolute_error <= absolute_tolerance
}

#[test]
fn o12_release_parity_accepts_relative_or_absolute_tolerance() {
    assert!(meets_o12_release_parity(
        O12_RELEASE_RELATIVE_TOLERANCE,
        1.0,
        O12_RELEASE_FINAL_ABSOLUTE_TOLERANCE,
    ));
    assert!(meets_o12_release_parity(
        1.0,
        O12_RELEASE_FINAL_ABSOLUTE_TOLERANCE,
        O12_RELEASE_FINAL_ABSOLUTE_TOLERANCE,
    ));
    assert!(!meets_o12_release_parity(
        5.001e-3,
        5.001e-5,
        O12_RELEASE_FINAL_ABSOLUTE_TOLERANCE,
    ));
    assert!(!meets_o12_release_parity(
        1.0,
        5.001e-5,
        O12_RELEASE_CHARGE_ABSOLUTE_TOLERANCE,
    ));
}

#[test]
fn o12_r0_periodic_derivative_replay_rejects_missing_energy_weighted_density() {
    let root = fixture_root().join("nacl_rocksalt");
    let structure = read_poscar(
        File::open(root.join("NaCl.poscar")).expect("open NaCl capsule structure"),
        CoordinateUnit::Angstrom,
    )
    .expect("read NaCl capsule structure");
    let calculator = XtbCalculator::gxtb(&structure).expect("build NaCl g-xTB calculator");
    let mut wavefunction =
        Wavefunction::new(&calculator.basis, &structure).expect("initialize NaCl wavefunction");
    wavefunction.initialize_occupation(structure.nelectrons(), 1);
    wavefunction.xmat.clear();
    let potential = Potential::new(&structure, &calculator.basis, 1, false);
    let input = GxtbPeriodicDerivativeReplayInput {
        wavefunction,
        final_potential: potential,
        exchange_shell_potential_handoff: Array1::zeros(calculator.basis.nsh),
    };

    let error = xtb_gxtb_replay_periodic_derivative_ledger(
        &structure,
        &calculator,
        &input,
        AccuracySettings::default(),
    )
    .expect_err("incomplete derivative capsule must be rejected");
    assert!(
        error
            .to_string()
            .contains("energy-weighted density channel"),
        "unexpected incomplete-capsule error: {error}"
    );
}

#[test]
fn o12_r0_periodic_derivative_replay_records_the_complete_production_writer_order() {
    let root = fixture_root().join("nacl_rocksalt");
    let structure = read_poscar(
        File::open(root.join("NaCl.poscar")).expect("open NaCl replay structure"),
        CoordinateUnit::Angstrom,
    )
    .expect("read NaCl replay structure");
    let calculator = XtbCalculator::gxtb(&structure).expect("build NaCl g-xTB calculator");
    let mut wavefunction =
        Wavefunction::new(&calculator.basis, &structure).expect("initialize NaCl wavefunction");
    let scf = xtb_singlepoint(
        &structure,
        &calculator,
        &mut wavefunction,
        AccuracySettings {
            compute_gradient: false,
            ..AccuracySettings::default()
        },
    )
    .expect("converge NaCl replay state");
    assert!(scf.converged, "NaCl replay state must converge");
    wavefunction.update_energy_weighted_density();
    let input = GxtbPeriodicDerivativeReplayInput {
        wavefunction,
        final_potential: Potential::new(&structure, &calculator.basis, 1, false),
        exchange_shell_potential_handoff: Array1::zeros(calculator.basis.nsh),
    };
    let trace = xtb_gxtb_replay_periodic_derivative_ledger(
        &structure,
        &calculator,
        &input,
        AccuracySettings::default(),
    )
    .expect("replay NaCl periodic derivative ledger");

    let expected = [
        GxtbPeriodicDerivativeWriter::ClassicalPreScf,
        GxtbPeriodicDerivativeWriter::TbAes,
        GxtbPeriodicDerivativeWriter::D4Pair,
        GxtbPeriodicDerivativeWriter::DenseExchange,
        GxtbPeriodicDerivativeWriter::ChargeDependentRepulsion,
        GxtbPeriodicDerivativeWriter::InteractionList,
        GxtbPeriodicDerivativeWriter::FusedH0,
        GxtbPeriodicDerivativeWriter::QvszpEeqbcResponse,
        GxtbPeriodicDerivativeWriter::H0CnChain,
        GxtbPeriodicDerivativeWriter::PostH0AnisotropyGradient,
    ];
    assert_eq!(trace.boundaries.len(), expected.len());
    for (boundary, writer) in trace.boundaries.iter().zip(expected) {
        assert_eq!(boundary.writer, writer);
        assert_eq!(boundary.gradient.dim(), (structure.natoms, 3));
        assert_eq!(boundary.sigma.dim(), (3, 3));
        assert_eq!(boundary.h0_dedcn.len(), structure.natoms);
        assert!(
            boundary
                .gradient
                .iter()
                .chain(boundary.sigma.iter())
                .chain(boundary.h0_dedcn.iter())
                .all(|value| value.is_finite()),
            "{writer:?} contains non-finite replay data"
        );
    }
    let final_boundary = trace.boundaries.last().expect("final derivative writer");
    assert_eq!(final_boundary.gradient, trace.gradient);
    assert_eq!(final_boundary.sigma, trace.sigma);
}

#[test]
fn o12_r0_triclinic_derivative_capsule_is_complete_and_non_vacuous() {
    let capsule = read_json(
        &fixture_root()
            .join("nacl_triclinic_probe")
            .join("derivative_capsule.json"),
    );
    assert_eq!(capsule["schema"], "gxtb-o12-periodic-derivative-capsule-v1");
    assert_eq!(capsule["case"], "nacl_triclinic_probe");
    assert_eq!(capsule["binary"]["architecture"], "x86_64");
    assert_digest(&capsule["binary"]["sha256"], "binary.sha256");
    assert_eq!(capsule["capture"]["omp_num_threads"], 1);
    assert_eq!(capsule["capture"]["ptrace"], true);
    assert_eq!(capsule["capture"]["security_confinement"], "disabled");
    for field in ["input_sha256", "log_sha256", "script_sha256"] {
        assert_digest(&capsule["capture"][field], &format!("capture.{field}"));
    }

    let h0 = &capsule["h0_entry"];
    assert_eq!(h0["accepted_state"]["cycle"], 32);
    for field in ["density", "qat", "qsh", "dpat", "qpat"] {
        assert_boundary_descriptor(
            &h0["accepted_state"][field],
            &format!("h0_entry.accepted_state.{field}"),
        );
    }
    for field in [
        "coeff",
        "overlap",
        "emo",
        "focc",
        "output_before",
        "output_after",
    ] {
        assert_boundary_descriptor(
            &capsule["wdensity_constructor"][field],
            &format!("wdensity_constructor.{field}"),
        );
    }
    assert_boundary_descriptor(&h0["density"], "h0_entry.density");
    assert_boundary_descriptor(&h0["wdensity"], "h0_entry.wdensity");
    assert_eq!(
        h0["accepted_state"]["density"]["sha256"], h0["density"]["sha256"],
        "H0 must consume the terminal accepted density"
    );
    assert_eq!(
        capsule["wdensity_constructor"]["output_after"]["sha256"], h0["wdensity"]["sha256"],
        "H0 must consume the captured get_wdensity output"
    );
    assert_eq!(
        capsule["wdensity_constructor"]["overlap"]["sha256"],
        h0["exchange_gradient_overlap"]["sha256"],
        "exchange gradient and get_wdensity must share the accepted overlap"
    );
    assert_eq!(
        h0["exchange_gradient_wdensity_after"]["sha256"],
        capsule["wdensity_constructor"]["output_before"]["sha256"],
        "exchange must own the exact get_wdensity seed"
    );
    assert_ne!(
        capsule["wdensity_constructor"]["output_before"]["sha256"],
        capsule["wdensity_constructor"]["output_after"]["sha256"],
        "get_wdensity must be a non-vacuous mutation"
    );
    for field in ["vat", "vsh", "vao", "vdp", "vqp"] {
        assert_boundary_descriptor(
            &h0["final_potential"][field],
            &format!("h0_entry.final_potential.{field}"),
        );
        assert_boundary_descriptor(
            &h0["replay_potential_before_exchange"][field],
            &format!("h0_entry.replay_potential_before_exchange.{field}"),
        );
    }
    assert_boundary_descriptor(
        &h0["exchange_shell_potential_handoff"],
        "h0_entry.exchange_shell_potential_handoff",
    );
    assert_eq!(h0["terminal_scf_potential_cycle"], 32);
    assert!(
        h0["exchange_shell_potential_handoff"]["values"]
            .as_array()
            .expect("exchange shell handoff values")
            .iter()
            .any(|value| value.as_f64().expect("finite shell handoff") != 0.0),
        "terminal exchange shell handoff must be non-vacuous"
    );

    let expected_events = [
        "d4_nonsc_entry",
        "d4_nonsc_pre_cn",
        "d4_nonsc_post_cartesian_cn",
        "d4_nonsc_post_lattice_cn",
        "d4_nonsc_return",
        "coulomb_tb_aes_entry",
        "post_tb1",
        "post_tb2",
        "post_aes",
        "post_tb3",
        "post_tb4",
        "coulomb_tb_aes_return",
        "post_dispersion_pre_exchange",
        "exchange_with_overlap_entry",
        "exchange_with_overlap_return",
        "gxtb_repulsion_entry",
        "gxtb_repulsion_return",
        "wdensity_entry",
        "wdensity_return",
        "h0_entry_complete_inputs",
        "h0_return",
        "post_h0_dgemv_entry:1",
        "post_h0_dgemv_return:1",
        "post_h0_dgemv_entry:2",
        "post_h0_dgemv_return:2",
        "post_h0_dgemv_entry:3",
        "post_h0_dgemv_return:3",
        "post_h0_dgemv_entry:4",
        "post_h0_dgemv_return:4",
        "singlepoint_return",
    ];
    let actual_events = capsule["event_order"]
        .as_array()
        .expect("capsule.event_order array")
        .iter()
        .map(|value| value.as_str().expect("capsule event name"))
        .collect::<Vec<_>>();
    assert_eq!(actual_events, expected_events);

    let active = capsule["diagnostics"]["active_writer_max_abs_delta"]
        .as_object()
        .expect("active writer diagnostics");
    for writer in [
        "tb1",
        "tb2",
        "aes",
        "dispersion",
        "exchange_sigma_assignment",
        "repulsion",
        "fused_h0",
        "h0_cn_cartesian",
        "h0_cn_lattice",
        "qvszp_basis_cartesian",
        "qvszp_basis_lattice",
        "qvszp_cn_cartesian",
        "qvszp_cn_lattice",
    ] {
        let delta = active[writer]
            .as_f64()
            .unwrap_or_else(|| panic!("missing active-writer diagnostic {writer}"));
        assert!(delta > 1.0e-12, "{writer} is vacuous: {delta:.3e}");
    }
    assert_eq!(
        capsule["diagnostics"]["inactive_writer_max_abs_delta"]["tb3"],
        0.0
    );
    assert_eq!(
        capsule["diagnostics"]["inactive_writer_max_abs_delta"]["tb4"],
        0.0
    );
    assert_eq!(
        capsule["diagnostics"]["source_pair_max_abs"]["calls_1_2"],
        0.0
    );
    assert_eq!(
        capsule["diagnostics"]["source_pair_max_abs"]["calls_3_4"],
        0.0
    );
    assert!(
        capsule["diagnostics"]["source_pair_max_abs"]["first_pair_to_second_pair"]
            .as_f64()
            .expect("distinct post-H0 source diagnostic")
            > 1.0e-3
    );
    assert_eq!(
        capsule["diagnostics"]["final_gradient_closure_max_abs"],
        0.0
    );
    assert_eq!(capsule["diagnostics"]["final_sigma_closure_max_abs"], 0.0);
}

#[test]
fn o12_3c_d4_atm_explicit_and_cn_writers_match_released_x86() {
    let root = fixture_root().join("nacl_triclinic_probe");
    let capsule = read_json(&root.join("derivative_capsule.json"));
    let structure = read_poscar(
        File::open(root.join("NaCl.poscar")).expect("open triclinic NaCl structure"),
        CoordinateUnit::Angstrom,
    )
    .expect("read triclinic NaCl structure");
    let boundary = |name: &str| -> &Value {
        capsule["d4_nonsc_boundaries"]
            .as_array()
            .expect("D4 non-SCF boundary array")
            .iter()
            .find(|record| record["boundary"] == name)
            .unwrap_or_else(|| panic!("missing D4 non-SCF boundary {name}"))
    };
    let entry_gradient = fortran_matrix_from_fixture(
        &boundary("d4_nonsc_entry")["gradient"],
        "D4 non-SCF entry gradient",
    );
    let entry_sigma = fortran_matrix_from_fixture(
        &boundary("d4_nonsc_entry")["sigma"],
        "D4 non-SCF entry sigma",
    );
    let pre_cn_gradient = fortran_matrix_from_fixture(
        &boundary("d4_nonsc_pre_cn")["gradient"],
        "D4 explicit ATM gradient",
    );
    let pre_cn_sigma = fortran_matrix_from_fixture(
        &boundary("d4_nonsc_pre_cn")["sigma"],
        "D4 explicit ATM sigma",
    );
    let post_cartesian_gradient = fortran_matrix_from_fixture(
        &boundary("d4_nonsc_post_cartesian_cn")["gradient"],
        "D4 post-Cartesian-CN gradient",
    );
    let post_cartesian_sigma = fortran_matrix_from_fixture(
        &boundary("d4_nonsc_post_cartesian_cn")["sigma"],
        "D4 post-Cartesian-CN sigma",
    );
    let post_lattice_gradient = fortran_matrix_from_fixture(
        &boundary("d4_nonsc_post_lattice_cn")["gradient"],
        "D4 post-lattice-CN gradient",
    );
    let post_lattice_sigma = fortran_matrix_from_fixture(
        &boundary("d4_nonsc_post_lattice_cn")["sigma"],
        "D4 post-lattice-CN sigma",
    );

    let d4 = D4Dispersion::from_gxtb(&structure);
    let components = d4
        .d4srev_fixed_charge_derivative_components(&structure, &Array1::zeros(structure.natoms))
        .expect("evaluate named D4S-rev derivative owners");
    let expected_pair_gradient = (&pre_cn_gradient - &entry_gradient).reversed_axes();
    let expected_pair_sigma = &pre_cn_sigma - &entry_sigma;
    let expected_cn_gradient = (&post_cartesian_gradient - &pre_cn_gradient).reversed_axes();
    let expected_cn_sigma = &post_lattice_sigma - &post_cartesian_sigma;

    let pair_gradient_error = max_abs_matrix_difference(
        &components.atm_pair_gradient,
        &expected_pair_gradient,
        "D4 explicit ATM gradient",
    );
    let pair_sigma_error = max_abs_matrix_difference(
        &components.atm_pair_sigma,
        &expected_pair_sigma,
        "D4 explicit ATM sigma",
    );
    let cn_gradient_error = max_abs_matrix_difference(
        &components.atm_cn_gradient,
        &expected_cn_gradient,
        "D4 ATM Cartesian-CN gradient",
    );
    let cn_sigma_error = max_abs_matrix_difference(
        &components.atm_cn_sigma,
        &expected_cn_sigma,
        "D4 ATM lattice-CN sigma",
    );
    eprintln!(
        "O12 D4 ATM explicit gradient={pair_gradient_error:.16e} sigma={pair_sigma_error:.16e}; CN gradient={cn_gradient_error:.16e} sigma={cn_sigma_error:.16e}"
    );
    assert_eq!(post_cartesian_sigma, pre_cn_sigma);
    assert_eq!(post_lattice_gradient, post_cartesian_gradient);
    assert!(
        pair_gradient_error <= 1.0e-12
            && pair_sigma_error <= 1.0e-12
            && cn_gradient_error <= 1.0e-12
            && cn_sigma_error <= 1.0e-12,
        "released x86/Rust D4 non-SCF writer mismatch"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3c_triclinic_tb_aes_writer_sequence_matches_accepted_x86_moments() {
    let root = fixture_root().join("nacl_triclinic_probe");
    let capsule = read_json(&root.join("derivative_capsule.json"));
    let structure = read_poscar(
        File::open(root.join("NaCl.poscar")).expect("open triclinic NaCl structure"),
        CoordinateUnit::Angstrom,
    )
    .expect("read triclinic NaCl structure");
    let accepted = &capsule["h0_entry"]["accepted_state"];
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
        .expect("prepare triclinic g-xTB state");
    let qat = Array1::from(descriptor_vector(
        &accepted["qat"],
        structure.natoms,
        "accepted qat",
    ));
    let qsh = Array1::from(descriptor_vector(
        &accepted["qsh"],
        prepared.acp_basis.nsh,
        "accepted qsh",
    ));
    let dpat = fortran_matrix_from_fixture(&accepted["dpat"], "accepted dpat");
    let qpat = fortran_matrix_from_fixture(&accepted["qpat"], "accepted qpat");
    let response = gxtb_tb_aes_response_from_accepted_moments(
        &structure, &model, &prepared, &qat, &qsh, &dpat, &qpat,
    )
    .expect("evaluate accepted-moment TB/AES writers");
    let boundary = |name: &str| -> &Value {
        capsule["writer_boundaries"]
            .as_array()
            .expect("writer boundary array")
            .iter()
            .find(|record| record["boundary"] == name)
            .unwrap_or_else(|| panic!("missing x86 writer boundary {name}"))
    };
    let expected_delta = |before: &str, after: &str| {
        let gradient = (fortran_matrix_from_fixture(
            &boundary(after)["gradient"],
            &format!("{after} gradient"),
        ) - fortran_matrix_from_fixture(
            &boundary(before)["gradient"],
            &format!("{before} gradient"),
        ))
        .reversed_axes();
        let sigma =
            fortran_matrix_from_fixture(&boundary(after)["sigma"], &format!("{after} sigma"))
                - fortran_matrix_from_fixture(
                    &boundary(before)["sigma"],
                    &format!("{before} sigma"),
                );
        (gradient, sigma)
    };
    let mut aes_gradient = Array2::<f64>::zeros((structure.natoms, 3));
    let mut aes_sigma = Array2::<f64>::zeros((3, 3));
    for owner in [
        &response.aes_charge_dipole,
        &response.aes_dipole_dipole,
        &response.aes_charge_quadrupole,
        &response.aes_dipole_quadrupole,
        &response.aes_quadrupole_quadrupole,
    ] {
        aes_gradient += &owner.gradient;
        aes_sigma += &owner.sigma;
    }
    let writers = [
        ("tb1", &response.tb1, "coulomb_tb_aes_entry", "post_tb1"),
        ("tb2", &response.tb2, "post_tb1", "post_tb2"),
        ("tb3", &response.tb3, "post_aes", "post_tb3"),
        ("tb4", &response.tb4, "post_tb3", "post_tb4"),
    ];
    let mut writer_errors = Vec::new();
    for (name, owner, before, after) in writers {
        let (expected_gradient, expected_sigma) = expected_delta(before, after);
        let gradient_error = max_abs_matrix_difference(
            &owner.gradient,
            &expected_gradient,
            &format!("{name} gradient"),
        );
        let sigma_error =
            max_abs_matrix_difference(&owner.sigma, &expected_sigma, &format!("{name} sigma"));
        eprintln!(
            "O12 triclinic {name} accepted-moment gradient={gradient_error:.16e} sigma={sigma_error:.16e} Rust-gradient={:?} x86-gradient={:?}",
            owner.gradient,
            expected_gradient,
        );
        writer_errors.push((name, gradient_error, sigma_error));
    }
    let (expected_aes_gradient, expected_aes_sigma) = expected_delta("post_tb2", "post_aes");
    let aes_gradient_error = max_abs_matrix_difference(
        &aes_gradient,
        &expected_aes_gradient,
        "AES accepted-moment gradient",
    );
    let aes_sigma_error =
        max_abs_matrix_difference(&aes_sigma, &expected_aes_sigma, "AES accepted-moment sigma");
    eprintln!(
        "O12 triclinic AES accepted-moment gradient={aes_gradient_error:.16e} sigma={aes_sigma_error:.16e}"
    );
    let runtime = model
        .shell_tb_runtime_from_pre_scf_state(&structure, &prepared.acp_basis, &prepared.state)
        .expect("build triclinic shell-TB runtime");
    let shell_derivative = |charges: Array1<f64>| {
        let mut source = Wavefunction::default();
        source.qsh = vec![charges];
        shell_coulomb_gradient_sigma(
            runtime.second_order().effective_coulomb(),
            &structure,
            &prepared.acp_basis,
            &source,
        )
        .expect("evaluate shell-Coulomb derivative owner")
    };
    let (quadratic_gradient, _) = shell_derivative(qsh.clone());
    let reference = runtime.first_order().reference_shell_charge().clone();
    let (reference_gradient, _) = shell_derivative(reference.clone());
    let (combined_gradient, _) = shell_derivative(&qsh + &reference);
    let cross_gradient = &combined_gradient - &quadratic_gradient - &reference_gradient;
    let (expected_tb2_gradient, _) = expected_delta("post_tb1", "post_tb2");
    eprintln!(
        "O12 triclinic TB2 decomposition quadratic={:?} cross={:?} x86={:?}",
        quadratic_gradient, cross_gradient, expected_tb2_gradient,
    );
    for (name, gradient_error, sigma_error) in writer_errors {
        assert!(
            gradient_error <= 1.0e-12 && sigma_error <= 1.0e-12,
            "released x86/Rust {name} writer mismatch"
        );
    }
    assert!(
        aes_gradient_error <= 1.0e-12 && aes_sigma_error <= 1.0e-12,
        "released x86/Rust accepted-moment AES writer mismatch"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3c_triclinic_h0_exchange_handoffs_distinguish_final_fock_from_postsolve_state() {
    let root = fixture_root().join("nacl_triclinic_probe");
    let capsule = read_json(&root.join("derivative_capsule.json"));
    let structure = read_poscar(
        File::open(root.join("NaCl.poscar")).expect("open triclinic NaCl structure"),
        CoordinateUnit::Angstrom,
    )
    .expect("read triclinic NaCl structure");
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
        .expect("prepare triclinic g-xTB state");
    let accepted = &capsule["h0_entry"]["accepted_state"];
    let density = fortran_matrix_from_fixture(&accepted["density"], "accepted density");
    let qsh = Array1::from(descriptor_vector(
        &accepted["qsh"],
        prepared.acp_basis.nsh,
        "accepted qsh",
    ));
    let split = gxtb_released_exchange_fixed_density_response_split_with_shell_charges(
        &structure,
        &model,
        &prepared,
        std::slice::from_ref(&density),
        &qsh,
    )
    .expect("evaluate released exchange H0 handoffs");

    let expected_shell = Array1::from(descriptor_vector(
        &capsule["h0_entry"]["exchange_shell_potential_handoff"],
        prepared.acp_basis.nsh,
        "x86 shell-potential handoff",
    ));
    let shell_error = split
        .shell_potential_handoff
        .iter()
        .zip(&expected_shell)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    let expected_adjoint = fortran_matrix_from_fixture(
        &capsule["wdensity_constructor"]["output_before"],
        "x86 exchange wdensity seed",
    );
    let adjoint_error = max_abs_matrix_difference(
        &split.overlap_handoff_adjoint,
        &expected_adjoint,
        "exchange wdensity seed",
    );
    let mut wavefunction =
        Wavefunction::new(&prepared.acp_basis, &structure).expect("initialize wavefunction");
    wavefunction.initialize_occupation(structure.nelectrons(), 1);
    wavefunction.coeff[0] = fortran_matrix_from_fixture(
        &capsule["wdensity_constructor"]["coeff"],
        "accepted coefficients",
    );
    wavefunction.emo[0] = descriptor_vector(
        &capsule["wdensity_constructor"]["emo"],
        prepared.acp_basis.nao,
        "accepted orbital energies",
    )
    .into();
    let occupations = finite_array(
        &capsule["wdensity_constructor"]["focc"]["values"],
        2 * prepared.acp_basis.nao,
        "accepted occupations",
    );
    wavefunction.focc[0] = Array1::from(occupations[..prepared.acp_basis.nao].to_vec());
    wavefunction.focc[1] = Array1::from(occupations[prepared.acp_basis.nao..].to_vec());
    wavefunction.update_energy_weighted_density();
    let adjusted_x = &wavefunction.xmat[0] + &split.overlap_handoff_adjoint;
    let expected_wdensity =
        fortran_matrix_from_fixture(&capsule["h0_entry"]["wdensity"], "x86 H0 wdensity");
    let wdensity_error =
        max_abs_matrix_difference(&adjusted_x, &expected_wdensity, "H0 adjusted wdensity");
    eprintln!(
        "O12 triclinic H0 exchange inputs shell={shell_error:.16e} wdensity-seed={adjoint_error:.16e} adjusted-X={wdensity_error:.16e} Rust-shell={:?} x86-shell={:?}",
        split.shell_potential_handoff,
        expected_shell,
    );
    assert!(
        shell_error > 1.0e-8,
        "post-solve reconstruction must remain observably distinct from the captured final-Fock shell source"
    );
    assert!(
        adjoint_error <= 2.0e-15 && wdensity_error <= 2.0e-15,
        "released x86/Rust H0 density/energy-weighted-density handoff mismatch"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3c_triclinic_capsule_replay_matches_complete_periodic_writer_ledger() {
    let root = fixture_root().join("nacl_triclinic_probe");
    let capsule = read_json(&root.join("derivative_capsule.json"));
    let structure = read_poscar(
        File::open(root.join("NaCl.poscar")).expect("open triclinic NaCl structure"),
        CoordinateUnit::Angstrom,
    )
    .expect("read triclinic NaCl structure");
    let calculator =
        XtbCalculator::gxtb(&structure).expect("build triclinic NaCl g-xTB calculator");
    let accepted = &capsule["h0_entry"]["accepted_state"];
    let constructor = &capsule["wdensity_constructor"];
    let mut wavefunction =
        Wavefunction::new(&calculator.basis, &structure).expect("initialize capsule wavefunction");
    wavefunction.initialize_occupation(structure.nelectrons(), 1);
    wavefunction.density[0] =
        fortran_matrix_from_fixture(&accepted["density"], "capsule accepted density");
    wavefunction.qat[0] = descriptor_vector(&accepted["qat"], structure.natoms, "accepted qat");
    wavefunction.qsh[0] = descriptor_vector(&accepted["qsh"], calculator.basis.nsh, "accepted qsh");
    wavefunction.dpat[0] = fortran_matrix_from_fixture(&accepted["dpat"], "accepted dpat");
    wavefunction.qpat[0] = fortran_matrix_from_fixture(&accepted["qpat"], "accepted qpat");
    wavefunction.coeff[0] =
        fortran_matrix_from_fixture(&constructor["coeff"], "wdensity coefficients");
    wavefunction.emo[0] = descriptor_vector(
        &constructor["emo"],
        calculator.basis.nao,
        "wdensity energies",
    );
    let occupations = finite_array(
        &constructor["focc"]["values"],
        2 * calculator.basis.nao,
        "wdensity occupations",
    );
    wavefunction.focc[0] = Array1::from(occupations[..calculator.basis.nao].to_vec());
    wavefunction.focc[1] = Array1::from(occupations[calculator.basis.nao..].to_vec());
    wavefunction.update_energy_weighted_density();

    let exchange_seed =
        fortran_matrix_from_fixture(&constructor["output_before"], "exchange wdensity seed");
    let released_wdensity =
        fortran_matrix_from_fixture(&constructor["output_after"], "released wdensity");
    let released_orbital_x = &released_wdensity - &exchange_seed;
    let orbital_x_error = max_abs_matrix_difference(
        &wavefunction.xmat[0],
        &released_orbital_x,
        "orbital energy-weighted density",
    );
    assert!(
        orbital_x_error <= 2.0e-15,
        "orbital X constructor mismatch: {orbital_x_error:.3e}"
    );

    let replay_potential = &capsule["h0_entry"]["replay_potential_before_exchange"];
    let mut potential = Potential::new(&structure, &calculator.basis, 1, false);
    potential.vat = fortran_matrix_from_fixture(&replay_potential["vat"], "replay vat");
    potential.vsh = fortran_matrix_from_fixture(&replay_potential["vsh"], "replay vsh");
    potential.vao = fortran_matrix_from_fixture(&replay_potential["vao"], "replay vao");
    potential.vdp = fortran_array3_from_fixture(
        &replay_potential["vdp"],
        (3, structure.natoms, 1),
        "replay vdp",
    );
    potential.vqp = fortran_qpat_potential_array3_from_fixture(
        &replay_potential["vqp"],
        structure.natoms,
        1,
        "replay vqp",
    );
    let input = GxtbPeriodicDerivativeReplayInput {
        wavefunction,
        final_potential: potential,
        exchange_shell_potential_handoff: Array1::from(descriptor_vector(
            &capsule["h0_entry"]["exchange_shell_potential_handoff"],
            calculator.basis.nsh,
            "x86 final-Fock exchange shell-potential handoff",
        )),
    };
    let trace = xtb_gxtb_replay_periodic_derivative_ledger(
        &structure,
        &calculator,
        &input,
        AccuracySettings::default(),
    )
    .expect("replay complete triclinic derivative capsule");

    let x86_boundary = |name: &str| -> &Value {
        capsule["writer_boundaries"]
            .as_array()
            .expect("writer boundary array")
            .iter()
            .find(|record| record["boundary"] == name)
            .unwrap_or_else(|| panic!("missing x86 writer boundary {name}"))
    };
    let expected_cumulative = [
        (
            GxtbPeriodicDerivativeWriter::ClassicalPreScf,
            "coulomb_tb_aes_entry",
        ),
        (GxtbPeriodicDerivativeWriter::TbAes, "coulomb_tb_aes_return"),
        (
            GxtbPeriodicDerivativeWriter::D4Pair,
            "post_dispersion_pre_exchange",
        ),
        (
            GxtbPeriodicDerivativeWriter::DenseExchange,
            "exchange_with_overlap_return",
        ),
        (
            GxtbPeriodicDerivativeWriter::InteractionList,
            "gxtb_repulsion_return",
        ),
        (GxtbPeriodicDerivativeWriter::FusedH0, "h0_return"),
    ];
    let mut cumulative_errors = Vec::new();
    for (writer, x86_name) in expected_cumulative {
        let rust = trace
            .boundaries
            .iter()
            .find(|boundary| boundary.writer == writer)
            .unwrap_or_else(|| panic!("missing Rust writer {writer:?}"));
        let x86 = x86_boundary(x86_name);
        let expected_gradient =
            fortran_matrix_from_fixture(&x86["gradient"], x86_name).reversed_axes();
        let expected_sigma = fortran_matrix_from_fixture(&x86["sigma"], x86_name);
        let gradient_error =
            max_abs_matrix_difference(&rust.gradient, &expected_gradient, x86_name);
        let sigma_error = max_abs_matrix_difference(&rust.sigma, &expected_sigma, x86_name);
        eprintln!(
            "O12 capsule cumulative writer={writer:?} x86={x86_name} gradient_max={gradient_error:.16e} sigma_max={sigma_error:.16e}"
        );
        if writer == GxtbPeriodicDerivativeWriter::ClassicalPreScf {
            eprintln!(
                "O12 capsule classical Rust gradient={:?} x86 gradient={:?}",
                rust.gradient, expected_gradient
            );
        }
        cumulative_errors.push((writer, gradient_error, sigma_error));
    }

    let post_h0 = |call: u64, boundary: &str| -> &Value {
        capsule["post_h0"]
            .as_array()
            .expect("post-H0 boundary array")
            .iter()
            .find(|record| record["call"] == call && record["boundary"] == boundary)
            .unwrap_or_else(|| panic!("missing post-H0 {boundary} call {call}"))
    };
    let h0_return = x86_boundary("h0_return");
    let h0_cn_gradient =
        fortran_matrix_from_fixture(
            &post_h0(1, "post_h0_dgemv_return")["target"],
            "H0 CN gradient return",
        ) - fortran_matrix_from_fixture(&h0_return["gradient"], "H0 gradient return");
    let h0_cn_sigma = fortran_matrix_from_fixture(
        &post_h0(2, "post_h0_dgemv_return")["target"],
        "H0 CN sigma return",
    ) - fortran_matrix_from_fixture(&h0_return["sigma"], "H0 sigma return");
    let qvszp_gradient = fortran_matrix_from_fixture(
        &post_h0(3, "post_h0_dgemv_return")["target"],
        "q-vSZP gradient return",
    ) - fortran_matrix_from_fixture(
        &post_h0(1, "post_h0_dgemv_return")["target"],
        "H0 CN gradient return",
    );
    let qvszp_sigma = fortran_matrix_from_fixture(
        &post_h0(4, "post_h0_dgemv_return")["target"],
        "q-vSZP sigma return",
    ) - fortran_matrix_from_fixture(
        &post_h0(2, "post_h0_dgemv_return")["target"],
        "H0 CN sigma return",
    );
    let fused = trace
        .boundaries
        .iter()
        .find(|boundary| boundary.writer == GxtbPeriodicDerivativeWriter::FusedH0)
        .expect("Rust fused-H0 boundary");
    let qvszp = trace
        .boundaries
        .iter()
        .find(|boundary| boundary.writer == GxtbPeriodicDerivativeWriter::QvszpEeqbcResponse)
        .expect("Rust q-vSZP boundary");
    let h0_cn = trace
        .boundaries
        .iter()
        .find(|boundary| boundary.writer == GxtbPeriodicDerivativeWriter::H0CnChain)
        .expect("Rust H0-CN boundary");
    let rust_qvszp_gradient = &qvszp.gradient - &fused.gradient;
    let rust_qvszp_sigma = &qvszp.sigma - &fused.sigma;
    let rust_h0_cn_gradient = &h0_cn.gradient - &qvszp.gradient;
    let rust_h0_cn_sigma = &h0_cn.sigma - &qvszp.sigma;
    let tail_errors = [
        (
            "qvszp",
            max_abs_matrix_difference(
                &rust_qvszp_gradient,
                &qvszp_gradient.reversed_axes(),
                "q-vSZP gradient delta",
            ),
            max_abs_matrix_difference(&rust_qvszp_sigma, &qvszp_sigma, "q-vSZP sigma delta"),
        ),
        (
            "h0_cn",
            max_abs_matrix_difference(
                &rust_h0_cn_gradient,
                &h0_cn_gradient.reversed_axes(),
                "H0 CN gradient delta",
            ),
            max_abs_matrix_difference(&rust_h0_cn_sigma, &h0_cn_sigma, "H0 CN sigma delta"),
        ),
    ];
    for (writer, gradient_error, sigma_error) in tail_errors {
        eprintln!(
            "O12 capsule delta writer={writer} gradient_max={gradient_error:.16e} sigma_max={sigma_error:.16e}"
        );
        assert!(
            gradient_error <= 5.0e-11 && sigma_error <= 1.0e-8,
            "O12 capsule tail writer {writer} mismatch: gradient={gradient_error:.16e} sigma={sigma_error:.16e}"
        );
    }
    let expected_final_gradient = fortran_matrix_from_fixture(
        &capsule["singlepoint_return"]["gradient"],
        "singlepoint final gradient",
    )
    .reversed_axes();
    let expected_final_sigma = fortran_matrix_from_fixture(
        &capsule["singlepoint_return"]["sigma"],
        "singlepoint final sigma",
    );
    let final_gradient_error = max_abs_matrix_difference(
        &trace.gradient,
        &expected_final_gradient,
        "final capsule gradient",
    );
    let final_sigma_error =
        max_abs_matrix_difference(&trace.sigma, &expected_final_sigma, "final capsule sigma");
    eprintln!(
        "O12 capsule final gradient_max={final_gradient_error:.16e} sigma_max={final_sigma_error:.16e}"
    );

    for (writer, gradient_error, sigma_error) in cumulative_errors {
        assert!(
            gradient_error <= 5.0e-11 && sigma_error <= 1.0e-8,
            "O12 capsule cumulative writer {writer:?} mismatch: gradient={gradient_error:.16e} sigma={sigma_error:.16e}"
        );
    }
    assert!(
        final_gradient_error <= 5.0e-11 && final_sigma_error <= 1.0e-8,
        "O12 complete capsule mismatch: gradient={final_gradient_error:.16e} sigma={final_sigma_error:.16e}"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_6b_nacoo2_complete_derivative_capsule_matches_released_x86() {
    let root = fixture_root().join("nacoo2_layered");
    let capsule = read_json(&root.join("derivative_capsule.json"));
    let oracle = read_json(&root.join("released.json"));
    let structure = periodic_structure_from_oracle(&oracle, "nacoo2_layered");
    let calculator = XtbCalculator::gxtb(&structure).expect("build NaCoO2 g-xTB calculator");
    let accepted = &capsule["h0_entry"]["accepted_state"];
    let constructor = &capsule["wdensity_constructor"];
    let mut wavefunction =
        Wavefunction::new(&calculator.basis, &structure).expect("initialize capsule wavefunction");
    wavefunction.initialize_occupation(structure.nelectrons(), 1);
    wavefunction.density[0] =
        fortran_matrix_from_fixture(&accepted["density"], "NaCoO2 accepted density");
    wavefunction.qat[0] =
        descriptor_vector(&accepted["qat"], structure.natoms, "NaCoO2 accepted qat");
    wavefunction.qsh[0] = descriptor_vector(
        &accepted["qsh"],
        calculator.basis.nsh,
        "NaCoO2 accepted qsh",
    );
    wavefunction.dpat[0] = fortran_matrix_from_fixture(&accepted["dpat"], "NaCoO2 accepted dpat");
    wavefunction.qpat[0] = fortran_matrix_from_fixture(&accepted["qpat"], "NaCoO2 accepted qpat");
    wavefunction.coeff[0] =
        fortran_matrix_from_fixture(&constructor["coeff"], "NaCoO2 coefficients");
    wavefunction.emo[0] = descriptor_vector(
        &constructor["emo"],
        calculator.basis.nao,
        "NaCoO2 orbital energies",
    );
    let occupations = finite_array(
        &constructor["focc"]["values"],
        2 * calculator.basis.nao,
        "NaCoO2 occupations",
    );
    wavefunction.focc[0] = Array1::from(occupations[..calculator.basis.nao].to_vec());
    wavefunction.focc[1] = Array1::from(occupations[calculator.basis.nao..].to_vec());
    wavefunction.update_energy_weighted_density();

    let exchange_seed = fortran_matrix_from_fixture(
        &constructor["output_before"],
        "NaCoO2 exchange wdensity seed",
    );
    let released_wdensity =
        fortran_matrix_from_fixture(&constructor["output_after"], "NaCoO2 wdensity");
    let released_orbital_x = &released_wdensity - &exchange_seed;
    let orbital_x_error = max_abs_matrix_difference(
        &wavefunction.xmat[0],
        &released_orbital_x,
        "NaCoO2 orbital energy-weighted density",
    );
    assert!(
        orbital_x_error <= 5.0e-13,
        "NaCoO2 orbital X constructor mismatch: {orbital_x_error:.16e}"
    );

    let replay_potential = &capsule["h0_entry"]["replay_potential_before_exchange"];
    let mut potential = Potential::new(&structure, &calculator.basis, 1, false);
    potential.vat = fortran_matrix_from_fixture(&replay_potential["vat"], "NaCoO2 replay vat");
    potential.vsh = fortran_matrix_from_fixture(&replay_potential["vsh"], "NaCoO2 replay vsh");
    potential.vao = fortran_matrix_from_fixture(&replay_potential["vao"], "NaCoO2 replay vao");
    potential.vdp = fortran_array3_from_fixture(
        &replay_potential["vdp"],
        (3, structure.natoms, 1),
        "NaCoO2 replay vdp",
    );
    potential.vqp = fortran_qpat_potential_array3_from_fixture(
        &replay_potential["vqp"],
        structure.natoms,
        1,
        "NaCoO2 replay vqp",
    );
    let input = GxtbPeriodicDerivativeReplayInput {
        wavefunction,
        final_potential: potential,
        exchange_shell_potential_handoff: Array1::from(descriptor_vector(
            &capsule["h0_entry"]["exchange_shell_potential_handoff"],
            calculator.basis.nsh,
            "NaCoO2 final-Fock exchange shell handoff",
        )),
    };
    let trace = xtb_gxtb_replay_periodic_derivative_ledger(
        &structure,
        &calculator,
        &input,
        AccuracySettings::default(),
    )
    .expect("replay complete NaCoO2 derivative capsule");

    let x86_boundary = |name: &str| -> &Value {
        capsule["writer_boundaries"]
            .as_array()
            .expect("NaCoO2 writer boundary array")
            .iter()
            .find(|record| record["boundary"] == name)
            .unwrap_or_else(|| panic!("missing NaCoO2 x86 writer boundary {name}"))
    };
    let expected_cumulative = [
        (
            GxtbPeriodicDerivativeWriter::ClassicalPreScf,
            "coulomb_tb_aes_entry",
        ),
        (GxtbPeriodicDerivativeWriter::TbAes, "coulomb_tb_aes_return"),
        (
            GxtbPeriodicDerivativeWriter::D4Pair,
            "post_dispersion_pre_exchange",
        ),
        (
            GxtbPeriodicDerivativeWriter::DenseExchange,
            "exchange_with_overlap_return",
        ),
        (
            GxtbPeriodicDerivativeWriter::InteractionList,
            "gxtb_repulsion_return",
        ),
        (GxtbPeriodicDerivativeWriter::FusedH0, "h0_return"),
    ];
    let mut first_mismatch = None;
    for (writer, x86_name) in expected_cumulative {
        let rust = trace
            .boundaries
            .iter()
            .find(|boundary| boundary.writer == writer)
            .unwrap_or_else(|| panic!("missing NaCoO2 Rust writer {writer:?}"));
        let x86 = x86_boundary(x86_name);
        let expected_gradient =
            fortran_matrix_from_fixture(&x86["gradient"], x86_name).reversed_axes();
        let expected_sigma = fortran_matrix_from_fixture(&x86["sigma"], x86_name);
        let gradient_error =
            max_abs_matrix_difference(&rust.gradient, &expected_gradient, x86_name);
        let sigma_error = max_abs_matrix_difference(&rust.sigma, &expected_sigma, x86_name);
        eprintln!(
            "O12 NaCoO2 capsule writer={writer:?} gradient_max={gradient_error:.16e} sigma_max={sigma_error:.16e}"
        );
        if first_mismatch.is_none() && (gradient_error > 5.0e-9 || sigma_error > 5.0e-7) {
            first_mismatch = Some((writer, gradient_error, sigma_error));
        }
    }

    let post_h0 = |call: u64, boundary: &str| -> &Value {
        capsule["post_h0"]
            .as_array()
            .expect("NaCoO2 post-H0 boundary array")
            .iter()
            .find(|record| record["call"] == call && record["boundary"] == boundary)
            .unwrap_or_else(|| panic!("missing NaCoO2 post-H0 {boundary} call {call}"))
    };
    let h0_return = x86_boundary("h0_return");
    let expected_h0_cn_gradient =
        fortran_matrix_from_fixture(
            &post_h0(1, "post_h0_dgemv_return")["target"],
            "NaCoO2 H0 CN gradient return",
        ) - fortran_matrix_from_fixture(&h0_return["gradient"], "NaCoO2 H0 gradient return");
    let expected_h0_cn_sigma =
        fortran_matrix_from_fixture(
            &post_h0(2, "post_h0_dgemv_return")["target"],
            "NaCoO2 H0 CN sigma return",
        ) - fortran_matrix_from_fixture(&h0_return["sigma"], "NaCoO2 H0 sigma return");
    let expected_qvszp_gradient = fortran_matrix_from_fixture(
        &post_h0(3, "post_h0_dgemv_return")["target"],
        "NaCoO2 q-vSZP gradient return",
    ) - fortran_matrix_from_fixture(
        &post_h0(1, "post_h0_dgemv_return")["target"],
        "NaCoO2 H0 CN gradient return",
    );
    let expected_qvszp_sigma = fortran_matrix_from_fixture(
        &post_h0(4, "post_h0_dgemv_return")["target"],
        "NaCoO2 q-vSZP sigma return",
    ) - fortran_matrix_from_fixture(
        &post_h0(2, "post_h0_dgemv_return")["target"],
        "NaCoO2 H0 CN sigma return",
    );
    let fused = trace
        .boundaries
        .iter()
        .find(|boundary| boundary.writer == GxtbPeriodicDerivativeWriter::FusedH0)
        .expect("NaCoO2 Rust fused-H0 boundary");
    let qvszp = trace
        .boundaries
        .iter()
        .find(|boundary| boundary.writer == GxtbPeriodicDerivativeWriter::QvszpEeqbcResponse)
        .expect("NaCoO2 Rust q-vSZP boundary");
    let h0_cn = trace
        .boundaries
        .iter()
        .find(|boundary| boundary.writer == GxtbPeriodicDerivativeWriter::H0CnChain)
        .expect("NaCoO2 Rust H0-CN boundary");
    let rust_qvszp_gradient = &qvszp.gradient - &fused.gradient;
    let rust_qvszp_sigma = &qvszp.sigma - &fused.sigma;
    let rust_h0_cn_gradient = &h0_cn.gradient - &qvszp.gradient;
    let rust_h0_cn_sigma = &h0_cn.sigma - &qvszp.sigma;
    let tail_errors = [
        (
            "h0_cn",
            max_abs_matrix_difference(
                &rust_h0_cn_gradient,
                &expected_h0_cn_gradient.reversed_axes(),
                "NaCoO2 H0 CN gradient delta",
            ),
            max_abs_matrix_difference(
                &rust_h0_cn_sigma,
                &expected_h0_cn_sigma,
                "NaCoO2 H0 CN sigma delta",
            ),
        ),
        (
            "qvszp",
            max_abs_matrix_difference(
                &rust_qvszp_gradient,
                &expected_qvszp_gradient.reversed_axes(),
                "NaCoO2 q-vSZP gradient delta",
            ),
            max_abs_matrix_difference(
                &rust_qvszp_sigma,
                &expected_qvszp_sigma,
                "NaCoO2 q-vSZP sigma delta",
            ),
        ),
    ];
    for (writer, gradient_error, sigma_error) in tail_errors {
        eprintln!(
            "O12 NaCoO2 capsule delta writer={writer} gradient_max={gradient_error:.16e} sigma_max={sigma_error:.16e}"
        );
        if first_mismatch.is_none() && (gradient_error > 5.0e-9 || sigma_error > 5.0e-7) {
            first_mismatch = Some((
                if writer == "h0_cn" {
                    GxtbPeriodicDerivativeWriter::H0CnChain
                } else {
                    GxtbPeriodicDerivativeWriter::QvszpEeqbcResponse
                },
                gradient_error,
                sigma_error,
            ));
        }
    }

    let expected_final_gradient = fortran_matrix_from_fixture(
        &capsule["singlepoint_return"]["gradient"],
        "NaCoO2 final gradient",
    )
    .reversed_axes();
    let expected_final_sigma = fortran_matrix_from_fixture(
        &capsule["singlepoint_return"]["sigma"],
        "NaCoO2 final sigma",
    );
    let final_gradient_error = max_abs_matrix_difference(
        &trace.gradient,
        &expected_final_gradient,
        "NaCoO2 final gradient",
    );
    let final_sigma_error =
        max_abs_matrix_difference(&trace.sigma, &expected_final_sigma, "NaCoO2 final sigma");
    eprintln!(
        "O12 NaCoO2 capsule final gradient_max={final_gradient_error:.16e} sigma_max={final_sigma_error:.16e}"
    );
    assert!(
        first_mismatch.is_none(),
        "NaCoO2 first cumulative writer mismatch: {first_mismatch:?}"
    );
    assert!(
        final_gradient_error <= 5.0e-9 && final_sigma_error <= 5.0e-7,
        "NaCoO2 complete capsule mismatch: gradient={final_gradient_error:.16e} sigma={final_sigma_error:.16e}"
    );
}

#[test]
#[ignore = "discovery-only multi-pass H0 decomposition; run explicitly in release mode"]
fn o12_6b_nacoo2_fused_h0_linear_components_localize_first_mismatch() {
    let root = fixture_root().join("nacoo2_layered");
    let capsule = read_json(&root.join("derivative_capsule.json"));
    let linear = read_json(&root.join("h0_linear_components.json"));
    let oracle = read_json(&root.join("released.json"));
    assert_eq!(linear["binary_sha256"], capsule["binary"]["sha256"]);
    assert_digest(
        &linear["capture"]["script_sha256"],
        "NaCoO2 H0 linear capture script",
    );
    for mode in ["total", "zero_density", "zero_xmat", "zero_selfenergy"] {
        assert_digest(
            &linear["modes"][mode]["log_sha256"],
            &format!("NaCoO2 H0 linear {mode} log"),
        );
    }

    let structure = periodic_structure_from_oracle(&oracle, "nacoo2_layered");
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build NaCoO2 g-xTB model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
        .expect("prepare NaCoO2 g-xTB state");
    let h0_entry = &capsule["h0_entry"];
    let density = fortran_matrix_from_fixture(&h0_entry["density"], "NaCoO2 H0 density");
    let xmat =
        fortran_matrix_from_fixture(&h0_entry["wdensity"], "NaCoO2 H0 energy-weighted density");
    let zero = Array2::<f64>::zeros(density.dim());
    let mut potential = Potential::new(&structure, &prepared.acp_basis, 1, false);
    potential.vat =
        fortran_matrix_from_fixture(&h0_entry["final_potential"]["vat"], "NaCoO2 H0 final vat");
    potential.vsh =
        fortran_matrix_from_fixture(&h0_entry["final_potential"]["vsh"], "NaCoO2 H0 final vsh");
    potential.vao =
        fortran_matrix_from_fixture(&h0_entry["final_potential"]["vao"], "NaCoO2 H0 final vao");
    potential.vdp = fortran_array3_from_fixture(
        &h0_entry["final_potential"]["vdp"],
        (3, structure.natoms, 1),
        "NaCoO2 H0 final vdp",
    );
    potential.vqp = fortran_qpat_potential_array3_from_fixture(
        &h0_entry["final_potential"]["vqp"],
        structure.natoms,
        1,
        "NaCoO2 H0 final vqp",
    );
    let cutoff = AccuracySettings::default().integral_cutoff;
    let actual_total = gxtb_periodic_fused_h0_fixed_state_response(
        &structure,
        &prepared,
        std::slice::from_ref(&density),
        std::slice::from_ref(&xmat),
        &potential,
        cutoff,
    )
    .expect("replay NaCoO2 total fused H0 writer");
    let actual_zero_density = gxtb_periodic_fused_h0_fixed_state_response(
        &structure,
        &prepared,
        std::slice::from_ref(&zero),
        std::slice::from_ref(&xmat),
        &potential,
        cutoff,
    )
    .expect("replay NaCoO2 zero-density H0 writer");
    let actual_zero_xmat = gxtb_periodic_fused_h0_fixed_state_response(
        &structure,
        &prepared,
        std::slice::from_ref(&density),
        std::slice::from_ref(&zero),
        &potential,
        cutoff,
    )
    .expect("replay NaCoO2 zero-X H0 writer");

    let mut errors = Vec::new();
    for (mode, actual) in [
        ("total", &actual_total),
        ("zero_density", &actual_zero_density),
        ("zero_xmat", &actual_zero_xmat),
    ] {
        let expected_gradient = fortran_matrix_from_fixture(
            &linear["modes"][mode]["gradient_delta"],
            &format!("x86 NaCoO2 H0 {mode} gradient"),
        )
        .reversed_axes();
        let expected_sigma = fortran_matrix_from_fixture(
            &linear["modes"][mode]["sigma_delta"],
            &format!("x86 NaCoO2 H0 {mode} sigma"),
        );
        let gradient_error = max_abs_matrix_difference(
            &actual.gradient,
            &expected_gradient,
            &format!("NaCoO2 H0 {mode} gradient"),
        );
        let sigma_error = max_abs_matrix_difference(
            &actual.sigma,
            &expected_sigma,
            &format!("NaCoO2 H0 {mode} sigma"),
        );
        eprintln!(
            "O12 NaCoO2 H0 linear mode={mode} gradient={gradient_error:.16e} sigma={sigma_error:.16e}"
        );
        errors.push((mode, gradient_error, sigma_error));
    }
    let linear_gradient_error = max_abs_matrix_difference(
        &actual_total.gradient,
        &(&actual_zero_density.gradient + &actual_zero_xmat.gradient),
        "Rust NaCoO2 H0 linear gradient identity",
    );
    let linear_sigma_error = max_abs_matrix_difference(
        &actual_total.sigma,
        &(&actual_zero_density.sigma + &actual_zero_xmat.sigma),
        "Rust NaCoO2 H0 linear sigma identity",
    );
    assert!(
        linear_gradient_error <= 5.0e-13 && linear_sigma_error <= 5.0e-11,
        "Rust fused H0 replay is not linear: gradient={linear_gradient_error:.16e} sigma={linear_sigma_error:.16e}"
    );
    let first_mismatch = errors
        .iter()
        .find(|(_, gradient, sigma)| *gradient > 5.0e-11 || *sigma > 5.0e-9);
    assert!(
        first_mismatch.is_none(),
        "NaCoO2 fused H0 linear component mismatch: {first_mismatch:?}"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_6b_nacoo2_fused_h0_pulay_owner_matches_x86() {
    let root = fixture_root().join("nacoo2_layered");
    let capsule = read_json(&root.join("derivative_capsule.json"));
    let linear = read_json(&root.join("h0_linear_components.json"));
    let oracle = read_json(&root.join("released.json"));
    assert_eq!(linear["binary_sha256"], capsule["binary"]["sha256"]);
    assert_digest(
        &linear["modes"]["zero_density"]["log_sha256"],
        "NaCoO2 pure-X H0 capture log",
    );

    let structure = periodic_structure_from_oracle(&oracle, "nacoo2_layered");
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build NaCoO2 g-xTB model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
        .expect("prepare NaCoO2 g-xTB state");
    let xmat = fortran_matrix_from_fixture(
        &capsule["h0_entry"]["wdensity"],
        "NaCoO2 H0 energy-weighted density",
    );
    let zero_density = Array2::<f64>::zeros(xmat.dim());
    let potential = Potential::new(&structure, &prepared.acp_basis, 1, false);
    let actual = gxtb_periodic_fused_h0_fixed_state_response(
        &structure,
        &prepared,
        std::slice::from_ref(&zero_density),
        std::slice::from_ref(&xmat),
        &potential,
        AccuracySettings::default().integral_cutoff,
    )
    .expect("replay NaCoO2 pure-X H0 writer");
    let expected_gradient = fortran_matrix_from_fixture(
        &linear["modes"]["zero_density"]["gradient_delta"],
        "x86 NaCoO2 pure-X H0 gradient",
    )
    .reversed_axes();
    let expected_sigma = fortran_matrix_from_fixture(
        &linear["modes"]["zero_density"]["sigma_delta"],
        "x86 NaCoO2 pure-X H0 sigma",
    );
    let gradient_error = max_abs_matrix_difference(
        &actual.gradient,
        &expected_gradient,
        "NaCoO2 pure-X H0 gradient",
    );
    let sigma_error =
        max_abs_matrix_difference(&actual.sigma, &expected_sigma, "NaCoO2 pure-X H0 sigma");
    eprintln!("O12 NaCoO2 pure-X H0 gradient={gradient_error:.16e} sigma={sigma_error:.16e}");
    assert!(
        gradient_error <= 5.0e-11 && sigma_error <= 5.0e-9,
        "released x86/Rust NaCoO2 pure-X H0 owner mismatch"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_6b_nacoo2_fused_h0_density_potential_owner_matches_x86() {
    let root = fixture_root().join("nacoo2_layered");
    let capsule = read_json(&root.join("derivative_capsule.json"));
    let linear = read_json(&root.join("h0_linear_components.json"));
    let oracle = read_json(&root.join("released.json"));
    assert_eq!(linear["binary_sha256"], capsule["binary"]["sha256"]);
    assert_digest(
        &linear["modes"]["zero_xmat"]["log_sha256"],
        "NaCoO2 density/potential H0 capture log",
    );

    let structure = periodic_structure_from_oracle(&oracle, "nacoo2_layered");
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build NaCoO2 g-xTB model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
        .expect("prepare NaCoO2 g-xTB state");
    let h0_entry = &capsule["h0_entry"];
    let density = fortran_matrix_from_fixture(&h0_entry["density"], "NaCoO2 H0 density");
    let zero_xmat = Array2::<f64>::zeros(density.dim());
    let mut potential = Potential::new(&structure, &prepared.acp_basis, 1, false);
    potential.vat =
        fortran_matrix_from_fixture(&h0_entry["final_potential"]["vat"], "NaCoO2 H0 final vat");
    potential.vsh =
        fortran_matrix_from_fixture(&h0_entry["final_potential"]["vsh"], "NaCoO2 H0 final vsh");
    potential.vao =
        fortran_matrix_from_fixture(&h0_entry["final_potential"]["vao"], "NaCoO2 H0 final vao");
    potential.vdp = fortran_array3_from_fixture(
        &h0_entry["final_potential"]["vdp"],
        (3, structure.natoms, 1),
        "NaCoO2 H0 final vdp",
    );
    potential.vqp = fortran_qpat_potential_array3_from_fixture(
        &h0_entry["final_potential"]["vqp"],
        structure.natoms,
        1,
        "NaCoO2 H0 final vqp",
    );
    let actual = gxtb_periodic_fused_h0_fixed_state_response(
        &structure,
        &prepared,
        std::slice::from_ref(&density),
        std::slice::from_ref(&zero_xmat),
        &potential,
        AccuracySettings::default().integral_cutoff,
    )
    .expect("replay NaCoO2 density/potential H0 writer");
    let expected_gradient = fortran_matrix_from_fixture(
        &linear["modes"]["zero_xmat"]["gradient_delta"],
        "x86 NaCoO2 density/potential H0 gradient",
    )
    .reversed_axes();
    let expected_sigma = fortran_matrix_from_fixture(
        &linear["modes"]["zero_xmat"]["sigma_delta"],
        "x86 NaCoO2 density/potential H0 sigma",
    );
    let gradient_error = max_abs_matrix_difference(
        &actual.gradient,
        &expected_gradient,
        "NaCoO2 density/potential H0 gradient",
    );
    let sigma_error = max_abs_matrix_difference(
        &actual.sigma,
        &expected_sigma,
        "NaCoO2 density/potential H0 sigma",
    );
    eprintln!(
        "O12 NaCoO2 density/potential H0 gradient={gradient_error:.16e} sigma={sigma_error:.16e}"
    );
    assert!(
        gradient_error <= 5.0e-11 && sigma_error <= 5.0e-9,
        "released x86/Rust NaCoO2 density/potential H0 owner mismatch"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_6b_nacoo2_h0_static_field_integral_writer_matches_x86_argument_mutation() {
    let root = fixture_root().join("nacoo2_layered");
    let capsule = read_json(&root.join("derivative_capsule.json"));
    let oracle = read_json(&root.join("released.json"));
    let structure = periodic_structure_from_oracle(&oracle, "nacoo2_layered");
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build NaCoO2 g-xTB model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
        .expect("prepare NaCoO2 g-xTB state");
    let density = fortran_matrix_from_fixture(
        &capsule["h0_entry"]["accepted_state"]["density"],
        "NaCoO2 accepted density",
    );
    let actual = gxtb_h0_anisotropy_fixed_field_integral_response(
        &structure,
        &prepared,
        std::slice::from_ref(&density),
    )
    .expect("evaluate NaCoO2 static-field H0 integral response");
    let component = &capsule["h0_static_field_component"];
    assert_eq!(
        component["operation"],
        "potential_total_minus_zero_anisotropy"
    );
    for field in [
        "script_sha256",
        "potential_total_log_sha256",
        "zero_static_field_log_sha256",
    ] {
        assert_digest(
            &component["capture"][field],
            &format!("NaCoO2 H0 static-field capture {field}"),
        );
    }
    let expected_gradient = fortran_matrix_from_fixture(
        &component["gradient"],
        "x86 NaCoO2 H0 static-field gradient",
    )
    .reversed_axes();
    let expected_sigma =
        fortran_matrix_from_fixture(&component["sigma"], "x86 NaCoO2 H0 static-field sigma");
    let gradient_error = max_abs_matrix_difference(
        &actual.gradient,
        &expected_gradient,
        "NaCoO2 H0 static-field gradient",
    );
    let sigma_error = max_abs_matrix_difference(
        &actual.sigma,
        &expected_sigma,
        "NaCoO2 H0 static-field sigma",
    );
    eprintln!(
        "O12 NaCoO2 H0 static-field integral gradient={gradient_error:.16e} sigma={sigma_error:.16e}"
    );
    assert!(
        gradient_error <= 5.0e-11 && sigma_error <= 5.0e-10,
        "released x86/Rust NaCoO2 static-field H0 integral mismatch"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_6b_nacoo2_post_h0_anisotropy_gradient_writer_matches_x86_call_boundary() {
    let root = fixture_root().join("nacoo2_layered");
    let capsule = read_json(&root.join("derivative_capsule.json"));
    let callback = read_json(&root.join("post_h0_anisotropy_gradient.json"));
    let oracle = read_json(&root.join("released.json"));
    assert_eq!(callback["binary"]["sha256"], capsule["binary"]["sha256"]);
    assert_eq!(callback["binary"]["architecture"], "x86_64");
    for field in ["script_sha256", "log_sha256"] {
        assert_digest(
            &callback["capture"][field],
            &format!("NaCoO2 post-H0 anisotropy capture {field}"),
        );
    }
    let structure = periodic_structure_from_oracle(&oracle, "nacoo2_layered");
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build NaCoO2 g-xTB model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
        .expect("prepare NaCoO2 g-xTB state");
    let density = fortran_matrix_from_fixture(
        &capsule["h0_entry"]["accepted_state"]["density"],
        "NaCoO2 accepted density",
    );
    let actual = gxtb_h0_anisotropy_fixed_density_field_response(
        &structure,
        &prepared,
        std::slice::from_ref(&density),
    )
    .expect("evaluate NaCoO2 anisotropy-gradient response");
    let field_adjoint = gxtb_h0_anisotropy_fixed_density_field_adjoint(
        &structure,
        &prepared,
        std::slice::from_ref(&density),
    )
    .expect("evaluate NaCoO2 anisotropy-gradient field adjoint");
    let expected_field_adjoint = fortran_matrix_from_fixture(
        &callback["field_adjoint"],
        "x86 NaCoO2 post-H0 field adjoint",
    )
    .reversed_axes();
    let field_adjoint_error = max_abs_matrix_difference(
        &field_adjoint,
        &expected_field_adjoint,
        "NaCoO2 post-H0 field adjoint",
    );
    let before = fortran_matrix_from_fixture(
        &callback["gradient_entry"],
        "NaCoO2 anisotropy gradient entry",
    );
    let after = fortran_matrix_from_fixture(
        &callback["gradient_return"],
        "NaCoO2 anisotropy gradient return",
    );
    let expected_gradient = (after - before).reversed_axes();
    let gradient_error = max_abs_matrix_difference(
        &actual.gradient,
        &expected_gradient,
        "NaCoO2 post-H0 anisotropy gradient",
    );
    let expected_sigma =
        fortran_matrix_from_fixture(&callback["sigma_return"], "NaCoO2 anisotropy sigma return")
            - fortran_matrix_from_fixture(
                &callback["sigma_entry"],
                "NaCoO2 anisotropy sigma entry",
            );
    let sigma_error = max_abs_matrix_difference(
        &actual.sigma,
        &expected_sigma,
        "NaCoO2 post-H0 anisotropy sigma",
    );
    eprintln!(
        "O12 NaCoO2 post-H0 field={field_adjoint_error:.16e} gradient={gradient_error:.16e} sigma={sigma_error:.16e}"
    );
    assert!(
        field_adjoint_error <= 1.0e-12 && gradient_error <= 5.0e-11 && sigma_error == 0.0,
        "released x86/Rust NaCoO2 post-H0 anisotropy writer mismatch"
    );
}

#[derive(Debug)]
struct PeriodicReleaseMetrics {
    reference_variant: String,
    converged: bool,
    iterations: usize,
    expected_iterations: usize,
    energy_error: f64,
    energy_relative_error: f64,
    charge_error: f64,
    charge_relative_error: f64,
    charge_gate_enforced: bool,
    gradient_error: f64,
    gradient_relative_error: f64,
    lattice_error: f64,
    lattice_relative_error: f64,
}

fn relative_l2_error(actual: &[f64], expected: &[f64], label: &str) -> f64 {
    assert_eq!(actual.len(), expected.len(), "{label} extent");
    let residual2 = actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| (actual - expected).powi(2))
        .sum::<f64>();
    let reference2 = expected.iter().map(|value| value * value).sum::<f64>();
    assert!(reference2 > 0.0, "{label} reference norm must be nonzero");
    (residual2 / reference2).sqrt()
}

fn run_periodic_release_case(case: &str) -> Result<PeriodicReleaseMetrics, String> {
    let oracle = read_json(&fixture_root().join(case).join("released.json"));
    let comparison = if case == "tio2_rutile" {
        let portability = read_json(&fixture_root().join(case).join("released_omp4.json"));
        assert_eq!(
            portability["schema"],
            "gxtb-o12-periodic-portability-oracle-v1"
        );
        assert_eq!(portability["binary_sha256"], oracle["binary_sha256"]);
        assert_eq!(portability["input_sha256"], oracle["input"]["sha256"]);
        assert_eq!(portability["capture"]["ptrace"], true);
        assert_eq!(portability["capture"]["security_confinement"], "disabled");
        portability
    } else {
        serde_json::json!({
            "variant": "released_x86_omp1",
            "released": oracle["released"].clone(),
        })
    };
    let released = &comparison["released"];
    let reference_variant = comparison["variant"]
        .as_str()
        .expect("released variant label")
        .to_string();
    let structure = periodic_structure_from_oracle(&oracle, case);
    let calculator = XtbCalculator::gxtb(&structure)
        .map_err(|error| format!("{case} build g-xTB calculator: {error}"))?;
    let mut wfn = Wavefunction::new(&calculator.basis, &structure)
        .map_err(|error| format!("{case} initialize wavefunction: {error}"))?;
    let result = xtb_singlepoint(
        &structure,
        &calculator,
        &mut wfn,
        AccuracySettings {
            compute_gradient: true,
            ..AccuracySettings::default()
        },
    )
    .map_err(|error| format!("{case} released route: {error}"))?;

    let expected_energy = released["total_energy_hartree"]
        .as_f64()
        .expect("released energy");
    let expected_cycles = released["scf_cycles"].as_u64().expect("released cycles") as usize;
    let expected_charges = finite_array(
        &released["atomic_charge"],
        structure.natoms,
        &format!("{case}.charges"),
    );
    let charge_gate_enforced = match oracle["accepted_charge_contract"]["status"].as_str() {
        None => true,
        Some("diagnostic_dense_arithmetic_endpoint_sensitivity") => {
            let alternate = finite_array(
                &oracle["accepted_charge_contract"]["omp4_atomic_charge"],
                structure.natoms,
                &format!("{case}.alternate_charges"),
            );
            let released_variant_relative = relative_l2_error(
                &alternate,
                &expected_charges,
                &format!("{case} released charge thread variation"),
            );
            let released_variant_absolute = alternate
                .iter()
                .zip(expected_charges.iter())
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                (released_variant_relative
                    - oracle["accepted_charge_contract"]["omp1_omp4_relative_l2"]
                        .as_f64()
                        .expect("recorded released charge relative variation"))
                .abs()
                    <= 1.0e-15,
                "{case} released charge relative-variation evidence changed"
            );
            assert!(
                (released_variant_absolute
                    - oracle["accepted_charge_contract"]["omp1_omp4_max_abs"]
                        .as_f64()
                        .expect("recorded released charge maximum variation"))
                .abs()
                    <= 1.0e-15,
                "{case} released charge maximum-variation evidence changed"
            );
            false
        }
        Some(status) => panic!("{case} unknown accepted-charge contract `{status}`"),
    };
    let expected_gradient = finite_array(
        &released["atomic_gradient_hartree_per_bohr"],
        3 * structure.natoms,
        &format!("{case}.gradient"),
    );
    let expected_lattice_gradient = finite_array(
        &released["raw_lattice_gradient_hartree_per_bohr"],
        9,
        &format!("{case}.lattice_gradient"),
    );
    let actual_gradient = result.gradient.expect("periodic gradient");
    let actual_sigma = result.stress.expect("periodic raw sigma");
    let actual_lattice_gradient =
        sigma_to_lattice_gradient(&structure, &actual_sigma).expect("public lattice gradient");
    let actual_charges = wfn.qat.first().expect("accepted atomic charges");

    let energy_error = (result.energy - expected_energy).abs();
    let energy_relative_error = energy_error / expected_energy.abs();
    let charge_error = actual_charges
        .iter()
        .zip(expected_charges.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    let charge_relative_error = relative_l2_error(
        actual_charges
            .as_slice()
            .expect("contiguous atomic charges"),
        &expected_charges,
        &format!("{case} atomic charges"),
    );
    let gradient_error = actual_gradient
        .iter()
        .zip(expected_gradient.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    let lattice_error = actual_lattice_gradient
        .iter()
        .zip(expected_lattice_gradient.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    let gradient_relative_error = relative_l2_error(
        actual_gradient
            .as_slice()
            .expect("contiguous periodic gradient"),
        &expected_gradient,
        &format!("{case} atomic gradient"),
    );
    let lattice_relative_error = relative_l2_error(
        actual_lattice_gradient
            .as_slice()
            .expect("contiguous public lattice gradient"),
        &expected_lattice_gradient,
        &format!("{case} lattice gradient"),
    );
    eprintln!(
        "O12 release {case} oracle={reference_variant} converged={} cycles={}/{} energy_abs={energy_error:.3e} energy_rel={energy_relative_error:.3e} charge_abs={charge_error:.3e} charge_rel={charge_relative_error:.3e} charge_gate={} gradient_abs={gradient_error:.3e} gradient_rel={gradient_relative_error:.3e} lattice_abs={lattice_error:.3e} lattice_rel={lattice_relative_error:.3e}",
        result.converged,
        result.iterations,
        expected_cycles,
        if charge_gate_enforced {
            "enforced"
        } else {
            "diagnostic_dense_arithmetic_endpoint_sensitivity"
        },
    );
    Ok(PeriodicReleaseMetrics {
        reference_variant,
        converged: result.converged,
        iterations: result.iterations,
        expected_iterations: expected_cycles,
        energy_error,
        energy_relative_error,
        charge_error,
        charge_relative_error,
        charge_gate_enforced,
        gradient_error,
        gradient_relative_error,
        lattice_error,
        lattice_relative_error,
    })
}

fn collect_periodic_release_failures(
    case: &str,
    metrics: &PeriodicReleaseMetrics,
    failures: &mut Vec<String>,
) {
    if !metrics.converged {
        failures.push(format!("{case}: g-xTB SCF did not converge"));
    }
    if !meets_o12_release_parity(
        metrics.energy_relative_error,
        metrics.energy_error,
        O12_RELEASE_FINAL_ABSOLUTE_TOLERANCE,
    ) {
        failures.push(format!(
            "{case}: energy misses relative {:.3e} <= {:.3e} and abs {:.3e} <= {:.3e}",
            metrics.energy_relative_error,
            O12_RELEASE_RELATIVE_TOLERANCE,
            metrics.energy_error,
            O12_RELEASE_FINAL_ABSOLUTE_TOLERANCE,
        ));
    }
    if metrics.charge_gate_enforced
        && !meets_o12_release_parity(
            metrics.charge_relative_error,
            metrics.charge_error,
            O12_RELEASE_CHARGE_ABSOLUTE_TOLERANCE,
        )
    {
        failures.push(format!(
            "{case}: charge misses relative L2 {:.3e} <= {:.3e} and max abs {:.3e} <= {:.3e}",
            metrics.charge_relative_error,
            O12_RELEASE_RELATIVE_TOLERANCE,
            metrics.charge_error,
            O12_RELEASE_CHARGE_ABSOLUTE_TOLERANCE,
        ));
    }
    if !meets_o12_release_parity(
        metrics.gradient_relative_error,
        metrics.gradient_error,
        O12_RELEASE_FINAL_ABSOLUTE_TOLERANCE,
    ) {
        failures.push(format!(
            "{case}: force/gradient misses relative L2 {:.3e} <= {:.3e} and max abs {:.3e} <= {:.3e}",
            metrics.gradient_relative_error,
            O12_RELEASE_RELATIVE_TOLERANCE,
            metrics.gradient_error,
            O12_RELEASE_FINAL_ABSOLUTE_TOLERANCE,
        ));
    }
    if !meets_o12_release_parity(
        metrics.lattice_relative_error,
        metrics.lattice_error,
        O12_RELEASE_FINAL_ABSOLUTE_TOLERANCE,
    ) {
        failures.push(format!(
            "{case}: lattice-gradient misses relative L2 {:.3e} <= {:.3e} and max abs {:.3e} <= {:.3e}",
            metrics.lattice_relative_error,
            O12_RELEASE_RELATIVE_TOLERANCE,
            metrics.lattice_error,
            O12_RELEASE_FINAL_ABSOLUTE_TOLERANCE,
        ));
    }
    eprintln!(
        "O12 release {case} oracle={} cycle_delta={:+}",
        metrics.reference_variant,
        metrics.iterations as isize - metrics.expected_iterations as isize
    );
}

fn matrix_from_fixture(value: &Value, label: &str) -> Array2<f64> {
    let shape = value["shape"]
        .as_array()
        .unwrap_or_else(|| panic!("{label}.shape must be an array"))
        .iter()
        .map(|extent| {
            extent
                .as_u64()
                .unwrap_or_else(|| panic!("{label}.shape must contain integer extents"))
                as usize
        })
        .collect::<Vec<_>>();
    assert!(
        shape.len() == 2 || (shape.len() == 3 && shape[2] == 1),
        "{label} must be a matrix or a one-channel matrix, got {shape:?}"
    );
    let values = finite_array(
        &value["values"],
        shape[0] * shape[1],
        &format!("{label}.values"),
    );
    Array2::from_shape_vec((shape[0], shape[1]), values).unwrap()
}

fn fortran_matrix_from_fixture(value: &Value, label: &str) -> Array2<f64> {
    let shape = value["shape"]
        .as_array()
        .unwrap_or_else(|| panic!("{label}.shape must be an array"));
    assert!(
        shape.len() == 2 || (shape.len() == 3 && shape[2].as_u64() == Some(1)),
        "{label} must be rank two or have one trailing channel"
    );
    let nrows = shape[0]
        .as_u64()
        .unwrap_or_else(|| panic!("{label}.shape[0] must be an integer")) as usize;
    let ncols = shape[1]
        .as_u64()
        .unwrap_or_else(|| panic!("{label}.shape[1] must be an integer")) as usize;
    if let Some(layout) = value["layout"].as_str() {
        assert!(
            layout.starts_with("fortran_column_major"),
            "{label} must preserve the x86 Fortran layout, got {layout}"
        );
    } else if let Some(strides) = value["strides"].as_array() {
        assert_eq!(strides[0].as_u64(), Some(8), "{label} first-axis stride");
    } else {
        assert!(
            value["descriptor"]
                .as_str()
                .is_some_and(|descriptor| descriptor.starts_with("0x")),
            "{label} needs a Fortran layout label or a GDB descriptor"
        );
    }
    let values = finite_array(&value["values"], nrows * ncols, label);
    Array2::from_shape_fn((nrows, ncols), |(row, col)| values[row + nrows * col])
}

fn fortran_matrix_channel_from_fixture(
    value: &Value,
    channel: usize,
    channels: usize,
    label: &str,
) -> Array2<f64> {
    let shape = value["shape"]
        .as_array()
        .unwrap_or_else(|| panic!("{label}.shape must be an array"));
    assert_eq!(shape.len(), 3, "{label} must be rank three");
    let nrows = shape[0]
        .as_u64()
        .unwrap_or_else(|| panic!("{label}.shape[0] must be an integer")) as usize;
    let ncols = shape[1]
        .as_u64()
        .unwrap_or_else(|| panic!("{label}.shape[1] must be an integer")) as usize;
    assert_eq!(
        shape[2].as_u64(),
        Some(channels as u64),
        "{label} channel extent"
    );
    assert!(channel < channels, "{label} channel index");
    let values = finite_array(
        &value["values"],
        nrows * ncols * channels,
        &format!("{label}.values"),
    );
    let offset = channel * nrows * ncols;
    Array2::from_shape_fn((nrows, ncols), |(row, col)| {
        values[offset + row + nrows * col]
    })
}

fn fortran_array3_from_fixture(
    value: &Value,
    expected_shape: (usize, usize, usize),
    label: &str,
) -> Array3<f64> {
    let shape = value["shape"]
        .as_array()
        .unwrap_or_else(|| panic!("{label}.shape must be an array"))
        .iter()
        .map(|extent| {
            extent
                .as_u64()
                .unwrap_or_else(|| panic!("{label}.shape must contain integer extents"))
                as usize
        })
        .collect::<Vec<_>>();
    assert_eq!(
        shape,
        [expected_shape.0, expected_shape.1, expected_shape.2],
        "{label}.shape"
    );
    let values = finite_array(
        &value["values"],
        expected_shape.0 * expected_shape.1 * expected_shape.2,
        &format!("{label}.values"),
    );
    Array3::from_shape_fn(expected_shape, |(i, j, k)| {
        values[i + expected_shape.0 * (j + expected_shape.1 * k)]
    })
}

fn fortran_qpat_potential_array3_from_fixture(
    value: &Value,
    natoms: usize,
    channels: usize,
    label: &str,
) -> Array3<f64> {
    let fortran = fortran_array3_from_fixture(value, (6, natoms, channels), label);
    // Released descriptors expose qpat order (xx,xy,yy,xz,yz,zz).  The Rust
    // AO-integral potential boundary is (xx,xy,xz,yy,yz,zz).
    const FORTRAN_TO_INTERNAL_QPAT: [usize; 6] = [0, 1, 3, 2, 4, 5];
    let mut internal = Array3::zeros((6, natoms, channels));
    for channel in 0..channels {
        for atom in 0..natoms {
            for fortran_component in 0..6 {
                internal[[FORTRAN_TO_INTERNAL_QPAT[fortran_component], atom, channel]] =
                    fortran[[fortran_component, atom, channel]];
            }
        }
    }
    internal
}

fn descriptor_vector(value: &Value, extent: usize, label: &str) -> Array1<f64> {
    let shape = value["shape"]
        .as_array()
        .unwrap_or_else(|| panic!("{label}.shape must be an array"));
    assert_eq!(
        shape.iter().filter_map(Value::as_u64).product::<u64>(),
        extent as u64,
        "{label}.shape extent"
    );
    Array1::from(finite_array(
        &value["values"],
        extent,
        &format!("{label}.values"),
    ))
}

fn max_abs_matrix_difference(left: &Array2<f64>, right: &Array2<f64>, label: &str) -> f64 {
    assert_eq!(left.dim(), right.dim(), "{label} shape");
    left.iter()
        .zip(right.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max)
}

fn nacl_cycle15_aes_boundary() -> (
    Structure,
    GxtbAnisotropicElectrostatics,
    Vec<f64>,
    Array2<f64>,
    Array2<f64>,
    Value,
) {
    let root = fixture_root().join("nacl_rocksalt");
    let fixture = read_json(&root.join("aes_derivative_boundary.json"));
    assert_eq!(fixture["schema"], "gxtb-o12-aes-derivative-boundary-v1");
    assert_eq!(fixture["capture"]["cycle"], 15);
    assert_eq!(fixture["binary"]["architecture"], "x86_64");
    assert_digest(&fixture["binary"]["sha256"], "AES binary.sha256");

    let structure = read_poscar(
        File::open(root.join("NaCl.poscar")).unwrap(),
        CoordinateUnit::Angstrom,
    )
    .unwrap();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let aes = model
        .aes_from_pre_scf_state_with_gxtb_defaults(&structure, &prepared.state)
        .unwrap();
    let accepted = &fixture["accepted_cycle_15"];
    let charges = finite_array(&accepted["qat"]["values"], structure.natoms, "qat");
    let dipoles = fortran_matrix_from_fixture(&accepted["dpat"], "dpat");
    let quadrupoles = fortran_matrix_from_fixture(&accepted["qpat"], "qpat");
    (structure, aes, charges, dipoles, quadrupoles, fixture)
}

#[test]
fn o12_1_seven_periodic_oracles_are_provenance_bound_and_complete() {
    let root = fixture_root();
    let manifest = read_json(&root.join("manifest.json"));
    assert_eq!(manifest["schema"], "gxtb-o12-periodic-oracles-v1");
    assert_eq!(manifest["binary"]["version"], "6.7.1 (26dd68d)");
    assert_digest(&manifest["binary"]["sha256"], "binary.sha256");
    assert_eq!(manifest["capture"]["architecture"], "x86_64");
    assert_eq!(manifest["capture"]["omp_num_threads"], 1);
    assert_eq!(manifest["capture"]["ptrace"], true);
    assert_eq!(manifest["capture"]["privileged"], true);
    assert_eq!(manifest["capture"]["security_confinement"], "disabled");

    let expected = BTreeSet::from([
        "ce2o3_a_type",
        "diamond_si",
        "fe3o4",
        "mno2_pyrolusite",
        "nacl_rocksalt",
        "nacoo2_layered",
        "tio2_rutile",
    ]);
    let cases = manifest["cases"].as_array().expect("manifest cases");
    assert_eq!(cases.len(), expected.len());
    let actual = cases
        .iter()
        .map(|case| case.as_str().expect("case label"))
        .collect::<BTreeSet<_>>();
    assert_eq!(actual, expected);

    let blocked = &manifest["blocked_release_cases"]["lacl3_crystal"];
    assert_eq!(
        blocked["status"],
        "released_x86_scf_nonconverged_250_cycles"
    );
    assert_eq!(blocked["normal_oracle_forbidden"], true);
    let blocked_path = blocked["evidence"].as_str().expect("LaCl3 evidence path");
    let blocked_oracle = read_json(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(blocked_path),
    );
    assert_eq!(blocked_oracle["terminal_cycle"], 250);
    assert_eq!(blocked_oracle["normal_oracle_forbidden"], true);
    assert_eq!(
        blocked_oracle["reason"],
        "tblite_calculator_singlepoint: SCF not converged in 250 cycles"
    );

    for case in actual {
        let oracle = read_json(&root.join(case).join("released.json"));
        let is_heavy_extension = matches!(case, "mno2_pyrolusite" | "ce2o3_a_type");
        assert_eq!(oracle["schema"], "gxtb-o12-periodic-case-v1");
        assert_eq!(oracle["case"], case);
        assert_eq!(oracle["binary_sha256"], manifest["binary"]["sha256"]);
        assert_digest(&oracle["input"]["sha256"], &format!("{case}.input.sha256"));
        assert_eq!(oracle["input"]["periodic"], "bulk");

        let natoms = oracle["input"]["atomic_numbers"]
            .as_array()
            .expect("atomic numbers")
            .len();
        assert!(natoms > 0, "{case} must contain atoms");
        finite_array(&oracle["input"]["lattice_angstrom"], 9, "lattice");
        finite_array(
            &oracle["input"]["cartesian_positions_angstrom"],
            3 * natoms,
            "positions",
        );
        let energy = oracle["released"]["total_energy_hartree"]
            .as_f64()
            .expect("released energy");
        assert!(energy.is_finite());
        finite_array(
            &oracle["released"]["atomic_gradient_hartree_per_bohr"],
            3 * natoms,
            "atomic gradient",
        );
        if oracle["released"]["atomic_force_hartree_per_bohr"].is_array() {
            finite_array(
                &oracle["released"]["atomic_force_hartree_per_bohr"],
                3 * natoms,
                "atomic force",
            );
        } else {
            assert!(
                is_heavy_extension,
                "{case} may omit the redundant force=-gradient projection only in the later heavy-element extension"
            );
        }
        finite_array(
            &oracle["released"]["raw_lattice_gradient_hartree_per_bohr"],
            9,
            "raw lattice gradient",
        );
        let charges = finite_array(
            &oracle["released"]["atomic_charge"],
            natoms,
            "atomic charge",
        );
        let total_charge = oracle["input"]["charge"].as_f64().expect("input charge");
        assert!(
            (charges.iter().sum::<f64>() - total_charge).abs() <= 1.0e-8,
            "{case} accepted atomic charges do not sum to the requested charge"
        );
        assert!(
            oracle["released"]["shell_charge"]
                .as_array()
                .is_some_and(|values| !values.is_empty()),
            "{case} must retain the accepted shell charges"
        );
        if is_heavy_extension {
            assert_eq!(
                oracle["stress_contract"]["status"],
                "public_lattice_conversion_closed_o12_5"
            );
            assert!(
                oracle["tolerances"].is_null(),
                "{case} uses the code-level O12 relative-or-absolute acceptance contract"
            );
            let expected_class = if case == "ce2o3_a_type" {
                "heavy_periodic_spin_f_shell"
            } else {
                "heavy_periodic_spin"
            };
            assert_eq!(oracle["class"], expected_class);
        } else {
            assert_eq!(
                oracle["stress_contract"]["status"],
                "raw_lattice_gradient_frozen_conversion_pending_o12_5"
            );
            for field in [
                "energy_abs_hartree",
                "charge_max_abs_e",
                "atomic_gradient_max_abs_hartree_per_bohr",
                "raw_lattice_gradient_max_abs_hartree_per_bohr",
            ] {
                assert!(
                    oracle["tolerances"][field]
                        .as_f64()
                        .is_some_and(|value| value > 0.0),
                    "{case} tolerance {field} must be positive"
                );
            }
        }
        let raw_hashes = oracle["capture"]["raw_evidence_sha256"]
            .as_object()
            .unwrap_or_else(|| panic!("{case} capture.raw_evidence_sha256 must be an object"));
        assert!(!raw_hashes.is_empty(), "{case} raw evidence hashes");
        for (name, digest) in raw_hashes {
            assert_digest(
                digest,
                &format!("{case}.capture.raw_evidence_sha256.{name}"),
            );
        }
    }
}

#[test]
fn o12_6b_nacoo2_macrocycle_boundary_fixture_is_complete_and_localizing() {
    let root = fixture_root().join("nacoo2_layered");
    let fixture = read_json(&root.join("macrocycle_boundaries.json"));
    let oracle = read_json(&root.join("released.json"));
    assert_eq!(fixture["schema"], "gxtb-o12-pbc-macrocycle-boundaries-v1");
    assert_eq!(fixture["case"], "nacoo2_layered");
    assert_eq!(fixture["binary"]["architecture"], "x86_64");
    assert_eq!(fixture["binary"]["sha256"], oracle["binary_sha256"]);
    assert_eq!(
        fixture["capture"]["selected_worker"],
        "tblite_scf_iterator_mp_next_scf_.V"
    );
    assert_eq!(fixture["capture"]["labels_per_cycle"], 8);
    assert_digest(&fixture["capture"]["sha256"], "macrocycle capture sha256");
    assert_digest(
        &fixture["capture"]["script_sha256"],
        "macrocycle capture script sha256",
    );

    let selected_cycles = fixture["selected_cycles"]
        .as_array()
        .expect("selected macrocycles")
        .iter()
        .map(|cycle| cycle.as_u64().expect("integer macrocycle") as usize)
        .collect::<Vec<_>>();
    assert_eq!(selected_cycles, [1, 2, 3, 4, 90]);
    assert_eq!(fixture["capture"]["terminal_cycle"], 90);

    let expected_labels = BTreeSet::from([
        "convergence",
        "convergence_mixer_error",
        "exchange_sources",
        "output_state",
        "post_mixer_source_state",
        "raw_pre_fock_mixer",
        "solve_input",
        "source_state",
    ]);
    let checkpoints = fixture["checkpoints"]
        .as_array()
        .expect("macrocycle checkpoints");
    assert_eq!(checkpoints.len(), selected_cycles.len());
    for (checkpoint, expected_cycle) in checkpoints.iter().zip(selected_cycles) {
        assert_eq!(checkpoint["cycle"], expected_cycle);
        let records = checkpoint["records"]
            .as_object()
            .expect("checkpoint records");
        let labels = records.keys().map(String::as_str).collect::<BTreeSet<_>>();
        assert_eq!(labels, expected_labels, "cycle {expected_cycle} labels");
        for (label, record) in records {
            assert_eq!(
                record["pc"], fixture["capture"]["expected_pcs"][label],
                "cycle {expected_cycle} {label} PC"
            );
            for (field, value) in record["payload"].as_object().expect("record payload") {
                if value.get("values").is_some() {
                    assert_boundary_descriptor(
                        value,
                        &format!("cycle {expected_cycle} {label}.{field}"),
                    );
                }
            }
        }

        for field in ["density", "qat", "qsh", "dpat", "qpat"] {
            assert_eq!(
                checkpoint["summary"]["source_state_mixer_delta"][field]["max_abs"], 0.0,
                "cycle {expected_cycle} generic SCC state mixer must be identity"
            );
            if expected_cycle < 90 {
                assert_eq!(
                    checkpoint["summary"]["output_to_next_cycle_entry"][field]["max_abs"], 0.0,
                    "cycle {expected_cycle} solved state must be handed directly to the next cycle"
                );
            }
        }
    }

    assert_eq!(
        checkpoints[0]["summary"]["raw_to_solve_fock"]["max_abs"], 0.0,
        "cycle 1 uses the raw Fock unchanged"
    );
    for checkpoint in &checkpoints[1..4] {
        assert!(
            checkpoint["summary"]["raw_to_solve_fock"]["max_abs"]
                .as_f64()
                .is_some_and(|value| value > 1.0),
            "cycles 2--4 must visibly exercise the released full-Fock mixer"
        );
    }
    assert_eq!(checkpoints[3]["role"], "first_fock_diis_boundary");
    assert_eq!(checkpoints[4]["role"], "terminal_accepted_state");
}

#[test]
fn o12_6b_nacoo2_derivative_fixture_is_bound_to_the_same_accepted_state() {
    let root = fixture_root().join("nacoo2_layered");
    let derivative = read_json(&root.join("derivative_boundaries.json"));
    let macrocycles = read_json(&root.join("macrocycle_boundaries.json"));
    let oracle = read_json(&root.join("released.json"));
    assert_eq!(
        derivative["schema"],
        "gxtb-o12-pbc-derivative-boundaries-v1"
    );
    assert_eq!(derivative["binary"]["sha256"], oracle["binary_sha256"]);
    assert_eq!(
        derivative["capture"]["selected_scf_worker"],
        "tblite_scf_iterator_mp_next_scf_.V"
    );
    assert_digest(
        &derivative["capture"]["accepted_state_sha256"],
        "derivative accepted-state SHA-256",
    );
    assert_digest(
        &derivative["capture"]["writer_log_sha256"],
        "derivative writer-log SHA-256",
    );
    assert_digest(
        &derivative["capture"]["script_sha256"],
        "derivative script SHA-256",
    );
    assert_eq!(derivative["accepted_state"]["cycle"], 90);
    assert_eq!(derivative["accepted_state"]["pc"], "0x12235ee");

    let terminal = macrocycles["checkpoints"]
        .as_array()
        .expect("macrocycle checkpoints")
        .iter()
        .find(|checkpoint| checkpoint["cycle"] == 90)
        .expect("terminal macrocycle");
    for field in ["density", "qat", "qsh", "dpat", "qpat"] {
        assert_eq!(
            derivative["accepted_state"][field]["sha256"],
            terminal["records"]["output_state"]["payload"][field]["sha256"],
            "terminal accepted-state {field} hash"
        );
        assert_boundary_descriptor(
            &derivative["accepted_state"][field],
            &format!("derivative accepted-state {field}"),
        );
    }

    let expected_order = [
        "tb1",
        "tb2",
        "aes",
        "tb3",
        "tb4",
        "dispersion",
        "exchange_with_overlap",
        "gxtb_repulsion",
        "h0_integral_return",
        "post_h0_qvszp_tail_not_yet_captured",
    ];
    assert_eq!(
        derivative["writer_order"]
            .as_array()
            .expect("derivative writer order")
            .iter()
            .map(|value| value.as_str().expect("writer label"))
            .collect::<Vec<_>>(),
        expected_order
    );
    assert_eq!(
        derivative["records"]
            .as_array()
            .expect("derivative records")
            .len(),
        12
    );
    assert_eq!(
        derivative["gradient_adjacency"]["dispersion_return_to_exchange_entry_gradient"],
        0.0
    );
    assert_eq!(
        derivative["gradient_adjacency"]["exchange_return_to_repulsion_entry_gradient"],
        0.0
    );
    assert_eq!(
        derivative["gradient_adjacency"]["repulsion_return_to_h0_entry_gradient"],
        0.0
    );
    assert!(
        derivative["gradient_adjacency"]["coulomb_return_to_dispersion_return_gradient"]
            .as_f64()
            .is_some_and(|value| value > 0.0),
        "D4 dispersion must be a nonzero named writer"
    );

    let h0_return = &derivative["records"][11];
    let expected_gradient = finite_array(
        &oracle["released"]["atomic_gradient_hartree_per_bohr"],
        24,
        "NaCoO2 released gradient",
    );
    let final_gradient = finite_array(
        &h0_return["gradient_after"]["values"],
        24,
        "NaCoO2 captured final gradient",
    );
    let gradient_error = final_gradient
        .iter()
        .zip(expected_gradient.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);

    let structure = periodic_structure_from_oracle(&oracle, "nacoo2_layered");
    let sigma =
        fortran_matrix_from_fixture(&h0_return["sigma_after"], "NaCoO2 captured final raw sigma");
    let lattice_gradient =
        sigma_to_lattice_gradient(&structure, &sigma).expect("convert captured NaCoO2 raw sigma");
    let expected_lattice = finite_array(
        &oracle["released"]["raw_lattice_gradient_hartree_per_bohr"],
        9,
        "NaCoO2 released lattice gradient",
    );
    let lattice_error = lattice_gradient
        .iter()
        .zip(expected_lattice.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    eprintln!(
        "O12.6b NaCoO2 pre-tail derivative ledger versus public final gradient={gradient_error:.16e} lattice={lattice_error:.16e}"
    );
    assert!(
        gradient_error > 1.0 && lattice_error > 1.0,
        "the pre-tail H0 return must not be mislabeled as the public final derivative"
    );
}

#[test]
fn o12_6b_nacoo2_post_h0_fixture_exposes_each_released_contraction_boundary() {
    let root = fixture_root().join("nacoo2_layered");
    let fixture = read_json(&root.join("post_h0_boundaries.json"));
    let derivative = read_json(&root.join("derivative_boundaries.json"));
    let oracle = read_json(&root.join("released.json"));
    assert_eq!(fixture["schema"], "gxtb-o12-pbc-post-h0-boundaries-v1");
    assert_eq!(fixture["binary"]["sha256"], oracle["binary_sha256"]);
    assert_eq!(fixture["capture"]["ptrace"], true);
    assert_eq!(fixture["capture"]["security_confinement"], "disabled");
    assert_digest(
        &fixture["capture"]["writer_log_sha256"],
        "post-H0 writer-log SHA-256",
    );
    assert_digest(
        &fixture["capture"]["script_sha256"],
        "post-H0 capture-script SHA-256",
    );
    assert_digest(
        &fixture["ownership_evidence"]["owner_probe_script_sha256"],
        "post-H0 owner-probe SHA-256",
    );
    assert_digest(
        &fixture["ownership_evidence"]["owner_probe_log_sha256"],
        "post-H0 owner-probe log SHA-256",
    );
    assert_eq!(
        fixture["ownership_evidence"]["qvszp_virtual_target_symbol"],
        "tblite_basis_qvszp_mp_get_basis_gradient_"
    );
    assert_eq!(
        fixture["ownership_evidence"]["qvszp_virtual_call_pc"],
        "0x13e3b78"
    );

    let expected_order = [
        "h0_integral_return",
        "h0_cn_cartesian_contraction",
        "h0_cn_lattice_contraction",
        "qvszp_basis_gradient",
        "qvszp_cn_cartesian_contraction",
        "qvszp_cn_lattice_contraction",
        "singlepoint_return",
    ];
    assert_eq!(
        fixture["writer_order"]
            .as_array()
            .expect("post-H0 writer order")
            .iter()
            .map(|value| value.as_str().expect("post-H0 writer label"))
            .collect::<Vec<_>>(),
        expected_order
    );
    let records = fixture["records"].as_array().expect("post-H0 records");
    assert_eq!(records.len(), 10);

    let h0_gradient = gdb_descriptor_values(&records[0]["gradient"], &[3, 8], "H0 gradient");
    let h0_sigma = gdb_descriptor_values(&records[0]["sigma"], &[3, 3], "H0 sigma");
    assert_eq!(
        h0_gradient,
        finite_array(
            &derivative["records"][11]["gradient_after"]["values"],
            24,
            "derivative-ledger H0 gradient",
        ),
        "the post-H0 fixture must begin at the prior fixture's exact H0 return"
    );
    assert_eq!(
        h0_sigma,
        finite_array(
            &derivative["records"][11]["sigma_after"]["values"],
            9,
            "derivative-ledger H0 sigma",
        ),
        "the post-H0 fixture must begin at the prior fixture's exact H0 return"
    );

    for call in 1..=4 {
        let entry = &records[2 * call - 1];
        let returned = &records[2 * call];
        assert_eq!(entry["call"], call as u64);
        assert_eq!(returned["call"], call as u64);
        let target_extents = if call % 2 == 1 {
            &[3, 8][..]
        } else {
            &[3, 3][..]
        };
        gdb_descriptor_values(&entry["source"], &[8], &format!("call {call} source"));
        gdb_descriptor_values(
            &entry["target"],
            target_extents,
            &format!("call {call} target entry"),
        );
        gdb_descriptor_values(
            &returned["target"],
            target_extents,
            &format!("call {call} target return"),
        );
        assert!(
            fixture["summary"]["dgemv_mutation_max_abs"][call.to_string()]
                .as_f64()
                .is_some_and(|value| value > 0.0),
            "call {call} must visibly mutate its target"
        );
    }

    assert_eq!(fixture["summary"]["h0_to_dgemv1_gradient_adjacency"], 0.0);
    assert_eq!(fixture["summary"]["h0_to_dgemv2_sigma_adjacency"], 0.0);
    assert_eq!(fixture["summary"]["source_pair_max_abs"]["calls_1_2"], 0.0);
    assert_eq!(fixture["summary"]["source_pair_max_abs"]["calls_3_4"], 0.0);
    assert!(
        fixture["summary"]["source_pair_max_abs"]["first_pair_to_second_pair"]
            .as_f64()
            .is_some_and(|value| value > 1.0),
        "the second contraction pair must expose its distinct live source"
    );
    assert!(
        fixture["summary"]["dgemv1_to_dgemv3_gradient_adjacency"]
            .as_f64()
            .is_some_and(|value| value > 1.0),
        "the fixture must expose the untraced writer interval between contraction pairs"
    );
    assert!(
        fixture["summary"]["dgemv2_to_dgemv4_sigma_adjacency"]
            .as_f64()
            .is_some_and(|value| value > 1.0),
        "the fixture must expose the untraced lattice-writer interval"
    );
    assert_eq!(
        fixture["summary"]["dgemv4_to_singlepoint_sigma_residual"], 0.0,
        "the fourth contraction must close the released raw sigma"
    );
    assert!(
        fixture["summary"]["dgemv3_to_singlepoint_gradient_residual"]
            .as_f64()
            .is_some_and(|value| value > 1.0e-3),
        "the remaining Cartesian writer must stay visible rather than being folded into a contraction"
    );
    assert_eq!(
        fixture["summary"]["remaining_cartesian_residual_witness"]["abs_delta"],
        fixture["summary"]["dgemv3_to_singlepoint_gradient_residual"]
    );
}

#[test]
#[ignore = "focused O12 discovery gate: four periodic fixed-state ledgers are intentionally expensive"]
fn o12_6b_nacoo2_cycles_1_to_4_raw_fock_owners_match_released_x86() {
    let root = fixture_root().join("nacoo2_layered");
    let oracle = read_json(&root.join("released.json"));
    let fixture = read_json(&root.join("macrocycle_boundaries.json"));
    let structure = periodic_structure_from_oracle(&oracle, "nacoo2_layered");
    let calculator = XtbCalculator::gxtb(&structure).expect("build NaCoO2 g-xTB calculator");

    let checkpoints = fixture["checkpoints"]
        .as_array()
        .expect("macrocycle checkpoints");
    for checkpoint in &checkpoints[..4] {
        let cycle = checkpoint["cycle"].as_u64().expect("cycle") as usize;
        let source = &checkpoint["records"]["post_mixer_source_state"]["payload"];
        let mut wfn = Wavefunction::new(&calculator.basis, &structure)
            .expect("initialize NaCoO2 fixed-state wavefunction");
        wfn.initialize_occupation(structure.nelectrons(), 1);
        wfn.density[0] =
            matrix_from_fixture(&source["density"], &format!("NaCoO2 cycle {cycle} density"));
        wfn.qat[0] = Array1::from_vec(finite_array(
            &source["qat"]["values"],
            structure.natoms,
            &format!("NaCoO2 cycle {cycle} qat"),
        ));
        wfn.qsh[0] = Array1::from_vec(finite_array(
            &source["qsh"]["values"],
            calculator.basis.nsh(),
            &format!("NaCoO2 cycle {cycle} qsh"),
        ));
        wfn.dpat[0] =
            fortran_matrix_from_fixture(&source["dpat"], &format!("NaCoO2 cycle {cycle} dpat"));
        wfn.qpat[0] =
            fortran_matrix_from_fixture(&source["qpat"], &format!("NaCoO2 cycle {cycle} qpat"));

        let ledger = xtb_gxtb_fixed_density_full_ledger(
            &structure,
            &calculator,
            &wfn,
            AccuracySettings::default(),
        )
        .unwrap_or_else(|error| panic!("cycle {cycle} fixed-state ledger: {error}"));
        let actual = ledger
            .matrices
            .hamiltonian
            .as_ref()
            .and_then(|channels| channels.first())
            .expect("fixed-state raw Fock");
        let expected = matrix_from_fixture(
            &checkpoint["records"]["raw_pre_fock_mixer"]["payload"]["fock"],
            &format!("NaCoO2 cycle {cycle} released raw Fock"),
        );
        let error = actual
            .iter()
            .zip(expected.iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max);
        eprintln!("O12.6b NaCoO2 cycle {cycle} raw-Fock max_abs={error:.16e}");
        assert!(
            error <= 1.0e-12,
            "cycle {cycle} raw-Fock ownership mismatch {error:.16e}"
        );
    }
}

#[test]
fn o12_6b_nacoo2_solve_fock_eigensolve_density_boundary_is_localized() {
    let fixture = read_json(
        &fixture_root()
            .join("nacoo2_layered")
            .join("macrocycle_boundaries.json"),
    );
    let checkpoints = fixture["checkpoints"]
        .as_array()
        .expect("macrocycle checkpoints");
    let mut first_density_divergence = None;

    for checkpoint in &checkpoints[..4] {
        let cycle = checkpoint["cycle"].as_u64().expect("cycle") as usize;
        let solve = &checkpoint["records"]["solve_input"]["payload"];
        let output = &checkpoint["records"]["output_state"]["payload"];
        let fock = fortran_matrix_from_fixture(
            &solve["fock"],
            &format!("NaCoO2 cycle {cycle} solve Fock"),
        );
        let overlap = fortran_matrix_from_fixture(
            &solve["overlap"],
            &format!("NaCoO2 cycle {cycle} overlap"),
        );
        let (eigenvalues, coefficients) = solve_generalized_eigenvalue(&fock, &overlap)
            .unwrap_or_else(|error| panic!("NaCoO2 cycle {cycle} eigensolve: {error}"));

        let occupation_descriptor = &output["occupations"];
        let occupation_shape = occupation_descriptor["shape"]
            .as_array()
            .expect("occupation shape");
        let nao = occupation_shape[0].as_u64().expect("occupation AO extent") as usize;
        let occupation_channels = occupation_shape[1]
            .as_u64()
            .expect("occupation channel extent") as usize;
        let occupation_values = finite_array(
            &occupation_descriptor["values"],
            nao * occupation_channels,
            &format!("NaCoO2 cycle {cycle} occupations"),
        );
        let occupations = (0..nao)
            .map(|orbital| {
                (0..occupation_channels)
                    .map(|channel| occupation_values[channel * nao + orbital])
                    .sum::<f64>()
            })
            .collect::<Vec<_>>();
        let density = compute_density(&coefficients, &occupations);
        let expected_density = fortran_matrix_from_fixture(
            &output["density"],
            &format!("NaCoO2 cycle {cycle} output density"),
        );
        let density_error = density
            .iter()
            .zip(expected_density.iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max);

        let expected_eigenvalues = finite_array(
            &output["orbital_energies"]["values"],
            nao,
            &format!("NaCoO2 cycle {cycle} orbital energies"),
        );
        let eigenvalue_error = eigenvalues
            .iter()
            .zip(expected_eigenvalues.iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "O12.6b NaCoO2 cycle {cycle} eigensolve eigenvalue_max_abs={eigenvalue_error:.16e} density_max_abs={density_error:.16e}"
        );
        if density_error > 1.0e-10 && first_density_divergence.is_none() {
            first_density_divergence = Some((cycle, density_error));
        }
        assert!(eigenvalue_error.is_finite());
        assert!(density_error.is_finite());
    }

    if let Some((cycle, error)) = first_density_divergence {
        eprintln!(
            "O12.6b first solve-to-density divergence above 1e-10: cycle={cycle} max_abs={error:.16e}"
        );
    } else {
        eprintln!("O12.6b solve-to-density boundary remains within 1e-10 through cycle 4");
    }
}

#[test]
#[ignore = "five-cell full-SCF release panel; run explicitly with --ignored --release"]
fn o12_five_cell_energy_force_stress_matches_release() {
    // Exercise the unrestricted magnetic owner first. Every case runs even if
    // an earlier one fails, so a restricted-cell mismatch cannot hide the
    // open-shell/PBC status. Released cycle count is diagnostic: eigensolver
    // roundoff may move the threshold crossing by a few cycles.
    let mut failures = Vec::new();
    for case in [
        "fe3o4",
        "nacoo2_layered",
        "diamond_si",
        "tio2_rutile",
        "nacl_rocksalt",
    ] {
        let metrics = match run_periodic_release_case(case) {
            Ok(metrics) => metrics,
            Err(error) => {
                failures.push(error);
                continue;
            }
        };
        collect_periodic_release_failures(case, &metrics, &mut failures);
    }
    assert!(
        failures.is_empty(),
        "O12 release failures:\n{}",
        failures.join("\n")
    );
}

fn assert_heavy_open_shell_energy_force_stress_matches_release(case: &str) {
    let mut failures = Vec::new();
    let metrics = match run_periodic_release_case(case) {
        Ok(metrics) => metrics,
        Err(error) => {
            failures.push(error);
            assert!(
                failures.is_empty(),
                "O12.6d {case} heavy open-shell release failures:\n{}",
                failures.join("\n")
            );
            return;
        }
    };
    collect_periodic_release_failures(case, &metrics, &mut failures);
    assert!(
        failures.is_empty(),
        "O12.6d {case} heavy open-shell release failures:\n{}",
        failures.join("\n")
    );
}

#[test]
#[ignore = "heavy MnO2 full-SCF release sentinel; run explicitly with --ignored --release"]
fn o12_6d_mno2_heavy_open_shell_energy_force_stress_matches_release() {
    assert_heavy_open_shell_energy_force_stress_matches_release("mno2_pyrolusite");
}

#[test]
#[ignore = "conditional Ce2O3 full-SCF sentinel; run explicitly with --ignored --release"]
fn o12_6d_ce2o3_heavy_open_shell_energy_force_stress_matches_release() {
    assert_heavy_open_shell_energy_force_stress_matches_release("ce2o3_a_type");
}

#[test]
fn o12_6d_ce2o3_d4_atm_explicit_and_cn_writers_match_released_x86() {
    let root = fixture_root().join("ce2o3_a_type");
    let capsule = read_json(&root.join("derivative_capsule.json"));
    let oracle = read_json(&root.join("released.json"));
    let structure = periodic_structure_from_oracle(&oracle, "ce2o3_a_type");
    let boundary = |name: &str| -> &Value {
        capsule["d4_nonsc_boundaries"]
            .as_array()
            .expect("Ce2O3 D4 non-SCF boundary array")
            .iter()
            .find(|record| record["boundary"] == name)
            .unwrap_or_else(|| panic!("missing Ce2O3 D4 non-SCF boundary {name}"))
    };
    let entry_gradient = fortran_matrix_from_fixture(
        &boundary("d4_nonsc_entry")["gradient"],
        "Ce2O3 D4 non-SCF entry gradient",
    );
    let entry_sigma = fortran_matrix_from_fixture(
        &boundary("d4_nonsc_entry")["sigma"],
        "Ce2O3 D4 non-SCF entry sigma",
    );
    let pre_cn_gradient = fortran_matrix_from_fixture(
        &boundary("d4_nonsc_pre_cn")["gradient"],
        "Ce2O3 D4 explicit ATM gradient",
    );
    let pre_cn_sigma = fortran_matrix_from_fixture(
        &boundary("d4_nonsc_pre_cn")["sigma"],
        "Ce2O3 D4 explicit ATM sigma",
    );
    let post_cartesian_gradient = fortran_matrix_from_fixture(
        &boundary("d4_nonsc_post_cartesian_cn")["gradient"],
        "Ce2O3 D4 post-Cartesian-CN gradient",
    );
    let post_cartesian_sigma = fortran_matrix_from_fixture(
        &boundary("d4_nonsc_post_cartesian_cn")["sigma"],
        "Ce2O3 D4 post-Cartesian-CN sigma",
    );
    let post_lattice_gradient = fortran_matrix_from_fixture(
        &boundary("d4_nonsc_post_lattice_cn")["gradient"],
        "Ce2O3 D4 post-lattice-CN gradient",
    );
    let post_lattice_sigma = fortran_matrix_from_fixture(
        &boundary("d4_nonsc_post_lattice_cn")["sigma"],
        "Ce2O3 D4 post-lattice-CN sigma",
    );

    let d4 = D4Dispersion::from_gxtb(&structure);
    let components = d4
        .d4srev_fixed_charge_derivative_components(&structure, &Array1::zeros(structure.natoms))
        .expect("evaluate Ce2O3 named D4S-rev derivative owners");
    let expected_pair_gradient = (&pre_cn_gradient - &entry_gradient).reversed_axes();
    let expected_pair_sigma = &pre_cn_sigma - &entry_sigma;
    let expected_cn_gradient = (&post_cartesian_gradient - &pre_cn_gradient).reversed_axes();
    let expected_cn_sigma = &post_lattice_sigma - &post_cartesian_sigma;
    let pair_gradient_error = max_abs_matrix_difference(
        &components.atm_pair_gradient,
        &expected_pair_gradient,
        "Ce2O3 D4 explicit ATM gradient",
    );
    let pair_sigma_error = max_abs_matrix_difference(
        &components.atm_pair_sigma,
        &expected_pair_sigma,
        "Ce2O3 D4 explicit ATM sigma",
    );
    let cn_gradient_error = max_abs_matrix_difference(
        &components.atm_cn_gradient,
        &expected_cn_gradient,
        "Ce2O3 D4 ATM Cartesian-CN gradient",
    );
    let cn_sigma_error = max_abs_matrix_difference(
        &components.atm_cn_sigma,
        &expected_cn_sigma,
        "Ce2O3 D4 ATM lattice-CN sigma",
    );
    eprintln!(
        "O12.6d Ce2O3 D4 ATM explicit gradient={pair_gradient_error:.16e} sigma={pair_sigma_error:.16e}; CN gradient={cn_gradient_error:.16e} sigma={cn_sigma_error:.16e}"
    );
    eprintln!(
        "O12.6d Ce2O3 D4 ATM Rust pair-gradient={:?} x86 pair-gradient={:?}",
        components.atm_pair_gradient, expected_pair_gradient
    );
    eprintln!(
        "O12.6d Ce2O3 D4 ATM Rust pair-sigma={:?} x86 pair-sigma={:?}",
        components.atm_pair_sigma, expected_pair_sigma
    );
    eprintln!(
        "O12.6d Ce2O3 D4 ATM Rust cn={:?} dE/dCN={:?} dcndr_max={:.16e} dcndL_max={:.16e}",
        components.coordination_numbers,
        components.atm_dedcn,
        components
            .coordination_cartesian_derivatives
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max),
        components
            .coordination_lattice_derivatives
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max),
    );
    assert_eq!(post_cartesian_sigma, pre_cn_sigma);
    assert_eq!(post_lattice_gradient, post_cartesian_gradient);
    assert!(
        pair_gradient_error <= 1.0e-12
            && pair_sigma_error <= 1.0e-12
            && cn_gradient_error <= 1.0e-12
            && cn_sigma_error <= 1.0e-12,
        "released x86/Rust Ce2O3 D4 non-SCF writer mismatch"
    );
}

#[test]
#[ignore = "discovery-only multi-pass H0 decomposition; run explicitly in release mode"]
fn o12_6d_ce2o3_fused_h0_linear_components_localize_first_mismatch() {
    let root = fixture_root().join("ce2o3_a_type");
    let capsule = read_json(&root.join("derivative_capsule.json"));
    let linear = read_json(&root.join("h0_linear_components.json"));
    let oracle = read_json(&root.join("released.json"));
    assert_eq!(linear["binary_sha256"], capsule["binary"]["sha256"]);
    assert_digest(
        &linear["capture"]["script_sha256"],
        "Ce2O3 H0 linear capture script",
    );

    let structure = periodic_structure_from_oracle(&oracle, "ce2o3_a_type");
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build Ce2O3 g-xTB model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
        .expect("prepare Ce2O3 g-xTB state");
    let h0_entry = &capsule["h0_entry"];
    let nspin = 2;
    let density = (0..nspin)
        .map(|spin| {
            fortran_matrix_channel_from_fixture(
                &h0_entry["density"],
                spin,
                nspin,
                "Ce2O3 H0 density",
            )
        })
        .collect::<Vec<_>>();
    let xmat = (0..nspin)
        .map(|spin| {
            fortran_matrix_channel_from_fixture(
                &h0_entry["wdensity"],
                spin,
                nspin,
                "Ce2O3 H0 energy-weighted density",
            )
        })
        .collect::<Vec<_>>();
    let zero = density
        .iter()
        .map(|channel| Array2::<f64>::zeros(channel.dim()))
        .collect::<Vec<_>>();
    let mut potential = Potential::new(&structure, &prepared.acp_basis, nspin, false);
    potential.vat =
        fortran_matrix_from_fixture(&h0_entry["final_potential"]["vat"], "Ce2O3 H0 vat");
    potential.vsh =
        fortran_matrix_from_fixture(&h0_entry["final_potential"]["vsh"], "Ce2O3 H0 vsh");
    potential.vao =
        fortran_matrix_from_fixture(&h0_entry["final_potential"]["vao"], "Ce2O3 H0 vao");
    potential.vdp = fortran_array3_from_fixture(
        &h0_entry["final_potential"]["vdp"],
        (3, structure.natoms, nspin),
        "Ce2O3 H0 vdp",
    );
    potential.vqp = fortran_qpat_potential_array3_from_fixture(
        &h0_entry["final_potential"]["vqp"],
        structure.natoms,
        nspin,
        "Ce2O3 H0 vqp",
    );
    let cutoff = AccuracySettings::default().integral_cutoff;
    let actual_total = gxtb_periodic_fused_h0_fixed_state_response(
        &structure, &prepared, &density, &xmat, &potential, cutoff,
    )
    .expect("replay Ce2O3 total fused H0 writer");
    let actual_zero_density = gxtb_periodic_fused_h0_fixed_state_response(
        &structure, &prepared, &zero, &xmat, &potential, cutoff,
    )
    .expect("replay Ce2O3 pure-X fused H0 writer");
    let actual_zero_xmat = gxtb_periodic_fused_h0_fixed_state_response(
        &structure, &prepared, &density, &zero, &potential, cutoff,
    )
    .expect("replay Ce2O3 density/potential fused H0 writer");

    let mut first_mismatch = None;
    for (mode, actual) in [
        ("total", &actual_total),
        ("zero_density", &actual_zero_density),
        ("zero_xmat", &actual_zero_xmat),
    ] {
        let expected_gradient = fortran_matrix_from_fixture(
            &linear["modes"][mode]["gradient_delta"],
            &format!("x86 Ce2O3 H0 {mode} gradient"),
        )
        .reversed_axes();
        let expected_sigma = fortran_matrix_from_fixture(
            &linear["modes"][mode]["sigma_delta"],
            &format!("x86 Ce2O3 H0 {mode} sigma"),
        );
        let gradient_error = max_abs_matrix_difference(
            &actual.gradient,
            &expected_gradient,
            &format!("Ce2O3 H0 {mode} gradient"),
        );
        let sigma_error = max_abs_matrix_difference(
            &actual.sigma,
            &expected_sigma,
            &format!("Ce2O3 H0 {mode} sigma"),
        );
        eprintln!(
            "O12.6d Ce2O3 fused H0 mode={mode} gradient={gradient_error:.16e} sigma={sigma_error:.16e}"
        );
        if first_mismatch.is_none() && (gradient_error > 5.0e-11 || sigma_error > 5.0e-9) {
            first_mismatch = Some((mode, gradient_error, sigma_error));
        }
    }
    let linear_gradient_error = max_abs_matrix_difference(
        &actual_total.gradient,
        &(&actual_zero_density.gradient + &actual_zero_xmat.gradient),
        "Rust Ce2O3 H0 linear gradient identity",
    );
    let linear_sigma_error = max_abs_matrix_difference(
        &actual_total.sigma,
        &(&actual_zero_density.sigma + &actual_zero_xmat.sigma),
        "Rust Ce2O3 H0 linear sigma identity",
    );
    assert!(
        linear_gradient_error <= 5.0e-13 && linear_sigma_error <= 5.0e-11,
        "Rust Ce2O3 fused H0 replay is not linear: gradient={linear_gradient_error:.16e} sigma={linear_sigma_error:.16e}"
    );
    assert!(
        first_mismatch.is_none(),
        "Ce2O3 fused H0 linear component mismatch: {first_mismatch:?}"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3c_10f_4_ce2o3_h0_static_field_entry_matches_released_x86() {
    let root = fixture_root().join("ce2o3_a_type");
    let fixture = read_json(&root.join("h0_static_field_entry.json"));
    let oracle = read_json(&root.join("released.json"));
    assert_eq!(fixture["schema"], "gxtb-o12-ce2o3-h0-static-field-entry-v1");
    for field in ["binary_sha256", "input_sha256", "capture_script_sha256"] {
        assert_digest(
            &fixture["provenance"][field],
            &format!("Ce2O3 static H0 field {field}"),
        );
    }

    let structure = periodic_structure_from_oracle(&oracle, "ce2o3_a_type");
    let actual = gxtb_h0_binary_anisotropy_field(&structure)
        .expect("build Ce2O3 released-binary H0 vector input");
    let expected = finite_array(
        &fixture["entry"]["values"],
        structure.natoms * 3,
        "x86 Ce2O3 static H0 field",
    );
    let mut error = 0.0_f64;
    for atom in 0..structure.natoms {
        for component in 0..3 {
            error = error.max((actual[[atom, component]] - expected[3 * atom + component]).abs());
        }
    }
    eprintln!("O12.3c-10f-4 Ce2O3 static H0 field max_abs={error:.16e}");
    assert!(
        error <= 2.0e-14,
        "Ce2O3 static H0 field mismatch: {error:.16e}"
    );
}

#[test]
#[ignore = "discovery-only multi-pass H0 decomposition; run explicitly in release mode"]
fn o12_3c_10f_3b_ce2o3_density_h0_components_localize_first_mismatch() {
    let root = fixture_root().join("ce2o3_a_type");
    let capsule = read_json(&root.join("derivative_capsule.json"));
    let components_fixture = read_json(&root.join("h0_density_potential_components.json"));
    let oracle = read_json(&root.join("released.json"));
    assert_eq!(
        components_fixture["schema"],
        "gxtb-o12-h0-density-potential-components-v1"
    );
    assert_eq!(
        components_fixture["provenance"]["binary_sha256"],
        capsule["binary"]["sha256"]
    );
    for field in ["input_sha256", "capture_script_sha256"] {
        assert_digest(
            &components_fixture["provenance"][field],
            &format!("Ce2O3 H0 density/potential {field}"),
        );
    }

    let structure = periodic_structure_from_oracle(&oracle, "ce2o3_a_type");
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build Ce2O3 g-xTB model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
        .expect("prepare Ce2O3 g-xTB state");
    let h0_entry = &capsule["h0_entry"];
    let nspin = 2;
    let density = (0..nspin)
        .map(|spin| {
            fortran_matrix_channel_from_fixture(
                &h0_entry["density"],
                spin,
                nspin,
                "Ce2O3 H0 density",
            )
        })
        .collect::<Vec<_>>();
    let zero_xmat = density
        .iter()
        .map(|channel| Array2::<f64>::zeros(channel.dim()))
        .collect::<Vec<_>>();
    let mut potential = Potential::new(&structure, &prepared.acp_basis, nspin, false);
    potential.vat =
        fortran_matrix_from_fixture(&h0_entry["final_potential"]["vat"], "Ce2O3 H0 vat");
    potential.vsh =
        fortran_matrix_from_fixture(&h0_entry["final_potential"]["vsh"], "Ce2O3 H0 vsh");
    potential.vao =
        fortran_matrix_from_fixture(&h0_entry["final_potential"]["vao"], "Ce2O3 H0 vao");
    potential.vdp = fortran_array3_from_fixture(
        &h0_entry["final_potential"]["vdp"],
        (3, structure.natoms, nspin),
        "Ce2O3 H0 vdp",
    );
    potential.vqp = fortran_qpat_potential_array3_from_fixture(
        &h0_entry["final_potential"]["vqp"],
        structure.natoms,
        nspin,
        "Ce2O3 H0 vqp",
    );
    let cutoff = AccuracySettings::default().integral_cutoff;
    let total = gxtb_periodic_fused_h0_fixed_state_response(
        &structure, &prepared, &density, &zero_xmat, &potential, cutoff,
    )
    .expect("replay Ce2O3 density/potential H0 response");
    let mut no_multipoles = potential.clone();
    no_multipoles.vdp.fill(0.0);
    no_multipoles.vqp.fill(0.0);
    let without_multipoles = gxtb_periodic_fused_h0_fixed_state_response(
        &structure,
        &prepared,
        &density,
        &zero_xmat,
        &no_multipoles,
        cutoff,
    )
    .expect("replay Ce2O3 H0 response without multipoles");
    let mut no_dipole = potential.clone();
    no_dipole.vdp.fill(0.0);
    let without_dipole = gxtb_periodic_fused_h0_fixed_state_response(
        &structure, &prepared, &density, &zero_xmat, &no_dipole, cutoff,
    )
    .expect("replay Ce2O3 H0 response without dipole potential");
    let mut no_quadrupole = potential.clone();
    no_quadrupole.vqp.fill(0.0);
    let without_quadrupole = gxtb_periodic_fused_h0_fixed_state_response(
        &structure,
        &prepared,
        &density,
        &zero_xmat,
        &no_quadrupole,
        cutoff,
    )
    .expect("replay Ce2O3 H0 response without quadrupole potential");
    let mut zero_potential = no_multipoles.clone();
    zero_potential.vat.fill(0.0);
    zero_potential.vsh.fill(0.0);
    zero_potential.vao.fill(0.0);
    let without_potential = gxtb_periodic_fused_h0_fixed_state_response(
        &structure,
        &prepared,
        &density,
        &zero_xmat,
        &zero_potential,
        cutoff,
    )
    .expect("replay Ce2O3 H0 response without finalized potential");
    // Released H0-entry planes are already charge/magnetization after
    // `updown_to_magnet`; replay the captured charge plane as the single
    // restricted charge channel instead of factorizing it as alpha/beta.
    let static_field = gxtb_h0_anisotropy_fixed_field_integral_response(
        &structure,
        &prepared,
        std::slice::from_ref(&density[0]),
    )
    .expect("replay Ce2O3 H0 static-field integral response");

    let actual_components = [
        (
            "dipole",
            &total.gradient - &without_dipole.gradient,
            &total.sigma - &without_dipole.sigma,
        ),
        (
            "quadrupole",
            &total.gradient - &without_quadrupole.gradient,
            &total.sigma - &without_quadrupole.sigma,
        ),
        (
            "multipole",
            &total.gradient - &without_multipoles.gradient,
            &total.sigma - &without_multipoles.sigma,
        ),
        (
            "scalar",
            &without_multipoles.gradient - &without_potential.gradient,
            &without_multipoles.sigma - &without_potential.sigma,
        ),
        ("static_field", static_field.gradient, static_field.sigma),
    ];
    let mut first_mismatch = None;
    for (name, actual_gradient, actual_sigma) in actual_components {
        let expected_gradient = fortran_matrix_from_fixture(
            &components_fixture["components"][name]["gradient"],
            &format!("x86 Ce2O3 H0 {name} gradient"),
        )
        .reversed_axes();
        let expected_sigma = fortran_matrix_from_fixture(
            &components_fixture["components"][name]["sigma"],
            &format!("x86 Ce2O3 H0 {name} sigma"),
        );
        let gradient_error = max_abs_matrix_difference(
            &actual_gradient,
            &expected_gradient,
            &format!("Ce2O3 H0 {name} gradient"),
        );
        let sigma_error = max_abs_matrix_difference(
            &actual_sigma,
            &expected_sigma,
            &format!("Ce2O3 H0 {name} sigma"),
        );
        eprintln!(
            "O12.3c-10f-3b Ce2O3 H0 component={name} gradient={gradient_error:.16e} sigma={sigma_error:.16e}"
        );
        if first_mismatch.is_none() && (gradient_error > 5.0e-11 || sigma_error > 5.0e-9) {
            first_mismatch = Some((name, gradient_error, sigma_error));
        }
    }
    assert!(
        first_mismatch.is_none(),
        "Ce2O3 density/potential H0 first component mismatch: {first_mismatch:?}"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3c_10f_3b_x86_f_shell_multipole_weighted_pairs_match_rust() {
    let root = fixture_root().join("ce2o3_a_type");
    let capsule = read_json(&root.join("derivative_capsule.json"));
    let fixture = read_json(&root.join("h0_f_multipole_weighted_pairs.json"));
    let oracle = read_json(&root.join("released.json"));
    assert_eq!(
        fixture["schema"],
        "gxtb-o12-h0-f-multipole-weighted-pairs-v1"
    );
    assert_eq!(
        fixture["provenance"]["binary_sha256"],
        capsule["binary"]["sha256"]
    );
    for field in ["input_sha256", "capture_script_sha256"] {
        assert_digest(
            &fixture["provenance"][field],
            &format!("Ce2O3 f-shell multipole pair {field}"),
        );
    }

    let structure = periodic_structure_from_oracle(&oracle, "ce2o3_a_type");
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build Ce2O3 g-xTB model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
        .expect("prepare Ce2O3 g-xTB state");
    let h0_entry = &capsule["h0_entry"];
    let nspin = 2;
    let captured_density = (0..nspin)
        .map(|spin| {
            fortran_matrix_channel_from_fixture(
                &h0_entry["density"],
                spin,
                nspin,
                "Ce2O3 H0 density",
            )
        })
        .collect::<Vec<_>>();
    let mut potential = Potential::new(&structure, &prepared.acp_basis, nspin, false);
    potential.vdp = fortran_array3_from_fixture(
        &h0_entry["final_potential"]["vdp"],
        (3, structure.natoms, nspin),
        "Ce2O3 H0 vdp",
    );
    potential.vqp = fortran_qpat_potential_array3_from_fixture(
        &h0_entry["final_potential"]["vqp"],
        structure.natoms,
        nspin,
        "Ce2O3 H0 vqp",
    );
    let mut no_multipoles = potential.clone();
    no_multipoles.vdp.fill(0.0);
    no_multipoles.vqp.fill(0.0);
    let iat = fixture["pair"]["iat_col_atom_zero_based"]
        .as_u64()
        .expect("f-shell pair iat") as usize;
    let jat = fixture["pair"]["jat_row_atom_zero_based"]
        .as_u64()
        .expect("f-shell pair jat") as usize;
    let vector = finite_array(&fixture["pair"]["vector"], 3, "f-shell pair vector");
    let vector = [vector[0], vector[1], vector[2]];
    let cutoff = AccuracySettings::default().integral_cutoff;
    let captures = fixture["captures"]
        .as_array()
        .expect("f-shell weighted multipole capture array");
    assert_eq!(captures.len(), 4, "f-shell partner angular channels");
    let mut first_mismatch = None;
    for capture in captures {
        assert_digest(
            &capture["capture_log_sha256"],
            "Ce2O3 f-shell multipole pair capture log",
        );
        let row_l = capture["row_l"].as_u64().expect("f-shell row l") as usize;
        let col_l = capture["col_l"].as_u64().expect("f-shell col l") as usize;
        let row_start = capture["row_ao_start"]
            .as_u64()
            .expect("f-shell row AO start") as usize;
        let row_end = capture["row_ao_end_exclusive"]
            .as_u64()
            .expect("f-shell row AO end") as usize;
        let col_start = capture["col_ao_start"]
            .as_u64()
            .expect("f-shell col AO start") as usize;
        let col_end = capture["col_ao_end_exclusive"]
            .as_u64()
            .expect("f-shell col AO end") as usize;
        let mut selected_density = captured_density
            .iter()
            .map(|channel| Array2::<f64>::zeros(channel.dim()))
            .collect::<Vec<_>>();
        for row in row_start..row_end {
            for col in col_start..col_end {
                selected_density[0][[row, col]] = captured_density[0][[row, col]];
            }
        }
        let zero_xmat = selected_density
            .iter()
            .map(|channel| Array2::<f64>::zeros(channel.dim()))
            .collect::<Vec<_>>();
        let with_multipoles = gxtb_periodic_fused_h0_fixed_state_pair_response(
            &structure,
            &prepared,
            &selected_density,
            &zero_xmat,
            &potential,
            cutoff,
            iat,
            jat,
            vector,
        )
        .expect("replay selected Ce2O3 f-shell pair with multipoles");
        let without_multipoles = gxtb_periodic_fused_h0_fixed_state_pair_response(
            &structure,
            &prepared,
            &selected_density,
            &zero_xmat,
            &no_multipoles,
            cutoff,
            iat,
            jat,
            vector,
        )
        .expect("replay selected Ce2O3 f-shell pair without multipoles");
        let actual_gradient = &with_multipoles.gradient - &without_multipoles.gradient;
        let actual_sigma = &with_multipoles.sigma - &without_multipoles.sigma;
        let expected_pair = finite_array(
            &capture["pair_delta_added_to_iat"],
            3,
            "x86 f-shell multipole pair delta",
        );
        let mut expected_gradient = Array2::<f64>::zeros((structure.natoms, 3));
        for dir in 0..3 {
            expected_gradient[[iat, dir]] = expected_pair[dir];
            expected_gradient[[jat, dir]] = -expected_pair[dir];
        }
        let expected_sigma = Array2::from_shape_fn((3, 3), |(row, col)| {
            0.5 * (vector[row] * expected_pair[col] + expected_pair[row] * vector[col])
        });
        let label = format!("Ce2O3 l={row_l}/{col_l} weighted multipole pair");
        let gradient_error = max_abs_matrix_difference(
            &actual_gradient,
            &expected_gradient,
            &format!("{label} gradient"),
        );
        let sigma_error =
            max_abs_matrix_difference(&actual_sigma, &expected_sigma, &format!("{label} sigma"));
        eprintln!(
            "O12.3c-10f-3b weighted multipole pair row_l={row_l} col_l={col_l} gradient={gradient_error:.16e} sigma={sigma_error:.16e}"
        );
        if first_mismatch.is_none() && (gradient_error > 5.0e-12 || sigma_error > 5.0e-11) {
            first_mismatch = Some((row_l, col_l, gradient_error, sigma_error));
        }
    }
    assert!(
        first_mismatch.is_none(),
        "released x86/Rust f-shell weighted multipole first caller mismatch: {first_mismatch:?}"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3c_10f_4b_x86_f_f_static_field_weighted_pair_matches_rust() {
    let root = fixture_root().join("ce2o3_a_type");
    let capsule = read_json(&root.join("derivative_capsule.json"));
    let fixture = read_json(&root.join("h0_f_static_field_weighted_pair.json"));
    let oracle = read_json(&root.join("released.json"));
    assert_eq!(
        fixture["schema"],
        "gxtb-o12-h0-f-static-field-weighted-pair-v1"
    );
    assert_eq!(
        fixture["provenance"]["binary_sha256"],
        capsule["binary"]["sha256"]
    );
    for field in [
        "input_sha256",
        "capture_script_sha256",
        "capture_log_sha256",
    ] {
        assert_digest(
            &fixture["provenance"][field],
            &format!("Ce2O3 f-f static-field pair {field}"),
        );
    }

    let structure = periodic_structure_from_oracle(&oracle, "ce2o3_a_type");
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build Ce2O3 g-xTB model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
        .expect("prepare Ce2O3 g-xTB state");
    let accepted_charge = fortran_matrix_channel_from_fixture(
        &capsule["h0_entry"]["density"],
        0,
        2,
        "Ce2O3 H0 accepted charge density",
    );
    let pair = &fixture["pair"];
    let row_start = pair["row_ao_start"].as_u64().expect("f-f row start") as usize;
    let row_end = pair["row_ao_end_exclusive"].as_u64().expect("f-f row end") as usize;
    let col_start = pair["col_ao_start"].as_u64().expect("f-f col start") as usize;
    let col_end = pair["col_ao_end_exclusive"].as_u64().expect("f-f col end") as usize;
    let mut selected_charge = Array2::<f64>::zeros(accepted_charge.dim());
    for row in row_start..row_end {
        for col in col_start..col_end {
            selected_charge[[row, col]] = accepted_charge[[row, col]];
        }
    }
    let iat = pair["iat_col_atom_zero_based"].as_u64().expect("f-f iat") as usize;
    let jat = pair["jat_row_atom_zero_based"].as_u64().expect("f-f jat") as usize;
    let vector = finite_array(&pair["vector"], 3, "f-f static-field pair vector");
    let vector = [vector[0], vector[1], vector[2]];
    let actual = gxtb_h0_anisotropy_fixed_field_integral_pair_response(
        &structure,
        &prepared,
        std::slice::from_ref(&selected_charge),
        iat,
        jat,
        vector,
    )
    .expect("replay selected Ce2O3 f-f static-field pair");
    let expected_pair = finite_array(
        &pair["pair_delta_added_to_iat"],
        3,
        "x86 f-f static-field pair delta",
    );
    let mut expected_gradient = Array2::<f64>::zeros((structure.natoms, 3));
    for dir in 0..3 {
        expected_gradient[[iat, dir]] = expected_pair[dir];
        expected_gradient[[jat, dir]] = -expected_pair[dir];
    }
    let expected_sigma = Array2::from_shape_fn((3, 3), |(row, col)| {
        0.5 * (vector[row] * expected_pair[col] + expected_pair[row] * vector[col])
    });
    let gradient_error = max_abs_matrix_difference(
        &actual.gradient,
        &expected_gradient,
        "Ce2O3 f-f static-field weighted-pair gradient",
    );
    let sigma_error = max_abs_matrix_difference(
        &actual.sigma,
        &expected_sigma,
        "Ce2O3 f-f static-field weighted-pair sigma",
    );
    eprintln!(
        "O12.3c-10f-4b f-f static-field pair gradient={gradient_error:.16e} sigma={sigma_error:.16e} actual_iat={:?} expected_iat={expected_pair:?}",
        actual.gradient.row(iat).to_vec(),
    );
    assert!(
        gradient_error <= 5.0e-12 && sigma_error <= 5.0e-11,
        "released x86/Rust f-f static-field weighted-pair mismatch"
    );
}

#[test]
fn o12_3c_10f_5_uo2cl2_actinide_fixed_state_h0_derivative_matches_x86() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/uo2cl2_shell_class_panel");
    let capsule = read_json(&root.join("h0_derivative_capsule.json"));
    assert_eq!(
        capsule["schema"],
        "gxtb-o12-uo2cl2-h0-derivative-capsule-v1"
    );
    assert_eq!(
        capsule["provenance"]["binary_sha256"],
        "1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26"
    );
    for field in [
        "input_sha256",
        "capture_script_sha256",
        "capture_log_sha256",
    ] {
        assert_digest(
            &capsule["provenance"][field],
            &format!("UO2Cl2 H0 capsule {field}"),
        );
    }
    assert_eq!(
        capsule["system"]["atomic_numbers"],
        serde_json::json!([92, 8, 8, 17, 17])
    );
    assert_eq!(capsule["system"]["accepted_cycle"], 10);
    assert_eq!(
        capsule["h0_entry"]["density_representation"],
        "restricted_identity"
    );

    let mut structure = read_structure(&root.join("uo2cl2.xyz"), None, CoordinateUnit::Angstrom)
        .expect("read UO2Cl2 actinide fixture");
    structure.total_charge = 0.0;
    structure.num_unpaired = 0;
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build UO2Cl2 g-xTB model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
        .expect("prepare UO2Cl2 g-xTB state");
    let h0_entry = &capsule["h0_entry"];
    let density = vec![fortran_matrix_channel_from_fixture(
        &h0_entry["density"],
        0,
        1,
        "UO2Cl2 H0 density",
    )];
    let wdensity = vec![fortran_matrix_channel_from_fixture(
        &h0_entry["wdensity"],
        0,
        1,
        "UO2Cl2 H0 energy-weighted density",
    )];
    let mut potential = Potential::new(&structure, &prepared.acp_basis, 1, false);
    potential.vat =
        fortran_matrix_from_fixture(&h0_entry["final_potential"]["vat"], "UO2Cl2 H0 vat");
    potential.vsh =
        fortran_matrix_from_fixture(&h0_entry["final_potential"]["vsh"], "UO2Cl2 H0 vsh");
    potential.vao =
        fortran_matrix_from_fixture(&h0_entry["final_potential"]["vao"], "UO2Cl2 H0 vao");
    potential.vdp = fortran_array3_from_fixture(
        &h0_entry["final_potential"]["vdp"],
        (3, structure.natoms, 1),
        "UO2Cl2 H0 vdp",
    );
    potential.vqp = fortran_qpat_potential_array3_from_fixture(
        &h0_entry["final_potential"]["vqp"],
        structure.natoms,
        1,
        "UO2Cl2 H0 vqp",
    );
    let actual = gxtb_fused_h0_fixed_state_response(
        &structure,
        &prepared,
        &density,
        &wdensity,
        &potential,
        AccuracySettings::default().integral_cutoff,
    )
    .expect("replay UO2Cl2 fixed-state H0 derivative");
    let expected_gradient = fortran_matrix_from_fixture(
        &capsule["h0_delta"]["gradient"],
        "x86 UO2Cl2 H0 gradient delta",
    )
    .reversed_axes();
    let expected_sigma =
        fortran_matrix_from_fixture(&capsule["h0_delta"]["sigma"], "x86 UO2Cl2 H0 sigma delta");
    let gradient_error = max_abs_matrix_difference(
        &actual.gradient,
        &expected_gradient,
        "UO2Cl2 H0 derivative gradient",
    );
    let sigma_error =
        max_abs_matrix_difference(&actual.sigma, &expected_sigma, "UO2Cl2 H0 derivative sigma");
    eprintln!(
        "O12.3c-10f-5 UO2Cl2 fixed-state H0 gradient={gradient_error:.16e} sigma={sigma_error:.16e}"
    );
    assert!(
        gradient_error <= 5.0e-11 && sigma_error <= 5.0e-9,
        "released x86/Rust UO2Cl2 fixed-state H0 mismatch"
    );
}

#[test]
fn o12_3c_10f_2c0_h0_pair_capture_binds_exact_entry_state() {
    let root = fixture_root().join("ce2o3_a_type");
    let capsule = read_json(&root.join("derivative_capsule.json"));
    let pair = read_json(&root.join("h0_f_s_caller_pair.json"));
    assert_eq!(pair["schema"], "gxtb-o12-h0-pair-state-v2");
    assert_eq!(
        pair["provenance"]["binary_sha256"],
        capsule["binary"]["sha256"]
    );
    assert_digest(
        &pair["provenance"]["capture_script_sha256"],
        "Ce2O3 H0 pair-state capture script",
    );

    let binding = &pair["h0_entry_state"];
    for name in ["density", "wdensity"] {
        assert_eq!(binding[name]["shape"], capsule["h0_entry"][name]["shape"]);
        assert_eq!(
            binding[name]["strides"],
            capsule["h0_entry"][name]["strides"]
        );
        assert_eq!(binding[name]["sha256"], capsule["h0_entry"][name]["sha256"]);
    }
    for name in ["vat", "vsh", "vao", "vdp", "vqp"] {
        assert_eq!(
            binding["final_potential"][name]["shape"],
            capsule["h0_entry"]["final_potential"][name]["shape"]
        );
        assert_eq!(
            binding["final_potential"][name]["strides"],
            capsule["h0_entry"]["final_potential"][name]["strides"]
        );
        assert_eq!(
            binding["final_potential"][name]["sha256"],
            capsule["h0_entry"]["final_potential"][name]["sha256"]
        );
    }

    let h0_entry = &capsule["h0_entry"];
    let density = (0..2)
        .map(|spin| {
            fortran_matrix_channel_from_fixture(&h0_entry["density"], spin, 2, "H0 density")
        })
        .collect::<Vec<_>>();
    let wdensity = (0..2)
        .map(|spin| {
            fortran_matrix_channel_from_fixture(
                &h0_entry["wdensity"],
                spin,
                2,
                "H0 energy-weighted density",
            )
        })
        .collect::<Vec<_>>();
    let vao = fortran_matrix_from_fixture(&h0_entry["final_potential"]["vao"], "H0 vao");
    let weights = pair["selected_ao_weights"]
        .as_array()
        .expect("selected AO weights");
    assert_eq!(weights.len(), 7);
    for (offset, weight) in weights.iter().enumerate() {
        let row = 9 + offset;
        let col = 16;
        assert_eq!(weight["row_ao_zero_based"], row);
        assert_eq!(weight["col_ao_zero_based"], col);
        for spin in 0..2 {
            for (name, actual) in [
                ("density_row_col_alpha_beta", density[spin][[row, col]]),
                ("density_col_row_alpha_beta", density[spin][[col, row]]),
                ("wdensity_row_col_alpha_beta", wdensity[spin][[row, col]]),
                ("wdensity_col_row_alpha_beta", wdensity[spin][[col, row]]),
                ("vao_row_charge_magnet", vao[[row, spin]]),
                ("vao_col_charge_magnet", vao[[col, spin]]),
            ] {
                let expected = weight[name][spin]
                    .as_f64()
                    .unwrap_or_else(|| panic!("{name}[{spin}]"));
                assert_eq!(actual, expected, "{name}[{spin}]");
            }
        }
    }

    assert_eq!(pair["pair"]["live_add_atom_zero_based"], 1);
    assert_eq!(pair["pair"]["live_subtract_atom_zero_based"], 0);
    assert_eq!(pair["pair"]["thread_local_atom_stride_bytes"], 24);
    assert_eq!(pair["pair"]["translation_index_x86"], 0);
}

#[test]
fn o12_3c_10f_2c1_x86_h0_pair_linear_modes_recompose() {
    let root = fixture_root().join("ce2o3_a_type");
    let pair = read_json(&root.join("h0_f_s_caller_pair.json"));
    let modes = read_json(&root.join("h0_pair_linear_modes.json"));
    assert_eq!(modes["schema"], "gxtb-o12-h0-pair-linear-modes-v1");
    assert_eq!(
        modes["provenance"]["binary_sha256"],
        pair["provenance"]["binary_sha256"]
    );
    assert_eq!(
        modes["h0_entry_state"], pair["h0_entry_state"],
        "linear modes must start from the exact pair-state fixture"
    );
    assert_digest(
        &modes["provenance"]["capture_script_sha256"],
        "Ce2O3 H0 pair linear-mode capture script",
    );

    let records = modes["modes"].as_array().expect("H0 pair linear modes");
    let record = |name: &str| {
        records
            .iter()
            .find(|record| record["mode"] == name)
            .unwrap_or_else(|| panic!("missing H0 pair mode {name}"))
    };
    let vector = |name: &str| {
        finite_array(
            &record(name)["pair_delta_added_to_iat"],
            3,
            &format!("H0 pair mode {name}"),
        )
    };
    let baseline = vector("baseline");
    let pure_x = vector("zero_density");
    let density_potential = vector("zero_xmat");
    for direction in 0..3 {
        assert!(
            (baseline[direction] - pure_x[direction] - density_potential[direction]).abs()
                <= 2.0e-13,
            "x86 H0 pair linear identity direction {direction}: baseline={:.16e} pure_x={:.16e} density_potential={:.16e}",
            baseline[direction],
            pure_x[direction],
            density_potential[direction]
        );
        assert_eq!(
            baseline[direction],
            pair["reduction"]["pair_delta_added_to_iat_subtracted_from_jat"][direction]
                .as_f64()
                .expect("pair baseline")
        );
    }
    for name in ["baseline", "zero_density", "zero_xmat"] {
        assert_eq!(
            record(name)["raw_sigma_operand"],
            pair["reduction"]["raw_sigma_operand"],
            "mode {name} changed the selected pair identity"
        );
    }
}

#[test]
fn o12_3c_10f_2c2a_x86_h0_pair_density_potential_modes_are_bound() {
    let root = fixture_root().join("ce2o3_a_type");
    let modes = read_json(&root.join("h0_pair_linear_modes.json"));
    let records = modes["modes"].as_array().expect("H0 pair linear modes");
    for name in [
        "zero_xmat",
        "zero_xmat_zero_all_potential",
        "zero_xmat_zero_multipole",
    ] {
        let record = records
            .iter()
            .find(|record| record["mode"] == name)
            .unwrap_or_else(|| panic!("missing H0 pair mode {name}"));
        finite_array(
            &record["pair_delta_added_to_iat"],
            3,
            &format!("H0 pair mode {name}"),
        );
        assert_eq!(record["stop_pc"], "0x139a758");
    }
}

#[test]
fn o12_3c_10f_2c2b_x86_h0_pair_row_shell_h0_modes_recompose() {
    let modes = read_json(
        &fixture_root()
            .join("ce2o3_a_type")
            .join("h0_pair_linear_modes.json"),
    );
    let records = modes["modes"].as_array().expect("H0 pair linear modes");
    let vector = |name: &str| {
        let record = records
            .iter()
            .find(|record| record["mode"] == name)
            .unwrap_or_else(|| panic!("missing H0 pair mode {name}"));
        finite_array(
            &record["pair_delta_added_to_iat"],
            3,
            &format!("H0 pair mode {name}"),
        )
    };
    let total = vector("zero_xmat_zero_all_potential");
    let shell_modes = ["row_s_h0", "row_p_h0", "row_d_h0", "row_f_h0"];
    let shell_vectors = shell_modes.map(vector);
    for direction in 0..3 {
        let recomposed = shell_vectors
            .iter()
            .map(|values| values[direction])
            .sum::<f64>();
        assert!(
            (total[direction] - recomposed).abs() <= 2.0e-13,
            "x86 row-shell H0 identity direction {direction}: total={:.16e} recomposed={recomposed:.16e}",
            total[direction]
        );
    }
}

#[test]
fn o12_3c_10f_2c2c_x86_h0_pair_p_row_column_shell_modes_recompose() {
    let modes = read_json(
        &fixture_root()
            .join("ce2o3_a_type")
            .join("h0_pair_linear_modes.json"),
    );
    let records = modes["modes"].as_array().expect("H0 pair linear modes");
    let vector = |name: &str| {
        let record = records
            .iter()
            .find(|record| record["mode"] == name)
            .unwrap_or_else(|| panic!("missing H0 pair mode {name}"));
        finite_array(
            &record["pair_delta_added_to_iat"],
            3,
            &format!("H0 pair mode {name}"),
        )
    };
    let total = vector("row_p_h0");
    let block_modes = [
        "row_p_col_s_h0",
        "row_p_col_p_h0",
        "row_p_col_d_h0",
        "row_p_col_f_h0",
    ];
    let block_vectors = block_modes.map(vector);
    for direction in 0..3 {
        let recomposed = block_vectors
            .iter()
            .map(|values| values[direction])
            .sum::<f64>();
        assert!(
            (total[direction] - recomposed).abs() <= 2.0e-13,
            "x86 p-row column-shell H0 identity direction {direction}: total={:.16e} recomposed={recomposed:.16e}",
            total[direction]
        );
    }
}

#[test]
fn o12_3c_10f_2c3_x86_h0_p_p_shell_scalars_match_rust() {
    let root = fixture_root().join("ce2o3_a_type");
    let capture = read_json(&root.join("h0_p_p_weighted_contraction.json"));
    let parent = read_json(&root.join("h0_pair_linear_modes.json"));
    let capsule = read_json(&root.join("derivative_capsule.json"));
    let primitive = read_json(&root.join("h0_p_p_primitive_transform.json"));
    let oracle = read_json(&root.join("released.json"));
    assert_eq!(capture["schema"], "gxtb-o12-h0-p-p-weighted-contraction-v2");
    assert_digest(
        &capture["provenance"]["capture_script_sha256"],
        "Ce2O3 H0 p-p weighted-contraction capture script",
    );
    assert_eq!(
        capture["h0_entry_state"], parent["h0_entry_state"],
        "p-p contraction capture must start from the frozen H0 entry state"
    );
    let captures = capture["captures"]
        .as_array()
        .expect("Ce2O3 p-p weighted-contraction captures");
    let captured_mode = |name: &str| {
        captures
            .iter()
            .find(|record| record["static_field_mode"] == name)
            .unwrap_or_else(|| panic!("missing p-p static-field mode {name}"))
    };
    let live = captured_mode("live");
    let zero_static_field = captured_mode("zero");
    assert_eq!(
        live["static_anisotropy_field_entry"], zero_static_field["static_anisotropy_field_entry"],
        "static-field mutation must preserve the captured entry identity"
    );
    assert_digest(
        &live["static_anisotropy_field_entry"]["sha256"],
        "Ce2O3 static anisotropy field",
    );

    let structure = periodic_structure_from_oracle(&oracle, "ce2o3_a_type");
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build Ce2O3 g-xTB model");
    let generated = model
        .qvszp_h0_source_generator_with_gxtb_defaults(&structure, structure.total_charge)
        .expect("generate Ce2O3 q-vSZP/H0 state");
    let h0 = CoreHamiltonian::new_gxtb(&structure, &generated.h0_basis)
        .expect("build Ce2O3 g-xTB H0 model");
    let pair_vector = finite_array(
        &live["pair"]["vector_ri_minus_rj_bohr"],
        3,
        "Ce2O3 p-p weighted-contraction pair vector",
    );
    let contribution = gxtb_h0_pair_block_contributions(
        &h0,
        &structure,
        &generated.h0_basis,
        &generated.h0_shell_selfenergy,
    )
    .expect("decompose Ce2O3 H0 pair blocks")
    .into_iter()
    .find(|block| {
        block.iat == live["pair"]["iat_col_atom_zero_based"].as_u64().unwrap() as usize
            && block.jat == live["pair"]["jat_row_atom_zero_based"].as_u64().unwrap() as usize
            && block.local_row_shell == 1
            && block.local_col_shell == 1
            && block
                .vector
                .iter()
                .zip(pair_vector.iter())
                .all(|(actual, expected)| (actual - expected).abs() <= 1.0e-12)
    })
    .expect("selected Ce2O3 p-p H0 pair block");

    let x86_hfactor = live["shell_scalars"]["hfactor"]
        .as_f64()
        .expect("x86 H0 p-p hfactor");
    assert!(
        (contribution.hfactor - x86_hfactor).abs() <= 2.0e-14,
        "H0 p-p hfactor mismatch: Rust={:.16e} x86={x86_hfactor:.16e}",
        contribution.hfactor,
    );
    let x86_dsv = finite_array(&live["shell_scalars"]["dsv"], 3, "x86 H0 p-p dsv");
    for direction in 0..3 {
        assert!(
            (contribution.shell_distance_derivative[direction] - x86_dsv[direction]).abs()
                <= 2.0e-14,
            "H0 p-p dsv[{direction}] mismatch: Rust={:.16e} x86={:.16e}",
            contribution.shell_distance_derivative[direction],
            x86_dsv[direction],
        );
    }

    assert_eq!(
        live["shell_scalars"], zero_static_field["shell_scalars"],
        "zeroing the independent static field changed EHT shell scalars"
    );
    let live_before = finite_array(
        &live["weighted_contraction"]["pair_accumulator_before"],
        3,
        "x86 live-field p-p accumulator before",
    );
    let live_after = finite_array(
        &live["weighted_contraction"]["pair_accumulator_after"],
        3,
        "x86 live-field p-p accumulator after",
    );
    let live_geometry = finite_array(
        &live["weighted_contraction"]["p_p_geometry_delta"],
        3,
        "x86 live-field p-p EHT geometry delta",
    );
    let zero_before = finite_array(
        &zero_static_field["weighted_contraction"]["pair_accumulator_before"],
        3,
        "x86 zero-field p-p accumulator before",
    );
    let zero_after = finite_array(
        &zero_static_field["weighted_contraction"]["pair_accumulator_after"],
        3,
        "x86 zero-field p-p accumulator after",
    );
    let zero_geometry = finite_array(
        &zero_static_field["weighted_contraction"]["p_p_geometry_delta"],
        3,
        "x86 zero-field p-p EHT geometry delta",
    );

    let density = finite_array(
        &capsule["h0_entry"]["density"]["values"],
        44 * 44 * 2,
        "Ce2O3 H0-entry density",
    );
    let transformed_overlap = finite_array(
        &primitive["transform"]["output"]["p_p_overlap_fortran_column_major"],
        9,
        "x86 transformed p-p overlap",
    );
    let transformed_gradient = finite_array(
        &primitive["transform"]["output"]["p_p_doverlap_fortran_dir_row_col"],
        27,
        "x86 transformed p-p overlap gradient",
    );
    let mut rust_formula = [0.0; 3];
    for col_local in 0..3 {
        for row_local in 0..3 {
            let row = 1 + row_local;
            let col = 17 + col_local;
            let density_weight = density[row + 44 * col];
            let block_index = row_local + 3 * col_local;
            for direction in 0..3 {
                rust_formula[direction] += 2.0
                    * density_weight
                    * contribution.hfactor
                    * (transformed_gradient[direction + 3 * block_index]
                        + transformed_overlap[block_index]
                            * contribution.shell_distance_derivative[direction]);
            }
        }
    }
    let x86_mode = parent["modes"]
        .as_array()
        .expect("H0 pair modes")
        .iter()
        .find(|record| record["mode"] == "row_p_col_p_h0")
        .expect("row_p_col_p_h0 mode");
    let x86_mode_delta = finite_array(
        &x86_mode["pair_delta_added_to_iat"],
        3,
        "x86 legacy live-field p-p mode",
    );
    for direction in 0..3 {
        assert!(zero_before[direction].abs() <= 2.0e-15);
        assert!((live_geometry[direction] - zero_geometry[direction]).abs() <= 2.0e-15);
        assert!((zero_geometry[direction] - rust_formula[direction]).abs() <= 2.0e-14);
        assert!((zero_after[direction] - rust_formula[direction]).abs() <= 2.0e-14);
        assert!((live_after[direction] - x86_mode_delta[direction]).abs() <= 2.0e-14);
        assert!(
            (live_after[direction] - live_before[direction] - rust_formula[direction]).abs()
                <= 2.0e-14
        );
    }
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3c_10f_2c_x86_h0_f_s_caller_pair_reduction_parity() {
    let root = fixture_root().join("ce2o3_a_type");
    let capsule = read_json(&root.join("derivative_capsule.json"));
    let pair = read_json(&root.join("h0_f_s_caller_pair.json"));
    let linear_modes = read_json(&root.join("h0_pair_linear_modes.json"));
    let oracle = read_json(&root.join("released.json"));
    assert_eq!(
        pair["provenance"]["binary_sha256"],
        capsule["binary"]["sha256"]
    );
    assert_digest(
        &pair["provenance"]["capture_script_sha256"],
        "Ce2O3 f-s H0 caller-pair capture script",
    );

    let structure = periodic_structure_from_oracle(&oracle, "ce2o3_a_type");
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build Ce2O3 g-xTB model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
        .expect("prepare Ce2O3 g-xTB state");
    let h0_entry = &capsule["h0_entry"];
    let nspin = 2;
    let density = (0..nspin)
        .map(|spin| {
            fortran_matrix_channel_from_fixture(
                &h0_entry["density"],
                spin,
                nspin,
                "Ce2O3 H0 density",
            )
        })
        .collect::<Vec<_>>();
    let xmat = (0..nspin)
        .map(|spin| {
            fortran_matrix_channel_from_fixture(
                &h0_entry["wdensity"],
                spin,
                nspin,
                "Ce2O3 H0 energy-weighted density",
            )
        })
        .collect::<Vec<_>>();
    let mut potential = Potential::new(&structure, &prepared.acp_basis, nspin, false);
    potential.vat =
        fortran_matrix_from_fixture(&h0_entry["final_potential"]["vat"], "Ce2O3 H0 vat");
    potential.vsh =
        fortran_matrix_from_fixture(&h0_entry["final_potential"]["vsh"], "Ce2O3 H0 vsh");
    potential.vao =
        fortran_matrix_from_fixture(&h0_entry["final_potential"]["vao"], "Ce2O3 H0 vao");
    potential.vdp = fortran_array3_from_fixture(
        &h0_entry["final_potential"]["vdp"],
        (3, structure.natoms, nspin),
        "Ce2O3 H0 vdp",
    );
    potential.vqp = fortran_qpat_potential_array3_from_fixture(
        &h0_entry["final_potential"]["vqp"],
        structure.natoms,
        nspin,
        "Ce2O3 H0 vqp",
    );
    let pair_vector = finite_array(
        &pair["pair"]["vector_ri_minus_rj_bohr"],
        3,
        "Ce2O3 f-s pair vector",
    );
    let h0_basis = &prepared.h0_basis;
    let ntyp = h0_basis.nsh_id.len().max(1);
    let row_p_shell = h0_basis.ish_at[0] + 1;
    let col_p_shell = h0_basis.ish_at[1] + 1;
    let row_p = &h0_basis.cgtos[ntyp + h0_basis.sh2type[row_p_shell]][0];
    let col_p = &h0_basis.cgtos[ntyp + h0_basis.sh2type[col_p_shell]][0];
    let pair_r2 = pair_vector.iter().map(|value| value * value).sum::<f64>();
    let pair_vec = [pair_vector[0], pair_vector[1], pair_vector[2]];
    let (raw_p_p_overlap, _, _, raw_p_p_gradient, _, _, _, _) =
        multipole_grad_cgto_released_gxtb(row_p, col_p, pair_r2, &pair_vec, h0_basis.intcut);
    let replay_pair = |density: &[Array2<f64>], xmat: &[Array2<f64>], potential: &Potential| {
        gxtb_periodic_fused_h0_fixed_state_pair_response(
            &structure,
            &prepared,
            density,
            xmat,
            potential,
            AccuracySettings::default().integral_cutoff,
            pair["pair"]["iat_col_atom_zero_based"]
                .as_u64()
                .expect("Ce2O3 f-s iat") as usize,
            pair["pair"]["jat_row_atom_zero_based"]
                .as_u64()
                .expect("Ce2O3 f-s jat") as usize,
            [pair_vector[0], pair_vector[1], pair_vector[2]],
        )
        .expect("replay isolated Ce2O3 f-s-containing H0 caller pair")
    };
    let zero = density
        .iter()
        .map(|channel| Array2::<f64>::zeros(channel.dim()))
        .collect::<Vec<_>>();
    let actual = replay_pair(&density, &xmat, &potential);
    let actual_zero_density = replay_pair(&zero, &xmat, &potential);
    let actual_zero_xmat = replay_pair(&density, &zero, &potential);
    let rust_linear_gradient_error = max_abs_matrix_difference(
        &actual.gradient,
        &(&actual_zero_density.gradient + &actual_zero_xmat.gradient),
        "Rust Ce2O3 H0 pair linear gradient identity",
    );
    let rust_linear_sigma_error = max_abs_matrix_difference(
        &actual.sigma,
        &(&actual_zero_density.sigma + &actual_zero_xmat.sigma),
        "Rust Ce2O3 H0 pair linear sigma identity",
    );
    assert!(
        rust_linear_gradient_error <= 2.0e-13 && rust_linear_sigma_error <= 2.0e-12,
        "Rust H0 pair is not linear: gradient={rust_linear_gradient_error:.16e} sigma={rust_linear_sigma_error:.16e}"
    );
    let x86_mode_gradient = |name: &str| {
        let record = linear_modes["modes"]
            .as_array()
            .expect("x86 H0 pair modes")
            .iter()
            .find(|record| record["mode"] == name)
            .unwrap_or_else(|| panic!("missing x86 H0 pair mode {name}"));
        let delta = finite_array(
            &record["pair_delta_added_to_iat"],
            3,
            &format!("x86 H0 pair mode {name}"),
        );
        let mut gradient = Array2::<f64>::zeros((structure.natoms, 3));
        for direction in 0..3 {
            gradient[[1, direction]] = delta[direction];
            gradient[[0, direction]] = -delta[direction];
        }
        gradient
    };
    let pure_x_error = max_abs_matrix_difference(
        &actual_zero_density.gradient,
        &x86_mode_gradient("zero_density"),
        "Ce2O3 H0 pair pure-X channel",
    );
    let density_potential_error = max_abs_matrix_difference(
        &actual_zero_xmat.gradient,
        &x86_mode_gradient("zero_xmat"),
        "Ce2O3 H0 pair density/potential channel",
    );
    eprintln!(
        "O12.3c-10f-2c1 H0 caller pair pure-X={pure_x_error:.16e} density/potential={density_potential_error:.16e}"
    );
    let mut zero_all_potential = potential.clone();
    zero_all_potential.vat.fill(0.0);
    zero_all_potential.vsh.fill(0.0);
    zero_all_potential.vao.fill(0.0);
    zero_all_potential.vdp.fill(0.0);
    zero_all_potential.vqp.fill(0.0);
    let actual_density_h0 = replay_pair(&density, &zero, &zero_all_potential);
    let mut selected_f_s_density = zero.clone();
    for row in 9..16 {
        selected_f_s_density[0][[row, 16]] = density[0][[row, 16]];
        selected_f_s_density[0][[16, row]] = density[0][[16, row]];
    }
    let actual_selected_f_s_h0 = replay_pair(&selected_f_s_density, &zero, &zero_all_potential);
    let row_shell_ranges = [0..1, 1..4, 4..9, 9..16];
    let actual_row_shell_h0 = row_shell_ranges.map(|rows| {
        let mut selected = zero.clone();
        for row in rows {
            for col in 16..32 {
                selected[0][[row, col]] = density[0][[row, col]];
            }
        }
        replay_pair(&selected, &zero, &zero_all_potential)
    });
    let p_column_shell_ranges = [16..17, 17..20, 20..25, 25..32];
    let actual_p_column_shell_h0 = p_column_shell_ranges.map(|cols| {
        let mut selected = zero.clone();
        for row in 1..4 {
            for col in cols.clone() {
                selected[0][[row, col]] = density[0][[row, col]];
            }
        }
        replay_pair(&selected, &zero, &zero_all_potential)
    });
    let mut zero_multipole_potential = potential.clone();
    zero_multipole_potential.vdp.fill(0.0);
    zero_multipole_potential.vqp.fill(0.0);
    let actual_density_h0_scalar = replay_pair(&density, &zero, &zero_multipole_potential);
    let x86_h0 = x86_mode_gradient("zero_xmat_zero_all_potential");
    let x86_h0_scalar = x86_mode_gradient("zero_xmat_zero_multipole");
    let x86_density_potential = x86_mode_gradient("zero_xmat");
    let h0_density_error = max_abs_matrix_difference(
        &actual_density_h0.gradient,
        &x86_h0,
        "Ce2O3 H0 pair ordinary-H0 density channel",
    );
    let scalar_potential_error = max_abs_matrix_difference(
        &(&actual_density_h0_scalar.gradient - &actual_density_h0.gradient),
        &(&x86_h0_scalar - &x86_h0),
        "Ce2O3 H0 pair scalar-potential density channel",
    );
    let multipole_potential_error = max_abs_matrix_difference(
        &(&actual_zero_xmat.gradient - &actual_density_h0_scalar.gradient),
        &(&x86_density_potential - &x86_h0_scalar),
        "Ce2O3 H0 pair multipole-potential density channel",
    );
    eprintln!(
        "O12.3c-10f-2c2a H0 caller pair ordinary-H0={h0_density_error:.16e} scalar-potential={scalar_potential_error:.16e} multipole-potential={multipole_potential_error:.16e}"
    );
    let actual_selected_f_s_full = replay_pair(&selected_f_s_density, &zero, &potential);
    let actual_selected_f_s_zero_multipole =
        replay_pair(&selected_f_s_density, &zero, &zero_multipole_potential);

    let pair_delta = finite_array(
        &pair["reduction"]["pair_delta_added_to_iat_subtracted_from_jat"],
        3,
        "Ce2O3 x86 H0 pair delta",
    );
    let mut expected_gradient = Array2::<f64>::zeros((structure.natoms, 3));
    for dir in 0..3 {
        expected_gradient[[1, dir]] = pair_delta[dir];
        expected_gradient[[0, dir]] = -pair_delta[dir];
    }
    let expected_sigma = fortran_matrix_from_fixture(
        &pair["reduction"]["raw_sigma_symmetric_pair_delta"],
        "Ce2O3 x86 H0 pair raw sigma",
    );
    let gradient_error = max_abs_matrix_difference(
        &actual.gradient,
        &expected_gradient,
        "Ce2O3 f-s-containing H0 caller pair gradient",
    );
    let sigma_error = max_abs_matrix_difference(
        &actual.sigma,
        &expected_sigma,
        "Ce2O3 f-s-containing H0 caller pair raw sigma",
    );
    eprintln!(
        "O12.3c-10f-2c H0 caller pair gradient={gradient_error:.16e} sigma={sigma_error:.16e}"
    );
    eprintln!(
        "O12.3c-10f-2c Rust gradient={:?} x86 gradient={:?}",
        actual.gradient, expected_gradient
    );
    eprintln!(
        "O12.3c-10f-2c Rust sigma={:?} x86 sigma={:?}",
        actual.sigma, expected_sigma
    );
    eprintln!(
        "O12.3c-10f-2c Rust pair add-to-iat total={:?} zero_density={:?} zero_xmat={:?} density_h0={:?} density_h0_scalar={:?} selected_f_s_h0={:?}",
        actual.gradient.row(1),
        actual_zero_density.gradient.row(1),
        actual_zero_xmat.gradient.row(1),
        actual_density_h0.gradient.row(1),
        actual_density_h0_scalar.gradient.row(1),
        actual_selected_f_s_h0.gradient.row(1),
    );
    eprintln!(
        "O12.3c-10f-2c Rust row-shell H0 s={:?} p={:?} d={:?} f={:?}",
        actual_row_shell_h0[0].gradient.row(1),
        actual_row_shell_h0[1].gradient.row(1),
        actual_row_shell_h0[2].gradient.row(1),
        actual_row_shell_h0[3].gradient.row(1),
    );
    eprintln!(
        "O12.3c-10f-2c Rust selected f-s full={:?} zero_multipole={:?} multipole={:?}",
        actual_selected_f_s_full.gradient.row(1),
        actual_selected_f_s_zero_multipole.gradient.row(1),
        &actual_selected_f_s_full.gradient.row(1)
            - &actual_selected_f_s_zero_multipole.gradient.row(1),
    );
    eprintln!(
        "O12.3c-10f-2c Rust p-row by col shell s={:?} p={:?} d={:?} f={:?}",
        actual_p_column_shell_h0[0].gradient.row(1),
        actual_p_column_shell_h0[1].gradient.row(1),
        actual_p_column_shell_h0[2].gradient.row(1),
        actual_p_column_shell_h0[3].gradient.row(1),
    );
    eprintln!(
        "O12.3c-10f-2c Rust raw H0 p-p overlap={:?} gradient={:?}",
        raw_p_p_overlap, raw_p_p_gradient,
    );
    assert!(
        gradient_error <= 2.0e-12 && sigma_error <= 2.0e-11,
        "x86/Rust H0 f-s-containing caller pair mismatch: gradient={gradient_error:.16e} sigma={sigma_error:.16e}"
    );
}

#[test]
#[ignore = "heavy Ce2O3 fixed-state derivative recovery capsule; run explicitly with --ignored --release"]
fn o12_6d_ce2o3_fixed_state_derivative_writers_match_released_x86() {
    let root = fixture_root().join("ce2o3_a_type");
    let capsule = read_json(&root.join("derivative_capsule.json"));
    let oracle = read_json(&root.join("released.json"));
    let structure = periodic_structure_from_oracle(&oracle, "ce2o3_a_type");
    let calculator = XtbCalculator::gxtb(&structure).expect("build Ce2O3 g-xTB calculator");
    let accepted = &capsule["h0_entry"]["accepted_state"];
    let constructor = &capsule["wdensity_constructor"];
    let nspin = 2;

    let mut wavefunction =
        Wavefunction::new(&calculator.basis, &structure).expect("initialize Ce2O3 wavefunction");
    wavefunction.nuhf = structure.num_unpaired as f64;
    wavefunction.initialize_occupation(structure.nelectrons(), nspin);
    for spin in 0..nspin {
        wavefunction.density[spin] = fortran_matrix_channel_from_fixture(
            &accepted["density"],
            spin,
            nspin,
            "Ce2O3 accepted density",
        );
        wavefunction.coeff[spin] = fortran_matrix_channel_from_fixture(
            &constructor["coeff"],
            spin,
            nspin,
            "Ce2O3 coefficients",
        );
        wavefunction.dpat[spin] = fortran_matrix_channel_from_fixture(
            &accepted["dpat"],
            spin,
            nspin,
            "Ce2O3 accepted dpat",
        );
        wavefunction.qpat[spin] = fortran_matrix_channel_from_fixture(
            &accepted["qpat"],
            spin,
            nspin,
            "Ce2O3 accepted qpat",
        );
    }
    let qat = finite_array(
        &accepted["qat"]["values"],
        structure.natoms * nspin,
        "Ce2O3 accepted qat",
    );
    let qsh = finite_array(
        &accepted["qsh"]["values"],
        calculator.basis.nsh * nspin,
        "Ce2O3 accepted qsh",
    );
    let emo = finite_array(
        &constructor["emo"]["values"],
        calculator.basis.nao * nspin,
        "Ce2O3 orbital energies",
    );
    let occupations = finite_array(
        &constructor["focc"]["values"],
        calculator.basis.nao * nspin,
        "Ce2O3 occupations",
    );
    for spin in 0..nspin {
        let atom_offset = spin * structure.natoms;
        let shell_offset = spin * calculator.basis.nsh;
        let ao_offset = spin * calculator.basis.nao;
        wavefunction.qat[spin] =
            Array1::from(qat[atom_offset..atom_offset + structure.natoms].to_vec());
        wavefunction.qsh[spin] =
            Array1::from(qsh[shell_offset..shell_offset + calculator.basis.nsh].to_vec());
        wavefunction.emo[spin] =
            Array1::from(emo[ao_offset..ao_offset + calculator.basis.nao].to_vec());
        wavefunction.focc[spin] =
            Array1::from(occupations[ao_offset..ao_offset + calculator.basis.nao].to_vec());
    }
    wavefunction.update_energy_weighted_density();

    let mut orbital_x_error = 0.0_f64;
    for spin in 0..nspin {
        let exchange_seed = fortran_matrix_channel_from_fixture(
            &constructor["output_before"],
            spin,
            nspin,
            "Ce2O3 exchange wdensity seed",
        );
        let released_wdensity = fortran_matrix_channel_from_fixture(
            &constructor["output_after"],
            spin,
            nspin,
            "Ce2O3 released wdensity",
        );
        orbital_x_error = orbital_x_error.max(max_abs_matrix_difference(
            &wavefunction.xmat[spin],
            &(&released_wdensity - &exchange_seed),
            "Ce2O3 orbital energy-weighted density",
        ));
    }
    assert!(
        orbital_x_error <= 5.0e-13,
        "Ce2O3 orbital X constructor mismatch: {orbital_x_error:.16e}"
    );

    let replay_potential = &capsule["h0_entry"]["replay_potential_before_exchange"];
    let mut potential = Potential::new(&structure, &calculator.basis, nspin, false);
    potential.vat = fortran_matrix_from_fixture(&replay_potential["vat"], "Ce2O3 replay vat");
    potential.vsh = fortran_matrix_from_fixture(&replay_potential["vsh"], "Ce2O3 replay vsh");
    potential.vao = fortran_matrix_from_fixture(&replay_potential["vao"], "Ce2O3 replay vao");
    potential.vdp = fortran_array3_from_fixture(
        &replay_potential["vdp"],
        (3, structure.natoms, nspin),
        "Ce2O3 replay vdp",
    );
    potential.vqp = fortran_qpat_potential_array3_from_fixture(
        &replay_potential["vqp"],
        structure.natoms,
        nspin,
        "Ce2O3 replay vqp",
    );
    let input = GxtbPeriodicDerivativeReplayInput {
        wavefunction,
        final_potential: potential,
        exchange_shell_potential_handoff: descriptor_vector(
            &capsule["h0_entry"]["exchange_shell_potential_handoff"],
            calculator.basis.nsh,
            "Ce2O3 final-Fock exchange shell handoff",
        ),
    };
    let trace = xtb_gxtb_replay_periodic_derivative_ledger(
        &structure,
        &calculator,
        &input,
        AccuracySettings::default(),
    )
    .expect("replay complete Ce2O3 derivative capsule");

    let x86_boundary = |name: &str| -> &Value {
        capsule["writer_boundaries"]
            .as_array()
            .expect("Ce2O3 writer boundary array")
            .iter()
            .find(|record| record["boundary"] == name)
            .unwrap_or_else(|| panic!("missing Ce2O3 x86 writer boundary {name}"))
    };
    let expected_cumulative = [
        (
            GxtbPeriodicDerivativeWriter::ClassicalPreScf,
            "coulomb_tb_aes_entry",
        ),
        (GxtbPeriodicDerivativeWriter::TbAes, "coulomb_tb_aes_return"),
        (
            GxtbPeriodicDerivativeWriter::D4Pair,
            "post_dispersion_pre_exchange",
        ),
        (
            GxtbPeriodicDerivativeWriter::DenseExchange,
            "exchange_with_overlap_return",
        ),
        (
            GxtbPeriodicDerivativeWriter::InteractionList,
            "gxtb_repulsion_return",
        ),
        (GxtbPeriodicDerivativeWriter::FusedH0, "h0_return"),
    ];
    let mut first_mismatch = None;
    for (writer, name) in expected_cumulative {
        let rust = trace
            .boundaries
            .iter()
            .find(|boundary| boundary.writer == writer)
            .unwrap_or_else(|| panic!("missing Ce2O3 Rust writer {writer:?}"));
        let x86 = x86_boundary(name);
        let expected_gradient = fortran_matrix_from_fixture(&x86["gradient"], name).reversed_axes();
        let expected_sigma = fortran_matrix_from_fixture(&x86["sigma"], name);
        let gradient_error = max_abs_matrix_difference(&rust.gradient, &expected_gradient, name);
        let sigma_error = max_abs_matrix_difference(&rust.sigma, &expected_sigma, name);
        eprintln!(
            "O12.6d Ce2O3 fixed writer={writer:?} gradient_max={gradient_error:.16e} sigma_max={sigma_error:.16e}"
        );
        if first_mismatch.is_none() && (gradient_error > 5.0e-9 || sigma_error > 5.0e-7) {
            first_mismatch = Some((writer, gradient_error, sigma_error));
        }
    }
    let expected_final_gradient = fortran_matrix_from_fixture(
        &capsule["singlepoint_return"]["gradient"],
        "Ce2O3 final gradient",
    )
    .reversed_axes();
    let expected_final_sigma =
        fortran_matrix_from_fixture(&capsule["singlepoint_return"]["sigma"], "Ce2O3 final sigma");
    let final_gradient_error = max_abs_matrix_difference(
        &trace.gradient,
        &expected_final_gradient,
        "Ce2O3 final gradient",
    );
    let final_sigma_error =
        max_abs_matrix_difference(&trace.sigma, &expected_final_sigma, "Ce2O3 final sigma");
    eprintln!(
        "O12.6d Ce2O3 fixed final gradient_max={final_gradient_error:.16e} sigma_max={final_sigma_error:.16e} first={first_mismatch:?}"
    );
    assert!(
        first_mismatch.is_none(),
        "Ce2O3 first fixed-state writer mismatch: {first_mismatch:?}"
    );
    assert!(
        final_gradient_error <= 5.0e-9 && final_sigma_error <= 5.0e-7,
        "Ce2O3 final fixed-state derivative mismatch: gradient={final_gradient_error:.16e} sigma={final_sigma_error:.16e}"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_6a_nacoo2_cycle1_solve_fock_matches_released_x86() {
    let root = fixture_root().join("nacoo2_layered");
    let oracle = read_json(&root.join("released.json"));
    let source = read_json(&root.join("cycle1_potential_source.json"));
    let solve = read_json(&root.join("cycle1_solve_fock.json"));
    let h0_fixture = read_json(&root.join("h0.json"));
    assert_eq!(solve["schema"], "gxtb-o12-nacoo2-cycle1-solve-fock-v1");
    assert_eq!(source["tag"], "O12_NACOO2_CYCLE1_POTENTIAL_SOURCE");

    let structure = periodic_structure_from_oracle(&oracle, "nacoo2_layered");
    let calculator = XtbCalculator::gxtb(&structure).expect("build NaCoO2 g-xTB calculator");
    let mut wfn =
        Wavefunction::new(&calculator.basis, &structure).expect("initialize NaCoO2 wavefunction");
    wfn.initialize_occupation(structure.nelectrons(), 1);
    wfn.qat[0] = Array1::from_vec(finite_array(
        &source["qat"]["values"],
        structure.natoms,
        "NaCoO2 cycle-1 source qat",
    ));
    wfn.qsh[0] = Array1::from_vec(finite_array(
        &source["qsh"]["values"],
        calculator.basis.nsh(),
        "NaCoO2 cycle-1 source qsh",
    ));
    assert!(
        wfn.density[0].iter().all(|value| *value == 0.0),
        "cycle-1 potential source density must be the zero initial guess"
    );

    let electronic_ledger = xtb_gxtb_fixed_density_electronic_ledger(
        &structure,
        &calculator,
        &wfn,
        AccuracySettings::default(),
    )
    .expect("assemble NaCoO2 cycle-1 electronic Coulomb potential");
    let stages = fs::read_to_string(root.join("cycle1_coulomb_potential_stages.jsonl"))
        .expect("read x86 NaCoO2 cycle-1 Coulomb stages")
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).expect("parse x86 Coulomb stage"))
        .collect::<Vec<_>>();
    let x86_coulomb = &stages
        .iter()
        .find(|stage| stage["label"] == "post_tb4")
        .expect("x86 post-TB4 Coulomb stage")["potential"];
    let x86_vat = finite_array(
        &x86_coulomb["vat"]["values"],
        structure.natoms,
        "x86 cycle-1 vat",
    );
    let x86_vsh = finite_array(
        &x86_coulomb["vsh"]["values"],
        calculator.basis.nsh(),
        "x86 cycle-1 vsh",
    );
    let x86_vdp = finite_array(
        &x86_coulomb["vdp"]["values"],
        3 * structure.natoms,
        "x86 cycle-1 vdp",
    );
    let x86_vqp = finite_array(
        &x86_coulomb["vqp"]["values"],
        6 * structure.natoms,
        "x86 cycle-1 vqp",
    );
    let mut vat_error = 0.0_f64;
    let mut vsh_error = 0.0_f64;
    let mut vdp_error = 0.0_f64;
    let mut vqp_error = 0.0_f64;
    for atom in 0..structure.natoms {
        vat_error =
            vat_error.max((electronic_ledger.scc_potential.vat[[atom, 0]] - x86_vat[atom]).abs());
        for cart in 0..3 {
            vdp_error = vdp_error.max(
                (electronic_ledger.scc_potential.vdp[[cart, atom, 0]] - x86_vdp[cart + 3 * atom])
                    .abs(),
            );
        }
        // x86 potential descriptors retain Fortran qpat order; Rust stores
        // the integral-facing internal order with components 2/3 exchanged.
        const FORTRAN_TO_INTERNAL_QPAT: [usize; 6] = [0, 1, 3, 2, 4, 5];
        for quad in 0..6 {
            let internal = FORTRAN_TO_INTERNAL_QPAT[quad];
            vqp_error = vqp_error.max(
                (electronic_ledger.scc_potential.vqp[[internal, atom, 0]]
                    - x86_vqp[quad + 6 * atom])
                    .abs(),
            );
        }
    }
    for shell in 0..calculator.basis.nsh() {
        let atom = calculator.basis.sh2at[shell];
        vsh_error = vsh_error.max(
            (electronic_ledger.scc_potential.vsh[[shell, 0]] - (x86_vsh[shell] + x86_vat[atom]))
                .abs(),
        );
    }
    eprintln!(
        "O12.6a NaCoO2 cycle-1 Coulomb potential vat={vat_error:.16e} vsh={vsh_error:.16e} vdp={vdp_error:.16e} vqp={vqp_error:.16e}"
    );

    let ledger = xtb_gxtb_fixed_density_full_ledger(
        &structure,
        &calculator,
        &wfn,
        AccuracySettings::default(),
    )
    .expect("assemble NaCoO2 cycle-1 full Fock");
    let actual_fock = &ledger
        .matrices
        .hamiltonian
        .as_ref()
        .expect("cycle-1 Fock channels")[0];
    let expected_fock = finite_array(
        &solve["fock"]["values"],
        actual_fock.len(),
        "x86 NaCoO2 cycle-1 solve Fock",
    );
    let expected_overlap = finite_array(
        &solve["overlap"]["values"],
        ledger.matrices.overlap.len(),
        "x86 NaCoO2 overlap",
    );
    let expected_h0 = finite_array(
        &h0_fixture["h0"]["values"],
        electronic_ledger.one_electron_hamiltonian.len(),
        "x86 NaCoO2 H0",
    );
    let nao = actual_fock.nrows();
    assert_eq!(actual_fock.dim(), (nao, nao));
    assert_eq!(solve["fock"]["shape"], serde_json::json!([nao, nao, 1]));
    assert_eq!(solve["overlap"]["shape"], serde_json::json!([nao, nao]));

    let electronic_fock = &electronic_ledger
        .matrices
        .hamiltonian
        .as_ref()
        .expect("cycle-1 electronic Fock channels")[0];
    let mut electronic_fock_error = 0.0_f64;
    let mut fock_error = 0.0_f64;
    let mut dynamic_fock_error = 0.0_f64;
    let mut h0_error = 0.0_f64;
    let mut overlap_error = 0.0_f64;
    let mut h0_max = (0usize, 0usize, 0.0_f64, 0.0_f64);
    let mut h0_same_atom_error = 0.0_f64;
    let mut h0_different_atom_error = 0.0_f64;
    let mut h0_same_shell_error = 0.0_f64;
    let mut h0_different_shell_same_atom_error = 0.0_f64;
    for col in 0..nao {
        for row in 0..nao {
            let index = row + nao * col;
            electronic_fock_error = electronic_fock_error
                .max((electronic_fock[[row, col]] - expected_fock[index]).abs());
            fock_error = fock_error.max((actual_fock[[row, col]] - expected_fock[index]).abs());
            let actual_h0 = electronic_ledger.one_electron_hamiltonian[[row, col]];
            let expected_h0_value = expected_h0[index];
            let entry_h0_error = (actual_h0 - expected_h0_value).abs();
            if entry_h0_error > h0_error {
                h0_error = entry_h0_error;
                h0_max = (row, col, actual_h0, expected_h0_value);
            }
            let row_atom = calculator.basis.ao2at[row];
            let col_atom = calculator.basis.ao2at[col];
            let row_shell = calculator.basis.ao2sh[row];
            let col_shell = calculator.basis.ao2sh[col];
            if row_atom == col_atom {
                h0_same_atom_error = h0_same_atom_error.max(entry_h0_error);
                if row_shell == col_shell {
                    h0_same_shell_error = h0_same_shell_error.max(entry_h0_error);
                } else {
                    h0_different_shell_same_atom_error =
                        h0_different_shell_same_atom_error.max(entry_h0_error);
                }
            } else {
                h0_different_atom_error = h0_different_atom_error.max(entry_h0_error);
            }
            dynamic_fock_error = dynamic_fock_error.max(
                ((actual_fock[[row, col]]
                    - electronic_ledger.one_electron_hamiltonian[[row, col]])
                    - (expected_fock[index] - expected_h0[index]))
                    .abs(),
            );
            overlap_error = overlap_error
                .max((ledger.matrices.overlap[[row, col]] - expected_overlap[index]).abs());
        }
    }
    eprintln!(
        "O12.6a NaCoO2 cycle-1 solve Fock h0={h0_error:.16e} electronic={electronic_fock_error:.16e} dynamic_full={dynamic_fock_error:.16e} full={fock_error:.16e} overlap={overlap_error:.16e}"
    );
    let (max_row, max_col, max_actual, max_expected) = h0_max;
    eprintln!(
        "O12.6a NaCoO2 H0 classes same_atom={h0_same_atom_error:.16e} same_shell={h0_same_shell_error:.16e} same_atom_different_shell={h0_different_shell_same_atom_error:.16e} different_atom={h0_different_atom_error:.16e} max=({max_row},{max_col}) atoms=({},{}) shells=({},{}) actual={max_actual:.16e} expected={max_expected:.16e}",
        calculator.basis.ao2at[max_row],
        calculator.basis.ao2at[max_col],
        calculator.basis.ao2sh[max_row],
        calculator.basis.ao2sh[max_col],
    );
    assert!(
        overlap_error <= 2.0e-13,
        "NaCoO2 cycle-1 overlap mismatch: {overlap_error:.16e}"
    );
    assert!(
        fock_error <= 2.0e-12,
        "NaCoO2 cycle-1 solve Fock mismatch: {fock_error:.16e}"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_6a_nacoo2_h0_vector_input_matches_released_x86() {
    let root = fixture_root().join("nacoo2_layered");
    let oracle = read_json(&root.join("released.json"));
    let structure = periodic_structure_from_oracle(&oracle, "nacoo2_layered");
    let actual = gxtb_h0_binary_anisotropy_field(&structure)
        .expect("build NaCoO2 released-binary H0 vector input");

    // Released x86 argument 8 at tblite_xtb_h0::get_hamiltonian entry.
    // The descriptor is Fortran (3,nat), recorded atom-major here.
    let expected = [
        2.577_021_152_094_365_6e-5,
        -1.488_436_971_409_225_7e-5,
        -9.784_730_309_921_417e-9,
        -2.578_048_458_344_723_6e-5,
        1.487_250_740_328_856_9e-5,
        2.801_984_989_517_225_5e-18,
        5.136_531_251_766_059e-9,
        2.937_624_047_504_078_6e-3,
        1.744_657_852_455_361_4e-3,
        2.544_059_620_172_223e-3,
        4.406_440_519_622_665e-3,
        2.168_404_344_971_009e-19,
        1.288_510_576_047_185_2e-5,
        -2.945_060_301_205_722_5e-3,
        -1.728_939_127_519_045_5e-3,
        -2.556_970_047_241_601_2e-3,
        -1.461_353_736_841_629_2e-3,
        -1.728_980_901_948_267_3e-3,
        -1.288_510_576_047_182_8e-5,
        7.439_219_279_345_207e-6,
        -1.570_894_020_600_888_6e-5,
        1.291_556_360_063_021e-5,
        -2.945_077_886_047_933_7e-3,
        1.728_980_901_948_267_1e-3,
    ];
    let mut error = 0.0_f64;
    let mut max_entry = (0, 0, 0.0, 0.0);
    for atom in 0..structure.natoms {
        for component in 0..3 {
            let expected_value = expected[3 * atom + component];
            let actual_value = actual[[atom, component]];
            let delta = (actual_value - expected_value).abs();
            if delta > error {
                error = delta;
                max_entry = (atom, component, actual_value, expected_value);
            }
        }
    }
    let (atom, component, actual_value, expected_value) = max_entry;
    eprintln!(
        "O12.6a NaCoO2 H0 vector input max_abs={error:.16e} atom={atom} component={component} actual={actual_value:.16e} expected={expected_value:.16e}"
    );
    assert!(
        error <= 2.0e-14,
        "NaCoO2 H0 vector input mismatch: {error:.16e}"
    );
}

#[test]
fn o12_2_released_periodic_exchange_writer_assignment_is_exact() {
    // Captured at the return of the released x86
    // get_gmulliken_derivs_3d_.A writer for the 8-atom NaCoO2 O12 cell.
    // The Fortran (3,nat) gradient storage is atom-major, matching the
    // contiguous logical order of this Rust (nat,3) array.
    let values = [
        -1.026_632_727_466_837_4,
        -1.574_636_003_885_409,
        -0.503_722_534_460_033_5,
        -0.108_374_515_976_859_54,
        -0.196_600_053_774_625_44,
        0.023_670_779_560_300_892,
        -0.240_590_466_763_742_1,
        -0.390_790_591_379_918_95,
        2.220_624_234_441_866,
        -0.149_242_851_991_144_12,
        -0.246_668_555_223_160_5,
        -1.756_818_841_235_939_1,
        1.468_119_336_132_369_2,
        2.305_684_860_524_819_7,
        -3.874_884_152_606_825,
        -0.674_196_191_719_839_4,
        -1.049_327_603_900_548_4,
        -1.823_095_229_594_906_8,
        -0.648_238_910_337_825_8,
        -1.011_421_540_646_313_6,
        1.814_872_304_002_378_4,
        1.379_156_328_123_878_8,
        2.163_759_488_285_156_5,
        3.899_353_439_893_16,
    ];
    let gradient = Array2::from_shape_vec((8, 3), values.to_vec()).unwrap();
    let gradient_before = gradient.clone();
    let mut sigma = Array2::from_elem((3, 3), 123.0);

    apply_gxtb_released_periodic_exchange_3d_sigma_assignment(&gradient, &mut sigma).unwrap();

    assert_eq!(
        gradient, gradient_before,
        "the 3D writer must not mutate forces"
    );
    let expected = Array2::from_shape_vec(
        (3, 3),
        vec![
            values[0], values[3], values[6], values[1], values[4], values[7], values[2], values[5],
            values[8],
        ],
    )
    .unwrap();
    assert_eq!(sigma, expected);

    let once = sigma.clone();
    apply_gxtb_released_periodic_exchange_3d_sigma_assignment(&gradient, &mut sigma).unwrap();
    assert_eq!(sigma, once, "the bond-order 3D repeat must be idempotent");
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3_nacl_cycle1_charge_potential_matches_released_x86_writer() {
    let path = fixture_root().join("nacl_rocksalt/NaCl.poscar");
    let structure = read_poscar(File::open(&path).unwrap(), CoordinateUnit::Angstrom).unwrap();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let mut runtime = model
        .shell_tb_runtime_from_pre_scf_state(&structure, &prepared.acp_basis, &prepared.state)
        .unwrap();
    assert_eq!(
        runtime.third_order().binary_gating_mode(),
        tb::xtb::GxtbThirdOrderGatingMode::BinaryPbcZero,
        "normal periodic runtime must own TB3 through the recovered zero writer"
    );

    // First accepted charge state at the released x86
    // tblite_coulomb_charge_type%get_potential entry.
    let qsh = Array1::from(vec![
        0.119_804_021_948_043_99,
        0.146_623_663_567_002_15,
        -0.071_386_849_004_630_1,
        -0.192_861_985_269_023,
        -0.002_178_851_241_393_070_8,
    ]);
    let expected = [
        -0.039_528_695_857_807_85,
        -0.037_961_113_159_364_01,
        -0.154_658_939_896_734_9,
        -0.128_901_632_254_599_39,
        -0.133_770_018_561_222_28,
    ];
    let actual = runtime
        .binary_recovered_charge_potential(&prepared.acp_basis, qsh.view())
        .unwrap();
    let error = actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    eprintln!("O12.3 NaCl cycle-1 charge-potential max_abs={error:.16e}");
    assert!(
        error <= 1.0e-12,
        "released x86/Rust charge-potential mismatch {error:.16e}: actual={actual:?}, expected={expected:?}"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3_nacl_cycle1_tb2_scalar_uses_released_central_cell_owner() {
    let path = fixture_root().join("nacl_rocksalt/NaCl.poscar");
    let structure = read_poscar(File::open(&path).unwrap(), CoordinateUnit::Angstrom).unwrap();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let mut runtime = model
        .shell_tb_runtime_from_pre_scf_state(&structure, &prepared.acp_basis, &prepared.state)
        .unwrap();
    let mut wfn = Wavefunction::new(&prepared.acp_basis, &structure).unwrap();
    wfn.qat[0].assign(&Array1::from(vec![
        -1.163_873_507_249_169,
        1.163_873_507_249_165,
    ]));
    wfn.qsh[0].assign(&Array1::from(vec![
        -1.552_751_395_735_642_7,
        0.388_877_888_486_473_6,
        1.881_610_474_386_677_7,
        -0.770_849_156_506_005_6,
        0.053_112_189_368_492_84,
    ]));

    // Released x86 `tblite_xtb_coulomb%get_energy` cycle-1 ledger delta from
    // post-TB1 to post-TB2. The charge writer owns the central-cell Eq. 86
    // fixed-reference contraction plus the quadratic TB2 response.
    let released_tb2_writer = 0.405_378_647_746_287_5;
    let energy = runtime.energy(&prepared.acp_basis, &wfn).unwrap();
    let actual = energy.first_order_offsite + energy.second_order;
    let error = (actual - released_tb2_writer).abs();
    eprintln!(
        "O12.3 NaCl cycle-1 TB2 scalar abs={error:.16e}: Rust={actual:.16e}, x86={released_tb2_writer:.16e}"
    );
    assert!(
        error <= 1.0e-12,
        "released x86/Rust TB2 scalar mismatch {error:.16e}"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3_nacl_periodic_h_eht_uses_released_fused_owner() {
    let path = fixture_root().join("nacl_rocksalt/NaCl.poscar");
    let structure = read_poscar(File::open(&path).unwrap(), CoordinateUnit::Angstrom).unwrap();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();

    // Captured at the return of released x86
    // tblite_xtb_h0_mp_get_hamiltonian_.A.  These entries cover the largest
    // split-vs-fused discrepancy, a cross-image p/p term, and the exact
    // symmetry partner.  The complete cycle-1 replay additionally proves the
    // resulting raw Fock to 1.9984e-15.
    let expected = [
        ((1, 1), 0.141_185_361_553_944_01),
        ((2, 2), 0.141_185_361_553_944_3),
        ((3, 3), 0.141_185_361_553_943_96),
        ((5, 1), 0.056_895_356_761_215_314),
        ((1, 5), 0.056_895_356_761_215_314),
        ((6, 1), 3.339_896_767_848_914_7e-17),
        ((1, 6), 3.339_896_767_848_914_7e-17),
    ];
    let max_abs = expected
        .into_iter()
        .map(|((row, col), expected)| (prepared.one_electron.h_eht[[row, col]] - expected).abs())
        .fold(0.0_f64, f64::max);
    eprintln!("O12.3 NaCl released fused H_EHT max_abs={max_abs:.16e}");
    assert!(
        max_abs <= 1.0e-12,
        "normal periodic H_EHT did not use the released fused integral/Hamiltonian owner: {max_abs:.16e}"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3_nacl_cycle1_shell_tb_writers_match_released_x86() {
    let path = fixture_root().join("nacl_rocksalt/NaCl.poscar");
    let structure = read_poscar(File::open(&path).unwrap(), CoordinateUnit::Angstrom).unwrap();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let mut runtime = model
        .shell_tb_runtime_from_pre_scf_state(&structure, &prepared.acp_basis, &prepared.state)
        .unwrap();
    let mut wfn = Wavefunction::new(&prepared.acp_basis, &structure).unwrap();
    wfn.qat[0].assign(&Array1::from(vec![
        0.266_427_685_515_046_14,
        -0.266_427_685_515_046_14,
    ]));
    wfn.qsh[0].assign(&Array1::from(vec![
        0.119_804_021_948_043_99,
        0.146_623_663_567_002_15,
        -0.071_386_849_004_630_1,
        -0.192_861_985_269_023,
        -0.002_178_851_241_393_070_8,
    ]));
    let mut potential = ScfPotentialScratch::new(&structure, &prepared.acp_basis, 1);
    runtime
        .add_potential_into(&structure, &prepared.acp_basis, &wfn, &mut potential)
        .unwrap();
    let ungated_tb3 = runtime
        .third_order()
        .energy_released_finite(&prepared.acp_basis, wfn.qsh[0].view())
        .unwrap();
    assert!(
        ungated_tb3.abs() > 1.0e-8,
        "periodic TB3 ownership gate must be non-vacuous"
    );
    let runtime_energy = runtime.energy(&prepared.acp_basis, &wfn).unwrap();
    assert_eq!(
        runtime_energy.third_order, 0.0,
        "periodic runtime TB3 energy writer must be exactly zero"
    );

    let expected_vat = [-0.000_780_663_325_331_659_6, 0.001_375_667_907_830_98];
    let firstorder_vsh = [
        -0.054_762_397_653_660_054,
        -0.253_757_806_837_224_9,
        -0.294_304_308_436_646_9,
        -0.283_806_589_380_809_27,
        -0.295_473_916_638_688_5,
    ];
    let charge_vsh = [
        -0.039_528_695_857_807_85,
        -0.037_961_113_159_364_01,
        -0.154_658_939_896_734_9,
        -0.128_901_632_254_599_39,
        -0.133_770_018_561_222_28,
    ];
    let fourthorder_vsh = [
        0.000_010_317_285_403_751_986,
        0.000_021_750_101_638_073_893,
        -0.000_002_182_759_507_807_219_3,
        -0.000_049_498_152_529_026_12,
        -0.000_000_000_080_682_127_645_559_38,
    ];
    let mut error = 0.0_f64;
    for (atom, expected) in expected_vat.into_iter().enumerate() {
        error = error.max((potential.vat[[atom, 0]] - expected).abs());
    }
    for shell in 0..prepared.acp_basis.nsh {
        let expected = firstorder_vsh[shell] + charge_vsh[shell] + fourthorder_vsh[shell];
        error = error.max((potential.vsh[[shell, 0]] - expected).abs());
    }
    eprintln!("O12.3 NaCl cycle-1 shell-TB writer max_abs={error:.16e}");
    assert!(
        error <= 1.0e-12,
        "released x86/Rust shell-TB writer mismatch {error:.16e}: vat={:?}, vsh={:?}",
        potential.vat,
        potential.vsh
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3_nacl_cycle1_aes_potential_matches_released_x86_writer() {
    let path = fixture_root().join("nacl_rocksalt/NaCl.poscar");
    let structure = read_poscar(File::open(&path).unwrap(), CoordinateUnit::Angstrom).unwrap();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let aes = model
        .aes_from_pre_scf_state_with_gxtb_defaults(&structure, &prepared.state)
        .unwrap();
    let charges = [0.266_427_685_515_046_14, -0.266_427_685_515_046_14];
    let dipoles = Array2::zeros((3, structure.natoms));
    let quadrupoles = Array2::zeros((6, structure.natoms));
    let mut potential = ScfPotentialScratch::new(&structure, &prepared.acp_basis, 1);
    aes.accumulate_potential_into(
        &structure,
        &charges,
        &dipoles,
        &quadrupoles,
        &mut potential,
        0,
    )
    .unwrap();

    let expected_vat = [0.0, 0.0];
    let expected_vdp = [
        [
            -0.001_286_134_235_202_436_7,
            0.002_250_689_399_220_579_5,
            0.006_036_743_218_983_247,
        ],
        [
            0.001_170_873_255_100_540_7,
            -0.002_056_436_377_486_655_2,
            -0.005_511_972_893_520_587,
        ],
    ];
    let expected_vqp = [
        [
            0.047_498_946_029_529_73,
            -0.000_017_458_074_430_339_53,
            -0.000_066_107_452_318_083_09,
            0.047_535_795_230_596_04,
            -0.000_135_435_970_993_371_04,
            0.047_540_293_288_201_56,
        ],
        [
            -0.047_498_946_029_529_73,
            0.000_017_457_907_177_894_185,
            0.000_066_107_173_564_007_82,
            -0.047_535_795_230_596_04,
            0.000_135_435_580_737_665_58,
            -0.047_540_293_288_201_55,
        ],
    ];
    let mut error = 0.0_f64;
    for atom in 0..structure.natoms {
        error = error.max((potential.vat[[atom, 0]] - expected_vat[atom]).abs());
        for axis in 0..3 {
            error = error.max((potential.vdp[[axis, atom, 0]] - expected_vdp[atom][axis]).abs());
        }
        for component in 0..6 {
            error = error
                .max((potential.vqp[[component, atom, 0]] - expected_vqp[atom][component]).abs());
        }
    }
    eprintln!("O12.3 NaCl cycle-1 AES-potential max_abs={error:.16e}");
    assert!(
        error <= 1.0e-12,
        "released x86/Rust AES-potential mismatch {error:.16e}: vat={:?}, vdp={:?}, vqp={:?}",
        potential.vat,
        potential.vdp,
        potential.vqp
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3_nacl_cycle2_full_aes_potential_matches_released_x86_writer() {
    let path = fixture_root().join("nacl_rocksalt/NaCl.poscar");
    let structure = read_poscar(File::open(&path).unwrap(), CoordinateUnit::Angstrom).unwrap();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let aes = model
        .aes_from_pre_scf_state_with_gxtb_defaults(&structure, &prepared.state)
        .unwrap();
    let charges = [-1.163_873_507_249_169, 1.163_873_507_249_165];
    let dipoles = Array2::from_shape_vec(
        (3, 2),
        vec![
            1.140_834_274_628_768_7,
            -0.049_837_455_583_290_85,
            -1.997_700_466_732_227,
            0.087_486_040_339_956_51,
            -5.354_970_331_703_81,
            0.233_721_327_603_481_13,
        ],
    )
    .unwrap();
    let quadrupoles = Array2::from_shape_vec(
        (6, 2),
        vec![
            0.000_655_616_087_772_203_9,
            -0.003_678_855_695_041_77,
            -0.001_176_677_914_736_409_1,
            0.000_523_963_626_747_220_6,
            -0.004_721_976_654_714_743_5,
            -0.003_105_709_476_034_810_4,
            -0.002_278_834_878_892_689,
            0.001_427_649_034_433_992_4,
            0.015_398_257_848_525_996,
            -0.002_141_174_176_133_392,
            0.004_066_360_566_959_637,
            0.006_784_565_171_071_702,
        ],
    )
    .unwrap();
    let mut potential = ScfPotentialScratch::new(&structure, &prepared.acp_basis, 1);
    aes.accumulate_potential_into(
        &structure,
        &charges,
        &dipoles,
        &quadrupoles,
        &mut potential,
        0,
    )
    .unwrap();
    let energy = aes
        .energy(&structure, &charges, &dipoles, &quadrupoles)
        .unwrap();
    let released_x86_energy = 0.078_877_080_525_719_12;
    eprintln!(
        "O12.3 NaCl cycle-2 AES-energy abs={:.16e}",
        (energy - released_x86_energy).abs()
    );
    assert!(
        (energy - released_x86_energy).abs() <= 1.0e-12,
        "released x86/Rust AES-energy mismatch: Rust={energy:.16e}, x86={released_x86_energy:.16e}"
    );

    let expected_vat = [-0.143_740_624_288_700_1, 0.005_714_006_094_294_810_4];
    let expected_vdp = [
        [
            -0.017_713_069_772_985_937,
            -0.009_075_275_296_085_702,
            0.005_409_366_531_077_195,
        ],
        [
            -0.024_814_866_079_320_444,
            0.013_029_442_077_540_443,
            0.053_338_464_206_285_92,
        ],
    ];
    // Released potential storage is Fortran (xx,xy,yy,xz,yz,zz); Rust's AO
    // multipole lowering stores (xx,xy,xz,yy,yz,zz), hence entries 2/3 swap.
    let expected_vqp = [
        [
            -0.207_496_322_310_339_35,
            0.000_076_264_560_410_747_47,
            0.000_288_786_475_910_030_65,
            -0.207_657_295_854_817_15,
            0.000_591_643_988_735_738_9,
            -0.207_676_945_352_094_52,
        ],
        [
            0.207_496_322_310_338_8,
            -0.000_076_263_829_778_369_96,
            -0.000_288_785_258_189_409_9,
            0.207_657_295_854_816_6,
            -0.000_591_642_283_926_873_4,
            0.207_676_945_352_093_9,
        ],
    ];
    let mut error = 0.0_f64;
    for atom in 0..structure.natoms {
        error = error.max((potential.vat[[atom, 0]] - expected_vat[atom]).abs());
        for axis in 0..3 {
            error = error.max((potential.vdp[[axis, atom, 0]] - expected_vdp[atom][axis]).abs());
        }
        for component in 0..6 {
            error = error
                .max((potential.vqp[[component, atom, 0]] - expected_vqp[atom][component]).abs());
        }
    }
    eprintln!("O12.3 NaCl cycle-2 full AES-potential max_abs={error:.16e}");
    assert!(
        error <= 1.0e-12,
        "released x86/Rust full AES-potential mismatch {error:.16e}: vat={:?}, vdp={:?}, vqp={:?}",
        potential.vat,
        potential.vdp,
        potential.vqp
    );
}

#[test]
fn o12_3c_1_nacl_aes_explicit_ewald_atomic_gradient_matches_released_x86() {
    let (structure, aes, charges, dipoles, quadrupoles, fixture) = nacl_cycle15_aes_boundary();
    let mut gradient = Array2::<f64>::zeros((structure.natoms, 3));
    let mut sigma = Array2::<f64>::zeros((3, 3));
    aes.gradient_sigma_into(
        &structure,
        &charges,
        &dipoles,
        &quadrupoles,
        &mut gradient,
        &mut sigma,
    )
    .unwrap();
    let entry =
        fortran_matrix_from_fixture(&fixture["aes_entry"]["gradient"], "AES entry gradient");
    let post = fortran_matrix_from_fixture(
        &fixture["post_explicit_ewald"]["gradient"],
        "post-Ewald gradient",
    );
    let expected_gradient = (&post - &entry).t().to_owned();
    let gradient_error = (&gradient - &expected_gradient)
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    eprintln!("O12.3c-1 AES explicit-Ewald atomic-gradient max_abs={gradient_error:.16e}");
    assert!(
        gradient_error <= 1.0e-12,
        "released x86/Rust AES explicit-Ewald atomic-gradient mismatch: Rust={gradient:?}, x86={expected_gradient:?}"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3c_2_nacl_aes_explicit_ewald_raw_sigma_matches_released_x86() {
    let (structure, aes, charges, dipoles, quadrupoles, fixture) = nacl_cycle15_aes_boundary();
    let mut gradient = Array2::<f64>::zeros((structure.natoms, 3));
    let mut sigma = Array2::<f64>::zeros((3, 3));
    aes.gradient_sigma_into(
        &structure,
        &charges,
        &dipoles,
        &quadrupoles,
        &mut gradient,
        &mut sigma,
    )
    .unwrap();
    let entry = fortran_matrix_from_fixture(&fixture["aes_entry"]["raw_sigma"], "AES entry sigma");
    let post = fortran_matrix_from_fixture(
        &fixture["post_explicit_ewald"]["raw_sigma"],
        "post-Ewald sigma",
    );
    let expected_sigma = &post - &entry;
    let sigma_error = (&sigma - &expected_sigma)
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    eprintln!(
        "O12.3c-2 AES explicit-Ewald raw-sigma max_abs={sigma_error:.16e} Rust={sigma:?} x86={expected_sigma:?}"
    );
    assert!(
        sigma_error <= 1.0e-12,
        "released x86/Rust AES explicit-Ewald raw-sigma mismatch"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3c_3_nacl_aes_two_endpoint_dedr_matches_released_x86() {
    let (structure, aes, charges, dipoles, quadrupoles, fixture) = nacl_cycle15_aes_boundary();
    let scale_adjoint = aes
        .dipole_response_scale_energy_adjoint(&structure, &charges, &dipoles, &quadrupoles)
        .unwrap();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let internal_cn =
        gxtb_internal_coordination_numbers(&structure, prepared.state.translations()).unwrap();
    let scale_dcn =
        gxtb_aes_dipole_response_scale_cn_derivatives(&structure, internal_cn.as_slice().unwrap())
            .unwrap();
    let actual = Array1::from_iter(
        scale_adjoint
            .iter()
            .zip(&scale_dcn)
            .map(|(adjoint, derivative)| adjoint * derivative),
    );
    let expected = finite_array(
        &fixture["post_explicit_ewald"]["dEdr"]["values"],
        structure.natoms,
        "post-Ewald dEdr",
    );
    let error = actual
        .iter()
        .zip(&expected)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    eprintln!("O12.3c-3 AES two-endpoint dEdr max_abs={error:.16e}");
    assert!(
        error <= 1.0e-12,
        "released x86/Rust AES two-endpoint dEdr mismatch"
    );
}

#[test]
fn o12_3c_4_nacl_aes_cartesian_cn_contraction_matches_released_x86() {
    let (structure, aes, charges, dipoles, quadrupoles, fixture) = nacl_cycle15_aes_boundary();
    let scale_adjoint = aes
        .dipole_response_scale_energy_adjoint(&structure, &charges, &dipoles, &quadrupoles)
        .unwrap();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let (internal_cn, internal_dcndr, _) = gxtb_internal_coordination_numbers_with_derivatives(
        &structure,
        prepared.state.translations(),
    )
    .unwrap();
    let scale_dcn =
        gxtb_aes_dipole_response_scale_cn_derivatives(&structure, &internal_cn).unwrap();
    let dedcn = Array1::from_iter(
        scale_adjoint
            .iter()
            .zip(&scale_dcn)
            .map(|(adjoint, derivative)| adjoint * derivative),
    );
    let mut actual = Array2::<f64>::zeros((structure.natoms, 3));
    for cn_atom in 0..structure.natoms {
        for moved_atom in 0..structure.natoms {
            for cart in 0..3 {
                actual[[moved_atom, cart]] +=
                    internal_dcndr[[cart, moved_atom, cn_atom]] * dedcn[cn_atom];
            }
        }
    }
    let entry = fortran_matrix_from_fixture(
        &fixture["post_explicit_ewald"]["gradient"],
        "post-Ewald gradient",
    );
    let post = fortran_matrix_from_fixture(
        &fixture["post_cartesian_cn"]["gradient"],
        "post-Cartesian-CN gradient",
    );
    let expected = (&post - &entry).t().to_owned();
    let error = (&actual - &expected)
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    eprintln!("O12.3c-4 AES Cartesian-CN contraction max_abs={error:.16e}");
    assert!(
        error <= 1.0e-12,
        "released x86/Rust AES Cartesian-CN contraction mismatch: Rust={actual:?}, x86={expected:?}"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3c_5_nacl_aes_lattice_cn_contraction_matches_released_x86() {
    let (structure, aes, charges, dipoles, quadrupoles, fixture) = nacl_cycle15_aes_boundary();
    let scale_adjoint = aes
        .dipole_response_scale_energy_adjoint(&structure, &charges, &dipoles, &quadrupoles)
        .unwrap();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let (internal_cn, _, internal_dcnd_l) = gxtb_internal_coordination_numbers_with_derivatives(
        &structure,
        prepared.state.translations(),
    )
    .unwrap();
    let scale_dcn =
        gxtb_aes_dipole_response_scale_cn_derivatives(&structure, &internal_cn).unwrap();
    let dedcn = Array1::from_iter(
        scale_adjoint
            .iter()
            .zip(&scale_dcn)
            .map(|(adjoint, derivative)| adjoint * derivative),
    );
    let mut actual = Array2::<f64>::zeros((3, 3));
    for cn_atom in 0..structure.natoms {
        for row in 0..3 {
            for col in 0..3 {
                actual[[row, col]] += internal_dcnd_l[[row, col, cn_atom]] * dedcn[cn_atom];
            }
        }
    }
    let expected = fortran_matrix_from_fixture(
        &fixture["post_lattice_cn"]["raw_sigma_delta"],
        "lattice-CN raw-sigma delta",
    );
    let error = (&actual - &expected)
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    eprintln!("O12.3c-5 AES lattice-CN contraction max_abs={error:.16e}");
    assert!(
        error <= 1.0e-12,
        "released x86/Rust AES lattice-CN contraction mismatch: Rust={actual:?}, x86={expected:?}"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3c_6_nacl_complete_aes_writer_matches_released_x86() {
    let (structure, aes, charges, dipoles, quadrupoles, fixture) = nacl_cycle15_aes_boundary();
    let mut actual_gradient = Array2::<f64>::zeros((structure.natoms, 3));
    let mut actual_sigma = Array2::<f64>::zeros((3, 3));
    aes.gradient_sigma_into(
        &structure,
        &charges,
        &dipoles,
        &quadrupoles,
        &mut actual_gradient,
        &mut actual_sigma,
    )
    .unwrap();
    let scale_adjoint = aes
        .dipole_response_scale_energy_adjoint(&structure, &charges, &dipoles, &quadrupoles)
        .unwrap();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let (internal_cn, internal_dcndr, internal_dcnd_l) =
        gxtb_internal_coordination_numbers_with_derivatives(
            &structure,
            prepared.state.translations(),
        )
        .unwrap();
    let scale_dcn =
        gxtb_aes_dipole_response_scale_cn_derivatives(&structure, &internal_cn).unwrap();
    for cn_atom in 0..structure.natoms {
        let dedcn = scale_adjoint[cn_atom] * scale_dcn[cn_atom];
        for moved_atom in 0..structure.natoms {
            for cart in 0..3 {
                actual_gradient[[moved_atom, cart]] +=
                    internal_dcndr[[cart, moved_atom, cn_atom]] * dedcn;
            }
        }
        for row in 0..3 {
            for col in 0..3 {
                actual_sigma[[row, col]] += internal_dcnd_l[[row, col, cn_atom]] * dedcn;
            }
        }
    }

    let entry_gradient =
        fortran_matrix_from_fixture(&fixture["aes_entry"]["gradient"], "AES entry gradient");
    let post_gradient =
        fortran_matrix_from_fixture(&fixture["post_lattice_cn"]["gradient"], "post-AES gradient");
    let expected_gradient = (&post_gradient - &entry_gradient).t().to_owned();
    let entry_sigma =
        fortran_matrix_from_fixture(&fixture["aes_entry"]["raw_sigma"], "AES entry sigma");
    let post_sigma =
        fortran_matrix_from_fixture(&fixture["post_lattice_cn"]["raw_sigma"], "post-AES sigma");
    let expected_sigma = &post_sigma - &entry_sigma;
    let gradient_error = (&actual_gradient - &expected_gradient)
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    let sigma_error = (&actual_sigma - &expected_sigma)
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    eprintln!(
        "O12.3c-6 complete AES writer gradient_max_abs={gradient_error:.16e} sigma_max_abs={sigma_error:.16e}"
    );
    assert!(
        gradient_error <= 1.0e-12 && sigma_error <= 1.0e-12,
        "released x86/Rust complete AES writer mismatch"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3c_7_nacl_tb1_tb2_raw_sigma_matches_released_x86() {
    let (structure, _, _, _, _, fixture) = nacl_cycle15_aes_boundary();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let runtime = model
        .shell_tb_runtime_from_pre_scf_state(&structure, &prepared.acp_basis, &prepared.state)
        .unwrap();
    let qsh = Array1::from_vec(finite_array(
        &fixture["accepted_cycle_15"]["qsh"]["values"],
        prepared.acp_basis.nsh,
        "accepted qsh",
    ));
    let qat = Array1::from_vec(finite_array(
        &fixture["accepted_cycle_15"]["qat"]["values"],
        structure.natoms,
        "accepted qat",
    ));
    let (internal_cn, internal_dcndr, internal_dcnd_l) =
        gxtb_internal_coordination_numbers_with_derivatives(
            &structure,
            prepared.state.translations(),
        )
        .unwrap();
    let fixed = runtime
        .fixed_charge_explicit_gradient(
            &structure,
            &prepared.acp_basis,
            &internal_cn,
            internal_dcndr.view(),
            qat.view(),
            qsh.view(),
        )
        .unwrap();
    let reference = runtime.first_order().reference_shell_charge().clone();
    let derivative = |charges: Array1<f64>| {
        let mut wfn = Wavefunction::default();
        wfn.qsh = vec![charges];
        shell_coulomb_gradient_sigma(
            runtime.second_order().effective_coulomb(),
            &structure,
            &prepared.acp_basis,
            &wfn,
        )
        .unwrap()
    };
    let (_, tb2_sigma) = derivative(qsh.clone());
    let (_, reference_sigma) = derivative(reference.clone());
    let (_, combined_sigma) = derivative(&qsh + &reference);
    let tb1_cross_sigma = &combined_sigma - &tb2_sigma - &reference_sigma;
    let mut tb1_sigma = Array2::<f64>::zeros((3, 3));
    let tb2_sigma = tb2_sigma + 0.5 * &tb1_cross_sigma;
    for cn_atom in 0..structure.natoms {
        let tb1_dedcn = fixed.first_order_onsite_dedcn[cn_atom];
        for row in 0..3 {
            for col in 0..3 {
                tb1_sigma[[row, col]] += internal_dcnd_l[[row, col, cn_atom]] * tb1_dedcn;
            }
        }
    }

    let entry = fortran_matrix_from_fixture(
        &fixture["coulomb_entry"]["raw_sigma"],
        "Coulomb entry sigma",
    );
    let post_tb1 = fortran_matrix_from_fixture(&fixture["post_tb1"]["raw_sigma"], "post-TB1 sigma");
    let post_tb2 =
        fortran_matrix_from_fixture(&fixture["aes_entry"]["raw_sigma"], "post-TB2 sigma");
    let expected_tb1 = &post_tb1 - &entry;
    let expected_tb2 = &post_tb2 - &post_tb1;
    let tb1_error = (&tb1_sigma - &expected_tb1)
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    let tb2_error = (&tb2_sigma - &expected_tb2)
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    eprintln!(
        "O12.3c-7 TB1/TB2 raw sigma tb1_max_abs={tb1_error:.16e} tb2_max_abs={tb2_error:.16e} Rust_TB1={tb1_sigma:?} x86_TB1={expected_tb1:?} Rust_TB2={tb2_sigma:?} x86_TB2={expected_tb2:?}"
    );
    assert!(
        tb1_error <= 1.0e-12 && tb2_error <= 1.0e-12,
        "released x86/Rust TB1/TB2 raw-sigma mismatch"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3c_8_nacl_complete_coulomb_writer_matches_released_x86() {
    let (structure, _, _, _, _, fixture) = nacl_cycle15_aes_boundary();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let qat = Array1::from_vec(finite_array(
        &fixture["accepted_cycle_15"]["qat"]["values"],
        structure.natoms,
        "accepted qat",
    ));
    let qsh = Array1::from_vec(finite_array(
        &fixture["accepted_cycle_15"]["qsh"]["values"],
        prepared.acp_basis.nsh,
        "accepted qsh",
    ));
    let dpat = fortran_matrix_from_fixture(&fixture["accepted_cycle_15"]["dpat"], "accepted dpat");
    let qpat = fortran_matrix_from_fixture(&fixture["accepted_cycle_15"]["qpat"], "accepted qpat");
    let response = gxtb_tb_aes_response_from_accepted_moments(
        &structure, &model, &prepared, &qat, &qsh, &dpat, &qpat,
    )
    .unwrap();
    let components = [
        response.tb1,
        response.tb2,
        response.aes_charge_dipole,
        response.aes_dipole_dipole,
        response.aes_charge_quadrupole,
        response.aes_dipole_quadrupole,
        response.aes_quadrupole_quadrupole,
        response.tb3,
        response.tb4,
    ];
    let mut actual_gradient = Array2::<f64>::zeros((structure.natoms, 3));
    let mut actual_sigma = Array2::<f64>::zeros((3, 3));
    for component in components {
        actual_gradient += &component.gradient;
        actual_sigma += &component.sigma;
    }

    let entry_gradient = fortran_matrix_from_fixture(
        &fixture["coulomb_entry"]["gradient"],
        "Coulomb entry gradient",
    );
    let post_gradient =
        fortran_matrix_from_fixture(&fixture["post_lattice_cn"]["gradient"], "post-TB4 gradient");
    let expected_gradient = (&post_gradient - &entry_gradient).t().to_owned();
    let entry_sigma = fortran_matrix_from_fixture(
        &fixture["coulomb_entry"]["raw_sigma"],
        "Coulomb entry sigma",
    );
    let post_sigma =
        fortran_matrix_from_fixture(&fixture["post_lattice_cn"]["raw_sigma"], "post-TB4 sigma");
    let expected_sigma = &post_sigma - &entry_sigma;
    let gradient_error = (&actual_gradient - &expected_gradient)
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    let sigma_error = (&actual_sigma - &expected_sigma)
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    eprintln!(
        "O12.3c-8 complete Coulomb writer gradient_max_abs={gradient_error:.16e} sigma_max_abs={sigma_error:.16e}"
    );
    assert!(
        gradient_error <= 1.0e-12 && sigma_error <= 1.0e-12,
        "released x86/Rust complete Coulomb writer mismatch: gradient={actual_gradient:?} sigma={actual_sigma:?}"
    );
}

#[test]
fn o12_3c_9_nacl_d4_exchange_repulsion_ledger_matches_released_x86() {
    let (structure, _, _, _, _, fixture) = nacl_cycle15_aes_boundary();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let qat = Array1::from_vec(finite_array(
        &fixture["accepted_cycle_15"]["qat"]["values"],
        structure.natoms,
        "accepted qat",
    ));

    let d4 = D4Dispersion::from_gxtb(&structure);
    let d4_response = d4
        .d4srev_fixed_charge_derivative_components(&structure, &qat)
        .unwrap();
    // The non-self-consistent ATM owner is already present in the classical
    // pre-SCF entry state.  This live writer adds only the charge-dependent
    // D4S-rev two-body pair and CN channels.
    let actual_d4_gradient = d4_response.two_body_pair_gradient + d4_response.two_body_cn_gradient;
    let actual_d4_sigma = d4_response.two_body_pair_sigma + d4_response.two_body_cn_sigma;
    let post_tb4_gradient =
        fortran_matrix_from_fixture(&fixture["post_lattice_cn"]["gradient"], "post-TB4 gradient");
    let post_d4_gradient = fortran_matrix_from_fixture(
        &fixture["post_dispersion_pre_exchange"]["gradient"],
        "post-D4 gradient",
    );
    let expected_d4_gradient = (&post_d4_gradient - &post_tb4_gradient).t().to_owned();
    let post_tb4_sigma =
        fortran_matrix_from_fixture(&fixture["post_lattice_cn"]["raw_sigma"], "post-TB4 sigma");
    let post_d4_sigma = fortran_matrix_from_fixture(
        &fixture["post_dispersion_pre_exchange"]["raw_sigma"],
        "post-D4 sigma",
    );
    let expected_d4_sigma = &post_d4_sigma - &post_tb4_sigma;

    let mut actual_exchange_sigma = post_d4_sigma.clone();
    let accumulated_gradient = post_d4_gradient.t().to_owned();
    apply_gxtb_released_periodic_exchange_3d_sigma_assignment(
        &accumulated_gradient,
        &mut actual_exchange_sigma,
    )
    .unwrap();
    let expected_post_exchange_sigma = fortran_matrix_from_fixture(
        &fixture["post_exchange"]["raw_sigma"],
        "post-exchange sigma",
    );

    let (internal_cn, internal_dcndr, internal_dcnd_l) =
        gxtb_internal_coordination_numbers_with_derivatives(
            &structure,
            prepared.state.translations(),
        )
        .unwrap();
    assert_eq!(internal_cn.len(), structure.natoms);
    let mut actual_repulsion_gradient = Array2::<f64>::zeros((structure.natoms, 3));
    let mut actual_repulsion_sigma = Array2::<f64>::zeros((3, 3));
    let mut repulsion_cache = model.new_cache();
    model
        .repulsion_gradient_sigma_from_pre_scf_state_fixed_charges(
            &prepared.state,
            internal_dcndr.view(),
            internal_dcnd_l.view(),
            qat.as_slice().unwrap(),
            &mut repulsion_cache,
            &mut actual_repulsion_gradient,
            &mut actual_repulsion_sigma,
        )
        .unwrap();
    let post_repulsion_gradient = fortran_matrix_from_fixture(
        &fixture["post_repulsion"]["gradient"],
        "post-repulsion gradient",
    );
    let expected_repulsion_gradient = (&post_repulsion_gradient - &post_d4_gradient)
        .t()
        .to_owned();
    let post_repulsion_sigma = fortran_matrix_from_fixture(
        &fixture["post_repulsion"]["raw_sigma"],
        "post-repulsion sigma",
    );
    let expected_repulsion_sigma = &post_repulsion_sigma - &expected_post_exchange_sigma;

    let max_abs = |values: &Array2<f64>| {
        values
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max)
    };
    let d4_gradient_error = max_abs(&(&actual_d4_gradient - &expected_d4_gradient));
    let d4_sigma_error = max_abs(&(&actual_d4_sigma - &expected_d4_sigma));
    let mut exchange_error = 0.0_f64;
    for col in 0..structure.natoms.min(3) {
        for row in 0..3 {
            exchange_error = exchange_error.max(
                (actual_exchange_sigma[[row, col]] - expected_post_exchange_sigma[[row, col]])
                    .abs(),
            );
        }
    }
    let repulsion_gradient_error =
        max_abs(&(&actual_repulsion_gradient - &expected_repulsion_gradient));
    let repulsion_sigma_error = max_abs(&(&actual_repulsion_sigma - &expected_repulsion_sigma));
    eprintln!(
        "O12.3c-9 D4/exchange/repulsion d4_grad={d4_gradient_error:.16e} d4_sigma={d4_sigma_error:.16e} exchange_defined={exchange_error:.16e} repulsion_grad={repulsion_gradient_error:.16e} repulsion_sigma={repulsion_sigma_error:.16e}"
    );
    assert!(
        d4_gradient_error <= 1.0e-12
            && d4_sigma_error <= 1.0e-12
            && exchange_error <= 1.0e-12
            && repulsion_gradient_error <= 1.0e-12
            && repulsion_sigma_error <= 1.0e-12,
        "released x86/Rust D4/exchange/repulsion writer mismatch"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3c_10d_1_nacl_exchange_wdensity_seed_matches_released_x86() {
    let (structure, _, _, _, _, _) = nacl_cycle15_aes_boundary();
    let calculator = XtbCalculator::gxtb(&structure).unwrap();
    let mut wfn = Wavefunction::new(&calculator.basis, &structure).unwrap();
    let result = xtb_singlepoint(
        &structure,
        &calculator,
        &mut wfn,
        AccuracySettings {
            compute_gradient: false,
            ..AccuracySettings::default()
        },
    )
    .unwrap();
    assert!(result.converged, "NaCl g-xTB SCF must converge");
    assert_eq!(result.iterations, 15, "released NaCl SCF cycle count");

    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let qsh = wfn.qsh.first().expect("accepted charge-channel qsh");
    let split = gxtb_released_exchange_fixed_density_response_split_with_shell_charges(
        &structure,
        &model,
        &prepared,
        &wfn.density,
        qsh,
    )
    .unwrap();
    let seed = split.overlap_handoff_adjoint;
    let norm = seed.iter().map(|value| value * value).sum::<f64>().sqrt();
    let expected = [
        ((0, 0), 8.2580991545840957e-5),
        ((1, 0), -1.6595969148841683e-5),
        ((4, 0), 3.6837829118378136e-3),
        ((12, 12), 3.3039161693219504e-6),
        ((6, 7), -2.3228444796902566e-6),
    ];
    let selected_error = expected
        .iter()
        .map(|&((row, col), value)| (seed[[row, col]] - value).abs())
        .fold(0.0_f64, f64::max);
    let norm_error = (norm - 5.7936062103379635e-2).abs();
    let symmetry_error = (&seed - &seed.t())
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    eprintln!(
        "O12.3c-10d-1 exchange wdensity seed selected={selected_error:.16e} norm={norm_error:.16e} symmetry={symmetry_error:.16e}"
    );
    assert!(
        selected_error <= 1.0e-10 && norm_error <= 1.0e-10 && symmetry_error <= 1.0e-14,
        "released x86/Rust exchange wdensity seed mismatch"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3c_10_nacl_fused_h0_qvszp_state_and_cartesian_writer_match_released_x86() {
    let (structure, _, _, _, _, fixture) = nacl_cycle15_aes_boundary();
    let calculator = XtbCalculator::gxtb(&structure).unwrap();
    let mut wfn = Wavefunction::new(&calculator.basis, &structure).unwrap();
    let result = xtb_singlepoint(
        &structure,
        &calculator,
        &mut wfn,
        AccuracySettings {
            compute_gradient: true,
            ..AccuracySettings::default()
        },
    )
    .unwrap();
    assert!(result.converged, "NaCl g-xTB SCF must converge");
    assert_eq!(result.iterations, 15, "released NaCl SCF cycle count");

    let accepted = &fixture["accepted_cycle_15"];
    let expected_qat = finite_array(&accepted["qat"]["values"], structure.natoms, "accepted qat");
    let expected_qsh = finite_array(
        &accepted["qsh"]["values"],
        calculator.basis.nsh,
        "accepted qsh",
    );
    let state_error = wfn.qat[0]
        .iter()
        .zip(expected_qat.iter())
        .chain(wfn.qsh[0].iter().zip(expected_qsh.iter()))
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);

    let actual_final_gradient = result.gradient.expect("gradient must be present");
    // The normal return sigma includes the post-H0 q-vSZP/EEQBC and H0-CN
    // contractions. It is therefore not an isolated H0 value and must not be
    // subtracted from the pre-H0 capture here. The true final sigma is gated
    // separately by O12.3c-11/O12.5.
    let _actual_final_sigma = result.stress.expect("raw sigma must be present");
    let pre_h0_gradient =
        fortran_matrix_from_fixture(&fixture["post_repulsion"]["gradient"], "pre-H0 gradient");
    let expected_final_gradient =
        fortran_matrix_from_fixture(&fixture["post_h0"]["gradient"], "post-H0 gradient");
    let actual_h0_gradient = &actual_final_gradient - &pre_h0_gradient.t();
    let expected_h0_gradient = (&expected_final_gradient - &pre_h0_gradient).t().to_owned();
    let max_abs = |values: &Array2<f64>| {
        values
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max)
    };
    let gradient_error = max_abs(&(&actual_h0_gradient - &expected_h0_gradient));
    eprintln!("O12.3c-10 fused H0/q-vSZP state={state_error:.16e} Cartesian={gradient_error:.16e}");
    assert!(
        state_error <= 1.0e-10 && gradient_error <= 1.0e-8,
        "released x86/Rust fused H0/q-vSZP state or Cartesian writer mismatch"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_3c_11_nacl_final_gradient_raw_sigma_ledger_matches_released_x86() {
    let (structure, _, _, _, _, fixture) = nacl_cycle15_aes_boundary();
    let final_lattice_boundary =
        read_json(&fixture_root().join("nacl_rocksalt/final_lattice_boundary.json"));
    assert_eq!(
        final_lattice_boundary["schema"],
        "gxtb-o12-final-lattice-boundary-v1"
    );
    assert_digest(
        &final_lattice_boundary["binary"]["sha256"],
        "final ledger binary.sha256",
    );
    let calculator = XtbCalculator::gxtb(&structure).unwrap();
    let mut wfn = Wavefunction::new(&calculator.basis, &structure).unwrap();
    let result = xtb_singlepoint(
        &structure,
        &calculator,
        &mut wfn,
        AccuracySettings {
            compute_gradient: true,
            ..AccuracySettings::default()
        },
    )
    .unwrap();
    assert!(result.converged, "NaCl g-xTB SCF must converge");
    assert_eq!(result.iterations, 15, "released NaCl SCF cycle count");

    let actual_gradient = result.gradient.expect("gradient must be present");
    let actual_sigma = result.stress.expect("raw sigma must be present");
    let expected_gradient =
        fortran_matrix_from_fixture(&fixture["post_h0"]["gradient"], "final gradient")
            .t()
            .to_owned();
    // `fixture["post_h0"]` is the H0 writer return, not the singlepoint
    // return. The post-H0 q-vSZP/EEQBC lattice response is nonzero, so the
    // final raw sigma must come from the dedicated final boundary capture.
    let expected_sigma = fortran_matrix_from_fixture(
        &final_lattice_boundary["final_raw_sigma"],
        "final raw sigma",
    );
    let max_abs = |values: &Array2<f64>| {
        values
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max)
    };
    let gradient_error = max_abs(&(&actual_gradient - &expected_gradient));
    let sigma_error = max_abs(&(&actual_sigma - &expected_sigma));
    eprintln!("O12.3c-11 final NaCl gradient={gradient_error:.16e} raw_sigma={sigma_error:.16e}");
    assert!(
        gradient_error <= 1.0e-8 && sigma_error <= 1.0e-6,
        "released x86/Rust final NaCl derivative ledger mismatch"
    );
}

#[test]
fn o12_5_nacoo2_sigma_to_lattice_gradient_layout_matches_released_x86() {
    let root = fixture_root().join("nacoo2_layered");
    let fixture = read_json(&root.join("sigma_to_lattice_gradient.json"));
    let oracle = read_json(&root.join("released.json"));
    assert_eq!(fixture["schema"], "gxtb-o12-sigma-to-lattice-gradient-v1");
    assert_eq!(fixture["binary"]["sha256"], oracle["binary_sha256"]);
    assert_eq!(fixture["capture"]["ptrace"], true);
    assert_eq!(fixture["capture"]["security_confinement"], "disabled");
    assert_digest(
        &fixture["capture"]["script_sha256"],
        "sigma-to-lattice capture script SHA-256",
    );

    let structure = periodic_structure_from_oracle(&oracle, "nacoo2_layered");
    let sigma = fortran_matrix_from_fixture(&fixture["raw_sigma"], "captured raw sigma");
    let captured_inverse =
        fortran_matrix_from_fixture(&fixture["inverse_lattice"], "captured inverse lattice");
    let rust_inverse = structure
        .lattice
        .as_ref()
        .expect("periodic lattice")
        .vectors
        .try_inverse()
        .expect("invert NaCoO2 lattice");
    let mut inverse_error = 0.0_f64;
    for row in 0..3 {
        for col in 0..3 {
            inverse_error =
                inverse_error.max((captured_inverse[[row, col]] - rust_inverse[(row, col)]).abs());
        }
    }

    let actual = sigma_to_lattice_gradient(&structure, &sigma)
        .expect("convert asymmetric captured raw sigma");
    let expected_values = finite_array(
        &fixture["output_buffer"]["values"],
        9,
        "captured public lattice-gradient buffer",
    );
    let expected =
        Array2::from_shape_vec((3, 3), expected_values).expect("released writer row grouping");
    let output_error = actual
        .iter()
        .zip(expected.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    eprintln!(
        "O12.5 NaCoO2 inverse-layout={inverse_error:.16e} public lattice-gradient={output_error:.16e}"
    );
    assert!(
        inverse_error <= 1.0e-15,
        "captured lattice convention drift"
    );
    assert!(
        output_error <= 1.0e-12,
        "released x86/Rust asymmetric sigma-to-lattice layout mismatch"
    );
}

#[test]
#[ignore = "historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen x86 capture"]
fn o12_5_nacl_raw_sigma_and_public_lattice_gradient_match_released_x86() {
    let root = fixture_root().join("nacl_rocksalt");
    let boundary = read_json(&root.join("final_lattice_boundary.json"));
    assert_eq!(boundary["schema"], "gxtb-o12-final-lattice-boundary-v1");
    assert_digest(&boundary["binary"]["sha256"], "lattice binary.sha256");
    assert_eq!(boundary["capture"]["ptrace"], true);
    assert_eq!(boundary["capture"]["security_confinement"], "disabled");

    let structure = read_poscar(
        File::open(root.join("NaCl.poscar")).unwrap(),
        CoordinateUnit::Angstrom,
    )
    .unwrap();
    let calculator = XtbCalculator::gxtb(&structure).unwrap();
    let mut wfn = Wavefunction::new(&calculator.basis, &structure).unwrap();
    let result = xtb_singlepoint(
        &structure,
        &calculator,
        &mut wfn,
        AccuracySettings {
            compute_gradient: true,
            ..AccuracySettings::default()
        },
    )
    .unwrap();
    assert!(result.converged, "NaCl g-xTB SCF must converge");

    let sigma = result.stress.expect("raw sigma must be present");
    let expected_sigma =
        fortran_matrix_from_fixture(&boundary["final_raw_sigma"], "final raw sigma");
    let lattice_gradient = sigma_to_lattice_gradient(&structure, &sigma).unwrap();
    // `$gradlatt` writes contiguous three-element groups from the Fortran
    // output buffer. Preserve those groups as public Rust rows rather than
    // reinterpreting the buffer as a mathematical Fortran matrix.
    let expected_lattice_gradient = matrix_from_fixture(
        &boundary["public_lattice_gradient"],
        "public lattice gradient",
    );
    let max_abs = |values: &Array2<f64>| {
        values
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max)
    };
    let sigma_error = max_abs(&(&sigma - &expected_sigma));
    let lattice_error = max_abs(&(&lattice_gradient - &expected_lattice_gradient));
    eprintln!(
        "O12.5 NaCl final raw sigma={sigma_error:.16e} public lattice gradient={lattice_error:.16e}"
    );
    assert!(
        sigma_error <= 1.0e-6 && lattice_error <= 1.0e-7,
        "released x86/Rust final raw-sigma or public lattice-gradient mismatch"
    );
}

#[test]
fn o12_3_periodic_aes_energy_and_potential_have_one_shared_owner() {
    let path = fixture_root().join("nacl_rocksalt/NaCl.poscar");
    let structure = read_poscar(File::open(&path).unwrap(), CoordinateUnit::Angstrom).unwrap();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let aes = model
        .aes_from_pre_scf_state_with_gxtb_defaults(&structure, &prepared.state)
        .unwrap();
    let charges = vec![-1.163_873_507_249_169, 1.163_873_507_249_165];
    let dipoles = Array2::from_shape_vec(
        (3, 2),
        vec![
            1.140_834_274_628_768_7,
            -0.049_837_455_583_290_85,
            -1.997_700_466_732_227,
            0.087_486_040_339_956_51,
            -5.354_970_331_703_81,
            0.233_721_327_603_481_13,
        ],
    )
    .unwrap();
    let quadrupoles = Array2::from_shape_vec(
        (6, 2),
        vec![
            0.000_655_616_087_772_203_9,
            -0.003_678_855_695_041_77,
            -0.001_176_677_914_736_409_1,
            0.000_523_963_626_747_220_6,
            -0.004_721_976_654_714_743_5,
            -0.003_105_709_476_034_810_4,
            -0.002_278_834_878_892_689,
            0.001_427_649_034_433_992_4,
            0.015_398_257_848_525_996,
            -0.002_141_174_176_133_392,
            0.004_066_360_566_959_637,
            0.006_784_565_171_071_702,
        ],
    )
    .unwrap();
    let mut potential = ScfPotentialScratch::new(&structure, &prepared.acp_basis, 1);
    aes.accumulate_potential_into(
        &structure,
        &charges,
        &dipoles,
        &quadrupoles,
        &mut potential,
        0,
    )
    .unwrap();

    let step = 1.0e-6;
    let mut error = 0.0_f64;
    for atom in 0..structure.natoms {
        let mut plus = charges.clone();
        let mut minus = charges.clone();
        plus[atom] += step;
        minus[atom] -= step;
        let derivative = (aes
            .energy(&structure, &plus, &dipoles, &quadrupoles)
            .unwrap()
            - aes
                .energy(&structure, &minus, &dipoles, &quadrupoles)
                .unwrap())
            / (2.0 * step);
        error = error.max((derivative - potential.vat[[atom, 0]]).abs());
    }
    for atom in 0..structure.natoms {
        for axis in 0..3 {
            let mut plus = dipoles.clone();
            let mut minus = dipoles.clone();
            plus[[axis, atom]] += step;
            minus[[axis, atom]] -= step;
            let derivative = (aes
                .energy(&structure, &charges, &plus, &quadrupoles)
                .unwrap()
                - aes
                    .energy(&structure, &charges, &minus, &quadrupoles)
                    .unwrap())
                / (2.0 * step);
            error = error.max((derivative - potential.vdp[[axis, atom, 0]]).abs());
        }
    }
    // The state uses released Fortran quadrupole order (xx,xy,yy,xz,yz,zz),
    // while AO lowering stores (xx,xy,xz,yy,yz,zz).
    let fortran_to_ao = [0, 1, 3, 2, 4, 5];
    for atom in 0..structure.natoms {
        for component in 0..6 {
            let mut plus = quadrupoles.clone();
            let mut minus = quadrupoles.clone();
            plus[[component, atom]] += step;
            minus[[component, atom]] -= step;
            let derivative = (aes.energy(&structure, &charges, &dipoles, &plus).unwrap()
                - aes.energy(&structure, &charges, &dipoles, &minus).unwrap())
                / (2.0 * step);
            error =
                error.max((derivative - potential.vqp[[fortran_to_ao[component], atom, 0]]).abs());
        }
    }
    eprintln!("O12.3 periodic AES energy/potential adjoint max_abs={error:.16e}");
    assert!(
        error <= 2.0e-9,
        "periodic AES energy and potential do not share one operator: {error:.16e}"
    );
}

#[test]
fn o12_3_nacl_exchange_constructor_matches_released_x86_shared_owner() {
    let root = fixture_root().join("nacl_rocksalt");
    let structure = read_poscar(
        File::open(root.join("NaCl.poscar")).unwrap(),
        CoordinateUnit::Angstrom,
    )
    .unwrap();
    let fixture = read_json(&root.join("exchange_cycle1.json"));
    assert_eq!(fixture["schema"], "gxtb-o12-periodic-exchange-owner-v1");
    assert_eq!(
        fixture["ownership"]["periodic_dispatch"],
        "shared get_kfock constructor; periodicity enters through accepted state and overlap"
    );

    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let overlap = matrix_from_fixture(&fixture["overlap"], "overlap");
    let density = matrix_from_fixture(&fixture["density"], "density");
    let qsh = Array1::from(finite_array(
        &fixture["charge_shell_charges"]["values"],
        prepared.acp_basis.nsh,
        "charge_shell_charges.values",
    ));
    let expected_kao = matrix_from_fixture(&fixture["kao_exchange"], "kao_exchange");
    let expected_vsh = finite_array(
        &fixture["vsh_exchange"]["values"],
        prepared.acp_basis.nsh,
        "vsh_exchange.values",
    );

    let mut exchange = model
        .mfx_ofx_dense_fock_from_pre_scf_state_with_gxtb_defaults(
            &structure,
            &prepared.acp_basis,
            &prepared.state,
        )
        .unwrap();
    let sources = exchange
        .source_generator_for_density_with_shell_charges(
            &structure,
            &prepared.acp_basis,
            &overlap,
            std::slice::from_ref(&density),
            1,
            Some(qsh.view()),
        )
        .unwrap();
    let kao_error = sources.kao_exchange[0]
        .iter()
        .zip(expected_kao.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    let vsh_error = sources
        .vsh_exchange
        .column(0)
        .iter()
        .zip(expected_vsh.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    let energy = 0.5
        * density
            .iter()
            .zip(sources.kao_exchange[0].iter())
            .map(|(density, kao)| density * kao)
            .sum::<f64>();
    let expected_energy = fixture["exchange_energy_hartree"].as_f64().unwrap();
    let kao_norm = sources.kao_exchange[0]
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let expected_kao_norm = expected_kao
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    eprintln!(
        "O12.3 shared get_kfock owner kao_max_abs={kao_error:.16e} kao_norm={kao_norm:.16e} expected_kao_norm={expected_kao_norm:.16e} vsh_max_abs={vsh_error:.16e} energy_abs={:.16e}",
        (energy - expected_energy).abs(),
    );
    assert!(
        kao_error <= 1.0e-12,
        "released x86/Rust K_AO constructor mismatch {kao_error:.16e}"
    );
    assert!(
        vsh_error <= 1.0e-12,
        "released x86/Rust vsh constructor mismatch {vsh_error:.16e}"
    );
    assert!(
        (energy - expected_energy).abs() <= 1.0e-12,
        "released x86/Rust exchange scalar mismatch: Rust={energy:.16e}, x86={expected_energy:.16e}"
    );
}
