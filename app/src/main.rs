//! tb - Command-line interface for tb.rs tight-binding calculations
//!
//! This is the main entry point for the tb.rs quantum chemistry package,
//! implementing maintained GFN2-xTB and g-xTB calculations.

use clap::{
    builder::PossibleValuesParser, value_parser, Arg, ArgAction, ArgMatches, Command as ClapCommand,
};
use nalgebra::Vector3;
#[cfg(test)]
use ndarray::Array1;
use ndarray::Array2;
#[cfg(feature = "json-output")]
use serde_json::json;
use std::ffi::OsString;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use mctc::env::Real;
use mctc::io::{
    read_structure_from_str, write_structure, CoordinateUnit, FileType, PeriodicBoundary, Structure,
};
use tb::ceh::Ceh;
use tb::container::InteractionRole;
use tb::electronic::ElectronicState;
use tb::io::cube::CubeGridSettings;
use tb::localization::{
    parse_shell_localization_u_comment, ShellLocalizationU, ShellLocalizationUInput,
    SHELL_LOCALIZATION_U_HAMILTONIAN_KEY, SHELL_LOCALIZATION_U_STABILIZER_KEY,
};
use tb::properties::{
    AtomicPolarizabilityMethod, ExcitationMethod, ExcitationRequest, PolarizabilityMethod,
    PolarizabilityRequest, PropertyRequest, PropertyResult,
};
use tb::scf::{
    InitialGuess, MixerSettings, ScfEigensolver, ScfExecutionPolicy, ScfSubspaceAlgorithm,
    ScfTranslationBlockPolicy,
};
use tb::xtb::artifacts::{
    validate_output_path_collisions, CubeArtifactKind, CubeArtifactRequest, XtbArtifactRequest,
};
use tb::xtb::gxtb::ResponseLevel;
use tb::xtb::optimization::OptimizationSettings;
use tb::xtb::singlepoint::{
    ElectronicTemperature, ScfOptions, ScfTemperatureAnneal, SCF_TEMPERATURE_ANNEAL_SPEC,
};
use tb::xtb::{EnergyResult, GradientResult, StateReuse};
use tb::xtb::{Gfn2, Gfn2Calculation, Gxtb, XtbCalculation};

mod calculation;
mod cli;
mod commands;
mod config;
mod input;
mod output;

use cli::*;
use commands::*;
use config::*;
use input::*;
use output::*;

fn main() {
    if let Err(err) = run() {
        eprintln!("Error: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(name: &str) -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        if cfg!(target_arch = "wasm32") {
            PathBuf::from("/tmp").join(format!("tb-rs-{name}-{unique}"))
        } else {
            std::env::temp_dir().join(format!("tb-rs-{name}-{}-{unique}", std::process::id()))
        }
    }

    fn sample_result() -> RunOutput {
        RunOutput::Gradient(GradientResult {
            energy: EnergyResult {
                total: -1.25,
                pre_scf: 0.25,
                electronic: -1.50,
                convergence: tb::ConvergenceReport {
                    converged: true,
                    iterations: 7,
                    trah_steps: 0,
                    trah_accepted_steps: 0,
                },
                solvation: None,
            },
            gradient: Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
            deformation_derivative: None,
            stress: Some(
                Array2::from_shape_vec((3, 3), vec![1.0, 0.1, 0.2, 0.3, 2.0, 0.4, 0.5, 0.6, 3.0])
                    .unwrap(),
            ),
        })
    }

    #[cfg(feature = "json-output")]
    #[test]
    fn json_shape() {
        let path = temp_path("tblite.json");
        let result = sample_result();

        write_json(&path, &result).unwrap();

        let parsed: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!(parsed["energy"].as_f64().unwrap(), -1.25);
        assert_eq!(parsed["gradient"].as_array().unwrap().len(), 6);
        assert_eq!(parsed["virial"].as_array().unwrap().len(), 9);
    }

    #[cfg(not(feature = "json-output"))]
    #[test]
    fn json_needs_feature() {
        let parsed = Cli::try_parse_from(["tb", "run", "tests/parity_systems/CeCl3.xyz", "--json"]);

        assert!(parsed.is_err());
    }

    #[test]
    fn tagged_headers() {
        let path = temp_path("tblite.txt");
        let result = sample_result();

        write_tagged(&path, &result).unwrap();

        let text = fs::read_to_string(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert!(text.contains("energy             :real:0"));
        assert!(text.contains("gradient           :real:2:2,3"));
        assert!(text.contains("virial             :real:2:3,3"));
    }

    #[test]
    fn poscar_comment_u_parser_accepts_shell_specs_and_ev_units() {
        let input = tb::localization::parse_shell_localization_u_comment(
            "NaCoO2 tb.u.hamiltonian=Co:d:0.50eV:0.764:0.05,Ni:p:0.01",
        )
        .expect("POSCAR tb.u.hamiltonian comment should parse");
        let terms = &input.hamiltonian;

        assert_eq!(terms.len(), 2);
        assert!(input.stabilizer.is_empty());
        assert_eq!(terms[0].atomic_number, 27);
        assert_eq!(terms[0].angular, 2);
        assert!(
            (terms[0].u - 0.50 / tb::localization::SHELL_LOCALIZATION_U_EV_PER_HARTREE).abs()
                < 1.0e-14
        );
        assert_eq!(terms[0].target_charge, 0.764);
        assert_eq!(terms[0].width, Some(0.05));
        assert_eq!(terms[1].atomic_number, 28);
        assert_eq!(terms[1].angular, 1);
        assert_eq!(terms[1].target_charge, 0.0);
    }

    #[test]
    fn poscar_stabilizer_u_allows_final_gradient_when_annealed() {
        let input = tb::localization::parse_shell_localization_u_comment(
            "NaCoO2 tb.u.stabilizer=Co:d:0.05:0.7:0.02",
        )
        .unwrap();
        let settings = ScfOptions {
            temperature_anneal: ScfTemperatureAnneal::from_spec("auto", 0.0).unwrap(),
            ..ScfOptions::default()
        };

        validate_poscar_shell_localization_u_for_singlepoint(&input, &settings).unwrap();
    }

    #[test]
    fn poscar_hamiltonian_u_allows_final_gradient() {
        let input = tb::localization::parse_shell_localization_u_comment(
            "NaCoO2 tb.u.hamiltonian=Co:d:0.05:0.7:0.02",
        )
        .unwrap();
        let settings = ScfOptions::default();

        validate_poscar_shell_localization_u_for_singlepoint(&input, &settings).unwrap();
    }

    #[test]
    fn run_scf_opts() {
        let parsed = Cli::try_parse_from([
            "tb",
            "run",
            "tests/parity_systems/CeCl3.xyz",
            "--iterations",
            "1000",
            "--accuracy",
            "0.001",
            "--electronic-temperature",
            "0.005",
            "--temperature-anneal",
            "fallback:0.010:2:25",
            "--mixer-damping",
            "0.165",
            "--mixer",
            "adaptive-broyden",
            "--mixer-memory",
            "12",
            "--scf-symmetrize-blocks",
        ]);

        let cli = parsed.unwrap_or_else(|err| {
            panic!("tb run should accept tblite-style SCF control options: {err}")
        });

        match cli.command {
            Commands::Run {
                mix_damp,
                etemp,
                temperature_anneal,
                mixer,
                mix_mem,
                scf_symmetrize_blocks,
                ..
            } => {
                assert_eq!(mix_damp, Some(0.165));
                assert_eq!(etemp, Some(0.005));
                assert_eq!(temperature_anneal.as_deref(), Some("fallback:0.010:2:25"));
                assert_eq!(mixer, RunMixer::AdaptiveBroyden);
                assert_eq!(mix_mem, Some(12));
                assert!(scf_symmetrize_blocks);
            }
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn run_accepts_xtb_charge_and_uhf_aliases() {
        let cli = Cli::try_parse_from([
            "tb",
            "run",
            "tests/parity_systems/CeCl3.xyz",
            "--chrg",
            "-1",
            "--uhf",
            "1",
        ])
        .expect("tb run should accept xTB-style charge and UHF aliases");

        match cli.command {
            Commands::Run {
                charge, unpaired, ..
            } => {
                assert_eq!(charge, -1);
                assert_eq!(unpaired, 1);
            }
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn run_default_mixer() {
        let cli = Cli::try_parse_from(["tb", "run", "tests/parity_systems/CeCl3.xyz"])
            .expect("tb run should accept default SCF controls");

        match cli.command {
            Commands::Run { mixer, .. } => assert_eq!(mixer, RunMixer::Auto),
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn run_accepts_public_gxtb_method() {
        let cli = Cli::try_parse_from([
            "tb",
            "run",
            "tests/parity_systems/water.xyz",
            "--method",
            "gxtb",
        ])
        .expect("tb run should accept the public g-xTB method");

        match cli.command {
            Commands::Run { method, .. } => assert!(matches!(method, Method::Gxtb)),
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn cli_builder_preserves_requested_gxtb_derivative_capability() {
        use mctc::io::Element;
        use nalgebra::Point3;

        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let calculation = build_calculation(
            Method::Gxtb,
            structure,
            false,
            &ShellLocalizationUInput::default(),
            ResponseLevel::Energy,
            None,
        )
        .expect("build energy-only CLI g-xTB session");
        let gxtb = calculation.as_gxtb().expect("concrete g-xTB session");
        assert_eq!(gxtb.response_level(), ResponseLevel::Energy);
    }

    #[test]
    fn cli_gamma_exchange_radii_reach_periodic_preparation() {
        use mctc::io::{Element, Lattice};
        use nalgebra::{Matrix3, Point3};
        for command in ["run", "energy", "optimize"] {
            let cli = Cli::try_parse_from([
                "tb",
                command,
                "cell.poscar",
                "--method",
                "gxtb",
                "--gxtb-exchange-radii",
                "2",
                "4.9",
            ])
            .unwrap();
            assert_eq!(cli.gamma_exchange_radii, Some([2.0, 4.9]));
        }
        assert!(
            Cli::try_parse_from(["tb", "run", "cell.poscar", "--gxtb-exchange-radii", "2",])
                .is_err()
        );
        let structure = Structure::new(
            vec![Element::Hydrogen; 2],
            vec![Point3::origin(), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * 10.0),
            PeriodicBoundary::Bulk,
        );
        let prepare = |method, radii| {
            build_calculation(
                method,
                structure.clone(),
                false,
                &ShellLocalizationUInput::default(),
                ResponseLevel::Energy,
                radii,
            )
        };
        assert!(prepare(Method::Gxtb, None).is_err());
        assert!(prepare(Method::Gxtb, Some([2.0, 5.0])).is_err());
        assert!(prepare(Method::Gfn2, Some([2.0, 4.9])).is_err());
        assert!(prepare(Method::Gxtb, Some([2.0, 4.9])).is_ok());
    }

    #[test]
    fn coord_inputs_are_interpreted_as_bohr() {
        assert!(matches!(
            input_coordinate_unit(FileType::Turbomole),
            CoordinateUnit::Bohr
        ));
        assert!(matches!(
            input_coordinate_unit(FileType::Xyz),
            CoordinateUnit::Angstrom
        ));
    }

    #[test]
    fn property_command_parses_atomic_polarizability_contract() {
        let cli = Cli::try_parse_from([
            "tb",
            "property",
            "tests/parity_systems/BF3.xyz",
            "--kind",
            "atomic-d4-polarizabilities",
            "--output",
            "alpha.txt",
        ])
        .expect("tb property should accept atomic D4 polarizability requests");

        match cli.command {
            Commands::Property {
                kind,
                output,
                method,
                ..
            } => {
                assert!(matches!(kind, PropertyKind::AtomicD4Polarizabilities));
                assert_eq!(output, Some(PathBuf::from("alpha.txt")));
                assert!(matches!(method, Method::Gfn2));
            }
            _ => panic!("expected property command"),
        }
    }

    #[test]
    fn property_command_parses_custom_stda_parameter_files() {
        let cli = Cli::try_parse_from([
            "tb",
            "property",
            "tests/parity_systems/CeCl3.xyz",
            "--kind",
            "excitations",
            "--stda-param-vtb",
            "paramv.xtb",
            "--stda-param-xtb",
            "paramx.xtb",
        ])
        .expect("tb property should accept explicit sTDA parameter files");

        match cli.command {
            Commands::Property {
                stda_param_vtb,
                stda_param_xtb,
                ..
            } => {
                assert_eq!(stda_param_vtb, Some(PathBuf::from("paramv.xtb")));
                assert_eq!(stda_param_xtb, Some(PathBuf::from("paramx.xtb")));
            }
            _ => panic!("expected property command"),
        }
    }

    #[test]
    fn property_output_formats_atomic_polarizabilities_without_json() {
        use mctc::io::Element;
        use tb::properties::{AtomicPolarizabilities, AtomicPolarizabilityMethod, PropertyResult};

        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![
                nalgebra::Point3::new(0.0, 0.0, 0.0),
                nalgebra::Point3::new(1.4, 0.0, 0.0),
            ],
        )
        .unwrap();
        let result = PropertyResult::AtomicPolarizabilities(AtomicPolarizabilities {
            values_au: vec![4.0, 4.5],
            method: AtomicPolarizabilityMethod::D4Reference,
            calculator_method: "GFN2-xTB".to_string(),
        });

        let text = format_property_result_text(&structure, &result).unwrap();

        assert!(text.contains("# property: atomic_d4_reference_polarizability"));
        assert!(text.contains("# unit: au"));
        assert!(text.contains("1 H"));
        assert!(text.contains("2 H"));
        assert!(text.contains("4.0000000000"));
        assert!(text.contains("4.5000000000"));
    }

    #[test]
    fn property_request_builds_molecular_finite_field_request() {
        let request = property_request(
            Method::Gfn2,
            PropertyKind::MolecularPolarizability,
            2.0e-4,
            10,
        )
        .unwrap();

        match request {
            PropertyRequest::MolecularPolarizability(PolarizabilityRequest {
                method: PolarizabilityMethod::FiniteFieldDipole { field_au },
            }) => assert_eq!(field_au, 2.0e-4),
            other => panic!("expected molecular polarizability request, got {other:?}"),
        }
    }

    #[test]
    fn property_request_omits_unused_transition_vectors_for_text_output() {
        let request = property_request(Method::Gfn2, PropertyKind::Excitations, 2.0e-4, 4).unwrap();

        match request {
            PropertyRequest::Excitations(request) => {
                assert!(!request.include_transition_vectors);
            }
            other => panic!("expected excitation request, got {other:?}"),
        }
    }

    #[test]
    fn property_gxtb_excitation_request_selects_stda_gxtb() {
        let request = property_request(Method::Gxtb, PropertyKind::Excitations, 2.0e-4, 4).unwrap();

        let PropertyRequest::Excitations(request) = request else {
            panic!("expected an excitation request");
        };
        assert_eq!(request.method, ExcitationMethod::StdaGxtb);
    }

    #[test]
    fn property_gxtb_rejects_reference_stda_parameter_files() {
        let error = reject_gxtb_stda_parameters(Some(Path::new("paramv.xtb")), None).unwrap_err();
        assert!(error.to_string().contains("not applicable"));
    }

    #[test]
    fn property_request_rejects_invalid_response_inputs() {
        assert!(
            property_request(Method::Gfn2, PropertyKind::MolecularPolarizability, 0.0, 10).is_err()
        );
        assert!(property_request(Method::Gfn2, PropertyKind::Excitations, 1.0e-4, 0).is_err());
    }

    #[test]
    fn custom_stda_parameters_require_both_files() {
        let err = custom_stda_parameters(Some(Path::new("paramv.xtb")), None).unwrap_err();

        assert!(err.to_string().contains("require both"));
    }

    #[test]
    fn custom_stda_parameters_are_rejected_for_non_excitation_properties() {
        let err = reject_unused_stda_parameters(Some(Path::new("paramv.xtb")), None).unwrap_err();

        assert!(err
            .to_string()
            .contains("only valid with --kind excitations"));
    }

    #[test]
    fn run_solver_flag() {
        let parsed = Cli::try_parse_from([
            "tb",
            "run",
            "tests/parity_systems/CeCl3.xyz",
            "--solver",
            "sygvd",
        ]);

        if let Err(err) = parsed {
            panic!("tb run should accept an explicit sygvd solver option: {err}");
        }
    }

    #[test]
    fn run_parses_shared_molden_spin_and_orbital_cube_outputs() {
        let cli = Cli::try_parse_from([
            "tb",
            "run",
            "tests/parity_systems/CeCl3.xyz",
            "--method",
            "gxtb",
            "--molden",
            "orbitals.molden",
            "--spin-density-cube",
            "spin.cube",
            "--orbital-cube",
            "alpha:homo:homo.cube",
            "--orbital-cube",
            "beta:lumo+1:beta-lumo.cube",
        ])
        .unwrap();

        match cli.command {
            Commands::Run {
                molden,
                spin_density_cube,
                orbital_cubes,
                ..
            } => {
                assert_eq!(molden, Some(PathBuf::from("orbitals.molden")));
                assert_eq!(spin_density_cube, Some(PathBuf::from("spin.cube")));
                assert_eq!(
                    orbital_cubes,
                    vec![
                        "alpha:homo:homo.cube".to_string(),
                        "beta:lumo+1:beta-lumo.cube".to_string(),
                    ]
                );
            }
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn orbital_cube_spec_supports_spin_frontier_offsets_and_one_based_indices() {
        let parsed = parse_orbital_cube_spec("beta:lumo+2:beta-lumo.cube").unwrap();
        assert_eq!(parsed.spin, 1);
        assert_eq!(parsed.selector, OrbitalSelector::LumoOffset(2));
        assert_eq!(parsed.path, PathBuf::from("beta-lumo.cube"));

        let indexed = parse_orbital_cube_spec("alpha:7:mo7.cube").unwrap();
        assert_eq!(indexed.spin, 0);
        assert_eq!(indexed.selector, OrbitalSelector::OneBased(7));
        assert!(parse_orbital_cube_spec("gamma:homo:bad.cube").is_err());
    }

    #[test]
    fn orbital_selector_resolves_against_the_final_spin_occupations() {
        let mut wavefunction = ElectronicState::default();
        wavefunction.focc = vec![
            Array1::from(vec![1.0, 1.0, 0.0, 0.0]),
            Array1::from(vec![1.0, 0.0, 0.0, 0.0]),
        ];
        wavefunction.coeff = vec![Array2::eye(4), Array2::eye(4)];

        assert_eq!(
            OrbitalSelector::HomoOffset(0)
                .resolve(&wavefunction, 0)
                .unwrap(),
            1
        );
        assert_eq!(
            OrbitalSelector::LumoOffset(1)
                .resolve(&wavefunction, 0)
                .unwrap(),
            3
        );
        assert_eq!(
            OrbitalSelector::HomoOffset(0)
                .resolve(&wavefunction, 1)
                .unwrap(),
            0
        );
        assert!(OrbitalSelector::LumoOffset(8)
            .resolve(&wavefunction, 1)
            .is_err());
    }

    #[test]
    fn run_wavefunction_export_flags() {
        let cli = Cli::try_parse_from([
            "tb",
            "run",
            "tests/parity_systems/CeCl3.xyz",
            "--wfn",
            "state.npz",
            "--density",
            "density.npz",
        ])
        .expect("tb run should accept wavefunction and density export options");

        match cli.command {
            Commands::Run { wfn, density, .. } => {
                assert_eq!(wfn, Some(PathBuf::from("state.npz")));
                assert_eq!(density, Some(PathBuf::from("density.npz")));
            }
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn run_wavefunction_default_file() {
        let cli = Cli::try_parse_from(["tb", "run", "tests/parity_systems/CeCl3.xyz", "--wfn"])
            .expect("tb run should accept an optional wavefunction path");

        match cli.command {
            Commands::Run { wfn, .. } => {
                assert_eq!(wfn, Some(PathBuf::from("tblite-restart.h5")))
            }
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn run_cube_export_flags() {
        let cli = Cli::try_parse_from([
            "tb",
            "run",
            "tests/parity_systems/CeCl3.xyz",
            "--cube",
            "density.cube",
            "--cube-spacing",
            "0.75",
            "--cube-padding",
            "3.0",
        ])
        .expect("tb run should accept cube export options");

        match cli.command {
            Commands::Run {
                cube,
                cube_spacing,
                cube_padding,
                ..
            } => {
                assert_eq!(cube, Some(PathBuf::from("density.cube")));
                assert_eq!(cube_spacing, 0.75);
                assert_eq!(cube_padding, 3.0);
            }
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn run_restart_flag() {
        let cli = Cli::try_parse_from([
            "tb",
            "run",
            "tests/parity_systems/CeCl3.xyz",
            "--restart",
            "state.npz",
        ])
        .expect("tb run should accept restart input options");

        match cli.command {
            Commands::Run { restart, .. } => assert_eq!(restart, Some(PathBuf::from("state.npz"))),
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn run_restart_default_file() {
        let cli = Cli::try_parse_from(["tb", "run", "tests/parity_systems/CeCl3.xyz", "--restart"])
            .expect("tb run should accept optional restart path");

        match cli.command {
            Commands::Run { restart, .. } => {
                assert_eq!(restart, Some(PathBuf::from("tblite-restart.h5")))
            }
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn run_restart_initial_guess_overrides_guess() {
        let restart = PathBuf::from("state.npz");
        let initial_guess = run_initial_guess(Guess::Eeq, Some(&restart)).unwrap();

        match initial_guess {
            InitialGuess::Restart { path } => assert_eq!(path, "state.npz"),
            other => panic!("expected restart initial guess, got {other:?}"),
        }
    }

    #[test]
    fn duplicate_run_output_paths_fail_before_work() {
        let path = PathBuf::from("same-output.npz");
        let err =
            validate_output_path_collisions([("wfn", path.as_path()), ("density", path.as_path())])
                .unwrap_err();

        assert!(err.to_string().contains("output path collision"));
        assert!(err.to_string().contains("wfn"));
        assert!(err.to_string().contains("density"));
    }

    #[test]
    fn restart_requires_xtb_calculator() {
        use mctc::io::Element;
        use nalgebra::Point3;

        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();
        let mut calculation =
            crate::calculation::AppCalculation::Ceh(Ceh::default().prepare(structure).unwrap());
        let mut settings = accuracy_settings(Accuracy::Normal);
        settings.initial_guess = Some(InitialGuess::Restart {
            path: "state.npz".to_string(),
        });

        let err = match calculation.energy(&settings) {
            Ok(_) => panic!("CEH should not ignore restart settings"),
            Err(err) => err,
        };

        assert!(err.to_string().contains("restart"));
        assert!(err.to_string().contains("xTB"));
    }
    #[test]
    fn removed_xtb_methods_are_rejected_by_cli() {
        for method in ["gfn1", "ipea1"] {
            let parsed = Cli::try_parse_from([
                "tb",
                "run",
                "tests/parity_systems/BF3.xyz",
                "--method",
                method,
            ]);
            assert!(parsed.is_err(), "removed method {method} must be rejected");
        }
    }

    #[test]
    fn wavefunction_retention_keeps_the_final_shared_state() {
        use mctc::io::Element;
        use nalgebra::Point3;

        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)],
        )
        .unwrap();
        let mut calculation = Gfn2::default().prepare(structure).unwrap();
        let mut settings = accuracy_settings(Accuracy::Loose);
        settings.max_iterations = 1;
        calculation
            .energy(&settings)
            .expect("xTB session must retain its accepted state");
        assert!(calculation.state().is_some());
    }

    #[test]
    fn run_ceh_guess() {
        let parsed = Cli::try_parse_from([
            "tb",
            "run",
            "tests/parity_systems/BF3.xyz",
            "--guess",
            "ceh",
        ]);

        if let Err(err) = parsed {
            panic!("tb run should accept the Fortran CEH guess option: {err}");
        }
    }

    #[test]
    fn mixer_broyden() {
        let mut settings = ScfOptions::default();
        apply_mixer_opts(&mut settings, RunMixer::Broyden, None, None, None);

        match settings.mixer {
            Some(MixerSettings::Broyden { memory, damping }) => {
                assert_eq!(memory, settings.max_iterations);
                assert_eq!(damping, 0.4);
            }
            other => panic!("expected explicit Broyden mixer, got {other:?}"),
        }
    }

    #[test]
    fn mixer_adaptive() {
        let mut settings = ScfOptions {
            mixer_damping: Some(0.165),
            ..ScfOptions::default()
        };
        apply_mixer_opts(
            &mut settings,
            RunMixer::AdaptiveBroyden,
            Some(12),
            Some(0.02),
            Some(0.5),
        );

        match settings.mixer {
            Some(MixerSettings::AdaptiveBroyden {
                memory,
                damping,
                min_damping,
                max_damping,
                ..
            }) => {
                assert_eq!(memory, 12);
                assert_eq!(damping, 0.165);
                assert_eq!(min_damping, 0.02);
                assert_eq!(max_damping, 0.5);
            }
            other => panic!("expected adaptive broyden, got {other:?}"),
        }
    }

    #[test]
    fn run_default_solver() {
        let cli = Cli::try_parse_from(["tb", "run", "tests/parity_systems/CeCl3.xyz"])
            .expect("tb run default invocation should parse");

        match cli.command {
            Commands::Run { solver, .. } => assert!(matches!(solver, Solver::Sygvd)),
            _ => panic!("expected run command"),
        }
    }
}
