//! Explicit cold in-plane LiC6 regression. Electronic recovery and material
//! phase qualification are separate assertions. No battery voltage admission.
use mctc::io::{read_poscar, CoordinateUnit};
use serde_json::json;
use std::{fs::File,path::PathBuf};
use tb::xtb::{Gxtb,ScfOptions};
use tb::xtb::gxtb::{GxtbPeriodicSampling,CpuOrbitalRecoveryOptions,CpuRootDecision};

#[test]
#[ignore = "real 108-C LiC6 cold-SCF to full-Hessian recovery; explicit work budget"]
fn inplane_cold_root_recovers_and_phase_gate_remains_strict() {
    let input=read_poscar(File::open(PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives/lic6.poscar")).unwrap(),CoordinateUnit::Angstrom).unwrap();
    let common=GxtbPeriodicSampling::new(&input,[1,1,2],0,256).unwrap();
    let grid=GxtbPeriodicSampling::new(common.supercell(),[3,3,1],0,256).unwrap();
    let options=ScfOptions{energy_threshold:1e-11,density_threshold:1e-12,
        max_iterations:250,..Default::default()};
    let method=Gxtb::default().with_dispersion_cutoff(
        tb::disp::d4::RealspaceCutoff{cn:30.0,disp2:50.0,disp3:25.0},[5.0,5.0]).unwrap();
    let mut search=grid.prepare(method,options).unwrap();
    let primary=search.solve_primary().unwrap().clone();
    println!("INPLANE_PRIMARY {}",json!({"converged":primary.convergence.converged,
        "energy_Ha":primary.total,"cycles":primary.convergence.iterations}));
    assert!(!primary.convergence.converged,"original failure was not exercised");
    let report=search.try_orbital_newton_candidate(CpuOrbitalRecoveryOptions::default(),250).unwrap();
    println!("INPLANE_RECOVERY {}",json!({"energies_Ha":report.energies,
        "gradient_norms":report.gradient_norms,"steps":report.attempted_steps,
        "products":report.hessian_products,"fock_evaluations":report.fock_evaluations,
        "negative_curvature_steps":report.negative_curvature_steps,
        "gradient_target_reached":report.gradient_target_reached,"reason":report.reason,
        "selection":report.selection.as_ref().map(|s|json!({"decision":format!("{:?}",s.decision),
            "reason":s.reason,"candidate_Ha":s.candidate.as_ref().map(|e|e.total),
            "SCF_cycles":s.candidate.as_ref().map(|e|e.convergence.iterations),
            "work":format!("{:?}",s.work)}))}));
    assert!(report.gradient_target_reached);
    assert!(report.hessian_products<=512 && report.attempted_steps<=24);
    assert_eq!(report.selection.as_ref().unwrap().decision,CpuRootDecision::Recovered);
    let energy=search.result().unwrap().total;
    assert!(energy<primary.total-1e-5);
    let certificate=search.certificate().unwrap().clone();
    let state=search.calculation().state().unwrap().unwrap();
    assert_eq!(state.nel,vec![225.0,225.0]);assert_eq!(state.nspin,1);assert_eq!(state.kt,0.0);
    let density=state.density.clone();
    let phase=grid.check_reference_translations(&search,&input,1e-7).unwrap();
    let gradient=search.qualified_gradient().unwrap();
    assert!(gradient.gradient.iter().chain(gradient.stress.iter().flatten()).all(|x|x.is_finite()));
    assert!((gradient.energy.total-energy).abs()<1e-11);
    assert_eq!(search.calculation().state().unwrap().unwrap().density,density);
    let phase_finish=grid.finish_for_reference_phase(&mut search,&input,250,1e-7);
    assert!(!phase.preserved,"unexpected phase needs independent revalidation");
    assert!(phase_finish.is_err(),"broken primitive phase entered reference ledger");
    assert_eq!(search.calculation().state().unwrap().unwrap().density,density);
    let evidence=json!({"schema":"gxtb-inplane-orbital-recovery-v1","mesh":[3,3,1],
        "carbon_atoms":108,"lithium_atoms":18,"nao":504,"electrons":[225,225],
        "primary_energy_Ha":primary.total,"energy_Ha":energy,"energy_Ha_per_C6":energy/18.0,
        "lowering_Ha":energy-primary.total,"energy_threshold":certificate.energy_threshold,
        "fock_threshold":certificate.fock_threshold,"physical_tolerance":certificate.physical_tolerance,
        "restart_cycles":certificate.restart_cycles,"restart_energy_error_Ha":certificate.restart_energy_error,
        "restart_density_error":certificate.restart_density_error,"terminal_fock_rms":certificate.terminal_fock_rms,
        "real_stability":format!("{:?}",certificate.real_stability),
        "electronic_root_qualified":true,"immutable_gradient_verified":true,
        "primitive_phase_preserved":phase.preserved,"primitive_density_errors":phase.density_errors,
        "primitive_overlap_errors":phase.overlap_errors,"phase_rejection":format!("{:?}",phase_finish.err()),
        "admitted_voltage_V":null,"global_stability_certified":false});
    println!("INPLANE_ACCEPTANCE {evidence}");
    if let Ok(relative)=std::env::var("GXTB_INPLANE_ACCEPTANCE_OUTPUT") {
        let path=PathBuf::from(relative);
        assert!(path.starts_with("target") && !path.components().any(|x|matches!(x,std::path::Component::ParentDir)));
        assert!(!path.exists());std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path,serde_json::to_vec_pretty(&evidence).unwrap()).unwrap();
    }
}
