//! Root-protection contract on the LiC12 derivative boundary.
use super::*;
use mctc::io::{read_poscar, CoordinateUnit};
use std::{fs::File, path::PathBuf};

fn fixture(name: &str) -> Structure {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{name}.poscar"));
    read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap()
}

// Fixed small-cell contract fixture; these radii do not certify bulk accuracy.
// Every displacement, strain and independent restart retains the same operator.
fn periodic_method() -> Gxtb {
    Gxtb::default().with_gamma_exchange_truncation(2.0, 3.0).unwrap()
}

fn controls() -> ScfOptions {
    ScfOptions {
        energy_tolerance: 1e-11,
        density_tolerance: 1e-12,
        max_iter: 250,
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        ..ScfOptions::default()
    }
}

#[test]
fn lic12_reference_recovery() {
    let original = fixture("lic12");
    let mut options = controls();
    options.scf_progress = Some(ScfProgressCallback::new(|r| {
        println!("LIC12_RECOVERY_SCF,{},{:.17e},{:.17e},{:.17e},{:?}",r.iteration,r.energy,r.delta_e,r.density_rmsd,r.status);
    }));
    let mut search = GxtbCpuRootSearch::new(periodic_method(), original.clone(), options).unwrap();
    let recovery = search.qualify_reference_with_recovery(250).unwrap().unwrap();
    println!("LIC12_NEWTON {recovery:?}");
    assert_eq!(search.options.max_iter,250);
    assert_eq!(search.primary_history().len(),32);
    assert!(search.primary_history().iter().all(|r|r.energy.is_finite() && r.density_rmsd.is_finite()));
    assert!(search.primary_history().last().unwrap().density_rmsd>1e-12);
    assert!(search.primary_failure_reason().unwrap().contains("finite_energy=true"));
    assert!(recovery.negative_curvature_steps>0 && recovery.hessian_products<=96);
    assert!(recovery.energies.last().unwrap()< &(recovery.energies[0]-1e-3));
    println!("LIC12_WORK {:?}", search.work());
    assert!(search.certificate().is_some(), "bounded orbital recovery failed: {recovery:?}");
    let certificate=search.certificate().unwrap();
    assert_eq!(certificate.energy_threshold,1e-11);
    assert_eq!(certificate.fock_threshold,1e-12);
    let work=search.work();
    let state=search.current.state().unwrap().unwrap().clone();
    assert!(search.qualify_reference_with_recovery(250).unwrap().is_none());
    assert_eq!(search.work(),work);
    assert_eq!(search.current.state().unwrap().unwrap().density,state.density);
    let derivative = search.qualified_gradient().unwrap();
    let energy_ref = search.result().unwrap().clone();
    let direct = search.current.stationary_gradient(&energy_ref, &search.options).unwrap();
    let reference = search.reference().unwrap();
    let reference_energy=reference.energy().total;
    let force = -derivative.gradient[[6,1]]*27.211386245988/0.529177210903;
    let direct_force = -direct.gradient[[6,1]]*27.211386245988/0.529177210903;
    println!("LIC12_FORCE analytic={force:.17e} direct={direct_force:.17e}");
    assert!(force.abs()>0.1);
    assert!((force-direct_force).abs()<1e-12);
    assert_eq!(reference.energy().total.to_bits(),reference_energy.to_bits());
    let restored=reference.continue_at(original,CPU_ROOT_CONTINUATION_DISTANCE_LIMIT).unwrap();
    assert_eq!(restored.result().unwrap().total.to_bits(),reference_energy.to_bits());
    assert_eq!(restored.work(),CpuRootWork::default());
}
