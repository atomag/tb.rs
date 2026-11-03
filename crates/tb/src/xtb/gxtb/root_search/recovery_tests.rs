//! Fault-injection tests of recovery ownership. Chemical results are computed live.
use super::*;
use mctc::io::{Element, Lattice, PeriodicBoundary};
use nalgebra::{Matrix3, Point3};

fn initialized_primary() -> GxtbCpuRootSearch {
    let structure = Structure::new(vec![Element::Lithium; 2],
        vec![Point3::origin(), Point3::new(3.2,3.2,3.2)]).unwrap()
        .with_lattice(Lattice::new(Matrix3::identity()*6.4), PeriodicBoundary::Bulk);
    let options = ScfOptions {energy_threshold:1e-11,density_threshold:1e-12,
        max_iterations:250,..ScfOptions::default()};
    // Fixed finite-domain fixture; 2 Rc = 6 bohr is below the 6.4-bohr cell.
    let method = Gxtb::default().with_gamma_exchange_truncation(2.0, 3.0).unwrap();
    let mut search = GxtbCpuRootSearch::new_coherent(method, structure, options).unwrap();
    assert!(search.solve_primary().unwrap().convergence.converged);
    // Inject the failure boundary after populations have been initialized.
    // The failure itself is synthetic; the recovery and certificate are real.
    search.result = None;
    search
}

#[test]
fn numerical_error_cold_recovery() {
    let mut search = initialized_primary();
    let populations = search.current.state().unwrap().unwrap().nel.clone();
    search.record_primary_failure(&Error::Numerical("injected terminal failure".into()));
    assert!(search.solve_primary().unwrap_err().to_string().contains("injected terminal failure"));
    let before = search.work;
    assert!(search.recover_if_needed(8).is_err());
    assert_eq!(before,search.work);
    let report = search.recover_if_needed(250).unwrap();
    assert_eq!(report.decision,CpuRootDecision::Recovered);
    assert!(report.work.completed_cycles()<=250);
    assert!(report.previous.is_none());
    assert!(search.certificate.is_some());
    assert_eq!(search.current.state().unwrap().unwrap().nel,populations);
    assert!(search.primary_failure_reason().unwrap().contains("injected terminal failure"));
    let work=search.work;
    assert_eq!(search.recover_if_needed(0).unwrap().decision,CpuRootDecision::PrimaryPreserved);
    assert_eq!(search.work,work);
}

#[test]
fn explicit_spin_candidates_preserve() {
    let structure = Structure::new(vec![Element::Hydrogen; 2],
        vec![Point3::new(2.0,2.0,2.0),Point3::new(6.0,2.0,2.0)]).unwrap()
        .with_lattice(Lattice::new(Matrix3::identity()*20.0),PeriodicBoundary::Bulk);
    let options=ScfOptions{energy_threshold:1e-11,density_threshold:1e-12,
        max_iterations:250,..ScfOptions::default()};
    // The 4-bohr H-H separation lies inside Rd, away from the switching region.
    let method=Gxtb::default().with_gamma_exchange_truncation(6.0,8.0).unwrap();
    let mut search=GxtbCpuRootSearch::new_coherent(method,structure,options).unwrap();
    search.qualify_current().unwrap();
    let initial=search.result().unwrap().total;
    let populations=search.current.state().unwrap().unwrap().nel.clone();
    assert_eq!(search.current.state().unwrap().unwrap().nspin,1);
    let stability=search.probe_real_stability(CpuRealStabilityOptions::default()).unwrap();
    println!("STRETCHED_H2_STABILITY {stability:?}");
    assert!(stability.negative_mode_confirmed);
    assert!(stability.lowest_curvature < -1e-3);
    assert!(stability.spin_mode_overlap.unwrap() < -0.9);
    assert_eq!(search.result().unwrap().total.to_bits(),initial.to_bits());
    let report=search.try_candidate(CpuRootSeed::MagneticMoments(vec![1.0,-1.0]),None,250).unwrap();
    println!("SPIN_CANDIDATE {report:?}");
    // The stretched restricted singlet has a scalar-confirmed opposite-spin
    // instability. A lower broken-symmetry determinant has the SAME populations.
    assert_eq!(report.decision,CpuRootDecision::Improved);
    assert!(report.reason.is_none() && report.certificate.is_some());
    let selected=search.result().unwrap().total;
    assert!(selected < initial-1e-3);
    assert_eq!(search.current.state().unwrap().unwrap().nspin,2);
    assert_eq!(search.current.state().unwrap().unwrap().nel,populations);
    // An independent unpolarized warm start reaches the higher restricted
    // stationary solution. Cooling must not overwrite the broken-symmetry root.
    let selected_state=search.current.state().unwrap().unwrap().clone();
    let selected_certificate=search.certificate().unwrap().clone();
    let thermal=search.try_thermal_candidate(0.001,128,250).unwrap();
    let cooled=thermal.cooling_result.as_ref().unwrap();
    assert!(cooled.convergence.converged && cooled.total>selected+1e-3,
        "thermal higher-root fixture became vacuous: selected={selected}, report={thermal:?}");
    assert_eq!(thermal.decision,CpuRootDecision::NotLower);
    assert_eq!(search.result().unwrap().total.to_bits(),selected.to_bits());
    assert_eq!(search.current.state().unwrap().unwrap().density,selected_state.density);
    assert_eq!(search.certificate().unwrap(),&selected_certificate);
    let repeated=search.try_candidate(CpuRootSeed::MagneticMoments(vec![1.0,-1.0]),None,250).unwrap();
    assert_eq!(repeated.decision,CpuRootDecision::NotLower);
    assert_eq!(search.result().unwrap().total.to_bits(),selected.to_bits());
    let bad=search.try_candidate(CpuRootSeed::MagneticMoments(vec![1.0,0.0]),None,250).unwrap();
    assert_eq!(bad.decision,CpuRootDecision::Error);
    assert_eq!(search.result().unwrap().total.to_bits(),selected.to_bits());
    // Inject ONLY the missing-incumbent certificate. The replacement solve,
    // physical qualification and derivative round trip are live calculations.
    search.certificate=None;
    search.qualification_error=Some("injected unqualified incumbent".into());
    let recovered=search.try_candidate(CpuRootSeed::MagneticMoments(vec![1.0,-1.0]),None,250).unwrap();
    println!("SPIN_RECOVERY {recovered:?}");
    assert_eq!(recovered.decision,CpuRootDecision::Recovered);
    assert_eq!(search.current.state().unwrap().unwrap().nel,populations);
    assert_eq!(search.current.state().unwrap().unwrap().nspin,2);
    let before=search.result().unwrap().total;
    search.qualified_gradient().unwrap();
    assert!((search.result().unwrap().total-before).abs()<1e-11);
    assert_eq!(search.current.state().unwrap().unwrap().nspin,2);
    assert_eq!(search.current.state().unwrap().unwrap().nel,populations);
}

#[test]
fn fatal_error_skips_recovery() {
    let mut search = initialized_primary();
    search.record_primary_failure(&Error::InvalidInput("injected invalid configuration".into()));
    let before=search.work;
    assert!(search.recover_if_needed(250).unwrap_err().to_string().contains("invalid configuration"));
    assert_eq!(search.work,before);
    assert!(search.result.is_none());
}
