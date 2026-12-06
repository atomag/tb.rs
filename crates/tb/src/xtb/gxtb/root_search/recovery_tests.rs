//! Fault-injection tests of recovery ownership. Chemical results are computed live.
use super::*;
use mctc::io::{Element, Lattice, PeriodicBoundary};
use nalgebra::{Matrix3, Point3};

fn initialized_primary() -> GxtbCpuRootSearch {
    let structure = Structure::new(vec![Element::Lithium; 2],
        vec![Point3::origin(), Point3::new(3.2,3.2,3.2)]).unwrap()
        .with_lattice(Lattice::new(Matrix3::identity()*6.4), PeriodicBoundary::Bulk);
    let options = ScfOptions {energy_tolerance:1e-11,density_tolerance:1e-12,
        max_iter:250,..ScfOptions::default()};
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
fn fatal_error_skips_recovery() {
    let mut search = initialized_primary();
    search.record_primary_failure(&Error::InvalidInput("injected invalid configuration".into()));
    let before=search.work;
    assert!(search.recover_if_needed(250).unwrap_err().to_string().contains("invalid configuration"));
    assert_eq!(search.work,before);
    assert!(search.result.is_none());
}
