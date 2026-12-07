//! Explicit orbital-instability recovery never relaxes root qualification.
use mctc::io::{Element,Structure};
use nalgebra::Point3;
use tb::electronic::ElectronicState;
use tb::xtb::gxtb::{CpuDensityRequest,CpuRootDecision,CpuRootSeed,GxtbCpuRootSearch};
use tb::xtb::{Gxtb,ScfOptions};

fn options()->ScfOptions {ScfOptions{energy_tolerance:1e-11,density_tolerance:1e-12,max_iter:250,..ScfOptions::default()}}
fn system()->Structure {Structure::new(vec![Element::Lithium,Element::H],vec![Point3::origin(),Point3::new(0.0,0.0,3.02356)]).unwrap()}
fn search()->GxtbCpuRootSearch {
    let mut s=GxtbCpuRootSearch::new(Gxtb::default(),system(),options()).unwrap();
    s.qualify_with_polish(250).unwrap();s
}
fn expand(s:&GxtbCpuRootSearch)->ElectronicState {
    let reference=s.calculation().state().unwrap().unwrap();let half=&reference.density[0]*0.5;
    let mut state=s.calculation().evaluate_cpu_density(&[half.clone(),half],&options(),CpuDensityRequest::Energy).unwrap().state;
    state.coeff=vec![reference.coeff[0].clone();2];state.emo=vec![reference.emo[0].clone();2];
    state.focc=reference.focc.clone();state.nel=reference.nel.clone();state.nocc=reference.nocc;state.kt=0.0;
    assert_eq!(state.nspin,2);state
}
fn unchanged(s:&GxtbCpuRootSearch,before:&ElectronicState,energy:f64) {
    let after=s.calculation().state().unwrap().unwrap();
    assert_eq!(after.nspin,before.nspin);assert_eq!(after.nel,before.nel);assert_eq!(after.density,before.density);
    assert_eq!(after.coeff,before.coeff);assert_eq!(s.result().unwrap().total,energy);assert!(s.certificate().is_some());
}
fn expanded_restart_equal_root_keeps_the_incumbent() {
    let mut s=search();let state=s.calculation().state().unwrap().unwrap().clone();let energy=s.result().unwrap().total;
    let expanded=expand(&s);let r=s.try_candidate(CpuRootSeed::SpinExpandedRestart(expanded),None,250).unwrap();
    assert_eq!(r.decision,CpuRootDecision::NotLower);assert!(r.work.completed_cycles()<=250);
    unchanged(&s,&state,energy);
}
fn expanded_restart_rejects_wrong_population_hot_corrupt_and_missing_channels() {
    let mut s=search();let before=s.calculation().state().unwrap().unwrap().clone();let energy=s.result().unwrap().total;
    for kind in 0..5 {
        let mut seed=expand(&s);
        match kind {0=>seed.nel[0]+=1.0,1=>seed.kt=0.001,2=>seed.density[0][[0,0]]=f64::NAN,
            3=>{seed.coeff.pop();},_=>{seed.nspin=1;}}
        let r=s.try_candidate(CpuRootSeed::SpinExpandedRestart(seed),None,250).unwrap();
        assert_eq!(r.decision,CpuRootDecision::Error);assert_eq!(r.work.candidate_preparations,0);
        unchanged(&s,&before,energy);
    }
    let ordinary=s.try_candidate(CpuRootSeed::Restart(expand(&s)),None,250).unwrap();
    assert_eq!(ordinary.decision,CpuRootDecision::Error);unchanged(&s,&before,energy);
}
fn all_orbital_probe_preserves_the_qualified_nonorthogonal_root() {
    use tb::xtb::gxtb::{CpuRealStabilityOptions,CpuRealStabilitySpace};
    let mut s=search();let before=s.calculation().state().unwrap().unwrap().clone();
    let energy=s.result().unwrap().total;let work=s.work();
    assert_eq!(s.certificate().unwrap().real_stability,tb::xtb::gxtb::CpuRealStabilityStatus::NotAssessed);
    let report=s.probe_real_stability(CpuRealStabilityOptions {
        space:CpuRealStabilitySpace::Unrestricted,max_products:16,..Default::default()
    }).unwrap();
    assert!(report.dimension>0 && report.products>1 && report.products<=16);
    assert_eq!(report.fock_evaluations,1+2*report.products);
    assert_eq!(s.work().physical_fock_checks-work.physical_fock_checks,report.fock_evaluations);
    assert!((report.scalar_curvatures[1]-report.lowest_curvature).abs()<2e-5);
    assert!(!report.global_stability_certified);
    assert_eq!(s.certificate().unwrap().real_stability,report.status);
    s.qualify_current().unwrap();
    assert_eq!(s.certificate().unwrap().real_stability,report.status);
    unchanged(&s,&before,energy);
}
fn invalid_real_stability_controls_do_no_physical_work() {
    use tb::xtb::gxtb::CpuRealStabilityOptions;
    let mut s=search();let state=s.calculation().state().unwrap().unwrap().clone();
    let energy=s.result().unwrap().total;let work=s.work();
    for kind in 0..4 {
        let mut opts=CpuRealStabilityOptions::default();
        match kind {0=>opts.max_products=1,1=>opts.response_step=f64::NAN,
            2=>opts.response_step=0.0,_=>opts.residual_tolerance=-1.0}
        assert!(s.probe_real_stability(opts).is_err());
        assert_eq!(s.work(),work);unchanged(&s,&state,energy);
    }
}
fn ordinary_cpu_primary_has_no_hidden_stability_work() {
    let mut direct=Gxtb::default().prepare(system()).unwrap();let expected=direct.energy(&options()).unwrap();
    let mut protected=GxtbCpuRootSearch::new(Gxtb::default(),system(),options()).unwrap();
    let primary=protected.solve_primary().unwrap();
    assert!(primary.convergence.converged);
    assert_eq!(primary.convergence.iterations,expected.convergence.iterations);
    assert!((primary.total-expected.total).abs()<=1e-12*expected.total.abs());
    assert_eq!(protected.work().candidate_preparations,0);assert_eq!(protected.work().physical_fock_checks,0);
    let (a,b)=(&protected.calculation().state().unwrap().unwrap().density,&direct.state().unwrap().unwrap().density);
    assert_eq!(a.len(),b.len());
    for (x,y) in a.iter().zip(b) {assert!((x-y).iter().all(|d|d.abs()<=1e-12));}
}
#[test]
fn candidate_seeds_never_replace_the_qualified_incumbent() {
    ordinary_cpu_primary_has_no_hidden_stability_work();
    expanded_restart_equal_root_keeps_the_incumbent();
    expanded_restart_rejects_wrong_population_hot_corrupt_and_missing_channels();
}
#[test]
fn real_stability_probe_preserves_the_root_and_rejects_invalid_controls() {
    invalid_real_stability_controls_do_no_physical_work();
    all_orbital_probe_preserves_the_qualified_nonorthogonal_root();
}
