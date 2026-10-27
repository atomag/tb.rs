//! Explicit Li metal reference diagnosis for graphite intercalation voltage.
//! Single neutral Li atom has one electron and a collinear doublet. No atom
//! electron smearing, endmember SCF fallback, or fitted voltage correction.
#![cfg(feature="gxtb-audit")]
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tb::xtb::{Gxtb, ScfOptions};

#[test]
#[ignore = "opt-in physical Li atom/metal cohesive-energy diagnosis"]
fn isolated_lithium_atomic_reference() {
    let mut atom=Structure::new(vec![Element::Lithium],vec![Point3::origin()]).unwrap();
    atom.num_unpaired=1;
    let mut calc=Gxtb::default().with_spin_polarization().prepare(atom).unwrap();
    let options=ScfOptions{energy_threshold:1e-11,density_threshold:1e-12,
        max_iterations:250,..ScfOptions::default()};
    let result=calc.energy(&options).unwrap();
    let state=calc.state().unwrap().unwrap();
    let li_mu=-7.531448469714148_f64;
    let cohesive=(result.total-li_mu)*27.211386245988_f64;
    println!("VOLTAGE_LI_ATOM energy_Ha={:.15e} converged={} \
        iterations={} nspin={} nalpha={:.14} nbeta={:.14} \
        metal_mu_Ha={li_mu:.15e} cohesive_eV_per_Li={cohesive:.9}",
        result.total,result.convergence.converged,
        result.convergence.iterations,state.nspin,state.nel[0],state.nel[1]);
    assert!(result.convergence.converged && state.nspin==2
        && (state.nel[0]-1.0).abs()<1e-12 && state.nel[1].abs()<1e-12,
        "strict neutral atomic Li doublet reference is unqualified");
    assert!(cohesive.is_finite());
}
