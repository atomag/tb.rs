use ase::{AtomPairDosLabel, DosBroadening, OverlapPopulationDos};
use mctc::env::Real;
use ndarray::{array, Array1};
use std::f64::consts::PI;
use tblite::wavefunction::Wavefunction;

fn assert_close(actual: Real, expected: Real, tol: Real) {
    assert!(
        (actual - expected).abs() <= tol,
        "actual={actual:.16e} expected={expected:.16e} diff={:.3e} tol={tol:.3e}",
        (actual - expected).abs()
    );
}

fn bonding_wavefunction() -> (Wavefunction, ndarray::Array2<Real>) {
    let overlap = array![[1.0, 0.2], [0.2, 1.0]];
    let norm = (2.0_f64 * (1.0 + 0.2)).sqrt().recip();
    let mut wfn = Wavefunction::default();
    wfn.nspin = 1;
    wfn.coeff = vec![array![[norm, norm], [norm, -norm]]];
    wfn.emo = vec![Array1::from_vec(vec![
        -1.0 / ase::HARTREE_TO_EV,
        1.0 / ase::HARTREE_TO_EV,
    ])];
    wfn.focc = vec![Array1::from_vec(vec![2.0, 0.0])];
    wfn.ao_to_atom = vec![0, 1];
    wfn.ao_to_shell = vec![0, 1];
    wfn.shell_to_atom = vec![0, 1];
    (wfn, overlap)
}

#[test]
fn atom_pair_opdos_uses_overlap_population_weights_without_cohp_claims() -> ase::Result<()> {
    let (wfn, overlap) = bonding_wavefunction();

    let opdos = OverlapPopulationDos::from_wavefunction_atom_pairs(
        &wfn,
        &overlap,
        DosBroadening::Gaussian,
        0.2,
        Some((-2.0, 2.0)),
        401,
    )?;

    assert!(opdos.is_gamma_only());
    assert_eq!(
        opdos.series()[0].label,
        AtomPairDosLabel {
            atom_a: 0,
            atom_b: 0
        }
    );
    assert_eq!(
        opdos.series()[1].label,
        AtomPairDosLabel {
            atom_a: 0,
            atom_b: 1
        }
    );

    let center = 100;
    let width = 0.2;
    let broadening_at_bonding = 2.0 / (PI.sqrt() * width);
    assert_close(opdos.energies_ev()[center], -1.0, 1.0e-12);
    assert_close(
        opdos.series()[0].dos[center],
        (1.0 / 2.4) * broadening_at_bonding,
        1.0e-12,
    );
    assert_close(
        opdos.series()[1].dos[center],
        (0.4 / 2.4) * broadening_at_bonding,
        1.0e-12,
    );

    for index in 0..opdos.energies_ev().len() {
        let series_sum: Real = opdos.series().iter().map(|series| series.dos[index]).sum();
        assert_close(series_sum, opdos.total_opdos()[index], 1.0e-12);
    }
    Ok(())
}
