//! Large-cell ground-state boundary required by periodic STDA input.
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::Matrix3;
use ndarray::Array2;
use tb::xtb::{Gxtb, ScfOptions};

fn water() -> Structure {
    Structure::new(
        vec![Element::O, Element::H, Element::H],
        vec![
            [0.0, 0.0, 0.0].into(),
            [0.0, 1.432336, 1.107152].into(),
            [0.0, -1.432336, 1.107152].into(),
        ],
    )
    .unwrap()
}
#[test]
fn periodic_ground_state_is_invariant_to_cell_representatives() {
    for periodicity in [
        PeriodicBoundary::Chain,
        PeriodicBoundary::Slab,
        PeriodicBoundary::Bulk,
    ] {
        let mut energies = Vec::new();
        for centered in [false, true] {
            let mut structure = water().with_lattice(
                Lattice::new(Matrix3::from_diagonal_element(120.0)),
                periodicity,
            );
            if centered {
                for p in &mut structure.positions {
                    p.x += 30.0;
                    p.y += 30.0;
                    p.z += 30.0;
                }
            }
            let mut session = Gxtb::default().prepare(structure).unwrap();
            let result = session.energy(&ScfOptions::default()).unwrap();
            assert!(
                result.convergence.converged,
                "{periodicity:?}: {:?}",
                result.convergence
            );
            energies.push(result.total);
        }
        eprintln!(
            "REPRESENTATIVE {periodicity:?} energies={energies:?} delta={}",
            (energies[0] - energies[1]).abs()
        );
        assert!(
            (energies[0] - energies[1]).abs() < 1.0e-8,
            "{periodicity:?}: {energies:?}"
        );
    }
}

fn difference(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

#[test]
fn fixed_density_large_cell_boundary_is_finite_and_observable() {
    let options = ScfOptions::default();
    let mut finite = Gxtb::default().prepare(water()).unwrap();
    let reference = finite.energy(&options).unwrap();
    assert!(reference.convergence.converged);
    let state = finite.state().unwrap().unwrap().clone();
    let origin = finite
        .fixed_density_full_ledger_from_density(state.density[0].view(), &options)
        .unwrap();
    eprintln!(
        "finite E={:.16} {:?}",
        reference.total, origin.scc_potential
    );
    for periodicity in [
        PeriodicBoundary::Chain,
        PeriodicBoundary::Slab,
        PeriodicBoundary::Bulk,
    ] {
        let structure = water().with_lattice(
            Lattice::new(Matrix3::from_diagonal_element(120.0)),
            periodicity,
        );
        let mut periodic = Gxtb::default().prepare(structure).unwrap();
        let ledger = periodic
            .fixed_density_full_ledger_from_density(state.density[0].view(), &options)
            .unwrap();
        let f = &ledger.matrices.hamiltonian.as_ref().unwrap()[0];
        let f0 = &origin.matrices.hamiltonian.as_ref().unwrap()[0];
        let before = &ledger.fock_before_dense_exchange[0];
        let before0 = &origin.fock_before_dense_exchange[0];
        eprintln!("{periodicity:?}: dS={} dH0={} dFpre={} dF={} dDense={}\nH0={:?}\nFpre={before:?}\nF={f:?}\nPOT={:?}",
            difference(&ledger.matrices.overlap, &origin.matrices.overlap),
            difference(&ledger.one_electron_hamiltonian, &origin.one_electron_hamiltonian),
            difference(before,before0), difference(f,f0), difference(&(f-before), &(f0-before0)),
            ledger.one_electron_hamiltonian, ledger.scc_potential);
        assert!(f.iter().all(|x| x.is_finite()));
        periodic.replace_state(state.clone()).unwrap();
        let seeded = periodic.energy(&options).unwrap();
        eprintln!(
            "{periodicity:?}: seeded convergence={} steps={} E={:.16}",
            seeded.convergence.converged, seeded.convergence.iterations, seeded.total
        );
    }
}
