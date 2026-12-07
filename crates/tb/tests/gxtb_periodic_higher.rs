//! SI 116/117 physical periodic completion; historical replay stays separate.
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use ndarray::{array, Array2};
use tb::xtb::gxtb::multipole::electrostatics::{DampingParameters, Electrostatics, TermWeights};

fn system() -> Structure {
    Structure::new(
        vec![Element::Lithium, Element::C],
        vec![Point3::new(1.1, 0.7, 0.2), Point3::new(4.3, 1.4, 1.7)],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::new(10., 1.2, 0.4, 0., 11., 0.9, 0., 0., 12.)),
        PeriodicBoundary::Bulk,
    )
}
fn high() -> TermWeights {
    TermWeights {
        charge_dipole: 0.,
        dipole_dipole: 0.,
        charge_quadrupole: 0.,
        dipole_quadrupole: 1.,
        quadrupole_quadrupole: 1.,
    }
}
fn model(n: usize, radius: f64) -> Electrostatics {
    Electrostatics::from_reference_distances_with_dipole_response_scales(
        Array2::from_elem((n, n), 2.0),
        DampingParameters::gxtb_2025_defaults(),
        high(),
        (0..n).map(|i| if i == 0 { 0.0 } else { 1.3 }).collect(),
    )
    .unwrap()
    .with_fock_term_weights(high())
    .unwrap()
    .with_periodic_higher_rank_cutoff(radius, 4.)
    .unwrap()
}
fn moments() -> (Array2<f64>, Array2<f64>) {
    (
        array![[0.3, -0.2], [0.1, 0.4], [-0.25, 0.2]],
        array![
            [0.4, -0.3],
            [0.1, 0.2],
            [-0.1, 0.6],
            [0.07, -0.1],
            [-0.09, 0.13],
            [-0.3, -0.3]
        ],
    )
}
fn energy(m: &Electrostatics, s: &Structure, mu: &Array2<f64>, q: &Array2<f64>) -> f64 {
    m.energy(s, &vec![0.; s.natoms], mu, q).unwrap()
}
fn periodic_higher_terms_have_nonzero_energy() {
    let s = system();
    let m = model(2, 17.);
    let (mu, q) = moments();
    let terms = m.energy_terms(&s, &[0., 0.], &mu, &q).unwrap();
    assert!(terms.dipole_quadrupole.abs() > 1e-8 && terms.quadrupole_quadrupole.abs() > 1e-8);
}
fn periodic_higher_rank_gradients_sum_to_total() {
    let s = system();
    let m = model(2, 17.);
    let (mu, q) = moments();
    let mut g = Array2::zeros((2, 3));
    let mut sigma = Array2::zeros((3, 3));
    m.gradient_sigma_into(&s, &[0., 0.], &mu, &q, &mut g, &mut sigma)
        .unwrap();
    let ranks = m
        .periodic_rank_gradient_sigma_and_scale_adjoints(&s, &[0., 0.], &mu, &q)
        .unwrap();
    for (a, b) in g
        .iter()
        .zip((&ranks.gradient[3] + &ranks.gradient[4]).iter())
    {
        assert!((a - b).abs() < 1e-12);
    }
    assert!(sigma.iter().any(|v| v.abs() > 1e-6));
}
fn periodic_higher_self_images_translation_replication_and_cache() {
    let s = system();
    let m = model(2, 28.);
    let (mu, q) = moments();
    let center = energy(&m, &s, &mu, &q);
    let mut shifted = s.clone();
    shifted.positions[1].coords += s.lattice.as_ref().unwrap().vectors.column(0);
    assert!((energy(&m, &shifted, &mu, &q) - center).abs() < 1e-12);
    let grid = tb::xtb::gxtb::GxtbPeriodicSampling::new(&s, [2, 1, 1], 0, 4).unwrap();
    let mm = Array2::from_shape_fn((3, 4), |(a, i)| mu[[a, i % 2]]);
    let qq = Array2::from_shape_fn((6, 4), |(a, i)| q[[a, i % 2]]);
    let replicated = model(4, 28.)
        .with_dipole_response_scales(vec![0., 1.3, 0., 1.3])
        .unwrap();
    assert!((energy(&replicated, grid.supercell(), &mm, &qq) / 2. - center).abs() < 1e-12);
    let _ = energy(&m, &s, &(&mu * 0.7), &(&q * 1.2));
    assert_eq!(energy(&m, &s, &mu, &q), center);
    // One atom has nonzero QQ self-image energy. Atomic force cancels;
    // its cell derivative remains and includes the 1/2 image weight.
    let one = Structure::new(vec![Element::C], vec![Point3::new(0.2, 0.3, 0.4)])
        .unwrap()
        .with_lattice(s.lattice.clone().unwrap(), PeriodicBoundary::Bulk);
    let om = model(1, 17.);
    let z = Array2::zeros((3, 1));
    let oq = q.slice(ndarray::s![.., 0..1]).to_owned();
    let e = energy(&om, &one, &z, &oq);
    assert!(e.abs() > 1e-10);
    let mut g = Array2::zeros((1, 3));
    let mut sig = Array2::zeros((3, 3));
    om.gradient_sigma_into(&one, &[0.], &z, &oq, &mut g, &mut sig)
        .unwrap();
    assert_eq!(g, Array2::<f64>::zeros((1, 3)));
    assert!(sig.iter().any(|v| v.abs() > 1e-10));
}
fn periodic_higher_finite_limit_radius_convergence_and_historical_separation() {
    let s = system();
    let m = model(2, 80.);
    let (mu, q) = moments();
    let mut finite = s.clone();
    finite.periodic = PeriodicBoundary::None;
    finite.lattice = None;
    let target = energy(&m, &finite, &mu, &q);
    let mut large = s.clone();
    large.lattice = Some(Lattice::new(Matrix3::identity() * 200.));
    assert!((energy(&m, &large, &mu, &q) - target).abs() < 1e-13);
    let historical = m
        .clone()
        .with_unscaled_dipole_no_trace_periodic_derivatives();
    assert_eq!(energy(&historical, &large, &mu, &q), 0.);
    let mut last: Option<f64> = None;
    for radius in [40., 60., 80., 120.] {
        let e = energy(
            &m.clone()
                .with_periodic_higher_rank_cutoff(radius, 10.)
                .unwrap(),
            &s,
            &mu,
            &q,
        );
        println!("HIGHER_RANK_TEST radius={radius} energy={e:e}");
        if radius == 120. {
            assert!((e - last.unwrap()).abs() < 1e-7);
        }
        last = Some(e);
    }
    assert!(m.clone().with_periodic_higher_rank_cutoff(10., 0.).is_err());
    assert!(m
        .clone()
        .with_periodic_higher_rank_cutoff(f64::NAN, 2.)
        .is_err());
}
#[test]
fn periodic_higher_rank_electrostatics_invariants() {
    periodic_higher_terms_have_nonzero_energy();
    periodic_higher_rank_gradients_sum_to_total();
    periodic_higher_self_images_translation_replication_and_cache();
    periodic_higher_finite_limit_radius_convergence_and_historical_separation();
}
