//! Geometric first derivatives: **translational invariance** `Σ_atoms ∂O/∂R = 0`
//! of the one-electron S, T, V gradients, and the direct-J ERI derivative map
//! against recorded PySCF values.

use integral::{Basis, Shell};

/// Translational-invariance tolerance (machine precision, with accumulation).
const TI_TOL: f64 = 1e-10;

/// A mixed-L, distinct-non-collinear-centre molecule (carries the m4 lesson:
/// non-zero shift structure on every centre).
fn test_basis() -> Basis {
    let a0 = [0.0, 0.0, 0.0];
    let a1 = [0.9, 0.1, -0.2];
    let a2 = [-0.3, 0.8, 0.55];
    Basis::new(vec![
        Shell::new(0, a0, vec![3.4, 0.8], vec![0.4, 0.6]).unwrap(),
        Shell::new(1, a0, vec![1.1], vec![1.0]).unwrap(),
        Shell::new(2, a1, vec![0.9], vec![1.0]).unwrap(),
        Shell::new(1, a2, vec![1.3, 0.5], vec![0.5, 0.7]).unwrap(),
    ])
}

fn charges_of(basis: &Basis) -> Vec<([f64; 3], f64)> {
    basis
        .atoms()
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, (i + 1) as f64))
        .collect()
}

/// PySCF 2.13.1 fixture generated from the exact setup and contraction shape in
/// `ref/pyscf/pyscf/scf/test/test_vhf.py::KnownValues::test_direct_mapdm`:
/// a nonsymmetric `numpy.random.seed(1)` density and the complete
/// `-einsum('nijkl,lk->nij', int2e_ip1_sph, dm)` map. The compact custom p/s
/// basis keeps the committed fixture reviewable while exercising ordered bra
/// blocks, within-shell functions, and off-diagonal `s2kl` density sums.
#[test]
fn direct_j_bra_map_matches_pyscf_nonsymmetric_fixture_elementwise() {
    let basis = Basis::new(vec![
        Shell::new_spherical(1, [0.0, 0.0, 0.0], vec![1.1], vec![1.0]).unwrap(),
        Shell::new_spherical(0, [0.8, -0.2, 0.3], vec![0.7], vec![1.0]).unwrap(),
    ]);
    let density = [
        4.17022004702574001e-1,
        7.20324493442158098e-1,
        1.14374817344886637e-4,
        3.02332572631839769e-1,
        1.46755890817113044e-1,
        9.23385947687977993e-2,
        1.86260211377670903e-1,
        3.45560727043047744e-1,
        3.96767474230669936e-1,
        5.38816734003356945e-1,
        4.19194514403294805e-1,
        6.85219500396759496e-1,
        2.04452249731517433e-1,
        8.78117436390945416e-1,
        2.73875931979261633e-2,
        6.70467510178402226e-1,
    ];
    let expected = [
        8.28289651625944978e-2,
        -1.77984581909802347e-1,
        -1.70570730453458941e-1,
        -5.10753152877176930e-1,
        1.01356495608500741e-1,
        1.47397422864672029e-1,
        -5.14104783844847139e-4,
        -1.34483284620874055e-2,
        1.21747840655119399e-1,
        -5.14104783844847139e-4,
        1.54800086059236758e-1,
        3.00689862954044984e-1,
        3.12193813533494569e-1,
        3.68905595623951060e-2,
        -2.31523915378200745e-1,
        -8.71544909691640418e-2,
        1.01356495608500741e-1,
        1.47397422864672001e-1,
        -5.14104783844846923e-4,
        -1.34483284620874055e-2,
        -2.43111392959214800e-1,
        2.44375448879513707e-2,
        -1.83373358924103252e-1,
        -1.20205166350927772,
        -5.14104783844846923e-4,
        1.08945212184475074e-1,
        1.00526787795755024e-1,
        3.19572334413150555e-3,
        2.28355174771824349e-1,
        8.08567240703383039e-1,
        1.07751644624413750e-1,
        1.92075983148833451e-1,
        1.21747840655119385e-1,
        -5.14104783844846923e-4,
        1.54800086059236758e-1,
        3.00689862954044984e-1,
        -5.14104783844846923e-4,
        1.08945212184475074e-1,
        1.00526787795755052e-1,
        3.19572334413151249e-3,
        -2.35708729764650099e-1,
        -1.78814289722548064e-1,
        3.85216798614533562e-2,
        -1.03738433787468165,
        -1.64021708355336748e-1,
        1.90768621651617974e-2,
        7.66140681781379951e-1,
        2.42984176326097798e-2,
    ];
    let bounds = basis.schwarz_bounds();
    let plan = basis.direct_j_grad(&density, &bounds, 0.0).unwrap();
    let (actual, _) = plan.eval(0..plan.len());
    let worst = actual
        .as_slice()
        .iter()
        .zip(expected)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        worst < 1.0e-11,
        "PySCF nonsymmetric direct map: {worst:.3e}"
    );
}

#[test]
fn translational_invariance_one_electron() {
    let basis = test_basis();
    let charges = charges_of(&basis);
    assert!(basis.overlap_grad().unwrap().max_translational_residual() < TI_TOL);
    assert!(basis.kinetic_grad().unwrap().max_translational_residual() < TI_TOL);
    assert!(
        basis
            .nuclear_grad(&charges)
            .unwrap()
            .max_translational_residual()
            < TI_TOL
    );
}
