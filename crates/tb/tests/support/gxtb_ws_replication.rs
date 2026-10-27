//! Independent prediction for the cell-dependent MFX and BO parts of KFOCK.
//! BO: E=nspin/2 sum_ij B_ij (SP)_ij (SP)_ji; F=nspin/2 [XS+(XS)^T],
//! X=B o SP. This is independent of the production KFOCK source machinery.
//! WS support grows with the electronic cell. Coherent representation lifts
//! therefore compare the measured exchange change to this analytic change,
//! while every cell-independent component retains its exact covariance gate.
use mctc::io::Structure;
use ndarray::Array2;
use tb::audit::exchange::{gxtb_mfx_wigner_seitz, gxtb_bocorr_wigner_seitz, mfx_energy_from_fock, mfx_fock_matrix_compact};
use tb::basis::BasisSet;
pub fn surface(
    s: &Structure,
    b: &BasisSet,
    overlap: &Array2<f64>,
    p: &[Array2<f64>],
) -> (f64, Vec<Array2<f64>>) {
    let shell = gxtb_mfx_wigner_seitz(s, b, None).unwrap().0;
    let gamma = Array2::from_shape_fn((b.nao, b.nao), |(i, j)| shell[[b.ao2sh[i], b.ao2sh[j]]]);
    let bo = gxtb_bocorr_wigner_seitz(s, None).unwrap().0;
    let bo_ao = Array2::from_shape_fn((b.nao,b.nao), |(i,j)| bo[[b.sh2at[b.ao2sh[i]],b.sh2at[b.ao2sh[j]]]]);
    assert!(p.len() == 1 || p.len() == 2);
    let mut energy = 0.0;
    let f = p
        .iter()
        .map(|d| {
            let mut f = mfx_fock_matrix_compact(overlap.view(), d.view(), gamma.view()).unwrap()
                * p.len() as f64;
            let x = (&bo_ao * &overlap.dot(d)).dot(overlap);
            f += &((&x + &x.t()) * (0.5 * p.len() as f64));
            energy += mfx_energy_from_fock(f.view(), d.view()).unwrap();
            f
        })
        .collect();
    (energy, f)
}
