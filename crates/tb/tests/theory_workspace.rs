//! Public type identity across the numerical implementation crate boundaries.
use std::any::TypeId;

#[test]
fn public_error_and_hamiltonian_types_keep_one_identity() {
    assert_eq!(TypeId::of::<tb::Error>(), TypeId::of::<tb_core::Error>());
    assert_eq!(TypeId::of::<tb::error::Warning>(), TypeId::of::<tb_core::Warning>());
    assert_eq!(TypeId::of::<tb::xtb::spec::BondType>(), TypeId::of::<tb_core::spec::BondType>());
    let result: tb::Result<()> = tb_core::Result::Ok(());
    result.unwrap();
}

#[test]
fn public_scf_types_are_the_canonical_implementations() {
    assert_eq!(TypeId::of::<tb::scf::PulayMixer>(), TypeId::of::<tb_scf::mixer::PulayMixer>());
    assert_eq!(TypeId::of::<tb::scf::ConvergenceCriteria>(), TypeId::of::<tb_scf::convergence::ConvergenceCriteria>());
    assert_eq!(TypeId::of::<tb::scf::ConvergenceStatus>(), TypeId::of::<tb_scf::convergence::ConvergenceStatus>());
}

#[test]
fn public_correlation_and_coordination_types_keep_one_identity() {
    #[cfg(feature = "wgxtb")]
    assert_eq!(TypeId::of::<tb::xtb::wgxtb::RccsdOptions>(), TypeId::of::<tb_wgxtb::ccsd::RccsdOptions>());
    assert_eq!(TypeId::of::<tb::ncoord::gfn2::Gfn2NCoord>(), TypeId::of::<tb_gfn2::ncoord::Gfn2NCoord>());
}

#[test]
fn public_qvszp_types_and_owned_values_keep_their_canonical_owner() {
    assert_eq!(TypeId::of::<tb::xtb::qvszp::QvszpPrimitive>(), TypeId::of::<tb_gxtb::qvszp::QvszpPrimitive>());
    assert_eq!(TypeId::of::<tb::xtb::qvszp::QvszpShell>(), TypeId::of::<tb_gxtb::qvszp::QvszpShell>());
    let table = tb::xtb::qvszp::gxtb_qvszp_basis_table();
    assert_eq!(table.elements, tb_gxtb::data::qvszp_basis_data::basis_elements());
}

#[test]
fn public_theory_tables_preserve_values() {
    assert_eq!(tb::xtb::gxtb_param_data::REP_ALPHA, tb_gxtb::data::gxtb_param_data::REP_ALPHA);
}
