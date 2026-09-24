use super::*;
use crate::xtb::gxtb::model::{Model, ResponseLevel};
use mctc::io::{Lattice, PeriodicBoundary};
use nalgebra::{Matrix3, Point3};

#[test]
fn resident_response_h0_matches_dual_basis_and_onsite_adjoint_owners() {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.1, -0.2, 0.3), Point3::new(1.9, 0.1, -0.2), Point3::new(-0.6, 1.7, 0.15)],
    ).unwrap().with_lattice(Lattice::new(Matrix3::new(8.0, 0.2, 0.0, 0.0, 8.5, -0.1, 0.0, 0.0, 9.0)), PeriodicBoundary::Bulk);
    let model = Model::from_gxtb_tables(&structure).unwrap();
    let prepared = model.prepare_pre_scf_components_with_gxtb_defaults_for_capability(
        &structure, 0.0, ResponseLevel::NuclearDerivatives,
    ).unwrap();
    let basis = &prepared.h0_basis;
    let normal = &prepared.acp_basis;
    let h0 = CoreHamiltonian::new_gxtb(&structure, basis).unwrap();
    let context = build_hamiltonian_derivative_context_with_cutoff(&structure, basis, basis.realspace_cutoff(None)).unwrap();
    let selfenergy = (0..basis.nsh).map(|i| -0.3 - 0.03 * i as f64).collect::<Vec<_>>();
    let selfenergy_cn = (0..basis.nsh).map(|i| 0.015 + 0.003 * i as f64).collect::<Vec<_>>();
    let h0_qeff = prepared.state.h0_qvszp_effective_charges();
    let normal_qeff = prepared.state.qvszp_effective_charges();
    let sources = ResponseSources::new(basis.nao, basis.nsh, 3, 3).unwrap();
    let rows = ResponseRows::new(3).unwrap();
    let mut builder = ResponseBuilder::new(sources.len, rows.len).unwrap();
    add_gxtb_resident_h0_response(&h0, &structure, basis, normal, &context, &selfenergy,
        &selfenergy_cn, h0_qeff, normal_qeff, sources, rows, &mut builder).unwrap();
    builder.linear(0, 0, 1.0).unwrap();
    let mut anisotropy_jacobian = ResponseBuilder::new(rows.len, rows.final_len()).unwrap();
    add_gxtb_resident_anisotropy_response(&structure, normal, sources, rows, &mut builder, &mut anisotropy_jacobian).unwrap();
    let anisotropy_jacobian = anisotropy_jacobian.finish().unwrap();
    let program = builder.finish().unwrap();
    let field = gxtb_h0_anisotropy_field(&structure).unwrap();
    let h0_derivatives = crate::xtb::qvszp::qvszp_descriptor_derivative_cgtos(&structure, h0_qeff, true).unwrap();
    let normal_derivatives = crate::xtb::qvszp::qvszp_descriptor_derivative_cgtos(&structure, normal_qeff, false).unwrap();
    for magnitude in [0.13, -0.17] {
        let density = Array2::from_shape_fn((basis.nao, basis.nao), |(i, j)| magnitude * ((i + j + 1) as f64).cos());
        let xmat = Array2::from_shape_fn((basis.nao, basis.nao), |(i, j)| -0.15 * magnitude * ((i + j + 2) as f64).sin());
        let vat = Array2::zeros((3, 1));
        let vsh = Array2::from_shape_fn((basis.nsh, 1), |(i, _)| magnitude * (i as f64 + 0.7));
        let vao = Array2::from_shape_fn((basis.nao, 1), |(i, _)| vsh[[basis.ao2sh[i], 0]]);
        let vdp = Array3::from_shape_fn((3, 3, 1), |(c, a, _)| magnitude * ((c + 3 * a + 2) as f64).sin());
        let vqp = Array3::from_shape_fn((6, 3, 1), |(c, a, _)| magnitude * ((c + 6 * a + 1) as f64).cos());
        let fused_dp = Array3::from_shape_fn((3, 3, 1), |(c, a, _)| vdp[[c, a, 0]] + field[[a, c]]);
        let pot = FinalizedScfPotential { nspin: 1, nat: 3, nsh: basis.nsh, nao: basis.nao,
            vat: &vat, vsh: &vsh, vao: &vao, vdp: &vdp, vqp: &vqp };
        let fused_pot = FinalizedScfPotential { vdp: &fused_dp, ..pot };
        let spin = HamiltonianSpinInputs::restricted(&density, &xmat);
        let mut gradient = Array2::zeros((3, 3));
        let mut sigma = Array2::zeros((3, 3));
        let mut cn = Array1::zeros(3);
        let mut h0_adjoint = Array1::zeros(3);
        let mut workspace = HamiltonianGradientWorkspace::default();
        h0.get_gxtb_hamiltonian_gradient_and_qvszp_adjoint_into_dual_basis(
            &structure, &context, basis, normal, &spin, &fused_pot, &selfenergy, &selfenergy_cn,
            &h0_derivatives, &mut h0_adjoint, &mut cn, &mut gradient, &mut sigma, &mut workspace,
        ).unwrap();
        let normal_adjoint = gxtb_h0_qvszp_normal_effective_charge_adjoint(
            &h0, &structure, basis, normal, &context, spin, &pot, &normal_derivatives,
        ).unwrap();
        let mut values = vec![0.0; sources.len];
        values[0] = 1.0;
        for i in 0..basis.nao { for j in 0..basis.nao {
            values[sources.p(i, j)] = density[[i, j]];
            values[sources.w(i, j)] = xmat[[i, j]];
        }}
        for shell in 0..basis.nsh { values[sources.scalar_potential + shell] = vsh[[shell, 0]]; }
        for atom in 0..3 {
            for c in 0..3 { values[sources.dipole_potential + 3 * atom + c] = vdp[[c, atom, 0]]; }
            for c in 0..6 { values[sources.quadrupole_potential + 6 * atom + c] = vqp[[c, atom, 0]]; }
        }
        let actual = program.evaluate(&values);
        let anisotropy_adjoint = crate::integral::multipole::compute_multipole_fused_local_centered_vector_field_adjoint(
            normal, &structure, structure.lattice.as_ref(), density.view(),
        ).unwrap();
        let anisotropy_reference = gxtb_h0_anisotropy_field_gradient(&structure, anisotropy_adjoint.view()).unwrap();
        let anisotropy_actual = anisotropy_jacobian.evaluate(&actual);
        for (a, b) in anisotropy_actual[1..10].iter().zip(anisotropy_reference.gradient.iter()) {
            assert!((a - b).abs() < 3.0e-12, "anisotropy chain {a:e} vs {b:e}");
        }
        for (label, start, reference) in [
            ("gradient", rows.post_gradient, gradient.as_slice().unwrap()),
            ("sigma", rows.post_sigma, sigma.as_slice().unwrap()),
            ("CN", rows.post_cn, cn.as_slice().unwrap()),
            ("H0 qeff", rows.h0_qeff, h0_adjoint.as_slice().unwrap()),
            ("normal qeff", rows.normal_qeff, normal_adjoint.as_slice().unwrap()),
            ("image-local anisotropy", rows.anisotropy_adjoint, anisotropy_adjoint.as_slice().unwrap()),
        ] {
            let error = actual[start..start + reference.len()].iter().zip(reference).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
            assert!(reference.iter().any(|x| x.abs() > 1.0e-8), "vacuous {label}");
            assert!(error < 3.0e-11, "{label}: {error:e}");
        }
    }
}
