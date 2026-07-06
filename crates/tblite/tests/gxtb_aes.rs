use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::{array, Array2, Array3};
use tblite::scf::potential::ScfPotentialScratch;
use tblite::xtb::gxtb_aes::{
    gxtb_aes_dipole_response_scales_from_tables, gxtb_aes_reference_distances_from_tables,
    GxtbAesDampingParameters, GxtbAesEnergyTerms, GxtbAesTermWeights,
    GxtbAnisotropicElectrostatics,
};

const QPAT_FORTRAN_TO_INTERNAL: [usize; 6] = [0, 1, 3, 2, 4, 5];

fn assert_close(actual: Real, expected: Real, tol: Real) {
    assert!(
        (actual - expected).abs() <= tol,
        "actual {actual:.16e} expected {expected:.16e} delta {:.3e} tol {:.3e}",
        (actual - expected).abs(),
        tol
    );
}

fn triatomic_probe() -> Structure {
    Structure::new(
        vec![Element::Oxygen, Element::Nitrogen, Element::Hydrogen],
        vec![
            Point3::new(-0.18, 0.07, 0.04),
            Point3::new(1.46, -0.29, 0.37),
            Point3::new(0.51, 1.33, -0.42),
        ],
    )
    .unwrap()
}

fn table_probe() -> Structure {
    Structure::new(
        vec![
            Element::Hydrogen,
            Element::Carbon,
            Element::Nitrogen,
            Element::Oxygen,
            Element::Fluorine,
            Element::Chlorine,
        ],
        vec![
            Point3::new(0.00, 0.00, 0.00),
            Point3::new(1.72, 0.13, -0.22),
            Point3::new(-1.34, 1.41, 0.31),
            Point3::new(0.22, -1.71, 0.58),
            Point3::new(2.61, 1.44, -0.37),
            Point3::new(-2.52, -1.31, -0.69),
        ],
    )
    .unwrap()
}

fn manual_reference_distances() -> Array2<Real> {
    array![[0.0, 1.19, 1.07], [1.19, 0.0, 1.33], [1.07, 1.33, 0.0]]
}

fn charges() -> Vec<Real> {
    vec![-0.37, 0.21, 0.16]
}

fn dipoles() -> Array2<Real> {
    array![
        [0.12, -0.18, 0.07],
        [-0.05, 0.14, -0.11],
        [0.09, 0.04, -0.16],
    ]
}

fn quadrupoles() -> Array2<Real> {
    array![
        [0.18, -0.09, 0.06],
        [0.04, 0.07, -0.03],
        [-0.13, 0.12, -0.05],
        [0.02, -0.08, 0.10],
        [-0.07, 0.05, 0.04],
        [-0.05, -0.03, -0.01],
    ]
}

fn dot3(lhs: [Real; 3], rhs: [Real; 3]) -> Real {
    lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2]
}

fn dipole_at(dipoles: &Array2<Real>, atom: usize) -> [Real; 3] {
    [dipoles[[0, atom]], dipoles[[1, atom]], dipoles[[2, atom]]]
}

fn quadrupole_at(quadrupoles: &Array2<Real>, atom: usize) -> [Real; 6] {
    [
        quadrupoles[[0, atom]],
        quadrupoles[[1, atom]],
        quadrupoles[[2, atom]],
        quadrupoles[[3, atom]],
        quadrupoles[[4, atom]],
        quadrupoles[[5, atom]],
    ]
}

fn qv(q: [Real; 6], v: [Real; 3]) -> [Real; 3] {
    [
        q[0] * v[0] + q[1] * v[1] + q[3] * v[2],
        q[1] * v[0] + q[2] * v[1] + q[4] * v[2],
        q[3] * v[0] + q[4] * v[1] + q[5] * v[2],
    ]
}

fn qvv(q: [Real; 6], v: [Real; 3]) -> Real {
    dot3(v, qv(q, v))
}

fn trace_q(lhs: [Real; 6], rhs: [Real; 6]) -> Real {
    lhs[0] * rhs[0]
        + lhs[2] * rhs[2]
        + lhs[5] * rhs[5]
        + 2.0 * (lhs[1] * rhs[1] + lhs[3] * rhs[3] + lhs[4] * rhs[4])
}

fn damping(k: Real, ks: Real, distance: Real, reference_distance: Real) -> Real {
    0.5 * k * (1.0 - libm::erf(-ks * (distance - reference_distance)))
}

fn independent_eq116_terms(
    structure: &Structure,
    reference_distances: &Array2<Real>,
    damping_params: GxtbAesDampingParameters,
    charges: &[Real],
    dipoles: &Array2<Real>,
    quadrupoles: &Array2<Real>,
) -> GxtbAesEnergyTerms {
    let mut terms = GxtbAesEnergyTerms::default();
    for iat in 0..structure.natoms {
        for jat in (iat + 1)..structure.natoms {
            let ri = structure.positions[iat];
            let rj = structure.positions[jat];
            let rvec = [rj.x - ri.x, rj.y - ri.y, rj.z - ri.z];
            let r2 = dot3(rvec, rvec);
            let r = r2.sqrt();
            let r3 = r * r2;
            let r5 = r3 * r2;
            let r7 = r5 * r2;
            let r9 = r7 * r2;
            let f3 = damping(
                damping_params.k3,
                damping_params.k3s,
                r,
                reference_distances[[iat, jat]],
            );
            let f5 = damping(
                damping_params.k5,
                damping_params.k5s,
                r,
                reference_distances[[iat, jat]],
            );
            let f7 = damping(
                damping_params.k7,
                damping_params.k7s,
                r,
                reference_distances[[iat, jat]],
            );
            let f9 = damping(
                damping_params.k9,
                damping_params.k9s,
                r,
                reference_distances[[iat, jat]],
            );
            let qi = charges[iat];
            let qj = charges[jat];
            let mui = dipole_at(dipoles, iat);
            let muj = dipole_at(dipoles, jat);
            let ti = quadrupole_at(quadrupoles, iat);
            let tj = quadrupole_at(quadrupoles, jat);
            let r_mui = dot3(rvec, mui);
            let r_muj = dot3(rvec, muj);
            let ti_rr = qvv(ti, rvec);
            let tj_rr = qvv(tj, rvec);
            let ti_r = qv(ti, rvec);
            let tj_r = qv(tj, rvec);

            terms.charge_dipole += f3 * (qj * r_mui - qi * r_muj) / r3;
            terms.dipole_dipole += f5 * (r2 * dot3(mui, muj) - 3.0 * r_mui * r_muj) / r5;
            terms.charge_quadrupole += f5 * (qj * ti_rr + qi * tj_rr) / r5;
            terms.dipole_quadrupole += -f7
                * ((5.0 * ti_rr * r_muj - 2.0 * dot3(ti_r, muj) * r2)
                    - (5.0 * r_mui * tj_rr - 2.0 * dot3(tj_r, mui) * r2))
                / r7;
            terms.quadrupole_quadrupole += f9
                * (35.0 * ti_rr * tj_rr - 20.0 * dot3(ti_r, tj_r) * r2
                    + 3.0 * trace_q(ti, tj) * r2 * r2)
                / (3.0 * r9);
        }
    }
    terms
}

#[test]
fn gxtb_aes_eq116_terms_match_independent_reference_for_all_five_channels() {
    let structure = triatomic_probe();
    let reference_distances = manual_reference_distances();
    let damping_params = GxtbAesDampingParameters::gxtb_2025_defaults();
    let model = GxtbAnisotropicElectrostatics::from_reference_distances(
        reference_distances.clone(),
        damping_params,
        GxtbAesTermWeights::all_paper_terms(),
    )
    .unwrap();
    let charges = charges();
    let dipoles = dipoles();
    let quadrupoles = quadrupoles();

    let actual = model
        .paper_energy_terms(&structure, &charges, &dipoles, &quadrupoles)
        .unwrap();
    let expected = independent_eq116_terms(
        &structure,
        &reference_distances,
        damping_params,
        &charges,
        &dipoles,
        &quadrupoles,
    );

    assert_close(actual.charge_dipole, expected.charge_dipole, 2.0e-16);
    assert_close(actual.dipole_dipole, expected.dipole_dipole, 2.0e-16);
    assert_close(
        actual.charge_quadrupole,
        expected.charge_quadrupole,
        2.0e-16,
    );
    assert_close(
        actual.dipole_quadrupole,
        expected.dipole_quadrupole,
        2.0e-16,
    );
    assert_close(
        actual.quadrupole_quadrupole,
        expected.quadrupole_quadrupole,
        2.0e-16,
    );
    assert!(
        actual.dipole_quadrupole.abs() > 1.0e-8 && actual.quadrupole_quadrupole.abs() > 1.0e-8,
        "high-order AES channels should be active in the energy boundary"
    );
}

#[test]
fn gxtb_aes_default_fock_is_derivative_of_active_scf_channels_only() {
    let structure = triatomic_probe();
    let reference_distances = manual_reference_distances();
    let charges = charges();
    let dipoles = dipoles();
    let quadrupoles = quadrupoles();
    let full_weights = GxtbAesTermWeights::all_paper_terms();
    let active_weights = GxtbAesTermWeights::scf_active_defaults();
    let full_energy_default_fock = GxtbAnisotropicElectrostatics::from_reference_distances(
        reference_distances,
        GxtbAesDampingParameters::gxtb_2025_defaults(),
        full_weights,
    )
    .unwrap();
    let active_energy_model = full_energy_default_fock
        .clone()
        .with_term_weights(active_weights)
        .unwrap()
        .with_fock_term_weights(active_weights)
        .unwrap();

    let mut potential = ScfPotentialScratch {
        nspin: 1,
        nat: structure.natoms,
        nsh: 0,
        nao: 0,
        vat: Array2::zeros((structure.natoms, 1)),
        vsh: Array2::zeros((0, 1)),
        vdp: Array3::zeros((3, structure.natoms, 1)),
        vqp: Array3::zeros((6, structure.natoms, 1)),
    };
    full_energy_default_fock
        .accumulate_potential_into(
            &structure,
            &charges,
            &dipoles,
            &quadrupoles,
            &mut potential,
            0,
        )
        .unwrap();

    let active_energy = |q: &[Real], d: &Array2<Real>, qpat: &Array2<Real>| -> Real {
        active_energy_model
            .energy(&structure, q, d, qpat)
            .expect("active AES energy")
    };
    let full_energy = |q: &[Real], d: &Array2<Real>, qpat: &Array2<Real>| -> Real {
        full_energy_default_fock
            .energy(&structure, q, d, qpat)
            .expect("full AES energy")
    };
    let step = 1.0e-6;
    let mut max_full_minus_fock_gap: Real = 0.0;

    for atom in 0..structure.natoms {
        let mut q_plus = charges.clone();
        let mut q_minus = charges.clone();
        q_plus[atom] += step;
        q_minus[atom] -= step;
        let expected = (active_energy(&q_plus, &dipoles, &quadrupoles)
            - active_energy(&q_minus, &dipoles, &quadrupoles))
            / (2.0 * step);
        assert_close(potential.vat[[atom, 0]], expected, 5.0e-9);
        let full_expected = (full_energy(&q_plus, &dipoles, &quadrupoles)
            - full_energy(&q_minus, &dipoles, &quadrupoles))
            / (2.0 * step);
        max_full_minus_fock_gap =
            max_full_minus_fock_gap.max((full_expected - potential.vat[[atom, 0]]).abs());

        for axis in 0..3 {
            let mut plus = dipoles.clone();
            let mut minus = dipoles.clone();
            plus[[axis, atom]] += step;
            minus[[axis, atom]] -= step;
            let expected = (active_energy(&charges, &plus, &quadrupoles)
                - active_energy(&charges, &minus, &quadrupoles))
                / (2.0 * step);
            assert_close(potential.vdp[[axis, atom, 0]], expected, 1.0e-8);
            let full_expected = (full_energy(&charges, &plus, &quadrupoles)
                - full_energy(&charges, &minus, &quadrupoles))
                / (2.0 * step);
            max_full_minus_fock_gap =
                max_full_minus_fock_gap.max((full_expected - potential.vdp[[axis, atom, 0]]).abs());
        }

        for component in 0..6 {
            let mut plus = quadrupoles.clone();
            let mut minus = quadrupoles.clone();
            plus[[component, atom]] += step;
            minus[[component, atom]] -= step;
            let expected = (active_energy(&charges, &dipoles, &plus)
                - active_energy(&charges, &dipoles, &minus))
                / (2.0 * step);
            let mapped = QPAT_FORTRAN_TO_INTERNAL[component];
            assert_close(potential.vqp[[mapped, atom, 0]], expected, 1.0e-8);
            let full_expected = (full_energy(&charges, &dipoles, &plus)
                - full_energy(&charges, &dipoles, &minus))
                / (2.0 * step);
            max_full_minus_fock_gap = max_full_minus_fock_gap
                .max((full_expected - potential.vqp[[mapped, atom, 0]]).abs());
        }
    }

    assert!(
        max_full_minus_fock_gap > 1.0e-6,
        "full Eq. 116 energy derivative unexpectedly matched the default Fock; \
         dipole-quadrupole/quadrupole-quadrupole should remain non-SCF by default"
    );
}

#[test]
fn gxtb_aes_table_constructor_spans_main_group_and_halogen_probe() {
    let structure = table_probe();
    let reference_distances = gxtb_aes_reference_distances_from_tables(&structure).unwrap();
    let scales = gxtb_aes_dipole_response_scales_from_tables(&structure).unwrap();

    assert_eq!(
        reference_distances.dim(),
        (structure.natoms, structure.natoms)
    );
    assert_eq!(scales.len(), structure.natoms);
    for iat in 0..structure.natoms {
        assert!(scales[iat].is_finite());
        for jat in 0..structure.natoms {
            assert_close(
                reference_distances[[iat, jat]],
                reference_distances[[jat, iat]],
                1.0e-15,
            );
            assert!(
                reference_distances[[iat, jat]].is_finite()
                    && reference_distances[[iat, jat]] > 0.0,
                "invalid AES R0_AB for pair ({iat},{jat})"
            );
        }
    }

    assert_close(scales[0], 3.513028286423458, 1.0e-13);
    assert_close(scales[3], 0.5886443782510006, 1.0e-13);
    assert!(scales.iter().any(|scale| (scale - 1.0).abs() > 1.0e-3));

    let model = GxtbAnisotropicElectrostatics::from_gxtb_tables(&structure).unwrap();
    let charges = vec![-0.06, 0.03, -0.04, -0.08, 0.05, 0.10];
    let dipoles = array![
        [0.02, -0.05, 0.03, -0.04, 0.06, -0.07],
        [-0.03, 0.04, -0.02, 0.05, -0.01, 0.08],
        [0.01, 0.02, -0.06, 0.03, -0.05, 0.04],
    ];
    let quadrupoles = array![
        [0.04, -0.02, 0.03, -0.01, 0.05, -0.06],
        [0.01, 0.02, -0.03, 0.04, -0.05, 0.06],
        [-0.03, 0.01, -0.02, 0.05, -0.04, 0.02],
        [0.02, -0.04, 0.05, -0.06, 0.03, -0.01],
        [-0.01, 0.03, -0.05, 0.02, -0.06, 0.04],
        [-0.01, 0.01, -0.01, -0.04, -0.01, 0.04],
    ];
    let terms = model
        .energy_terms(&structure, &charges, &dipoles, &quadrupoles)
        .unwrap();

    assert!(terms.total().is_finite());
    assert!(
        terms.charge_dipole.abs()
            + terms.dipole_dipole.abs()
            + terms.charge_quadrupole.abs()
            + terms.dipole_quadrupole.abs()
            + terms.quadrupole_quadrupole.abs()
            > 1.0e-8,
        "broad table probe produced a zero AES object"
    );
}
