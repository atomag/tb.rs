#![cfg(feature = "gxtb-audit")]

use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::{array, Array2, Array3};
use std::path::{Path, PathBuf};
use tb::basis::BasisSet;
use tb::scf::potential::ScfPotentialScratch;
use tb::xtb::gxtb;
use tb::xtb::gxtb::multipole::electrostatics::{
    gxtb_aes_dipole_response_scales_from_tables, gxtb_aes_reference_distances_from_tables,
};

use tb::xtb::gxtb_xtb_param_data::AES_DIPOLE_SCALE;
use tb::xtb::h0::apply_gxtb_dynamic_multipole_rank_matrix;

const QPAT_FORTRAN_TO_INTERNAL: [usize; 6] = [0, 1, 3, 2, 4, 5];

fn assert_close(actual: Real, expected: Real, tol: Real) {
    assert!(
        (actual - expected).abs() <= tol,
        "actual {actual:.16e} expected {expected:.16e} delta {:.3e} tol {:.3e}",
        (actual - expected).abs(),
        tol
    );
}

#[test]
fn released_owner_panel_aes_potential_matches_internal_cn_scaled_full_eq116_source() {
    let fixture_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb");
    for (name, xyz_name) in [
        ("water", "water.xyz"),
        ("methane", "methane.xyz"),
        ("so2", "so2.xyz"),
        ("sf6", "sf6.xyz"),
        ("nacl_236", "nacl_236.xyz"),
    ] {
        let fixture_path = fixture_root.join(name).join("aes_source.json");
        let fixture: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&fixture_path)
                .unwrap_or_else(|err| panic!("failed to read {}: {err}", fixture_path.display())),
        )
        .unwrap();
        assert_eq!(fixture["schema_version"].as_u64(), Some(2));
        assert_eq!(fixture["owner_fixture"].as_str(), Some(name));
        let atomic_numbers = fixture["atomic_numbers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as u8)
            .collect::<Vec<_>>();
        let xyz_path = fixture_path.parent().unwrap().join(xyz_name);
        let structure = structure_from_xyz_and_atomic_numbers(&xyz_path, &atomic_numbers);
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let cycle = &fixture["cycles"][0];
        assert_eq!(cycle["accepted_density"].as_bool(), Some(true));
        let nat = structure.natoms;
        let charges = json_real_vector(cycle, "qat")[..nat].to_vec();
        let dipoles = fortran_rank3_atom_matrix(&json_real_vector(cycle, "dpat"), 3, nat);
        let quadrupoles = fortran_rank3_atom_matrix(&json_real_vector(cycle, "qpat"), 6, nat);
        let model = gxtb::multipole::electrostatics::Electrostatics::from_gxtb_tables(&structure).unwrap();
        let mut setvsdq = ScfPotentialScratch::new(&structure, &basis, 1);
        model
            .accumulate_setvsdq_potential_into(
                &structure,
                &charges,
                &dipoles,
                &quadrupoles,
                &mut setvsdq,
                0,
            )
            .unwrap();
        let mut moment_derivative = ScfPotentialScratch::new(&structure, &basis, 1);
        model
            .accumulate_potential_into(
                &structure,
                &charges,
                &dipoles,
                &quadrupoles,
                &mut moment_derivative,
                0,
            )
            .unwrap();
        let raw_scales = atomic_numbers
            .iter()
            .map(|&z| AES_DIPOLE_SCALE[z as usize - 1])
            .collect::<Vec<_>>();
        let raw_model = model
            .clone()
            .with_dipole_response_scales(raw_scales)
            .unwrap();
        let mut raw_table_moment = ScfPotentialScratch::new(&structure, &basis, 1);
        raw_model
            .accumulate_potential_into(
                &structure,
                &charges,
                &dipoles,
                &quadrupoles,
                &mut raw_table_moment,
                0,
            )
            .unwrap();
        let unit_model = model
            .clone()
            .with_dipole_response_scales(vec![1.0; nat])
            .unwrap();
        let mut unit_moment = ScfPotentialScratch::new(&structure, &basis, 1);
        unit_model
            .accumulate_potential_into(
                &structure,
                &charges,
                &dipoles,
                &quadrupoles,
                &mut unit_moment,
                0,
            )
            .unwrap();

        let expected_vat = json_real_vector(cycle, "vat_delta")[..nat].to_vec();
        let expected_vdp = json_real_vector(cycle, "vdp_delta")[..3 * nat].to_vec();
        let expected_vqp_fortran = json_real_vector(cycle, "vqp_delta")[..6 * nat].to_vec();
        let mut expected_vqp = vec![0.0; expected_vqp_fortran.len()];
        for atom in 0..nat {
            for fortran_component in 0..6 {
                let internal_component = QPAT_FORTRAN_TO_INTERNAL[fortran_component];
                expected_vqp[6 * atom + internal_component] =
                    expected_vqp_fortran[6 * atom + fortran_component];
            }
        }
        let compare = |label: &str, potential: &ScfPotentialScratch| {
            let mut actual_vdp = Vec::with_capacity(3 * nat);
            let mut actual_vqp = Vec::with_capacity(6 * nat);
            for atom in 0..nat {
                for component in 0..3 {
                    actual_vdp.push(potential.vdp[[component, atom, 0]]);
                }
                for component in 0..6 {
                    actual_vqp.push(potential.vqp[[component, atom, 0]]);
                }
            }
            let mut worst = (0.0_f64, "", 0usize);
            for (channel, actual, expected) in [
                (
                    "vat",
                    potential.vat.column(0).iter().copied().collect::<Vec<_>>(),
                    expected_vat.clone(),
                ),
                ("vdp", actual_vdp, expected_vdp.clone()),
                ("vqp", actual_vqp, expected_vqp.clone()),
            ] {
                assert_eq!(actual.len(), expected.len(), "{name} {channel} extent");
                let mut channel_worst = 0.0_f64;
                for (index, (lhs, rhs)) in actual.iter().zip(&expected).enumerate() {
                    let error = (lhs - rhs).abs();
                    channel_worst = channel_worst.max(error);
                    if error > worst.0 {
                        worst = (error, channel, index);
                    }
                }
                eprintln!("{name}: AES {label} {channel} max_abs={channel_worst:.16e}");
            }
            worst
        };
        let setvsdq_error = compare("setvsdq", &setvsdq);
        let moment_error = compare("moment", &moment_derivative);
        let raw_moment_error = compare("raw-table-moment", &raw_table_moment);
        let unit_moment_error = compare("unit-moment", &unit_moment);
        eprintln!(
            "{name}: AES candidate errors moment={:.16e}@{}[{}] setvsdq={:.16e}@{}[{}]",
            moment_error.0,
            moment_error.1,
            moment_error.2,
            setvsdq_error.0,
            setvsdq_error.1,
            setvsdq_error.2,
        );
        eprintln!(
            "{name}: AES raw-table moment error={:.16e}@{}[{}]",
            raw_moment_error.0, raw_moment_error.1, raw_moment_error.2
        );
        eprintln!(
            "{name}: AES unit moment error={:.16e}@{}[{}]",
            unit_moment_error.0, unit_moment_error.1, unit_moment_error.2
        );
        assert!(
            moment_error.0 <= 1.0e-12,
            "{name}: moment-derivative source mismatch {:.16e} in {}[{}]",
            moment_error.0,
            moment_error.1,
            moment_error.2
        );
        assert!(
            setvsdq_error.0 > 1.0e-8,
            "{name}: AES candidate selection is not unique; setvsdq error={:.16e}",
            setvsdq_error.0,
        );
    }
}

#[test]
fn released_owner_panel_aes_dynamic_rank_calls_replay_exact_ao_deltas() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb");
    for (name, xyz_name) in [
        ("water", "water.xyz"),
        ("water_cation", "water.xyz"),
        ("methane", "methane.xyz"),
        ("so2", "so2.xyz"),
        ("sf6", "sf6.xyz"),
        ("nacl_236", "nacl_236.xyz"),
    ] {
        let fixture_path = root.join(name).join("dynamic_h1_ranks.json");
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&fixture_path).unwrap()).unwrap();
        assert_eq!(fixture["schema_version"].as_u64(), Some(2), "{name} schema");
        assert_eq!(fixture["owner_fixture"].as_str(), Some(name));
        let nat = fixture["nat"].as_u64().unwrap() as usize;
        let nao = fixture["nao"].as_u64().unwrap() as usize;
        let nspin = fixture["nspin"].as_u64().unwrap() as usize;
        let atomic_numbers = fixture["atomic_numbers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as u8)
            .collect::<Vec<_>>();
        assert_eq!(atomic_numbers.len(), nat, "{name} atom extent");
        let structure = structure_from_xyz_and_atomic_numbers(
            &fixture_path.parent().unwrap().join(xyz_name),
            &atomic_numbers,
        );
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        assert_eq!(basis.nao(), nao, "{name} AO extent");
        assert_eq!(
            fixture["ranks"].as_array().unwrap().len(),
            2,
            "{name} ranks"
        );

        for rank in fixture["ranks"].as_array().unwrap() {
            let components = rank["components"].as_u64().unwrap() as usize;
            assert!(matches!(components, 3 | 6), "{name} rank {components}");
            let call = &rank["calls"][0];
            assert_eq!(call["call_index"].as_u64(), Some(1), "{name} accepted call");
            let potential_values = json_real_vector(call, "potential");
            let integral_values = json_real_vector(call, "integral");
            let expected_values = json_real_vector(call, "h1_delta");
            assert_eq!(potential_values.len(), components * nat * nspin);
            assert_eq!(integral_values.len(), components * nao * nao);
            assert_eq!(expected_values.len(), nao * nao * nspin);
            let integrals = (0..components)
                .map(|component| {
                    Array2::from_shape_fn((nao, nao), |(row, col)| {
                        integral_values[component + components * (row + nao * col)]
                    })
                })
                .collect::<Vec<_>>();

            for ispin in 0..nspin {
                let potential_offset = ispin * components * nat;
                let expected_offset = ispin * nao * nao;
                let potential = Array2::from_shape_fn((nat, components), |(atom, component)| {
                    potential_values[potential_offset + component + components * atom]
                });
                let expected = Array2::from_shape_fn((nao, nao), |(row, col)| {
                    expected_values[expected_offset + row + nao * col]
                });
                let mut actual = Array2::zeros((nao, nao));
                apply_gxtb_dynamic_multipole_rank_matrix(
                    &mut actual,
                    &basis,
                    potential.view(),
                    &integrals,
                )
                .unwrap();
                let mut max_error = 0.0_f64;
                let mut max_index = 0;
                let mut delta_norm_sq = 0.0_f64;
                let mut expected_norm_sq = 0.0_f64;
                for (index, (lhs, rhs)) in actual.iter().zip(expected.iter()).enumerate() {
                    let delta = lhs - rhs;
                    if delta.abs() > max_error {
                        max_error = delta.abs();
                        max_index = index;
                    }
                    delta_norm_sq += delta * delta;
                    expected_norm_sq += rhs * rhs;
                }
                let relative_frobenius = if expected_norm_sq == 0.0 {
                    delta_norm_sq.sqrt()
                } else {
                    (delta_norm_sq / expected_norm_sq).sqrt()
                };
                eprintln!(
                    "{name} spin {ispin} rank {components}: max_abs={max_error:.16e}@{max_index} rel_frob={relative_frobenius:.16e}"
                );
                assert!(
                    relative_frobenius <= 1.0e-10,
                    "{name} spin {ispin} AES rank-{components} AO replay relative Frobenius {relative_frobenius:.16e}, max error {max_error:.16e} at {max_index}"
                );
            }
        }
    }
}

#[test]
fn released_owner_panel_aes_energy_and_fock_are_density_duals() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb");
    for (name, xyz_name, charge) in [
        ("water", "water.xyz", 0.0),
        ("methane", "methane.xyz", 0.0),
        ("water_cation", "water.xyz", 1.0),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0),
        ("so2", "so2.xyz", 0.0),
        ("sf6", "sf6.xyz", 0.0),
        ("nacl_236", "nacl_236.xyz", 0.0),
    ] {
        let case_root = root.join(name);
        let fixture: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(case_root.join("solve_fock.json")).unwrap(),
        )
        .unwrap();
        let atomic_numbers = fixture["atomic_numbers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as u8)
            .collect::<Vec<_>>();
        let nao = fixture["nao"].as_u64().unwrap() as usize;
        let nspin = fixture["nspin"].as_u64().unwrap() as usize;
        let mut structure =
            structure_from_xyz_and_atomic_numbers(&case_root.join(xyz_name), &atomic_numbers);
        structure.total_charge = charge;
        let model = gxtb::Model::from_gxtb_tables(&structure).unwrap();
        let source = model
            .qvszp_h0_source_generator_with_gxtb_defaults(&structure, charge)
            .unwrap();
        assert_eq!(source.acp_basis.nao(), nao, "{name} AO extent");
        let density_values = json_real_vector(&fixture["descriptors"][0], "density");
        assert_eq!(density_values.len(), nao * nao * nspin);
        let density = (0..nspin)
            .map(|ispin| {
                let offset = ispin * nao * nao;
                Array2::from_shape_fn((nao, nao), |(row, col)| {
                    density_values[offset + row + nao * col]
                })
            })
            .collect::<Vec<_>>();
        let component = model
            .fixed_density_aes_component_from_spin_densities_pre_scf_state(
                &structure,
                &source.acp_basis,
                &source.scf_integrals,
                &source.state,
                &density,
            )
            .unwrap();
        assert_eq!(component.fock.len(), nspin);

        let step = 1.0e-4;
        let mut worst = (0.0_f64, 0usize, 0usize, 0usize, 0.0_f64, 0.0_f64);
        for ispin in 0..nspin {
            for row in 0..nao {
                for col in row..nao {
                    let mut plus = density.clone();
                    let mut minus = density.clone();
                    plus[ispin][[row, col]] += step;
                    minus[ispin][[row, col]] -= step;
                    if row != col {
                        plus[ispin][[col, row]] += step;
                        minus[ispin][[col, row]] -= step;
                    }
                    let plus_energy = model
                        .fixed_density_aes_component_from_spin_densities_pre_scf_state(
                            &structure,
                            &source.acp_basis,
                            &source.scf_integrals,
                            &source.state,
                            &plus,
                        )
                        .unwrap()
                        .energy;
                    let minus_energy = model
                        .fixed_density_aes_component_from_spin_densities_pre_scf_state(
                            &structure,
                            &source.acp_basis,
                            &source.scf_integrals,
                            &source.state,
                            &minus,
                        )
                        .unwrap()
                        .energy;
                    let numerical = (plus_energy - minus_energy) / (2.0 * step);
                    let analytic =
                        component.fock[ispin][[row, col]] * if row == col { 1.0 } else { 2.0 };
                    let error = (numerical - analytic).abs();
                    if error > worst.0 {
                        worst = (error, ispin, row, col, numerical, analytic);
                    }
                }
            }
        }
        eprintln!(
            "{name}: AES density dual worst={:.16e} spin={} ({},{}) numerical={:.16e} analytic={:.16e}",
            worst.0, worst.1, worst.2, worst.3, worst.4, worst.5
        );
        assert!(
            worst.0 <= 1.0e-10,
            "{name}: AES dE/dP mismatch {:.16e} at spin {} ({},{}): numerical={:.16e}, analytic={:.16e}",
            worst.0,
            worst.1,
            worst.2,
            worst.3,
            worst.4,
            worst.5,
        );
    }
}

fn structure_from_xyz_and_atomic_numbers(path: &Path, atomic_numbers: &[u8]) -> Structure {
    const BOHR_PER_ANGSTROM: Real = 1.889_726_124_620_440_4;
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
    let mut lines = text.lines();
    let nat: usize = lines.next().unwrap().trim().parse().unwrap();
    lines.next();
    assert_eq!(nat, atomic_numbers.len());
    let positions = lines
        .take(nat)
        .map(|line| {
            let fields = line.split_whitespace().collect::<Vec<_>>();
            Point3::new(
                fields[1].parse::<Real>().unwrap() * BOHR_PER_ANGSTROM,
                fields[2].parse::<Real>().unwrap() * BOHR_PER_ANGSTROM,
                fields[3].parse::<Real>().unwrap() * BOHR_PER_ANGSTROM,
            )
        })
        .collect::<Vec<_>>();
    let elements = atomic_numbers
        .iter()
        .map(|&z| Element::from_atomic_number(z).unwrap())
        .collect();
    Structure::new(elements, positions).unwrap()
}

fn json_real_vector(value: &serde_json::Value, field: &str) -> Vec<Real> {
    value[field]
        .as_array()
        .unwrap_or_else(|| panic!("missing numeric {field}"))
        .iter()
        .map(|item| item.as_f64().unwrap())
        .collect()
}

fn fortran_rank3_atom_matrix(values: &[Real], components: usize, nat: usize) -> Array2<Real> {
    let mut matrix = Array2::zeros((components, nat));
    for atom in 0..nat {
        for component in 0..components {
            matrix[[component, atom]] = values[component + components * atom];
        }
    }
    matrix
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
    damping_params: gxtb::multipole::electrostatics::DampingParameters,
    charges: &[Real],
    dipoles: &Array2<Real>,
    quadrupoles: &Array2<Real>,
) -> gxtb::multipole::electrostatics::EnergyTerms {
    let mut terms = gxtb::multipole::electrostatics::EnergyTerms::default();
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
    let damping_params = gxtb::multipole::electrostatics::DampingParameters::gxtb_2025_defaults();
    let model = gxtb::multipole::electrostatics::Electrostatics::from_reference_distances(
        reference_distances.clone(),
        damping_params,
        gxtb::multipole::electrostatics::TermWeights::all_multipole_terms(),
    )
    .unwrap();
    let charges = charges();
    let dipoles = dipoles();
    let quadrupoles = quadrupoles();

    let actual = model
        .variational_energy_terms(&structure, &charges, &dipoles, &quadrupoles)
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
fn gxtb_aes_default_fock_is_full_eq116_derivative_with_binary_quadrupole_trace_gauge() {
    let structure = triatomic_probe();
    let reference_distances = manual_reference_distances();
    let charges = charges();
    let dipoles = dipoles();
    let quadrupoles = quadrupoles();
    let model = gxtb::multipole::electrostatics::Electrostatics::from_reference_distances(
        reference_distances,
        gxtb::multipole::electrostatics::DampingParameters::gxtb_2025_defaults(),
        gxtb::multipole::electrostatics::TermWeights::all_multipole_terms(),
    )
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
    model
        .accumulate_potential_into(
            &structure,
            &charges,
            &dipoles,
            &quadrupoles,
            &mut potential,
            0,
        )
        .unwrap();

    let full_energy = |q: &[Real], d: &Array2<Real>, qpat: &Array2<Real>| -> Real {
        model
            .energy(&structure, q, d, qpat)
            .expect("full AES energy")
    };
    let step = 1.0e-6;

    for atom in 0..structure.natoms {
        let mut q_plus = charges.clone();
        let mut q_minus = charges.clone();
        q_plus[atom] += step;
        q_minus[atom] -= step;
        let expected = (full_energy(&q_plus, &dipoles, &quadrupoles)
            - full_energy(&q_minus, &dipoles, &quadrupoles))
            / (2.0 * step);
        assert_close(potential.vat[[atom, 0]], expected, 5.0e-9);

        for axis in 0..3 {
            let mut plus = dipoles.clone();
            let mut minus = dipoles.clone();
            plus[[axis, atom]] += step;
            minus[[axis, atom]] -= step;
            let expected = (full_energy(&charges, &plus, &quadrupoles)
                - full_energy(&charges, &minus, &quadrupoles))
                / (2.0 * step);
            assert_close(potential.vdp[[axis, atom, 0]], expected, 1.0e-8);
        }

        let mut raw_q_derivative = [0.0; 6];
        for component in 0..6 {
            let mut plus = quadrupoles.clone();
            let mut minus = quadrupoles.clone();
            plus[[component, atom]] += step;
            minus[[component, atom]] -= step;
            raw_q_derivative[component] = (full_energy(&charges, &dipoles, &plus)
                - full_energy(&charges, &dipoles, &minus))
                / (2.0 * step);
        }
        for component in [1, 3, 4] {
            let mapped = QPAT_FORTRAN_TO_INTERNAL[component];
            assert_close(
                potential.vqp[[mapped, atom, 0]],
                raw_q_derivative[component],
                1.0e-8,
            );
        }
        let diagonal_gauge = [0, 2, 5].map(|component| {
            let mapped = QPAT_FORTRAN_TO_INTERNAL[component];
            potential.vqp[[mapped, atom, 0]] - raw_q_derivative[component]
        });
        assert_close(diagonal_gauge[0], diagonal_gauge[1], 1.0e-8);
        assert_close(diagonal_gauge[0], diagonal_gauge[2], 1.0e-8);
    }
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

    assert!(scales.iter().any(|scale| (scale - 1.0).abs() > 1.0e-3));

    let model =
        gxtb::multipole::electrostatics::Electrostatics::from_gxtb_tables(&structure).unwrap();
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
