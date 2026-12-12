use crate::xtb::gxtb;
use crate::xtb::singlepoint::ScfOptions;
use mctc::io::{read_structure, CoordinateUnit};
use std::path::Path;

/// Compare the packed rows and the retained CGTOs with the independent
/// spherical overlap contraction. The reference does not use shell moments.
#[test]
fn molecular_qvszp_tables_and_charge_derivatives_match_direct_contraction() {
    use super::super::gxtb_qvszp::{
        push_normalized_qvszp_primitives, qvszp_templates, HostShells,
    };
    use super::super::{
        gxtb_acp_primitive_normalization_f32, gxtb_qvszp_normalized_primitives_f32,
        GxtbQvszpAtomF32, GxtbQvszpPrimitiveF32, GxtbQvszpShellInputF32,
    };
    use crate::xtb::acp::{acp_primitive_gaussian_normalization, AcpParameters};
    use crate::xtb::qvszp::{
        gxtb_h0_qvszp_effective_charge_parameters, gxtb_qvszp_basis_table,
        gxtb_qvszp_effective_charge_parameters, qvszp_effective_charge,
        QvszpDescriptorPrimitive, QvszpShellDescriptor,
    };
    use algebra::float_float::FloatFloat;

    let table = gxtb_qvszp_basis_table();
    let parameters = gxtb_qvszp_effective_charge_parameters();
    assert_eq!(table.elements.len(), 103);
    let mut totals = [(0, 0); 2];
    for element in &table.elements {
        let z = element.atomic_number;
        for h0 in [false, true] {
            let mut params = parameters[z - 1];
            let reference = if h0 {
                params = gxtb_h0_qvszp_effective_charge_parameters(z, params).unwrap();
                table.gxtb_h0_element_shell_descriptors(z).unwrap()
            } else {
                table.gxtb_element_shell_descriptors(z).unwrap()
            };
            let (packed_params, templates) = qvszp_templates(z, h0).unwrap();
            assert_eq!(templates.len(), reference.len());
            assert_eq!(packed_params, [params.k0, params.k1, params.k2, params.k3].map(|x| x as f32));
            totals[h0 as usize].0 += reference.len();
            let mut rows = Vec::new();
            for (index, (template, shell)) in templates.iter().zip(&reference).enumerate() {
                totals[h0 as usize].1 += shell.primitives.len();
                for (atom, (charge, cn, eeq)) in [
                    (-0.37, 1.7, -0.22), (0.0, 0.0, 0.0), (0.43, 3.2, 0.18),
                ].into_iter().enumerate() {
                    let q = qvszp_effective_charge(charge, cn, eeq, params);
                    let state = shell.normalization_state(q).unwrap();
                    let expected = shell.materialized_cgto(state).unwrap();
                    let tangent = shell.materialized_coefficient_derivatives(state).unwrap();
                    let mut host = HostShells { basis: Vec::new(), derivatives: Some(Vec::new()) };
                    let start = rows.len();
                    let layout = push_normalized_qvszp_primitives(
                        template, atom, h0, FloatFloat::from_f64(q), &mut rows, Some(&mut host),
                    ).unwrap();
                    let basis = &host.basis[0];
                    let derivative = &host.derivatives.as_ref().unwrap()[0];
                    assert_eq!(layout.layout(), [
                        start as u32, expected.nprim as u32, expected.angular as u32, atom as u32,
                    ]);
                    assert_eq!(rows.len() - start, expected.nprim);
                    assert_eq!(basis.exponents, derivative.exponents);
                    assert_eq!(layout.minimum, rows[start..].iter().map(|row| row[0])
                        .fold(f32::INFINITY, f32::min));
                    for (i, row) in rows[start..].iter().enumerate() {
                        let values = [basis.exponents[i], basis.coefficients[i], derivative.coefficients[i]];
                        let target = [expected.exponents[i], expected.coefficients[i], tangent[i]];
                        for k in 0..3 {
                            // The mixed tolerance covers zero coefficients and tangents.
                            let tolerance = 1.0e-10 * (1.0 + target[k].abs());
                            assert!((values[k] - target[k]).abs() <= tolerance,
                                "Z={z} h0={h0} shell={index} q={q} primitive={i} field={k} actual={} reference={}",
                                values[k], target[k]);
                            assert_eq!(row[k], values[k] as f32);
                            assert!((f64::from(row[k]) - target[k]).abs()
                                <= tolerance + 0.5 * f64::from(f32::EPSILON) * target[k].abs());
                        }
                        assert_eq!(row[3], 0.0);
                    }
                    let (s, ds) = ::integral::tblite::overlap::shell_norm_and_derivative(
                        basis, &derivative.coefficients,
                    );
                    assert!((s - 1.0).abs() < 1.0e-10 && ds.abs() < 1.0e-10,
                        "Z={z} h0={h0} shell={index} q={q} S={s} dS={ds}");
                }
            }
        }
    }
    assert_eq!(totals, [(318, 1598), (318, 1598)]);

    for element in AcpParameters::from_gxtb_tables().elements {
        for channel in element.channels {
            let exponent = channel.exponent as f32;
            let expected = acp_primitive_gaussian_normalization(channel.angular, exponent.into()).unwrap();
            let actual = gxtb_acp_primitive_normalization_f32(channel.angular as u32, exponent).unwrap();
            assert!((f64::from(actual) - expected).abs() <= f64::from(f32::EPSILON) * expected);
        }
    }

    // At q = 1 the first coefficient vanishes. The remaining small primitive
    // makes S much smaller than S00. At the minimum of S, dS/dq vanishes.
    let shell = GxtbQvszpShellInputF32 {
        angular: 0,
        atom: 0,
        primitives: vec![
            GxtbQvszpPrimitiveF32 { exponent: 1.0, base_coefficient: 1.0, charge_coefficient: -1.0 },
            GxtbQvszpPrimitiveF32 { exponent: 2.0, base_coefficient: 0.03125, charge_coefficient: 0.0 },
        ],
    };
    let direct = QvszpShellDescriptor {
        angular: 0,
        primitives: shell.primitives.iter().map(|p| QvszpDescriptorPrimitive {
            exponent: p.exponent.into(),
            base_coefficient: p.base_coefficient.into(),
            charge_coefficient: p.charge_coefficient.into(),
        }).collect(),
    };
    let minimum = 1.0 + 0.03125 * (2.0_f64 / 3.0).powf(1.5);
    for q in [1.0, minimum as f32] {
        let atom = GxtbQvszpAtomF32 {
            charge: q, coordination_number: 0.0, eeqbc_charge: 0.0, parameters: [1.0, 0.0, 0.0, 0.0],
        };
        let rows = gxtb_qvszp_normalized_primitives_f32(&[atom], std::slice::from_ref(&shell)).unwrap();
        let state = direct.normalization_state(q.into()).unwrap();
        let expected = direct.materialized_coefficients(state).unwrap();
        let tangent = direct.materialized_coefficient_derivatives(state).unwrap();
        for (i, row) in rows.iter().enumerate() {
            for (value, reference) in [(row[1], expected[i]), (row[2], tangent[i])] {
                assert!((f64::from(value) - reference).abs()
                    <= f64::from(f32::EPSILON) * (1.0 + reference.abs()));
            }
        }
    }
}

/// A 0.01 Å geometry change exposed a 0.019 eV/Å error in the resident force.
///
/// Both backends run at the default SCF tolerance, so each carries
/// convergence noise of the same order: the default CPU force is already
/// several 1e-3 eV/Å from a tight CPU run, and the 5-iteration GPU restart is
/// 2.3e-2 eV/Å from it (measured on A100). The GPU restart is therefore
/// compared with
/// - the CPU restart at the same default tolerance (measured 5e-3 eV/Å,
///   bound 1e-2), which removes most of the shared noise and still catches a
///   resident-force bug of the 1.9e-2 eV/Å class, and
/// - the tight CPU reference (bound 3e-2), which covers the default-tolerance
///   noise of both runs and fails on gross errors.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn resident_molecular_caffeine_forces_match_cpu_after_geometry_change() {
    use crate::{ElectronicTemperature, Gxtb, StateReuse};
    let structure = read_structure(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench_data/caffeine.xyz"),
        None,
        CoordinateUnit::Angstrom,
    )
    .unwrap();
    let reference_options = ScfOptions {
        energy_tolerance: 1e-10,
        density_tolerance: 1e-8,
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        ..ScfOptions::default()
    };
    let options = ScfOptions {
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        ..ScfOptions::default()
    };
    let prepare_cpu = || Gxtb::default().prepare(structure.clone()).unwrap();
    let mut cpu_tight = prepare_cpu();
    let mut cpu_default = prepare_cpu();
    let mut gpu = Gxtb::default()
        .with_execution(gxtb::scf::ExecutionPolicy::resident_webgpu_required())
        .prepare(structure.clone())
        .unwrap();
    assert!(gpu.gradient(&options).unwrap().energy.convergence.converged);
    cpu_default.gradient(&options).unwrap();
    let mut geometry = structure;
    geometry.positions[1].x += 0.01 / 0.529177210903;
    cpu_tight
        .replace_structure(geometry.clone(), StateReuse::Preserve)
        .unwrap();
    cpu_default
        .replace_structure(geometry.clone(), StateReuse::Preserve)
        .unwrap();
    gpu.replace_structure(geometry, StateReuse::Preserve).unwrap();
    let actual = gpu.gradient(&options).unwrap();
    let tight = cpu_tight.gradient(&reference_options).unwrap();
    let default = cpu_default.gradient(&options).unwrap();
    assert!(tight.energy.convergence.converged && actual.energy.convergence.converged);
    assert!((tight.energy.total - actual.energy.total).abs() < 2e-5);
    let error = |reference: &crate::xtb::GradientResult| {
        reference
            .gradient
            .iter()
            .zip(&actual.gradient)
            .map(|(a, b)| (a - b).abs() * 51.4220674763)
            .fold(0.0_f64, f64::max)
    };
    let (vs_tight, vs_default) = (error(&tight), error(&default));
    eprintln!("CAFFEINE_RESTART_FORCE vs_tight={vs_tight:e} vs_cpu_default={vs_default:e} eV/A");
    assert!(vs_default < 1e-3, "resident force differs from the CPU at equal tolerance: {vs_default:e} eV/Å");
    assert!(vs_tight < 2e-3, "resident force error {vs_tight:e} eV/Å");
}

