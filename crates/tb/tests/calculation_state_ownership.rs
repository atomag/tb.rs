use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::{Array1, Array2};
use tb::xtb::{Gfn2, Gxtb, ScfOptions, StateReuse, XtbCalculation, XtbModel};

fn h2(distance: f64) -> Structure {
    Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(distance, 0.0, 0.0)],
    )
    .unwrap()
}

fn water() -> Structure {
    Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 1.432336, 1.107152),
            Point3::new(0.0, -1.432336, 1.107152),
        ],
    )
    .unwrap()
}

fn calculations() -> [XtbCalculation; 2] {
    [
        XtbModel::Gfn2(Gfn2::default()).prepare(h2(1.4)).unwrap(),
        XtbModel::Gxtb(Gxtb::default()).prepare(h2(1.4)).unwrap(),
    ]
}

#[test]
fn range_i_converged_state_materializes_all_canonical_orbitals() {
    let mut calculation = Gxtb::default().prepare(water()).unwrap();
    let result = calculation.energy(&ScfOptions::default()).unwrap();
    assert!(result.convergence.converged);
    let state = calculation.state().unwrap().unwrap();
    let coefficients = &state.coeff[0];
    let overlap = calculation.overlap().unwrap();
    assert_eq!(coefficients.dim(), (overlap.nrows(), overlap.ncols()));
    for orbital in 0..coefficients.ncols() {
        let column = coefficients.column(orbital);
        assert!(column.iter().all(|value| value.is_finite()));
        let metric_norm = column.dot(&overlap.dot(&column));
        assert!(
            (metric_norm - 1.0).abs() < 1.0e-9,
            "orbital {orbital} is not S-normalized: {metric_norm:.16e}"
        );
    }
    let occupation = state.logical_occupation(0).unwrap();
    let mut density_error = 0.0_f64;
    for row in 0..coefficients.nrows() {
        for column in 0..coefficients.nrows() {
            let reconstructed = (0..coefficients.ncols())
                .map(|orbital| {
                    coefficients[[row, orbital]]
                        * occupation[orbital]
                        * coefficients[[column, orbital]]
                })
                .sum::<f64>();
            density_error = density_error.max((reconstructed - state.density[0][[row, column]]).abs());
        }
    }
    assert!(
        density_error < 2.0e-5,
        "terminal canonical orbitals disagree with the accepted density by {density_error:.16e}"
    );
}

#[test]
fn geometry_replacement_has_explicit_state_semantics() {
    for mut calculation in calculations() {
        let result = calculation.energy(&ScfOptions::default()).unwrap();
        assert!(result.convergence.converged);
        let state = calculation.state().unwrap().unwrap();
        let density = state.density[0].as_ptr();
        let coefficients = state.coeff[0].as_ptr();
        let quadrupoles = state.qpat[0].as_ptr();
        let density_value = state.density[0][[0, 0]];

        // A rejected geometry keeps the accepted structure and state.
        let mut charged = h2(1.5);
        charged.total_charge = 1.0;
        assert!(calculation
            .replace_structure(charged, StateReuse::Preserve)
            .is_err());
        assert_eq!(calculation.structure(), &h2(1.4));
        assert_eq!(calculation.state().unwrap().unwrap().density[0].as_ptr(), density);

        // Preserve keeps the electronic matrix allocations.
        calculation
            .replace_structure(h2(1.45), StateReuse::Preserve)
            .unwrap();
        let state = calculation.state().unwrap().unwrap();
        assert_eq!(
            state.density[0].as_ptr(),
            density,
            "{} copied density",
            calculation.method_name()
        );
        assert_eq!(
            state.coeff[0].as_ptr(),
            coefficients,
            "{} copied coefficients",
            calculation.method_name()
        );
        assert_eq!(state.qpat[0].as_ptr(), quadrupoles);
        assert_eq!(state.density[0][[0, 0]], density_value);
        assert!(
            calculation
                .energy(&ScfOptions::default())
                .unwrap()
                .convergence
                .converged
        );

        // Reset drops the state.
        calculation
            .replace_structure(h2(1.5), StateReuse::Reset)
            .unwrap();
        assert!(calculation.state().unwrap().is_none());
        assert_eq!(calculation.structure(), &h2(1.5));
        assert!(
            calculation
                .energy(&ScfOptions::default())
                .unwrap()
                .convergence
                .converged
        );
    }
}

#[test]
fn malformed_restart_state_is_rejected_without_replacing_the_accepted_state() {
    use ndarray::s;
    for mut calculation in calculations() {
        calculation.energy(&ScfOptions::default()).unwrap();
        let density = calculation.state().unwrap().unwrap().density[0].as_ptr();
        let nao = calculation.basis().nao();
        let n = calculation.state().unwrap().unwrap().density[0].nrows();
        let edits: [Box<dyn Fn(&mut tb::electronic::ElectronicState)>; 3] = [
            Box::new(move |state| state.focc[1] = Array1::zeros(nao + 1)),
            Box::new(|state| state.density.push(Array2::zeros((1, 1)))),
            // Strided (non-contiguous) channels require explicit conversion.
            Box::new(move |state| {
                state.density[0] = Array2::zeros((2 * n, n)).slice_move(s![..;2, ..]);
                assert!(state.density[0].as_slice_memory_order().is_none());
            }),
        ];
        for edit in edits {
            let mut malformed = calculation.state().unwrap().unwrap().clone();
            edit(&mut malformed);
            assert!(calculation.replace_state(malformed).is_err());
            assert_eq!(calculation.state().unwrap().unwrap().density[0].as_ptr(), density);
        }

        // In-place shape edits are caught before the next SCF.
        calculation.state_mut().unwrap().unwrap().focc[1] = Array1::zeros(1);
        let error = calculation.energy(&ScfOptions::default()).unwrap_err();
        assert!(matches!(error, tb::Error::InvalidInput(_)));
        assert_eq!(calculation.state().unwrap().unwrap().density[0].as_ptr(), density);
        calculation.reset_state();
        assert!(
            calculation
                .energy(&ScfOptions::default())
                .unwrap()
                .convergence
                .converged
        );
    }
}

#[test]
fn restart_storage_and_prepared_overlap_move_without_copying() {
    use ndarray::ShapeBuilder;
    // The g-xTB session owns one prepared overlap that is borrowed, never copied.
    let overlap_ptr = |calculation: &XtbCalculation| match calculation {
        XtbCalculation::Gxtb(gxtb) => Some(gxtb.overlap().expect("prepared overlap").as_ptr()),
        _ => None,
    };
    for mut calculation in calculations() {
        calculation.energy(&ScfOptions::default()).unwrap();
        let overlap = overlap_ptr(&calculation);
        let state = calculation.take_state().unwrap();
        let density = state.density[0].as_ptr();
        let coefficients = state.coeff[0].as_ptr();
        assert!(calculation.state().unwrap().is_none());
        assert_eq!(overlap_ptr(&calculation), overlap);
        calculation.replace_state(state).unwrap();
        let state = calculation.state().unwrap().unwrap();
        assert_eq!(state.density[0].as_ptr(), density);
        assert_eq!(state.coeff[0].as_ptr(), coefficients);
        assert_eq!(overlap_ptr(&calculation), overlap);

        let mut state = calculation.take_state().unwrap();
        let expected = state.density[0].clone();
        let mut column_major = Array2::zeros(expected.dim().f());
        column_major.assign(&expected);
        let pointer = column_major.as_ptr();
        state.density[0] = column_major;
        calculation.replace_state(state).unwrap();
        assert_eq!(calculation.state().unwrap().unwrap().density[0].as_ptr(), pointer);
        assert_eq!(calculation.state().unwrap().unwrap().density[0], expected);
        assert!(
            calculation
                .energy(&ScfOptions::default())
                .unwrap()
                .convergence
                .converged
        );
        assert_eq!(overlap_ptr(&calculation), overlap);
    }
}

#[test]
fn operation_owns_the_iteration_budget() {
    for mut calculation in calculations() {
        let options = ScfOptions {
            max_iter: 1,
            ..ScfOptions::default()
        };
        let result = calculation.energy(&options).unwrap();
        assert_eq!(result.convergence.iterations, 1);
        calculation.reset_state();
        assert!(
            calculation
                .energy(&ScfOptions::default())
                .unwrap()
                .convergence
                .converged
        );
    }
}

#[test]
fn temperature_has_explicit_units_and_validation() {
    use tb::xtb::singlepoint::ElectronicTemperature;
    for calculation in calculations() {
        assert_eq!(
            calculation
                .temperature(ElectronicTemperature::Explicit(0.002))
                .unwrap(),
            0.002
        );
        assert!(calculation
            .temperature(ElectronicTemperature::Explicit(f64::NAN))
            .is_err());
        assert!(calculation
            .temperature(ElectronicTemperature::Explicit(-1.0))
            .is_err());
    }
}
