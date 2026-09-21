use super::*;

fn matrix(n: usize, split: bool) -> Array2<Real> {
    Array2::from_shape_fn((n, n), |(i, j)| {
        if i == j {
            1.0 + i as Real / n.max(1) as Real
        } else if split && i / 8 != j / 8 {
            0.0
        } else {
            (((i.min(j) * 37 + i.max(j) * 19 + 11) % 97) as Real - 48.0) * 2e-5
        }
    })
}

#[test]
fn shared_vectors_large_buffer_policy_pins_small_system_boundary() {
    for n in [66, 127, 128, 256] {
        let mut owner = Array2::zeros((n, n));
        let pointer = owner.as_ptr();
        let mut scratch = DsyevdScratch::new();
        scratch.with_large_vector_buffer(&mut owner, |scratch| {
            scratch.ensure_vector_storage(n, n);
            assert_eq!(scratch.z.as_ptr() == pointer, n >= 128);
        });
        assert_eq!(owner.as_ptr(), pointer);
        assert_eq!(scratch.z.is_empty(), n >= 128);
    }
}

#[test]
fn shared_vectors_preserve_compact_layout_and_full_backing() {
    let n = 65;
    let mut owner = Array2::from_elem((n, n), f64::NAN);
    let original_ptr = owner.as_ptr();
    let mut scratch = DsyevdScratch::new();
    for k in [1, 17, 32, 65, 0, 9] {
        scratch.with_vector_buffer(&mut owner, |scratch| {
            scratch.ensure_vector_storage(n, k);
            assert_eq!(scratch.z.dim(), (n, k));
            assert!(scratch.z.is_standard_layout());
            assert_eq!(scratch.z.as_ptr(), original_ptr);
            if k > 0 {
                assert_eq!(scratch.z.strides(), &[k as isize, 1]);
            }
        });
        assert_eq!(owner.dim(), (n, n));
        assert_eq!(owner.as_ptr(), original_ptr);
        assert!(scratch.z.is_empty());
    }
}

#[test]
fn shared_vectors_match_standalone_solvers_through_layout_changes() {
    for n in [0, 1, 5, 33, 65, 96] {
        for split in [false, true] {
            let original = matrix(n, split);
            let mut owner = Array2::from_elem((n, n), f64::NAN);
            let mut scratch = DsyevdScratch::new();
            for k in [n, n / 4, n / 2, n.saturating_sub(1), 0, n] {
                let mut expected = original.clone();
                let mut actual = original.clone();
                let mut ew = vec![0.0; n];
                let mut aw = vec![0.0; n];
                let mut reference_scratch = DsyevdScratch::new();
                dsyevd_with_scratch_vector_limit(
                    'V',
                    'U',
                    &mut expected,
                    &mut ew,
                    &mut reference_scratch,
                    Some(k),
                )
                .unwrap();
                let owner_ptr = owner.as_ptr();
                let input_ptr = actual.as_ptr();
                scratch
                    .with_vector_buffer(&mut owner, |scratch| {
                        dsyevd_with_scratch_vector_limit(
                            'V',
                            'U',
                            &mut actual,
                            &mut aw,
                            scratch,
                            Some(k),
                        )
                    })
                    .unwrap();
                assert_eq!(actual, expected, "n={n}, k={k}, split={split}");
                assert_eq!(aw, ew);
                assert!(owner.as_ptr() == owner_ptr || owner.as_ptr() == input_ptr);
                assert_eq!(owner.dim(), (n, n));
                assert!(owner.is_standard_layout());
                assert!(scratch.z.is_empty());
            }
        }
    }
}

#[test]
fn shared_vectors_restore_after_errors_and_selector_unwind() {
    let n = 33;
    let mut owner = Array2::zeros((n, n));
    let pointer = owner.as_ptr();
    let mut scratch = DsyevdScratch::new();
    let mut a = matrix(n, false);
    let error = scratch.with_vector_buffer(&mut owner, |scratch| {
        dsyevd_with_scratch('V', 'U', &mut a, &mut [], scratch)
    });
    assert!(error.is_err());
    assert_eq!(owner.dim(), (n, n));
    assert_eq!(owner.as_ptr(), pointer);
    assert!(scratch.z.is_empty());
    let mut w = vec![0.0; n];
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        scratch.with_vector_buffer(&mut owner, |scratch| {
            let mut selector =
                |_: &[Real], _: usize| -> usize { panic!("intentional selector unwind") };
            dsyevd_with_scratch_vector_limit_dynamic(
                'V',
                'U',
                &mut a,
                &mut w,
                scratch,
                Some(n / 4),
                Some(&mut selector),
            )
        })
    }));
    assert!(result.is_err());
    assert_eq!(owner.dim(), (n, n));
    assert_eq!(owner.as_ptr(), pointer);
    assert!(scratch.z.is_empty());
    a = matrix(n, false);
    scratch
        .with_vector_buffer(&mut owner, |scratch| {
            dsyevd_with_scratch('V', 'U', &mut a, &mut w, scratch)
        })
        .unwrap();
    assert!(a.iter().chain(w.iter()).all(|v| v.is_finite()));
}

#[test]
fn shared_vectors_reclaim_sliced_input_after_full_handoff() {
    let n = 33;
    let original = matrix(n, false);
    // DLATRD requires contiguous storage. Keep an offset and larger backing
    // Vec while selecting complete rows so the numerical input is supported.
    let mut input = Array2::zeros((n + 2, n)).slice_move(s![1..n + 1, ..]);
    input.assign(&original);
    let mut owner = Array2::zeros((n, n));
    let mut scratch = DsyevdScratch::new();
    let mut w = vec![0.0; n];
    scratch
        .with_vector_buffer(&mut owner, |scratch| {
            dsyevd_with_scratch('V', 'U', &mut input, &mut w, scratch)
        })
        .unwrap();
    let mut expected = original;
    let mut ew = vec![0.0; n];
    dsyevd('V', 'U', &mut expected, &mut ew).unwrap();
    assert_eq!(input, expected);
    assert_eq!(w, ew);
    assert_eq!(owner.dim(), (n, n));
    assert!(owner.is_standard_layout());
    assert!(scratch.z.is_empty());
}
