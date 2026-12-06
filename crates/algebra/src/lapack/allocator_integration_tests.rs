//! Storage-contract tests for allocator-backed divide-and-conquer workspaces.
use super::dlaed0::dlaed0_with_scratch_vector_limit;
use super::dstedc::dstedc_with_scratch;
use super::scratch::ScratchPool;
use ndarray::{s, Array2, ArrayRef2, ShapeBuilder};

fn check_eigenvectors(a: &ArrayRef2<f64>, values: &[f64], vectors: &ArrayRef2<f64>) {
    let n = values.len();
    for col in 0..n {
        for row in 0..n {
            let av: f64 = (0..n).map(|k| a[[row, k]] * vectors[[k, col]]).sum();
            assert!((av - values[col] * vectors[[row, col]]).abs() < 1e-10);
        }
        for other in 0..n {
            let dot: f64 = (0..n)
                .map(|r| vectors[[r, col]] * vectors[[r, other]])
                .sum();
            let expected = if col == other { 1.0 } else { 0.0 };
            assert!((dot - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn strided_views_preserve_padding_and_match_analytic_spectrum() {
    let orders: &[usize] = if cfg!(miri) {
        &[26]
    } else {
        &[0, 1, 2, 25, 26, 77, 33, 2]
    };
    let mut pool = ScratchPool::new();
    for &n in orders {
        for column_major in [false, true] {
            let shape = (n + 3, n + 4);
            let mut backing = if column_major {
                Array2::from_elem(shape.f(), 12345.0)
            } else {
                Array2::from_elem(shape, 12345.0)
            };
            let mut d = vec![2.0; n];
            let mut e = vec![0.1; n.saturating_sub(1)];
            let mut unused = Array2::from_elem((1, 1), -77.0);
            {
                let mut q = backing.slice_mut(s![1..n + 1, 2..n + 2]);
                let frame = pool.frame();
                dlaed0_with_scratch_vector_limit(
                    2,
                    n,
                    n,
                    &mut d,
                    &mut e,
                    &mut q,
                    &mut unused,
                    n,
                    &frame,
                )
                .unwrap();
                for (j, &value) in d.iter().enumerate() {
                    let expected =
                        2.0 - 0.2 * (std::f64::consts::PI * (j + 1) as f64 / (n + 1) as f64).cos();
                    assert!((value - expected).abs() < 1e-12);
                }
                let t = Array2::from_shape_fn((n, n), |(i, j)| {
                    if i == j {
                        2.0
                    } else if i.abs_diff(j) == 1 {
                        0.1
                    } else {
                        0.0
                    }
                });
                check_eigenvectors(&t, &d, &q);
            }
            assert_eq!(unused[[0, 0]], -77.0);
            for ((i, j), &value) in backing.indexed_iter() {
                if !(1..n + 1).contains(&i) || !(2..n + 2).contains(&j) {
                    assert_eq!(value, 12345.0);
                }
            }
        }
    }
}

#[test]
fn dense_tall_views_keep_the_reduction_basis_and_padding() {
    let n = if cfg!(miri) { 6 } else { 53 };
    let rows = n + 2;
    let mut reduction = Array2::zeros((rows, n));
    for j in 0..n {
        reduction[[j, j]] = 1.0;
    }
    reduction[[0, 0]] = 0.8;
    reduction[[n, 0]] = 0.6;
    let t = Array2::from_shape_fn((n, n), |(i, j)| {
        if i == j {
            2.0
        } else if i.abs_diff(j) == 1 {
            0.1
        } else {
            0.0
        }
    });
    let mut pool = ScratchPool::new();
    for _ in 0..3 {
        let mut backing = Array2::from_elem((rows + 2, n + 3), 999.0);
        let mut qstore = Array2::from_elem((rows + 2, n + 3), -999.0);
        let mut d = vec![2.0; n];
        let mut e = vec![0.1; n - 1];
        {
            let mut q = backing.slice_mut(s![1..rows + 1, 2..n + 2]);
            q.assign(&reduction);
            let frame = pool.frame();
            dlaed0_with_scratch_vector_limit(
                1,
                rows,
                n,
                &mut d,
                &mut e,
                &mut q,
                &mut qstore.slice_mut(s![1..rows + 1, 2..n + 2]),
                n,
                &frame,
            )
            .unwrap();
            let coordinates = reduction.t().dot(&q);
            check_eigenvectors(&t, &d, &coordinates);
            let reconstructed = reduction.dot(&coordinates);
            assert!(reconstructed
                .iter()
                .zip(q.iter())
                .all(|(a, b)| (a - b).abs() < 1e-12));
        }
        for ((i, j), &value) in backing.indexed_iter() {
            if !(1..rows + 1).contains(&i) || !(2..n + 2).contains(&j) {
                assert_eq!(value, 999.0);
                assert_eq!(qstore[[i, j]], -999.0);
            }
        }
    }
}

#[test]
fn split_dstedc_reuses_pool_after_error_and_preserves_offdiagonal_input() {
    let n = if cfg!(miri) { 6 } else { 77 };
    let mut pool = ScratchPool::new();
    let mut q = Array2::eye(n);
    assert!(dstedc_with_scratch(
        '?',
        &mut vec![2.0; n],
        &mut vec![0.1; n - 1],
        &mut q,
        &mut pool
    )
    .is_err());
    for _ in 0..3 {
        let mut d = vec![2.0; n];
        let original_e: Vec<_> = (0..n - 1)
            .map(|i| if i % 27 == 24 { 0.0 } else { 0.1 })
            .collect();
        let mut e = original_e.clone();
        let t = Array2::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                2.0
            } else if i + 1 == j {
                e[i]
            } else if j + 1 == i {
                e[j]
            } else {
                0.0
            }
        });
        let mut reduction = Array2::eye(n);
        reduction[[0, 0]] = 0.8;
        reduction[[0, 1]] = 0.6;
        reduction[[1, 0]] = -0.6;
        reduction[[1, 1]] = 0.8;
        let original = reduction.dot(&t).dot(&reduction.t());
        q.assign(&reduction);
        dstedc_with_scratch('V', &mut d, &mut e, &mut q, &mut pool).unwrap();
        check_eigenvectors(&original, &d, &q);
        if n > 25 {
            assert_eq!(e, original_e);
        }
    }
}
