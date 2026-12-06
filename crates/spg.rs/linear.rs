/// Fast 3x3 matrix helpers used by the C-ABI mathfunc layer.
///
/// These are intentionally tiny, unrolled, and marked `#[inline]` so that the
/// `extern "C"` wrappers in `mathfunc.rs` collapse to the equivalent of the
/// original C arithmetic without nalgebra overhead.

#[inline]
pub(crate) fn determinant_d3(matrix: [[f64; 3]; 3]) -> f64 {
    matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        + matrix[0][1] * (matrix[1][2] * matrix[2][0] - matrix[1][0] * matrix[2][2])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
}

#[inline]
pub(crate) fn determinant_i3(matrix: [[i32; 3]; 3]) -> i32 {
    let a00 = i64::from(matrix[0][0]);
    let a01 = i64::from(matrix[0][1]);
    let a02 = i64::from(matrix[0][2]);
    let a10 = i64::from(matrix[1][0]);
    let a11 = i64::from(matrix[1][1]);
    let a12 = i64::from(matrix[1][2]);
    let a20 = i64::from(matrix[2][0]);
    let a21 = i64::from(matrix[2][1]);
    let a22 = i64::from(matrix[2][2]);
    (a00 * (a11 * a22 - a12 * a21) + a01 * (a12 * a20 - a10 * a22) + a02 * (a10 * a21 - a11 * a20))
        as i32
}

#[inline]
pub(crate) fn multiply_d3(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0] + a[0][2] * b[2][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1] + a[0][2] * b[2][1],
            a[0][0] * b[0][2] + a[0][1] * b[1][2] + a[0][2] * b[2][2],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0] + a[1][2] * b[2][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1] + a[1][2] * b[2][1],
            a[1][0] * b[0][2] + a[1][1] * b[1][2] + a[1][2] * b[2][2],
        ],
        [
            a[2][0] * b[0][0] + a[2][1] * b[1][0] + a[2][2] * b[2][0],
            a[2][0] * b[0][1] + a[2][1] * b[1][1] + a[2][2] * b[2][1],
            a[2][0] * b[0][2] + a[2][1] * b[1][2] + a[2][2] * b[2][2],
        ],
    ]
}

#[inline]
pub(crate) fn multiply_i3(a: [[i32; 3]; 3], b: [[i32; 3]; 3]) -> [[i32; 3]; 3] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0] + a[0][2] * b[2][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1] + a[0][2] * b[2][1],
            a[0][0] * b[0][2] + a[0][1] * b[1][2] + a[0][2] * b[2][2],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0] + a[1][2] * b[2][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1] + a[1][2] * b[2][1],
            a[1][0] * b[0][2] + a[1][1] * b[1][2] + a[1][2] * b[2][2],
        ],
        [
            a[2][0] * b[0][0] + a[2][1] * b[1][0] + a[2][2] * b[2][0],
            a[2][0] * b[0][1] + a[2][1] * b[1][1] + a[2][2] * b[2][1],
            a[2][0] * b[0][2] + a[2][1] * b[1][2] + a[2][2] * b[2][2],
        ],
    ]
}

#[inline]
pub(crate) fn multiply_di3(a: [[f64; 3]; 3], b: [[i32; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [
            a[0][0] * f64::from(b[0][0])
                + a[0][1] * f64::from(b[1][0])
                + a[0][2] * f64::from(b[2][0]),
            a[0][0] * f64::from(b[0][1])
                + a[0][1] * f64::from(b[1][1])
                + a[0][2] * f64::from(b[2][1]),
            a[0][0] * f64::from(b[0][2])
                + a[0][1] * f64::from(b[1][2])
                + a[0][2] * f64::from(b[2][2]),
        ],
        [
            a[1][0] * f64::from(b[0][0])
                + a[1][1] * f64::from(b[1][0])
                + a[1][2] * f64::from(b[2][0]),
            a[1][0] * f64::from(b[0][1])
                + a[1][1] * f64::from(b[1][1])
                + a[1][2] * f64::from(b[2][1]),
            a[1][0] * f64::from(b[0][2])
                + a[1][1] * f64::from(b[1][2])
                + a[1][2] * f64::from(b[2][2]),
        ],
        [
            a[2][0] * f64::from(b[0][0])
                + a[2][1] * f64::from(b[1][0])
                + a[2][2] * f64::from(b[2][0]),
            a[2][0] * f64::from(b[0][1])
                + a[2][1] * f64::from(b[1][1])
                + a[2][2] * f64::from(b[2][1]),
            a[2][0] * f64::from(b[0][2])
                + a[2][1] * f64::from(b[1][2])
                + a[2][2] * f64::from(b[2][2]),
        ],
    ]
}

#[inline]
pub(crate) fn multiply_id3(a: [[i32; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [
            f64::from(a[0][0]) * b[0][0]
                + f64::from(a[0][1]) * b[1][0]
                + f64::from(a[0][2]) * b[2][0],
            f64::from(a[0][0]) * b[0][1]
                + f64::from(a[0][1]) * b[1][1]
                + f64::from(a[0][2]) * b[2][1],
            f64::from(a[0][0]) * b[0][2]
                + f64::from(a[0][1]) * b[1][2]
                + f64::from(a[0][2]) * b[2][2],
        ],
        [
            f64::from(a[1][0]) * b[0][0]
                + f64::from(a[1][1]) * b[1][0]
                + f64::from(a[1][2]) * b[2][0],
            f64::from(a[1][0]) * b[0][1]
                + f64::from(a[1][1]) * b[1][1]
                + f64::from(a[1][2]) * b[2][1],
            f64::from(a[1][0]) * b[0][2]
                + f64::from(a[1][1]) * b[1][2]
                + f64::from(a[1][2]) * b[2][2],
        ],
        [
            f64::from(a[2][0]) * b[0][0]
                + f64::from(a[2][1]) * b[1][0]
                + f64::from(a[2][2]) * b[2][0],
            f64::from(a[2][0]) * b[0][1]
                + f64::from(a[2][1]) * b[1][1]
                + f64::from(a[2][2]) * b[2][1],
            f64::from(a[2][0]) * b[0][2]
                + f64::from(a[2][1]) * b[1][2]
                + f64::from(a[2][2]) * b[2][2],
        ],
    ]
}

#[inline]
pub(crate) fn multiply_vector_i3(a: [[i32; 3]; 3], b: [i32; 3]) -> [i32; 3] {
    [
        a[0][0] * b[0] + a[0][1] * b[1] + a[0][2] * b[2],
        a[1][0] * b[0] + a[1][1] * b[1] + a[1][2] * b[2],
        a[2][0] * b[0] + a[2][1] * b[1] + a[2][2] * b[2],
    ]
}

#[inline]
pub(crate) fn multiply_vector_d3(a: [[f64; 3]; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] * b[0] + a[0][1] * b[1] + a[0][2] * b[2],
        a[1][0] * b[0] + a[1][1] * b[1] + a[1][2] * b[2],
        a[2][0] * b[0] + a[2][1] * b[1] + a[2][2] * b[2],
    ]
}

#[inline]
pub(crate) fn multiply_vector_id3(a: [[i32; 3]; 3], b: [f64; 3]) -> [f64; 3] {
    [
        f64::from(a[0][0]) * b[0] + f64::from(a[0][1]) * b[1] + f64::from(a[0][2]) * b[2],
        f64::from(a[1][0]) * b[0] + f64::from(a[1][1]) * b[1] + f64::from(a[1][2]) * b[2],
        f64::from(a[2][0]) * b[0] + f64::from(a[2][1]) * b[1] + f64::from(a[2][2]) * b[2],
    ]
}

#[inline]
pub(crate) fn inverse_d3(matrix: [[f64; 3]; 3], precision: f64) -> Option<[[f64; 3]; 3]> {
    let a00 = matrix[0][0];
    let a01 = matrix[0][1];
    let a02 = matrix[0][2];
    let a10 = matrix[1][0];
    let a11 = matrix[1][1];
    let a12 = matrix[1][2];
    let a20 = matrix[2][0];
    let a21 = matrix[2][1];
    let a22 = matrix[2][2];

    let det = a00 * (a11 * a22 - a12 * a21)
        + a01 * (a12 * a20 - a10 * a22)
        + a02 * (a10 * a21 - a11 * a20);

    if det.abs() < precision {
        return None;
    }

    let inv_det = 1.0 / det;
    Some([
        [
            (a11 * a22 - a12 * a21) * inv_det,
            (a02 * a21 - a01 * a22) * inv_det,
            (a01 * a12 - a02 * a11) * inv_det,
        ],
        [
            (a12 * a20 - a10 * a22) * inv_det,
            (a00 * a22 - a02 * a20) * inv_det,
            (a02 * a10 - a00 * a12) * inv_det,
        ],
        [
            (a10 * a21 - a11 * a20) * inv_det,
            (a01 * a20 - a00 * a21) * inv_det,
            (a00 * a11 - a01 * a10) * inv_det,
        ],
    ])
}

#[cfg(test)]
mod tests {
    fn assert_matrix_close(actual: [[f64; 3]; 3], expected: [[f64; 3]; 3]) {
        for row in 0..3 {
            for col in 0..3 {
                assert!(
                    (actual[row][col] - expected[row][col]).abs() < 1.0e-12,
                    "matrix mismatch at ({row}, {col}): {} != {}",
                    actual[row][col],
                    expected[row][col]
                );
            }
        }
    }

    #[test]
    fn inverse_d3_matches_spglib_row_major_layout() {
        let matrix = [[2.0, 1.0, 0.0], [-1.0, 1.0, 2.0], [0.0, 3.0, 1.0]];

        let inverse = super::inverse_d3(matrix, 1.0e-12).expect("invertible matrix");

        assert_matrix_close(
            inverse,
            [
                [5.0 / 9.0, 1.0 / 9.0, -2.0 / 9.0],
                [-1.0 / 9.0, -2.0 / 9.0, 4.0 / 9.0],
                [1.0 / 3.0, 2.0 / 3.0, -1.0 / 3.0],
            ],
        );
        assert_matrix_close(
            super::multiply_d3(matrix, inverse),
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        );
    }

    #[test]
    fn mixed_dense_operations_keep_row_major_results() {
        let a = [[1.0, 2.0, 3.0], [0.5, -1.0, 4.0], [2.0, 0.0, 1.0]];
        let b = [[2, 0, 1], [1, -1, 3], [0, 2, 1]];

        assert_eq!(super::determinant_i3(b), -12);
        assert_eq!(
            super::multiply_i3(b, [[1, 2, 0], [0, 1, 1], [2, 0, 1]]),
            [[4, 4, 1], [7, 1, 2], [2, 2, 3]]
        );
        assert_matrix_close(
            super::multiply_di3(a, b),
            [[4.0, 4.0, 10.0], [0.0, 9.0, 1.5], [4.0, 2.0, 3.0]],
        );
        assert_eq!(super::multiply_vector_i3(b, [4, -2, 3]), [11, 15, -1]);
        assert_eq!(
            super::multiply_vector_id3(b, [0.5, -1.0, 2.0]),
            [3.0, 7.5, 0.0]
        );
    }
}
