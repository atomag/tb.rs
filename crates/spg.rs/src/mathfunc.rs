use crate::ffi::*;
use crate::src::types::{MatINT, VecDBL};
pub const ZERO_PREC: c_double = 1e-10f64;

fn dabs(a: c_double) -> c_double {
    if a < 0.0 {
        -a
    } else {
        a
    }
}

fn nint(a: c_double) -> c_int {
    if a < 0.0 {
        (a - 0.5) as c_int
    } else {
        (a + 0.5) as c_int
    }
}

fn dmod1(a: c_double) -> c_double {
    let b = a - f64::from(nint(a));
    if b < -ZERO_PREC {
        b + 1.0
    } else {
        b
    }
}

fn transpose_d3(matrix: [[c_double; 3]; 3]) -> [[c_double; 3]; 3] {
    [
        [matrix[0][0], matrix[1][0], matrix[2][0]],
        [matrix[0][1], matrix[1][1], matrix[2][1]],
        [matrix[0][2], matrix[1][2], matrix[2][2]],
    ]
}

fn report_memory(what: &'static [u8]) {
    let msg = std::str::from_utf8(what)
        .unwrap_or("spglib: memory allocation failed")
        .trim_end_matches('\0');
    eprintln!("{}", msg);
}

fn mat3_from_slice(s: &[[c_double; 3]]) -> [[c_double; 3]; 3] {
    [s[0], s[1], s[2]]
}

fn mat3i_from_slice(s: &[[c_int; 3]]) -> [[c_int; 3]; 3] {
    [s[0], s[1], s[2]]
}

fn copy_mat3_into(dst: &mut [[c_double; 3]], src: [[c_double; 3]; 3]) {
    dst[0] = src[0];
    dst[1] = src[1];
    dst[2] = src[2];
}

fn copy_mat3i_into(dst: &mut [[c_int; 3]], src: [[c_int; 3]; 3]) {
    dst[0] = src[0];
    dst[1] = src[1];
    dst[2] = src[2];
}

pub(crate) fn mat_get_determinant_d3(a: &[[c_double; 3]]) -> c_double {
    crate::linear::determinant_d3(mat3_from_slice(a))
}

pub(crate) fn mat_get_determinant_i3(a: &[[c_int; 3]]) -> c_int {
    crate::linear::determinant_i3(mat3i_from_slice(a))
}

pub(crate) fn mat_get_trace_i3(a: &[[c_int; 3]]) -> c_int {
    let m = mat3i_from_slice(a);
    m[0][0] + m[1][1] + m[2][2]
}

pub(crate) fn mat_copy_matrix_d3(a: &mut [[c_double; 3]], b: &[[c_double; 3]]) {
    copy_mat3_into(a, mat3_from_slice(b));
}

pub(crate) fn mat_copy_matrix_i3(a: &mut [[c_int; 3]], b: &[[c_int; 3]]) {
    copy_mat3i_into(a, mat3i_from_slice(b));
}

pub(crate) fn mat_copy_vector_d3(a: &mut [c_double; 3], b: &[c_double; 3]) {
    *a = *b;
}

pub(crate) fn mat_check_identity_matrix_i3(a: &[[c_int; 3]], b: &[[c_int; 3]]) -> c_int {
    if mat3i_from_slice(a) == mat3i_from_slice(b) {
        1
    } else {
        0
    }
}

pub(crate) fn mat_check_identity_matrix_d3(
    a: &[[c_double; 3]],
    b: &[[c_double; 3]],
    symprec: c_double,
) -> c_int {
    let a = mat3_from_slice(a);
    let b = mat3_from_slice(b);
    if a.iter().zip(b.iter()).all(|(ar, br)| {
        ar.iter()
            .zip(br.iter())
            .all(|(av, bv)| dabs(av - bv) <= symprec)
    }) {
        1
    } else {
        0
    }
}

pub(crate) fn mat_check_identity_matrix_id3(
    a: &[[c_int; 3]],
    b: &[[c_double; 3]],
    symprec: c_double,
) -> c_int {
    let a = mat3i_from_slice(a);
    let b = mat3_from_slice(b);
    if a.iter().zip(b.iter()).all(|(ar, br)| {
        ar.iter()
            .zip(br.iter())
            .all(|(av, bv)| dabs(f64::from(*av) - bv) <= symprec)
    }) {
        1
    } else {
        0
    }
}

pub(crate) fn mat_multiply_matrix_d3(
    m: &mut [[c_double; 3]],
    a: &[[c_double; 3]],
    b: &[[c_double; 3]],
) {
    copy_mat3_into(
        m,
        crate::linear::multiply_d3(mat3_from_slice(a), mat3_from_slice(b)),
    );
}

pub(crate) fn mat_multiply_matrix_i3(m: &mut [[c_int; 3]], a: &[[c_int; 3]], b: &[[c_int; 3]]) {
    copy_mat3i_into(
        m,
        crate::linear::multiply_i3(mat3i_from_slice(a), mat3i_from_slice(b)),
    );
}

pub(crate) fn mat_multiply_matrix_di3(
    m: &mut [[c_double; 3]],
    a: &[[c_double; 3]],
    b: &[[c_int; 3]],
) {
    copy_mat3_into(
        m,
        crate::linear::multiply_di3(mat3_from_slice(a), mat3i_from_slice(b)),
    );
}

pub(crate) fn mat_multiply_matrix_id3(
    m: &mut [[c_double; 3]],
    a: &[[c_int; 3]],
    b: &[[c_double; 3]],
) {
    copy_mat3_into(
        m,
        crate::linear::multiply_id3(mat3i_from_slice(a), mat3_from_slice(b)),
    );
}

pub(crate) fn mat_multiply_matrix_vector_i3(v: &mut [c_int; 3], a: &[[c_int; 3]], b: &[c_int; 3]) {
    *v = crate::linear::multiply_vector_i3(mat3i_from_slice(a), *b);
}

pub(crate) fn mat_multiply_matrix_vector_d3(
    v: &mut [c_double; 3],
    a: &[[c_double; 3]],
    b: &[c_double; 3],
) {
    *v = crate::linear::multiply_vector_d3(mat3_from_slice(a), *b);
}

pub(crate) fn mat_multiply_matrix_vector_id3(
    v: &mut [c_double; 3],
    a: &[[c_int; 3]],
    b: &[c_double; 3],
) {
    *v = crate::linear::multiply_vector_id3(mat3i_from_slice(a), *b);
}

pub(crate) fn mat_add_matrix_i3(m: &mut [[c_int; 3]], a: &[[c_int; 3]], b: &[[c_int; 3]]) {
    let a = mat3i_from_slice(a);
    let b = mat3i_from_slice(b);
    copy_mat3i_into(
        m,
        [
            [a[0][0] + b[0][0], a[0][1] + b[0][1], a[0][2] + b[0][2]],
            [a[1][0] + b[1][0], a[1][1] + b[1][1], a[1][2] + b[1][2]],
            [a[2][0] + b[2][0], a[2][1] + b[2][1], a[2][2] + b[2][2]],
        ],
    );
}

pub(crate) fn mat_cast_matrix_3i_to_3d(m: &mut [[c_double; 3]], a: &[[c_int; 3]]) {
    let a = mat3i_from_slice(a);
    copy_mat3_into(
        m,
        [
            [f64::from(a[0][0]), f64::from(a[0][1]), f64::from(a[0][2])],
            [f64::from(a[1][0]), f64::from(a[1][1]), f64::from(a[1][2])],
            [f64::from(a[2][0]), f64::from(a[2][1]), f64::from(a[2][2])],
        ],
    );
}

pub(crate) fn mat_cast_matrix_3d_to_3i(m: &mut [[c_int; 3]], a: &[[c_double; 3]]) {
    let a = mat3_from_slice(a);
    copy_mat3i_into(
        m,
        [
            [nint(a[0][0]), nint(a[0][1]), nint(a[0][2])],
            [nint(a[1][0]), nint(a[1][1]), nint(a[1][2])],
            [nint(a[2][0]), nint(a[2][1]), nint(a[2][2])],
        ],
    );
}

pub(crate) fn mat_inverse_matrix_d3(
    m: &mut [[c_double; 3]],
    a: &[[c_double; 3]],
    precision: c_double,
) -> c_int {
    let matrix = mat3_from_slice(a);
    if let Some(inverse) = crate::linear::inverse_d3(matrix, precision) {
        copy_mat3_into(m, inverse);
        1
    } else {
        0
    }
}

pub(crate) fn mat_get_similar_matrix_d3(
    m: &mut [[c_double; 3]],
    a: &[[c_double; 3]],
    b: &[[c_double; 3]],
    precision: c_double,
) -> c_int {
    let a = mat3_from_slice(a);
    let b = mat3_from_slice(b);
    let Some(inverse_b) = crate::linear::inverse_d3(b, precision) else {
        return 0;
    };
    let product = crate::linear::multiply_d3(inverse_b, crate::linear::multiply_d3(a, b));
    copy_mat3_into(m, product);
    1
}

pub(crate) fn mat_transpose_matrix_d3(a: &mut [[c_double; 3]], b: &[[c_double; 3]]) {
    copy_mat3_into(a, transpose_d3(mat3_from_slice(b)));
}

pub(crate) fn mat_get_metric(metric: &mut [[c_double; 3]], lattice: &[[c_double; 3]]) {
    let lattice = mat3_from_slice(lattice);
    let mut result = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            result[i][j] = (0..3).map(|k| lattice[k][i] * lattice[k][j]).sum();
        }
    }
    copy_mat3_into(metric, result);
}

pub(crate) fn mat_norm_squared_d3(a: &[c_double; 3]) -> c_double {
    a[0] * a[0] + a[1] * a[1] + a[2] * a[2]
}

pub(crate) fn mat_norm_squared_i3(a: &[c_int; 3]) -> c_int {
    a[0].wrapping_mul(a[0])
        .wrapping_add(a[1].wrapping_mul(a[1]))
        .wrapping_add(a[2].wrapping_mul(a[2]))
}

pub(crate) fn mat_cross_product_d3(v: &mut [c_double; 3], a: &[c_double; 3], b: &[c_double; 3]) {
    *v = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
}

pub(crate) fn mat_Dabs(a: c_double) -> c_double {
    dabs(a)
}

pub(crate) fn mat_Nint(a: c_double) -> c_int {
    nint(a)
}

pub(crate) fn mat_Dmod1(a: c_double) -> c_double {
    dmod1(a)
}

pub(crate) fn mat_alloc_MatINT(size: c_int) -> Option<Box<MatINT>> {
    let Ok(len) = usize::try_from(size) else {
        report_memory(b"matint->mat\0");
        return None;
    };
    Some(Box::new(MatINT {
        mat: vec![[[0; 3]; 3]; len],
    }))
}

pub(crate) fn mat_alloc_VecDBL(size: c_int) -> Option<Box<VecDBL>> {
    let Ok(len) = usize::try_from(size) else {
        report_memory(b"vecdbl->vec\0");
        return None;
    };
    Some(Box::new(VecDBL {
        size,
        vec: vec![[0.0; 3]; len],
    }))
}

pub(crate) fn mat_is_int_matrix(mat: &[[c_double; 3]], symprec: c_double) -> c_int {
    let mat = mat3_from_slice(mat);
    if mat.iter().all(|row| {
        row.iter()
            .all(|value| dabs(f64::from(nint(*value)) - value) <= symprec)
    }) {
        1
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocators_return_zeroed_rust_owned_storage() {
        let mat = mat_alloc_MatINT(2).expect("alloc MatINT");
        assert_eq!(mat.mat.len(), 2);
        assert_eq!(mat.mat[1][2][2], 0);

        let vec = mat_alloc_VecDBL(2).expect("alloc VecDBL");
        assert_eq!(vec.size, 2);
        assert_eq!(vec.vec.len(), 2);
        assert_eq!(vec.vec[1][2], 0.0);
    }

    #[test]
    fn zero_sized_allocators_are_valid_and_empty() {
        let mat = mat_alloc_MatINT(0).expect("alloc MatINT 0");
        assert!(mat.mat.is_empty());

        let vec = mat_alloc_VecDBL(0).expect("alloc VecDBL 0");
        assert_eq!(vec.size, 0);
        assert!(vec.vec.is_empty());
    }

    #[test]
    fn exported_matrix_helpers_handle_aliasing() {
        let mut matrix = [[1.0, 2.0, 3.0], [0.0, 1.0, 4.0], [5.0, 6.0, 0.0]];

        let matrix_copy = matrix;
        mat_transpose_matrix_d3(&mut matrix, &matrix_copy);

        assert_eq!(matrix, [[1.0, 0.0, 5.0], [2.0, 1.0, 6.0], [3.0, 4.0, 0.0]]);
    }

    #[test]
    fn integer_matrix_helpers_use_shared_safe_boundary() {
        let matrix = [[2, -1, 0], [1, 3, 4], [0, 5, 6]];
        assert_eq!(mat_get_determinant_i3(&matrix), 2);
        assert_eq!(mat_get_trace_i3(&matrix), 11);
        assert_eq!(mat_check_identity_matrix_i3(&matrix, &matrix), 1);

        let mut as_double = [[0.0; 3]; 3];
        mat_cast_matrix_3i_to_3d(&mut as_double, &matrix);
        assert_eq!(
            as_double,
            [[2.0, -1.0, 0.0], [1.0, 3.0, 4.0], [0.0, 5.0, 6.0]]
        );

        let rounded = [[1.49, -1.50, 2.50], [3.51, 0.49, -0.49], [8.0, -8.0, 0.0]];
        let mut as_int = [[0; 3]; 3];
        mat_cast_matrix_3d_to_3i(&mut as_int, &rounded);
        assert_eq!(as_int, [[1, -2, 3], [4, 0, 0], [8, -8, 0]]);
    }

    #[test]
    fn metric_uses_safe_matrix_reads_and_writes() {
        let lattice = [[1.0, 2.0, 0.0], [0.0, 3.0, 4.0], [5.0, 0.0, 6.0]];
        let mut metric = [[0.0; 3]; 3];

        mat_get_metric(&mut metric, &lattice);

        assert_eq!(
            metric,
            [[26.0, 2.0, 30.0], [2.0, 13.0, 12.0], [30.0, 12.0, 52.0]]
        );
    }
}
