use crate::src::delaunay::del_layer_delaunay_reduce_2D;
use crate::src::hall_symbol::hal_match_hall_symbol_db;
use crate::src::mathfunc::{
    mat_cast_matrix_3d_to_3i, mat_cast_matrix_3i_to_3d, mat_check_identity_matrix_d3,
    mat_check_identity_matrix_id3, mat_copy_matrix_d3, mat_copy_matrix_i3, mat_copy_vector_d3,
    mat_get_determinant_d3, mat_get_determinant_i3, mat_get_metric, mat_get_similar_matrix_d3,
    mat_inverse_matrix_d3, mat_is_int_matrix, mat_multiply_matrix_d3, mat_multiply_matrix_di3,
    mat_multiply_matrix_id3, mat_multiply_matrix_vector_d3, mat_norm_squared_d3,
};
use crate::src::niggli::niggli_reduce;
use crate::src::pointgroup::{ptg_get_pointsymmetry, ptg_get_transformation_matrix};
use crate::src::spg_database::spgdb_get_spacegroup_type;
use crate::src::symmetry::{sym_get_operation, sym_reduce_operation};
use crate::src::types::{
    Centering, Holohedry, Laue, PointSymmetry, Pointgroup, Primitive, Spacegroup, SpacegroupType,
    Symmetry, A_FACE, BODY, B_FACE, CENTERING_ERROR, C_FACE, FACE, LAUE1, LAUE2M, PRIMITIVE,
    R_CENTER, TETRA, TRICLI,
};

#[inline]
fn mat_Dabs(x: ::core::ffi::c_double) -> ::core::ffi::c_double {
    x.abs()
}

#[inline]
fn abs(x: ::core::ffi::c_int) -> ::core::ffi::c_int {
    x.abs()
}

pub const REDUCE_RATE: ::core::ffi::c_double = 0.95f64;
pub const NUM_ATTEMPT: ::core::ffi::c_int = 100 as ::core::ffi::c_int;
pub const INT_PREC: ::core::ffi::c_double = 0.1f64;
pub const ZERO_PREC: ::core::ffi::c_double = 1e-10f64;

fn empty_spacegroup() -> Spacegroup {
    Spacegroup {
        number: 0,
        hall_number: 0,
        pointgroup_number: 0,
        schoenflies: [0; 7],
        hall_symbol: [0; 17],
        international: [0; 32],
        international_long: [0; 20],
        international_short: [0; 11],
        choice: [0; 6],
        bravais_lattice: [[0.; 3]; 3],
        origin_shift: [0.; 3],
    }
}

pub(crate) fn spa_alloc_spacegroup() -> Option<Box<Spacegroup>> {
    Some(Box::new(empty_spacegroup()))
}

static change_of_basis_monocli: [[[::core::ffi::c_double; 3]; 3]; 48] = [
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
];
static index_monocli_rectang: [::core::ffi::c_int; 8] = [
    0 as ::core::ffi::c_int,
    5 as ::core::ffi::c_int,
    7 as ::core::ffi::c_int,
    8 as ::core::ffi::c_int,
    18 as ::core::ffi::c_int,
    23 as ::core::ffi::c_int,
    25 as ::core::ffi::c_int,
    26 as ::core::ffi::c_int,
];
static change_of_centering_monocli: [Centering; 36] = [
    C_FACE, /* first turn */
    A_FACE, B_FACE, B_FACE, A_FACE, C_FACE, A_FACE, C_FACE, C_FACE, A_FACE, B_FACE, B_FACE, BODY,
    BODY, BODY, BODY, BODY, BODY, C_FACE, /* second turn */
    A_FACE, B_FACE, B_FACE, A_FACE, C_FACE, A_FACE, C_FACE, C_FACE, A_FACE, B_FACE, B_FACE, BODY,
    BODY, BODY, BODY, BODY, BODY,
];
static change_of_unique_axis_monocli: [::core::ffi::c_int; 48] = [
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    0 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    0 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    0 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    0 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    0 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    0 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    0 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    0 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    0 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    0 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    0 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    0 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
];
static change_of_basis_ortho: [[[::core::ffi::c_double; 3]; 3]; 6] = [
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
];
static change_of_centering_ortho: [Centering; 6] = [C_FACE, B_FACE, A_FACE, C_FACE, B_FACE, A_FACE];
static change_of_unique_axis_ortho: [::core::ffi::c_int; 6] = [
    2 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    0 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    0 as ::core::ffi::c_int,
];
static num_axis_choices_ortho: [::core::ffi::c_int; 59] = [
    6 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    6 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    6 as ::core::ffi::c_int,
    6 as ::core::ffi::c_int,
    6 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    6 as ::core::ffi::c_int,
    6 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    3 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    6 as ::core::ffi::c_int,
    6 as ::core::ffi::c_int,
    6 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    6 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
];
static layer_num_axis_choices_ortho: [::core::ffi::c_int; 30] = [
    2 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    1 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
];
static change_of_basis_rhombo: [[[::core::ffi::c_double; 3]; 3]; 6] = [
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
];
static change_of_basis_rhombo_hex: [[[::core::ffi::c_double; 3]; 3]; 6] = [
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
];
static change_of_basis_C4: [[[::core::ffi::c_double; 3]; 3]; 8] = [
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
];
static change_of_basis_C6: [[[::core::ffi::c_double; 3]; 3]; 12] = [
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
    [
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            1 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
        [
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
            -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        ],
    ],
];
static spacegroup_to_hall_number: [::core::ffi::c_int; 230] = [
    1 as ::core::ffi::c_int,
    2 as ::core::ffi::c_int,
    3 as ::core::ffi::c_int,
    6 as ::core::ffi::c_int,
    9 as ::core::ffi::c_int,
    18 as ::core::ffi::c_int,
    21 as ::core::ffi::c_int,
    30 as ::core::ffi::c_int,
    39 as ::core::ffi::c_int,
    57 as ::core::ffi::c_int,
    60 as ::core::ffi::c_int,
    63 as ::core::ffi::c_int,
    72 as ::core::ffi::c_int,
    81 as ::core::ffi::c_int,
    90 as ::core::ffi::c_int,
    108 as ::core::ffi::c_int,
    109 as ::core::ffi::c_int,
    112 as ::core::ffi::c_int,
    115 as ::core::ffi::c_int,
    116 as ::core::ffi::c_int,
    119 as ::core::ffi::c_int,
    122 as ::core::ffi::c_int,
    123 as ::core::ffi::c_int,
    124 as ::core::ffi::c_int,
    125 as ::core::ffi::c_int,
    128 as ::core::ffi::c_int,
    134 as ::core::ffi::c_int,
    137 as ::core::ffi::c_int,
    143 as ::core::ffi::c_int,
    149 as ::core::ffi::c_int,
    155 as ::core::ffi::c_int,
    161 as ::core::ffi::c_int,
    164 as ::core::ffi::c_int,
    170 as ::core::ffi::c_int,
    173 as ::core::ffi::c_int,
    176 as ::core::ffi::c_int,
    182 as ::core::ffi::c_int,
    185 as ::core::ffi::c_int,
    191 as ::core::ffi::c_int,
    197 as ::core::ffi::c_int,
    203 as ::core::ffi::c_int,
    209 as ::core::ffi::c_int,
    212 as ::core::ffi::c_int,
    215 as ::core::ffi::c_int,
    218 as ::core::ffi::c_int,
    221 as ::core::ffi::c_int,
    227 as ::core::ffi::c_int,
    228 as ::core::ffi::c_int,
    230 as ::core::ffi::c_int,
    233 as ::core::ffi::c_int,
    239 as ::core::ffi::c_int,
    245 as ::core::ffi::c_int,
    251 as ::core::ffi::c_int,
    257 as ::core::ffi::c_int,
    263 as ::core::ffi::c_int,
    266 as ::core::ffi::c_int,
    269 as ::core::ffi::c_int,
    275 as ::core::ffi::c_int,
    278 as ::core::ffi::c_int,
    284 as ::core::ffi::c_int,
    290 as ::core::ffi::c_int,
    292 as ::core::ffi::c_int,
    298 as ::core::ffi::c_int,
    304 as ::core::ffi::c_int,
    310 as ::core::ffi::c_int,
    313 as ::core::ffi::c_int,
    316 as ::core::ffi::c_int,
    322 as ::core::ffi::c_int,
    334 as ::core::ffi::c_int,
    335 as ::core::ffi::c_int,
    337 as ::core::ffi::c_int,
    338 as ::core::ffi::c_int,
    341 as ::core::ffi::c_int,
    343 as ::core::ffi::c_int,
    349 as ::core::ffi::c_int,
    350 as ::core::ffi::c_int,
    351 as ::core::ffi::c_int,
    352 as ::core::ffi::c_int,
    353 as ::core::ffi::c_int,
    354 as ::core::ffi::c_int,
    355 as ::core::ffi::c_int,
    356 as ::core::ffi::c_int,
    357 as ::core::ffi::c_int,
    358 as ::core::ffi::c_int,
    359 as ::core::ffi::c_int,
    361 as ::core::ffi::c_int,
    363 as ::core::ffi::c_int,
    364 as ::core::ffi::c_int,
    366 as ::core::ffi::c_int,
    367 as ::core::ffi::c_int,
    368 as ::core::ffi::c_int,
    369 as ::core::ffi::c_int,
    370 as ::core::ffi::c_int,
    371 as ::core::ffi::c_int,
    372 as ::core::ffi::c_int,
    373 as ::core::ffi::c_int,
    374 as ::core::ffi::c_int,
    375 as ::core::ffi::c_int,
    376 as ::core::ffi::c_int,
    377 as ::core::ffi::c_int,
    378 as ::core::ffi::c_int,
    379 as ::core::ffi::c_int,
    380 as ::core::ffi::c_int,
    381 as ::core::ffi::c_int,
    382 as ::core::ffi::c_int,
    383 as ::core::ffi::c_int,
    384 as ::core::ffi::c_int,
    385 as ::core::ffi::c_int,
    386 as ::core::ffi::c_int,
    387 as ::core::ffi::c_int,
    388 as ::core::ffi::c_int,
    389 as ::core::ffi::c_int,
    390 as ::core::ffi::c_int,
    391 as ::core::ffi::c_int,
    392 as ::core::ffi::c_int,
    393 as ::core::ffi::c_int,
    394 as ::core::ffi::c_int,
    395 as ::core::ffi::c_int,
    396 as ::core::ffi::c_int,
    397 as ::core::ffi::c_int,
    398 as ::core::ffi::c_int,
    399 as ::core::ffi::c_int,
    400 as ::core::ffi::c_int,
    401 as ::core::ffi::c_int,
    402 as ::core::ffi::c_int,
    404 as ::core::ffi::c_int,
    406 as ::core::ffi::c_int,
    407 as ::core::ffi::c_int,
    408 as ::core::ffi::c_int,
    410 as ::core::ffi::c_int,
    412 as ::core::ffi::c_int,
    413 as ::core::ffi::c_int,
    414 as ::core::ffi::c_int,
    416 as ::core::ffi::c_int,
    418 as ::core::ffi::c_int,
    419 as ::core::ffi::c_int,
    420 as ::core::ffi::c_int,
    422 as ::core::ffi::c_int,
    424 as ::core::ffi::c_int,
    425 as ::core::ffi::c_int,
    426 as ::core::ffi::c_int,
    428 as ::core::ffi::c_int,
    430 as ::core::ffi::c_int,
    431 as ::core::ffi::c_int,
    432 as ::core::ffi::c_int,
    433 as ::core::ffi::c_int,
    435 as ::core::ffi::c_int,
    436 as ::core::ffi::c_int,
    438 as ::core::ffi::c_int,
    439 as ::core::ffi::c_int,
    440 as ::core::ffi::c_int,
    441 as ::core::ffi::c_int,
    442 as ::core::ffi::c_int,
    443 as ::core::ffi::c_int,
    444 as ::core::ffi::c_int,
    446 as ::core::ffi::c_int,
    447 as ::core::ffi::c_int,
    448 as ::core::ffi::c_int,
    449 as ::core::ffi::c_int,
    450 as ::core::ffi::c_int,
    452 as ::core::ffi::c_int,
    454 as ::core::ffi::c_int,
    455 as ::core::ffi::c_int,
    456 as ::core::ffi::c_int,
    457 as ::core::ffi::c_int,
    458 as ::core::ffi::c_int,
    460 as ::core::ffi::c_int,
    462 as ::core::ffi::c_int,
    463 as ::core::ffi::c_int,
    464 as ::core::ffi::c_int,
    465 as ::core::ffi::c_int,
    466 as ::core::ffi::c_int,
    467 as ::core::ffi::c_int,
    468 as ::core::ffi::c_int,
    469 as ::core::ffi::c_int,
    470 as ::core::ffi::c_int,
    471 as ::core::ffi::c_int,
    472 as ::core::ffi::c_int,
    473 as ::core::ffi::c_int,
    474 as ::core::ffi::c_int,
    475 as ::core::ffi::c_int,
    476 as ::core::ffi::c_int,
    477 as ::core::ffi::c_int,
    478 as ::core::ffi::c_int,
    479 as ::core::ffi::c_int,
    480 as ::core::ffi::c_int,
    481 as ::core::ffi::c_int,
    482 as ::core::ffi::c_int,
    483 as ::core::ffi::c_int,
    484 as ::core::ffi::c_int,
    485 as ::core::ffi::c_int,
    486 as ::core::ffi::c_int,
    487 as ::core::ffi::c_int,
    488 as ::core::ffi::c_int,
    489 as ::core::ffi::c_int,
    490 as ::core::ffi::c_int,
    491 as ::core::ffi::c_int,
    492 as ::core::ffi::c_int,
    493 as ::core::ffi::c_int,
    494 as ::core::ffi::c_int,
    495 as ::core::ffi::c_int,
    497 as ::core::ffi::c_int,
    498 as ::core::ffi::c_int,
    500 as ::core::ffi::c_int,
    501 as ::core::ffi::c_int,
    502 as ::core::ffi::c_int,
    503 as ::core::ffi::c_int,
    504 as ::core::ffi::c_int,
    505 as ::core::ffi::c_int,
    506 as ::core::ffi::c_int,
    507 as ::core::ffi::c_int,
    508 as ::core::ffi::c_int,
    509 as ::core::ffi::c_int,
    510 as ::core::ffi::c_int,
    511 as ::core::ffi::c_int,
    512 as ::core::ffi::c_int,
    513 as ::core::ffi::c_int,
    514 as ::core::ffi::c_int,
    515 as ::core::ffi::c_int,
    516 as ::core::ffi::c_int,
    517 as ::core::ffi::c_int,
    518 as ::core::ffi::c_int,
    520 as ::core::ffi::c_int,
    521 as ::core::ffi::c_int,
    523 as ::core::ffi::c_int,
    524 as ::core::ffi::c_int,
    525 as ::core::ffi::c_int,
    527 as ::core::ffi::c_int,
    529 as ::core::ffi::c_int,
    530 as ::core::ffi::c_int,
];
static layer_group_to_hall_number: [::core::ffi::c_int; 116] = [
    -1 as ::core::ffi::c_int,
    -2 as ::core::ffi::c_int,
    -3 as ::core::ffi::c_int,
    -4 as ::core::ffi::c_int,
    -5 as ::core::ffi::c_int,
    -8 as ::core::ffi::c_int,
    -9 as ::core::ffi::c_int,
    -12 as ::core::ffi::c_int,
    -14 as ::core::ffi::c_int,
    -16 as ::core::ffi::c_int,
    -18 as ::core::ffi::c_int,
    -20 as ::core::ffi::c_int,
    -22 as ::core::ffi::c_int,
    -24 as ::core::ffi::c_int,
    -26 as ::core::ffi::c_int,
    -28 as ::core::ffi::c_int,
    -30 as ::core::ffi::c_int,
    -32 as ::core::ffi::c_int,
    -34 as ::core::ffi::c_int,
    -35 as ::core::ffi::c_int,
    -37 as ::core::ffi::c_int,
    -38 as ::core::ffi::c_int,
    -39 as ::core::ffi::c_int,
    -40 as ::core::ffi::c_int,
    -42 as ::core::ffi::c_int,
    -43 as ::core::ffi::c_int,
    -44 as ::core::ffi::c_int,
    -46 as ::core::ffi::c_int,
    -48 as ::core::ffi::c_int,
    -50 as ::core::ffi::c_int,
    -52 as ::core::ffi::c_int,
    -54 as ::core::ffi::c_int,
    -56 as ::core::ffi::c_int,
    -58 as ::core::ffi::c_int,
    -60 as ::core::ffi::c_int,
    -62 as ::core::ffi::c_int,
    -64 as ::core::ffi::c_int,
    -65 as ::core::ffi::c_int,
    -67 as ::core::ffi::c_int,
    -68 as ::core::ffi::c_int,
    -70 as ::core::ffi::c_int,
    -72 as ::core::ffi::c_int,
    -74 as ::core::ffi::c_int,
    -76 as ::core::ffi::c_int,
    -77 as ::core::ffi::c_int,
    -79 as ::core::ffi::c_int,
    -80 as ::core::ffi::c_int,
    -81 as ::core::ffi::c_int,
    -82 as ::core::ffi::c_int,
    -83 as ::core::ffi::c_int,
    -84 as ::core::ffi::c_int,
    -85 as ::core::ffi::c_int,
    -87 as ::core::ffi::c_int,
    -88 as ::core::ffi::c_int,
    -89 as ::core::ffi::c_int,
    -90 as ::core::ffi::c_int,
    -91 as ::core::ffi::c_int,
    -92 as ::core::ffi::c_int,
    -93 as ::core::ffi::c_int,
    -94 as ::core::ffi::c_int,
    -95 as ::core::ffi::c_int,
    -96 as ::core::ffi::c_int,
    -98 as ::core::ffi::c_int,
    -99 as ::core::ffi::c_int,
    -101 as ::core::ffi::c_int,
    -102 as ::core::ffi::c_int,
    -103 as ::core::ffi::c_int,
    -104 as ::core::ffi::c_int,
    -105 as ::core::ffi::c_int,
    -106 as ::core::ffi::c_int,
    -107 as ::core::ffi::c_int,
    -108 as ::core::ffi::c_int,
    -109 as ::core::ffi::c_int,
    -110 as ::core::ffi::c_int,
    -111 as ::core::ffi::c_int,
    -112 as ::core::ffi::c_int,
    -113 as ::core::ffi::c_int,
    -114 as ::core::ffi::c_int,
    -115 as ::core::ffi::c_int,
    -116 as ::core::ffi::c_int,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
];
static identity: [[::core::ffi::c_double; 3]; 3] = [
    [
        1 as ::core::ffi::c_int as ::core::ffi::c_double,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
    [
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
        1 as ::core::ffi::c_int as ::core::ffi::c_double,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
    [
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
        1 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
];
static monocli_i2c: [[::core::ffi::c_double; 3]; 3] = [
    [
        1 as ::core::ffi::c_int as ::core::ffi::c_double,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
        -1 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
    [
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
        1 as ::core::ffi::c_int as ::core::ffi::c_double,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
    [
        1 as ::core::ffi::c_int as ::core::ffi::c_double,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
];
static monocli_a2c: [[::core::ffi::c_double; 3]; 3] = [
    [
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
        1 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
    [
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
        -1 as ::core::ffi::c_int as ::core::ffi::c_double,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
    [
        1 as ::core::ffi::c_int as ::core::ffi::c_double,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
];
static rhombo_obverse: [[::core::ffi::c_double; 3]; 3] = [
    [
        2.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double,
        -1.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double,
        -1.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
    [
        1.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double,
        1.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double,
        -2.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
    [
        1.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double,
        1.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double,
        1.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
];
static rhomb_reverse: [[::core::ffi::c_double; 3]; 3] = [
    [
        1.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double,
        -2.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double,
        1.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
    [
        2.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double,
        -1.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double,
        -1.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
    [
        1.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double,
        1.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double,
        1.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
];
static a2c: [[::core::ffi::c_double; 3]; 3] = [
    [
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
        1 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
    [
        1 as ::core::ffi::c_int as ::core::ffi::c_double,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
    [
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
        1 as ::core::ffi::c_int as ::core::ffi::c_double,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
];
static b2c: [[::core::ffi::c_double; 3]; 3] = [
    [
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
        1 as ::core::ffi::c_int as ::core::ffi::c_double,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
    [
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
        1 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
    [
        1 as ::core::ffi::c_int as ::core::ffi::c_double,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
    ],
];

pub(crate) fn spa_search_spacegroup(
    primitive: &Primitive,
    hall_number: ::core::ffi::c_int,
    symprec: ::core::ffi::c_double,
    angle_tolerance: ::core::ffi::c_double,
) -> Option<Box<Spacegroup>> {
    let spacegroup: Option<Box<Spacegroup>>;
    let symmetry: Option<Box<Symmetry>>;
    let mut candidate: [::core::ffi::c_int; 1] = [0; 1];
    symmetry = sym_get_operation(primitive.cell_ref().unwrap(), symprec, angle_tolerance);
    if symmetry.is_none() {
        return None;
    }
    if hall_number != 0 as ::core::ffi::c_int {
        candidate[0 as ::core::ffi::c_int as usize] = hall_number;
    }
    if hall_number != 0 {
        spacegroup = search_spacegroup_with_symmetry(
            primitive,
            &candidate,
            1 as ::core::ffi::c_int,
            symmetry.as_ref().unwrap(),
            symprec,
            angle_tolerance,
        );
    } else if primitive.cell_ref().unwrap().aperiodic_axis == -1 as ::core::ffi::c_int {
        spacegroup = search_spacegroup_with_symmetry(
            primitive,
            &spacegroup_to_hall_number,
            230 as ::core::ffi::c_int,
            symmetry.as_ref().unwrap(),
            symprec,
            angle_tolerance,
        );
    } else {
        spacegroup = search_spacegroup_with_symmetry(
            primitive,
            &layer_group_to_hall_number,
            116 as ::core::ffi::c_int,
            symmetry.as_ref().unwrap(),
            symprec,
            angle_tolerance,
        );
    }
    drop(symmetry);

    spacegroup
}

fn search_spacegroup_with_symmetry(
    primitive: &Primitive,
    candidates: &[::core::ffi::c_int],
    num_candidates: ::core::ffi::c_int,
    symmetry: &Symmetry,
    symprec: ::core::ffi::c_double,
    angle_tolerance: ::core::ffi::c_double,
) -> Option<Box<Spacegroup>> {
    let hall_number: ::core::ffi::c_int;
    let mut conv_lattice: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut origin_shift: [::core::ffi::c_double; 3] = [0.; 3];
    let spacegroup: Option<Box<Spacegroup>>;
    let pointsym: PointSymmetry;

    origin_shift[0 as ::core::ffi::c_int as usize] =
        0 as ::core::ffi::c_int as ::core::ffi::c_double;
    origin_shift[1 as ::core::ffi::c_int as usize] =
        0 as ::core::ffi::c_int as ::core::ffi::c_double;
    origin_shift[2 as ::core::ffi::c_int as usize] =
        0 as ::core::ffi::c_int as ::core::ffi::c_double;
    pointsym = ptg_get_pointsymmetry(symmetry.rot(), symmetry.size);
    if pointsym.size < symmetry.size {
        eprintln!("spglib: Point symmetry of primitive cell is broken.");
        return None;
    }
    hall_number = iterative_search_hall_number(
        &mut origin_shift,
        &mut conv_lattice,
        candidates,
        num_candidates,
        primitive,
        symmetry,
        symprec,
        angle_tolerance,
    );
    if hall_number == 0 as ::core::ffi::c_int {
        return None;
    }
    spacegroup = get_spacegroup(hall_number, &origin_shift, &conv_lattice);
    return spacegroup;
}
fn get_spacegroup(
    hall_number: ::core::ffi::c_int,
    origin_shift: &[::core::ffi::c_double; 3],
    conv_lattice: &[[::core::ffi::c_double; 3]],
) -> Option<Box<Spacegroup>> {
    let spacegroup: Option<Box<Spacegroup>>;
    let spacegroup_type: SpacegroupType;
    spacegroup = spa_alloc_spacegroup();
    let mut spacegroup = match spacegroup {
        Some(sg) => sg,
        None => return None,
    };
    if (-117 as ::core::ffi::c_int) < hall_number
        && hall_number < 531 as ::core::ffi::c_int
        && hall_number != 0 as ::core::ffi::c_int
    {
        spacegroup_type = spgdb_get_spacegroup_type(hall_number);
        mat_copy_matrix_d3(&mut spacegroup.bravais_lattice, conv_lattice);
        mat_copy_vector_d3(&mut spacegroup.origin_shift, origin_shift);
        spacegroup.number = spacegroup_type.number;
        spacegroup.hall_number = hall_number;
        spacegroup.pointgroup_number = spacegroup_type.pointgroup_number;
        spacegroup.schoenflies = spacegroup_type.schoenflies;
        spacegroup.hall_symbol = spacegroup_type.hall_symbol;
        spacegroup.international = spacegroup_type.international;
        spacegroup.international_long = spacegroup_type.international_full;
        spacegroup.international_short = spacegroup_type.international_short;
        spacegroup.choice = spacegroup_type.choice;
    }
    return Some(spacegroup);
}
fn iterative_search_hall_number(
    origin_shift: &mut [::core::ffi::c_double; 3],
    conv_lattice: &mut [[::core::ffi::c_double; 3]],
    candidates: &[::core::ffi::c_int],
    num_candidates: ::core::ffi::c_int,
    primitive: &Primitive,
    symmetry: &Symmetry,
    symprec: ::core::ffi::c_double,
    angle_tolerance: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let mut hall_number: ::core::ffi::c_int;
    let mut tolerance: ::core::ffi::c_double;
    let mut sym_reduced: Option<Box<Symmetry>>;

    hall_number = search_hall_number(
        origin_shift,
        conv_lattice,
        candidates,
        num_candidates,
        primitive,
        symmetry,
        symprec,
    );
    if hall_number == 0 as ::core::ffi::c_int {
        tolerance = symprec;
        for _attempt in 0..NUM_ATTEMPT {
            tolerance *= REDUCE_RATE;
            sym_reduced = sym_reduce_operation(
                primitive.cell_ref().unwrap(),
                symmetry,
                tolerance,
                angle_tolerance,
            );
            if !sym_reduced.is_none() {
                hall_number = search_hall_number(
                    origin_shift,
                    conv_lattice,
                    candidates,
                    num_candidates,
                    primitive,
                    sym_reduced.as_ref().unwrap(),
                    symprec,
                );
                drop(sym_reduced);
            }
            if hall_number != 0 as ::core::ffi::c_int {
                break;
            }
        }
    }
    return hall_number;
}
fn search_hall_number(
    origin_shift: &mut [::core::ffi::c_double; 3],
    conv_lattice: &mut [[::core::ffi::c_double; 3]],
    candidates: &[::core::ffi::c_int],
    num_candidates: ::core::ffi::c_int,
    primitive: &Primitive,
    symmetry: &Symmetry,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let mut hall_number: ::core::ffi::c_int = 0;
    let aperiodic_axis: ::core::ffi::c_int;
    let centering: Centering;
    let pointgroup: Pointgroup;
    let conv_symmetry: Option<Box<Symmetry>>;
    let mut tmat_int: [[::core::ffi::c_int; 3]; 3] = [[0; 3]; 3];
    let mut correction_mat: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut tmat: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut conv_lattice_tmp: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];

    aperiodic_axis = primitive.cell_ref().unwrap().aperiodic_axis;
    pointgroup =
        ptg_get_transformation_matrix(&mut tmat_int, symmetry.rot(), symmetry.size, aperiodic_axis);

    '_err: {
        if pointgroup.number != 0 as ::core::ffi::c_int {
            if pointgroup.laue as ::core::ffi::c_uint
                == LAUE1 as ::core::ffi::c_int as ::core::ffi::c_uint
                || pointgroup.laue as ::core::ffi::c_uint
                    == LAUE2M as ::core::ffi::c_int as ::core::ffi::c_uint
            {
                mat_multiply_matrix_di3(
                    &mut conv_lattice_tmp,
                    primitive.cell_ref().unwrap().lattice(),
                    &tmat_int,
                );
                if pointgroup.laue as ::core::ffi::c_uint
                    == LAUE1 as ::core::ffi::c_int as ::core::ffi::c_uint
                {
                    if change_basis_tricli(
                        &mut tmat_int,
                        &conv_lattice_tmp,
                        primitive.cell_ref().unwrap().lattice(),
                        symprec,
                        aperiodic_axis,
                    ) == 0
                    {
                        break '_err;
                    }
                }
                if pointgroup.laue as ::core::ffi::c_uint
                    == LAUE2M as ::core::ffi::c_int as ::core::ffi::c_uint
                {
                    if change_basis_monocli(
                        &mut tmat_int,
                        &conv_lattice_tmp,
                        primitive.cell_ref().unwrap().lattice(),
                        symprec,
                        aperiodic_axis,
                    ) == 0
                    {
                        break '_err;
                    }
                }
            }
            centering = get_centering(&mut correction_mat, &tmat_int, pointgroup.laue);
            if centering as ::core::ffi::c_uint
                != CENTERING_ERROR as ::core::ffi::c_int as ::core::ffi::c_uint
            {
                mat_multiply_matrix_id3(&mut tmat, &tmat_int, &correction_mat);
                mat_multiply_matrix_d3(
                    conv_lattice,
                    primitive.cell_ref().unwrap().lattice(),
                    &tmat,
                );

                conv_symmetry = get_initial_conventional_symmetry(centering, &tmat, symmetry);
                if !conv_symmetry.is_none() {
                    for i in 0..num_candidates {
                        if match_hall_symbol_db(
                            origin_shift,
                            conv_lattice,
                            Some(primitive.orig_lattice()),
                            candidates[i as usize],
                            pointgroup.number,
                            pointgroup.holohedry,
                            centering,
                            conv_symmetry.as_ref().unwrap(),
                            symprec,
                        ) != 0
                        {
                            hall_number = candidates[i as usize];
                            break;
                        }
                    }
                    drop(conv_symmetry);

                    return hall_number;
                }
            }
        }
    }
    return 0 as ::core::ffi::c_int;
}
fn change_basis_tricli(
    tmat_int: &mut [[::core::ffi::c_int; 3]],
    conv_lattice: &[[::core::ffi::c_double; 3]],
    primitive_lattice: &[[::core::ffi::c_double; 3]],
    symprec: ::core::ffi::c_double,
    aperiodic_axis: ::core::ffi::c_int,
) -> ::core::ffi::c_int {
    let mut niggli_cell: [::core::ffi::c_double; 9] = [0.; 9];
    let mut smallest_lattice: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut inv_lattice: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut tmat: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    for i in 0..3 as ::core::ffi::c_int {
        for j in 0..3 as ::core::ffi::c_int {
            niggli_cell[(i * 3 as ::core::ffi::c_int + j) as usize] =
                conv_lattice[i as usize][j as usize];
        }
    }
    if niggli_reduce(&mut niggli_cell, symprec * symprec, aperiodic_axis) == 0 {
        return 0 as ::core::ffi::c_int;
    }
    for i in 0..3 as ::core::ffi::c_int {
        for j in 0..3 as ::core::ffi::c_int {
            smallest_lattice[i as usize][j as usize] =
                niggli_cell[(i * 3 as ::core::ffi::c_int + j) as usize];
        }
    }
    if mat_get_determinant_d3(&smallest_lattice) < 0 as ::core::ffi::c_int as ::core::ffi::c_double
    {
        for i in 0..3 as ::core::ffi::c_int {
            for j in 0..3 as ::core::ffi::c_int {
                smallest_lattice[i as usize][j as usize] =
                    -smallest_lattice[i as usize][j as usize];
            }
        }
    }
    mat_inverse_matrix_d3(
        &mut inv_lattice,
        primitive_lattice,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
    );
    mat_multiply_matrix_d3(&mut tmat, &inv_lattice, &smallest_lattice);
    mat_cast_matrix_3d_to_3i(tmat_int, &tmat);
    return 1 as ::core::ffi::c_int;
}
fn change_basis_monocli(
    tmat_int: &mut [[::core::ffi::c_int; 3]],
    conv_lattice: &[[::core::ffi::c_double; 3]],
    primitive_lattice: &[[::core::ffi::c_double; 3]],
    symprec: ::core::ffi::c_double,
    aperiodic_axis_prim: ::core::ffi::c_int,
) -> ::core::ffi::c_int {
    let mut smallest_lattice: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut inv_lattice: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut tmat: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut aperiodic_axis_conv: ::core::ffi::c_int = 0;
    let unique_axis: ::core::ffi::c_int;
    if aperiodic_axis_prim == -1 as ::core::ffi::c_int {
        aperiodic_axis_conv = -1 as ::core::ffi::c_int;
        unique_axis = 1 as ::core::ffi::c_int;
    } else {
        for i in 0..3 as ::core::ffi::c_int {
            if tmat_int[aperiodic_axis_prim as usize][i as usize] != 0 as ::core::ffi::c_int {
                aperiodic_axis_conv = i;
            }
        }
        unique_axis = 0 as ::core::ffi::c_int;
    }
    if del_layer_delaunay_reduce_2D(
        &mut smallest_lattice,
        conv_lattice,
        unique_axis,
        aperiodic_axis_conv,
        symprec,
    ) == 0
    {
        return 0 as ::core::ffi::c_int;
    }
    if aperiodic_axis_conv == 0 as ::core::ffi::c_int {
        let sl = smallest_lattice;
        mat_multiply_matrix_d3(
            &mut smallest_lattice,
            &sl,
            &change_of_basis_monocli[2 as ::core::ffi::c_int as usize],
        );
    }
    mat_inverse_matrix_d3(
        &mut inv_lattice,
        primitive_lattice,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
    );
    mat_multiply_matrix_d3(&mut tmat, &inv_lattice, &smallest_lattice);
    mat_cast_matrix_3d_to_3i(tmat_int, &tmat);
    return 1 as ::core::ffi::c_int;
}
fn get_initial_conventional_symmetry(
    centering: Centering,
    tmat: &[[::core::ffi::c_double; 3]],
    symmetry: &Symmetry,
) -> Option<Box<Symmetry>> {
    let conv_symmetry: Option<Box<Symmetry>>;

    if centering as ::core::ffi::c_uint == R_CENTER as ::core::ffi::c_int as ::core::ffi::c_uint {
        conv_symmetry = get_conventional_symmetry(tmat, PRIMITIVE, symmetry);
    } else {
        conv_symmetry = get_conventional_symmetry(tmat, centering, symmetry);
    }
    return conv_symmetry;
}
fn match_hall_symbol_db(
    origin_shift: &mut [::core::ffi::c_double; 3],
    conv_lattice: &mut [[::core::ffi::c_double; 3]],
    orig_lattice: Option<&[[::core::ffi::c_double; 3]]>,
    hall_number: ::core::ffi::c_int,
    pointgroup_number: ::core::ffi::c_int,
    holohedry: Holohedry,
    centering: Centering,
    symmetry: &Symmetry,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let is_found: ::core::ffi::c_int;
    let mut num_free_axes: ::core::ffi::c_int = 0;
    let spacegroup_type: SpacegroupType;
    let changed_symmetry: Option<Box<Symmetry>>;
    let mut changed_lattice: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut inv_lattice: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut tmat: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];

    spacegroup_type = spgdb_get_spacegroup_type(hall_number);
    '_err: {
        if pointgroup_number == spacegroup_type.pointgroup_number {
            match holohedry as ::core::ffi::c_uint {
                2 => {
                    if match_hall_symbol_db_monocli(
                        origin_shift,
                        conv_lattice,
                        orig_lattice,
                        hall_number,
                        spacegroup_type.number,
                        centering,
                        symmetry,
                        symprec,
                    ) != 0
                    {
                        return 1 as ::core::ffi::c_int;
                    }
                    break '_err;
                }
                3 => {
                    if hall_number > 0 as ::core::ffi::c_int {
                        num_free_axes = num_axis_choices_ortho
                            [(spacegroup_type.number - 16 as ::core::ffi::c_int) as usize];
                    } else if hall_number < 0 as ::core::ffi::c_int {
                        num_free_axes = layer_num_axis_choices_ortho
                            [(spacegroup_type.number - 19 as ::core::ffi::c_int) as usize];
                    }
                    if hall_number > 0 as ::core::ffi::c_int
                        && num_free_axes == 2 as ::core::ffi::c_int
                    {
                        mat_copy_matrix_d3(&mut changed_lattice, conv_lattice);
                        if match_hall_symbol_db_ortho(
                            origin_shift,
                            &mut changed_lattice,
                            orig_lattice,
                            spacegroup_to_hall_number
                                [(spacegroup_type.number - 1 as ::core::ffi::c_int) as usize],
                            centering,
                            symmetry,
                            0 as ::core::ffi::c_int,
                            symprec,
                        ) == 0
                        {
                            break '_err;
                        } else {
                            mat_inverse_matrix_d3(
                                &mut inv_lattice,
                                conv_lattice,
                                0 as ::core::ffi::c_int as ::core::ffi::c_double,
                            );
                            mat_multiply_matrix_d3(&mut tmat, &inv_lattice, &changed_lattice);
                            changed_symmetry =
                                get_conventional_symmetry(&tmat, PRIMITIVE, symmetry);
                            if changed_symmetry.is_none() {
                                break '_err;
                            } else {
                                is_found = match_hall_symbol_db_ortho(
                                    origin_shift,
                                    &mut changed_lattice,
                                    orig_lattice,
                                    hall_number,
                                    centering,
                                    changed_symmetry.as_ref().unwrap(),
                                    2 as ::core::ffi::c_int,
                                    symprec,
                                );
                                drop(changed_symmetry);

                                if is_found != 0 {
                                    mat_copy_matrix_d3(conv_lattice, &changed_lattice);
                                    return 1 as ::core::ffi::c_int;
                                }
                                break '_err;
                            }
                        }
                    } else {
                        if match_hall_symbol_db_ortho(
                            origin_shift,
                            conv_lattice,
                            orig_lattice,
                            hall_number,
                            centering,
                            symmetry,
                            num_free_axes,
                            symprec,
                        ) != 0
                        {
                            return 1 as ::core::ffi::c_int;
                        }
                        break '_err;
                    }
                }
                7 => {
                    if match_hall_symbol_db_cubic(
                        origin_shift,
                        conv_lattice,
                        orig_lattice,
                        hall_number,
                        centering,
                        symmetry,
                        symprec,
                    ) != 0
                    {
                        return 1 as ::core::ffi::c_int;
                    }
                    break '_err;
                }
                5 => {
                    if centering as ::core::ffi::c_uint
                        == R_CENTER as ::core::ffi::c_int as ::core::ffi::c_uint
                        && (hall_number == 433 as ::core::ffi::c_int
                            || hall_number == 434 as ::core::ffi::c_int
                            || hall_number == 436 as ::core::ffi::c_int
                            || hall_number == 437 as ::core::ffi::c_int
                            || hall_number == 444 as ::core::ffi::c_int
                            || hall_number == 445 as ::core::ffi::c_int
                            || hall_number == 450 as ::core::ffi::c_int
                            || hall_number == 451 as ::core::ffi::c_int
                            || hall_number == 452 as ::core::ffi::c_int
                            || hall_number == 453 as ::core::ffi::c_int
                            || hall_number == 458 as ::core::ffi::c_int
                            || hall_number == 459 as ::core::ffi::c_int
                            || hall_number == 460 as ::core::ffi::c_int
                            || hall_number == 461 as ::core::ffi::c_int)
                    {
                        if match_hall_symbol_db_rhombo(
                            origin_shift,
                            conv_lattice,
                            orig_lattice,
                            hall_number,
                            symmetry,
                            symprec,
                        ) != 0
                        {
                            return 1 as ::core::ffi::c_int;
                        }
                        break '_err;
                    }
                }
                _ => {}
            }
            if match_hall_symbol_db_others(
                origin_shift,
                conv_lattice,
                orig_lattice,
                hall_number,
                centering,
                holohedry,
                symmetry,
                symprec,
            ) != 0
            {
                return 1 as ::core::ffi::c_int;
            }
        }
    }
    return 0 as ::core::ffi::c_int;
}
fn match_hall_symbol_db_monocli(
    origin_shift: &mut [::core::ffi::c_double; 3],
    conv_lattice: &mut [[::core::ffi::c_double; 3]],
    orig_lattice: Option<&[[::core::ffi::c_double; 3]]>,
    hall_number: ::core::ffi::c_int,
    group_number: ::core::ffi::c_int,
    centering: Centering,
    conv_symmetry: &Symmetry,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let check_norms: ::core::ffi::c_int;
    let mut i_shortest: ::core::ffi::c_int;
    let mut is_found_any: ::core::ffi::c_int;
    let mut j: ::core::ffi::c_int = 0;
    let mut num_change_of_basis: ::core::ffi::c_int;
    let mut is_found: [::core::ffi::c_int; 36] = [0; 36];
    let mut shortest_norm_sum: ::core::ffi::c_double = 0.;
    let mut norm_sum: ::core::ffi::c_double;
    let mut norms_squared: [[::core::ffi::c_double; 2]; 36] = [[0.; 2]; 36];
    let mut all_conv_lattices: [[[::core::ffi::c_double; 3]; 3]; 36] = [[[0.; 3]; 3]; 36];
    let mut all_origin_shifts: [[::core::ffi::c_double; 3]; 36] = [[0.; 3]; 36];
    if hall_number > 0 as ::core::ffi::c_int
        && (group_number == 3 as ::core::ffi::c_int
            || group_number == 4 as ::core::ffi::c_int
            || group_number == 6 as ::core::ffi::c_int
            || group_number == 10 as ::core::ffi::c_int
            || group_number == 11 as ::core::ffi::c_int)
        || hall_number < 0 as ::core::ffi::c_int
            && (group_number == 3 as ::core::ffi::c_int
                || group_number == 4 as ::core::ffi::c_int
                || group_number == 6 as ::core::ffi::c_int)
    {
        check_norms = 1 as ::core::ffi::c_int;
    } else {
        check_norms = 0 as ::core::ffi::c_int;
    }
    num_change_of_basis = 0 as ::core::ffi::c_int;
    if hall_number > 0 as ::core::ffi::c_int {
        num_change_of_basis = 36 as ::core::ffi::c_int;
    } else if -11 as ::core::ffi::c_int <= hall_number && hall_number <= -3 as ::core::ffi::c_int {
        num_change_of_basis = 12 as ::core::ffi::c_int;
    } else if -33 as ::core::ffi::c_int <= hall_number && hall_number <= -12 as ::core::ffi::c_int {
        num_change_of_basis = 8 as ::core::ffi::c_int;
    }
    for i in 0..num_change_of_basis {
        mat_copy_matrix_d3(&mut all_conv_lattices[i as usize], conv_lattice);
        if hall_number > 0 as ::core::ffi::c_int {
            j = i;
        } else if -11 as ::core::ffi::c_int <= hall_number
            && hall_number <= -3 as ::core::ffi::c_int
        {
            j = i + 36 as ::core::ffi::c_int;
        } else if -33 as ::core::ffi::c_int <= hall_number
            && hall_number <= -12 as ::core::ffi::c_int
        {
            j = index_monocli_rectang[i as usize];
        }
        is_found[i as usize] = match_hall_symbol_db_monocli_in_loop(
            &mut all_origin_shifts[i as usize],
            &mut all_conv_lattices[i as usize],
            &mut norms_squared[i as usize],
            j,
            orig_lattice,
            check_norms,
            hall_number,
            centering,
            conv_symmetry,
            symprec,
        );
    }
    is_found_any = 0 as ::core::ffi::c_int;
    for i in 0..num_change_of_basis {
        if is_found[i as usize] != 0 {
            shortest_norm_sum = (norms_squared[i as usize][0 as ::core::ffi::c_int as usize])
                .sqrt()
                + (norms_squared[i as usize][1 as ::core::ffi::c_int as usize]).sqrt();
            is_found_any = 1 as ::core::ffi::c_int;
            break;
        }
    }
    if is_found_any == 0 {
        return 0 as ::core::ffi::c_int;
    } else {
        for i in 0..num_change_of_basis {
            if is_found[i as usize] != 0 {
                norm_sum = (norms_squared[i as usize][0 as ::core::ffi::c_int as usize]).sqrt()
                    + (norms_squared[i as usize][1 as ::core::ffi::c_int as usize]).sqrt();
                if shortest_norm_sum > norm_sum {
                    shortest_norm_sum = norm_sum;
                }
            }
        }
        i_shortest = -1 as ::core::ffi::c_int;
        for i in 0..num_change_of_basis {
            if is_found[i as usize] != 0 {
                norm_sum = (norms_squared[i as usize][0 as ::core::ffi::c_int as usize]).sqrt()
                    + (norms_squared[i as usize][1 as ::core::ffi::c_int as usize]).sqrt();
                if mat_Dabs(norm_sum - shortest_norm_sum) < symprec {
                    if is_found[i as usize] == 2 as ::core::ffi::c_int {
                        i_shortest = i;
                        break;
                    } else if i_shortest < 0 as ::core::ffi::c_int {
                        i_shortest = i;
                    }
                }
            }
        }
        mat_copy_vector_d3(origin_shift, &all_origin_shifts[i_shortest as usize]);
        mat_copy_matrix_d3(conv_lattice, &all_conv_lattices[i_shortest as usize]);
        return 1 as ::core::ffi::c_int;
    };
}
fn match_hall_symbol_db_monocli_in_loop(
    origin_shift: &mut [::core::ffi::c_double; 3],
    conv_lattice: &mut [[::core::ffi::c_double; 3]],
    norms_squared: &mut [::core::ffi::c_double; 2],
    change_of_basis_index: ::core::ffi::c_int,
    orig_lattice: Option<&[[::core::ffi::c_double; 3]]>,
    check_norms: ::core::ffi::c_int,
    hall_number: ::core::ffi::c_int,
    centering: Centering,
    conv_symmetry: &Symmetry,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let mut l: ::core::ffi::c_int;
    let is_found: ::core::ffi::c_int;
    let mut retval: ::core::ffi::c_int;
    let unique_axis: ::core::ffi::c_int;
    let mut vec: [[::core::ffi::c_double; 3]; 2] = [[0.; 3]; 2];
    let mut tmat: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut change_of_basis: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let changed_centering: Centering;
    let changed_symmetry: Option<Box<Symmetry>>;
    if centering as ::core::ffi::c_uint == C_FACE as ::core::ffi::c_int as ::core::ffi::c_uint {
        changed_centering = change_of_centering_monocli[change_of_basis_index as usize];
    } else {
        changed_centering = centering;
    }
    mat_copy_matrix_d3(
        &mut change_of_basis,
        &change_of_basis_monocli[change_of_basis_index as usize],
    );
    let cl = [conv_lattice[0], conv_lattice[1], conv_lattice[2]];
    mat_multiply_matrix_d3(conv_lattice, &cl, &change_of_basis);
    unique_axis = change_of_unique_axis_monocli[change_of_basis_index as usize];
    l = 0 as ::core::ffi::c_int;
    for j in 0..3 as ::core::ffi::c_int {
        if j != unique_axis {
            for k in 0..3 as ::core::ffi::c_int {
                vec[l as usize][k as usize] = conv_lattice[k as usize][j as usize];
            }
            norms_squared[l as usize] = mat_norm_squared_d3(&vec[l as usize]);
            l += 1;
        }
    }
    '_cont: {
        if vec[0 as ::core::ffi::c_int as usize][0 as ::core::ffi::c_int as usize]
            * vec[1 as ::core::ffi::c_int as usize][0 as ::core::ffi::c_int as usize]
            + vec[0 as ::core::ffi::c_int as usize][1 as ::core::ffi::c_int as usize]
                * vec[1 as ::core::ffi::c_int as usize][1 as ::core::ffi::c_int as usize]
            + vec[0 as ::core::ffi::c_int as usize][2 as ::core::ffi::c_int as usize]
                * vec[1 as ::core::ffi::c_int as usize][2 as ::core::ffi::c_int as usize]
            <= ZERO_PREC
        {
            if check_norms != 0 {
                if norms_squared[0 as ::core::ffi::c_int as isize as usize]
                    > norms_squared[1 as ::core::ffi::c_int as isize as usize] + ZERO_PREC
                {
                    break '_cont;
                }
            }
            retval = 1 as ::core::ffi::c_int;
            if orig_lattice.is_some() {
                if mat_get_determinant_d3(orig_lattice.unwrap()) > symprec {
                    if is_equivalent_lattice(
                        &mut tmat,
                        1 as ::core::ffi::c_int,
                        conv_lattice,
                        orig_lattice.unwrap(),
                        symprec,
                    ) != 0
                    {
                        if tmat[((unique_axis + 1 as ::core::ffi::c_int) % 3 as ::core::ffi::c_int)
                            as usize][((unique_axis
                            + 1 as ::core::ffi::c_int)
                            % 3 as ::core::ffi::c_int)
                            as usize]
                            * tmat[((unique_axis + 2 as ::core::ffi::c_int)
                                % 3 as ::core::ffi::c_int)
                                as usize][((unique_axis
                                + 2 as ::core::ffi::c_int)
                                % 3 as ::core::ffi::c_int)
                                as usize]
                            > ZERO_PREC
                        {
                            let cl = [conv_lattice[0], conv_lattice[1], conv_lattice[2]];
                            mat_multiply_matrix_d3(conv_lattice, &cl, &tmat);
                            let cob = change_of_basis;
                            mat_multiply_matrix_d3(&mut change_of_basis, &cob, &tmat);
                            retval = 2 as ::core::ffi::c_int;
                        }
                    }
                }
            }
            changed_symmetry =
                get_conventional_symmetry(&change_of_basis, PRIMITIVE, conv_symmetry);
            if !changed_symmetry.is_none() {
                let lat: [[::core::ffi::c_double; 3]; 3] =
                    [conv_lattice[0], conv_lattice[1], conv_lattice[2]];
                is_found = hal_match_hall_symbol_db(
                    origin_shift,
                    &lat,
                    hall_number,
                    changed_centering,
                    changed_symmetry.as_ref().unwrap(),
                    symprec,
                );
                drop(changed_symmetry);

                if is_found != 0 {
                    return retval;
                }
            }
        }
    }
    return 0 as ::core::ffi::c_int;
}
fn match_hall_symbol_db_ortho(
    origin_shift: &mut [::core::ffi::c_double; 3],
    conv_lattice: &mut [[::core::ffi::c_double; 3]],
    orig_lattice: Option<&[[::core::ffi::c_double; 3]]>,
    hall_number: ::core::ffi::c_int,
    centering: Centering,
    conv_symmetry: &Symmetry,
    num_free_axes: ::core::ffi::c_int,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let j: ::core::ffi::c_int;
    j = if hall_number > 0 as ::core::ffi::c_int {
        1 as ::core::ffi::c_int
    } else {
        3 as ::core::ffi::c_int
    };
    if orig_lattice.is_some() {
        if mat_get_determinant_d3(orig_lattice.unwrap()) > symprec {
            for i in (0..6 as ::core::ffi::c_int).step_by(j as usize) {
                if match_hall_symbol_db_ortho_in_loop(
                    origin_shift,
                    conv_lattice,
                    orig_lattice,
                    i,
                    hall_number,
                    centering,
                    conv_symmetry,
                    num_free_axes,
                    symprec,
                ) != 0
                {
                    return 1 as ::core::ffi::c_int;
                }
            }
        }
    }
    for i in (0..6 as ::core::ffi::c_int).step_by(j as usize) {
        if match_hall_symbol_db_ortho_in_loop(
            origin_shift,
            conv_lattice,
            None,
            i,
            hall_number,
            centering,
            conv_symmetry,
            num_free_axes,
            symprec,
        ) != 0
        {
            return 1 as ::core::ffi::c_int;
        }
    }
    return 0 as ::core::ffi::c_int;
}
fn match_hall_symbol_db_ortho_in_loop(
    origin_shift: &mut [::core::ffi::c_double; 3],
    conv_lattice: &mut [[::core::ffi::c_double; 3]],
    orig_lattice: Option<&[[::core::ffi::c_double; 3]]>,
    axis_choice_index: ::core::ffi::c_int,
    hall_number: ::core::ffi::c_int,
    centering: Centering,
    symmetry: &Symmetry,
    num_free_axes: ::core::ffi::c_int,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let mut l: ::core::ffi::c_int;
    let is_found: ::core::ffi::c_int;
    let mut vec: [::core::ffi::c_double; 3] = [0.; 3];
    let mut norms: [::core::ffi::c_double; 3] = [0.; 3];
    let changed_centering: Centering;
    let changed_symmetry: Option<Box<Symmetry>>;
    let mut changed_lattice: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut tmat: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut change_of_basis: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];

    if centering as ::core::ffi::c_uint == C_FACE as ::core::ffi::c_int as ::core::ffi::c_uint {
        changed_centering = change_of_centering_ortho[axis_choice_index as usize];
    } else {
        changed_centering = centering;
    }
    mat_copy_matrix_d3(
        &mut change_of_basis,
        &change_of_basis_ortho[axis_choice_index as usize],
    );
    mat_multiply_matrix_d3(&mut changed_lattice, conv_lattice, &change_of_basis);
    '_cont: {
        if orig_lattice.is_some() {
            if is_equivalent_lattice(
                &mut tmat,
                1 as ::core::ffi::c_int,
                &changed_lattice,
                orig_lattice.unwrap(),
                symprec,
            ) != 0
            {
                let chl = changed_lattice;
                mat_multiply_matrix_d3(&mut changed_lattice, &chl, &tmat);
                let cob = change_of_basis;
                mat_multiply_matrix_d3(&mut change_of_basis, &cob, &tmat);
            } else {
                break '_cont;
            }
        }
        if num_free_axes == 2 as ::core::ffi::c_int {
            l = 0 as ::core::ffi::c_int;
            for j in 0..3 as ::core::ffi::c_int {
                if j != change_of_unique_axis_ortho[axis_choice_index as usize] {
                    for k in 0..3 as ::core::ffi::c_int {
                        vec[k as usize] = changed_lattice[k as usize][j as usize];
                    }
                    norms[l as usize] = mat_norm_squared_d3(&vec);
                    l += 1;
                }
            }
            if norms[0 as ::core::ffi::c_int as usize]
                > norms[1 as ::core::ffi::c_int as usize] + ZERO_PREC
            {
                break '_cont;
            }
        }
        if num_free_axes == 3 as ::core::ffi::c_int {
            for j in 0..3 as ::core::ffi::c_int {
                for k in 0..3 as ::core::ffi::c_int {
                    vec[k as usize] = changed_lattice[k as usize][j as usize];
                }
                norms[j as usize] = mat_norm_squared_d3(&vec);
            }
            if norms[0 as ::core::ffi::c_int as usize]
                > norms[1 as ::core::ffi::c_int as usize] + ZERO_PREC
                || norms[0 as ::core::ffi::c_int as usize]
                    > norms[2 as ::core::ffi::c_int as usize] + ZERO_PREC
            {
                break '_cont;
            }
        }
        if num_free_axes == 6 as ::core::ffi::c_int {
            for j in 0..3 as ::core::ffi::c_int {
                for k in 0..3 as ::core::ffi::c_int {
                    vec[k as usize] = changed_lattice[k as usize][j as usize];
                }
                norms[j as usize] = mat_norm_squared_d3(&vec);
            }
            if norms[0 as ::core::ffi::c_int as usize]
                > norms[1 as ::core::ffi::c_int as usize] + ZERO_PREC
                || norms[1 as ::core::ffi::c_int as usize]
                    > norms[2 as ::core::ffi::c_int as usize] + ZERO_PREC
            {
                break '_cont;
            }
        }
        changed_symmetry = get_conventional_symmetry(&change_of_basis, PRIMITIVE, symmetry);
        if !changed_symmetry.is_none() {
            is_found = hal_match_hall_symbol_db(
                origin_shift,
                &changed_lattice,
                hall_number,
                changed_centering,
                changed_symmetry.as_ref().unwrap(),
                symprec,
            );
            drop(changed_symmetry);

            if is_found != 0 {
                mat_copy_matrix_d3(conv_lattice, &changed_lattice);
                return 1 as ::core::ffi::c_int;
            }
        }
    }
    return 0 as ::core::ffi::c_int;
}
fn match_hall_symbol_db_cubic(
    origin_shift: &mut [::core::ffi::c_double; 3],
    conv_lattice: &mut [[::core::ffi::c_double; 3]],
    orig_lattice: Option<&[[::core::ffi::c_double; 3]]>,
    hall_number: ::core::ffi::c_int,
    centering: Centering,
    conv_symmetry: &Symmetry,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    if orig_lattice.is_some() {
        if mat_get_determinant_d3(orig_lattice.unwrap()) > symprec {
            for i in 0..6 as ::core::ffi::c_int {
                if match_hall_symbol_db_cubic_in_loop(
                    origin_shift,
                    conv_lattice,
                    orig_lattice,
                    i,
                    hall_number,
                    centering,
                    conv_symmetry,
                    symprec,
                ) != 0
                {
                    return 1 as ::core::ffi::c_int;
                }
            }
        }
    }
    for i in 0..6 as ::core::ffi::c_int {
        if match_hall_symbol_db_cubic_in_loop(
            origin_shift,
            conv_lattice,
            None,
            i,
            hall_number,
            centering,
            conv_symmetry,
            symprec,
        ) != 0
        {
            return 1 as ::core::ffi::c_int;
        }
    }
    return 0 as ::core::ffi::c_int;
}
fn match_hall_symbol_db_cubic_in_loop(
    origin_shift: &mut [::core::ffi::c_double; 3],
    conv_lattice: &mut [[::core::ffi::c_double; 3]],
    orig_lattice: Option<&[[::core::ffi::c_double; 3]]>,
    i: ::core::ffi::c_int,
    hall_number: ::core::ffi::c_int,
    centering: Centering,
    conv_symmetry: &Symmetry,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let is_found: ::core::ffi::c_int;
    let mut changed_lattice: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut tmat: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut change_of_basis: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let changed_symmetry: Option<Box<Symmetry>>;

    mat_copy_matrix_d3(&mut change_of_basis, &change_of_basis_ortho[i as usize]);
    mat_multiply_matrix_d3(&mut changed_lattice, conv_lattice, &change_of_basis);
    '_cont: {
        if orig_lattice.is_some() {
            if is_equivalent_lattice(
                &mut tmat,
                1 as ::core::ffi::c_int,
                &changed_lattice,
                orig_lattice.unwrap(),
                symprec,
            ) != 0
            {
                let chl = changed_lattice;
                mat_multiply_matrix_d3(&mut changed_lattice, &chl, &tmat);
                let cob = change_of_basis;
                mat_multiply_matrix_d3(&mut change_of_basis, &cob, &tmat);
            } else {
                break '_cont;
            }
        }
        changed_symmetry = get_conventional_symmetry(&change_of_basis, PRIMITIVE, conv_symmetry);
        if !changed_symmetry.is_none() {
            is_found = hal_match_hall_symbol_db(
                origin_shift,
                &changed_lattice,
                hall_number,
                centering,
                changed_symmetry.as_ref().unwrap(),
                symprec,
            );
            drop(changed_symmetry);

            if is_found != 0 {
                mat_copy_matrix_d3(conv_lattice, &changed_lattice);
                return 1 as ::core::ffi::c_int;
            }
        }
    }
    return 0 as ::core::ffi::c_int;
}
fn match_hall_symbol_db_rhombo(
    origin_shift: &mut [::core::ffi::c_double; 3],
    conv_lattice: &mut [[::core::ffi::c_double; 3]],
    orig_lattice: Option<&[[::core::ffi::c_double; 3]]>,
    hall_number: ::core::ffi::c_int,
    conv_symmetry: &Symmetry,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let is_found: ::core::ffi::c_int;
    if hall_number == 433 as ::core::ffi::c_int
        || hall_number == 436 as ::core::ffi::c_int
        || hall_number == 444 as ::core::ffi::c_int
        || hall_number == 450 as ::core::ffi::c_int
        || hall_number == 452 as ::core::ffi::c_int
        || hall_number == 458 as ::core::ffi::c_int
        || hall_number == 460 as ::core::ffi::c_int
    {
        is_found = match_hall_symbol_db_change_of_basis_loop(
            origin_shift,
            conv_lattice,
            orig_lattice,
            &change_of_basis_rhombo_hex,
            6 as ::core::ffi::c_int,
            hall_number,
            R_CENTER,
            conv_symmetry,
            symprec,
        );
        if is_found != 0 {
            return 1 as ::core::ffi::c_int;
        } else {
            return 0 as ::core::ffi::c_int;
        }
    } else {
        return match_hall_symbol_db_change_of_basis_loop(
            origin_shift,
            conv_lattice,
            orig_lattice,
            &change_of_basis_rhombo,
            6 as ::core::ffi::c_int,
            hall_number,
            PRIMITIVE,
            conv_symmetry,
            symprec,
        );
    };
}
fn match_hall_symbol_db_others(
    origin_shift: &mut [::core::ffi::c_double; 3],
    conv_lattice: &mut [[::core::ffi::c_double; 3]],
    orig_lattice: Option<&[[::core::ffi::c_double; 3]]>,
    hall_number: ::core::ffi::c_int,
    centering: Centering,
    holohedry: Holohedry,
    conv_symmetry: &Symmetry,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    if holohedry as ::core::ffi::c_uint == TRICLI as ::core::ffi::c_int as ::core::ffi::c_uint {
        let lat: [[::core::ffi::c_double; 3]; 3] =
            [conv_lattice[0], conv_lattice[1], conv_lattice[2]];
        return hal_match_hall_symbol_db(
            origin_shift,
            &lat,
            hall_number,
            centering,
            conv_symmetry,
            symprec,
        );
    }
    if holohedry as ::core::ffi::c_uint == TETRA as ::core::ffi::c_int as ::core::ffi::c_uint {
        return match_hall_symbol_db_change_of_basis_loop(
            origin_shift,
            conv_lattice,
            orig_lattice,
            &change_of_basis_C4,
            8 as ::core::ffi::c_int,
            hall_number,
            centering,
            conv_symmetry,
            symprec,
        );
    }
    return match_hall_symbol_db_change_of_basis_loop(
        origin_shift,
        conv_lattice,
        orig_lattice,
        &change_of_basis_C6,
        12 as ::core::ffi::c_int,
        hall_number,
        centering,
        conv_symmetry,
        symprec,
    );
}
fn match_hall_symbol_db_change_of_basis_loop(
    origin_shift: &mut [::core::ffi::c_double; 3],
    conv_lattice: &mut [[::core::ffi::c_double; 3]],
    orig_lattice: Option<&[[::core::ffi::c_double; 3]]>,
    change_of_basis: &[[[::core::ffi::c_double; 3]; 3]],
    num_change_of_basis: ::core::ffi::c_int,
    hall_number: ::core::ffi::c_int,
    centering: Centering,
    conv_symmetry: &Symmetry,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let mut is_found: ::core::ffi::c_int;
    let mut changed_lattice: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut tmat: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut changed_symmetry: Option<Box<Symmetry>>;
    let centering_for_symmetry: Centering;

    if centering as ::core::ffi::c_uint == R_CENTER as ::core::ffi::c_int as ::core::ffi::c_uint {
        centering_for_symmetry = R_CENTER;
    } else {
        centering_for_symmetry = PRIMITIVE;
    }
    if orig_lattice.is_some() {
        if mat_get_determinant_d3(orig_lattice.unwrap()) > symprec {
            for i in 0..num_change_of_basis {
                changed_symmetry = get_conventional_symmetry(
                    &change_of_basis[i as usize],
                    centering_for_symmetry,
                    conv_symmetry,
                );
                if !changed_symmetry.is_none() {
                    mat_multiply_matrix_d3(
                        &mut changed_lattice,
                        conv_lattice,
                        &change_of_basis[i as usize],
                    );
                    if is_equivalent_lattice(
                        &mut tmat,
                        0 as ::core::ffi::c_int,
                        &changed_lattice,
                        orig_lattice.unwrap(),
                        symprec,
                    ) != 0
                    {
                        is_found = hal_match_hall_symbol_db(
                            origin_shift,
                            &changed_lattice,
                            hall_number,
                            centering,
                            changed_symmetry.as_ref().unwrap(),
                            symprec,
                        );
                    } else {
                        is_found = 0 as ::core::ffi::c_int;
                    }
                    drop(changed_symmetry);

                    if is_found != 0 {
                        mat_copy_matrix_d3(conv_lattice, &changed_lattice);
                        return 1 as ::core::ffi::c_int;
                    }
                }
            }
        }
    }
    for i in 0..num_change_of_basis {
        changed_symmetry = get_conventional_symmetry(
            &change_of_basis[i as usize],
            centering_for_symmetry,
            conv_symmetry,
        );
        if !changed_symmetry.is_none() {
            mat_multiply_matrix_d3(
                &mut changed_lattice,
                conv_lattice,
                &change_of_basis[i as usize],
            );
            is_found = hal_match_hall_symbol_db(
                origin_shift,
                &changed_lattice,
                hall_number,
                centering,
                changed_symmetry.as_ref().unwrap(),
                symprec,
            );
            drop(changed_symmetry);

            if is_found != 0 {
                mat_copy_matrix_d3(conv_lattice, &changed_lattice);
                return 1 as ::core::ffi::c_int;
            }
        }
    }
    return 0 as ::core::ffi::c_int;
}
fn get_conventional_symmetry(
    tmat: &[[::core::ffi::c_double; 3]],
    centering: Centering,
    primitive_sym: &Symmetry,
) -> Option<Box<Symmetry>> {
    let multi: ::core::ffi::c_int;
    let size: ::core::ffi::c_int;
    let mut inv_tmat: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut shift: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut symmetry_rot_d3: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut primitive_sym_rot_d3: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut symmetry: Option<Box<Symmetry>>;

    size = primitive_sym.size;
    match centering as ::core::ffi::c_uint {
        3 => {
            symmetry = Symmetry::new(size * 4 as ::core::ffi::c_int);
            if symmetry.is_none() {
                return None;
            }
        }
        8 => {
            symmetry = Symmetry::new(size * 3 as ::core::ffi::c_int);
            if symmetry.is_none() {
                return None;
            }
        }
        2 | 4 | 5 | 6 => {
            symmetry = Symmetry::new(size * 2 as ::core::ffi::c_int);
            if symmetry.is_none() {
                return None;
            }
        }
        _ => {
            symmetry = Symmetry::new(size);
            if symmetry.is_none() {
                return None;
            }
        }
    }
    for i in 0..size {
        mat_cast_matrix_3i_to_3d(&mut primitive_sym_rot_d3, &primitive_sym.rot()[i as usize]);
        mat_get_similar_matrix_d3(
            &mut symmetry_rot_d3,
            &primitive_sym_rot_d3,
            tmat,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        );
        mat_cast_matrix_3d_to_3i(
            &mut symmetry.as_mut().unwrap().rot_mut()[i as usize],
            &symmetry_rot_d3,
        );
        mat_inverse_matrix_d3(
            &mut inv_tmat,
            tmat,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        );
        mat_multiply_matrix_vector_d3(
            &mut symmetry.as_mut().unwrap().trans_mut()[i as usize],
            &inv_tmat,
            &primitive_sym.trans()[i as usize],
        );
    }

    if centering as ::core::ffi::c_uint != PRIMITIVE as ::core::ffi::c_int as ::core::ffi::c_uint {
        multi = get_centering_shifts(&mut shift, centering);
        for i in 0..multi - 1 as ::core::ffi::c_int {
            for j in 0..size {
                let rot_j = symmetry.as_ref().unwrap().rot()[j as usize];
                let trans_j = symmetry.as_ref().unwrap().trans()[j as usize];
                mat_copy_matrix_i3(
                    &mut symmetry.as_mut().unwrap().rot_mut()
                        [((i + 1 as ::core::ffi::c_int) * size + j) as usize],
                    &rot_j,
                );
                for k in 0..3 as ::core::ffi::c_int {
                    symmetry.as_mut().unwrap().trans_mut()
                        [((i + 1 as ::core::ffi::c_int) * size + j) as usize][k as usize] =
                        trans_j[k as usize] + shift[i as usize][k as usize];
                }
            }
        }
    }
    return symmetry;
}
fn get_centering(
    correction_mat: &mut [[::core::ffi::c_double; 3]],
    tmat: &[[::core::ffi::c_int; 3]],
    laue: Laue,
) -> Centering {
    let det: ::core::ffi::c_int;
    let mut trans_corr_mat: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut centering: Centering;
    mat_copy_matrix_d3(correction_mat, &identity);
    det = abs(mat_get_determinant_i3(tmat));

    match det {
        1 => {
            centering = PRIMITIVE;
        }
        2 => {
            centering = get_base_center(tmat);
            if centering as ::core::ffi::c_uint
                == A_FACE as ::core::ffi::c_int as ::core::ffi::c_uint
            {
                if laue as ::core::ffi::c_uint
                    == LAUE2M as ::core::ffi::c_int as ::core::ffi::c_uint
                {
                    mat_copy_matrix_d3(correction_mat, &monocli_a2c);
                } else {
                    mat_copy_matrix_d3(correction_mat, &a2c);
                }
                centering = C_FACE;
            }
            if centering as ::core::ffi::c_uint
                == B_FACE as ::core::ffi::c_int as ::core::ffi::c_uint
            {
                mat_copy_matrix_d3(correction_mat, &b2c);
                centering = C_FACE;
            }
            if laue as ::core::ffi::c_uint == LAUE2M as ::core::ffi::c_int as ::core::ffi::c_uint
                && centering as ::core::ffi::c_uint
                    == BODY as ::core::ffi::c_int as ::core::ffi::c_uint
            {
                mat_copy_matrix_d3(correction_mat, &monocli_i2c);
                centering = C_FACE;
            }
        }
        3 => {
            centering = R_CENTER;
            mat_multiply_matrix_id3(&mut trans_corr_mat, tmat, &rhombo_obverse);
            if mat_is_int_matrix(&trans_corr_mat, INT_PREC) != 0 {
                mat_copy_matrix_d3(correction_mat, &rhombo_obverse);
            }
            mat_multiply_matrix_id3(&mut trans_corr_mat, tmat, &rhomb_reverse);
            if mat_is_int_matrix(&trans_corr_mat, INT_PREC) != 0 {
                mat_copy_matrix_d3(correction_mat, &rhomb_reverse);
            }
        }
        4 => {
            centering = FACE;
        }
        _ => {
            centering = CENTERING_ERROR;
        }
    }
    return centering;
}
fn get_base_center(tmat: &[[::core::ffi::c_int; 3]]) -> Centering {
    let centering: Centering;

    '_end: {
        for i in 0..3 as ::core::ffi::c_int {
            if tmat[i as usize][0 as ::core::ffi::c_int as usize] == 0 as ::core::ffi::c_int
                && tmat[i as usize][1 as ::core::ffi::c_int as usize] == 0 as ::core::ffi::c_int
                && abs(tmat[i as usize][2 as ::core::ffi::c_int as usize])
                    == 1 as ::core::ffi::c_int
            {
                centering = C_FACE;
                break '_end;
            }
        }
        for i in 0..3 as ::core::ffi::c_int {
            if abs(tmat[i as usize][0 as ::core::ffi::c_int as usize]) == 1 as ::core::ffi::c_int
                && tmat[i as usize][1 as ::core::ffi::c_int as usize] == 0 as ::core::ffi::c_int
                && tmat[i as usize][2 as ::core::ffi::c_int as usize] == 0 as ::core::ffi::c_int
            {
                centering = A_FACE;
                break '_end;
            }
        }
        for i in 0..3 as ::core::ffi::c_int {
            if tmat[i as usize][0 as ::core::ffi::c_int as usize] == 0 as ::core::ffi::c_int
                && abs(tmat[i as usize][1 as ::core::ffi::c_int as usize])
                    == 1 as ::core::ffi::c_int
                && tmat[i as usize][2 as ::core::ffi::c_int as usize] == 0 as ::core::ffi::c_int
            {
                centering = B_FACE;
                break '_end;
            }
        }
        if abs(tmat[0 as ::core::ffi::c_int as usize][0 as ::core::ffi::c_int as usize])
            + abs(tmat[0 as ::core::ffi::c_int as usize][1 as ::core::ffi::c_int as usize])
            + abs(tmat[0 as ::core::ffi::c_int as usize][2 as ::core::ffi::c_int as usize])
            == 2 as ::core::ffi::c_int
            && abs(tmat[1 as ::core::ffi::c_int as usize][0 as ::core::ffi::c_int as usize])
                + abs(tmat[1 as ::core::ffi::c_int as usize][1 as ::core::ffi::c_int as usize])
                + abs(tmat[1 as ::core::ffi::c_int as usize][2 as ::core::ffi::c_int as usize])
                == 2 as ::core::ffi::c_int
            && abs(tmat[2 as ::core::ffi::c_int as usize][0 as ::core::ffi::c_int as usize])
                + abs(tmat[2 as ::core::ffi::c_int as usize][1 as ::core::ffi::c_int as usize])
                + abs(tmat[2 as ::core::ffi::c_int as usize][2 as ::core::ffi::c_int as usize])
                == 2 as ::core::ffi::c_int
        {
            centering = BODY;
        } else {
            eprintln!("spglib: No centring was found.");
            return PRIMITIVE;
        }
    }
    return centering;
}
fn get_centering_shifts(
    shift: &mut [[::core::ffi::c_double; 3]],
    centering: Centering,
) -> ::core::ffi::c_int {
    let mut multi: ::core::ffi::c_int;
    multi = 1 as ::core::ffi::c_int;
    for i in 0..3 as ::core::ffi::c_int {
        for j in 0..3 as ::core::ffi::c_int {
            shift[i as usize][j as usize] = 0 as ::core::ffi::c_int as ::core::ffi::c_double;
        }
    }
    if centering as ::core::ffi::c_uint != PRIMITIVE as ::core::ffi::c_int as ::core::ffi::c_uint {
        if centering as ::core::ffi::c_uint != FACE as ::core::ffi::c_int as ::core::ffi::c_uint
            && centering as ::core::ffi::c_uint
                != R_CENTER as ::core::ffi::c_int as ::core::ffi::c_uint
        {
            for i in 0..3 as ::core::ffi::c_int {
                shift[0 as ::core::ffi::c_int as usize][i as usize] = 0.5f64;
            }
            if centering as ::core::ffi::c_uint
                == A_FACE as ::core::ffi::c_int as ::core::ffi::c_uint
            {
                shift[0 as ::core::ffi::c_int as usize][0 as ::core::ffi::c_int as usize] =
                    0 as ::core::ffi::c_int as ::core::ffi::c_double;
            }
            if centering as ::core::ffi::c_uint
                == B_FACE as ::core::ffi::c_int as ::core::ffi::c_uint
            {
                shift[0 as ::core::ffi::c_int as usize][1 as ::core::ffi::c_int as usize] =
                    0 as ::core::ffi::c_int as ::core::ffi::c_double;
            }
            if centering as ::core::ffi::c_uint
                == C_FACE as ::core::ffi::c_int as ::core::ffi::c_uint
            {
                shift[0 as ::core::ffi::c_int as usize][2 as ::core::ffi::c_int as usize] =
                    0 as ::core::ffi::c_int as ::core::ffi::c_double;
            }
            multi = 2 as ::core::ffi::c_int;
        }
        if centering as ::core::ffi::c_uint == R_CENTER as ::core::ffi::c_int as ::core::ffi::c_uint
        {
            shift[0 as ::core::ffi::c_int as usize][0 as ::core::ffi::c_int as usize] =
                2.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double;
            shift[0 as ::core::ffi::c_int as usize][1 as ::core::ffi::c_int as usize] =
                1.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double;
            shift[0 as ::core::ffi::c_int as usize][2 as ::core::ffi::c_int as usize] =
                1.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double;
            shift[1 as ::core::ffi::c_int as usize][0 as ::core::ffi::c_int as usize] =
                1.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double;
            shift[1 as ::core::ffi::c_int as usize][1 as ::core::ffi::c_int as usize] =
                2.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double;
            shift[1 as ::core::ffi::c_int as usize][2 as ::core::ffi::c_int as usize] =
                2.0f64 / 3 as ::core::ffi::c_int as ::core::ffi::c_double;
            multi = 3 as ::core::ffi::c_int;
        }
        if centering as ::core::ffi::c_uint == FACE as ::core::ffi::c_int as ::core::ffi::c_uint {
            shift[0 as ::core::ffi::c_int as usize][0 as ::core::ffi::c_int as usize] =
                0 as ::core::ffi::c_int as ::core::ffi::c_double;
            shift[0 as ::core::ffi::c_int as usize][1 as ::core::ffi::c_int as usize] = 0.5f64;
            shift[0 as ::core::ffi::c_int as usize][2 as ::core::ffi::c_int as usize] = 0.5f64;
            shift[1 as ::core::ffi::c_int as usize][0 as ::core::ffi::c_int as usize] = 0.5f64;
            shift[1 as ::core::ffi::c_int as usize][1 as ::core::ffi::c_int as usize] =
                0 as ::core::ffi::c_int as ::core::ffi::c_double;
            shift[1 as ::core::ffi::c_int as usize][2 as ::core::ffi::c_int as usize] = 0.5f64;
            shift[2 as ::core::ffi::c_int as usize][0 as ::core::ffi::c_int as usize] = 0.5f64;
            shift[2 as ::core::ffi::c_int as usize][1 as ::core::ffi::c_int as usize] = 0.5f64;
            shift[2 as ::core::ffi::c_int as usize][2 as ::core::ffi::c_int as usize] =
                0 as ::core::ffi::c_int as ::core::ffi::c_double;
            multi = 4 as ::core::ffi::c_int;
        }
    }
    return multi;
}
fn is_equivalent_lattice(
    tmat: &mut [[::core::ffi::c_double; 3]],
    mode: ::core::ffi::c_int,
    lattice: &[[::core::ffi::c_double; 3]],
    orig_lattice: &[[::core::ffi::c_double; 3]],
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let mut inv_lat: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut tmat_abs: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut metric: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut orig_metric: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut tmat_int: [[::core::ffi::c_int; 3]; 3] = [[0; 3]; 3];
    if mat_Dabs(mat_get_determinant_d3(lattice) - mat_get_determinant_d3(orig_lattice)) <= symprec {
        if mat_inverse_matrix_d3(&mut inv_lat, lattice, symprec) != 0 {
            mat_multiply_matrix_d3(tmat, &inv_lat, orig_lattice);
            match mode {
                0 => {
                    if mat_check_identity_matrix_d3(&identity, tmat, symprec) != 0 {
                        return 1 as ::core::ffi::c_int;
                    }
                }
                1 => {
                    for i in 0..3 as ::core::ffi::c_int {
                        for j in 0..3 as ::core::ffi::c_int {
                            tmat_abs[i as usize][j as usize] =
                                mat_Dabs(tmat[i as usize][j as usize]);
                        }
                    }
                    if mat_check_identity_matrix_d3(&identity, &tmat_abs, symprec) != 0 {
                        return 1 as ::core::ffi::c_int;
                    }
                }
                2 => {
                    mat_cast_matrix_3d_to_3i(&mut tmat_int, tmat);
                    if mat_check_identity_matrix_id3(&tmat_int, tmat, symprec) != 0 {
                        if mat_get_determinant_i3(&tmat_int) == 1 as ::core::ffi::c_int {
                            mat_get_metric(&mut orig_metric, orig_lattice);
                            mat_get_metric(&mut metric, lattice);
                            if mat_check_identity_matrix_d3(&orig_metric, &metric, symprec) != 0 {
                                return 1 as ::core::ffi::c_int;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    return 0 as ::core::ffi::c_int;
}
