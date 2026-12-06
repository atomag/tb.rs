use crate::ffi::*;
use crate::src::mathfunc::{
    mat_add_matrix_i3, mat_check_identity_matrix_i3, mat_copy_matrix_i3, mat_get_determinant_i3,
    mat_get_trace_i3, mat_multiply_matrix_i3, mat_multiply_matrix_vector_i3, mat_norm_squared_i3,
};

use crate::src::types::{
    Holohedry, Laue, PointSymmetry, Pointgroup, CUBIC, HEXA, HOLOHEDRY_NONE, LAUE1, LAUE2M, LAUE3,
    LAUE3M, LAUE4M, LAUE4MMM, LAUE6M, LAUE6MMM, LAUEM3, LAUEM3M, LAUEMMM, LAUE_NONE, MONOCLI,
    ORTHO, TETRA, TRICLI, TRIGO,
};
#[derive(Copy, Clone)]
#[repr(C)]
pub struct PointgroupType {
    pub table: [c_int; 10],
    pub symbol: [c_char; 6],
    pub schoenflies: [c_char; 4],
    pub holohedry: Holohedry,
    pub laue: Laue,
}
pub const NUM_ROT_AXES: c_int = 73 as c_int;
static pointgroup_data: [PointgroupType; 33] = [
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int,
            0 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"     \0"),
        schoenflies: crate::src::c_chars(*b"   \0"),
        holohedry: HOLOHEDRY_NONE,
        laue: LAUE_NONE,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 1 as c_int, 0 as c_int,
            0 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"1    \0"),
        schoenflies: crate::src::c_chars(*b"C1 \0"),
        holohedry: TRICLI,
        laue: LAUE1,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 1 as c_int, 1 as c_int, 0 as c_int,
            0 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"-1   \0"),
        schoenflies: crate::src::c_chars(*b"Ci \0"),
        holohedry: TRICLI,
        laue: LAUE1,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 1 as c_int, 1 as c_int,
            0 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"2    \0"),
        schoenflies: crate::src::c_chars(*b"C2 \0"),
        holohedry: MONOCLI,
        laue: LAUE2M,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 0 as c_int, 1 as c_int, 0 as c_int, 1 as c_int, 0 as c_int,
            0 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"m    \0"),
        schoenflies: crate::src::c_chars(*b"Cs \0"),
        holohedry: MONOCLI,
        laue: LAUE2M,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 0 as c_int, 1 as c_int, 1 as c_int, 1 as c_int, 1 as c_int,
            0 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"2/m  \0"),
        schoenflies: crate::src::c_chars(*b"C2h\0"),
        holohedry: MONOCLI,
        laue: LAUE2M,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 1 as c_int, 3 as c_int,
            0 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"222  \0"),
        schoenflies: crate::src::c_chars(*b"D2 \0"),
        holohedry: ORTHO,
        laue: LAUEMMM,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 0 as c_int, 2 as c_int, 0 as c_int, 1 as c_int, 1 as c_int,
            0 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"mm2  \0"),
        schoenflies: crate::src::c_chars(*b"C2v\0"),
        holohedry: ORTHO,
        laue: LAUEMMM,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 0 as c_int, 3 as c_int, 1 as c_int, 1 as c_int, 3 as c_int,
            0 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"mmm  \0"),
        schoenflies: crate::src::c_chars(*b"D2h\0"),
        holohedry: ORTHO,
        laue: LAUEMMM,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 1 as c_int, 1 as c_int,
            0 as c_int, 2 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"4    \0"),
        schoenflies: crate::src::c_chars(*b"C4 \0"),
        holohedry: TETRA,
        laue: LAUE4M,
    },
    PointgroupType {
        table: [
            0 as c_int, 2 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 1 as c_int, 1 as c_int,
            0 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"-4   \0"),
        schoenflies: crate::src::c_chars(*b"S4 \0"),
        holohedry: TETRA,
        laue: LAUE4M,
    },
    PointgroupType {
        table: [
            0 as c_int, 2 as c_int, 0 as c_int, 1 as c_int, 1 as c_int, 1 as c_int, 1 as c_int,
            0 as c_int, 2 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"4/m  \0"),
        schoenflies: crate::src::c_chars(*b"C4h\0"),
        holohedry: TETRA,
        laue: LAUE4M,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 1 as c_int, 5 as c_int,
            0 as c_int, 2 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"422  \0"),
        schoenflies: crate::src::c_chars(*b"D4 \0"),
        holohedry: TETRA,
        laue: LAUE4MMM,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 0 as c_int, 4 as c_int, 0 as c_int, 1 as c_int, 1 as c_int,
            0 as c_int, 2 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"4mm  \0"),
        schoenflies: crate::src::c_chars(*b"C4v\0"),
        holohedry: TETRA,
        laue: LAUE4MMM,
    },
    PointgroupType {
        table: [
            0 as c_int, 2 as c_int, 0 as c_int, 2 as c_int, 0 as c_int, 1 as c_int, 3 as c_int,
            0 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"-42m \0"),
        schoenflies: crate::src::c_chars(*b"D2d\0"),
        holohedry: TETRA,
        laue: LAUE4MMM,
    },
    PointgroupType {
        table: [
            0 as c_int, 2 as c_int, 0 as c_int, 5 as c_int, 1 as c_int, 1 as c_int, 5 as c_int,
            0 as c_int, 2 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"4/mmm\0"),
        schoenflies: crate::src::c_chars(*b"D4h\0"),
        holohedry: TETRA,
        laue: LAUE4MMM,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 1 as c_int, 0 as c_int,
            2 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"3    \0"),
        schoenflies: crate::src::c_chars(*b"C3 \0"),
        holohedry: TRIGO,
        laue: LAUE3,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 2 as c_int, 0 as c_int, 1 as c_int, 1 as c_int, 0 as c_int,
            2 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"-3   \0"),
        schoenflies: crate::src::c_chars(*b"C3i\0"),
        holohedry: TRIGO,
        laue: LAUE3,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 1 as c_int, 3 as c_int,
            2 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"32   \0"),
        schoenflies: crate::src::c_chars(*b"D3 \0"),
        holohedry: TRIGO,
        laue: LAUE3M,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 0 as c_int, 3 as c_int, 0 as c_int, 1 as c_int, 0 as c_int,
            2 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"3m   \0"),
        schoenflies: crate::src::c_chars(*b"C3v\0"),
        holohedry: TRIGO,
        laue: LAUE3M,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 2 as c_int, 3 as c_int, 1 as c_int, 1 as c_int, 3 as c_int,
            2 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"-3m  \0"),
        schoenflies: crate::src::c_chars(*b"D3d\0"),
        holohedry: TRIGO,
        laue: LAUE3M,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 1 as c_int, 1 as c_int,
            2 as c_int, 0 as c_int, 2 as c_int,
        ],
        symbol: crate::src::c_chars(*b"6    \0"),
        schoenflies: crate::src::c_chars(*b"C6 \0"),
        holohedry: HEXA,
        laue: LAUE6M,
    },
    PointgroupType {
        table: [
            2 as c_int, 0 as c_int, 0 as c_int, 1 as c_int, 0 as c_int, 1 as c_int, 0 as c_int,
            2 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"-6   \0"),
        schoenflies: crate::src::c_chars(*b"C3h\0"),
        holohedry: HEXA,
        laue: LAUE6M,
    },
    PointgroupType {
        table: [
            2 as c_int, 0 as c_int, 2 as c_int, 1 as c_int, 1 as c_int, 1 as c_int, 1 as c_int,
            2 as c_int, 0 as c_int, 2 as c_int,
        ],
        symbol: crate::src::c_chars(*b"6/m  \0"),
        schoenflies: crate::src::c_chars(*b"C6h\0"),
        holohedry: HEXA,
        laue: LAUE6M,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 1 as c_int, 7 as c_int,
            2 as c_int, 0 as c_int, 2 as c_int,
        ],
        symbol: crate::src::c_chars(*b"622  \0"),
        schoenflies: crate::src::c_chars(*b"D6 \0"),
        holohedry: HEXA,
        laue: LAUE6MMM,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 0 as c_int, 6 as c_int, 0 as c_int, 1 as c_int, 1 as c_int,
            2 as c_int, 0 as c_int, 2 as c_int,
        ],
        symbol: crate::src::c_chars(*b"6mm  \0"),
        schoenflies: crate::src::c_chars(*b"C6v\0"),
        holohedry: HEXA,
        laue: LAUE6MMM,
    },
    PointgroupType {
        table: [
            2 as c_int, 0 as c_int, 0 as c_int, 4 as c_int, 0 as c_int, 1 as c_int, 3 as c_int,
            2 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"-6m2 \0"),
        schoenflies: crate::src::c_chars(*b"D3h\0"),
        holohedry: HEXA,
        laue: LAUE6MMM,
    },
    PointgroupType {
        table: [
            2 as c_int, 0 as c_int, 2 as c_int, 7 as c_int, 1 as c_int, 1 as c_int, 7 as c_int,
            2 as c_int, 0 as c_int, 2 as c_int,
        ],
        symbol: crate::src::c_chars(*b"6/mmm\0"),
        schoenflies: crate::src::c_chars(*b"D6h\0"),
        holohedry: HEXA,
        laue: LAUE6MMM,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 1 as c_int, 3 as c_int,
            8 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"23   \0"),
        schoenflies: crate::src::c_chars(*b"T  \0"),
        holohedry: CUBIC,
        laue: LAUEM3,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 8 as c_int, 3 as c_int, 1 as c_int, 1 as c_int, 3 as c_int,
            8 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"m-3  \0"),
        schoenflies: crate::src::c_chars(*b"Th \0"),
        holohedry: CUBIC,
        laue: LAUEM3,
    },
    PointgroupType {
        table: [
            0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int, 1 as c_int, 9 as c_int,
            8 as c_int, 6 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"432  \0"),
        schoenflies: crate::src::c_chars(*b"O  \0"),
        holohedry: CUBIC,
        laue: LAUEM3M,
    },
    PointgroupType {
        table: [
            0 as c_int, 6 as c_int, 0 as c_int, 6 as c_int, 0 as c_int, 1 as c_int, 3 as c_int,
            8 as c_int, 0 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"-43m \0"),
        schoenflies: crate::src::c_chars(*b"Td \0"),
        holohedry: CUBIC,
        laue: LAUEM3M,
    },
    PointgroupType {
        table: [
            0 as c_int, 6 as c_int, 8 as c_int, 9 as c_int, 1 as c_int, 1 as c_int, 9 as c_int,
            8 as c_int, 6 as c_int, 0 as c_int,
        ],
        symbol: crate::src::c_chars(*b"m-3m \0"),
        schoenflies: crate::src::c_chars(*b"Oh \0"),
        holohedry: CUBIC,
        laue: LAUEM3M,
    },
];
static identity: [[c_int; 3]; 3] = [
    [1 as c_int, 0 as c_int, 0 as c_int],
    [0 as c_int, 1 as c_int, 0 as c_int],
    [0 as c_int, 0 as c_int, 1 as c_int],
];
static inversion: [[c_int; 3]; 3] = [
    [-1 as c_int, 0 as c_int, 0 as c_int],
    [0 as c_int, -1 as c_int, 0 as c_int],
    [0 as c_int, 0 as c_int, -1 as c_int],
];
static rot_axes: [[c_int; 3]; 73] = [
    [1 as c_int, 0 as c_int, 0 as c_int],
    [0 as c_int, 1 as c_int, 0 as c_int],
    [0 as c_int, 0 as c_int, 1 as c_int],
    [0 as c_int, 1 as c_int, 1 as c_int],
    [1 as c_int, 0 as c_int, 1 as c_int],
    [1 as c_int, 1 as c_int, 0 as c_int],
    [0 as c_int, 1 as c_int, -1 as c_int],
    [-1 as c_int, 0 as c_int, 1 as c_int],
    [1 as c_int, -1 as c_int, 0 as c_int],
    [1 as c_int, 1 as c_int, 1 as c_int],
    [-1 as c_int, 1 as c_int, 1 as c_int],
    [1 as c_int, -1 as c_int, 1 as c_int],
    [1 as c_int, 1 as c_int, -1 as c_int],
    [0 as c_int, 1 as c_int, 2 as c_int],
    [2 as c_int, 0 as c_int, 1 as c_int],
    [1 as c_int, 2 as c_int, 0 as c_int],
    [0 as c_int, 2 as c_int, 1 as c_int],
    [1 as c_int, 0 as c_int, 2 as c_int],
    [2 as c_int, 1 as c_int, 0 as c_int],
    [0 as c_int, -1 as c_int, 2 as c_int],
    [2 as c_int, 0 as c_int, -1 as c_int],
    [-1 as c_int, 2 as c_int, 0 as c_int],
    [0 as c_int, -2 as c_int, 1 as c_int],
    [1 as c_int, 0 as c_int, -2 as c_int],
    [-2 as c_int, 1 as c_int, 0 as c_int],
    [2 as c_int, 1 as c_int, 1 as c_int],
    [1 as c_int, 2 as c_int, 1 as c_int],
    [1 as c_int, 1 as c_int, 2 as c_int],
    [2 as c_int, -1 as c_int, -1 as c_int],
    [-1 as c_int, 2 as c_int, -1 as c_int],
    [-1 as c_int, -1 as c_int, 2 as c_int],
    [2 as c_int, 1 as c_int, -1 as c_int],
    [-1 as c_int, 2 as c_int, 1 as c_int],
    [1 as c_int, -1 as c_int, 2 as c_int],
    [2 as c_int, -1 as c_int, 1 as c_int],
    [1 as c_int, 2 as c_int, -1 as c_int],
    [-1 as c_int, 1 as c_int, 2 as c_int],
    [3 as c_int, 1 as c_int, 2 as c_int],
    [2 as c_int, 3 as c_int, 1 as c_int],
    [1 as c_int, 2 as c_int, 3 as c_int],
    [3 as c_int, 2 as c_int, 1 as c_int],
    [1 as c_int, 3 as c_int, 2 as c_int],
    [2 as c_int, 1 as c_int, 3 as c_int],
    [3 as c_int, -1 as c_int, 2 as c_int],
    [2 as c_int, 3 as c_int, -1 as c_int],
    [-1 as c_int, 2 as c_int, 3 as c_int],
    [3 as c_int, -2 as c_int, 1 as c_int],
    [1 as c_int, 3 as c_int, -2 as c_int],
    [-2 as c_int, 1 as c_int, 3 as c_int],
    [3 as c_int, -1 as c_int, -2 as c_int],
    [-2 as c_int, 3 as c_int, -1 as c_int],
    [-1 as c_int, -2 as c_int, 3 as c_int],
    [3 as c_int, -2 as c_int, -1 as c_int],
    [-1 as c_int, 3 as c_int, -2 as c_int],
    [-2 as c_int, -1 as c_int, 3 as c_int],
    [3 as c_int, 1 as c_int, -2 as c_int],
    [-2 as c_int, 3 as c_int, 1 as c_int],
    [1 as c_int, -2 as c_int, 3 as c_int],
    [3 as c_int, 2 as c_int, -1 as c_int],
    [-1 as c_int, 3 as c_int, 2 as c_int],
    [2 as c_int, -1 as c_int, 3 as c_int],
    [1 as c_int, 1 as c_int, 3 as c_int],
    [-1 as c_int, 1 as c_int, 3 as c_int],
    [1 as c_int, -1 as c_int, 3 as c_int],
    [-1 as c_int, -1 as c_int, 3 as c_int],
    [1 as c_int, 3 as c_int, 1 as c_int],
    [-1 as c_int, 3 as c_int, 1 as c_int],
    [1 as c_int, 3 as c_int, -1 as c_int],
    [-1 as c_int, 3 as c_int, -1 as c_int],
    [3 as c_int, 1 as c_int, 1 as c_int],
    [3 as c_int, 1 as c_int, -1 as c_int],
    [3 as c_int, -1 as c_int, 1 as c_int],
    [3 as c_int, -1 as c_int, -1 as c_int],
];
pub(crate) fn ptg_get_transformation_matrix(
    transform_mat: &mut [[c_int; 3]],
    rotations: &[[[c_int; 3]; 3]],
    num_rotations: c_int,
    aperiodic_axis: c_int,
) -> Pointgroup {
    let pg_num: c_int;
    let mut axes: [c_int; 3] = [0; 3];
    let pointsym: PointSymmetry;
    let mut pointgroup: Pointgroup = Pointgroup {
        number: 0,
        symbol: [0; 6],
        schoenflies: [0; 4],
        holohedry: HOLOHEDRY_NONE,
        laue: LAUE_NONE,
    };

    for i in 0..(3 as c_int) {
        for j in 0..(3 as c_int) {
            transform_mat[i as usize][j as usize] = 0 as c_int;
        }
    }
    pg_num = get_pointgroup_number_by_rotations(rotations, num_rotations);
    if pg_num > 0 as c_int && (aperiodic_axis == -1 as c_int || pg_num < 28 as c_int) {
        pointgroup = ptg_get_pointgroup(pg_num);
        pointsym = ptg_get_pointsymmetry(rotations, num_rotations);
        get_axes(&mut axes, pointgroup.laue, &pointsym, aperiodic_axis);
        set_transformation_matrix(transform_mat, &axes);
    } else {
        eprintln!("spglib: No point group was found");
        pointgroup.number = 0 as c_int;
    }
    return pointgroup;
}
pub(crate) fn ptg_get_pointgroup(pointgroup_number: c_int) -> Pointgroup {
    let mut pointgroup: Pointgroup = Pointgroup {
        number: 0,
        symbol: [0; 6],
        schoenflies: [0; 4],
        holohedry: HOLOHEDRY_NONE,
        laue: LAUE_NONE,
    };
    let pointgroup_type: PointgroupType;
    pointgroup.number = pointgroup_number;
    pointgroup_type = pointgroup_data[pointgroup_number as usize];
    pointgroup.symbol = pointgroup_type.symbol;
    pointgroup.schoenflies = pointgroup_type.schoenflies;
    for i in 0..(5 as c_int) {
        if pointgroup.symbol[i as usize] as c_int == ' ' as c_int {
            pointgroup.symbol[i as usize] = '\0' as c_char;
        }
    }
    for i in 0..(3 as c_int) {
        if pointgroup.schoenflies[i as usize] as c_int == ' ' as c_int {
            pointgroup.schoenflies[i as usize] = '\0' as c_char;
        }
    }
    pointgroup.holohedry = pointgroup_type.holohedry;
    pointgroup.laue = pointgroup_type.laue;

    return pointgroup;
}
pub(crate) fn ptg_get_pointsymmetry(
    rotations: &[[[c_int; 3]; 3]],
    num_rotations: c_int,
) -> PointSymmetry {
    let mut pointsym: PointSymmetry = PointSymmetry {
        rot: [[[0; 3]; 3]; 48],
        size: 0,
    };
    pointsym.size = 0 as c_int;
    for i in 0..num_rotations {
        let mut is_unique: c_int = 1 as c_int;
        for j in 0..pointsym.size {
            if mat_check_identity_matrix_i3(&rotations[i as usize], &pointsym.rot[j as usize]) != 0
            {
                is_unique = 0 as c_int;
                break;
            }
        }
        if is_unique != 0 {
            mat_copy_matrix_i3(
                &mut pointsym.rot[pointsym.size as usize],
                &rotations[i as usize],
            );
            pointsym.size += 1;
        }
    }
    return pointsym;
}
fn get_pointgroup_number_by_rotations(
    rotations: &[[[c_int; 3]; 3]],
    num_rotations: c_int,
) -> c_int {
    let pointsym: PointSymmetry;
    pointsym = ptg_get_pointsymmetry(rotations, num_rotations);
    return get_pointgroup_number(&pointsym);
}
fn get_pointgroup_number(pointsym: &PointSymmetry) -> c_int {
    let mut pg_num: c_int;
    let mut counter: c_int;
    let mut table: [c_int; 10] = [0; 10];
    let mut pointgroup_type: PointgroupType;

    pg_num = 0 as c_int;
    if get_pointgroup_class_table(&mut table, pointsym) != 0 {
        for i in 1..33 as c_int {
            counter = 0 as c_int;
            pointgroup_type = pointgroup_data[i as usize];
            for j in 0..(10 as c_int) {
                if pointgroup_type.table[j as usize] == table[j as usize] {
                    counter += 1;
                }
            }
            if counter == 10 as c_int {
                pg_num = i;
                break;
            }
        }
    }

    return pg_num;
}
fn get_pointgroup_class_table(table: &mut [c_int], pointsym: &PointSymmetry) -> c_int {
    let mut rot_type: c_int;
    for i in 0..(10 as c_int) {
        table[i as usize] = 0 as c_int;
    }
    '_err: {
        for i in 0..pointsym.size {
            rot_type = get_rotation_type(&pointsym.rot[i as usize]);
            if rot_type == -1 as c_int {
                break '_err;
            }
            table[rot_type as usize] += 1;
        }
        return 1 as c_int;
    }
    eprintln!("spglib: No point group symbol found");
    return 0 as c_int;
}
fn get_rotation_type(rot: &[[c_int; 3]]) -> c_int {
    let rot_type: c_int;
    if mat_get_determinant_i3(rot) == -1 as c_int {
        match mat_get_trace_i3(rot) {
            -2 => {
                rot_type = 0 as c_int;
            }
            -1 => {
                rot_type = 1 as c_int;
            }
            0 => {
                rot_type = 2 as c_int;
            }
            1 => {
                rot_type = 3 as c_int;
            }
            -3 => {
                rot_type = 4 as c_int;
            }
            _ => {
                rot_type = -1 as c_int;
            }
        }
    } else {
        match mat_get_trace_i3(rot) {
            3 => {
                rot_type = 5 as c_int;
            }
            -1 => {
                rot_type = 6 as c_int;
            }
            0 => {
                rot_type = 7 as c_int;
            }
            1 => {
                rot_type = 8 as c_int;
            }
            2 => {
                rot_type = 9 as c_int;
            }
            _ => {
                rot_type = -1 as c_int;
            }
        }
    }
    return rot_type;
}
fn get_axes(
    axes: &mut [c_int],
    laue: Laue,
    pointsym: &PointSymmetry,
    aperiodic_axis: c_int,
) -> c_int {
    match laue as c_uint {
        1 => {
            axes[0 as c_int as usize] = 0 as c_int;
            axes[1 as c_int as usize] = 1 as c_int;
            axes[2 as c_int as usize] = 2 as c_int;
        }
        2 => {
            if aperiodic_axis == -1 as c_int {
                laue2m(axes, pointsym);
            } else {
                layer_laue2m(axes, pointsym, aperiodic_axis);
            }
        }
        3 => {
            lauennn(axes, pointsym, 2 as c_int, aperiodic_axis);
        }
        4 => {
            laue_one_axis(axes, pointsym, 4 as c_int);
        }
        5 => {
            laue_one_axis(axes, pointsym, 4 as c_int);
        }
        6 => {
            laue_one_axis(axes, pointsym, 3 as c_int);
        }
        7 => {
            laue_one_axis(axes, pointsym, 3 as c_int);
        }
        8 => {
            laue_one_axis(axes, pointsym, 3 as c_int);
        }
        9 => {
            laue_one_axis(axes, pointsym, 3 as c_int);
        }
        10 => {
            lauennn(axes, pointsym, 2 as c_int, -1 as c_int);
        }
        11 => {
            lauennn(axes, pointsym, 4 as c_int, -1 as c_int);
        }
        _ => {}
    }
    return 1 as c_int;
}
fn laue2m(axes: &mut [c_int], pointsym: &PointSymmetry) -> c_int {
    let num_ortho_axis: c_int;
    let mut norm: c_int;
    let mut min_norm: c_int;
    let mut is_found: c_int;
    let mut prop_rot: [[c_int; 3]; 3] = [[0; 3]; 3];
    let mut ortho_axes: [c_int; 73] = [0; 73];
    for i in 0..pointsym.size {
        get_proper_rotation(&mut prop_rot, &pointsym.rot[i as usize]);
        if !(mat_get_trace_i3(&prop_rot) == -1 as c_int) {
            continue;
        }
        axes[1 as c_int as usize] = get_rotation_axis(&prop_rot);
        break;
    }
    num_ortho_axis = get_orthogonal_axis(&mut ortho_axes, &prop_rot, 2 as c_int);
    if num_ortho_axis != 0 {
        min_norm = 8 as c_int;
        is_found = 0 as c_int;
        for i in 0..(num_ortho_axis) {
            norm = mat_norm_squared_i3(&rot_axes[ortho_axes[i as usize] as usize]);
            if norm < min_norm {
                min_norm = norm;
                axes[0 as c_int as usize] = ortho_axes[i as usize];
                is_found = 1 as c_int;
            }
        }
        if is_found != 0 {
            min_norm = 8 as c_int;
            is_found = 0 as c_int;
            for i in 0..(num_ortho_axis) {
                norm = mat_norm_squared_i3(&rot_axes[ortho_axes[i as usize] as usize]);
                if norm < min_norm && ortho_axes[i as usize] != axes[0 as c_int as usize] {
                    min_norm = norm;
                    axes[2 as c_int as usize] = ortho_axes[i as usize];
                    is_found = 1 as c_int;
                }
            }
            if is_found != 0 {
                return 1 as c_int;
            }
        }
    }
    return 0 as c_int;
}
fn layer_laue2m(axes: &mut [c_int], pointsym: &PointSymmetry, aperiodic_axis: c_int) -> c_int {
    let num_ortho_axis: c_int;
    let mut norm: c_int;
    let mut min_norm: c_int;
    let mut is_found: c_int;
    let mut prop_rot: [[c_int; 3]; 3] = [[0; 3]; 3];
    let mut ortho_axes: [c_int; 73] = [0; 73];
    for i in 0..pointsym.size {
        get_proper_rotation(&mut prop_rot, &pointsym.rot[i as usize]);
        if !(mat_get_trace_i3(&prop_rot) == -1 as c_int) {
            continue;
        }
        axes[0 as c_int as usize] = get_rotation_axis(&prop_rot);
        break;
    }
    num_ortho_axis = get_orthogonal_axis(&mut ortho_axes, &prop_rot, 2 as c_int);
    '_err: {
        if num_ortho_axis != 0 {
            if rot_axes[axes[0 as c_int as usize] as usize][aperiodic_axis as usize] == 1 as c_int
                || rot_axes[axes[0 as c_int as usize] as usize][aperiodic_axis as usize]
                    == -1 as c_int
            {
                min_norm = 8 as c_int;
                is_found = 0 as c_int;
                for i in 0..(num_ortho_axis) {
                    norm = mat_norm_squared_i3(&rot_axes[ortho_axes[i as usize] as usize]);
                    if norm < min_norm {
                        min_norm = norm;
                        axes[1 as c_int as usize] = ortho_axes[i as usize];
                        is_found = 1 as c_int;
                    }
                }
                if is_found == 0 {
                    break '_err;
                } else {
                    min_norm = 8 as c_int;
                    is_found = 0 as c_int;
                    for i in 0..(num_ortho_axis) {
                        norm = mat_norm_squared_i3(&rot_axes[ortho_axes[i as usize] as usize]);
                        if norm < min_norm && ortho_axes[i as usize] != axes[1 as c_int as usize] {
                            min_norm = norm;
                            axes[2 as c_int as usize] = ortho_axes[i as usize];
                            is_found = 1 as c_int;
                        }
                    }
                    if is_found == 0 {
                        break '_err;
                    }
                }
            } else if rot_axes[axes[0 as c_int as usize] as usize][aperiodic_axis as usize]
                == 0 as c_int
            {
                min_norm = 8 as c_int;
                is_found = 0 as c_int;
                for i in 0..(num_ortho_axis) {
                    if rot_axes[ortho_axes[i as usize] as usize][aperiodic_axis as usize]
                        == 0 as c_int
                    {
                        norm = mat_norm_squared_i3(&rot_axes[ortho_axes[i as usize] as usize]);
                        if norm < min_norm {
                            min_norm = norm;
                            axes[1 as c_int as usize] = ortho_axes[i as usize];
                            is_found = 1 as c_int;
                        }
                    }
                }
                if is_found == 0 {
                    break '_err;
                } else {
                    min_norm = 8 as c_int;
                    is_found = 0 as c_int;
                    for i in 0..(num_ortho_axis) {
                        if rot_axes[ortho_axes[i as usize] as usize][aperiodic_axis as usize]
                            == 1 as c_int
                            || rot_axes[ortho_axes[i as usize] as usize][aperiodic_axis as usize]
                                == -1 as c_int
                        {
                            norm = mat_norm_squared_i3(&rot_axes[ortho_axes[i as usize] as usize]);
                            if norm < min_norm {
                                min_norm = norm;
                                axes[2 as c_int as usize] = ortho_axes[i as usize];
                                is_found = 1 as c_int;
                            }
                        }
                    }
                    if is_found == 0 {
                        break '_err;
                    }
                }
            } else {
                break '_err;
            }
            return 1 as c_int;
        }
    }
    return 0 as c_int;
}
fn laue_one_axis(axes: &mut [c_int], pointsym: &PointSymmetry, rot_order: c_int) -> c_int {
    let num_ortho_axis: c_int;
    let mut det: c_int;
    let mut is_found: c_int;
    let tmpval: c_int;
    let mut axis_vec: [c_int; 3] = [0; 3];
    let mut tmp_axes: [c_int; 3] = [0; 3];
    let mut prop_rot: [[c_int; 3]; 3] = [[0; 3]; 3];
    let mut t_mat: [[c_int; 3]; 3] = [[0; 3]; 3];
    let mut ortho_axes: [c_int; 73] = [0; 73];

    for i in 0..pointsym.size {
        get_proper_rotation(&mut prop_rot, &pointsym.rot[i as usize]);
        if rot_order == 4 as c_int {
            if mat_get_trace_i3(&prop_rot) == 1 as c_int {
                axes[2 as c_int as usize] = get_rotation_axis(&prop_rot);
                break;
            }
        }
        if rot_order == 3 as c_int {
            if mat_get_trace_i3(&prop_rot) == 0 as c_int {
                axes[2 as c_int as usize] = get_rotation_axis(&prop_rot);
                break;
            }
        }
    }
    num_ortho_axis = get_orthogonal_axis(&mut ortho_axes, &prop_rot, rot_order);
    '_err: {
        if num_ortho_axis != 0 {
            tmp_axes[1 as c_int as usize] = -1 as c_int;
            tmp_axes[2 as c_int as usize] = axes[2 as c_int as usize];
            let mut found: c_int = 0 as c_int;
            for i in 0..num_ortho_axis {
                is_found = 0 as c_int;
                tmp_axes[0 as c_int as usize] = ortho_axes[i as usize];
                mat_multiply_matrix_vector_i3(
                    &mut axis_vec,
                    &prop_rot,
                    &rot_axes[tmp_axes[0 as c_int as usize] as usize],
                );
                for j in 0..num_ortho_axis {
                    is_found = is_exist_axis(&axis_vec, ortho_axes[j as usize]);
                    if is_found == 1 as c_int {
                        tmp_axes[1 as c_int as usize] = ortho_axes[j as usize];
                        break;
                    } else if is_found == -1 as c_int {
                        tmp_axes[1 as c_int as usize] = ortho_axes[j as usize] + NUM_ROT_AXES;
                        break;
                    }
                }
                if is_found != 0 {
                    set_transformation_matrix(&mut t_mat, &tmp_axes);
                    det = mat_get_determinant_i3(&t_mat).abs();
                    if det < 4 as c_int {
                        axes[0 as c_int as usize] = tmp_axes[0 as c_int as usize];
                        axes[1 as c_int as usize] = tmp_axes[1 as c_int as usize];
                        found = 1 as c_int;
                        break;
                    }
                }
            }
            if found == 0 {
                break '_err;
            }
            set_transformation_matrix(&mut t_mat, axes);
            if mat_get_determinant_i3(&t_mat) < 0 as c_int {
                tmpval = axes[0 as c_int as usize];
                axes[0 as c_int as usize] = axes[1 as c_int as usize];
                axes[1 as c_int as usize] = tmpval;
            }

            return 1 as c_int;
        }
    }
    eprintln!("spglib: Secondary axis is not found.");
    return 0 as c_int;
}
fn lauennn(
    axes: &mut [c_int],
    pointsym: &PointSymmetry,
    rot_order: c_int,
    aperiodic_axis: c_int,
) -> c_int {
    let mut count: c_int;
    let mut axis: c_int;
    let mut prop_rot: [[c_int; 3]; 3] = [[0; 3]; 3];
    for i in 0..(3 as c_int) {
        axes[i as usize] = -1 as c_int;
    }
    count = 0 as c_int;
    for i in 0..pointsym.size {
        get_proper_rotation(&mut prop_rot, &pointsym.rot[i as usize]);
        if mat_get_trace_i3(&prop_rot) == -1 as c_int && rot_order == 2 as c_int
            || mat_get_trace_i3(&prop_rot) == 1 as c_int && rot_order == 4 as c_int
        {
            axis = get_rotation_axis(&prop_rot);
            if !(axis == axes[0 as c_int as usize]
                || axis == axes[1 as c_int as usize]
                || axis == axes[2 as c_int as usize])
            {
                axes[count as usize] = axis;
                count += 1;
            }
        }
    }
    if aperiodic_axis == -1 as c_int {
        sort_axes(axes);
    } else {
        layer_check_and_sort_axes(axes, aperiodic_axis);
    }
    return 1 as c_int;
}
fn get_rotation_axis(proper_rot: &[[c_int; 3]]) -> c_int {
    let mut axis: c_int = -1 as c_int;
    let mut vec: [c_int; 3] = [0; 3];
    if mat_check_identity_matrix_i3(proper_rot, &identity) == 0 {
        for i in 0..NUM_ROT_AXES {
            mat_multiply_matrix_vector_i3(&mut vec, proper_rot, &rot_axes[i as usize]);
            if vec[0 as c_int as usize] == rot_axes[i as usize][0 as c_int as usize]
                && vec[1 as c_int as usize] == rot_axes[i as usize][1 as c_int as usize]
                && vec[2 as c_int as usize] == rot_axes[i as usize][2 as c_int as usize]
            {
                axis = i;
                break;
            }
        }
    }
    return axis;
}
fn get_orthogonal_axis(
    ortho_axes: &mut [c_int],
    proper_rot: &[[c_int; 3]],
    rot_order: c_int,
) -> c_int {
    let mut num_ortho_axis: c_int;
    let mut vec: [c_int; 3] = [0; 3];
    let mut sum_rot: [[c_int; 3]; 3] = [[0; 3]; 3];
    let mut rot: [[c_int; 3]; 3] = [[0; 3]; 3];
    num_ortho_axis = 0 as c_int;
    mat_copy_matrix_i3(&mut sum_rot, &identity);
    mat_copy_matrix_i3(&mut rot, &identity);
    for _i in 0..(rot_order - 1 as c_int) {
        let tmp = rot;
        mat_multiply_matrix_i3(&mut rot, proper_rot, &tmp);
        let tmp = sum_rot;
        mat_add_matrix_i3(&mut sum_rot, &rot, &tmp);
    }
    for i in 0..(NUM_ROT_AXES) {
        mat_multiply_matrix_vector_i3(&mut vec, &sum_rot, &rot_axes[i as usize]);
        if vec[0 as c_int as usize] == 0 as c_int
            && vec[1 as c_int as usize] == 0 as c_int
            && vec[2 as c_int as usize] == 0 as c_int
        {
            ortho_axes[num_ortho_axis as usize] = i;
            num_ortho_axis += 1;
        }
    }
    return num_ortho_axis;
}
fn get_proper_rotation(prop_rot: &mut [[c_int; 3]], rot: &[[c_int; 3]]) {
    if mat_get_determinant_i3(rot) == -1 as c_int {
        mat_multiply_matrix_i3(prop_rot, &inversion, rot);
    } else {
        mat_copy_matrix_i3(prop_rot, rot);
    };
}
fn set_transformation_matrix(tmat: &mut [[c_int; 3]], axes: &[c_int]) {
    let mut s: [c_int; 3] = [0; 3];
    for i in 0..(3 as c_int) {
        if axes[i as usize] < NUM_ROT_AXES {
            s[i as usize] = 1 as c_int;
        } else {
            s[i as usize] = -1 as c_int;
        }
    }
    for i in 0..(3 as c_int) {
        for j in 0..(3 as c_int) {
            tmat[i as usize][j as usize] =
                s[j as usize] * rot_axes[(axes[j as usize] % NUM_ROT_AXES) as usize][i as usize];
        }
    }
}
fn is_exist_axis(axis_vec: &[c_int], axis_index: c_int) -> c_int {
    if axis_vec[0 as c_int as usize] == rot_axes[axis_index as usize][0 as c_int as usize]
        && axis_vec[1 as c_int as usize] == rot_axes[axis_index as usize][1 as c_int as usize]
        && axis_vec[2 as c_int as usize] == rot_axes[axis_index as usize][2 as c_int as usize]
    {
        return 1 as c_int;
    }
    if axis_vec[0 as c_int as usize] == -rot_axes[axis_index as usize][0 as c_int as usize]
        && axis_vec[1 as c_int as usize] == -rot_axes[axis_index as usize][1 as c_int as usize]
        && axis_vec[2 as c_int as usize] == -rot_axes[axis_index as usize][2 as c_int as usize]
    {
        return -1 as c_int;
    }
    return 0 as c_int;
}
fn sort_axes(axes: &mut [c_int]) {
    let mut axis: c_int;
    let mut t_mat: [[c_int; 3]; 3] = [[0; 3]; 3];
    if axes[1 as c_int as usize] > axes[2 as c_int as usize] {
        axis = axes[1 as c_int as usize];
        axes[1 as c_int as usize] = axes[2 as c_int as usize];
        axes[2 as c_int as usize] = axis;
    }
    if axes[0 as c_int as usize] > axes[1 as c_int as usize] {
        axis = axes[0 as c_int as usize];
        axes[0 as c_int as usize] = axes[1 as c_int as usize];
        axes[1 as c_int as usize] = axis;
    }
    if axes[1 as c_int as usize] > axes[2 as c_int as usize] {
        axis = axes[1 as c_int as usize];
        axes[1 as c_int as usize] = axes[2 as c_int as usize];
        axes[2 as c_int as usize] = axis;
    }
    set_transformation_matrix(&mut t_mat, axes);
    if mat_get_determinant_i3(&t_mat) < 0 as c_int {
        axis = axes[1 as c_int as usize];
        axes[1 as c_int as usize] = axes[2 as c_int as usize];
        axes[2 as c_int as usize] = axis;
    }
}
fn layer_check_and_sort_axes(axes: &mut [c_int], aperiodic_axis: c_int) {
    let mut lattice_rank: c_int;
    let mut arank: c_int;
    let mut axis: c_int = 0;
    let mut axis_i: c_int = 0;
    let mut t_mat: [[c_int; 3]; 3] = [[0; 3]; 3];
    lattice_rank = 0 as c_int;
    arank = 0 as c_int;
    for i in 0..(3 as c_int) {
        if rot_axes[axes[i as usize] as usize][aperiodic_axis as usize] == 0 as c_int {
            lattice_rank += 1;
        } else if rot_axes[axes[i as usize] as usize][aperiodic_axis as usize] == 1 as c_int
            || rot_axes[axes[i as usize] as usize][aperiodic_axis as usize] == -1 as c_int
        {
            axis = axes[i as usize];
            axis_i = i;
            arank += 1;
        }
    }
    if lattice_rank == 2 as c_int && arank == 1 as c_int {
        axes[axis_i as usize] = axes[2 as c_int as usize];
        axes[2 as c_int as usize] = axis;
        set_transformation_matrix(&mut t_mat, axes);
        if mat_get_determinant_i3(&t_mat) < 0 as c_int {
            axis = axes[0 as c_int as usize];
            axes[0 as c_int as usize] = axes[1 as c_int as usize];
            axes[1 as c_int as usize] = axis;
        }
    } else {
        eprintln!("spglib: Invalid axes were found");
        for i in 0..(3 as c_int) {
            axes[i as usize] = 0 as c_int;
        }
    };
}
