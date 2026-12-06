use crate::src::cell::{cel_is_overlap, cel_layer_is_overlap};
use crate::src::db::define_static_pod;
use crate::src::mathfunc::{
    mat_Dmod1, mat_cast_matrix_3i_to_3d, mat_check_identity_matrix_i3, mat_copy_matrix_d3,
    mat_copy_vector_d3, mat_get_determinant_i3, mat_get_similar_matrix_d3, mat_multiply_matrix_d3,
    mat_multiply_matrix_vector_d3, mat_multiply_matrix_vector_id3,
};
use crate::src::spg_database::{spgdb_get_operation, spgdb_get_operation_index};
use crate::src::types::Symmetry;

pub type Centering = ::core::ffi::c_uint;
pub const R_CENTER: Centering = 8;
pub const C_FACE: Centering = 6;
pub const B_FACE: Centering = 5;
pub const A_FACE: Centering = 4;
pub const FACE: Centering = 3;
pub const BODY: Centering = 2;
pub const PRIMITIVE: Centering = 1;
define_static_pod!(
    _M_BCC_BYTES,
    M_bcc,
    [[::core::ffi::c_int; 3]; 3],
    "db/M_bcc.bin"
);

define_static_pod!(
    _M_FCC_BYTES,
    M_fcc,
    [[::core::ffi::c_int; 3]; 3],
    "db/M_fcc.bin"
);

define_static_pod!(
    _M_AC_BYTES,
    M_ac,
    [[::core::ffi::c_int; 3]; 3],
    "db/M_ac.bin"
);

define_static_pod!(
    _M_BC_BYTES,
    M_bc,
    [[::core::ffi::c_int; 3]; 3],
    "db/M_bc.bin"
);

define_static_pod!(
    _M_CC_BYTES,
    M_cc,
    [[::core::ffi::c_int; 3]; 3],
    "db/M_cc.bin"
);

define_static_pod!(
    _M_RC_BYTES,
    M_rc,
    [[::core::ffi::c_int; 3]; 3],
    "db/M_rc.bin"
);

define_static_pod!(
    _M_BCC_INV_BYTES,
    M_bcc_inv,
    [[::core::ffi::c_double; 3]; 3],
    "db/M_bcc_inv.bin"
);

define_static_pod!(
    _M_FCC_INV_BYTES,
    M_fcc_inv,
    [[::core::ffi::c_double; 3]; 3],
    "db/M_fcc_inv.bin"
);

define_static_pod!(
    _M_AC_INV_BYTES,
    M_ac_inv,
    [[::core::ffi::c_double; 3]; 3],
    "db/M_ac_inv.bin"
);

define_static_pod!(
    _M_BC_INV_BYTES,
    M_bc_inv,
    [[::core::ffi::c_double; 3]; 3],
    "db/M_bc_inv.bin"
);

define_static_pod!(
    _M_CC_INV_BYTES,
    M_cc_inv,
    [[::core::ffi::c_double; 3]; 3],
    "db/M_cc_inv.bin"
);

define_static_pod!(
    _M_RC_INV_BYTES,
    M_rc_inv,
    [[::core::ffi::c_double; 3]; 3],
    "db/M_rc_inv.bin"
);

define_static_pod!(
    _TRICLI_VSPU_BYTES,
    tricli_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 2],
    "db/tricli_VSpU.bin"
);

define_static_pod!(
    _TRICLI_GENERATORS_BYTES,
    tricli_generators,
    [[[::core::ffi::c_int; 9]; 3]; 2],
    "db/tricli_generators.bin"
);

define_static_pod!(
    _MONOCLI_VSPU_BYTES,
    monocli_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 9],
    "db/monocli_VSpU.bin"
);

define_static_pod!(
    _MONOCLI_A_VSPU_BYTES,
    monocli_A_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 9],
    "db/monocli_A_VSpU.bin"
);

define_static_pod!(
    _MONOCLI_B_VSPU_BYTES,
    monocli_B_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 9],
    "db/monocli_B_VSpU.bin"
);

define_static_pod!(
    _MONOCLI_C_VSPU_BYTES,
    monocli_C_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 9],
    "db/monocli_C_VSpU.bin"
);

define_static_pod!(
    _MONOCLI_I_VSPU_BYTES,
    monocli_I_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 9],
    "db/monocli_I_VSpU.bin"
);

define_static_pod!(
    _MONOCLI_GENERATORS_BYTES,
    monocli_generators,
    [[[::core::ffi::c_int; 9]; 3]; 9],
    "db/monocli_generators.bin"
);

define_static_pod!(
    _ORTHO_VSPU_BYTES,
    ortho_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 5],
    "db/ortho_VSpU.bin"
);

define_static_pod!(
    _ORTHO_F_VSPU_BYTES,
    ortho_F_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 5],
    "db/ortho_F_VSpU.bin"
);

define_static_pod!(
    _ORTHO_I_VSPU_BYTES,
    ortho_I_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 5],
    "db/ortho_I_VSpU.bin"
);

define_static_pod!(
    _ORTHO_A_VSPU_BYTES,
    ortho_A_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 5],
    "db/ortho_A_VSpU.bin"
);

define_static_pod!(
    _ORTHO_B_VSPU_BYTES,
    ortho_B_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 5],
    "db/ortho_B_VSpU.bin"
);

define_static_pod!(
    _ORTHO_C_VSPU_BYTES,
    ortho_C_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 5],
    "db/ortho_C_VSpU.bin"
);

define_static_pod!(
    _ORTHO_GENERATORS_BYTES,
    ortho_generators,
    [[[::core::ffi::c_int; 9]; 3]; 5],
    "db/ortho_generators.bin"
);

define_static_pod!(
    _TETRA_VSPU_BYTES,
    tetra_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 8],
    "db/tetra_VSpU.bin"
);

define_static_pod!(
    _TETRA_I_VSPU_BYTES,
    tetra_I_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 8],
    "db/tetra_I_VSpU.bin"
);

define_static_pod!(
    _TETRA_GENERATORS_BYTES,
    tetra_generators,
    [[[::core::ffi::c_int; 9]; 3]; 8],
    "db/tetra_generators.bin"
);

define_static_pod!(
    _TRIGO_VSPU_BYTES,
    trigo_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 13],
    "db/trigo_VSpU.bin"
);

define_static_pod!(
    _TRIGO_GENERATORS_BYTES,
    trigo_generators,
    [[[::core::ffi::c_int; 9]; 3]; 13],
    "db/trigo_generators.bin"
);

define_static_pod!(
    _RHOMBO_H_VSPU_BYTES,
    rhombo_h_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 8],
    "db/rhombo_h_VSpU.bin"
);

define_static_pod!(
    _RHOMBO_H_GENERATORS_BYTES,
    rhombo_h_generators,
    [[[::core::ffi::c_int; 9]; 3]; 8],
    "db/rhombo_h_generators.bin"
);

define_static_pod!(
    _RHOMBO_P_VSPU_BYTES,
    rhombo_p_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 8],
    "db/rhombo_p_VSpU.bin"
);

define_static_pod!(
    _RHOMBO_P_GENERATORS_BYTES,
    rhombo_p_generators,
    [[[::core::ffi::c_int; 9]; 3]; 8],
    "db/rhombo_p_generators.bin"
);

define_static_pod!(
    _HEXA_VSPU_BYTES,
    hexa_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 8],
    "db/hexa_VSpU.bin"
);

define_static_pod!(
    _HEXA_GENERATORS_BYTES,
    hexa_generators,
    [[[::core::ffi::c_int; 9]; 3]; 8],
    "db/hexa_generators.bin"
);

define_static_pod!(
    _CUBIC_VSPU_BYTES,
    cubic_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 10],
    "db/cubic_VSpU.bin"
);

define_static_pod!(
    _CUBIC_F_VSPU_BYTES,
    cubic_F_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 10],
    "db/cubic_F_VSpU.bin"
);

define_static_pod!(
    _CUBIC_I_VSPU_BYTES,
    cubic_I_VSpU,
    [[[::core::ffi::c_double; 9]; 3]; 10],
    "db/cubic_I_VSpU.bin"
);

define_static_pod!(
    _CUBIC_GENERATORS_BYTES,
    cubic_generators,
    [[[::core::ffi::c_int; 9]; 3]; 10],
    "db/cubic_generators.bin"
);

pub(crate) fn hal_match_hall_symbol_db(
    origin_shift: &mut [::core::ffi::c_double; 3],
    bravais_lattice: &[[::core::ffi::c_double; 3]; 3],
    hall_number: ::core::ffi::c_int,
    centering: Centering,
    symmetry: &Symmetry,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    return find_hall_symbol(
        origin_shift,
        bravais_lattice,
        hall_number,
        centering,
        symmetry,
        symprec,
    );
}
fn find_hall_symbol(
    origin_shift: &mut [::core::ffi::c_double; 3],
    bravais_lattice: &[[::core::ffi::c_double; 3]; 3],
    hall_number: ::core::ffi::c_int,
    centering: Centering,
    symmetry: &Symmetry,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let mut primitive_lattice: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    match centering as ::core::ffi::c_uint {
        1 => {
            mat_copy_matrix_d3(&mut primitive_lattice, bravais_lattice);
        }
        2 => {
            mat_multiply_matrix_d3(&mut primitive_lattice, bravais_lattice, M_bcc_inv());
        }
        3 => {
            mat_multiply_matrix_d3(&mut primitive_lattice, bravais_lattice, M_fcc_inv());
        }
        4 => {
            mat_multiply_matrix_d3(&mut primitive_lattice, bravais_lattice, M_ac_inv());
        }
        5 => {
            mat_multiply_matrix_d3(&mut primitive_lattice, bravais_lattice, M_bc_inv());
        }
        6 => {
            mat_multiply_matrix_d3(&mut primitive_lattice, bravais_lattice, M_cc_inv());
        }
        8 => {
            mat_multiply_matrix_d3(&mut primitive_lattice, bravais_lattice, M_rc_inv());
        }
        _ => {}
    }
    '_found: {
        if 489 as ::core::ffi::c_int <= hall_number && hall_number <= 530 as ::core::ffi::c_int {
            if is_hall_symbol_cubic(
                origin_shift,
                hall_number,
                &primitive_lattice,
                symmetry,
                centering,
                symprec,
            ) == 0
            {
                return 0 as ::core::ffi::c_int;
            }
        } else if 462 as ::core::ffi::c_int <= hall_number
            && hall_number <= 488 as ::core::ffi::c_int
            || -116 as ::core::ffi::c_int <= hall_number
                && hall_number <= -109 as ::core::ffi::c_int
        {
            if is_hall_symbol_hexa(
                origin_shift,
                hall_number,
                &primitive_lattice,
                symmetry,
                symprec,
            ) == 0
            {
                return 0 as ::core::ffi::c_int;
            }
        } else if 430 as ::core::ffi::c_int <= hall_number
            && hall_number <= 461 as ::core::ffi::c_int
            || -108 as ::core::ffi::c_int <= hall_number
                && hall_number <= -101 as ::core::ffi::c_int
        {
            if hall_number == 433 as ::core::ffi::c_int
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
                || hall_number == 461 as ::core::ffi::c_int
            {
                if is_hall_symbol_rhombo(
                    origin_shift,
                    hall_number,
                    &primitive_lattice,
                    symmetry,
                    symprec,
                ) != 0
                {
                    break '_found;
                }
            } else if is_hall_symbol_trigonal(
                origin_shift,
                hall_number,
                &primitive_lattice,
                symmetry,
                symprec,
            ) != 0
            {
                break '_found;
            }
            return 0 as ::core::ffi::c_int;
        } else if 349 as ::core::ffi::c_int <= hall_number
            && hall_number <= 429 as ::core::ffi::c_int
            || -100 as ::core::ffi::c_int <= hall_number && hall_number <= -82 as ::core::ffi::c_int
        {
            if is_hall_symbol_tetra(
                origin_shift,
                hall_number,
                &primitive_lattice,
                symmetry,
                centering,
                symprec,
            ) == 0
            {
                return 0 as ::core::ffi::c_int;
            }
        } else if 108 as ::core::ffi::c_int <= hall_number
            && hall_number <= 348 as ::core::ffi::c_int
            || -81 as ::core::ffi::c_int <= hall_number && hall_number <= -34 as ::core::ffi::c_int
        {
            if is_hall_symbol_ortho(
                origin_shift,
                hall_number,
                &primitive_lattice,
                symmetry,
                centering,
                symprec,
            ) == 0
            {
                return 0 as ::core::ffi::c_int;
            }
        } else if 3 as ::core::ffi::c_int <= hall_number && hall_number <= 107 as ::core::ffi::c_int
            || -33 as ::core::ffi::c_int <= hall_number && hall_number <= -3 as ::core::ffi::c_int
        {
            if is_hall_symbol_monocli(
                origin_shift,
                hall_number,
                &primitive_lattice,
                symmetry,
                centering,
                symprec,
            ) == 0
            {
                return 0 as ::core::ffi::c_int;
            }
        } else if -2 as ::core::ffi::c_int <= hall_number
            && hall_number <= 2 as ::core::ffi::c_int
            && hall_number != 0 as ::core::ffi::c_int
        {
            if is_hall_symbol_tricli(
                origin_shift,
                hall_number,
                &primitive_lattice,
                symmetry,
                symprec,
            ) == 0
            {
                return 0 as ::core::ffi::c_int;
            }
        } else {
            return 0 as ::core::ffi::c_int;
        }
    }
    match centering as ::core::ffi::c_uint {
        2 => {
            let tmp = *origin_shift;
            mat_multiply_matrix_vector_d3(origin_shift, M_bcc_inv(), &tmp);
        }
        3 => {
            let tmp = *origin_shift;
            mat_multiply_matrix_vector_d3(origin_shift, M_fcc_inv(), &tmp);
        }
        4 => {
            let tmp = *origin_shift;
            mat_multiply_matrix_vector_d3(origin_shift, M_ac_inv(), &tmp);
        }
        5 => {
            let tmp = *origin_shift;
            mat_multiply_matrix_vector_d3(origin_shift, M_bc_inv(), &tmp);
        }
        6 => {
            let tmp = *origin_shift;
            mat_multiply_matrix_vector_d3(origin_shift, M_cc_inv(), &tmp);
        }
        8 => {
            let tmp = *origin_shift;
            mat_multiply_matrix_vector_d3(origin_shift, M_rc_inv(), &tmp);
        }
        1 | _ => {}
    }
    return 1 as ::core::ffi::c_int;
}
fn is_hall_symbol_cubic(
    shift: &mut [::core::ffi::c_double; 3],
    hall_number: ::core::ffi::c_int,
    primitive_lattice: &[[::core::ffi::c_double; 3]; 3],
    symmetry: &Symmetry,
    centering: Centering,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let mut i: ::core::ffi::c_int;
    i = 0 as ::core::ffi::c_int;
    '_found: {
        while i < 10 as ::core::ffi::c_int {
            if centering as ::core::ffi::c_uint
                == PRIMITIVE as ::core::ffi::c_int as ::core::ffi::c_uint
            {
                if is_hall_symbol(
                    shift,
                    hall_number,
                    primitive_lattice,
                    symmetry,
                    centering,
                    &cubic_generators()[i as usize],
                    &cubic_VSpU()[i as usize],
                    symprec,
                ) != 0
                {
                    break '_found;
                }
            }
            if centering as ::core::ffi::c_uint == BODY as ::core::ffi::c_int as ::core::ffi::c_uint
            {
                if is_hall_symbol(
                    shift,
                    hall_number,
                    primitive_lattice,
                    symmetry,
                    centering,
                    &cubic_generators()[i as usize],
                    &cubic_I_VSpU()[i as usize],
                    symprec,
                ) != 0
                {
                    break '_found;
                }
            }
            if centering as ::core::ffi::c_uint == FACE as ::core::ffi::c_int as ::core::ffi::c_uint
            {
                if is_hall_symbol(
                    shift,
                    hall_number,
                    primitive_lattice,
                    symmetry,
                    centering,
                    &cubic_generators()[i as usize],
                    &cubic_F_VSpU()[i as usize],
                    symprec,
                ) != 0
                {
                    break '_found;
                }
            }
            i += 1;
        }
        return 0 as ::core::ffi::c_int;
    }
    return 1 as ::core::ffi::c_int;
}
fn is_hall_symbol_hexa(
    shift: &mut [::core::ffi::c_double; 3],
    hall_number: ::core::ffi::c_int,
    primitive_lattice: &[[::core::ffi::c_double; 3]; 3],
    symmetry: &Symmetry,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let mut i: ::core::ffi::c_int;
    i = 0 as ::core::ffi::c_int;
    while i < 8 as ::core::ffi::c_int {
        if is_hall_symbol(
            shift,
            hall_number,
            primitive_lattice,
            symmetry,
            PRIMITIVE,
            &hexa_generators()[i as usize],
            &hexa_VSpU()[i as usize],
            symprec,
        ) != 0
        {
            return 1 as ::core::ffi::c_int;
        }
        i += 1;
    }
    return 0 as ::core::ffi::c_int;
}
fn is_hall_symbol_trigonal(
    shift: &mut [::core::ffi::c_double; 3],
    hall_number: ::core::ffi::c_int,
    primitive_lattice: &[[::core::ffi::c_double; 3]; 3],
    symmetry: &Symmetry,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let mut i: ::core::ffi::c_int;
    i = 0 as ::core::ffi::c_int;
    while i < 13 as ::core::ffi::c_int {
        if is_hall_symbol(
            shift,
            hall_number,
            primitive_lattice,
            symmetry,
            PRIMITIVE,
            &trigo_generators()[i as usize],
            &trigo_VSpU()[i as usize],
            symprec,
        ) != 0
        {
            return 1 as ::core::ffi::c_int;
        }
        i += 1;
    }
    return 0 as ::core::ffi::c_int;
}
fn is_hall_symbol_rhombo(
    shift: &mut [::core::ffi::c_double; 3],
    hall_number: ::core::ffi::c_int,
    primitive_lattice: &[[::core::ffi::c_double; 3]; 3],
    symmetry: &Symmetry,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let mut i: ::core::ffi::c_int;
    if hall_number == 433 as ::core::ffi::c_int
        || hall_number == 436 as ::core::ffi::c_int
        || hall_number == 444 as ::core::ffi::c_int
        || hall_number == 450 as ::core::ffi::c_int
        || hall_number == 452 as ::core::ffi::c_int
        || hall_number == 458 as ::core::ffi::c_int
        || hall_number == 460 as ::core::ffi::c_int
    {
        i = 0 as ::core::ffi::c_int;
        while i < 8 as ::core::ffi::c_int {
            if is_hall_symbol(
                shift,
                hall_number,
                primitive_lattice,
                symmetry,
                R_CENTER,
                &rhombo_h_generators()[i as usize],
                &rhombo_h_VSpU()[i as usize],
                symprec,
            ) != 0
            {
                return 1 as ::core::ffi::c_int;
            }
            i += 1;
        }
    } else {
        i = 0 as ::core::ffi::c_int;
        while i < 8 as ::core::ffi::c_int {
            if is_hall_symbol(
                shift,
                hall_number,
                primitive_lattice,
                symmetry,
                PRIMITIVE,
                &rhombo_p_generators()[i as usize],
                &rhombo_p_VSpU()[i as usize],
                symprec,
            ) != 0
            {
                return 1 as ::core::ffi::c_int;
            }
            i += 1;
        }
    }
    return 0 as ::core::ffi::c_int;
}
fn is_hall_symbol_tetra(
    shift: &mut [::core::ffi::c_double; 3],
    hall_number: ::core::ffi::c_int,
    primitive_lattice: &[[::core::ffi::c_double; 3]; 3],
    symmetry: &Symmetry,
    centering: Centering,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let mut i: ::core::ffi::c_int;
    i = 0 as ::core::ffi::c_int;
    while i < 8 as ::core::ffi::c_int {
        if centering as ::core::ffi::c_uint
            == PRIMITIVE as ::core::ffi::c_int as ::core::ffi::c_uint
        {
            if is_hall_symbol(
                shift,
                hall_number,
                primitive_lattice,
                symmetry,
                centering,
                &tetra_generators()[i as usize],
                &tetra_VSpU()[i as usize],
                symprec,
            ) != 0
            {
                return 1 as ::core::ffi::c_int;
            }
        }
        if centering as ::core::ffi::c_uint == BODY as ::core::ffi::c_int as ::core::ffi::c_uint {
            if is_hall_symbol(
                shift,
                hall_number,
                primitive_lattice,
                symmetry,
                centering,
                &tetra_generators()[i as usize],
                &tetra_I_VSpU()[i as usize],
                symprec,
            ) != 0
            {
                return 1 as ::core::ffi::c_int;
            }
        }
        i += 1;
    }
    return 0 as ::core::ffi::c_int;
}
fn is_hall_symbol_ortho(
    shift: &mut [::core::ffi::c_double; 3],
    hall_number: ::core::ffi::c_int,
    primitive_lattice: &[[::core::ffi::c_double; 3]; 3],
    symmetry: &Symmetry,
    centering: Centering,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let mut i: ::core::ffi::c_int;
    i = 0 as ::core::ffi::c_int;
    while i < 5 as ::core::ffi::c_int {
        if centering as ::core::ffi::c_uint
            == PRIMITIVE as ::core::ffi::c_int as ::core::ffi::c_uint
        {
            if is_hall_symbol(
                shift,
                hall_number,
                primitive_lattice,
                symmetry,
                centering,
                &ortho_generators()[i as usize],
                &ortho_VSpU()[i as usize],
                symprec,
            ) != 0
            {
                return 1 as ::core::ffi::c_int;
            }
        }
        if centering as ::core::ffi::c_uint == BODY as ::core::ffi::c_int as ::core::ffi::c_uint {
            if is_hall_symbol(
                shift,
                hall_number,
                primitive_lattice,
                symmetry,
                centering,
                &ortho_generators()[i as usize],
                &ortho_I_VSpU()[i as usize],
                symprec,
            ) != 0
            {
                return 1 as ::core::ffi::c_int;
            }
        }
        if centering as ::core::ffi::c_uint == FACE as ::core::ffi::c_int as ::core::ffi::c_uint {
            if is_hall_symbol(
                shift,
                hall_number,
                primitive_lattice,
                symmetry,
                centering,
                &ortho_generators()[i as usize],
                &ortho_F_VSpU()[i as usize],
                symprec,
            ) != 0
            {
                return 1 as ::core::ffi::c_int;
            }
        }
        if centering as ::core::ffi::c_uint == A_FACE as ::core::ffi::c_int as ::core::ffi::c_uint {
            if is_hall_symbol(
                shift,
                hall_number,
                primitive_lattice,
                symmetry,
                centering,
                &ortho_generators()[i as usize],
                &ortho_A_VSpU()[i as usize],
                symprec,
            ) != 0
            {
                return 1 as ::core::ffi::c_int;
            }
        }
        if centering as ::core::ffi::c_uint == B_FACE as ::core::ffi::c_int as ::core::ffi::c_uint {
            if is_hall_symbol(
                shift,
                hall_number,
                primitive_lattice,
                symmetry,
                centering,
                &ortho_generators()[i as usize],
                &ortho_B_VSpU()[i as usize],
                symprec,
            ) != 0
            {
                return 1 as ::core::ffi::c_int;
            }
        }
        if centering as ::core::ffi::c_uint == C_FACE as ::core::ffi::c_int as ::core::ffi::c_uint {
            if is_hall_symbol(
                shift,
                hall_number,
                primitive_lattice,
                symmetry,
                centering,
                &ortho_generators()[i as usize],
                &ortho_C_VSpU()[i as usize],
                symprec,
            ) != 0
            {
                return 1 as ::core::ffi::c_int;
            }
        }
        i += 1;
    }
    return 0 as ::core::ffi::c_int;
}
fn is_hall_symbol_monocli(
    shift: &mut [::core::ffi::c_double; 3],
    hall_number: ::core::ffi::c_int,
    primitive_lattice: &[[::core::ffi::c_double; 3]; 3],
    symmetry: &Symmetry,
    centering: Centering,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let mut i: ::core::ffi::c_int;
    i = 0 as ::core::ffi::c_int;
    while i < 9 as ::core::ffi::c_int {
        if centering as ::core::ffi::c_uint
            == PRIMITIVE as ::core::ffi::c_int as ::core::ffi::c_uint
        {
            if is_hall_symbol(
                shift,
                hall_number,
                primitive_lattice,
                symmetry,
                centering,
                &monocli_generators()[i as usize],
                &monocli_VSpU()[i as usize],
                symprec,
            ) != 0
            {
                return 1 as ::core::ffi::c_int;
            }
        }
        if centering as ::core::ffi::c_uint == A_FACE as ::core::ffi::c_int as ::core::ffi::c_uint {
            if is_hall_symbol(
                shift,
                hall_number,
                primitive_lattice,
                symmetry,
                centering,
                &monocli_generators()[i as usize],
                &monocli_A_VSpU()[i as usize],
                symprec,
            ) != 0
            {
                return 1 as ::core::ffi::c_int;
            }
        }
        if centering as ::core::ffi::c_uint == B_FACE as ::core::ffi::c_int as ::core::ffi::c_uint {
            if is_hall_symbol(
                shift,
                hall_number,
                primitive_lattice,
                symmetry,
                centering,
                &monocli_generators()[i as usize],
                &monocli_B_VSpU()[i as usize],
                symprec,
            ) != 0
            {
                return 1 as ::core::ffi::c_int;
            }
        }
        if centering as ::core::ffi::c_uint == C_FACE as ::core::ffi::c_int as ::core::ffi::c_uint {
            if is_hall_symbol(
                shift,
                hall_number,
                primitive_lattice,
                symmetry,
                centering,
                &monocli_generators()[i as usize],
                &monocli_C_VSpU()[i as usize],
                symprec,
            ) != 0
            {
                return 1 as ::core::ffi::c_int;
            }
        }
        if centering as ::core::ffi::c_uint == BODY as ::core::ffi::c_int as ::core::ffi::c_uint {
            if is_hall_symbol(
                shift,
                hall_number,
                primitive_lattice,
                symmetry,
                centering,
                &monocli_generators()[i as usize],
                &monocli_I_VSpU()[i as usize],
                symprec,
            ) != 0
            {
                return 1 as ::core::ffi::c_int;
            }
        }
        i += 1;
    }
    return 0 as ::core::ffi::c_int;
}
fn is_hall_symbol_tricli(
    shift: &mut [::core::ffi::c_double; 3],
    hall_number: ::core::ffi::c_int,
    primitive_lattice: &[[::core::ffi::c_double; 3]; 3],
    symmetry: &Symmetry,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let mut i: ::core::ffi::c_int;
    i = 0 as ::core::ffi::c_int;
    while i < 2 as ::core::ffi::c_int {
        if is_hall_symbol(
            shift,
            hall_number,
            primitive_lattice,
            symmetry,
            PRIMITIVE,
            &tricli_generators()[i as usize],
            &tricli_VSpU()[i as usize],
            symprec,
        ) != 0
        {
            return 1 as ::core::ffi::c_int;
        }
        i += 1;
    }
    return 0 as ::core::ffi::c_int;
}
fn unpack_generators(
    rot: &mut [[[::core::ffi::c_int; 3]; 3]; 3],
    generators: &[[::core::ffi::c_int; 9]; 3],
) {
    let mut i: ::core::ffi::c_int;
    let mut j: ::core::ffi::c_int;
    let mut k: ::core::ffi::c_int;
    i = 0 as ::core::ffi::c_int;
    while i < 3 as ::core::ffi::c_int {
        j = 0 as ::core::ffi::c_int;
        while j < 3 as ::core::ffi::c_int {
            k = 0 as ::core::ffi::c_int;
            while k < 3 as ::core::ffi::c_int {
                rot[i as usize][j as usize][k as usize] =
                    generators[i as usize][(j * 3 as ::core::ffi::c_int + k) as usize];
                k += 1;
            }
            j += 1;
        }
        i += 1;
    }
}
fn is_hall_symbol(
    shift: &mut [::core::ffi::c_double; 3],
    hall_number: ::core::ffi::c_int,
    primitive_lattice: &[[::core::ffi::c_double; 3]; 3],
    symmetry: &Symmetry,
    centering: Centering,
    generators: &[[::core::ffi::c_int; 9]; 3],
    VSpU: &[[::core::ffi::c_double; 9]; 3],
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let is_origin_shift: ::core::ffi::c_int;
    let mut operation_index: [::core::ffi::c_int; 2] = [0; 2];
    let mut rot: [[[::core::ffi::c_int; 3]; 3]; 3] = [[[0; 3]; 3]; 3];
    let mut trans: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];

    spgdb_get_operation_index(&mut operation_index, hall_number);
    if operation_index[0 as ::core::ffi::c_int as usize] == symmetry.size {
        unpack_generators(&mut rot, generators);
        if get_translations(&mut trans, symmetry, &rot) != 0 {
            is_origin_shift = get_origin_shift(shift, hall_number, &rot, &trans, centering, VSpU);
            if is_origin_shift != 0 {
                if is_match_database(
                    hall_number,
                    shift,
                    primitive_lattice,
                    centering,
                    symmetry,
                    symprec,
                ) != 0
                {
                    return 1 as ::core::ffi::c_int;
                }
            }
        }
    }
    return 0 as ::core::ffi::c_int;
}
fn get_translations(
    trans: &mut [[::core::ffi::c_double; 3]; 3],
    symmetry: &Symmetry,
    rot: &[[[::core::ffi::c_int; 3]; 3]; 3],
) -> ::core::ffi::c_int {
    let mut i: ::core::ffi::c_int;
    let mut j: ::core::ffi::c_int;
    let mut is_found: ::core::ffi::c_int;
    static zero: [[::core::ffi::c_int; 3]; 3] = [
        [
            0 as ::core::ffi::c_int,
            0 as ::core::ffi::c_int,
            0 as ::core::ffi::c_int,
        ],
        [
            0 as ::core::ffi::c_int,
            0 as ::core::ffi::c_int,
            0 as ::core::ffi::c_int,
        ],
        [
            0 as ::core::ffi::c_int,
            0 as ::core::ffi::c_int,
            0 as ::core::ffi::c_int,
        ],
    ];
    i = 0 as ::core::ffi::c_int;
    while i < 3 as ::core::ffi::c_int {
        j = 0 as ::core::ffi::c_int;
        while j < 3 as ::core::ffi::c_int {
            trans[i as usize][j as usize] = 0 as ::core::ffi::c_int as ::core::ffi::c_double;
            j += 1;
        }
        i += 1;
    }
    i = 0 as ::core::ffi::c_int;
    '_not_found: {
        while i < 3 as ::core::ffi::c_int {
            if mat_check_identity_matrix_i3(&rot[i as usize], &zero) == 0 {
                is_found = 0 as ::core::ffi::c_int;
                j = 0 as ::core::ffi::c_int;
                while j < symmetry.size {
                    if mat_check_identity_matrix_i3(&symmetry.rot()[j as usize], &rot[i as usize])
                        != 0
                    {
                        mat_copy_vector_d3(&mut trans[i as usize], &symmetry.trans()[j as usize]);
                        is_found = 1 as ::core::ffi::c_int;
                        break;
                    } else {
                        j += 1;
                    }
                }
                if is_found == 0 {
                    break '_not_found;
                }
            }
            i += 1;
        }
        return 1 as ::core::ffi::c_int;
    }
    return 0 as ::core::ffi::c_int;
}
fn transform_translation(
    trans_reduced: &mut [::core::ffi::c_double; 3],
    centering: Centering,
    trans: &[::core::ffi::c_double; 3],
) {
    match centering as ::core::ffi::c_uint {
        1 => {
            mat_copy_vector_d3(trans_reduced, trans);
        }
        2 => {
            mat_multiply_matrix_vector_id3(trans_reduced, M_bcc(), trans);
        }
        3 => {
            mat_multiply_matrix_vector_id3(trans_reduced, M_fcc(), trans);
        }
        4 => {
            mat_multiply_matrix_vector_id3(trans_reduced, M_ac(), trans);
        }
        5 => {
            mat_multiply_matrix_vector_id3(trans_reduced, M_bc(), trans);
        }
        6 => {
            mat_multiply_matrix_vector_id3(trans_reduced, M_cc(), trans);
        }
        8 => {
            mat_multiply_matrix_vector_id3(trans_reduced, M_rc(), trans);
        }
        _ => {}
    };
}
fn transform_rotation(
    rot_reduced: &mut [[::core::ffi::c_double; 3]; 3],
    centering: Centering,
    rot: &[[::core::ffi::c_int; 3]; 3],
) {
    mat_cast_matrix_3i_to_3d(rot_reduced, rot);
    if centering as ::core::ffi::c_uint != PRIMITIVE as ::core::ffi::c_int as ::core::ffi::c_uint {
        let mut tmp: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
        mat_copy_matrix_d3(&mut tmp, rot_reduced);
        match centering as ::core::ffi::c_uint {
            2 => {
                mat_get_similar_matrix_d3(
                    rot_reduced,
                    &tmp,
                    M_bcc_inv(),
                    0 as ::core::ffi::c_int as ::core::ffi::c_double,
                );
            }
            3 => {
                mat_get_similar_matrix_d3(
                    rot_reduced,
                    &tmp,
                    M_fcc_inv(),
                    0 as ::core::ffi::c_int as ::core::ffi::c_double,
                );
            }
            4 => {
                mat_get_similar_matrix_d3(
                    rot_reduced,
                    &tmp,
                    M_ac_inv(),
                    0 as ::core::ffi::c_int as ::core::ffi::c_double,
                );
            }
            5 => {
                mat_get_similar_matrix_d3(
                    rot_reduced,
                    &tmp,
                    M_bc_inv(),
                    0 as ::core::ffi::c_int as ::core::ffi::c_double,
                );
            }
            6 => {
                mat_get_similar_matrix_d3(
                    rot_reduced,
                    &tmp,
                    M_cc_inv(),
                    0 as ::core::ffi::c_int as ::core::ffi::c_double,
                );
            }
            8 => {
                mat_get_similar_matrix_d3(
                    rot_reduced,
                    &tmp,
                    M_rc_inv(),
                    0 as ::core::ffi::c_int as ::core::ffi::c_double,
                );
            }
            _ => {}
        }
    }
}
fn get_origin_shift(
    shift: &mut [::core::ffi::c_double; 3],
    hall_number: ::core::ffi::c_int,
    rot: &[[[::core::ffi::c_int; 3]; 3]; 3],
    trans: &[[::core::ffi::c_double; 3]; 3],
    centering: Centering,
    VSpU: &[[::core::ffi::c_double; 9]; 3],
) -> ::core::ffi::c_int {
    let mut i: ::core::ffi::c_int;
    let mut j: ::core::ffi::c_int;
    let mut operation_index: [::core::ffi::c_int; 2] = [0; 2];
    let mut dw: [::core::ffi::c_double; 9] = [0.; 9];
    let mut tmp_dw: [::core::ffi::c_double; 3] = [0.; 3];
    spgdb_get_operation_index(&mut operation_index, hall_number);
    i = 0 as ::core::ffi::c_int;
    '_not_found: {
        while i < 3 as ::core::ffi::c_int {
            if mat_get_determinant_i3(&rot[i as usize]) == 0 as ::core::ffi::c_int {
                j = 0 as ::core::ffi::c_int;
                while j < 3 as ::core::ffi::c_int {
                    dw[(i * 3 as ::core::ffi::c_int + j) as usize] =
                        0 as ::core::ffi::c_int as ::core::ffi::c_double;
                    j += 1;
                }
            } else {
                if set_dw(
                    &mut tmp_dw,
                    &operation_index,
                    &rot[i as usize],
                    &trans[i as usize],
                    centering,
                ) == 0
                {
                    break '_not_found;
                }
                dw[(i * 3 as ::core::ffi::c_int) as usize] =
                    mat_Dmod1(tmp_dw[0 as ::core::ffi::c_int as usize]);
                dw[(i * 3 as ::core::ffi::c_int + 1 as ::core::ffi::c_int) as usize] =
                    mat_Dmod1(tmp_dw[1 as ::core::ffi::c_int as usize]);
                dw[(i * 3 as ::core::ffi::c_int + 2 as ::core::ffi::c_int) as usize] =
                    if hall_number > 0 as ::core::ffi::c_int {
                        mat_Dmod1(tmp_dw[2 as ::core::ffi::c_int as usize])
                    } else {
                        tmp_dw[2 as ::core::ffi::c_int as usize]
                    };
            }
            i += 1;
        }
        i = 0 as ::core::ffi::c_int;
        while i < 3 as ::core::ffi::c_int {
            shift[i as usize] = 0 as ::core::ffi::c_int as ::core::ffi::c_double;
            j = 0 as ::core::ffi::c_int;
            while j < 9 as ::core::ffi::c_int {
                shift[i as usize] += VSpU[i as usize][j as usize] * dw[j as usize];
                j += 1;
            }
            i += 1;
        }
        shift[0 as ::core::ffi::c_int as usize] =
            mat_Dmod1(shift[0 as ::core::ffi::c_int as usize]);
        shift[1 as ::core::ffi::c_int as usize] =
            mat_Dmod1(shift[1 as ::core::ffi::c_int as usize]);
        shift[2 as ::core::ffi::c_int as usize] = if hall_number > 0 as ::core::ffi::c_int {
            mat_Dmod1(shift[2 as ::core::ffi::c_int as usize])
        } else {
            shift[2 as ::core::ffi::c_int as usize]
        };
        return 1 as ::core::ffi::c_int;
    }
    return 0 as ::core::ffi::c_int;
}
fn set_dw(
    dw: &mut [::core::ffi::c_double; 3],
    operation_index: &[::core::ffi::c_int; 2],
    rot: &[[::core::ffi::c_int; 3]; 3],
    trans: &[::core::ffi::c_double; 3],
    centering: Centering,
) -> ::core::ffi::c_int {
    let mut i: ::core::ffi::c_int;
    let mut j: ::core::ffi::c_int;
    let mut rot_db: [[::core::ffi::c_int; 3]; 3] = [[0; 3]; 3];
    let mut trans_db: [::core::ffi::c_double; 3] = [0.; 3];
    let mut trans_prim: [::core::ffi::c_double; 3] = [0.; 3];
    let mut trans_db_prim: [::core::ffi::c_double; 3] = [0.; 3];
    transform_translation(&mut trans_prim, centering, trans);
    i = 0 as ::core::ffi::c_int;
    '_found: {
        while i < operation_index[0 as ::core::ffi::c_int as usize] {
            spgdb_get_operation(
                &mut rot_db,
                &mut trans_db,
                operation_index[1 as ::core::ffi::c_int as usize] + i,
            );
            transform_translation(&mut trans_db_prim, centering, &trans_db);
            if mat_check_identity_matrix_i3(&rot_db, rot) != 0 {
                j = 0 as ::core::ffi::c_int;
                while j < 3 as ::core::ffi::c_int {
                    dw[j as usize] = trans_prim[j as usize] - trans_db_prim[j as usize];
                    j += 1;
                }
                break '_found;
            } else {
                i += 1;
            }
        }
        return 0 as ::core::ffi::c_int;
    }
    return 1 as ::core::ffi::c_int;
}
fn is_match_database(
    hall_number: ::core::ffi::c_int,
    origin_shift: &[::core::ffi::c_double; 3],
    primitive_lattice: &[[::core::ffi::c_double; 3]; 3],
    centering: Centering,
    symmetry: &Symmetry,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let mut i: ::core::ffi::c_int;
    let mut j: ::core::ffi::c_int;
    let mut k: ::core::ffi::c_int;
    let mut is_found: ::core::ffi::c_int;
    let mut operation_index: [::core::ffi::c_int; 2] = [0; 2];
    let mut rot_db: [[::core::ffi::c_int; 3]; 3] = [[0; 3]; 3];
    let mut found_list: [::core::ffi::c_int; 192] = [0; 192];
    let mut trans_db: [::core::ffi::c_double; 3] = [0.; 3];
    let mut trans_db_prim: [::core::ffi::c_double; 3] = [0.; 3];
    let mut trans_prim: [::core::ffi::c_double; 3] = [0.; 3];
    let mut diff: [::core::ffi::c_double; 3] = [0.; 3];
    let mut shift_rot: [::core::ffi::c_double; 3] = [0.; 3];
    let mut rot_prim: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let periodic_axes: [::core::ffi::c_int; 2] = [0 as ::core::ffi::c_int, 1 as ::core::ffi::c_int];
    spgdb_get_operation_index(&mut operation_index, hall_number);
    i = 0 as ::core::ffi::c_int;
    while i < symmetry.size {
        found_list[i as usize] = 0 as ::core::ffi::c_int;
        i += 1;
    }
    i = 0 as ::core::ffi::c_int;
    '_not_found: {
        while i < symmetry.size {
            is_found = 0 as ::core::ffi::c_int;
            j = 0 as ::core::ffi::c_int;
            while j < operation_index[0 as ::core::ffi::c_int as usize] {
                spgdb_get_operation(
                    &mut rot_db,
                    &mut trans_db,
                    operation_index[1 as ::core::ffi::c_int as usize] + j,
                );
                if mat_check_identity_matrix_i3(&symmetry.rot()[i as usize], &rot_db) != 0 {
                    transform_translation(&mut trans_db_prim, centering, &trans_db);
                    transform_translation(
                        &mut trans_prim,
                        centering,
                        &symmetry.trans()[i as usize],
                    );
                    transform_rotation(&mut rot_prim, centering, &rot_db);
                    k = 0 as ::core::ffi::c_int;
                    while k < 3 as ::core::ffi::c_int {
                        diff[k as usize] = trans_prim[k as usize] - trans_db_prim[k as usize]
                            + origin_shift[k as usize];
                        k += 1;
                    }
                    mat_multiply_matrix_vector_d3(&mut shift_rot, &rot_prim, origin_shift);
                    if hall_number > 0 as ::core::ffi::c_int
                        && cel_is_overlap(&diff, &shift_rot, primitive_lattice, symprec) != 0
                        || hall_number < 0 as ::core::ffi::c_int
                            && cel_layer_is_overlap(
                                &diff,
                                &shift_rot,
                                primitive_lattice,
                                &periodic_axes,
                                symprec,
                            ) != 0
                    {
                        if found_list[j as usize] == 0 {
                            found_list[j as usize] = 1 as ::core::ffi::c_int;
                            is_found = 1 as ::core::ffi::c_int;
                            break;
                        }
                    }
                }
                j += 1;
            }
            if is_found == 0 {
                break '_not_found;
            }
            i += 1;
        }
        return 1 as ::core::ffi::c_int;
    }
    return 0 as ::core::ffi::c_int;
}
#[cfg(feature = "dump_dbs")]
pub(crate) fn dump_all(path: &std::path::Path) -> std::io::Result<()> {
    use std::fs::File;
    use std::io::Write;
    std::fs::create_dir_all(path)?;
    let dump = |name: &str, bytes: &[u8]| -> std::io::Result<()> {
        let mut f = File::create(path.join(name))?;
        f.write_all(bytes)
    };
    dump("M_bcc.bin", bytemuck::bytes_of(M_bcc()))?;
    dump("M_fcc.bin", bytemuck::bytes_of(M_fcc()))?;
    dump("M_ac.bin", bytemuck::bytes_of(M_ac()))?;
    dump("M_bc.bin", bytemuck::bytes_of(M_bc()))?;
    dump("M_cc.bin", bytemuck::bytes_of(M_cc()))?;
    dump("M_rc.bin", bytemuck::bytes_of(M_rc()))?;
    dump("M_bcc_inv.bin", bytemuck::bytes_of(M_bcc_inv()))?;
    dump("M_fcc_inv.bin", bytemuck::bytes_of(M_fcc_inv()))?;
    dump("M_ac_inv.bin", bytemuck::bytes_of(M_ac_inv()))?;
    dump("M_bc_inv.bin", bytemuck::bytes_of(M_bc_inv()))?;
    dump("M_cc_inv.bin", bytemuck::bytes_of(M_cc_inv()))?;
    dump("M_rc_inv.bin", bytemuck::bytes_of(M_rc_inv()))?;
    dump("tricli_VSpU.bin", bytemuck::bytes_of(tricli_VSpU()))?;
    dump(
        "tricli_generators.bin",
        bytemuck::bytes_of(tricli_generators()),
    )?;
    dump("monocli_VSpU.bin", bytemuck::bytes_of(monocli_VSpU()))?;
    dump("monocli_A_VSpU.bin", bytemuck::bytes_of(monocli_A_VSpU()))?;
    dump("monocli_B_VSpU.bin", bytemuck::bytes_of(monocli_B_VSpU()))?;
    dump("monocli_C_VSpU.bin", bytemuck::bytes_of(monocli_C_VSpU()))?;
    dump("monocli_I_VSpU.bin", bytemuck::bytes_of(monocli_I_VSpU()))?;
    dump(
        "monocli_generators.bin",
        bytemuck::bytes_of(monocli_generators()),
    )?;
    dump("ortho_VSpU.bin", bytemuck::bytes_of(ortho_VSpU()))?;
    dump("ortho_F_VSpU.bin", bytemuck::bytes_of(ortho_F_VSpU()))?;
    dump("ortho_I_VSpU.bin", bytemuck::bytes_of(ortho_I_VSpU()))?;
    dump("ortho_A_VSpU.bin", bytemuck::bytes_of(ortho_A_VSpU()))?;
    dump("ortho_B_VSpU.bin", bytemuck::bytes_of(ortho_B_VSpU()))?;
    dump("ortho_C_VSpU.bin", bytemuck::bytes_of(ortho_C_VSpU()))?;
    dump(
        "ortho_generators.bin",
        bytemuck::bytes_of(ortho_generators()),
    )?;
    dump("tetra_VSpU.bin", bytemuck::bytes_of(tetra_VSpU()))?;
    dump("tetra_I_VSpU.bin", bytemuck::bytes_of(tetra_I_VSpU()))?;
    dump(
        "tetra_generators.bin",
        bytemuck::bytes_of(tetra_generators()),
    )?;
    dump("trigo_VSpU.bin", bytemuck::bytes_of(trigo_VSpU()))?;
    dump(
        "trigo_generators.bin",
        bytemuck::bytes_of(trigo_generators()),
    )?;
    dump("rhombo_h_VSpU.bin", bytemuck::bytes_of(rhombo_h_VSpU()))?;
    dump(
        "rhombo_h_generators.bin",
        bytemuck::bytes_of(rhombo_h_generators()),
    )?;
    dump("rhombo_p_VSpU.bin", bytemuck::bytes_of(rhombo_p_VSpU()))?;
    dump(
        "rhombo_p_generators.bin",
        bytemuck::bytes_of(rhombo_p_generators()),
    )?;
    dump("hexa_VSpU.bin", bytemuck::bytes_of(hexa_VSpU()))?;
    dump("hexa_generators.bin", bytemuck::bytes_of(hexa_generators()))?;
    dump("cubic_VSpU.bin", bytemuck::bytes_of(cubic_VSpU()))?;
    dump("cubic_F_VSpU.bin", bytemuck::bytes_of(cubic_F_VSpU()))?;
    dump("cubic_I_VSpU.bin", bytemuck::bytes_of(cubic_I_VSpU()))?;
    dump(
        "cubic_generators.bin",
        bytemuck::bytes_of(cubic_generators()),
    )?;
    Ok(())
}
