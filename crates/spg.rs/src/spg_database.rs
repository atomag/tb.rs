use crate::src::db::{define_static_pod, define_static_pod_slice};
use crate::src::mathfunc::{mat_copy_matrix_i3, mat_copy_vector_d3};
use crate::src::types::{SpacegroupType, Symmetry};

define_static_pod_slice!(
    _SPACEGROUP_TYPES_BYTES,
    spacegroup_types,
    SpacegroupType,
    531,
    "db/spacegroup_types.bin"
);

define_static_pod_slice!(
    _SYMMETRY_OPERATIONS_BYTES,
    symmetry_operations,
    ::core::ffi::c_int,
    8147,
    "db/symmetry_operations.bin"
);

define_static_pod!(
    _SYMMETRY_OPERATION_INDEX_BYTES,
    symmetry_operation_index,
    [[::core::ffi::c_int; 2]; 531],
    "db/symmetry_operation_index.bin"
);

define_static_pod_slice!(
    _LAYER_GROUP_TYPES_BYTES,
    layer_group_types,
    SpacegroupType,
    117,
    "db/layer_group_types.bin"
);

define_static_pod!(
    _LAYER_SYMMETRY_OPERATION_INDEX_BYTES,
    layer_symmetry_operation_index,
    [[::core::ffi::c_int; 2]; 117],
    "db/layer_symmetry_operation_index.bin"
);

pub(crate) fn spgdb_decode_symmetry(
    rot: &mut [[::core::ffi::c_int; 3]],
    trans: &mut [::core::ffi::c_double],
    encoded: ::core::ffi::c_int,
) {
    let mut i: ::core::ffi::c_int;
    let mut j: ::core::ffi::c_int;
    let r: ::core::ffi::c_int;
    let t: ::core::ffi::c_int;
    let mut degit: ::core::ffi::c_int;
    r = encoded % 19683 as ::core::ffi::c_int;
    degit = 6561 as ::core::ffi::c_int;
    i = 0 as ::core::ffi::c_int;
    while i < 3 as ::core::ffi::c_int {
        j = 0 as ::core::ffi::c_int;
        while j < 3 as ::core::ffi::c_int {
            rot[i as usize][j as usize] =
                r % (degit * 3 as ::core::ffi::c_int) / degit - 1 as ::core::ffi::c_int;
            degit /= 3 as ::core::ffi::c_int;
            j += 1;
        }
        i += 1;
    }
    t = encoded / 19683 as ::core::ffi::c_int;
    degit = 144 as ::core::ffi::c_int;
    i = 0 as ::core::ffi::c_int;
    while i < 3 as ::core::ffi::c_int {
        trans[i as usize] = (t % (degit * 12 as ::core::ffi::c_int) / degit)
            as ::core::ffi::c_double
            / 12 as ::core::ffi::c_int as ::core::ffi::c_double;
        degit /= 12 as ::core::ffi::c_int;
        i += 1;
    }
}
pub(crate) fn spgdb_get_operation(
    rot: &mut [[::core::ffi::c_int; 3]],
    trans: &mut [::core::ffi::c_double],
    hall_number: ::core::ffi::c_int,
) -> ::core::ffi::c_int {
    spgdb_decode_symmetry(rot, trans, symmetry_operations()[hall_number as usize]);
    return 1 as ::core::ffi::c_int;
}
pub(crate) fn spgdb_get_operation_index(
    indices: &mut [::core::ffi::c_int],
    hall_number: ::core::ffi::c_int,
) {
    if hall_number > 0 as ::core::ffi::c_int {
        indices[0 as ::core::ffi::c_int as usize] =
            symmetry_operation_index()[hall_number as usize][0 as ::core::ffi::c_int as usize];
        indices[1 as ::core::ffi::c_int as usize] =
            symmetry_operation_index()[hall_number as usize][1 as ::core::ffi::c_int as usize];
    } else {
        indices[0 as ::core::ffi::c_int as usize] = layer_symmetry_operation_index()
            [-hall_number as usize][0 as ::core::ffi::c_int as usize];
        indices[1 as ::core::ffi::c_int as usize] = layer_symmetry_operation_index()
            [-hall_number as usize][1 as ::core::ffi::c_int as usize];
    };
}
pub(crate) fn spgdb_get_spacegroup_operations(
    hall_number: ::core::ffi::c_int,
) -> Option<Box<Symmetry>> {
    let mut i: ::core::ffi::c_int;
    let mut operation_index: [::core::ffi::c_int; 2] = [0; 2];
    let mut rot: [[::core::ffi::c_int; 3]; 3] = [[0; 3]; 3];
    let mut trans: [::core::ffi::c_double; 3] = [0.; 3];
    if hall_number == 0 as ::core::ffi::c_int
        || (530 as ::core::ffi::c_int) < hall_number
        || hall_number < -116 as ::core::ffi::c_int
    {
        return None;
    }
    spgdb_get_operation_index(&mut operation_index, hall_number);
    let mut symmetry = Symmetry::new(operation_index[0 as ::core::ffi::c_int as usize])?;
    i = 0 as ::core::ffi::c_int;
    while i < operation_index[0 as ::core::ffi::c_int as usize] {
        spgdb_get_operation(
            &mut rot,
            &mut trans,
            operation_index[1 as ::core::ffi::c_int as usize] + i,
        );
        mat_copy_matrix_i3(&mut symmetry.rot_mut()[i as usize], &rot);
        mat_copy_vector_d3(&mut symmetry.trans_mut()[i as usize], &trans);
        i += 1;
    }
    return Some(symmetry);
}
pub(crate) fn spgdb_get_spacegroup_type(hall_number: ::core::ffi::c_int) -> SpacegroupType {
    let position: ::core::ffi::c_int;
    let mut spgtype: SpacegroupType;
    if (0 as ::core::ffi::c_int) < hall_number && hall_number < 531 as ::core::ffi::c_int {
        spgtype = spacegroup_types()[hall_number as usize];
    } else if (-117 as ::core::ffi::c_int) < hall_number && hall_number < 0 as ::core::ffi::c_int {
        spgtype = layer_group_types()[-hall_number as usize];
    } else {
        spgtype = spacegroup_types()[0 as ::core::ffi::c_int as usize];
    }
    spgdb_remove_space(&mut spgtype.schoenflies, 7 as ::core::ffi::c_int);
    position = spgdb_remove_space(&mut spgtype.hall_symbol, 17 as ::core::ffi::c_int);
    replace_equal_char(&mut spgtype.hall_symbol, position);
    spgdb_remove_space(&mut spgtype.international, 32 as ::core::ffi::c_int);
    spgdb_remove_space(&mut spgtype.international_full, 20 as ::core::ffi::c_int);
    spgdb_remove_space(&mut spgtype.international_short, 11 as ::core::ffi::c_int);
    spgdb_remove_space(&mut spgtype.choice, 6 as ::core::ffi::c_int);
    return spgtype;
}
pub(crate) fn spgdb_remove_space(
    symbol: &mut [::core::ffi::c_char],
    num_char: ::core::ffi::c_int,
) -> ::core::ffi::c_int {
    let mut i: ::core::ffi::c_int;
    i = num_char - 2 as ::core::ffi::c_int;
    while i > -1 as ::core::ffi::c_int {
        if symbol[i as usize] as ::core::ffi::c_int == ' ' as ::core::ffi::c_int {
            symbol[i as usize] = '\0' as ::core::ffi::c_char;
        } else {
            return i;
        }
        i -= 1;
    }
    return i;
}
fn replace_equal_char(symbol: &mut [::core::ffi::c_char], position: ::core::ffi::c_int) {
    let mut i: ::core::ffi::c_int;
    i = position;
    while i > -1 as ::core::ffi::c_int {
        if symbol[i as usize] as ::core::ffi::c_int == '=' as ::core::ffi::c_int {
            symbol[i as usize] = '"' as ::core::ffi::c_char;
        }
        i -= 1;
    }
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
    dump(
        "spacegroup_types.bin",
        &spacegroup_types_to_bytes(spacegroup_types()),
    )?;
    dump(
        "symmetry_operations.bin",
        bytemuck::cast_slice::<::core::ffi::c_int, u8>(symmetry_operations()),
    )?;
    dump(
        "symmetry_operation_index.bin",
        bytemuck::bytes_of(symmetry_operation_index()),
    )?;
    dump(
        "layer_group_types.bin",
        &spacegroup_types_to_bytes(layer_group_types()),
    )?;
    dump(
        "layer_symmetry_operation_index.bin",
        bytemuck::bytes_of(layer_symmetry_operation_index()),
    )?;
    Ok(())
}

/// Serialize a slice of `SpacegroupType` into a byte buffer that matches the
/// `#[repr(C)]` layout (fields in declaration order, with trailing padding
/// zeroed) so the output is byte-compatible with the on-disk `.bin` format.
#[cfg(feature = "dump_dbs")]
fn spacegroup_types_to_bytes(slice: &[SpacegroupType]) -> Vec<u8> {
    let elem_size = std::mem::size_of::<SpacegroupType>();
    let mut out = vec![0u8; slice.len() * elem_size];
    for (i, sgt) in slice.iter().enumerate() {
        let off = i * elem_size;
        let mut w = &mut out[off..];
        w = write_field(w, bytemuck::bytes_of(&sgt.number));
        w = write_field(w, bytemuck::bytes_of(&sgt.schoenflies));
        w = write_field(w, bytemuck::bytes_of(&sgt.hall_symbol));
        w = write_field(w, bytemuck::bytes_of(&sgt.international));
        w = write_field(w, bytemuck::bytes_of(&sgt.international_full));
        w = write_field(w, bytemuck::bytes_of(&sgt.international_short));
        w = write_field(w, bytemuck::bytes_of(&sgt.choice));
        w = write_field(w, bytemuck::bytes_of(&sgt.centering));
        write_field(w, bytemuck::bytes_of(&sgt.pointgroup_number));
        // trailing padding remains zeroed
    }
    out
}

#[cfg(feature = "dump_dbs")]
#[inline]
fn write_field<'a>(dst: &'a mut [u8], src: &[u8]) -> &'a mut [u8] {
    dst[..src.len()].copy_from_slice(src);
    &mut dst[src.len()..]
}
