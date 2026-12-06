use crate::src::db::define_static_pod_slice;
use crate::src::spg_database::spgdb_remove_space;

define_static_pod_slice!(
    _POSITION_WYCKOFF_BYTES,
    position_wyckoff,
    ::core::ffi::c_int,
    532,
    "db/position_wyckoff.bin"
);

define_static_pod_slice!(
    _POSITION_LAYER_WYCKOFF_BYTES,
    position_layer_wyckoff,
    ::core::ffi::c_int,
    118,
    "db/position_layer_wyckoff.bin"
);

define_static_pod_slice!(
    _COORDINATES_FIRST_BYTES,
    coordinates_first,
    ::core::ffi::c_int,
    4096,
    "db/coordinates_first.bin"
);

define_static_pod_slice!(
    _MULTIPLICITIES_BYTES,
    multiplicities,
    ::core::ffi::c_int,
    4096,
    "db/multiplicities.bin"
);

define_static_pod_slice!(
    _SITE_SYMMETRY_SYMBOLS_BYTES,
    site_symmetry_symbols,
    [::core::ffi::c_char; 7],
    4096,
    "db/site_symmetry_symbols.bin"
);

pub(crate) fn ssmdb_get_coordinate(
    rot: &mut [[::core::ffi::c_int; 3]],
    trans: &mut [::core::ffi::c_double],
    index: ::core::ffi::c_int,
) -> ::core::ffi::c_int {
    let mut i: ::core::ffi::c_int;
    let rot_enc: ::core::ffi::c_int;
    let trans_enc: ::core::ffi::c_int;
    let mut rows: [::core::ffi::c_int; 3] = [0; 3];
    let mut trans_int: [::core::ffi::c_int; 3] = [0; 3];
    rot_enc = coordinates_first()[index as usize] % 91125 as ::core::ffi::c_int;
    rows[0 as ::core::ffi::c_int as usize] = rot_enc / 2025 as ::core::ffi::c_int;
    rows[1 as ::core::ffi::c_int as usize] =
        rot_enc % 2025 as ::core::ffi::c_int / 45 as ::core::ffi::c_int;
    rows[2 as ::core::ffi::c_int as usize] = rot_enc % 45 as ::core::ffi::c_int;
    i = 0 as ::core::ffi::c_int;
    while i < 3 as ::core::ffi::c_int {
        rot[i as usize][0 as ::core::ffi::c_int as usize] =
            rows[i as usize] / 9 as ::core::ffi::c_int - 2 as ::core::ffi::c_int;
        rot[i as usize][1 as ::core::ffi::c_int as usize] =
            rows[i as usize] % 9 as ::core::ffi::c_int / 3 as ::core::ffi::c_int
                - 1 as ::core::ffi::c_int;
        rot[i as usize][2 as ::core::ffi::c_int as usize] =
            rows[i as usize] % 3 as ::core::ffi::c_int - 1 as ::core::ffi::c_int;
        i += 1;
    }
    trans_enc = coordinates_first()[index as usize] / 91125 as ::core::ffi::c_int;
    trans_int[0 as ::core::ffi::c_int as usize] = trans_enc / 576 as ::core::ffi::c_int;
    trans_int[1 as ::core::ffi::c_int as usize] =
        trans_enc % 576 as ::core::ffi::c_int / 24 as ::core::ffi::c_int;
    trans_int[2 as ::core::ffi::c_int as usize] = trans_enc % 24 as ::core::ffi::c_int;
    i = 0 as ::core::ffi::c_int;
    while i < 3 as ::core::ffi::c_int {
        trans[i as usize] = trans_int[i as usize] as ::core::ffi::c_double
            / 24 as ::core::ffi::c_int as ::core::ffi::c_double;
        i += 1;
    }
    return multiplicities()[index as usize];
}
pub(crate) fn ssmdb_get_wyckoff_indices(
    indices: &mut [::core::ffi::c_int],
    index: ::core::ffi::c_int,
) {
    if index > 0 as ::core::ffi::c_int {
        indices[0 as ::core::ffi::c_int as usize] = position_wyckoff()[index as usize];
        indices[1 as ::core::ffi::c_int as usize] = position_wyckoff()
            [(index + 1 as ::core::ffi::c_int) as usize]
            - position_wyckoff()[index as usize];
    } else {
        indices[0 as ::core::ffi::c_int as usize] = position_layer_wyckoff()[-index as usize];
        indices[1 as ::core::ffi::c_int as usize] = position_layer_wyckoff()
            [(-index + 1 as ::core::ffi::c_int) as usize]
            - position_layer_wyckoff()[-index as usize];
    };
}
pub(crate) fn ssmdb_get_site_symmetry_symbol(
    symbol: &mut [::core::ffi::c_char],
    index: ::core::ffi::c_int,
) {
    let mut i: ::core::ffi::c_int;
    i = 0 as ::core::ffi::c_int;
    while i < 6 as ::core::ffi::c_int {
        symbol[i as usize] = site_symmetry_symbols()[index as usize][i as usize];
        i += 1;
    }
    symbol[6 as ::core::ffi::c_int as usize] = '\0' as ::core::ffi::c_char;
    spgdb_remove_space(symbol, 7 as ::core::ffi::c_int);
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
        "position_wyckoff.bin",
        bytemuck::cast_slice::<::core::ffi::c_int, u8>(position_wyckoff()),
    )?;
    dump(
        "position_layer_wyckoff.bin",
        bytemuck::cast_slice::<::core::ffi::c_int, u8>(position_layer_wyckoff()),
    )?;
    dump(
        "coordinates_first.bin",
        bytemuck::cast_slice::<::core::ffi::c_int, u8>(coordinates_first()),
    )?;
    dump(
        "multiplicities.bin",
        bytemuck::cast_slice::<::core::ffi::c_int, u8>(multiplicities()),
    )?;
    dump(
        "site_symmetry_symbols.bin",
        bytemuck::cast_slice::<[::core::ffi::c_char; 7], u8>(site_symmetry_symbols()),
    )?;
    Ok(())
}
