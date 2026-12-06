use crate::src::db::{define_static_pod, define_static_pod_slice};
use crate::src::types::MagneticSpacegroupType;

define_static_pod_slice!(
    _MAGNETIC_SPACEGROUP_TYPES_BYTES,
    magnetic_spacegroup_types,
    MagneticSpacegroupType,
    1652,
    "db/magnetic_spacegroup_types.bin"
);

define_static_pod!(
    _MAGNETIC_SPACEGROUP_HALL_MAPPING_BYTES,
    magnetic_spacegroup_hall_mapping,
    [[::core::ffi::c_int; 2]; 531],
    "db/magnetic_spacegroup_hall_mapping.bin"
);

define_static_pod!(
    _MAGNETIC_SPACEGROUP_UNI_MAPPING_BYTES,
    magnetic_spacegroup_uni_mapping,
    [[::core::ffi::c_int; 2]; 1652],
    "db/magnetic_spacegroup_uni_mapping.bin"
);

define_static_pod!(
    _MAGNETIC_SPACEGROUP_OPERATION_INDEX_BYTES,
    magnetic_spacegroup_operation_index,
    [[[::core::ffi::c_int; 2]; 18]; 1652],
    "db/magnetic_spacegroup_operation_index.bin"
);

define_static_pod_slice!(
    _MAGNETIC_SYMMETRY_OPERATIONS_BYTES,
    magnetic_symmetry_operations,
    ::core::ffi::c_int,
    76683,
    "db/magnetic_symmetry_operations.bin"
);

define_static_pod!(
    _ALTERNATIVE_TRANSFORMATIONS_BYTES,
    alternative_transformations,
    [[[::core::ffi::c_int; 7]; 18]; 1652],
    "db/alternative_transformations.bin"
);

pub(crate) fn dump_all(path: &std::path::Path) -> std::io::Result<()> {
    use std::fs::File;
    use std::io::Write;
    std::fs::create_dir_all(path)?;
    let dump = |name: &str, bytes: &[u8]| -> std::io::Result<()> {
        let mut f = File::create(path.join(name))?;
        f.write_all(bytes)
    };
    dump(
        "magnetic_spacegroup_types.bin",
        bytemuck::cast_slice::<MagneticSpacegroupType, u8>(magnetic_spacegroup_types()),
    )?;
    dump(
        "magnetic_spacegroup_hall_mapping.bin",
        bytemuck::bytes_of(magnetic_spacegroup_hall_mapping()),
    )?;
    dump(
        "magnetic_spacegroup_uni_mapping.bin",
        bytemuck::bytes_of(magnetic_spacegroup_uni_mapping()),
    )?;
    dump(
        "magnetic_spacegroup_operation_index.bin",
        bytemuck::bytes_of(magnetic_spacegroup_operation_index()),
    )?;
    dump(
        "magnetic_symmetry_operations.bin",
        bytemuck::cast_slice::<::core::ffi::c_int, u8>(magnetic_symmetry_operations()),
    )?;
    dump(
        "alternative_transformations.bin",
        bytemuck::bytes_of(alternative_transformations()),
    )?;
    Ok(())
}
