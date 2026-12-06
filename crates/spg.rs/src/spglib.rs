use crate::src::cell::{cel_alloc_cell, cel_any_overlap_with_same_type, cel_set_cell};
use crate::src::determination::{det_determine_all, det_free_container};
use crate::src::mathfunc::{
    mat_copy_matrix_d3, mat_copy_matrix_i3, mat_copy_vector_d3, mat_inverse_matrix_d3,
    mat_multiply_matrix_d3,
};
use crate::src::niggli::niggli_reduce;
use crate::src::pointgroup::ptg_get_pointgroup;
use crate::src::types::{Cell, ExactStructure, Primitive, Spacegroup, NOSPIN};

pub type SpglibError = ::core::ffi::c_uint;

pub const SPGERR_NIGGLI_FAILED: SpglibError = 6;

pub const SPGERR_ATOMS_TOO_CLOSE: SpglibError = 4;

pub const SPGERR_SPACEGROUP_SEARCH_FAILED: SpglibError = 1;
pub const SPGLIB_SUCCESS: SpglibError = 0;
#[derive(Clone)]
#[repr(C)]
pub struct SpglibDataset {
    pub spacegroup_number: ::core::ffi::c_int,
    pub hall_number: ::core::ffi::c_int,
    pub international_symbol: [::core::ffi::c_char; 11],
    pub hall_symbol: [::core::ffi::c_char; 17],
    pub choice: [::core::ffi::c_char; 6],
    pub transformation_matrix: [[::core::ffi::c_double; 3]; 3],
    pub origin_shift: [::core::ffi::c_double; 3],
    pub n_operations: ::core::ffi::c_int,
    pub rotations: Vec<[[::core::ffi::c_int; 3]; 3]>,
    pub translations: Vec<[::core::ffi::c_double; 3]>,
    pub n_atoms: ::core::ffi::c_int,
    pub wyckoffs: Vec<::core::ffi::c_int>,
    pub site_symmetry_symbols: Vec<[::core::ffi::c_char; 7]>,
    pub equivalent_atoms: Vec<::core::ffi::c_int>,
    pub crystallographic_orbits: Vec<::core::ffi::c_int>,
    pub primitive_lattice: [[::core::ffi::c_double; 3]; 3],
    pub mapping_to_primitive: Vec<::core::ffi::c_int>,
    pub n_std_atoms: ::core::ffi::c_int,
    pub std_lattice: [[::core::ffi::c_double; 3]; 3],
    pub std_types: Vec<::core::ffi::c_int>,
    pub std_positions: Vec<[::core::ffi::c_double; 3]>,
    pub std_rotation_matrix: [[::core::ffi::c_double; 3]; 3],
    pub std_mapping_to_primitive: Vec<::core::ffi::c_int>,
    pub pointgroup_symbol: [::core::ffi::c_char; 6],
}

use core::cell::Cell as StdCell;

thread_local! {
    static SPGLIB_ERROR_CODE: StdCell<SpglibError> = StdCell::new(SPGLIB_SUCCESS);
}

fn empty_dataset() -> SpglibDataset {
    SpglibDataset {
        spacegroup_number: 0,
        hall_number: 0,
        international_symbol: [0; 11],
        hall_symbol: [0; 17],
        choice: [0; 6],
        transformation_matrix: [[0.; 3]; 3],
        origin_shift: [0.; 3],
        n_operations: 0,
        rotations: Vec::new(),
        translations: Vec::new(),
        n_atoms: 0,
        wyckoffs: Vec::new(),
        site_symmetry_symbols: Vec::new(),
        equivalent_atoms: Vec::new(),
        crystallographic_orbits: Vec::new(),
        primitive_lattice: [[0.; 3]; 3],
        mapping_to_primitive: Vec::new(),
        n_std_atoms: 0,
        std_lattice: [[0.; 3]; 3],
        std_types: Vec::new(),
        std_positions: Vec::new(),
        std_rotation_matrix: [[0.; 3]; 3],
        std_mapping_to_primitive: Vec::new(),
        pointgroup_symbol: [0; 6],
    }
}

pub(crate) fn spg_get_dataset_owned(
    lattice: &[[::core::ffi::c_double; 3]; 3],
    positions: &[[::core::ffi::c_double; 3]],
    types: &[::core::ffi::c_int],
    symprec: ::core::ffi::c_double,
) -> Option<SpglibDataset> {
    if positions.len() != types.len() || positions.len() > ::core::ffi::c_int::MAX as usize {
        return None;
    }
    get_dataset(
        lattice,
        positions,
        types,
        positions.len() as ::core::ffi::c_int,
        0 as ::core::ffi::c_int,
        symprec,
        -1.0f64,
    )
}

pub(crate) fn spg_niggli_reduce(
    lattice: &mut [[::core::ffi::c_double; 3]; 3],
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let mut vals: [::core::ffi::c_double; 9] = [0.; 9];
    for i in 0..3 as ::core::ffi::c_int {
        for j in 0..3 as ::core::ffi::c_int {
            vals[(i * 3 as ::core::ffi::c_int + j) as usize] = lattice[i as usize][j as usize];
        }
    }
    let succeeded = niggli_reduce(&mut vals, symprec, -1 as ::core::ffi::c_int);
    if succeeded != 0 {
        for i in 0..3 as ::core::ffi::c_int {
            for j in 0..3 as ::core::ffi::c_int {
                lattice[i as usize][j as usize] = vals[(i * 3 as ::core::ffi::c_int + j) as usize];
            }
        }
        SPGLIB_ERROR_CODE.with(|c| c.set(SPGLIB_SUCCESS));
    } else {
        SPGLIB_ERROR_CODE.with(|c| c.set(SPGERR_NIGGLI_FAILED));
    }
    succeeded
}

pub(crate) fn spg_niggli_reduce_owned(
    mut lattice: [[::core::ffi::c_double; 3]; 3],
    symprec: ::core::ffi::c_double,
) -> Option<[[::core::ffi::c_double; 3]; 3]> {
    if spg_niggli_reduce(&mut lattice, symprec) != 0 {
        Some(lattice)
    } else {
        None
    }
}

fn get_dataset(
    lattice: &[[::core::ffi::c_double; 3]; 3],
    position: &[[::core::ffi::c_double; 3]],
    types: &[::core::ffi::c_int],
    num_atom: ::core::ffi::c_int,
    hall_number: ::core::ffi::c_int,
    symprec: ::core::ffi::c_double,
    angle_tolerance: ::core::ffi::c_double,
) -> Option<SpglibDataset> {
    let mut dataset = empty_dataset();
    let mut cell = match cel_alloc_cell(num_atom, NOSPIN) {
        Some(c) => c,
        None => {
            SPGLIB_ERROR_CODE.with(|c| c.set(SPGERR_SPACEGROUP_SEARCH_FAILED));
            return None;
        }
    };
    cel_set_cell(&mut cell, lattice, position, types);
    if cel_any_overlap_with_same_type(&cell, symprec) != 0 {
        SPGLIB_ERROR_CODE.with(|c| c.set(SPGERR_ATOMS_TOO_CLOSE));
        return None;
    }
    let container = det_determine_all(&cell, hall_number, symprec, angle_tolerance);
    if let Some(container) = container {
        let result = set_dataset(
            &mut dataset,
            &cell,
            container.primitive.as_ref().unwrap(),
            container.spacegroup.as_ref().unwrap(),
            container.exact_structure.as_ref().unwrap(),
        );
        det_free_container(Some(container));
        if result != 0 {
            SPGLIB_ERROR_CODE.with(|c| c.set(SPGLIB_SUCCESS));
            return Some(dataset);
        }
    }
    SPGLIB_ERROR_CODE.with(|c| c.set(SPGERR_SPACEGROUP_SEARCH_FAILED));
    None
}

fn set_dataset(
    dataset: &mut SpglibDataset,
    cell: &Cell,
    primitive: &Primitive,
    spacegroup: &Spacegroup,
    exstr: &ExactStructure,
) -> ::core::ffi::c_int {
    let mut inv_lat: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    dataset.n_atoms = cell.size;
    dataset.spacegroup_number = spacegroup.number;
    dataset.hall_number = spacegroup.hall_number;
    dataset.international_symbol = spacegroup.international_short;
    dataset.hall_symbol = spacegroup.hall_symbol;
    dataset.choice = spacegroup.choice;
    mat_inverse_matrix_d3(
        &mut inv_lat,
        &spacegroup.bravais_lattice,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
    );
    mat_multiply_matrix_d3(&mut dataset.transformation_matrix, &inv_lat, cell.lattice());
    mat_copy_vector_d3(&mut dataset.origin_shift, &spacegroup.origin_shift);
    dataset.n_operations = exstr.symmetry.as_ref().unwrap().size;
    dataset.rotations =
        vec![<[[::core::ffi::c_int; 3]; 3]>::default(); dataset.n_operations as usize];
    dataset.translations =
        vec![<[::core::ffi::c_double; 3]>::default(); dataset.n_operations as usize];
    for i in 0..dataset.n_operations {
        mat_copy_matrix_i3(
            &mut dataset.rotations[i as usize],
            &exstr.symmetry.as_ref().unwrap().rot()[i as usize],
        );
        mat_copy_vector_d3(
            &mut dataset.translations[i as usize],
            &exstr.symmetry.as_ref().unwrap().trans()[i as usize],
        );
    }
    dataset.wyckoffs = vec![::core::ffi::c_int::default(); dataset.n_atoms as usize];
    dataset.site_symmetry_symbols =
        vec![<[::core::ffi::c_char; 7]>::default(); dataset.n_atoms as usize];
    dataset.equivalent_atoms = vec![::core::ffi::c_int::default(); dataset.n_atoms as usize];
    dataset.crystallographic_orbits = vec![::core::ffi::c_int::default(); dataset.n_atoms as usize];
    for i in 0..dataset.n_atoms {
        dataset.wyckoffs[i as usize] = exstr.wyckoffs[i as usize];
        dataset.site_symmetry_symbols[i as usize] = exstr.site_symmetry_symbols[i as usize];
        dataset.equivalent_atoms[i as usize] = exstr.equivalent_atoms[i as usize];
        dataset.crystallographic_orbits[i as usize] = exstr.crystallographic_orbits[i as usize];
    }
    dataset.mapping_to_primitive = vec![::core::ffi::c_int::default(); dataset.n_atoms as usize];
    mat_copy_matrix_d3(
        &mut dataset.primitive_lattice,
        primitive.cell_ref().unwrap().lattice(),
    );
    for i in 0..dataset.n_atoms {
        dataset.mapping_to_primitive[i as usize] = primitive.mapping_table()[i as usize];
    }
    dataset.n_std_atoms = exstr.bravais.as_ref().unwrap().size;
    mat_copy_matrix_d3(
        &mut dataset.std_lattice,
        exstr.bravais.as_ref().unwrap().lattice(),
    );
    dataset.std_positions =
        vec![<[::core::ffi::c_double; 3]>::default(); dataset.n_std_atoms as usize];
    dataset.std_types = vec![::core::ffi::c_int::default(); dataset.n_std_atoms as usize];
    dataset.std_mapping_to_primitive =
        vec![::core::ffi::c_int::default(); dataset.n_std_atoms as usize];
    for i in 0..dataset.n_std_atoms {
        mat_copy_vector_d3(
            &mut dataset.std_positions[i as usize],
            &exstr.bravais.as_ref().unwrap().position[i as usize],
        );
        dataset.std_types[i as usize] = exstr.bravais.as_ref().unwrap().types[i as usize];
        dataset.std_mapping_to_primitive[i as usize] = exstr.std_mapping_to_primitive[i as usize];
    }
    mat_copy_matrix_d3(&mut dataset.std_rotation_matrix, &exstr.rotation);
    let pointgroup = ptg_get_pointgroup(spacegroup.pointgroup_number);
    dataset.pointgroup_symbol = pointgroup.symbol;
    1 as ::core::ffi::c_int
}
