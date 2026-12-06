use crate::src::types::{Cell, Primitive, VecDBL};
use crate::src::{
    cell::cel_trim_cell,
    delaunay::{del_delaunay_reduce, del_layer_delaunay_reduce},
    mathfunc::{
        mat_Dmod1, mat_Nint, mat_alloc_VecDBL, mat_cast_matrix_3d_to_3i, mat_cast_matrix_3i_to_3d,
        mat_copy_matrix_d3, mat_copy_vector_d3, mat_get_determinant_d3, mat_get_determinant_i3,
        mat_inverse_matrix_d3, mat_multiply_matrix_d3, mat_multiply_matrix_vector_d3,
    },
    symmetry::{sym_get_pure_translation, sym_reduce_pure_translation},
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
pub const NUM_ATTEMPT: ::core::ffi::c_int = 20 as ::core::ffi::c_int;
pub(crate) fn prm_alloc_primitive(size: ::core::ffi::c_int) -> Option<Box<Primitive>> {
    let mapping_table = if size > 0 {
        vec![-1 as ::core::ffi::c_int; size as usize]
    } else {
        Vec::new()
    };
    Some(Box::new(Primitive {
        cell: None,
        mapping_table,
        tolerance: 0 as ::core::ffi::c_int as ::core::ffi::c_double,
        angle_tolerance: -1.0f64,
        orig_lattice: Vec::new(),
    }))
}

pub(crate) fn prm_get_primitive(
    cell: &Cell,
    symprec: ::core::ffi::c_double,
    angle_tolerance: ::core::ffi::c_double,
) -> Option<Box<Primitive>> {
    get_primitive(cell, symprec, angle_tolerance)
}
pub(crate) fn prm_get_primitive_with_pure_trans(
    primitive: &mut Primitive,
    cell: &Cell,
    pure_trans: &VecDBL,
    symprec: ::core::ffi::c_double,
    angle_tolerance: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let mut i: ::core::ffi::c_int;
    if pure_trans.size == 1 as ::core::ffi::c_int {
        primitive.set_cell(get_cell_with_smallest_lattice(cell, symprec));
        if primitive.cell.is_none() {
            return 0 as ::core::ffi::c_int;
        }
        i = 0 as ::core::ffi::c_int;
        while i < cell.size {
            primitive.mapping_table[i as usize] = i;
            i += 1;
        }
    } else {
        let new_cell = {
            let mapping_table = primitive.mapping_table_mut();
            get_primitive_cell(mapping_table, cell, pure_trans, symprec, angle_tolerance)
        };
        primitive.set_cell(new_cell);
        if primitive.cell.is_none() {
            return 0 as ::core::ffi::c_int;
        }
    }
    primitive.tolerance = symprec;
    primitive.angle_tolerance = angle_tolerance;
    primitive.orig_lattice = vec![<[::core::ffi::c_double; 3]>::default(); 3];
    mat_copy_matrix_d3(primitive.orig_lattice_mut(), cell.lattice());
    return 1 as ::core::ffi::c_int;
}

fn get_primitive(
    cell: &Cell,
    symprec: ::core::ffi::c_double,
    angle_tolerance: ::core::ffi::c_double,
) -> Option<Box<Primitive>> {
    let mut attempt: ::core::ffi::c_int = 0;
    let mut tolerance: ::core::ffi::c_double = symprec;
    let mut primitive = prm_alloc_primitive(cell.size)?;
    '_found: {
        while attempt < NUM_ATTEMPT {
            if let Some(pure_trans) = sym_get_pure_translation(cell, tolerance) {
                if prm_get_primitive_with_pure_trans(
                    &mut primitive,
                    cell,
                    &pure_trans,
                    tolerance,
                    angle_tolerance,
                ) != 0
                {
                    break '_found;
                }
            }
            tolerance *= REDUCE_RATE;
            attempt += 1;
        }
        return None;
    }
    Some(primitive)
}
fn get_cell_with_smallest_lattice(
    cell: &Cell,
    symprec: ::core::ffi::c_double,
) -> Option<Box<Cell>> {
    let mut i: ::core::ffi::c_int;
    let mut j: ::core::ffi::c_int;
    let aperiodic_axis: ::core::ffi::c_int = cell.aperiodic_axis;
    let mut min_lat: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut trans_mat: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut inv_lat: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];

    if aperiodic_axis == -1 as ::core::ffi::c_int
        && del_delaunay_reduce(&mut min_lat, cell.lattice(), symprec) == 0
        || aperiodic_axis != -1 as ::core::ffi::c_int
            && del_layer_delaunay_reduce(&mut min_lat, cell.lattice(), aperiodic_axis, symprec) == 0
    {
        return None;
    }
    mat_inverse_matrix_d3(
        &mut inv_lat,
        &min_lat,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
    );
    mat_multiply_matrix_d3(&mut trans_mat, &inv_lat, cell.lattice());
    let mut smallest_cell = Cell::new(cell.size, cell.tensor_rank)?;
    mat_copy_matrix_d3(smallest_cell.lattice_mut(), &min_lat);
    i = 0 as ::core::ffi::c_int;
    while i < cell.size {
        smallest_cell.types[i as usize] = cell.types[i as usize];
        mat_multiply_matrix_vector_d3(
            &mut smallest_cell.position[i as usize],
            &trans_mat,
            &cell.positions()[i as usize],
        );
        j = 0 as ::core::ffi::c_int;
        while j < 3 as ::core::ffi::c_int {
            if j == aperiodic_axis {
                smallest_cell.aperiodic_axis = j;
            } else {
                smallest_cell.position[i as usize][j as usize] =
                    mat_Dmod1(smallest_cell.position[i as usize][j as usize]);
            }
            j += 1;
        }
        i += 1;
    }
    Some(smallest_cell)
}
fn get_primitive_cell(
    mapping_table: &mut [::core::ffi::c_int],
    cell: &Cell,
    pure_trans: &VecDBL,
    symprec: ::core::ffi::c_double,
    angle_tolerance: ::core::ffi::c_double,
) -> Option<Box<Cell>> {
    let multi: ::core::ffi::c_int;
    let mut prim_lattice: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    multi = get_primitive_lattice_vectors(
        &mut prim_lattice,
        cell,
        pure_trans,
        symprec,
        angle_tolerance,
    );
    if multi != 0 {
        let primitive_cell = cel_trim_cell(mapping_table, &prim_lattice, cell, symprec);
        if let Some(cell) = primitive_cell {
            return Some(cell);
        }
    }
    None
}
fn get_primitive_lattice_vectors(
    prim_lattice: &mut [[::core::ffi::c_double; 3]],
    cell: &Cell,
    pure_trans: &VecDBL,
    symprec: ::core::ffi::c_double,
    angle_tolerance: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let mut i: ::core::ffi::c_int;
    let mut multi: ::core::ffi::c_int;
    let mut attempt: ::core::ffi::c_int;
    let mut tolerance: ::core::ffi::c_double = symprec;
    let mut vectors: Option<Box<VecDBL>>;
    let mut pure_trans_reduced: Option<Box<VecDBL>>;
    let mut tmp_vec: Option<Box<VecDBL>>;
    pure_trans_reduced = mat_alloc_VecDBL(pure_trans.size);
    if pure_trans_reduced.is_none() {
        return 0 as ::core::ffi::c_int;
    }
    i = 0 as ::core::ffi::c_int;
    while i < pure_trans.size {
        mat_copy_vector_d3(
            pure_trans_reduced.as_mut().unwrap().vec_mut(i as usize),
            pure_trans.vec(i as usize),
        );
        i += 1;
    }
    attempt = 0 as ::core::ffi::c_int;
    '_found: {
        while attempt < NUM_ATTEMPT {
            multi = pure_trans_reduced.as_ref().unwrap().size;
            vectors = get_translation_candidates(pure_trans_reduced.as_ref().unwrap());
            if vectors.is_none() {
                drop(pure_trans_reduced);
                return 0 as ::core::ffi::c_int;
            } else if find_primitive_lattice_vectors(
                prim_lattice,
                vectors.as_ref().unwrap(),
                cell,
                tolerance,
            ) != 0
            {
                drop(vectors);
                drop(pure_trans_reduced);
                let lattice_copy: [[::core::ffi::c_double; 3]; 3] =
                    [prim_lattice[0], prim_lattice[1], prim_lattice[2]];
                if cell.aperiodic_axis == -1 as ::core::ffi::c_int
                    && del_delaunay_reduce(prim_lattice, &lattice_copy, symprec) == 0
                    || cell.aperiodic_axis != -1 as ::core::ffi::c_int
                        && del_layer_delaunay_reduce(
                            prim_lattice,
                            &lattice_copy,
                            cell.aperiodic_axis,
                            symprec,
                        ) == 0
                {
                    return 0 as ::core::ffi::c_int;
                } else {
                    break '_found;
                }
            } else {
                tmp_vec = mat_alloc_VecDBL(multi);
                if tmp_vec.is_none() {
                    drop(vectors);
                    drop(pure_trans_reduced);
                    return 0 as ::core::ffi::c_int;
                } else {
                    i = 0 as ::core::ffi::c_int;
                    while i < multi {
                        mat_copy_vector_d3(
                            tmp_vec.as_mut().unwrap().vec_mut(i as usize),
                            pure_trans_reduced.as_ref().unwrap().vec(i as usize),
                        );
                        i += 1;
                    }
                    drop(pure_trans_reduced);
                    pure_trans_reduced = sym_reduce_pure_translation(
                        cell,
                        tmp_vec.as_ref().unwrap(),
                        tolerance,
                        angle_tolerance,
                    );
                    drop(tmp_vec);
                    drop(vectors);
                    if pure_trans_reduced.is_none() {
                        return 0 as ::core::ffi::c_int;
                    }

                    tolerance *= REDUCE_RATE;
                    attempt += 1;
                }
            }
        }
        drop(pure_trans_reduced);
        return 0 as ::core::ffi::c_int;
    }
    return multi;
}
fn find_primitive_lattice_vectors(
    prim_lattice: &mut [[::core::ffi::c_double; 3]],
    vectors: &VecDBL,
    cell: &Cell,
    symprec: ::core::ffi::c_double,
) -> ::core::ffi::c_int {
    let mut i: ::core::ffi::c_int;
    let mut j: ::core::ffi::c_int;
    let mut k: ::core::ffi::c_int;
    let size: ::core::ffi::c_int;
    let aperiodic_axis: ::core::ffi::c_int;
    let initial_volume: ::core::ffi::c_double;
    let mut volume: ::core::ffi::c_double;
    let mut relative_lattice: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut min_vectors: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut tmp_lattice: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut inv_mat_dbl: [[::core::ffi::c_double; 3]; 3] = [[0.; 3]; 3];
    let mut inv_mat_int: [[::core::ffi::c_int; 3]; 3] = [[0; 3]; 3];

    size = vectors.size;
    initial_volume = mat_Dabs(mat_get_determinant_d3(cell.lattice()));
    aperiodic_axis = cell.aperiodic_axis;
    '_ret: {
        's_198: {
            if aperiodic_axis == -1 as ::core::ffi::c_int {
                i = 0 as ::core::ffi::c_int;
                loop {
                    if i >= size {
                        break 's_198;
                    }
                    j = i + 1 as ::core::ffi::c_int;
                    while j < size {
                        k = j + 1 as ::core::ffi::c_int;
                        while k < size {
                            mat_multiply_matrix_vector_d3(
                                &mut tmp_lattice[0 as usize],
                                cell.lattice(),
                                vectors.vec(i as usize),
                            );
                            mat_multiply_matrix_vector_d3(
                                &mut tmp_lattice[1 as usize],
                                cell.lattice(),
                                vectors.vec(j as usize),
                            );
                            mat_multiply_matrix_vector_d3(
                                &mut tmp_lattice[2 as usize],
                                cell.lattice(),
                                vectors.vec(k as usize),
                            );
                            volume = mat_Dabs(mat_get_determinant_d3(&tmp_lattice));
                            if volume > symprec {
                                if mat_Nint(initial_volume / volume)
                                    == size - 2 as ::core::ffi::c_int
                                {
                                    mat_copy_vector_d3(
                                        &mut min_vectors[0 as usize],
                                        vectors.vec(i as usize),
                                    );
                                    mat_copy_vector_d3(
                                        &mut min_vectors[1 as usize],
                                        vectors.vec(j as usize),
                                    );
                                    mat_copy_vector_d3(
                                        &mut min_vectors[2 as usize],
                                        vectors.vec(k as usize),
                                    );
                                    break '_ret;
                                }
                            }
                            k += 1;
                        }
                        j += 1;
                    }
                    i += 1;
                }
            } else {
                k = size + aperiodic_axis - 3 as ::core::ffi::c_int;
                i = 0 as ::core::ffi::c_int;
                loop {
                    if i >= size {
                        break 's_198;
                    }
                    j = i + 1 as ::core::ffi::c_int;
                    while j < size {
                        if i != k && j != k {
                            mat_multiply_matrix_vector_d3(
                                &mut tmp_lattice[0 as usize],
                                cell.lattice(),
                                vectors.vec(i as usize),
                            );
                            mat_multiply_matrix_vector_d3(
                                &mut tmp_lattice[1 as usize],
                                cell.lattice(),
                                vectors.vec(j as usize),
                            );
                            mat_multiply_matrix_vector_d3(
                                &mut tmp_lattice[2 as usize],
                                cell.lattice(),
                                vectors.vec(k as usize),
                            );
                            volume = mat_Dabs(mat_get_determinant_d3(&tmp_lattice));
                            if volume > symprec {
                                if mat_Nint(initial_volume / volume)
                                    == size - 2 as ::core::ffi::c_int
                                {
                                    mat_copy_vector_d3(
                                        &mut min_vectors[0 as usize],
                                        vectors.vec(i as usize),
                                    );
                                    mat_copy_vector_d3(
                                        &mut min_vectors[1 as usize],
                                        vectors.vec(j as usize),
                                    );
                                    if aperiodic_axis == 2 as ::core::ffi::c_int {
                                        mat_copy_vector_d3(
                                            &mut min_vectors[2 as usize],
                                            vectors.vec(k as usize),
                                        );
                                    } else {
                                        let src = min_vectors[aperiodic_axis as usize];
                                        mat_copy_vector_d3(&mut min_vectors[2 as usize], &src);
                                        mat_copy_vector_d3(
                                            &mut min_vectors[aperiodic_axis as usize],
                                            vectors.vec(k as usize),
                                        );
                                    }
                                    break '_ret;
                                }
                            }
                        }
                        j += 1;
                    }
                    i += 1;
                }
            }
        }

        return 0 as ::core::ffi::c_int;
    }
    i = 0 as ::core::ffi::c_int;
    while i < 3 as ::core::ffi::c_int {
        j = 0 as ::core::ffi::c_int;
        while j < 3 as ::core::ffi::c_int {
            relative_lattice[j as usize][i as usize] = min_vectors[i as usize][j as usize];
            j += 1;
        }
        i += 1;
    }
    mat_inverse_matrix_d3(
        &mut inv_mat_dbl,
        &relative_lattice,
        0 as ::core::ffi::c_int as ::core::ffi::c_double,
    );
    mat_cast_matrix_3d_to_3i(&mut inv_mat_int, &inv_mat_dbl);
    if abs(mat_get_determinant_i3(&inv_mat_int)) == size - 2 as ::core::ffi::c_int {
        mat_cast_matrix_3i_to_3d(&mut inv_mat_dbl, &inv_mat_int);
        mat_inverse_matrix_d3(
            &mut relative_lattice,
            &inv_mat_dbl,
            0 as ::core::ffi::c_int as ::core::ffi::c_double,
        );
    } else {
        eprintln!("spglib: Primitive lattice cleaning is incomplete");
    }
    mat_multiply_matrix_d3(prim_lattice, cell.lattice(), &relative_lattice);
    return 1 as ::core::ffi::c_int;
}
fn get_translation_candidates(pure_trans: &VecDBL) -> Option<Box<VecDBL>> {
    let mut i: ::core::ffi::c_int;
    let mut j: ::core::ffi::c_int;
    let multi: ::core::ffi::c_int;
    multi = pure_trans.size;
    let mut vectors = mat_alloc_VecDBL(multi + 2 as ::core::ffi::c_int)?;
    i = 0 as ::core::ffi::c_int;
    while i < multi - 1 as ::core::ffi::c_int {
        mat_copy_vector_d3(
            vectors.vec_mut(i as usize),
            pure_trans.vec((i + 1 as ::core::ffi::c_int) as usize),
        );
        i += 1;
    }
    i = 0 as ::core::ffi::c_int;
    while i < 3 as ::core::ffi::c_int {
        j = 0 as ::core::ffi::c_int;
        while j < 3 as ::core::ffi::c_int {
            if i == j {
                vectors.vec_mut((i + multi - 1 as ::core::ffi::c_int) as usize)[j as usize] =
                    1 as ::core::ffi::c_int as ::core::ffi::c_double;
            } else {
                vectors.vec_mut((i + multi - 1 as ::core::ffi::c_int) as usize)[j as usize] =
                    0 as ::core::ffi::c_int as ::core::ffi::c_double;
            }
            j += 1;
        }
        i += 1;
    }
    return Some(vectors);
}
