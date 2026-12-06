use crate::src::mathfunc::{
    mat_Dabs, mat_Dmod1, mat_Nint, mat_alloc_VecDBL, mat_cast_matrix_3d_to_3i, mat_copy_matrix_d3,
    mat_get_determinant_d3, mat_get_determinant_i3, mat_inverse_matrix_d3, mat_multiply_matrix_d3,
    mat_multiply_matrix_vector_d3, mat_multiply_matrix_vector_id3, mat_norm_squared_d3,
};
use crate::src::types::{Cell, SiteTensorType, VecDBL, COLLINEAR, NONCOLLINEAR};
use core::ffi::{c_double, c_int};

pub const INCREASE_RATE: c_double = 2.0f64;
pub const REDUCE_RATE: c_double = 0.95f64;
pub const NUM_ATTEMPT: c_int = 100 as c_int;

fn wrap_fractional(value: c_double) -> c_double {
    value - f64::from(mat_Nint(value))
}

impl Cell {
    fn set_cell_data(
        &mut self,
        lattice: [[c_double; 3]; 3],
        positions: &[[c_double; 3]],
        types: &[c_int],
    ) -> bool {
        if positions.len() != self.size as usize || types.len() != self.size as usize {
            return false;
        }
        self.lattice.copy_from_slice(&lattice);
        for ((dst_position, src_position), (dst_type, src_type)) in self
            .position
            .iter_mut()
            .zip(positions)
            .zip(self.types.iter_mut().zip(types))
        {
            *dst_position = [
                wrap_fractional(src_position[0]),
                wrap_fractional(src_position[1]),
                wrap_fractional(src_position[2]),
            ];
            *dst_type = *src_type;
        }
        true
    }
}

pub(crate) fn cel_alloc_cell(size: c_int, tensor_rank: SiteTensorType) -> Option<Box<Cell>> {
    Cell::new(size, tensor_rank)
}

pub(crate) fn cel_set_cell(
    cell: &mut Cell,
    lattice: &[[c_double; 3]; 3],
    position: &[[c_double; 3]],
    types: &[c_int],
) {
    cell.set_cell_data(*lattice, position, types);
}

pub(crate) fn cel_is_overlap(
    a: &[c_double; 3],
    b: &[c_double; 3],
    lattice: &[[c_double; 3]],
    symprec: c_double,
) -> c_int {
    let mut v_diff: [c_double; 3] = [0.; 3];
    let mut i: c_int = 0;
    while i < 3 as c_int {
        v_diff[i as usize] = a[i as usize] - b[i as usize];
        v_diff[i as usize] -= mat_Nint(v_diff[i as usize]) as c_double;
        i += 1;
    }
    let mut tmp: [c_double; 3] = [0.; 3];
    mat_multiply_matrix_vector_d3(&mut tmp, lattice, &v_diff);
    v_diff = tmp;
    if mat_norm_squared_d3(&v_diff).sqrt() < symprec {
        return 1 as c_int;
    } else {
        return 0 as c_int;
    };
}

pub(crate) fn cel_is_overlap_with_same_type(
    a: &[c_double; 3],
    b: &[c_double; 3],
    type_a: c_int,
    type_b: c_int,
    lattice: &[[c_double; 3]],
    symprec: c_double,
) -> c_int {
    if type_a == type_b {
        return cel_is_overlap(a, b, lattice, symprec);
    } else {
        return 0 as c_int;
    };
}

pub(crate) fn cel_any_overlap_with_same_type(cell: &Cell, symprec: c_double) -> c_int {
    let mut i: c_int = 0;
    let mut j: c_int;
    while i < cell.size {
        j = i + 1 as c_int;
        while j < cell.size {
            if cel_is_overlap_with_same_type(
                &cell.position[i as usize],
                &cell.position[j as usize],
                cell.types[i as usize],
                cell.types[j as usize],
                cell.lattice(),
                symprec,
            ) != 0
            {
                return 1 as c_int;
            }
            j += 1;
        }
        i += 1;
    }
    return 0 as c_int;
}

pub(crate) fn cel_layer_is_overlap(
    a: &[c_double; 3],
    b: &[c_double; 3],
    lattice: &[[c_double; 3]],
    periodic_axes: &[c_int],
    symprec: c_double,
) -> c_int {
    let mut v_diff: [c_double; 3] = [0.; 3];
    v_diff[0 as c_int as usize] = a[0 as c_int as usize] - b[0 as c_int as usize];
    v_diff[1 as c_int as usize] = a[1 as c_int as usize] - b[1 as c_int as usize];
    v_diff[2 as c_int as usize] = a[2 as c_int as usize] - b[2 as c_int as usize];
    v_diff[periodic_axes[0 as c_int as usize] as usize] -=
        mat_Nint(v_diff[periodic_axes[0 as c_int as usize] as usize]) as c_double;
    v_diff[periodic_axes[1 as c_int as usize] as usize] -=
        mat_Nint(v_diff[periodic_axes[1 as c_int as usize] as usize]) as c_double;
    let mut tmp: [c_double; 3] = [0.; 3];
    mat_multiply_matrix_vector_d3(&mut tmp, lattice, &v_diff);
    v_diff = tmp;
    if mat_norm_squared_d3(&v_diff).sqrt() < symprec {
        return 1 as c_int;
    } else {
        return 0 as c_int;
    };
}

pub(crate) fn cel_layer_is_overlap_with_same_type(
    a: &[c_double; 3],
    b: &[c_double; 3],
    type_a: c_int,
    type_b: c_int,
    lattice: &[[c_double; 3]],
    periodic_axes: &[c_int],
    symprec: c_double,
) -> c_int {
    if type_a == type_b {
        return cel_layer_is_overlap(a, b, lattice, periodic_axes, symprec);
    } else {
        return 0 as c_int;
    };
}

pub(crate) fn cel_trim_cell(
    mapping_table: &mut [c_int],
    trimmed_lattice: &[[c_double; 3]; 3],
    cell: &Cell,
    symprec: c_double,
) -> Option<Box<Cell>> {
    trim_cell(mapping_table, trimmed_lattice, cell, symprec)
}

fn trim_cell(
    mapping_table: &mut [c_int],
    trimmed_lattice: &[[c_double; 3]; 3],
    cell: &Cell,
    symprec: c_double,
) -> Option<Box<Cell>> {
    let mut tmp_mat_int: [[c_int; 3]; 3] = [[0; 3]; 3];
    let mut tmp_mat: [[c_double; 3]; 3] = [[0.; 3]; 3];

    let ratio =
        mat_Nint(mat_get_determinant_d3(cell.lattice()) / mat_get_determinant_d3(trimmed_lattice))
            .abs();
    mat_inverse_matrix_d3(&mut tmp_mat, trimmed_lattice, symprec);
    let mut product: [[c_double; 3]; 3] = [[0.; 3]; 3];
    mat_multiply_matrix_d3(&mut product, &tmp_mat, cell.lattice());
    tmp_mat = product;
    mat_cast_matrix_3d_to_3i(&mut tmp_mat_int, &tmp_mat);
    if mat_get_determinant_i3(&tmp_mat_int).abs() != ratio {
        eprintln!("spglib: Determinant of change of basis matrix has to be same as volume ratio.");
        return None;
    } else if cell.size / ratio * ratio != cell.size {
        eprintln!("spglib: atom number ratio is inconsistent.");
        return None;
    }
    let mut trimmed_cell = cel_alloc_cell(cell.size / ratio, cell.tensor_rank)?;
    let position = translate_atoms_in_trimmed_lattice(cell, &tmp_mat_int);
    let position = match position {
        Some(p) => p,
        None => {
            eprintln!("spglib: translate_atoms_in_trimmed_lattice failed.");
            return None;
        }
    };
    mat_copy_matrix_d3(trimmed_cell.lattice_mut(), trimmed_lattice);
    trimmed_cell.aperiodic_axis = cell.aperiodic_axis;
    let overlap_table =
        get_overlap_table(&position, cell.size, cell.types(), &trimmed_cell, symprec);
    let overlap_table = match overlap_table {
        Some(t) => t,
        None => {
            eprintln!("spglib: get_overlap_table failed.");
            return None;
        }
    };
    let mut index_atom: c_int = 0;
    let mut i: c_int = 0;
    while i < cell.size {
        if overlap_table[i as usize] == i {
            mapping_table[i as usize] = index_atom;
            trimmed_cell.types[index_atom as usize] = cell.types[i as usize];
            index_atom += 1;
        } else {
            mapping_table[i as usize] = mapping_table[overlap_table[i as usize] as usize];
        }
        i += 1;
    }
    set_positions_and_tensors(
        &mut trimmed_cell,
        &position,
        cell.tensor_rank,
        cell.tensors(),
        mapping_table,
        &overlap_table,
    );
    Some(trimmed_cell)
}

fn set_positions_and_tensors(
    trimmed_cell: &mut Cell,
    position: &VecDBL,
    tensor_rank: SiteTensorType,
    tensors: &[c_double],
    mapping_table: &[c_int],
    overlap_table: &[c_int],
) {
    let mut i: c_int = 0;
    let mut j: c_int;
    let mut k: c_int;
    let mut l: c_int;
    let multi: c_int;
    let mut atom_idx: c_int;
    while i < trimmed_cell.size {
        j = 0 as c_int;
        while j < 3 as c_int {
            trimmed_cell.position[i as usize][j as usize] = 0 as c_int as c_double;
            j += 1;
        }
        if tensor_rank as c_int == COLLINEAR as c_int {
            trimmed_cell.tensors[i as usize] = 0 as c_int as c_double;
        } else if tensor_rank as c_int == NONCOLLINEAR as c_int {
            j = 0 as c_int;
            while j < 3 as c_int {
                trimmed_cell.tensors[(3 as c_int * i + j) as usize] = 0 as c_int as c_double;
                j += 1;
            }
        }
        i += 1;
    }
    i = 0 as c_int;
    while i < position.size {
        j = mapping_table[i as usize];
        k = overlap_table[i as usize];
        l = 0 as c_int;
        while l < 3 as c_int {
            if mat_Dabs(position.vec[k as usize][l as usize] - position.vec[i as usize][l as usize])
                > 0.5f64
            {
                if position.vec[i as usize][l as usize] < position.vec[k as usize][l as usize] {
                    trimmed_cell.position[j as usize][l as usize] +=
                        position.vec[i as usize][l as usize] + 1 as c_int as c_double;
                } else {
                    trimmed_cell.position[j as usize][l as usize] +=
                        position.vec[i as usize][l as usize] - 1 as c_int as c_double;
                }
            } else {
                trimmed_cell.position[j as usize][l as usize] +=
                    position.vec[i as usize][l as usize];
            }
            l += 1;
        }
        i += 1;
    }
    i = 0 as c_int;
    while i < position.size {
        atom_idx = mapping_table[i as usize];
        if tensor_rank as c_int == COLLINEAR as c_int {
            trimmed_cell.tensors[atom_idx as usize] += tensors[i as usize];
        } else if tensor_rank as c_int == NONCOLLINEAR as c_int {
            j = 0 as c_int;
            while j < 3 as c_int {
                trimmed_cell.tensors[(3 as c_int * atom_idx + j) as usize] +=
                    tensors[(3 as c_int * i + j) as usize];
                j += 1;
            }
        }
        i += 1;
    }
    multi = position.size / trimmed_cell.size;
    i = 0 as c_int;
    while i < trimmed_cell.size {
        j = 0 as c_int;
        while j < 3 as c_int {
            trimmed_cell.position[i as usize][j as usize] /= multi as c_double;
            if j != trimmed_cell.aperiodic_axis {
                trimmed_cell.position[i as usize][j as usize] =
                    mat_Dmod1(trimmed_cell.position[i as usize][j as usize]);
            }
            j += 1;
        }
        if tensor_rank as c_int == COLLINEAR as c_int {
            trimmed_cell.tensors[i as usize] /= multi as c_double;
        } else if tensor_rank as c_int == NONCOLLINEAR as c_int {
            j = 0 as c_int;
            while j < 3 as c_int {
                trimmed_cell.tensors[(3 as c_int * i + j) as usize] /= multi as c_double;
                j += 1;
            }
        }
        i += 1;
    }
}

fn translate_atoms_in_trimmed_lattice(
    cell: &Cell,
    tmat_p_i: &[[c_int; 3]; 3],
) -> Option<Box<VecDBL>> {
    let mut position = mat_alloc_VecDBL(cell.size)?;
    let mut i: c_int = 0;
    while i < cell.size {
        mat_multiply_matrix_vector_id3(
            position.vec_mut(i as usize),
            tmat_p_i,
            &cell.position[i as usize],
        );
        let mut j: c_int = 0;
        while j < 3 as c_int {
            if j != cell.aperiodic_axis {
                position.vec[i as usize][j as usize] =
                    mat_Dmod1(position.vec[i as usize][j as usize]);
            }
            j += 1;
        }
        i += 1;
    }
    Some(position)
}

fn get_overlap_table(
    position: &VecDBL,
    cell_size: c_int,
    cell_types: &[c_int],
    trimmed_cell: &Cell,
    symprec: c_double,
) -> Option<Vec<c_int>> {
    let mut i: c_int;
    let mut j: c_int;
    let mut attempt: c_int;
    let mut num_overlap: c_int;
    let ratio: c_int;
    let mut lattice_rank: c_int;
    let mut trim_tolerance: c_double;
    let mut periodic_axes: [c_int; 3] = [0; 3];
    lattice_rank = 0 as c_int;
    i = 0 as c_int;
    while i < 3 as c_int {
        if i != trimmed_cell.aperiodic_axis {
            periodic_axes[lattice_rank as usize] = i;
            lattice_rank += 1;
        }
        i += 1;
    }
    trim_tolerance = symprec;
    ratio = cell_size / trimmed_cell.size;
    let mut overlap_table: Vec<c_int> = vec![0; cell_size as usize];
    attempt = 0 as c_int;
    let mut found = false;
    while attempt < NUM_ATTEMPT {
        i = 0 as c_int;
        while i < cell_size {
            overlap_table[i as usize] = i;
            j = 0 as c_int;
            while j < cell_size {
                if cell_types[i as usize] == cell_types[j as usize] {
                    if (lattice_rank == 3 as c_int
                        && cel_is_overlap(
                            position.vec(i as usize),
                            position.vec(j as usize),
                            trimmed_cell.lattice(),
                            trim_tolerance,
                        ) != 0)
                        || (lattice_rank == 2 as c_int
                            && cel_layer_is_overlap(
                                position.vec(i as usize),
                                position.vec(j as usize),
                                trimmed_cell.lattice(),
                                &periodic_axes,
                                trim_tolerance,
                            ) != 0)
                    {
                        if overlap_table[j as usize] == j {
                            overlap_table[i as usize] = j;
                            break;
                        }
                    }
                }
                j += 1;
            }
            i += 1;
        }
        i = 0 as c_int;
        loop {
            if i >= cell_size {
                found = true;
                break;
            }
            if overlap_table[i as usize] == i {
                num_overlap = 0 as c_int;
                j = 0 as c_int;
                while j < cell_size {
                    if i == overlap_table[j as usize] {
                        num_overlap += 1;
                    }
                    j += 1;
                }
                if num_overlap != ratio {
                    if num_overlap < ratio {
                        trim_tolerance *= INCREASE_RATE;
                        break;
                    } else if num_overlap > ratio {
                        trim_tolerance *= REDUCE_RATE;
                        break;
                    }
                }
            }
            i += 1;
        }
        if found {
            break;
        }
        attempt += 1;
    }
    if found {
        Some(overlap_table)
    } else {
        eprintln!("spglib: Could not trim cell well");
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::src::types::{COLLINEAR, NOSPIN};

    #[test]
    fn cel_set_cell_wraps_fractional_positions_safely() {
        let mut cell = Cell::new(2, NOSPIN).expect("cell");
        let lattice = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
        let positions = [[1.25, -0.75, 0.49], [-1.51, 2.51, 0.0]];
        let types = [6, 8];

        cel_set_cell(&mut cell, &lattice, &positions, &types);

        assert_eq!(cell.lattice, lattice);
        assert_positions_close(&cell.position, &[[0.25, 0.25, 0.49], [0.49, -0.49, 0.0]]);
        assert_eq!(cell.types, types);
    }

    #[test]
    fn cell_clone_preserves_tensors_without_rewrapping() {
        let mut cell = Cell::new(2, COLLINEAR).expect("cell");
        cell.position = [[0.25, -0.49, 0.0], [0.49, 0.25, -0.25]].to_vec();
        cell.types = vec![1, 2];
        cell.tensors = vec![1.5, -2.5];
        cell.aperiodic_axis = 1;

        let copy = cell.clone();

        assert_eq!(copy.position, cell.position);
        assert_eq!(copy.types, cell.types);
        assert_eq!(copy.tensors, cell.tensors);
        assert_eq!(copy.aperiodic_axis, 1);
    }

    fn assert_positions_close(actual: &[[f64; 3]], expected: &[[f64; 3]]) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            for (actual, expected) in actual.iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < 1.0e-12,
                    "expected {expected:?}, got {actual:?}"
                );
            }
        }
    }
}
