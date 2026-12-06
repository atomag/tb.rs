use crate::src::mathfunc::{
    mat_Nint, mat_copy_matrix_d3, mat_multiply_matrix_vector_d3, mat_multiply_matrix_vector_id3,
    mat_norm_squared_d3,
};
use crate::src::types::{Cell, OverlapChecker};
use core::ffi::{c_double, c_int};

#[derive(Copy, Clone, Default)]
#[repr(C)]
pub struct ValueWithIndex {
    pub value: c_double,
    pub type_0: c_int,
    pub index: c_int,
}

#[inline(always)]
fn cartesian_norm(lat: &[[c_double; 3]], v: &[c_double; 3]) -> c_double {
    let mut temp: [c_double; 3] = [0.; 3];
    temp[0] = lat[0][0] * v[0] + lat[0][1] * v[1] + lat[0][2] * v[2];
    temp[1] = lat[1][0] * v[0] + lat[1][1] * v[1] + lat[1][2] * v[2];
    temp[2] = lat[2][0] * v[0] + lat[2][1] * v[1] + lat[2][2] * v[2];
    (temp[0] * temp[0] + temp[1] * temp[1] + temp[2] * temp[2]).sqrt()
}

#[inline(always)]
fn Nint(a: c_double) -> c_int {
    if a < 0.0f64 {
        (a - 0.5f64) as c_int
    } else {
        (a + 0.5f64) as c_int
    }
}

#[inline(always)]
fn has_overlap(
    a: &[c_double; 3],
    b: &[c_double; 3],
    lattice: &[[c_double; 3]],
    symprec: c_double,
) -> c_int {
    let mut v_diff: [c_double; 3] = [0.; 3];
    v_diff[0] = a[0] - b[0];
    v_diff[2] = a[2] - b[2];
    v_diff[1] = a[1] - b[1];
    v_diff[0] -= Nint(v_diff[0]) as c_double;
    v_diff[1] -= Nint(v_diff[1]) as c_double;
    v_diff[2] -= Nint(v_diff[2]) as c_double;
    if cartesian_norm(lattice, &v_diff) <= symprec {
        1
    } else {
        0
    }
}

#[inline(always)]
fn has_overlap_with_same_type(
    a: &[c_double; 3],
    b: &[c_double; 3],
    type_a: c_int,
    type_b: c_int,
    lattice: &[[c_double; 3]],
    symprec: c_double,
) -> c_int {
    if type_a == type_b {
        has_overlap(a, b, lattice, symprec)
    } else {
        0
    }
}

#[inline(always)]
fn layer_has_overlap(
    a: &[c_double; 3],
    b: &[c_double; 3],
    lattice: &[[c_double; 3]],
    periodic_axes: &[c_int],
    symprec: c_double,
) -> c_int {
    let mut v_diff: [c_double; 3] = [0.; 3];
    v_diff[0] = a[0] - b[0];
    v_diff[1] = a[1] - b[1];
    v_diff[2] = a[2] - b[2];
    v_diff[periodic_axes[0] as usize] -= Nint(v_diff[periodic_axes[0] as usize]) as c_double;
    v_diff[periodic_axes[1] as usize] -= Nint(v_diff[periodic_axes[1] as usize]) as c_double;
    if cartesian_norm(lattice, &v_diff) <= symprec {
        1
    } else {
        0
    }
}

#[inline(always)]
fn layer_has_overlap_with_same_type(
    a: &[c_double; 3],
    b: &[c_double; 3],
    type_a: c_int,
    type_b: c_int,
    lattice: &[[c_double; 3]],
    periodic_axes: &[c_int],
    symprec: c_double,
) -> c_int {
    if type_a == type_b {
        layer_has_overlap(a, b, lattice, periodic_axes, symprec)
    } else {
        0
    }
}

pub(crate) fn ovl_overlap_checker_init(cell: &Cell) -> Option<Box<OverlapChecker>> {
    let mut checker = overlap_checker_alloc(cell.size);
    mat_copy_matrix_d3(&mut checker.lattice, cell.lattice());
    let mut work = perm_argsort_work_malloc(cell.size);
    if argsort_by_lattice_point_distance(
        &mut checker.perm_temp,
        cell.lattice(),
        cell.positions(),
        cell.types(),
        &mut checker.distance_temp,
        &mut work,
        cell.size,
    ) == 0
    {
        return None;
    }
    permute_double_3(
        &mut checker.pos_sorted,
        cell.positions(),
        &checker.perm_temp,
        cell.size,
    );
    permute_int(
        &mut checker.types_sorted,
        cell.types(),
        &checker.perm_temp,
        cell.size,
    );
    let mut lattice_rank: c_int = 0;
    for i in 0..3 {
        if i != cell.aperiodic_axis {
            checker.periodic_axes[lattice_rank as usize] = i;
            lattice_rank += 1;
        }
    }
    Some(checker)
}

pub(crate) fn ovl_check_total_overlap(
    checker: &mut OverlapChecker,
    test_trans: &[c_double; 3],
    rot: &[[c_int; 3]],
    symprec: c_double,
    is_identity: c_int,
) -> c_int {
    let check: c_int;
    if check_possible_overlap(checker, test_trans, rot, symprec) == 0 {
        return 0;
    }
    let size = checker.size as usize;
    for i in 0..size {
        if is_identity != 0 {
            for k in 0..3 {
                checker.pos_temp_1[i][k] = checker.pos_sorted[i][k];
            }
        } else {
            mat_multiply_matrix_vector_id3(&mut checker.pos_temp_1[i], rot, &checker.pos_sorted[i]);
        }
        for k in 0..3 {
            checker.pos_temp_1[i][k] += test_trans[k];
        }
    }
    let mut work = perm_argsort_work_malloc(checker.size);
    if argsort_by_lattice_point_distance(
        &mut checker.perm_temp,
        &checker.lattice,
        &checker.pos_temp_1,
        &checker.types_sorted,
        &mut checker.distance_temp,
        &mut work,
        checker.size,
    ) == 0
    {
        return -1;
    }
    permute_double_3(
        &mut checker.pos_temp_2,
        &checker.pos_temp_1,
        &checker.perm_temp,
        checker.size,
    );
    check = check_total_overlap_for_sorted(
        &checker.lattice,
        &checker.pos_sorted,
        &checker.pos_temp_2,
        &checker.types_sorted,
        &checker.types_sorted,
        checker.size,
        symprec,
    );
    if check == -1 {
        return -1;
    }
    check
}

pub(crate) fn ovl_check_layer_total_overlap(
    checker: &mut OverlapChecker,
    test_trans: &[c_double; 3],
    rot: &[[c_int; 3]],
    symprec: c_double,
    is_identity: c_int,
) -> c_int {
    let check: c_int;
    if check_possible_overlap(checker, test_trans, rot, symprec) == 0 {
        return 0;
    }
    let size = checker.size as usize;
    for i in 0..size {
        if is_identity != 0 {
            for k in 0..3 {
                checker.pos_temp_1[i][k] = checker.pos_sorted[i][k];
            }
        } else {
            mat_multiply_matrix_vector_id3(&mut checker.pos_temp_1[i], rot, &checker.pos_sorted[i]);
        }
        for k in 0..3 {
            checker.pos_temp_1[i][k] += test_trans[k];
        }
    }
    let mut work = perm_argsort_work_malloc(checker.size);
    if argsort_by_lattice_point_distance(
        &mut checker.perm_temp,
        &checker.lattice,
        &checker.pos_temp_1,
        &checker.types_sorted,
        &mut checker.distance_temp,
        &mut work,
        checker.size,
    ) == 0
    {
        return -1;
    }
    permute_double_3(
        &mut checker.pos_temp_2,
        &checker.pos_temp_1,
        &checker.perm_temp,
        checker.size,
    );
    check = check_layer_total_overlap_for_sorted(
        &checker.lattice,
        &checker.pos_sorted,
        &checker.pos_temp_2,
        &checker.types_sorted,
        &checker.types_sorted,
        checker.size,
        &checker.periodic_axes,
        symprec,
    );
    if check == -1 {
        return -1;
    }
    check
}

fn perm_argsort_work_malloc(n: c_int) -> Vec<ValueWithIndex> {
    vec![ValueWithIndex::default(); n as usize]
}

fn perm_argsort(
    perm: &mut [c_int],
    types: &[c_int],
    values: &[c_double],
    work: &mut [ValueWithIndex],
    n: c_int,
) -> c_int {
    for i in 0..n as usize {
        work[i].value = values[i];
        work[i].index = i as c_int;
        work[i].type_0 = types[i];
    }
    work.sort_unstable_by(|a, b| {
        b.type_0.cmp(&a.type_0).then_with(|| {
            b.value
                .partial_cmp(&a.value)
                .unwrap_or(::core::cmp::Ordering::Equal)
        })
    });
    for i in 0..n as usize {
        perm[i] = work[i].index;
    }
    1
}

fn permute_int(data_out: &mut [c_int], data_in: &[c_int], perm: &[c_int], n: c_int) {
    for i in 0..n as usize {
        data_out[i] = data_in[perm[i] as usize];
    }
}

fn permute_double_3(
    data_out: &mut [[c_double; 3]],
    data_in: &[[c_double; 3]],
    perm: &[c_int],
    n: c_int,
) {
    for i in 0..n as usize {
        data_out[i] = data_in[perm[i] as usize];
    }
}

fn overlap_checker_alloc(size: c_int) -> Box<OverlapChecker> {
    Box::new(OverlapChecker {
        size,
        pos_temp_1: vec![[0.0f64; 3]; size as usize],
        pos_temp_2: vec![[0.0f64; 3]; size as usize],
        distance_temp: vec![0.0f64; size as usize],
        perm_temp: vec![0; size as usize],
        lattice: vec![[0.0f64; 3]; 3],
        pos_sorted: vec![[0.0f64; 3]; size as usize],
        types_sorted: vec![0; size as usize],
        periodic_axes: vec![0; 3],
    })
}

fn argsort_by_lattice_point_distance(
    perm: &mut [c_int],
    lattice: &[[c_double; 3]],
    positions: &[[c_double; 3]],
    types: &[c_int],
    distance_temp: &mut [c_double],
    work: &mut [ValueWithIndex],
    size: c_int,
) -> c_int {
    let mut diff: [c_double; 3] = [0.; 3];
    for i in 0..size as usize {
        for k in 0..3 {
            let x = positions[i][k];
            diff[k] = x - mat_Nint(x) as c_double;
        }
        let diff_in = diff;
        mat_multiply_matrix_vector_d3(&mut diff, lattice, &diff_in);
        distance_temp[i] = mat_norm_squared_d3(&diff);
    }
    perm_argsort(perm, types, distance_temp, work, size)
}

fn check_possible_overlap(
    checker: &mut OverlapChecker,
    test_trans: &[c_double; 3],
    rot: &[[c_int; 3]],
    symprec: c_double,
) -> c_int {
    let mut pos_rot: [c_double; 3] = [0.; 3];
    let max_search_num: c_int = 3;
    let search_num: c_int = if checker.size <= max_search_num {
        checker.size
    } else {
        max_search_num
    };
    for i_test in 0..search_num as usize {
        let type_rot = checker.types_sorted[i_test];
        mat_multiply_matrix_vector_id3(&mut pos_rot, rot, &checker.pos_sorted[i_test]);
        for k in 0..3 {
            pos_rot[k] += test_trans[k];
        }
        let mut is_found: c_int = 0;
        for i in 0..checker.size as usize {
            if has_overlap_with_same_type(
                &pos_rot,
                &checker.pos_sorted[i],
                type_rot,
                checker.types_sorted[i],
                &checker.lattice,
                symprec,
            ) != 0
            {
                is_found = 1;
                break;
            }
        }
        if is_found == 0 {
            return 0;
        }
    }
    1
}

fn check_total_overlap_for_sorted(
    lattice: &[[c_double; 3]],
    pos_original: &[[c_double; 3]],
    pos_rotated: &[[c_double; 3]],
    types_original: &[c_int],
    types_rotated: &[c_int],
    num_pos: c_int,
    symprec: c_double,
) -> c_int {
    let n = num_pos as usize;
    let mut found: Vec<c_int> = vec![0; n];
    let mut search_start: usize = 0;
    for i_orig in 0..n {
        while search_start < n && found[search_start] != 0 {
            search_start += 1;
        }
        let mut i_rot = search_start;
        while i_rot < n {
            if found[i_rot] == 0 {
                if has_overlap_with_same_type(
                    &pos_original[i_orig],
                    &pos_rotated[i_rot],
                    types_original[i_orig],
                    types_rotated[i_rot],
                    lattice,
                    symprec,
                ) != 0
                {
                    found[i_rot] = 1;
                    break;
                }
            }
            i_rot += 1;
        }
        if i_rot == n {
            return 0;
        }
    }
    1
}

fn check_layer_total_overlap_for_sorted(
    lattice: &[[c_double; 3]],
    pos_original: &[[c_double; 3]],
    pos_rotated: &[[c_double; 3]],
    types_original: &[c_int],
    types_rotated: &[c_int],
    num_pos: c_int,
    periodic_axes: &[c_int],
    symprec: c_double,
) -> c_int {
    let n = num_pos as usize;
    let mut found: Vec<c_int> = vec![0; n];
    let mut search_start: usize = 0;
    for i_orig in 0..n {
        while search_start < n && found[search_start] != 0 {
            search_start += 1;
        }
        let mut i_rot = search_start;
        while i_rot < n {
            if found[i_rot] == 0 {
                if layer_has_overlap_with_same_type(
                    &pos_original[i_orig],
                    &pos_rotated[i_rot],
                    types_original[i_orig],
                    types_rotated[i_rot],
                    lattice,
                    periodic_axes,
                    symprec,
                ) != 0
                {
                    found[i_rot] = 1;
                    break;
                }
            }
            i_rot += 1;
        }
        if i_rot == n {
            return 0;
        }
    }
    1
}
