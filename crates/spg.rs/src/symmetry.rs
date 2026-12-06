use crate::ffi::*;
use crate::src::types::{Cell, PointSymmetry, Symmetry, VecDBL};
pub const ANGLE_REDUCE_RATE: c_double = 0.95f64;
pub const SIN_DTHETA2_CUTOFF: c_double = 1e-12f64;
pub const NUM_ATTEMPT: c_int = 100;
pub const PI: c_double = 3.14159265358979323846f64;
static relative_axes: [[c_int; 3]; 26] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [-1, 0, 0],
    [0, -1, 0],
    [0, 0, -1],
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 0],
    [0, -1, -1],
    [-1, 0, -1],
    [-1, -1, 0],
    [0, 1, -1],
    [-1, 0, 1],
    [1, -1, 0],
    [0, -1, 1],
    [1, 0, -1],
    [-1, 1, 0],
    [1, 1, 1],
    [-1, -1, -1],
    [-1, 1, 1],
    [1, -1, 1],
    [1, 1, -1],
    [1, -1, -1],
    [-1, 1, -1],
    [-1, -1, 1],
];
static identity: [[c_int; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

pub(crate) fn sym_get_operation(
    cell: &Cell,
    symprec: c_double,
    angle_tolerance: c_double,
) -> Option<Box<Symmetry>> {
    get_operations(cell, symprec, angle_tolerance)
}

pub(crate) fn sym_reduce_operation(
    cell: &Cell,
    symmetry: &Symmetry,
    symprec: c_double,
    angle_tolerance: c_double,
) -> Option<Box<Symmetry>> {
    reduce_operation(cell, symmetry, symprec, angle_tolerance, 0)
}

pub(crate) fn sym_get_pure_translation(cell: &Cell, symprec: c_double) -> Option<Box<VecDBL>> {
    let pure_trans = if cell.aperiodic_axis == -1 {
        get_translation(&identity, cell, symprec, 1)
    } else {
        get_layer_translation(&identity, cell, symprec, 1)
    };
    let pure_trans = pure_trans?;
    let multi = pure_trans.size;
    if cell.size / multi * multi != cell.size {
        eprintln!("spglib: Finding pure translation failed.");
        eprintln!("        cell->size {}, multi {}", cell.size, multi);
    }
    Some(pure_trans)
}

pub(crate) fn sym_reduce_pure_translation(
    cell: &Cell,
    pure_trans: &VecDBL,
    symprec: c_double,
    angle_tolerance: c_double,
) -> Option<Box<VecDBL>> {
    let multi = pure_trans.size;
    let mut symmetry = Symmetry::new(multi)?;
    for i in 0..multi as usize {
        crate::src::mathfunc::mat_copy_matrix_i3(&mut symmetry.rot[i], &identity);
        crate::src::mathfunc::mat_copy_vector_d3(&mut symmetry.trans[i], pure_trans.vec(i));
    }
    let symmetry_reduced = reduce_operation(cell, &symmetry, symprec, angle_tolerance, 1)?;
    let multi = symmetry_reduced.size;
    let mut pure_trans_reduced = crate::src::mathfunc::mat_alloc_VecDBL(multi)?;
    for i in 0..multi as usize {
        crate::src::mathfunc::mat_copy_vector_d3(
            pure_trans_reduced.vec_mut(i),
            &symmetry_reduced.trans[i],
        );
    }
    Some(pure_trans_reduced)
}

fn get_operations(
    primitive: &Cell,
    symprec: c_double,
    angle_symprec: c_double,
) -> Option<Box<Symmetry>> {
    let lattice_sym = get_lattice_symmetry(primitive, symprec, angle_symprec);
    if lattice_sym.size == 0 {
        return None;
    }
    get_space_group_operations(&lattice_sym, primitive, symprec)
}

fn reduce_operation(
    primitive: &Cell,
    symmetry: &Symmetry,
    symprec: c_double,
    angle_symprec: c_double,
    is_pure_trans: c_int,
) -> Option<Box<Symmetry>> {
    let mut num_sym: c_int;
    let mut point_symmetry: PointSymmetry = PointSymmetry {
        rot: [[[0; 3]; 3]; 48],
        size: 0,
    };

    if is_pure_trans != 0 {
        point_symmetry.size = 1;
        crate::src::mathfunc::mat_copy_matrix_i3(&mut point_symmetry.rot[0], &identity);
    } else {
        point_symmetry = get_lattice_symmetry(primitive, symprec, angle_symprec);
        if point_symmetry.size == 0 {
            return None;
        }
    }

    let mut rot = crate::src::mathfunc::mat_alloc_MatINT(symmetry.size)?;
    let mut trans = crate::src::mathfunc::mat_alloc_VecDBL(symmetry.size)?;

    num_sym = 0;
    for i in 0..point_symmetry.size as usize {
        for j in 0..symmetry.size as usize {
            if crate::src::mathfunc::mat_check_identity_matrix_i3(
                &point_symmetry.rot[i],
                &symmetry.rot[j],
            ) != 0
            {
                if is_overlap_all_atoms(&symmetry.trans[j], &symmetry.rot[j], primitive, symprec, 0)
                    != 0
                {
                    crate::src::mathfunc::mat_copy_matrix_i3(
                        rot.mat_mut(num_sym as usize),
                        &symmetry.rot[j],
                    );
                    crate::src::mathfunc::mat_copy_vector_d3(
                        trans.vec_mut(num_sym as usize),
                        &symmetry.trans[j],
                    );
                    num_sym += 1;
                }
            }
        }
    }

    let mut sym_reduced = Symmetry::new(num_sym)?;
    for i in 0..num_sym as usize {
        crate::src::mathfunc::mat_copy_matrix_i3(&mut sym_reduced.rot[i], rot.mat(i));
        crate::src::mathfunc::mat_copy_vector_d3(&mut sym_reduced.trans[i], trans.vec(i));
    }
    Some(sym_reduced)
}

fn get_translation(
    rot: &[[c_int; 3]; 3],
    cell: &Cell,
    symprec: c_double,
    is_identity: c_int,
) -> Option<Box<VecDBL>> {
    let mut is_found: Vec<c_int> = vec![0; cell.size as usize];
    let mut origin: [c_double; 3] = [0.; 3];

    let min_atom_index = get_index_with_least_atoms(cell);
    if min_atom_index == -1 {
        return None;
    }

    crate::src::mathfunc::mat_multiply_matrix_vector_id3(
        &mut origin,
        rot,
        &cell.position[min_atom_index as usize],
    );
    let num_trans = search_translation_part(
        &mut is_found,
        cell,
        rot,
        min_atom_index,
        &origin,
        symprec,
        is_identity,
    );
    if num_trans == -1 || num_trans == 0 {
        return None;
    }
    let mut trans = crate::src::mathfunc::mat_alloc_VecDBL(num_trans)?;
    let mut k = 0;
    for i in 0..cell.size as usize {
        if is_found[i] != 0 {
            for j in 0..3 {
                trans.vec[k][j] = cell.position[i][j] - origin[j];
                trans.vec[k][j] = crate::src::mathfunc::mat_Dmod1(trans.vec[k][j]);
            }
            k += 1;
        }
    }
    Some(trans)
}

fn search_translation_part(
    atoms_found: &mut [c_int],
    cell: &Cell,
    rot: &[[c_int; 3]; 3],
    min_atom_index: c_int,
    origin: &[c_double; 3],
    symprec: c_double,
    is_identity: c_int,
) -> c_int {
    let mut num_trans: c_int = 0;
    let mut trans: [c_double; 3] = [0.; 3];
    let mut checker = match crate::src::overlap::ovl_overlap_checker_init(cell) {
        Some(c) => c,
        None => return -1,
    };
    for i in 0..cell.size as usize {
        if atoms_found[i] == 0 {
            if cell.types[i] == cell.types[min_atom_index as usize] {
                for j in 0..3 {
                    trans[j] = cell.position[i][j] - origin[j];
                }
                let is_overlap = crate::src::overlap::ovl_check_total_overlap(
                    &mut checker,
                    &trans,
                    rot,
                    symprec,
                    is_identity,
                );
                if is_overlap == -1 {
                    return -1;
                }
                if is_overlap != 0 {
                    atoms_found[i] = 1;
                    num_trans += 1;
                    if is_identity != 0 {
                        num_trans += search_pure_translations(atoms_found, cell, &trans, symprec);
                    }
                }
            }
        }
    }
    num_trans
}

fn search_pure_translations(
    atoms_found: &mut [c_int],
    cell: &Cell,
    trans: &[c_double; 3],
    symprec: c_double,
) -> c_int {
    let mut num_trans: c_int;
    let mut i_atom: c_int;
    let mut initial_atom: c_int;
    let copy_atoms_found: Vec<c_int> = atoms_found.to_vec();
    let mut vec: [c_double; 3] = [0.; 3];
    num_trans = 0;
    initial_atom = 0;
    while initial_atom < cell.size {
        if copy_atoms_found[initial_atom as usize] != 0 {
            i_atom = initial_atom;
            let mut i = 0;
            'inner: {
                while i < cell.size {
                    for j in 0..3 {
                        vec[j] = cell.position[i_atom as usize][j] + trans[j];
                    }
                    let mut j = 0;
                    while j < cell.size {
                        if crate::src::cell::cel_is_overlap_with_same_type(
                            &vec,
                            &cell.position[j as usize],
                            cell.types[i_atom as usize],
                            cell.types[j as usize],
                            cell.lattice(),
                            symprec,
                        ) != 0
                        {
                            if atoms_found[j as usize] == 0 {
                                atoms_found[j as usize] = 1;
                                num_trans += 1;
                            }
                            i_atom = j;
                            break;
                        } else {
                            j += 1;
                        }
                    }
                    if i_atom == initial_atom {
                        break 'inner;
                    }
                    i += 1;
                }
            }
        }
        initial_atom += 1;
    }
    return num_trans;
}

fn is_overlap_all_atoms(
    trans: &[c_double; 3],
    rot: &[[c_int; 3]; 3],
    cell: &Cell,
    symprec: c_double,
    is_identity: c_int,
) -> c_int {
    let mut checker = match crate::src::overlap::ovl_overlap_checker_init(cell) {
        Some(c) => c,
        None => return -1,
    };
    if cell.aperiodic_axis == -1 {
        crate::src::overlap::ovl_check_total_overlap(&mut checker, trans, rot, symprec, is_identity)
    } else {
        crate::src::overlap::ovl_check_layer_total_overlap(
            &mut checker,
            trans,
            rot,
            symprec,
            is_identity,
        )
    }
}

fn get_index_with_least_atoms(cell: &Cell) -> c_int {
    let mut mapping: Vec<c_int> = vec![0; cell.size as usize];
    for i in 0..cell.size as usize {
        for j in 0..cell.size as usize {
            if cell.types[i] == cell.types[j] {
                mapping[j] += 1;
                break;
            }
        }
    }
    let mut min = mapping[0];
    let mut min_index: c_int = 0;
    for i in 0..cell.size as usize {
        if min > mapping[i] && mapping[i] > 0 {
            min = mapping[i];
            min_index = i as c_int;
        }
    }
    min_index
}

fn get_layer_translation(
    rot: &[[c_int; 3]; 3],
    cell: &Cell,
    symprec: c_double,
    is_identity: c_int,
) -> Option<Box<VecDBL>> {
    let mut is_found: Vec<c_int> = vec![0; cell.size as usize];
    let mut origin: [c_double; 3] = [0.; 3];

    let min_atom_index = get_index_with_least_atoms(cell);
    if min_atom_index == -1 {
        return None;
    }

    crate::src::mathfunc::mat_multiply_matrix_vector_id3(
        &mut origin,
        rot,
        &cell.position[min_atom_index as usize],
    );
    let num_trans = search_layer_translation_part(
        &mut is_found,
        cell,
        rot,
        min_atom_index,
        &origin,
        symprec,
        is_identity,
    );
    if num_trans == -1 || num_trans == 0 {
        return None;
    }
    let mut trans = crate::src::mathfunc::mat_alloc_VecDBL(num_trans)?;
    let mut k = 0;
    for i in 0..cell.size as usize {
        if is_found[i] != 0 {
            for j in 0..3 {
                trans.vec[k][j] = cell.position[i][j] - origin[j];
                if j as c_int != cell.aperiodic_axis {
                    trans.vec[k][j] = crate::src::mathfunc::mat_Dmod1(trans.vec[k][j]);
                }
            }
            k += 1;
        }
    }
    Some(trans)
}

fn search_layer_translation_part(
    atoms_found: &mut [c_int],
    cell: &Cell,
    rot: &[[c_int; 3]; 3],
    min_atom_index: c_int,
    origin: &[c_double; 3],
    symprec: c_double,
    is_identity: c_int,
) -> c_int {
    let mut num_trans: c_int = 0;
    let mut trans: [c_double; 3] = [0.; 3];
    let mut checker = match crate::src::overlap::ovl_overlap_checker_init(cell) {
        Some(c) => c,
        None => return -1,
    };
    for i in 0..cell.size as usize {
        if atoms_found[i] == 0 {
            if cell.types[i] == cell.types[min_atom_index as usize] {
                for j in 0..3 {
                    trans[j] = cell.position[i][j] - origin[j];
                }
                let is_overlap = crate::src::overlap::ovl_check_layer_total_overlap(
                    &mut checker,
                    &trans,
                    rot,
                    symprec,
                    is_identity,
                );
                if is_overlap == -1 {
                    return -1;
                }
                if is_overlap != 0 {
                    atoms_found[i] = 1;
                    num_trans += 1;
                    if is_identity != 0 {
                        num_trans += search_layer_pure_translations(
                            atoms_found,
                            cell,
                            &trans,
                            checker.periodic_axes(),
                            symprec,
                        );
                    }
                }
            }
        }
    }
    num_trans
}

fn search_layer_pure_translations(
    atoms_found: &mut [c_int],
    cell: &Cell,
    trans: &[c_double; 3],
    periodic_axes: &[c_int],
    symprec: c_double,
) -> c_int {
    let mut num_trans: c_int;
    let mut i_atom: c_int;
    let mut initial_atom: c_int;
    let copy_atoms_found: Vec<c_int> = atoms_found.to_vec();
    let mut vec: [c_double; 3] = [0.; 3];
    num_trans = 0;
    initial_atom = 0;
    while initial_atom < cell.size {
        if copy_atoms_found[initial_atom as usize] != 0 {
            i_atom = initial_atom;
            let mut i = 0;
            'inner: {
                while i < cell.size {
                    for j in 0..3 {
                        vec[j] = cell.position[i_atom as usize][j] + trans[j];
                    }
                    let mut j = 0;
                    while j < cell.size {
                        if crate::src::cell::cel_layer_is_overlap_with_same_type(
                            &vec,
                            &cell.position[j as usize],
                            cell.types[i_atom as usize],
                            cell.types[j as usize],
                            cell.lattice(),
                            periodic_axes,
                            symprec,
                        ) != 0
                        {
                            if atoms_found[j as usize] == 0 {
                                atoms_found[j as usize] = 1;
                                num_trans += 1;
                            }
                            i_atom = j;
                            break;
                        } else {
                            j += 1;
                        }
                    }
                    if i_atom == initial_atom {
                        break 'inner;
                    }
                    i += 1;
                }
            }
        }
        initial_atom += 1;
    }
    return num_trans;
}

fn get_space_group_operations(
    lattice_sym: &PointSymmetry,
    primitive: &Cell,
    symprec: c_double,
) -> Option<Box<Symmetry>> {
    let mut total_num_sym: c_int;
    let mut trans: Vec<Option<Box<VecDBL>>> =
        (0..lattice_sym.size as usize).map(|_| None).collect();

    total_num_sym = 0;
    if primitive.aperiodic_axis == -1 {
        for i in 0..lattice_sym.size as usize {
            trans[i] = get_translation(&lattice_sym.rot[i], primitive, symprec, 0);
            if let Some(ref t) = trans[i] {
                total_num_sym += t.size;
            }
        }
    } else {
        for i in 0..lattice_sym.size as usize {
            trans[i] = get_layer_translation(&lattice_sym.rot[i], primitive, symprec, 0);
            if let Some(ref t) = trans[i] {
                total_num_sym += t.size;
            }
        }
    }

    let mut symmetry = Symmetry::new(total_num_sym)?;
    let mut num_sym: c_int = 0;
    for i in 0..lattice_sym.size as usize {
        if let Some(ref t) = trans[i] {
            for j in 0..t.size as usize {
                crate::src::mathfunc::mat_copy_vector_d3(
                    &mut symmetry.trans[(num_sym + j as c_int) as usize],
                    t.vec(j),
                );
                crate::src::mathfunc::mat_copy_matrix_i3(
                    &mut symmetry.rot[(num_sym + j as c_int) as usize],
                    &lattice_sym.rot[i],
                );
            }
            num_sym += t.size;
        }
    }
    Some(symmetry)
}

fn get_lattice_symmetry(cell: &Cell, symprec: c_double, angle_symprec: c_double) -> PointSymmetry {
    let mut lattice_sym: PointSymmetry = PointSymmetry {
        rot: [[[0; 3]; 3]; 48],
        size: 0,
    };
    let aperiodic_axis: c_int = cell.aperiodic_axis;
    'err: {
        let mut min_lattice: [[c_double; 3]; 3] = [[0.; 3]; 3];
        if aperiodic_axis == -1 {
            if crate::src::delaunay::del_delaunay_reduce(&mut min_lattice, cell.lattice(), symprec)
                == 0
            {
                break 'err;
            }
        } else if crate::src::delaunay::del_layer_delaunay_reduce(
            &mut min_lattice,
            cell.lattice(),
            aperiodic_axis,
            symprec,
        ) == 0
        {
            break 'err;
        }

        let mut metric_orig: [[c_double; 3]; 3] = [[0.; 3]; 3];
        crate::src::mathfunc::mat_get_metric(&mut metric_orig, &min_lattice);

        let mut length_orig: [c_double; 3] = [0.; 3];
        let mut cos_orig: [[c_double; 3]; 3] = [[0.; 3]; 3];
        let mut sin_orig: [[c_double; 3]; 3] = [[0.; 3]; 3];
        for i in 0..3 {
            length_orig[i] = metric_orig[i][i].sqrt();
        }
        let elem_sets: [[c_int; 2]; 3] = [[0, 1], [0, 2], [1, 2]];
        for i in 0..3 {
            let j = elem_sets[i][0];
            let k = elem_sets[i][1];
            let cos_v = metric_orig[j as usize][k as usize]
                / length_orig[j as usize]
                / length_orig[k as usize];
            cos_orig[j as usize][k as usize] = cos_v;
            cos_orig[k as usize][j as usize] = cos_v;
            let sin_v = (1.0f64 - cos_v * cos_v).sqrt();
            sin_orig[j as usize][k as usize] = sin_v;
            sin_orig[k as usize][j as usize] = sin_v;
        }

        let mut angle_tol: c_double = angle_symprec;
        for _attempt in 0..NUM_ATTEMPT {
            let mut num_sym: c_int = 0;
            's_211: {
                for i in 0..26 as c_int {
                    for j in 0..26 as c_int {
                        for k in 0..26 as c_int {
                            let mut axes: [[c_int; 3]; 3] = [[0; 3]; 3];
                            set_axes(&mut axes, i, j, k);
                            's_86: {
                                match aperiodic_axis {
                                    2 => {
                                        if axes[0][2] != 0
                                            || axes[1][2] != 0
                                            || axes[2][0] != 0
                                            || axes[2][1] != 0
                                        {
                                            break 's_86;
                                        }
                                    }
                                    0 => {
                                        if axes[0][1] != 0
                                            || axes[0][2] != 0
                                            || axes[1][0] != 0
                                            || axes[2][0] != 0
                                        {
                                            break 's_86;
                                        }
                                    }
                                    1 => {
                                        if axes[0][1] != 0
                                            || axes[1][0] != 0
                                            || axes[1][2] != 0
                                            || axes[2][1] != 0
                                        {
                                            break 's_86;
                                        }
                                    }
                                    _ => {}
                                }
                                let det: c_int =
                                    crate::src::mathfunc::mat_get_determinant_i3(&axes);
                                if det == 1 || det == -1 {
                                    let mut metric: [[c_double; 3]; 3] = [[0.; 3]; 3];
                                    for im in 0..3 {
                                        for jm in 0..3 {
                                            let mut sum: c_double = 0.0f64;
                                            for pm in 0..3 {
                                                let a_pi = f64::from(axes[pm][im]);
                                                for qm in 0..3 {
                                                    sum += a_pi
                                                        * metric_orig[pm][qm]
                                                        * f64::from(axes[qm][jm]);
                                                }
                                            }
                                            metric[im][jm] = sum;
                                        }
                                    }
                                    if is_identity_metric_fast(
                                        &metric,
                                        &metric_orig,
                                        &length_orig,
                                        &cos_orig,
                                        &sin_orig,
                                        symprec,
                                        angle_tol,
                                    ) != 0
                                    {
                                        if (aperiodic_axis == -1 && num_sym >= 48)
                                            || (aperiodic_axis != -1 && num_sym >= 24)
                                        {
                                            if angle_tol > 0.0 {
                                                angle_tol *= ANGLE_REDUCE_RATE;
                                            }
                                            break 's_211;
                                        } else {
                                            crate::src::mathfunc::mat_copy_matrix_i3(
                                                &mut lattice_sym.rot[num_sym as usize],
                                                &axes,
                                            );
                                            num_sym += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if (aperiodic_axis == -1 && num_sym <= 48)
                    || (aperiodic_axis != -1 && num_sym <= 24)
                    || angle_tol < 0.0
                {
                    lattice_sym.size = num_sym;
                    return transform_pointsymmetry(&lattice_sym, cell.lattice(), &min_lattice);
                }
            }
        }
    }
    eprintln!("spglib: get_lattice_symmetry failed.");
    lattice_sym
}

fn is_identity_metric_fast(
    metric_rotated: &[[c_double; 3]; 3],
    metric_orig: &[[c_double; 3]; 3],
    length_orig: &[c_double; 3],
    cos_orig: &[[c_double; 3]; 3],
    sin_orig: &[[c_double; 3]; 3],
    symprec: c_double,
    angle_symprec: c_double,
) -> c_int {
    let mut length_rot: [c_double; 3] = [0.; 3];
    for i in 0..3 {
        length_rot[i] = metric_rotated[i][i].sqrt();
        if crate::src::mathfunc::mat_Dabs(length_orig[i] - length_rot[i]) > symprec {
            return 0;
        }
    }
    let elem_sets: [[c_int; 2]; 3] = [[0, 1], [0, 2], [1, 2]];
    for i in 0..3 {
        let j = elem_sets[i][0];
        let k = elem_sets[i][1];
        if angle_symprec > 0.0 {
            if crate::src::mathfunc::mat_Dabs(
                get_angle(metric_orig, j, k) - get_angle(metric_rotated, j, k),
            ) > angle_symprec
            {
                return 0;
            }
        } else {
            let cos1: c_double = cos_orig[j as usize][k as usize];
            let sin1: c_double = sin_orig[j as usize][k as usize];
            let cos2: c_double = metric_rotated[j as usize][k as usize]
                / length_rot[j as usize]
                / length_rot[k as usize];
            let sin2: c_double = (1.0f64 - cos2 * cos2).sqrt();
            let x: c_double = cos1 * cos2 + sin1 * sin2;
            let sin_dtheta2: c_double = 1.0f64 - x * x;
            let length_ave2: c_double = (length_rot[j as usize] + length_orig[j as usize])
                * (length_rot[k as usize] + length_orig[k as usize])
                / 4.0f64;
            if sin_dtheta2 > SIN_DTHETA2_CUTOFF && sin_dtheta2 * length_ave2 > symprec * symprec {
                return 0;
            }
        }
    }
    1
}

fn get_angle(metric: &[[c_double; 3]; 3], i: c_int, j: c_int) -> c_double {
    let length_i = metric[i as usize][i as usize].sqrt();
    let length_j = metric[j as usize][j as usize].sqrt();
    (metric[i as usize][j as usize] / length_i / length_j).acos() / PI * 180.0
}

fn transform_pointsymmetry(
    lat_sym_orig: &PointSymmetry,
    new_lattice: &[[c_double; 3]],
    original_lattice: &[[c_double; 3]],
) -> PointSymmetry {
    let mut size: c_int;
    let mut trans_mat: [[c_double; 3]; 3] = [[0.; 3]; 3];
    let mut inv_mat: [[c_double; 3]; 3] = [[0.; 3]; 3];
    let mut drot: [[c_double; 3]; 3] = [[0.; 3]; 3];
    let mut lat_sym_new: PointSymmetry = PointSymmetry {
        rot: [[[0; 3]; 3]; 48],
        size: 0,
    };
    crate::src::mathfunc::mat_inverse_matrix_d3(&mut inv_mat, original_lattice, 0.0);
    crate::src::mathfunc::mat_multiply_matrix_d3(&mut trans_mat, &inv_mat, new_lattice);
    size = 0;
    'err: {
        for i in 0..lat_sym_orig.size as usize {
            crate::src::mathfunc::mat_cast_matrix_3i_to_3d(&mut drot, &lat_sym_orig.rot[i]);
            let drot_orig = drot;
            crate::src::mathfunc::mat_get_similar_matrix_d3(&mut drot, &drot_orig, &trans_mat, 0.0);
            if crate::src::mathfunc::mat_is_int_matrix(
                &drot,
                crate::src::mathfunc::mat_Dabs(crate::src::mathfunc::mat_get_determinant_d3(
                    &trans_mat,
                )) / 10.0,
            ) != 0
            {
                crate::src::mathfunc::mat_cast_matrix_3d_to_3i(
                    &mut lat_sym_new.rot[size as usize],
                    &drot,
                );
                if crate::src::mathfunc::mat_get_determinant_i3(&lat_sym_new.rot[size as usize])
                    .abs()
                    != 1
                {
                    eprintln!("spglib: A point symmetry operation is not unimodular.");
                    break 'err;
                } else {
                    size += 1;
                }
            }
        }
        if lat_sym_orig.size != size {
            eprintln!("spglib: Some of point symmetry operations were dropped.");
        }
        lat_sym_new.size = size;
        return lat_sym_new;
    }
    lat_sym_new
}

fn set_axes(axes: &mut [[c_int; 3]; 3], a1: c_int, a2: c_int, a3: c_int) {
    for i in 0..3 {
        axes[i][0] = relative_axes[a1 as usize][i];
    }
    for i in 0..3 {
        axes[i][1] = relative_axes[a2 as usize][i];
    }
    for i in 0..3 {
        axes[i][2] = relative_axes[a3 as usize][i];
    }
}
