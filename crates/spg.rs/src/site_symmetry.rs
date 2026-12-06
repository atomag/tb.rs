use crate::ffi::*;
use crate::src::cell::{
    cel_is_overlap, cel_is_overlap_with_same_type, cel_layer_is_overlap,
    cel_layer_is_overlap_with_same_type,
};
use crate::src::mathfunc::{
    mat_Dmod1, mat_Nint, mat_alloc_VecDBL, mat_copy_vector_d3, mat_multiply_matrix_vector_d3,
    mat_multiply_matrix_vector_id3,
};
use crate::src::sitesym_database::{
    ssmdb_get_coordinate, ssmdb_get_site_symmetry_symbol, ssmdb_get_wyckoff_indices,
};
use crate::src::types::{Cell, Symmetry, VecDBL};
pub const INCREASE_RATE: c_double = 1.05f64;
pub const NUM_ATTEMPT: c_int = 5;
pub(crate) fn ssm_get_exact_positions(
    wyckoffs: &mut [c_int],
    equiv_atoms: &mut [c_int],
    site_symmetry_symbols: &mut [[c_char; 7]],
    conv_prim: &Cell,
    conv_sym: &Symmetry,
    num_pure_trans: c_int,
    hall_number: c_int,
    symprec: c_double,
) -> Option<Box<VecDBL>> {
    let mut tolerance: c_double = symprec;
    let mut positions: Option<Box<VecDBL>> = None;
    for _i in 0..NUM_ATTEMPT {
        positions = get_exact_positions(equiv_atoms, conv_prim, conv_sym, tolerance);
        if positions.is_none() {
            return None;
        }
        if set_Wyckoffs_labels(
            wyckoffs,
            site_symmetry_symbols,
            positions.as_ref().unwrap(),
            equiv_atoms,
            conv_prim,
            conv_sym,
            num_pure_trans,
            hall_number,
            symprec,
        ) != 0
        {
            break;
        }

        positions = None;
        tolerance *= INCREASE_RATE;
    }
    return positions;
}
fn get_exact_positions(
    equiv_atoms: &mut [c_int],
    conv_prim: &Cell,
    conv_sym: &Symmetry,
    symprec: c_double,
) -> Option<Box<VecDBL>> {
    let mut num_indep_atoms: c_int;
    let mut indep_atoms: Vec<c_int> = vec![0; conv_prim.size as usize];
    let mut positions = mat_alloc_VecDBL(conv_prim.size)?;

    num_indep_atoms = 0;
    if conv_prim.aperiodic_axis == -1 {
        for i in 0..conv_prim.size {
            if set_equivalent_atom(
                &mut positions,
                equiv_atoms,
                i,
                num_indep_atoms,
                &indep_atoms,
                conv_prim,
                conv_sym,
                symprec,
            ) == 0
            {
                equiv_atoms[i as usize] = i;
                indep_atoms[num_indep_atoms as usize] = i;
                mat_copy_vector_d3(
                    positions.vec_mut(i as usize),
                    &conv_prim.positions()[i as usize],
                );
                set_exact_location(
                    positions.vec_mut(i as usize),
                    conv_sym,
                    conv_prim.lattice(),
                    symprec,
                );
                num_indep_atoms += 1;
            }
        }
    } else {
        for i in 0..conv_prim.size {
            if set_layer_equivalent_atom(
                &mut positions,
                equiv_atoms,
                i,
                num_indep_atoms,
                &indep_atoms,
                conv_prim,
                conv_sym,
                symprec,
            ) == 0
            {
                equiv_atoms[i as usize] = i;
                indep_atoms[num_indep_atoms as usize] = i;
                mat_copy_vector_d3(
                    positions.vec_mut(i as usize),
                    &conv_prim.positions()[i as usize],
                );
                set_layer_exact_location(
                    positions.vec_mut(i as usize),
                    conv_sym,
                    conv_prim.lattice(),
                    symprec,
                );
                num_indep_atoms += 1;
            }
        }
    }
    return Some(positions);
}
fn set_equivalent_atom(
    positions: &mut VecDBL,
    equiv_atoms: &mut [c_int],
    i: c_int,
    num_indep_atoms: c_int,
    indep_atoms: &[c_int],
    conv_prim: &Cell,
    conv_sym: &Symmetry,
    symprec: c_double,
) -> c_int {
    let mut pos: [c_double; 3] = [0.; 3];
    for j in 0..num_indep_atoms {
        for k in 0..conv_sym.size {
            mat_multiply_matrix_vector_id3(
                &mut pos,
                &conv_sym.rot()[k as usize],
                positions.vec(indep_atoms[j as usize] as usize),
            );
            for l in 0..3 {
                pos[l as usize] += conv_sym.trans[k as usize][l as usize];
            }
            if cel_is_overlap_with_same_type(
                &pos,
                &conv_prim.positions()[i as usize],
                conv_prim.types()[indep_atoms[j as usize] as usize],
                conv_prim.types()[i as usize],
                conv_prim.lattice(),
                symprec,
            ) != 0
            {
                for l in 0..3 {
                    positions.vec[i as usize][l as usize] = mat_Dmod1(pos[l as usize]);
                }
                equiv_atoms[i as usize] = indep_atoms[j as usize];
                return 1;
            }
        }
    }
    return 0;
}
fn set_exact_location(
    position: &mut [c_double; 3],
    conv_sym: &Symmetry,
    bravais_lattice: &[[c_double; 3]],
    symprec: c_double,
) {
    let mut num_site_sym: c_int;
    let mut sum_rot: [[c_double; 3]; 3] = [[0.; 3]; 3];
    let mut pos: [c_double; 3] = [0.; 3];
    let mut sum_trans: [c_double; 3] = [0.; 3];

    num_site_sym = 0;
    for i in 0..3 {
        sum_trans[i as usize] = 0.0f64;
        for j in 0..3 {
            sum_rot[i as usize][j as usize] = 0.0f64;
        }
    }
    for i in 0..conv_sym.size {
        mat_multiply_matrix_vector_id3(&mut pos, &conv_sym.rot()[i as usize], position);
        for j in 0..3 {
            pos[j as usize] += conv_sym.trans[i as usize][j as usize];
        }
        if cel_is_overlap(&pos, position, bravais_lattice, symprec) != 0 {
            for j in 0..3 {
                for k in 0..3 {
                    sum_rot[j as usize][k as usize] +=
                        conv_sym.rot()[i as usize][j as usize][k as usize] as c_double;
                }
                sum_trans[j as usize] += conv_sym.trans[i as usize][j as usize]
                    - mat_Nint(pos[j as usize] - position[j as usize]) as c_double;
            }
            num_site_sym += 1;
        }
    }
    for i in 0..3 {
        sum_trans[i as usize] /= num_site_sym as c_double;
        for j in 0..3 {
            sum_rot[i as usize][j as usize] /= num_site_sym as c_double;
        }
    }
    let tmp = *position;
    mat_multiply_matrix_vector_d3(position, &sum_rot, &tmp);
    for i in 0..3 {
        position[i as usize] += sum_trans[i as usize];
    }
}
fn set_layer_equivalent_atom(
    positions: &mut VecDBL,
    equiv_atoms: &mut [c_int],
    i: c_int,
    num_indep_atoms: c_int,
    indep_atoms: &[c_int],
    conv_prim: &Cell,
    conv_sym: &Symmetry,
    symprec: c_double,
) -> c_int {
    let mut pos: [c_double; 3] = [0.; 3];
    let periodic_axes: [c_int; 2] = [0, 1];
    for j in 0..num_indep_atoms {
        for k in 0..conv_sym.size {
            mat_multiply_matrix_vector_id3(
                &mut pos,
                &conv_sym.rot()[k as usize],
                positions.vec(indep_atoms[j as usize] as usize),
            );
            for l in 0..3 {
                pos[l as usize] += conv_sym.trans[k as usize][l as usize];
            }
            if cel_layer_is_overlap_with_same_type(
                &pos,
                &conv_prim.positions()[i as usize],
                conv_prim.types()[indep_atoms[j as usize] as usize],
                conv_prim.types()[i as usize],
                conv_prim.lattice(),
                &periodic_axes,
                symprec,
            ) != 0
            {
                positions.vec[i as usize][0] = mat_Dmod1(pos[0]);
                positions.vec[i as usize][1] = mat_Dmod1(pos[1]);
                positions.vec[i as usize][2] = pos[2];
                equiv_atoms[i as usize] = indep_atoms[j as usize];
                return 1;
            }
        }
    }
    return 0;
}
fn set_layer_exact_location(
    position: &mut [c_double; 3],
    conv_sym: &Symmetry,
    bravais_lattice: &[[c_double; 3]],
    symprec: c_double,
) {
    let mut num_site_sym: c_int;
    let mut sum_rot: [[c_double; 3]; 3] = [[0.; 3]; 3];
    let mut pos: [c_double; 3] = [0.; 3];
    let mut sum_trans: [c_double; 3] = [0.; 3];
    let periodic_axes: [c_int; 2] = [0, 1];

    num_site_sym = 0;
    for i in 0..3 {
        sum_trans[i as usize] = 0.0f64;
        for j in 0..3 {
            sum_rot[i as usize][j as usize] = 0.0f64;
        }
    }
    for i in 0..conv_sym.size {
        mat_multiply_matrix_vector_id3(&mut pos, &conv_sym.rot()[i as usize], position);
        for j in 0..3 {
            pos[j as usize] += conv_sym.trans[i as usize][j as usize];
        }
        if cel_layer_is_overlap(&pos, position, bravais_lattice, &periodic_axes, symprec) != 0 {
            for j in 0..3 {
                for k in 0..3 {
                    sum_rot[j as usize][k as usize] +=
                        conv_sym.rot()[i as usize][j as usize][k as usize] as c_double;
                }
                sum_trans[j as usize] += conv_sym.trans[i as usize][j as usize]
                    - mat_Nint(pos[j as usize] - position[j as usize]) as c_double;
            }
            num_site_sym += 1;
        }
    }
    for i in 0..3 {
        sum_trans[i as usize] /= num_site_sym as c_double;
        for j in 0..3 {
            sum_rot[i as usize][j as usize] /= num_site_sym as c_double;
        }
    }
    let tmp = *position;
    mat_multiply_matrix_vector_d3(position, &sum_rot, &tmp);
    for i in 0..3 {
        position[i as usize] += sum_trans[i as usize];
    }
}
fn set_Wyckoffs_labels(
    wyckoffs: &mut [c_int],
    site_symmetry_symbols: &mut [[c_char; 7]],
    positions: &VecDBL,
    equiv_atoms: &[c_int],
    conv_prim: &Cell,
    conv_sym: &Symmetry,
    num_pure_trans: c_int,
    hall_number: c_int,
    symprec: c_double,
) -> c_int {
    let mut w: c_int;
    let mut nums_equiv_atoms: Vec<c_int> = vec![0; conv_prim.size as usize];

    for i in 0..conv_prim.size {
        nums_equiv_atoms[equiv_atoms[i as usize] as usize] += 1;
    }

    let mut success = true;
    if hall_number > 0 {
        for i in 0..conv_prim.size {
            if i == equiv_atoms[i as usize] {
                w = get_Wyckoff_notation(
                    &mut site_symmetry_symbols[i as usize],
                    positions.vec(i as usize),
                    conv_sym,
                    nums_equiv_atoms[i as usize] * num_pure_trans,
                    conv_prim.lattice(),
                    hall_number,
                    symprec,
                );
                if w < 0 {
                    success = false;
                    break;
                }
                wyckoffs[i as usize] = w;
            }
        }
    } else {
        for i in 0..conv_prim.size {
            if i == equiv_atoms[i as usize] {
                w = get_layer_Wyckoff_notation(
                    &mut site_symmetry_symbols[i as usize],
                    positions.vec(i as usize),
                    conv_sym,
                    nums_equiv_atoms[i as usize] * num_pure_trans,
                    conv_prim.lattice(),
                    hall_number,
                    symprec,
                );
                if w < 0 {
                    success = false;
                    break;
                }
                wyckoffs[i as usize] = w;
            }
        }
    }

    if success {
        for i in 0..conv_prim.size {
            if i != equiv_atoms[i as usize] {
                wyckoffs[i as usize] = wyckoffs[equiv_atoms[i as usize] as usize];
                for j in 0..7 {
                    site_symmetry_symbols[i as usize][j as usize] =
                        site_symmetry_symbols[equiv_atoms[i as usize] as usize][j as usize];
                }
            }
        }
        return 1;
    }
    return 0;
}
fn get_Wyckoff_notation(
    site_sym_symbol: &mut [c_char; 7],
    position: &[c_double; 3],
    conv_sym: &Symmetry,
    ref_multiplicity: c_int,
    bravais_lattice: &[[c_double; 3]],
    hall_number: c_int,
    symprec: c_double,
) -> c_int {
    let mut num_sitesym: c_int;
    let mut multiplicity: c_int;
    let mut wyckoff_letter: c_int = -1;
    let mut indices_wyc: [c_int; 2] = [0; 2];
    let mut rot: [[c_int; 3]; 3] = [[0; 3]; 3];
    let mut trans: [c_double; 3] = [0.; 3];
    let mut orbit: [c_double; 3] = [0.; 3];

    let mut pos_rot = match mat_alloc_VecDBL(conv_sym.size) {
        Some(p) => p,
        None => return -1,
    };
    for i in 0..conv_sym.size {
        mat_multiply_matrix_vector_id3(
            pos_rot.vec_mut(i as usize),
            &conv_sym.rot()[i as usize],
            position,
        );
        for j in 0..3 {
            pos_rot.vec[i as usize][j as usize] += conv_sym.trans[i as usize][j as usize];
        }
    }
    ssmdb_get_wyckoff_indices(&mut indices_wyc, hall_number);
    '_end: for i in 0..indices_wyc[1] {
        multiplicity = ssmdb_get_coordinate(&mut rot, &mut trans, i + indices_wyc[0]);
        for j in 0..pos_rot.size {
            num_sitesym = 0;
            for k in 0..pos_rot.size {
                if cel_is_overlap(
                    pos_rot.vec(j as usize),
                    pos_rot.vec(k as usize),
                    bravais_lattice,
                    symprec,
                ) != 0
                {
                    mat_multiply_matrix_vector_id3(&mut orbit, &rot, pos_rot.vec(k as usize));
                    for l in 0..3 {
                        orbit[l as usize] += trans[l as usize];
                    }
                    if cel_is_overlap(pos_rot.vec(k as usize), &orbit, bravais_lattice, symprec)
                        != 0
                    {
                        num_sitesym += 1;
                    }
                }
            }
            if num_sitesym * multiplicity == conv_sym.size && multiplicity == ref_multiplicity {
                wyckoff_letter = indices_wyc[1] - i - 1;
                ssmdb_get_site_symmetry_symbol(site_sym_symbol, indices_wyc[0] + i);
                break '_end;
            }
        }
    }
    return wyckoff_letter;
}
fn get_layer_Wyckoff_notation(
    site_sym_symbol: &mut [c_char; 7],
    position: &[c_double; 3],
    conv_sym: &Symmetry,
    ref_multiplicity: c_int,
    bravais_lattice: &[[c_double; 3]],
    hall_number: c_int,
    symprec: c_double,
) -> c_int {
    let mut num_sitesym: c_int;
    let mut multiplicity: c_int;
    let mut wyckoff_letter: c_int = -1;
    let mut indices_wyc: [c_int; 2] = [0; 2];
    let mut rot: [[c_int; 3]; 3] = [[0; 3]; 3];
    let mut trans: [c_double; 3] = [0.; 3];
    let mut orbit: [c_double; 3] = [0.; 3];
    let periodic_axis: [c_int; 2] = [0, 1];

    let mut pos_rot = match mat_alloc_VecDBL(conv_sym.size) {
        Some(p) => p,
        None => return -1,
    };
    for i in 0..conv_sym.size {
        mat_multiply_matrix_vector_id3(
            pos_rot.vec_mut(i as usize),
            &conv_sym.rot()[i as usize],
            position,
        );
        for j in 0..3 {
            pos_rot.vec[i as usize][j as usize] += conv_sym.trans[i as usize][j as usize];
        }
    }
    ssmdb_get_wyckoff_indices(&mut indices_wyc, hall_number);
    '_end: for i in 0..indices_wyc[1] {
        multiplicity = ssmdb_get_coordinate(&mut rot, &mut trans, i + indices_wyc[0]);
        for j in 0..pos_rot.size {
            num_sitesym = 0;
            for k in 0..pos_rot.size {
                if cel_layer_is_overlap(
                    pos_rot.vec(j as usize),
                    pos_rot.vec(k as usize),
                    bravais_lattice,
                    &periodic_axis,
                    symprec,
                ) != 0
                {
                    mat_multiply_matrix_vector_id3(&mut orbit, &rot, pos_rot.vec(k as usize));
                    for l in 0..3 {
                        orbit[l as usize] += trans[l as usize];
                    }
                    if cel_layer_is_overlap(
                        pos_rot.vec(k as usize),
                        &orbit,
                        bravais_lattice,
                        &periodic_axis,
                        symprec,
                    ) != 0
                    {
                        num_sitesym += 1;
                    }
                }
            }
            if num_sitesym * multiplicity == conv_sym.size && multiplicity == ref_multiplicity {
                wyckoff_letter = indices_wyc[1] - i - 1;
                ssmdb_get_site_symmetry_symbol(site_sym_symbol, indices_wyc[0] + i);
                break '_end;
            }
        }
    }
    return wyckoff_letter;
}
