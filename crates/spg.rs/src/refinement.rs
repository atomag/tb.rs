use crate::src::cell::{
    cel_alloc_cell, cel_is_overlap, cel_is_overlap_with_same_type,
    cel_layer_is_overlap_with_same_type,
};
use crate::src::mathfunc::{
    mat_Dmod1, mat_Nint, mat_alloc_MatINT, mat_alloc_VecDBL, mat_cast_matrix_3d_to_3i,
    mat_cast_matrix_3i_to_3d, mat_check_identity_matrix_d3, mat_check_identity_matrix_i3,
    mat_copy_matrix_d3, mat_copy_matrix_i3, mat_copy_vector_d3, mat_cross_product_d3,
    mat_get_determinant_i3, mat_get_metric, mat_inverse_matrix_d3, mat_multiply_matrix_d3,
    mat_multiply_matrix_di3, mat_multiply_matrix_vector_d3, mat_multiply_matrix_vector_id3,
    mat_norm_squared_d3, mat_transpose_matrix_d3,
};
use crate::src::pointgroup::ptg_get_pointgroup;
use crate::src::site_symmetry::ssm_get_exact_positions;
use crate::src::spg_database::{spgdb_get_operation_index, spgdb_get_spacegroup_operations};
use crate::src::types::{Cell, ExactStructure, Pointgroup, Spacegroup, Symmetry, VecDBL};
use core::ffi::{c_char, c_double, c_int, c_uint};

#[inline]
fn sqrt(x: c_double) -> c_double {
    x.sqrt()
}

#[inline]
fn acos(x: c_double) -> c_double {
    x.acos()
}

#[inline]
fn cos(x: c_double) -> c_double {
    x.cos()
}

#[inline]
fn sin(x: c_double) -> c_double {
    x.sin()
}

static IDENTITY: [[c_int; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

pub(crate) fn ref_get_exact_structure_and_symmetry(
    spacegroup: &mut Spacegroup,
    primitive: &Cell,
    cell: &Cell,
    mapping_table: &[c_int],
    symprec: c_double,
) -> Option<Box<ExactStructure>> {
    let std_mapping_to_primitive_size = match primitive.size.checked_mul(4) {
        Some(size) => size,
        None => return None,
    };
    if ref_find_similar_bravais_lattice(spacegroup, symprec) == 0 {
        return None;
    }
    let symmetry = get_refined_symmetry_operations(cell, primitive, spacegroup, symprec)?;
    let mut wyckoffs = vec![0 as c_int; cell.size as usize];
    let mut site_symmetry_symbols = vec![[0 as c_char; 7]; cell.size as usize];
    let mut equivalent_atoms = vec![0 as c_int; cell.size as usize];
    let mut crystallographic_orbits = vec![0 as c_int; cell.size as usize];
    let mut std_mapping_to_primitive = vec![0 as c_int; std_mapping_to_primitive_size as usize];
    let bravais = get_Wyckoff_positions(
        &mut wyckoffs,
        &mut site_symmetry_symbols,
        &mut equivalent_atoms,
        &mut crystallographic_orbits,
        &mut std_mapping_to_primitive,
        primitive,
        cell,
        spacegroup,
        &symmetry,
        mapping_table,
        symprec,
    );
    let bravais = match bravais {
        Some(b) => b,
        None => return None,
    };
    let mut rotation = [[0.; 3]; 3];
    measure_rigid_rotation(
        &mut rotation,
        &spacegroup.bravais_lattice,
        bravais.lattice(),
    );
    Some(Box::new(ExactStructure {
        bravais: Some(bravais),
        symmetry: Some(symmetry),
        wyckoffs,
        site_symmetry_symbols,
        equivalent_atoms,
        crystallographic_orbits,
        std_mapping_to_primitive,
        rotation,
        num_atoms: cell.size,
        std_mapping_to_primitive_size,
    }))
}

pub(crate) fn ref_free_exact_structure(exstr: Option<Box<ExactStructure>>) {
    drop(exstr);
}

fn get_Wyckoff_positions(
    wyckoffs: &mut [c_int],
    site_symmetry_symbols: &mut [[c_char; 7]],
    equiv_atoms: &mut [c_int],
    crystallographic_orbits: &mut [c_int],
    std_mapping_to_primitive: &mut [c_int],
    primitive: &Cell,
    cell: &Cell,
    spacegroup: &Spacegroup,
    symmetry: &Symmetry,
    mapping_table: &[c_int],
    symprec: c_double,
) -> Option<Box<Cell>> {
    let bravais_capacity = match primitive.size.checked_mul(4) {
        Some(size) => size,
        None => return None,
    };
    let mut wyckoffs_bravais = vec![0 as c_int; bravais_capacity as usize];
    let mut site_symmetry_symbols_bravais = vec![[0 as c_char; 7]; bravais_capacity as usize];
    let mut equiv_atoms_bravais = vec![0 as c_int; bravais_capacity as usize];
    let bravais = get_bravais_exact_positions_and_lattice(
        &mut wyckoffs_bravais,
        &mut site_symmetry_symbols_bravais,
        &mut equiv_atoms_bravais,
        std_mapping_to_primitive,
        spacegroup,
        primitive,
        symprec,
    );
    let bravais = match bravais {
        Some(b) => b,
        None => {
            eprintln!("spglib: get_bravais_exact_positions_and_lattice failed.");
            return None;
        }
    };
    for i in 0..cell.size as usize {
        wyckoffs[i] = wyckoffs_bravais[mapping_table[i] as usize];
        for j in 0..7 {
            site_symmetry_symbols[i][j] =
                site_symmetry_symbols_bravais[mapping_table[i] as usize][j];
        }
    }
    if set_crystallographic_orbits(
        crystallographic_orbits,
        primitive,
        cell,
        &equiv_atoms_bravais,
        mapping_table,
    ) == 0
    {
        eprintln!("spglib: set_crystallographic_orbits failed.");
        return None;
    }
    let mut operation_index: [c_int; 2] = [0; 2];
    spgdb_get_operation_index(&mut operation_index, spacegroup.hall_number);
    let num_prim_sym = operation_index[0] / (bravais.size / primitive.size);
    if cell.size * num_prim_sym != symmetry.size * primitive.size {
        set_equivalent_atoms_broken_symmetry(equiv_atoms, cell, symmetry, mapping_table, symprec);
    } else {
        for i in 0..cell.size as usize {
            equiv_atoms[i] = crystallographic_orbits[i];
        }
    }
    Some(bravais)
}

fn get_bravais_exact_positions_and_lattice(
    wyckoffs: &mut [c_int],
    site_symmetry_symbols: &mut [[c_char; 7]],
    equiv_atoms: &mut [c_int],
    std_mapping_to_primitive: &mut [c_int],
    spacegroup: &Spacegroup,
    primitive: &Cell,
    symprec: c_double,
) -> Option<Box<Cell>> {
    let prim_size = primitive.size as usize;
    let mut wyckoffs_prim = vec![-1 as c_int; prim_size];
    let mut equiv_atoms_prim = vec![-1 as c_int; prim_size];
    let mut site_symmetry_symbols_prim = vec![[0 as c_char; 7]; prim_size];
    let mut conv_prim = get_conventional_primitive(spacegroup, primitive)?;
    let conv_sym = match spgdb_get_spacegroup_operations(spacegroup.hall_number) {
        Some(s) => s,
        None => return None,
    };
    let num_pure_trans = get_number_of_pure_translation(&conv_sym);
    ref_get_conventional_lattice(conv_prim.lattice_mut(), spacegroup);
    conv_prim.aperiodic_axis = if spacegroup.hall_number > 0 { -1 } else { 2 };
    let exact_positions = ssm_get_exact_positions(
        &mut wyckoffs_prim,
        &mut equiv_atoms_prim,
        &mut site_symmetry_symbols_prim,
        &conv_prim,
        &conv_sym,
        num_pure_trans,
        spacegroup.hall_number,
        symprec,
    );
    let exact_positions = match exact_positions {
        Some(e) => e,
        None => {
            eprintln!("spglib: ssm_get_exact_positions failed.");
            return None;
        }
    };
    for i in 0..conv_prim.size as usize {
        mat_copy_vector_d3(&mut conv_prim.position[i], exact_positions.vec(i));
    }
    let bravais = expand_positions_in_bravais(
        wyckoffs,
        site_symmetry_symbols,
        equiv_atoms,
        std_mapping_to_primitive,
        &conv_prim,
        &conv_sym,
        num_pure_trans,
        &wyckoffs_prim,
        &site_symmetry_symbols_prim,
        &equiv_atoms_prim,
    );
    bravais
}

fn expand_positions_in_bravais(
    wyckoffs: &mut [c_int],
    site_symmetry_symbols: &mut [[c_char; 7]],
    equiv_atoms: &mut [c_int],
    std_mapping_to_primitive: &mut [c_int],
    conv_prim: &Cell,
    conv_sym: &Symmetry,
    num_pure_trans: c_int,
    wyckoffs_prim: &[c_int],
    site_symmetry_symbols_prim: &[[c_char; 7]],
    equiv_atoms_prim: &[c_int],
) -> Option<Box<Cell>> {
    let mut bravais = cel_alloc_cell(conv_prim.size * num_pure_trans, conv_prim.tensor_rank)?;
    let mut num_atom: c_int = 0;
    for i in 0..conv_sym.size as usize {
        if mat_check_identity_matrix_i3(&IDENTITY, &conv_sym.rot[i]) != 0 {
            for j in 0..conv_prim.size as usize {
                bravais.types[num_atom as usize] = conv_prim.types[j];
                mat_copy_vector_d3(
                    &mut bravais.position[num_atom as usize],
                    &conv_prim.position[j],
                );
                for k in 0..3 {
                    bravais.position[num_atom as usize][k] += conv_sym.trans[i][k];
                }
                wyckoffs[num_atom as usize] = wyckoffs_prim[j];
                for k in 0..7 {
                    site_symmetry_symbols[num_atom as usize][k] = site_symmetry_symbols_prim[j][k];
                }
                equiv_atoms[num_atom as usize] = equiv_atoms_prim[j];
                std_mapping_to_primitive[num_atom as usize] = j as c_int;
                num_atom += 1;
            }
        }
    }
    let lattice_rank = if conv_prim.aperiodic_axis == -1 { 3 } else { 2 };
    for i in 0..num_atom as usize {
        for k in 0..lattice_rank as usize {
            bravais.position[i][k] = mat_Dmod1(bravais.position[i][k]);
        }
    }
    mat_copy_matrix_d3(bravais.lattice_mut(), conv_prim.lattice());
    bravais.aperiodic_axis = conv_prim.aperiodic_axis;
    Some(bravais)
}

fn get_number_of_pure_translation(conv_sym: &Symmetry) -> c_int {
    let mut num_pure_trans: c_int = 0;
    for i in 0..conv_sym.size as usize {
        if mat_check_identity_matrix_i3(&IDENTITY, &conv_sym.rot[i]) != 0 {
            num_pure_trans += 1;
        }
    }
    num_pure_trans
}

fn get_conventional_primitive(spacegroup: &Spacegroup, primitive: &Cell) -> Option<Box<Cell>> {
    let mut inv_brv = [[0.; 3]; 3];
    let mut trans_mat = [[0.; 3]; 3];
    let mut conv_prim = cel_alloc_cell(primitive.size, primitive.tensor_rank)?;
    mat_inverse_matrix_d3(&mut inv_brv, &spacegroup.bravais_lattice, 0.0);
    mat_multiply_matrix_d3(&mut trans_mat, &inv_brv, primitive.lattice());
    for i in 0..primitive.size as usize {
        conv_prim.types[i] = primitive.types[i];
        mat_multiply_matrix_vector_d3(
            &mut conv_prim.position[i],
            &trans_mat,
            &primitive.position[i],
        );
        for j in 0..3 {
            conv_prim.position[i][j] += spacegroup.origin_shift[j];
            if primitive.aperiodic_axis == -1 || j != 2 {
                conv_prim.position[i][j] = mat_Dmod1(conv_prim.position[i][j]);
            }
        }
    }
    Some(conv_prim)
}

pub(crate) fn ref_get_conventional_lattice(lattice: &mut [[c_double; 3]], spacegroup: &Spacegroup) {
    let mut metric = [[0.; 3]; 3];
    let pointgroup: Pointgroup = ptg_get_pointgroup(spacegroup.pointgroup_number);
    for i in 0..3 {
        for j in 0..3 {
            lattice[i][j] = 0.0;
        }
    }
    mat_get_metric(&mut metric, &spacegroup.bravais_lattice);

    match pointgroup.holohedry as c_uint {
        1 => {
            set_tricli(lattice, &metric);
        }
        2 => {
            if spacegroup.hall_number > 0 {
                set_monocli(lattice, &metric, &spacegroup.choice);
            } else {
                set_layer_monocli(lattice, &metric, &spacegroup.choice);
            }
        }
        3 => {
            set_ortho(lattice, &metric);
        }
        4 => {
            set_tetra(lattice, &metric);
        }
        5 => {
            if spacegroup.choice[0] as c_int == 'R' as c_int {
                set_rhomb(lattice, &metric);
            } else {
                set_trigo(lattice, &metric);
            }
        }
        6 => {
            set_trigo(lattice, &metric);
        }
        7 => {
            set_cubic(lattice, &metric);
        }
        _ => {}
    };
}

fn set_tricli(lattice: &mut [[c_double; 3]], metric: &[[c_double; 3]]) {
    let a = sqrt(metric[0][0]);
    let b = sqrt(metric[1][1]);
    let c = sqrt(metric[2][2]);
    let alpha = acos(metric[1][2] / b / c);
    let beta = acos(metric[0][2] / a / c);
    let gamma = acos(metric[0][1] / a / b);
    let cg = cos(gamma);
    let cb = cos(beta);
    let ca = cos(alpha);
    let sg = sin(gamma);
    lattice[0][0] = a;
    lattice[0][1] = b * cg;
    lattice[0][2] = c * cb;
    lattice[1][1] = b * sg;
    lattice[1][2] = c * (ca - cb * cg) / sg;
    lattice[2][2] = c * sqrt(1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg) / sg;
}

fn set_monocli(lattice: &mut [[c_double; 3]], metric: &[[c_double; 3]], choice: &[c_char]) {
    let a = sqrt(metric[0][0]);
    let b = sqrt(metric[1][1]);
    let c = sqrt(metric[2][2]);
    let angle: c_double;
    let pos_char: c_int;
    if choice[0] as c_int == '-' as c_int {
        pos_char = 1;
    } else {
        pos_char = 0;
    }
    match choice[pos_char as usize] as c_int {
        97 => {
            angle = acos(metric[1][2] / b / c);
            lattice[0][2] = c;
            lattice[1][0] = a;
            lattice[0][1] = b * cos(angle);
            lattice[2][1] = b * sin(angle);
        }
        98 => {
            angle = acos(metric[0][2] / a / c);
            lattice[0][0] = a;
            lattice[1][1] = b;
            lattice[0][2] = c * cos(angle);
            lattice[2][2] = c * sin(angle);
        }
        99 => {
            angle = acos(metric[0][1] / a / b);
            lattice[0][1] = b;
            lattice[1][2] = c;
            lattice[0][0] = a * cos(angle);
            lattice[2][0] = a * sin(angle);
        }
        _ => {
            eprintln!("spglib: Monoclinic unique axis could not be found.");
        }
    };
}

fn set_layer_monocli(lattice: &mut [[c_double; 3]], metric: &[[c_double; 3]], choice: &[c_char]) {
    let a = sqrt(metric[0][0]);
    let b = sqrt(metric[1][1]);
    let c = sqrt(metric[2][2]);
    let angle: c_double;
    match choice[0] as c_int {
        97 => {
            angle = acos(metric[1][2] / b / c);
            lattice[0][0] = a;
            lattice[1][1] = b;
            lattice[1][2] = c * cos(angle);
            lattice[2][2] = c * sin(angle);
        }
        98 => {
            angle = acos(metric[0][2] / a / c);
            lattice[0][0] = b;
            lattice[1][1] = a;
            lattice[0][2] = c * cos(angle);
            lattice[2][2] = c * sin(angle);
        }
        99 => {
            angle = acos(metric[0][1] / a / b);
            lattice[0][0] = a;
            lattice[0][1] = b * cos(angle);
            lattice[1][1] = b * sin(angle);
            lattice[2][2] = c;
        }
        _ => {
            eprintln!("spglib: Monoclinic unique axis could not be found.");
        }
    };
}

fn set_ortho(lattice: &mut [[c_double; 3]], metric: &[[c_double; 3]]) {
    let a = sqrt(metric[0][0]);
    let b = sqrt(metric[1][1]);
    let c = sqrt(metric[2][2]);
    lattice[0][0] = a;
    lattice[1][1] = b;
    lattice[2][2] = c;
}

fn set_tetra(lattice: &mut [[c_double; 3]], metric: &[[c_double; 3]]) {
    let a = sqrt(metric[0][0]);
    let b = sqrt(metric[1][1]);
    let c = sqrt(metric[2][2]);
    lattice[0][0] = (a + b) / 2.0;
    lattice[1][1] = (a + b) / 2.0;
    lattice[2][2] = c;
}

fn set_rhomb(lattice: &mut [[c_double; 3]], metric: &[[c_double; 3]]) {
    let a = sqrt(metric[0][0]);
    let b = sqrt(metric[1][1]);
    let c = sqrt(metric[2][2]);
    let angle = acos((metric[0][1] / a / b + metric[0][2] / a / c + metric[1][2] / b / c) / 3.0);
    let ahex = 2.0 * (a + b + c) / 3.0 * sin(angle / 2.0);
    let chex = (a + b + c) / 3.0 * sqrt(3.0 * (1.0 + 2.0 * cos(angle)));
    lattice[0][0] = ahex / 2.0;
    lattice[1][0] = ahex / (2.0 * sqrt(3.0));
    lattice[2][0] = chex / 3.0;
    lattice[0][1] = -ahex / 2.0;
    lattice[1][1] = ahex / (2.0 * sqrt(3.0));
    lattice[2][1] = chex / 3.0;
    lattice[0][2] = 0.0;
    lattice[1][2] = -ahex / sqrt(3.0);
    lattice[2][2] = chex / 3.0;
}

fn set_trigo(lattice: &mut [[c_double; 3]], metric: &[[c_double; 3]]) {
    let a = sqrt(metric[0][0]);
    let b = sqrt(metric[1][1]);
    let c = sqrt(metric[2][2]);
    lattice[0][0] = (a + b) / 2.0;
    lattice[0][1] = -(a + b) / 4.0;
    lattice[1][1] = (a + b) / 4.0 * sqrt(3.0);
    lattice[2][2] = c;
}

fn set_cubic(lattice: &mut [[c_double; 3]], metric: &[[c_double; 3]]) {
    let a = sqrt(metric[0][0]);
    let b = sqrt(metric[1][1]);
    let c = sqrt(metric[2][2]);
    lattice[0][0] = (a + b + c) / 3.0;
    lattice[1][1] = (a + b + c) / 3.0;
    lattice[2][2] = (a + b + c) / 3.0;
}

fn get_refined_symmetry_operations(
    cell: &Cell,
    primitive: &Cell,
    spacegroup: &Spacegroup,
    symprec: c_double,
) -> Option<Box<Symmetry>> {
    let mut t_mat_int = [[0; 3]; 3];
    let mut inv_prim_lat = [[0.; 3]; 3];
    let mut t_mat = [[0.; 3]; 3];
    let mut conv_sym = match spgdb_get_spacegroup_operations(spacegroup.hall_number) {
        Some(s) => s,
        None => return None,
    };
    mat_inverse_matrix_d3(&mut inv_prim_lat, primitive.lattice(), 0.0);
    mat_multiply_matrix_d3(&mut t_mat, &inv_prim_lat, &spacegroup.bravais_lattice);
    set_translation_with_origin_shift(&mut *conv_sym, &spacegroup.origin_shift);
    let prim_sym = get_primitive_db_symmetry(&t_mat, &conv_sym)?;
    mat_multiply_matrix_d3(&mut t_mat, &inv_prim_lat, cell.lattice());
    mat_cast_matrix_3d_to_3i(&mut t_mat_int, &t_mat);
    let symmetry = recover_symmetry_in_original_cell(
        &prim_sym,
        &t_mat_int,
        cell.lattice(),
        cell.size / primitive.size,
        cell.aperiodic_axis,
        symprec,
    );
    symmetry
}

fn set_crystallographic_orbits(
    equiv_atoms_cell: &mut [c_int],
    primitive: &Cell,
    cell: &Cell,
    equiv_atoms_prim: &[c_int],
    mapping_table: &[c_int],
) -> c_int {
    let mut equiv_atoms = vec![0 as c_int; primitive.size as usize];
    for i in 0..primitive.size as usize {
        for j in 0..cell.size as usize {
            if mapping_table[j] == equiv_atoms_prim[i] {
                equiv_atoms[i] = j as c_int;
                break;
            }
        }
    }
    for i in 0..cell.size as usize {
        equiv_atoms_cell[i] = equiv_atoms[mapping_table[i] as usize];
    }
    1
}

fn set_equivalent_atoms_broken_symmetry(
    equiv_atoms_cell: &mut [c_int],
    cell: &Cell,
    symmetry: &Symmetry,
    mapping_table: &[c_int],
    symprec: c_double,
) {
    if cell.aperiodic_axis == -1 {
        for i in 0..cell.size as usize {
            equiv_atoms_cell[i] = i as c_int;
            for j in 0..cell.size as usize {
                if mapping_table[i] == mapping_table[j] {
                    if i == j {
                        equiv_atoms_cell[i] = equiv_atoms_cell
                            [search_equivalent_atom(i as c_int, cell, symmetry, symprec) as usize];
                    } else {
                        equiv_atoms_cell[i] = equiv_atoms_cell[j];
                    }
                    break;
                }
            }
        }
    } else {
        let mut periodic_axes = [0 as c_int; 2];
        let mut jj: c_int = 0;
        for i in 0..3 {
            if i != cell.aperiodic_axis {
                periodic_axes[jj as usize] = i;
                jj += 1;
            }
        }
        for i in 0..cell.size as usize {
            equiv_atoms_cell[i] = i as c_int;
            for j in 0..cell.size as usize {
                if mapping_table[i] == mapping_table[j] {
                    if i == j {
                        equiv_atoms_cell[i] = equiv_atoms_cell[search_layer_equivalent_atom(
                            i as c_int,
                            cell,
                            symmetry,
                            &periodic_axes,
                            symprec,
                        ) as usize];
                    } else {
                        equiv_atoms_cell[i] = equiv_atoms_cell[j];
                    }
                    break;
                }
            }
        }
    };
}

fn search_equivalent_atom(
    atom_index: c_int,
    cell: &Cell,
    symmetry: &Symmetry,
    symprec: c_double,
) -> c_int {
    let mut pos_rot = [0.; 3];
    for i in 0..symmetry.size as usize {
        mat_multiply_matrix_vector_id3(
            &mut pos_rot,
            &symmetry.rot[i],
            &cell.position[atom_index as usize],
        );
        for j in 0..3 {
            pos_rot[j] += symmetry.trans[i][j];
        }
        for j in 0..atom_index as usize {
            if cel_is_overlap_with_same_type(
                &cell.position[j],
                &pos_rot,
                cell.types[j],
                cell.types[atom_index as usize],
                cell.lattice(),
                symprec,
            ) != 0
            {
                return j as c_int;
            }
        }
    }
    atom_index
}

fn search_layer_equivalent_atom(
    atom_index: c_int,
    cell: &Cell,
    symmetry: &Symmetry,
    periodic_axes: &[c_int],
    symprec: c_double,
) -> c_int {
    let mut pos_rot = [0.; 3];
    for i in 0..symmetry.size as usize {
        mat_multiply_matrix_vector_id3(
            &mut pos_rot,
            &symmetry.rot[i],
            &cell.position[atom_index as usize],
        );
        for j in 0..3 {
            pos_rot[j] += symmetry.trans[i][j];
        }
        for j in 0..atom_index as usize {
            if cel_layer_is_overlap_with_same_type(
                &cell.position[j],
                &pos_rot,
                cell.types[j],
                cell.types[atom_index as usize],
                cell.lattice(),
                periodic_axes,
                symprec,
            ) != 0
            {
                return j as c_int;
            }
        }
    }
    atom_index
}

fn set_translation_with_origin_shift(conv_sym: &mut Symmetry, origin_shift: &[c_double; 3]) {
    let mut tmp_vec = [0.; 3];
    let mut tmp_mat = [[0; 3]; 3];
    for i in 0..conv_sym.size as usize {
        mat_copy_matrix_i3(&mut tmp_mat, &conv_sym.rot[i]);
        tmp_mat[0][0] -= 1;
        tmp_mat[1][1] -= 1;
        tmp_mat[2][2] -= 1;
        mat_multiply_matrix_vector_id3(&mut tmp_vec, &tmp_mat, origin_shift);
        for j in 0..3 {
            conv_sym.trans[i][j] += tmp_vec[j];
        }
    }
}

fn get_primitive_db_symmetry(
    t_mat: &[[c_double; 3]],
    conv_sym: &Symmetry,
) -> Option<Box<Symmetry>> {
    let mut inv_mat = [[0.; 3]; 3];
    let mut tmp_mat = [[0.; 3]; 3];
    let mut r_prim = mat_alloc_MatINT(conv_sym.size)?;
    let mut t_prim = mat_alloc_VecDBL(conv_sym.size)?;
    mat_inverse_matrix_d3(&mut inv_mat, t_mat, 0.0);
    let mut num_op: c_int = 0;
    for i in 0..conv_sym.size as usize {
        let mut skip = false;
        for j in 0..i {
            if mat_check_identity_matrix_i3(&conv_sym.rot[i], &conv_sym.rot[j]) != 0 {
                skip = true;
                break;
            }
        }
        if skip {
            continue;
        }
        mat_multiply_matrix_di3(&mut tmp_mat, t_mat, &conv_sym.rot[i]);
        let tmp = tmp_mat;
        mat_multiply_matrix_d3(&mut tmp_mat, &tmp, &inv_mat);
        mat_cast_matrix_3d_to_3i(r_prim.mat_mut(num_op as usize), &tmp_mat);
        mat_multiply_matrix_vector_d3(t_prim.vec_mut(num_op as usize), t_mat, &conv_sym.trans[i]);
        num_op += 1;
    }
    let mut prim_sym = Symmetry::new(num_op)?;
    for i in 0..num_op as usize {
        mat_copy_matrix_i3(&mut prim_sym.rot[i], r_prim.mat(i));
        for j in 0..3 {
            prim_sym.trans[i][j] = t_prim.vec[i][j];
        }
    }
    Some(prim_sym)
}

fn get_surrounding_frame(frame: &mut [c_int], t_mat: &[[c_int; 3]]) {
    let mut corners = [[0; 8]; 3];
    get_corners(&mut corners, t_mat);
    for i in 0..3 {
        let mut max = corners[i][0];
        let mut min = corners[i][0];
        for j in 1..8 {
            if max < corners[i][j] {
                max = corners[i][j];
            }
            if min > corners[i][j] {
                min = corners[i][j];
            }
        }
        frame[i] = max - min;
    }
}

fn get_corners(corners: &mut [[c_int; 8]], t_mat: &[[c_int; 3]]) {
    for i in 0..3 {
        corners[i][0] = 0;
    }
    for i in 0..3 {
        for j in 0..3 {
            corners[j][(i + 1) as usize] = t_mat[j][i];
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            corners[j][(i + 4) as usize] =
                t_mat[j][((i + 1) % 3) as usize] + t_mat[j][((i + 2) % 3) as usize];
        }
    }
    for i in 0..3 {
        corners[i][7] = t_mat[i][0] + t_mat[i][1] + t_mat[i][2];
    }
}

fn recover_symmetry_in_original_cell(
    prim_sym: &Symmetry,
    t_mat: &[[c_int; 3]],
    lattice: &[[c_double; 3]],
    multiplicity: c_int,
    aperiodic_axis: c_int,
    symprec: c_double,
) -> Option<Box<Symmetry>> {
    let mut frame = [0; 3];
    let mut inv_tmat = [[0.; 3]; 3];
    let mut tmp_mat = [[0.; 3]; 3];
    get_surrounding_frame(&mut frame, t_mat);
    mat_cast_matrix_3i_to_3d(&mut tmp_mat, t_mat);
    mat_inverse_matrix_d3(&mut inv_tmat, &tmp_mat, 0.0);
    let lattice_trans = get_lattice_translations(&frame, &inv_tmat)?;
    let pure_trans = remove_overlapping_lattice_points(lattice, &lattice_trans, symprec)?;
    let t_sym = get_symmetry_in_original_cell(t_mat, &inv_tmat, lattice, prim_sym, symprec)?;
    if pure_trans.size == multiplicity {
        copy_symmetry_upon_lattice_points(&pure_trans, &t_sym, aperiodic_axis)
    } else {
        None
    }
}

fn get_lattice_translations(frame: &[c_int], inv_tmat: &[[c_double; 3]]) -> Option<Box<VecDBL>> {
    let mut lattice_trans = mat_alloc_VecDBL(frame[0] * frame[1] * frame[2])?;
    let mut num_trans: c_int = 0;
    for i in 0..frame[0] {
        for j in 0..frame[1] {
            for k in 0..frame[2] {
                let idx = num_trans as usize;
                lattice_trans.vec[idx][0] = i as c_double;
                lattice_trans.vec[idx][1] = j as c_double;
                lattice_trans.vec[idx][2] = k as c_double;
                let input = lattice_trans.vec[idx];
                mat_multiply_matrix_vector_d3(lattice_trans.vec_mut(idx), inv_tmat, &input);
                for l in 0..3 {
                    lattice_trans.vec[idx][l] = mat_Dmod1(lattice_trans.vec[idx][l]);
                }
                num_trans += 1;
            }
        }
    }
    Some(lattice_trans)
}

fn remove_overlapping_lattice_points(
    lattice: &[[c_double; 3]],
    lattice_trans: &VecDBL,
    symprec: c_double,
) -> Option<Box<VecDBL>> {
    let mut t = mat_alloc_VecDBL(lattice_trans.size)?;
    let mut num_pure_trans: c_int = 0;
    for i in 0..lattice_trans.size as usize {
        let mut is_found = 0;
        for j in 0..num_pure_trans as usize {
            if cel_is_overlap(lattice_trans.vec(i), t.vec(j), lattice, symprec) != 0 {
                is_found = 1;
                break;
            }
        }
        if is_found == 0 {
            mat_copy_vector_d3(t.vec_mut(num_pure_trans as usize), lattice_trans.vec(i));
            num_pure_trans += 1;
        }
    }
    let mut pure_trans = mat_alloc_VecDBL(num_pure_trans)?;
    for i in 0..num_pure_trans as usize {
        mat_copy_vector_d3(pure_trans.vec_mut(i), t.vec(i));
    }
    Some(pure_trans)
}

fn get_symmetry_in_original_cell(
    t_mat: &[[c_int; 3]],
    inv_tmat: &[[c_double; 3]],
    lattice: &[[c_double; 3]],
    prim_sym: &Symmetry,
    symprec: c_double,
) -> Option<Box<Symmetry>> {
    let mut tmp_rot_d = [[0.; 3]; 3];
    let mut tmp_lat_d = [[0.; 3]; 3];
    let mut tmp_lat_i = [[0.; 3]; 3];
    let mut tmp_mat = [[0.; 3]; 3];
    let mut tmp_rot_i = [[0; 3]; 3];
    let mut t_sym = Symmetry::new(prim_sym.size)?;
    let mut size_sym_orig: c_int = 0;
    for i in 0..prim_sym.size as usize {
        mat_multiply_matrix_di3(&mut tmp_mat, inv_tmat, &prim_sym.rot[i]);
        mat_multiply_matrix_di3(&mut tmp_rot_d, &tmp_mat, t_mat);
        mat_cast_matrix_3d_to_3i(&mut tmp_rot_i, &tmp_rot_d);
        mat_multiply_matrix_di3(&mut tmp_lat_i, lattice, &tmp_rot_i);
        mat_multiply_matrix_d3(&mut tmp_lat_d, lattice, &tmp_rot_d);
        if mat_check_identity_matrix_d3(&tmp_lat_i, &tmp_lat_d, symprec) != 0 {
            mat_copy_matrix_i3(&mut t_sym.rot[size_sym_orig as usize], &tmp_rot_i);
            mat_multiply_matrix_vector_d3(
                &mut t_sym.trans[size_sym_orig as usize],
                inv_tmat,
                &prim_sym.trans[i],
            );
            size_sym_orig += 1;
        }
    }
    if size_sym_orig != prim_sym.size {
        let mut t_red_sym = Symmetry::new(size_sym_orig)?;
        for i in 0..size_sym_orig as usize {
            mat_copy_matrix_i3(&mut t_red_sym.rot[i], &t_sym.rot[i]);
            mat_copy_vector_d3(&mut t_red_sym.trans[i], &t_sym.trans[i]);
        }
        Some(t_red_sym)
    } else {
        Some(t_sym)
    }
}

fn copy_symmetry_upon_lattice_points(
    pure_trans: &VecDBL,
    t_sym: &Symmetry,
    aperiodic_axis: c_int,
) -> Option<Box<Symmetry>> {
    let size_sym_orig = t_sym.size;
    let mut symmetry = Symmetry::new(pure_trans.size * size_sym_orig)?;
    for i in 0..pure_trans.size as usize {
        for j in 0..size_sym_orig as usize {
            let idx = size_sym_orig as usize * i + j;
            mat_copy_matrix_i3(&mut symmetry.rot[idx], &t_sym.rot[j]);
            mat_copy_vector_d3(&mut symmetry.trans[idx], &t_sym.trans[j]);
            for k in 0..3 {
                symmetry.trans[idx][k] += pure_trans.vec[i][k];
                if k as c_int != aperiodic_axis {
                    symmetry.trans[idx][k] = mat_Dmod1(symmetry.trans[idx][k]);
                }
            }
        }
    }
    Some(symmetry)
}

pub(crate) fn ref_find_similar_bravais_lattice(
    spacegroup: &mut Spacegroup,
    symprec: c_double,
) -> c_int {
    let mut tmp_mat = [[0.; 3]; 3];
    let mut std_lattice = [[0.; 3]; 3];
    let mut rot_lat = [[0.; 3]; 3];
    let mut p = [0.; 3];
    let mut shortest_p = [0.; 3];
    let mut tmp_vec = [0.; 3];
    let conv_sym = match spgdb_get_spacegroup_operations(spacegroup.hall_number) {
        Some(s) => s,
        None => return 0,
    };
    ref_get_conventional_lattice(&mut std_lattice, spacegroup);
    let mut min_length2 = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            min_length2 += spacegroup.bravais_lattice[i][j] * spacegroup.bravais_lattice[i][j];
        }
    }
    let mut min_length = sqrt(min_length2);
    let mut rot_i: c_int = -1;
    for i in 0..conv_sym.size as usize {
        if mat_get_determinant_i3(&conv_sym.rot[i]) >= 0 {
            mat_multiply_matrix_di3(&mut tmp_mat, &spacegroup.bravais_lattice, &conv_sym.rot[i]);
            let mut length2 = 0.0;
            for j in 0..3 {
                for k in 0..3 {
                    let diff = tmp_mat[j][k] - std_lattice[j][k];
                    length2 += diff * diff;
                }
            }
            let length = sqrt(length2);
            if length < min_length - symprec {
                mat_copy_matrix_d3(&mut rot_lat, &tmp_mat);
                rot_i = i as c_int;
                min_length = length;
            }
        }
    }
    let mut min_length = 2.0;
    let lattice_rank = if spacegroup.hall_number > 0 { 3 } else { 2 };
    if rot_i > -1 {
        for i in 0..conv_sym.size as usize {
            if mat_check_identity_matrix_i3(&conv_sym.rot[i], &conv_sym.rot[rot_i as usize]) != 0 {
                mat_cast_matrix_3i_to_3d(&mut tmp_mat, &conv_sym.rot[i]);
                let tmp = tmp_mat;
                mat_inverse_matrix_d3(&mut tmp_mat, &tmp, 0.0);
                mat_multiply_matrix_vector_d3(&mut p, &tmp_mat, &spacegroup.origin_shift);
                mat_multiply_matrix_vector_d3(&mut tmp_vec, &tmp_mat, &conv_sym.trans[i]);
                for j in 0..lattice_rank as usize {
                    p[j] -= tmp_vec[j];
                    p[j] -= mat_Nint(p[j]) as c_double;
                }
                for j in lattice_rank as usize..3 {
                    p[j] -= tmp_vec[j];
                }
                let length = sqrt(mat_norm_squared_d3(&p));
                if length < min_length - symprec {
                    min_length = length;
                    for j in 0..lattice_rank as usize {
                        p[j] = mat_Dmod1(p[j]);
                    }
                    mat_copy_vector_d3(&mut shortest_p, &p);
                }
            }
        }
        mat_copy_vector_d3(&mut spacegroup.origin_shift, &shortest_p);
        mat_copy_matrix_d3(&mut spacegroup.bravais_lattice, &rot_lat);
    }
    1
}

fn measure_rigid_rotation(
    rotation: &mut [[c_double; 3]],
    bravais_lattice: &[[c_double; 3]],
    std_lattice: &[[c_double; 3]],
) {
    let mut brv_basis = [[0.; 3]; 3];
    let mut std_basis = [[0.; 3]; 3];
    let mut inv_brv_basis = [[0.; 3]; 3];
    get_orthonormal_basis(&mut brv_basis, bravais_lattice);
    get_orthonormal_basis(&mut std_basis, std_lattice);
    mat_inverse_matrix_d3(&mut inv_brv_basis, &brv_basis, 0.0);
    mat_multiply_matrix_d3(rotation, &std_basis, &inv_brv_basis);
}

fn get_orthonormal_basis(basis: &mut [[c_double; 3]], lattice: &[[c_double; 3]]) {
    let mut basis_T = [[0.; 3]; 3];
    let mut lattice_T = [[0.; 3]; 3];
    mat_transpose_matrix_d3(&mut lattice_T, lattice);
    mat_copy_vector_d3(&mut basis_T[0], &lattice_T[0]);
    mat_cross_product_d3(&mut basis_T[2], &lattice_T[0], &lattice_T[1]);
    let tmp = basis_T[2];
    mat_cross_product_d3(&mut basis_T[1], &tmp, &lattice_T[0]);
    for i in 0..3 {
        let length = sqrt(mat_norm_squared_d3(&basis_T[i]));
        for j in 0..3 {
            basis_T[i][j] /= length;
        }
    }
    mat_transpose_matrix_d3(basis, &basis_T);
}
