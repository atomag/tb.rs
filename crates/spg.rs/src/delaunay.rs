use crate::src::mathfunc::{
    mat_cast_matrix_3d_to_3i, mat_copy_matrix_d3, mat_get_determinant_d3, mat_get_determinant_i3,
    mat_inverse_matrix_d3, mat_multiply_matrix_d3, mat_norm_squared_d3,
};

#[inline]
fn mat_Dabs(a: f64) -> f64 {
    a.abs()
}

#[inline]
fn abs(x: i32) -> i32 {
    x.abs()
}

static NUM_ATTEMPTS: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
pub const ZERO_PREC: f64 = 1e-10f64;
fn get_num_attempts() -> i32 {
    *NUM_ATTEMPTS.get_or_init(|| {
        if let Ok(v) = std::env::var("SPGLIB_NUM_ATTEMPTS") {
            if let Ok(n) = v.parse::<i32>() {
                if n > 0 && n < i32::MAX {
                    return n;
                }
            }
        }
        1000 as i32
    })
}
pub(crate) fn del_delaunay_reduce(
    min_lattice: &mut [[f64; 3]],
    lattice: &[[f64; 3]],
    symprec: f64,
) -> i32 {
    return delaunay_reduce(min_lattice, lattice, -1 as i32, symprec);
}
pub(crate) fn del_layer_delaunay_reduce(
    min_lattice: &mut [[f64; 3]],
    lattice: &[[f64; 3]],
    aperiodic_axis: i32,
    symprec: f64,
) -> i32 {
    return delaunay_reduce(min_lattice, lattice, aperiodic_axis, symprec);
}
fn delaunay_reduce(
    red_lattice: &mut [[f64; 3]],
    lattice: &[[f64; 3]],
    aperiodic_axis: i32,
    symprec: f64,
) -> i32 {
    let mut succeeded: i32 = 0;
    let lattice_rank: i32;
    let mut tmp_mat_int: [[i32; 3]; 3] = [[0; 3]; 3];
    let volume: f64;
    let mut orig_lattice: [[f64; 3]; 3] = [[0.; 3]; 3];
    let mut tmp_mat: [[f64; 3]; 3] = [[0.; 3]; 3];
    let mut basis: [[f64; 3]; 4] = [[0.; 3]; 4];
    mat_copy_matrix_d3(&mut orig_lattice, lattice);
    lattice_rank = get_extended_basis(&mut basis, lattice, aperiodic_axis);
    let max_attempt: i32 = get_num_attempts();
    for _attempt in 0..max_attempt {
        succeeded = delaunay_reduce_basis(&mut basis, lattice_rank, symprec);
        if succeeded != 0 {
            break;
        }
    }
    if succeeded != 0 {
        get_delaunay_shortest_vectors(&mut basis, lattice_rank, symprec);
        for i in 0..3 {
            for j in 0..3 {
                red_lattice[i as usize][j as usize] = basis[j as usize][i as usize];
            }
        }
        if lattice_rank == 2 as i32 && aperiodic_axis != 2 as i32 {
            for i_0 in 0..3 {
                for j_0 in 0..3 {
                    if j_0 == aperiodic_axis {
                        red_lattice[i_0 as usize][j_0 as usize] =
                            basis[2 as i32 as usize][i_0 as usize];
                        red_lattice[i_0 as usize][2 as i32 as usize] =
                            basis[j_0 as usize][i_0 as usize];
                    }
                }
            }
        }
        volume = mat_get_determinant_d3(red_lattice);
        if mat_Dabs(volume) < symprec {
            eprintln!("spglib: Minimum lattice has no volume.");
        } else {
            if volume < 0 as i32 as f64 {
                for i_1 in 0..3 {
                    for j_1 in 0..3 {
                        red_lattice[i_1 as usize][j_1 as usize] =
                            -red_lattice[i_1 as usize][j_1 as usize];
                    }
                }
            }
            mat_inverse_matrix_d3(&mut tmp_mat, red_lattice, symprec);
            let mut tmp_mat_2: [[f64; 3]; 3] = [[0.; 3]; 3];
            mat_multiply_matrix_d3(&mut tmp_mat_2, &tmp_mat, &orig_lattice);
            tmp_mat = tmp_mat_2;
            mat_cast_matrix_3d_to_3i(&mut tmp_mat_int, &tmp_mat);
            if abs(mat_get_determinant_i3(&tmp_mat_int)) != 1 as i32 {
                eprintln!(
                    "spglib: Determinant of Delaunay change of basis matrix has to be 1 or -1."
                );
            } else {
                return 1 as i32;
            }
        }
    }
    return 0 as i32;
}
fn get_delaunay_shortest_vectors(basis: &mut [[f64; 3]; 4], lattice_rank: i32, symprec: f64) {
    let mut tmpmat: [[f64; 3]; 3] = [[0.; 3]; 3];
    let mut b: [[f64; 3]; 7] = [[0.; 3]; 7];
    for i in 0..2 {
        for j in 0..3 {
            b[i as usize][j as usize] = basis[i as usize][j as usize];
        }
    }
    for i in 0..3 {
        b[2 as i32 as usize][i as usize] =
            basis[0 as i32 as usize][i as usize] + basis[1 as i32 as usize][i as usize];
    }
    for i in 2..4 {
        for j in 0..3 {
            b[(i + 1 as i32) as usize][j as usize] = basis[i as usize][j as usize];
        }
    }
    for i in 0..3 {
        b[5 as i32 as usize][i as usize] =
            basis[1 as i32 as usize][i as usize] + basis[2 as i32 as usize][i as usize];
    }
    for i in 0..3 {
        b[6 as i32 as usize][i as usize] =
            basis[2 as i32 as usize][i as usize] + basis[0 as i32 as usize][i as usize];
    }
    if lattice_rank == 3 as i32 {
        for _i in 0..6 {
            for j in 0..6 {
                if mat_norm_squared_d3(&b[j as usize])
                    > mat_norm_squared_d3(&b[(j + 1 as i32) as usize]) + ZERO_PREC
                {
                    b.swap(j as usize, (j + 1 as i32) as usize);
                }
            }
        }
    } else {
        for _i in 0..2 {
            for j in 0..2 {
                if mat_norm_squared_d3(&b[j as usize])
                    > mat_norm_squared_d3(&b[(j + 1 as i32) as usize]) + ZERO_PREC
                {
                    b.swap(j as usize, (j + 1 as i32) as usize);
                }
            }
        }
        for _i in 3..6 {
            for j in 3..6 {
                if mat_norm_squared_d3(&b[j as usize])
                    > mat_norm_squared_d3(&b[(j + 1 as i32) as usize]) + ZERO_PREC
                {
                    b.swap(j as usize, (j + 1 as i32) as usize);
                }
            }
        }
    }
    for i in 2..7 {
        for j in 0..3 {
            tmpmat[j as usize][0 as i32 as usize] = b[0 as i32 as usize][j as usize];
            tmpmat[j as usize][1 as i32 as usize] = b[1 as i32 as usize][j as usize];
            tmpmat[j as usize][2 as i32 as usize] = b[i as usize][j as usize];
        }
        if mat_Dabs(mat_get_determinant_d3(&tmpmat)) > symprec {
            for j in 0..3 {
                basis[0 as i32 as usize][j as usize] = b[0 as i32 as usize][j as usize];
                basis[1 as i32 as usize][j as usize] = b[1 as i32 as usize][j as usize];
                basis[2 as i32 as usize][j as usize] = b[i as usize][j as usize];
            }
            return;
        }
    }
}
fn delaunay_reduce_basis(basis: &mut [[f64; 3]; 4], lattice_rank: i32, symprec: f64) -> i32 {
    let mut dot_product: f64;
    for i in 0..3 {
        for j in (i + 1)..4 {
            dot_product = 0.0f64;
            for k in 0..3 {
                dot_product += basis[i as usize][k as usize] * basis[j as usize][k as usize];
            }
            if dot_product > symprec {
                if i < lattice_rank {
                    for k in 0..4 {
                        if k == i || k == j {
                            continue;
                        }
                        for l in 0..3 {
                            basis[k as usize][l as usize] += basis[i as usize][l as usize];
                        }
                    }
                    for k in 0..3 {
                        basis[i as usize][k as usize] = -basis[i as usize][k as usize];
                    }
                    return 0 as i32;
                } else {
                    eprintln!(
                        "spglib: Dot product between basis {}, {} larger than 0.",
                        i + 1,
                        j + 1
                    );
                }
            }
        }
    }
    return 1 as i32;
}
fn get_extended_basis(basis: &mut [[f64; 3]; 4], lattice: &[[f64; 3]], aperiodic_axis: i32) -> i32 {
    let mut lattice_rank: i32;
    if aperiodic_axis == -1 as i32 {
        lattice_rank = 3 as i32;
        for i in 0..3 {
            for j in 0..3 {
                basis[i as usize][j as usize] = lattice[j as usize][i as usize];
            }
        }
    } else {
        lattice_rank = 0 as i32;
        for i in 0..3 {
            if i != aperiodic_axis {
                for j in 0..3 {
                    basis[lattice_rank as usize][j as usize] = lattice[j as usize][i as usize];
                }
                lattice_rank += 1;
            }
        }
        for j in 0..3 {
            basis[lattice_rank as usize][j as usize] = lattice[j as usize][aperiodic_axis as usize];
        }
    }
    for i in 0..3 {
        basis[3 as i32 as usize][i as usize] = -lattice[i as usize][0 as i32 as usize]
            - lattice[i as usize][1 as i32 as usize]
            - lattice[i as usize][2 as i32 as usize];
    }
    return lattice_rank;
}
pub(crate) fn del_layer_delaunay_reduce_2D(
    red_lattice: &mut [[f64; 3]],
    lattice: &[[f64; 3]],
    unique_axis: i32,
    aperiodic_axis: i32,
    symprec: f64,
) -> i32 {
    let mut succeeded: i32 = 0;
    let lattice_rank: i32;
    let volume: f64;
    let mut basis: [[f64; 3]; 3] = [[0.; 3]; 3];
    let mut lattice_2D: [[f64; 2]; 3] = [[0.; 2]; 3];
    let mut unique_vec: [f64; 3] = [0.; 3];

    let mut j: i32 = -1 as i32;
    let mut k: i32 = -1 as i32;
    if aperiodic_axis == -1 as i32 || unique_axis == aperiodic_axis {
        for i in 0..3 {
            if i != unique_axis {
                if j == -1 as i32 {
                    j = i;
                } else {
                    k = i;
                }
            }
        }
        lattice_rank = 2 as i32;
    } else {
        for i_0 in 0..3 {
            if i_0 != unique_axis && i_0 != aperiodic_axis {
                j = i_0;
            }
        }
        k = aperiodic_axis;
        lattice_rank = 1 as i32;
    }
    for i_1 in 0..3 {
        unique_vec[i_1 as usize] = lattice[i_1 as usize][unique_axis as usize];
        lattice_2D[i_1 as usize][0 as i32 as usize] = lattice[i_1 as usize][j as usize];
        lattice_2D[i_1 as usize][1 as i32 as usize] = lattice[i_1 as usize][k as usize];
    }
    get_extended_basis_2D(&mut basis, &lattice_2D);
    let max_attempt: i32 = get_num_attempts();
    for _attempt in 0..max_attempt {
        succeeded = delaunay_reduce_basis_2D(&mut basis, lattice_rank, symprec);
        if succeeded != 0 {
            break;
        }
    }
    if succeeded != 0 {
        get_delaunay_shortest_vectors_2D(&mut basis, &unique_vec, lattice_rank, symprec);
        for i_2 in 0..3 {
            red_lattice[i_2 as usize][unique_axis as usize] =
                lattice[i_2 as usize][unique_axis as usize];
            red_lattice[i_2 as usize][j as usize] = basis[0 as i32 as usize][i_2 as usize];
            red_lattice[i_2 as usize][k as usize] = basis[1 as i32 as usize][i_2 as usize];
        }
        volume = mat_get_determinant_d3(red_lattice);
        if mat_Dabs(volume) < symprec {
            eprintln!("spglib: Minimum lattice has no volume.");
        } else {
            if volume < 0 as i32 as f64 {
                for i_3 in 0..3 {
                    red_lattice[i_3 as usize][unique_axis as usize] =
                        -red_lattice[i_3 as usize][unique_axis as usize];
                }
            }
            return 1 as i32;
        }
    }
    return 0 as i32;
}
fn delaunay_reduce_basis_2D(basis: &mut [[f64; 3]; 3], lattice_rank: i32, symprec: f64) -> i32 {
    let mut dot_product: f64;
    for i in 0..2 {
        for j in (i + 1)..3 {
            dot_product = 0.0f64;
            for k in 0..3 {
                dot_product += basis[i as usize][k as usize] * basis[j as usize][k as usize];
            }
            if dot_product > symprec {
                if i < lattice_rank {
                    for k in 0..3 {
                        if k == i || k == j {
                            continue;
                        }
                        for l in 0..3 {
                            basis[k as usize][l as usize] +=
                                2 as i32 as f64 * basis[i as usize][l as usize];
                        }
                        break;
                    }
                    for k in 0..3 {
                        basis[i as usize][k as usize] = -basis[i as usize][k as usize];
                    }
                    return 0 as i32;
                } else {
                    eprintln!(
                        "spglib: Dot product between basis {}, {} larger than 0.",
                        i + 1,
                        j + 1
                    );
                }
            }
        }
    }
    return 1 as i32;
}
fn get_delaunay_shortest_vectors_2D(
    basis: &mut [[f64; 3]; 3],
    unique_vec: &[f64; 3],
    lattice_rank: i32,
    symprec: f64,
) {
    let mut b: [[f64; 3]; 4] = [[0.; 3]; 4];
    let mut tmpmat: [[f64; 3]; 3] = [[0.; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            b[i as usize][j as usize] = basis[i as usize][j as usize];
        }
    }
    for i in 0..3 {
        b[3 as i32 as usize][i as usize] =
            basis[0 as i32 as usize][i as usize] + basis[1 as i32 as usize][i as usize];
    }
    for _i in (lattice_rank % 2 as i32)..3 as i32 {
        for j in (lattice_rank % 2 as i32)..3 as i32 {
            if mat_norm_squared_d3(&b[j as usize])
                > mat_norm_squared_d3(&b[(j + 1 as i32) as usize]) + ZERO_PREC
            {
                b.swap(j as usize, (j + 1 as i32) as usize);
            }
        }
    }
    for i in 0..3 {
        tmpmat[i as usize][0 as i32 as usize] = b[0 as i32 as usize][i as usize];
        tmpmat[i as usize][1 as i32 as usize] = unique_vec[i as usize];
    }
    for i in 1..4 {
        for j in 0..3 {
            tmpmat[j as usize][2 as i32 as usize] = b[i as usize][j as usize];
        }
        if mat_Dabs(mat_get_determinant_d3(&tmpmat)) > symprec {
            for j in 0..3 {
                basis[0 as i32 as usize][j as usize] = b[0 as i32 as usize][j as usize];
                basis[1 as i32 as usize][j as usize] = b[i as usize][j as usize];
            }
            break;
        }
    }
}
fn get_extended_basis_2D(basis: &mut [[f64; 3]; 3], lattice: &[[f64; 2]; 3]) {
    for i in 0..2 {
        for j in 0..3 {
            basis[i as usize][j as usize] = lattice[j as usize][i as usize];
        }
    }
    for i in 0..3 {
        basis[2 as i32 as usize][i as usize] =
            -lattice[i as usize][0 as i32 as usize] - lattice[i as usize][1 as i32 as usize];
    }
}
