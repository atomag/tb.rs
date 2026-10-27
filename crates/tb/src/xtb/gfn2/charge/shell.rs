use std::f64::consts::PI;

use mctc::io::Structure;
use nalgebra::Matrix3;
use ndarray::{s, Array1, Array2};

use crate::basis::BasisSet;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::wignerseitz::WignerSeitzCell;
use crate::xtb::gfn2::parameters::coulomb::{GFN2_HUBBARD_PARAMETER, GFN2_SHELL_HUBBARD_DELTA};
use mctc::lattice::get_lattice_points_cutoff;

const GFN2_GEXP: f64 = 2.0;
const GFN2_RCUT: f64 = 10.0;
const EWD_TOL: f64 = 1.490_116_119_384_765_6e-8;

pub(crate) fn potential(
    structure: &Structure,
    basis: &BasisSet,
    wfn: &ElectronicState,
) -> Array1<f64> {
    let mut v = Array1::zeros(basis.nsh);
    let qsh = wfn
        .qsh
        .first()
        .expect("shell Coulomb potential needs a shell-charge channel");
    assert_eq!(
        qsh.len(),
        basis.nsh,
        "shell Coulomb potential needs one charge per shell"
    );
    let n = basis.nsh;
    if n == 0 {
        return v;
    }

    let amat = build_shell_coulomb_matrix(structure, basis);
    for i in 0..n {
        let mut vi = 0.0;
        for j in 0..n {
            vi += amat[[i, j]] * qsh[j];
        }
        v[i] = vi;
    }

    v
}

pub(crate) fn energy(structure: &Structure, basis: &BasisSet, wfn: &ElectronicState) -> f64 {
    let qsh = wfn
        .qsh
        .first()
        .expect("shell Coulomb energy needs a shell-charge channel");
    assert_eq!(
        qsh.len(),
        basis.nsh,
        "shell Coulomb energy needs one charge per shell"
    );
    let n = basis.nsh;
    if n == 0 {
        return 0.0;
    }

    let amat = build_shell_coulomb_matrix(structure, basis);
    let mut energy = 0.0;
    for i in 0..n {
        let mut vi = 0.0;
        for j in 0..n {
            vi += amat[[i, j]] * qsh[j];
        }
        energy += 0.5 * qsh[i] * vi;
    }

    energy
}

fn build_shell_coulomb_matrix(structure: &Structure, basis: &BasisSet) -> Array2<f64> {
    let hardness = build_shell_hardness(structure, basis);

    let amat = if structure.periodic != mctc::io::PeriodicBoundary::None {
        build_amat_3d(structure, basis, &hardness, GFN2_GEXP, GFN2_RCUT)
            .expect("periodic GFN2 shell Coulomb matrix construction failed")
    } else {
        build_amat_0d(structure, basis, &hardness, GFN2_GEXP)
    };

    if diagnostic_env_var!("TB_DEBUG_SHELL_AMAT").is_ok() {
        let n = amat.nrows().min(amat.ncols());
        let norm = amat.iter().map(|v| v * v).sum::<f64>().sqrt();
        let a11 = if n > 0 { amat[[0, 0]] } else { 0.0 };
        let a12 = if n > 1 { amat[[1, 0]] } else { 0.0 };
        eprintln!(
            "DBG_SHELL_AMAT {:.12} {:.12} {:.12} nsh={}",
            norm, a11, a12, n
        );
    }

    amat
}

fn build_shell_hardness(structure: &Structure, basis: &BasisSet) -> Vec<f64> {
    let mut hardness = vec![0.0; basis.nsh];

    for ish in 0..basis.nsh {
        let iat = basis.sh2at[ish];
        assert!(
            iat < structure.natoms,
            "GFN2 shell maps to an out-of-range atom"
        );

        let z = structure.elements[iat].atomic_number() as usize;
        let is = basis.ish_at[iat];
        let local_ish = ish
            .checked_sub(is)
            .expect("GFN2 shell precedes its atom shell offset");
        assert!(
            local_ish < crate::xtb::gfn2::parameters::basis::MAX_SHELL,
            "GFN2 local shell exceeds the parameter table"
        );
        let l = crate::xtb::gfn2::parameters::basis::ANG_SHELL[z][local_ish];
        let base = GFN2_HUBBARD_PARAMETER[z];
        let delta = GFN2_SHELL_HUBBARD_DELTA[z][l];
        hardness[ish] = base * (1.0 + delta);
    }

    hardness
}

fn build_amat_0d(
    structure: &Structure,
    basis: &BasisSet,
    hardness: &[f64],
    gexp: f64,
) -> Array2<f64> {
    let mut amat = Array2::zeros((basis.nsh, basis.nsh));

    for iat in 0..structure.natoms {
        let ii = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];

        for jat in 0..=iat {
            if jat < iat {
                let jj = basis.ish_at[jat];
                let nsh_j = basis.nsh_at[jat];
                let vec = structure.positions[jat] - structure.positions[iat];
                let r = vec.norm();
                if r < EWD_TOL {
                    continue;
                }

                for local_ish in 0..nsh_i {
                    let ish = ii + local_ish;
                    let ui = hardness[ish].max(1.0e-12);
                    for local_jsh in 0..nsh_j {
                        let jsh = jj + local_jsh;
                        let uj = hardness[jsh].max(1.0e-12);
                        let gam = 0.5 * (ui + uj);
                        let val = 1.0 / (r.powf(gexp) + gam.powf(-gexp)).powf(1.0 / gexp);
                        amat[[jsh, ish]] += val;
                        amat[[ish, jsh]] += val;
                    }
                }
            } else {
                for local_ish in 0..nsh_i {
                    let ish = ii + local_ish;
                    let ui = hardness[ish].max(1.0e-12);
                    for local_jsh in 0..local_ish {
                        let jsh = ii + local_jsh;
                        let uj = hardness[jsh].max(1.0e-12);
                        let gam = 0.5 * (ui + uj);
                        amat[[jsh, ish]] += gam;
                        amat[[ish, jsh]] += gam;
                    }
                    amat[[ish, ish]] += ui;
                }
            }
        }
    }

    amat
}

fn build_amat_3d(
    structure: &Structure,
    basis: &BasisSet,
    hardness: &[f64],
    gexp: f64,
    rcut: f64,
) -> Result<Array2<f64>> {
    let lattice = structure
        .lattice
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("periodic GFN2 structure has no lattice".to_string()))?
        .vectors;
    let lattice_arr = matrix3_to_array2(&lattice);

    let volume = lattice.determinant().abs();
    if volume <= EWD_TOL {
        return Err(Error::InvalidInput(
            "periodic GFN2 lattice has zero volume".to_string(),
        ));
    }

    let alpha = search_alpha_3d(&lattice_arr, volume).ok_or_else(|| {
        Error::Numerical("failed to determine GFN2 Ewald splitting parameter".to_string())
    })?;
    let dir_cutoff = get_dir_cutoff(alpha, EWD_TOL);
    let rec_cutoff = get_rec_cutoff(alpha, volume, EWD_TOL);

    let periodic = [true, true, true];
    let dtrans = get_lattice_points_cutoff(&periodic, lattice_arr.view(), dir_cutoff)?;

    let inv = lattice.try_inverse().ok_or_else(|| {
        Error::InvalidInput("periodic GFN2 lattice is not invertible".to_string())
    })?;
    let rec = (2.0 * PI) * inv.transpose();
    let rec_arr = matrix3_to_array2(&rec);
    let rtrans_full = get_lattice_points_cutoff(&periodic, rec_arr.view(), rec_cutoff)?;
    let rtrans = if rtrans_full.ncols() > 1 {
        rtrans_full.slice(s![.., 1..]).to_owned()
    } else {
        Array2::zeros((3, 0))
    };

    let ws = WignerSeitzCell::new(structure)?;
    let mut amat = Array2::zeros((basis.nsh, basis.nsh));
    let sqrtpi = PI.sqrt();

    for iat in 0..structure.natoms {
        let ii = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];

        for jat in 0..iat {
            let jj = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let nimg = ws.nimg[[iat, jat]];
            if nimg == 0 {
                continue;
            }
            let wsw = 1.0 / nimg as f64;

            for img in 0..nimg {
                let tr = ws.tridx[[img, iat, jat]];
                let vec = [
                    structure.positions[iat].x - structure.positions[jat].x - ws.trans[[0, tr]],
                    structure.positions[iat].y - structure.positions[jat].y - ws.trans[[1, tr]],
                    structure.positions[iat].z - structure.positions[jat].z - ws.trans[[2, tr]],
                ];

                let rtmp = amat_rec_3d(vec, volume, alpha, &rtrans);
                for local_ish in 0..nsh_i {
                    let ish = ii + local_ish;
                    let ui = hardness[ish].max(1.0e-12);
                    for local_jsh in 0..nsh_j {
                        let jsh = jj + local_jsh;
                        let uj = hardness[jsh].max(1.0e-12);
                        let gam = 0.5 * (ui + uj);
                        let dtmp = amat_dir_3d(vec, gam, gexp, rcut, alpha, &dtrans);
                        let aval = (dtmp + rtmp) * wsw;
                        amat[[jsh, ish]] += aval;
                        amat[[ish, jsh]] += aval;
                    }
                }
            }
        }

        let nimg_ii = ws.nimg[[iat, iat]];
        if nimg_ii == 0 {
            continue;
        }
        let wsw = 1.0 / nimg_ii as f64;

        for img in 0..nimg_ii {
            let tr = ws.tridx[[img, iat, iat]];
            let vec = [ws.trans[[0, tr]], ws.trans[[1, tr]], ws.trans[[2, tr]]];
            let rtmp = amat_rec_3d(vec, volume, alpha, &rtrans) - 2.0 * alpha / sqrtpi;

            for local_ish in 0..nsh_i {
                let ish = ii + local_ish;
                let ui = hardness[ish].max(1.0e-12);

                for local_jsh in 0..local_ish {
                    let jsh = ii + local_jsh;
                    let uj = hardness[jsh].max(1.0e-12);
                    let gam = 0.5 * (ui + uj);
                    let dtmp = amat_dir_3d(vec, gam, gexp, rcut, alpha, &dtrans);
                    let aval = (dtmp + rtmp + gam) * wsw;
                    amat[[jsh, ish]] += aval;
                    amat[[ish, jsh]] += aval;
                }

                let dtmp = amat_dir_3d(vec, ui, gexp, rcut, alpha, &dtrans);
                let aval = (dtmp + rtmp + ui) * wsw;
                amat[[ish, ish]] += aval;
            }
        }
    }

    Ok(amat)
}

fn fsmooth(r: f64, rcut: f64) -> f64 {
    const OFFSET: f64 = 1.0;
    if r < rcut - OFFSET {
        1.0
    } else if r > rcut {
        0.0
    } else {
        let x = (r - (rcut - OFFSET)) / OFFSET;
        -6.0 * x.powi(5) + 15.0 * x.powi(4) - 10.0 * x.powi(3) + 1.0
    }
}

fn amat_dir_3d(
    rij: [f64; 3],
    gam: f64,
    gexp: f64,
    rcut: f64,
    alpha: f64,
    trans: &Array2<f64>,
) -> f64 {
    let mut value = 0.0;
    let gam_eff = gam.max(1.0e-12);

    for itr in 0..trans.ncols() {
        let vec = [
            rij[0] + trans[[0, itr]],
            rij[1] + trans[[1, itr]],
            rij[2] + trans[[2, itr]],
        ];
        let r = norm3(vec);
        if r < EWD_TOL {
            continue;
        }

        let fcut = fsmooth(r, rcut);
        let ko = 1.0 / (r.powf(gexp) + gam_eff.powf(-gexp)).powf(1.0 / gexp);
        let tmp = fcut * ko + (1.0 - fcut) / r - libm::erf(alpha * r) / r;
        value += tmp;
    }

    value
}

fn amat_rec_3d(rij: [f64; 3], volume: f64, alpha: f64, trans: &Array2<f64>) -> f64 {
    let mut value = 0.0;
    if volume <= EWD_TOL || alpha <= 0.0 {
        return value;
    }

    let fac = 4.0 * PI / volume;
    let alpha2 = alpha * alpha;

    for itr in 0..trans.ncols() {
        let g = [trans[[0, itr]], trans[[1, itr]], trans[[2, itr]]];
        let g2 = dot3(g, g);
        if g2 < EWD_TOL {
            continue;
        }

        let gv = dot3(rij, g);
        let expk = fac * (-0.25 * g2 / alpha2).exp() / g2;
        value += gv.cos() * expk;
    }

    value
}

fn search_alpha_3d(lattice: &Array2<f64>, volume: f64) -> Option<f64> {
    if lattice.shape() != [3, 3] {
        return None;
    }
    let lat = Matrix3::new(
        lattice[[0, 0]],
        lattice[[0, 1]],
        lattice[[0, 2]],
        lattice[[1, 0]],
        lattice[[1, 1]],
        lattice[[1, 2]],
        lattice[[2, 0]],
        lattice[[2, 1]],
        lattice[[2, 2]],
    );
    let inv = lat.try_inverse()?;
    let rec = matrix3_to_array2(&((2.0 * PI) * inv.transpose()));

    let rlen = min_column_norm(&rec)?;
    let dlen = min_column_norm(lattice)?;

    let alpha0 = EWD_TOL;
    let mut alpha = alpha0;
    let mut diff = rec_dir_diff(alpha, rlen, dlen, volume);

    let mut stat = 0;
    while diff < -EWD_TOL && alpha <= f64::MAX / 2.0 {
        alpha *= 2.0;
        diff = rec_dir_diff(alpha, rlen, dlen, volume);
    }
    if alpha > f64::MAX / 2.0 {
        stat = 1;
    } else if (alpha - alpha0).abs() < f64::EPSILON {
        stat = 2;
    }

    let mut alpl = 0.5 * alpha;
    let mut alpr = alpha;

    if stat == 0 {
        while diff < EWD_TOL && alpha <= f64::MAX / 2.0 {
            alpha *= 2.0;
            diff = rec_dir_diff(alpha, rlen, dlen, volume);
        }
        if alpha > f64::MAX / 2.0 {
            stat = 3;
        } else {
            alpr = alpha;
        }
    }

    if stat == 0 {
        alpha = 0.5 * (alpl + alpr);
        diff = rec_dir_diff(alpha, rlen, dlen, volume);
        let mut it = 0;
        while diff.abs() > EWD_TOL && it <= 30 {
            if diff < 0.0 {
                alpl = alpha;
            } else {
                alpr = alpha;
            }
            alpha = 0.5 * (alpl + alpr);
            diff = rec_dir_diff(alpha, rlen, dlen, volume);
            it += 1;
        }
        if it > 30 {
            stat = 4;
        }
    }

    if stat == 0 {
        Some(alpha)
    } else {
        Some(0.25)
    }
}

fn get_dir_cutoff(alpha: f64, conv: f64) -> f64 {
    search_cutoff(alpha, 0.0, conv, |dist, alp, _| {
        libm::erfc(alp * dist) / dist
    })
}

fn get_rec_cutoff(alpha: f64, volume: f64, conv: f64) -> f64 {
    search_cutoff(alpha, volume, conv, |dist, alp, vol| {
        let g2 = dist * dist;
        4.0 * PI * (-0.25 * g2 / (alp * alp)).exp() / (vol * g2)
    })
}

fn search_cutoff<F>(alpha: f64, volume: f64, conv: f64, value_fn: F) -> f64
where
    F: Fn(f64, f64, f64) -> f64,
{
    let mut x = EWD_TOL;
    let mut y = value_fn(x, alpha, volume);
    while y > conv && x <= f64::MAX / 2.0 {
        x *= 2.0;
        y = value_fn(x, alpha, volume);
    }

    let mut xl = 0.5 * x;
    let mut yl = value_fn(xl, alpha, volume);
    let mut xr = x;
    let mut yr = y;

    for _ in 0..30 {
        if yl - yr <= conv {
            break;
        }
        x = 0.5 * (xl + xr);
        y = value_fn(x, alpha, volume);
        if y >= conv {
            xl = x;
            yl = y;
        } else {
            xr = x;
            yr = y;
        }
    }

    x
}

fn rec_dir_diff(alpha: f64, rlen: f64, dlen: f64, volume: f64) -> f64 {
    let rec = |dist: f64| {
        4.0 * PI * (-0.25 * dist * dist / (alpha * alpha)).exp() / (volume * dist * dist)
    };
    let dir = |dist: f64| libm::erfc(alpha * dist) / dist;
    (rec(4.0 * rlen) - rec(5.0 * rlen)) - (dir(2.0 * dlen) - dir(3.0 * dlen))
}

fn matrix3_to_array2(mat: &Matrix3<f64>) -> Array2<f64> {
    let mut arr = Array2::zeros((3, 3));
    for i in 0..3 {
        for j in 0..3 {
            arr[[i, j]] = mat[(i, j)];
        }
    }
    arr
}

fn min_column_norm(mat: &Array2<f64>) -> Option<f64> {
    if mat.shape() != [3, 3] {
        return None;
    }

    let mut min_norm2 = f64::MAX;
    for col in 0..3 {
        let n2 = mat[[0, col]] * mat[[0, col]]
            + mat[[1, col]] * mat[[1, col]]
            + mat[[2, col]] * mat[[2, col]];
        min_norm2 = min_norm2.min(n2);
    }

    if min_norm2 <= 0.0 {
        None
    } else {
        Some(min_norm2.sqrt())
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}
