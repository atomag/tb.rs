//! Built-in parameter assembly; keep the translated arithmetic order.

use super::coulomb::{GFN2_HUBBARD_PARAMETER, GFN2_SHELL_HUBBARD_DELTA};
use super::repulsion::{ALPHA, EFFECTIVE_CHARGE};
use super::{basis, h0, Parameters};
use mctc::data::pauling_en;
use mctc::env::Real;

#[inline]
fn diagonal_scale(l: usize) -> Real {
    if l == 0 {
        1.85
    } else {
        2.23
    }
}

#[inline]
fn shell_scale(k: usize, l: usize) -> Real {
    if (k == 2 && (l == 0 || l == 1)) || (l == 2 && (k == 0 || k == 1)) {
        2.0
    } else {
        (diagonal_scale(l) + diagonal_scale(k)) * 0.5
    }
}

impl Default for Parameters {
    fn default() -> Self {
        let max_elem = 86;
        let max_shell = 3;

        // Initialize arrays with proper sizes
        let mut selfenergy = vec![vec![0.0; max_shell]; max_elem + 1];
        let mut kcn = vec![vec![0.0; max_shell]; max_elem + 1];
        let kq1 = vec![vec![0.0; max_shell]; max_elem + 1];
        let kq2 = vec![vec![0.0; max_shell]; max_elem + 1];
        let mut hscale =
            vec![vec![vec![vec![0.0; max_shell]; max_shell]; max_elem + 1]; max_elem + 1];
        let mut shpoly = vec![vec![0.0; max_shell]; max_elem + 1];
        let mut refocc = vec![vec![0.0; max_shell]; max_elem + 1];
        let ksig = vec![vec![1.0; max_elem + 1]; max_elem + 1];
        let kpi = vec![vec![1.0; max_elem + 1]; max_elem + 1];
        let kdel = vec![vec![1.0; max_elem + 1]; max_elem + 1];

        // Initialize Hubbard parameters: [mshell, mshell, nid, nid]
        let mut hubbard =
            vec![vec![vec![vec![0.0; max_elem + 1]; max_elem + 1]; max_shell]; max_shell];

        // Hubbard exponent
        let gexp = 2.0;

        // Shell-level tables translated from tblite gfn2.f90 (see h0.rs).
        for z in 1..=max_elem {
            for shell in 0..max_shell {
                selfenergy[z][shell] = h0::GFN2_SELFENERGY[z][shell] as Real;
                kcn[z][shell] = h0::GFN2_KCN[z][shell] as Real;
                shpoly[z][shell] = h0::GFN2_SHPOLY[z][shell] as Real;
                refocc[z][shell] = h0::GFN2_REFOCC[z][shell] as Real;
            }
        }

        // Build hscale exactly in the Fortran form:
        // hscale(jsh, ish, jzp, izp) = zij * kshell(jl, il) * (1 + enscale * (EN_i - EN_j)^2)
        // with kpair = 1.0 for all pairs in GFN2.
        let enscale = 0.02;
        let wexp = 0.5;
        for iz in 1..=max_elem {
            let nsh_i = basis::NSHELL[iz];
            for jz in 1..=max_elem {
                let nsh_j = basis::NSHELL[jz];
                let den = (pauling_en(iz) - pauling_en(jz)).powi(2);
                let enp = 1.0 + enscale * den;

                for ish in 0..nsh_i {
                    let il = basis::ANG_SHELL[iz][ish];
                    let zeta_i = basis::ZETA[iz][ish] as Real;
                    for jsh in 0..nsh_j {
                        let jl = basis::ANG_SHELL[jz][jsh];
                        let zeta_j = basis::ZETA[jz][jsh] as Real;
                        let denom = zeta_i + zeta_j;
                        if denom <= 0.0 {
                            continue;
                        }
                        let pref = 2.0 * (zeta_i * zeta_j).sqrt() / denom;
                        let zij = pref.powf(wexp);
                        let km = shell_scale(jl, il) * enp;
                        hscale[iz][jz][ish][jsh] = zij * km;
                    }
                }
            }
        }

        // Build shell-resolved Hubbard parameters exactly as tblite does for the
        // effective Coulomb model:
        // hardness(ish, isp) = hubbard_parameter(izp) * shell_hubbard(il, izp)
        // with shell_hubbard = 1 + shell_hubbard_delta, then
        // hubbard(jsh, ish, jzp, izp) = 0.5 * (hardness(ish, izp) + hardness(jsh, jzp)).
        let mut shell_hardness = vec![vec![0.0; max_elem + 1]; max_shell];
        for iz in 1..=max_elem {
            let nsh = basis::NSHELL[iz].min(max_shell);
            for ish in 0..nsh {
                let l = basis::ANG_SHELL[iz][ish].min(2);
                shell_hardness[ish][iz] =
                    GFN2_HUBBARD_PARAMETER[iz] * (1.0 + GFN2_SHELL_HUBBARD_DELTA[iz][l]);
            }
        }
        for iz in 1..=max_elem {
            let nsh_i = basis::NSHELL[iz].min(max_shell);
            for jz in 1..=max_elem {
                let nsh_j = basis::NSHELL[jz].min(max_shell);
                for ish in 0..nsh_i {
                    for jsh in 0..nsh_j {
                        hubbard[jsh][ish][jz][iz] =
                            0.5 * (shell_hardness[ish][iz] + shell_hardness[jsh][jz]);
                    }
                }
            }
        }

        Self {
            s6: 1.0,
            s8: 2.7,
            s9: 5.0,
            a1: 0.52,
            a2: 5.0,
            rep_kexp: 1.5,
            rep_rexp: 1.0,
            rep_kexp_light: 1.0,
            enscale: 0.02,
            wexp: 0.5,
            kdiag: [1.85, 2.23, 2.23, 2.23, 2.23],
            rep_alpha: ALPHA.to_vec(),
            rep_zeff: EFFECTIVE_CHARGE.to_vec(),
            selfenergy,
            kcn,
            kq1,
            kq2,
            hscale,
            shpoly,
            refocc,
            ksig,
            kpi,
            kdel,
            hubbard,
            gexp,
        }
    }
}
