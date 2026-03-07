//! Faithful tblite GFN2 multipole (AES/AXC) matrix implementation.
//!
//! Reference:
//! - tblite/src/tblite/coulomb/multipole.f90
//! - tblite/src/tblite/coulomb/ewald.f90

use std::f64::consts::PI;

use mctc::io::{PeriodicBoundary, Structure};
use nalgebra::Matrix3;
use ndarray::{s, Array2, Array3, Array4};

use crate::cutoff::get_lattice_points_cutoff;
use crate::error::Result;
use crate::wignerseitz::WignerSeitzCell;
use crate::xtb::gfn2_coulomb_data::{
    GFN2_MP_DKERNEL, GFN2_MP_DMP3, GFN2_MP_DMP5, GFN2_MP_KEXP, GFN2_MP_QKERNEL, GFN2_MP_RAD,
    GFN2_MP_RMAX, GFN2_MP_SHIFT, GFN2_MP_VCN,
};

const EPS: f64 = 1.490_116_119_384_765_6e-8;
const CONV: f64 = 100.0 * EPS;
const SQRT_PI: f64 = 1.772_453_850_905_516_1;
const TWO_PI: f64 = 2.0 * PI;
const MPSCALE_Q: [f64; 6] = [1.0, 2.0, 1.0, 2.0, 2.0, 1.0];

/// Direct tblite multipole matrix model used for GFN2 AES/AXC.
///
/// Tensor shapes follow Fortran layout semantics:
/// - `amat_sd(k, jat, iat)`     -> `amat_sd[[k, jat, iat]]`
/// - `amat_dd(k, jat, l, iat)`  -> `amat_dd[[k, jat, l, iat]]`
/// - `amat_sq(m, jat, iat)`     -> `amat_sq[[m, jat, iat]]`
///
/// Quadrupoles are in Fortran order: `(xx, xy, yy, xz, yz, zz)`.
#[derive(Debug, Clone)]
pub struct TbliteMultipole {
    pub dkernel: Vec<f64>,
    pub qkernel: Vec<f64>,
    pub mrad: Vec<f64>,
    pub amat_sd: Array3<f64>,
    pub amat_dd: Array4<f64>,
    pub amat_sq: Array3<f64>,
}

impl TbliteMultipole {
    /// Build GFN2 multipole matrices for a structure and optional CN values.
    ///
    /// If `cn` is `None`, the GFN2 reference valence CN is used per element.
    pub fn from_gfn2(structure: &Structure, cn: Option<&[f64]>) -> Result<Self> {
        let nat = structure.natoms;
        let mut dkernel = vec![0.0; nat];
        let mut qkernel = vec![0.0; nat];
        let mut mrad = vec![0.0; nat];

        for iat in 0..nat {
            let z = structure.elements[iat].atomic_number() as usize;
            let iz = z.min(GFN2_MP_RAD.len().saturating_sub(1));

            dkernel[iat] = GFN2_MP_DKERNEL[iz];
            qkernel[iat] = GFN2_MP_QKERNEL[iz];

            let cn_i = cn
                .and_then(|vals| vals.get(iat))
                .copied()
                .unwrap_or(GFN2_MP_VCN[iz]);
            let arg = cn_i - GFN2_MP_VCN[iz] - GFN2_MP_SHIFT;
            let t1 = (-GFN2_MP_KEXP * arg).exp();
            let t2 = (GFN2_MP_RMAX - GFN2_MP_RAD[iz]) / (1.0 + t1);
            mrad[iat] = GFN2_MP_RAD[iz] + t2;
        }

        let mut amat_sd = Array3::zeros((3, nat, nat));
        let mut amat_dd = Array4::zeros((3, nat, 3, nat));
        let mut amat_sq = Array3::zeros((6, nat, nat));

        if is_periodic_3d(structure) {
            build_multipole_matrix_3d(
                structure,
                &mrad,
                GFN2_MP_DMP3,
                GFN2_MP_DMP5,
                &mut amat_sd,
                &mut amat_dd,
                &mut amat_sq,
            )?;
        } else {
            build_multipole_matrix_0d(
                structure,
                &mrad,
                GFN2_MP_DMP3,
                GFN2_MP_DMP5,
                &mut amat_sd,
                &mut amat_dd,
                &mut amat_sq,
            );
        }

        if std::env::var("CTB_DEBUG_MPMAT").is_ok() {
            let sd_norm = amat_sd.iter().map(|v| v * v).sum::<f64>().sqrt();
            let dd_norm = amat_dd.iter().map(|v| v * v).sum::<f64>().sqrt();
            let sq_norm = amat_sq.iter().map(|v| v * v).sum::<f64>().sqrt();
            eprintln!(
                "DBG_MPMAT_NORMS {:.12} {:.12} {:.12}",
                sd_norm, dd_norm, sq_norm
            );
            if structure.natoms > 0 {
                eprintln!(
                    "DBG_MPMAT_A11_SD {:.12} {:.12} {:.12}",
                    amat_sd[[0, 0, 0]],
                    amat_sd[[1, 0, 0]],
                    amat_sd[[2, 0, 0]]
                );
                eprintln!(
                    "DBG_MPMAT_A11_SQ {:.12} {:.12} {:.12} {:.12} {:.12} {:.12}",
                    amat_sq[[0, 0, 0]],
                    amat_sq[[1, 0, 0]],
                    amat_sq[[2, 0, 0]],
                    amat_sq[[3, 0, 0]],
                    amat_sq[[4, 0, 0]],
                    amat_sq[[5, 0, 0]]
                );
            }
        }

        Ok(Self {
            dkernel,
            qkernel,
            mrad,
            amat_sd,
            amat_dd,
            amat_sq,
        })
    }

    /// AXC contribution from on-site multipole kernels.
    ///
    /// `dpat`: `[3, nat]`, `qpat`: `[6, nat]` in Fortran quadrupole order.
    pub fn energy_axc(&self, dpat: &Array2<f64>, qpat: &Array2<f64>) -> f64 {
        let nat = self
            .dkernel
            .len()
            .min(self.qkernel.len())
            .min(dpat.ncols())
            .min(qpat.ncols());
        if dpat.nrows() < 3 || qpat.nrows() < 6 {
            return 0.0;
        }

        let mut energy = 0.0;
        for iat in 0..nat {
            let d2 = dpat[[0, iat]] * dpat[[0, iat]]
                + dpat[[1, iat]] * dpat[[1, iat]]
                + dpat[[2, iat]] * dpat[[2, iat]];
            energy += self.dkernel[iat] * d2;

            let mut q2 = 0.0;
            for m in 0..6 {
                q2 += MPSCALE_Q[m] * qpat[[m, iat]] * qpat[[m, iat]];
            }
            energy += self.qkernel[iat] * q2;
        }

        energy
    }

    /// AES contribution from tblite multipole matrices.
    ///
    /// `charges`: `[nat]`, `dpat`: `[3, nat]`, `qpat`: `[6, nat]` in Fortran order.
    pub fn energy_aes(&self, charges: &[f64], dpat: &Array2<f64>, qpat: &Array2<f64>) -> f64 {
        let nat = charges
            .len()
            .min(dpat.ncols())
            .min(qpat.ncols())
            .min(self.amat_sd.shape()[1]);
        if nat == 0 || dpat.nrows() < 3 || qpat.nrows() < 6 {
            return 0.0;
        }

        // gemv(amat_sd, q, vd)
        let mut vd = Array2::zeros((3, nat));
        self.contract_sd_with_charges(charges, nat, &mut vd, 1.0);

        // mur = sum_i gemv(amat_sd(i,:,:), d_i, trans="T")
        let mut mur = vec![0.0; nat];
        for k in 0..3 {
            for iat in 0..nat {
                let mut sum = 0.0;
                for jat in 0..nat {
                    sum += self.amat_sd[[k, jat, iat]] * dpat[[k, jat]];
                }
                mur[iat] += sum;
            }
        }

        let mut e01 = 0.0;
        for iat in 0..nat {
            let mut d_dot_vd = 0.0;
            for k in 0..3 {
                d_dot_vd += dpat[[k, iat]] * vd[[k, iat]];
            }
            e01 += mur[iat] * charges[iat] + d_dot_vd;
        }

        // vd = 0; gemv(amat_dd, dpat, vd, alpha=0.5)
        vd.fill(0.0);
        self.contract_dd_with_dipoles(dpat, nat, &mut vd, 0.5);

        let mut e11 = 0.0;
        for iat in 0..nat {
            for k in 0..3 {
                e11 += dpat[[k, iat]] * vd[[k, iat]];
            }
        }

        // gemv(amat_sq, q, vq)
        let mut vq = Array2::zeros((6, nat));
        self.contract_sq_with_charges(charges, nat, &mut vq, 1.0);

        // t1 = sum_i gemv(amat_sq(i,:,:), qpat_i, trans="T")
        let mut t1 = vec![0.0; nat];
        for m in 0..6 {
            for iat in 0..nat {
                let mut sum = 0.0;
                for jat in 0..nat {
                    sum += self.amat_sq[[m, jat, iat]] * qpat[[m, jat]];
                }
                t1[iat] += sum;
            }
        }

        let mut e02 = 0.0;
        for iat in 0..nat {
            let mut q_dot_vq = 0.0;
            for m in 0..6 {
                q_dot_vq += qpat[[m, iat]] * vq[[m, iat]];
            }
            e02 += t1[iat] * charges[iat] + q_dot_vq;
        }

        0.5 * e01 + e11 + 0.5 * e02
    }

    /// Combined `(E_AES, E_AXC)` terms.
    pub fn energy_terms(
        &self,
        charges: &[f64],
        dpat: &Array2<f64>,
        qpat: &Array2<f64>,
    ) -> (f64, f64) {
        let e_aes = self.energy_aes(charges, dpat, qpat);
        let e_axc = self.energy_axc(dpat, qpat);
        (e_aes, e_axc)
    }

    /// Total multipole contribution as evaluated in tblite's `get_energy`:
    /// `d·(A_sd q + 0.5 A_dd d) + q·(A_sq q) + E_kernel`.
    pub fn energy_total_fortran(
        &self,
        charges: &[f64],
        dpat: &Array2<f64>,
        qpat: &Array2<f64>,
    ) -> f64 {
        let nat = charges
            .len()
            .min(dpat.ncols())
            .min(qpat.ncols())
            .min(self.amat_sd.shape()[1]);
        if nat == 0 || dpat.nrows() < 3 || qpat.nrows() < 6 {
            return 0.0;
        }

        let mut vd = Array2::zeros((3, nat));
        self.contract_sd_with_charges(charges, nat, &mut vd, 1.0);
        self.contract_dd_with_dipoles(dpat, nat, &mut vd, 0.5);

        let mut vq = Array2::zeros((6, nat));
        self.contract_sq_with_charges(charges, nat, &mut vq, 1.0);

        let mut energy = 0.0;
        for iat in 0..nat {
            for k in 0..3 {
                energy += dpat[[k, iat]] * vd[[k, iat]];
            }
            for m in 0..6 {
                energy += qpat[[m, iat]] * vq[[m, iat]];
            }
        }

        energy + self.energy_axc(dpat, qpat)
    }

    /// Accumulate tblite multipole potential shifts.
    ///
    /// Inputs are in Fortran multipole order:
    /// - `dpat`: `[3, nat]`
    /// - `qpat`: `[6, nat]` as `(xx, xy, yy, xz, yz, zz)`.
    ///
    /// Outputs:
    /// - `vat`: `[nat]`
    /// - `vdp`: `[3, nat]`
    /// - `vqp`: `[6, nat]` in Fortran order.
    pub fn accumulate_potential(
        &self,
        charges: &[f64],
        dpat: &Array2<f64>,
        qpat: &Array2<f64>,
        vat: &mut [f64],
        vdp: &mut Array2<f64>,
        vqp: &mut Array2<f64>,
    ) {
        let nat = charges
            .len()
            .min(vat.len())
            .min(dpat.ncols())
            .min(qpat.ncols())
            .min(vdp.ncols())
            .min(vqp.ncols())
            .min(self.amat_sd.shape()[1]);
        if nat == 0 || dpat.nrows() < 3 || qpat.nrows() < 6 || vdp.nrows() < 3 || vqp.nrows() < 6 {
            return;
        }

        // gemv(amat_sd, q, vdp)
        self.contract_sd_with_charges(charges, nat, vdp, 1.0);

        // gemv(amat_sd, dpat, vat, trans="T")
        self.contract_sd_trans_with_dipoles(dpat, nat, vat, 1.0);

        // gemv(amat_dd, dpat, vdp)
        self.contract_dd_with_dipoles(dpat, nat, vdp, 1.0);

        // gemv(amat_sq, q, vqp)
        self.contract_sq_with_charges(charges, nat, vqp, 1.0);

        // gemv(amat_sq, qpat, vat, trans="T")
        self.contract_sq_trans_with_quadrupoles(qpat, nat, vat, 1.0);

        // Kernel potential terms.
        for iat in 0..nat {
            let kd = 2.0 * self.dkernel[iat];
            vdp[[0, iat]] += kd * dpat[[0, iat]];
            vdp[[1, iat]] += kd * dpat[[1, iat]];
            vdp[[2, iat]] += kd * dpat[[2, iat]];

            let kq = 2.0 * self.qkernel[iat];
            for m in 0..6 {
                vqp[[m, iat]] += kq * MPSCALE_Q[m] * qpat[[m, iat]];
            }
        }
    }

    /// tblite `wrap_dgemv312` flattens `(k, jat, iat)` to `(k*jat, iat)` in the
    /// non-transposed case, so the output atom lives on `jat` and the input
    /// charge lives on `iat`.
    fn contract_sd_with_charges(
        &self,
        charges: &[f64],
        nat: usize,
        out_vdp: &mut Array2<f64>,
        alpha: f64,
    ) {
        for jat in 0..nat {
            for k in 0..3 {
                let mut sum = 0.0;
                for iat in 0..nat {
                    sum += self.amat_sd[[k, jat, iat]] * charges[iat];
                }
                out_vdp[[k, jat]] += alpha * sum;
            }
        }
    }

    /// tblite `wrap_dgemv321(..., trans="T")` keeps the same `(k, jat, iat)`
    /// storage, but the transposed multiply returns an output over `iat`.
    fn contract_sd_trans_with_dipoles(
        &self,
        dpat: &Array2<f64>,
        nat: usize,
        out_vat: &mut [f64],
        alpha: f64,
    ) {
        for iat in 0..nat {
            let mut sum = 0.0;
            for jat in 0..nat {
                for k in 0..3 {
                    sum += self.amat_sd[[k, jat, iat]] * dpat[[k, jat]];
                }
            }
            out_vat[iat] += alpha * sum;
        }
    }

    /// tblite `wrap_dgemv422` flattens `(k, jat, l, iat)` to
    /// `(k*jat, l*iat)` in the non-transposed case.
    fn contract_dd_with_dipoles(
        &self,
        dpat: &Array2<f64>,
        nat: usize,
        out_vdp: &mut Array2<f64>,
        alpha: f64,
    ) {
        for jat in 0..nat {
            for k in 0..3 {
                let mut sum = 0.0;
                for iat in 0..nat {
                    for l in 0..3 {
                        sum += self.amat_dd[[k, jat, l, iat]] * dpat[[l, iat]];
                    }
                }
                out_vdp[[k, jat]] += alpha * sum;
            }
        }
    }

    /// tblite `wrap_dgemv312` flattens `(m, jat, iat)` to `(m*jat, iat)` in the
    /// non-transposed case, so the output atom lives on `jat` and the input
    /// charge lives on `iat`.
    fn contract_sq_with_charges(
        &self,
        charges: &[f64],
        nat: usize,
        out_vqp: &mut Array2<f64>,
        alpha: f64,
    ) {
        for jat in 0..nat {
            for m in 0..6 {
                let mut sum = 0.0;
                for iat in 0..nat {
                    sum += self.amat_sq[[m, jat, iat]] * charges[iat];
                }
                out_vqp[[m, jat]] += alpha * sum;
            }
        }
    }

    /// tblite `wrap_dgemv321(..., trans="T")` keeps the same `(m, jat, iat)`
    /// storage, but the transposed multiply returns an output over `iat`.
    fn contract_sq_trans_with_quadrupoles(
        &self,
        qpat: &Array2<f64>,
        nat: usize,
        out_vat: &mut [f64],
        alpha: f64,
    ) {
        for iat in 0..nat {
            let mut sum = 0.0;
            for jat in 0..nat {
                for m in 0..6 {
                    sum += self.amat_sq[[m, jat, iat]] * qpat[[m, jat]];
                }
            }
            out_vat[iat] += alpha * sum;
        }
    }
}

fn is_periodic_3d(structure: &Structure) -> bool {
    structure.periodic != PeriodicBoundary::None && structure.lattice.is_some()
}

fn build_multipole_matrix_0d(
    structure: &Structure,
    rad: &[f64],
    kdmp3: f64,
    kdmp5: f64,
    amat_sd: &mut Array3<f64>,
    amat_dd: &mut Array4<f64>,
    amat_sq: &mut Array3<f64>,
) {
    let nat = structure.natoms.min(rad.len());

    for iat in 0..nat {
        for jat in 0..nat {
            if iat == jat {
                continue;
            }
            let vec = [
                structure.positions[iat].x - structure.positions[jat].x,
                structure.positions[iat].y - structure.positions[jat].y,
                structure.positions[iat].z - structure.positions[jat].z,
            ];
            let r1 = norm3(vec);
            if r1 < EPS {
                continue;
            }

            let g1 = 1.0 / r1;
            let g3 = g1 * g1 * g1;
            let g5 = g3 * g1 * g1;

            let rr = 0.5 * (rad[jat] + rad[iat]) * g1;
            let fdmp3 = 1.0 / (1.0 + 6.0 * rr.powf(kdmp3));
            let fdmp5 = 1.0 / (1.0 + 6.0 * rr.powf(kdmp5));

            for k in 0..3 {
                amat_sd[[k, jat, iat]] += vec[k] * g3 * fdmp3;
            }

            for k in 0..3 {
                for l in 0..3 {
                    let delta = if k == l { 1.0 } else { 0.0 };
                    amat_dd[[k, jat, l, iat]] +=
                        delta * g3 * fdmp5 - vec[k] * vec[l] * 3.0 * g5 * fdmp5;
                }
            }

            let x = vec[0];
            let y = vec[1];
            let z = vec[2];
            amat_sq[[0, jat, iat]] += x * x * g5 * fdmp5;
            amat_sq[[1, jat, iat]] += 2.0 * x * y * g5 * fdmp5;
            amat_sq[[2, jat, iat]] += y * y * g5 * fdmp5;
            amat_sq[[3, jat, iat]] += 2.0 * x * z * g5 * fdmp5;
            amat_sq[[4, jat, iat]] += 2.0 * y * z * g5 * fdmp5;
            amat_sq[[5, jat, iat]] += z * z * g5 * fdmp5;
        }
    }
}

fn build_multipole_matrix_3d(
    structure: &Structure,
    rad: &[f64],
    kdmp3: f64,
    kdmp5: f64,
    amat_sd: &mut Array3<f64>,
    amat_dd: &mut Array4<f64>,
    amat_sq: &mut Array3<f64>,
) -> Result<()> {
    let lattice = structure
        .lattice
        .as_ref()
        .ok_or_else(|| {
            mctc::Error::InvalidInput("missing lattice for periodic multipole".to_string())
        })?
        .vectors;

    let lattice_arr = matrix3_to_array2(&lattice);
    let volume = lattice.determinant().abs();
    if volume <= EPS {
        return Ok(());
    }

    // cache%alpha in tblite is computed with non-multipole Ewald terms.
    let alpha = search_alpha_charge(&lattice_arr, volume).unwrap_or(0.25);
    let dtrans = get_dir_trans(&lattice_arr, alpha)?;
    let rtrans = get_rec_trans(&lattice, alpha, volume)?;
    let wsc = WignerSeitzCell::new(structure)?;

    let nat = structure.natoms.min(rad.len());
    for iat in 0..nat {
        for jat in 0..nat {
            let nimg = wsc.nimg[[iat, jat]];
            if nimg == 0 {
                continue;
            }
            let wsw = 1.0 / nimg as f64;
            for img in 0..nimg {
                let tr = wsc.tridx[[img, iat, jat]];
                let vec = [
                    structure.positions[iat].x - structure.positions[jat].x - wsc.trans[[0, tr]],
                    structure.positions[iat].y - structure.positions[jat].y - wsc.trans[[1, tr]],
                    structure.positions[iat].z - structure.positions[jat].z - wsc.trans[[2, tr]],
                ];

                let rr = 0.5 * (rad[jat] + rad[iat]);
                let (r_sd, r_dd, r_sq) = amat_sdq_rec_3d(vec, volume, alpha, &rtrans);
                let (d_sd, d_dd, d_sq) = amat_sdq_dir_3d(vec, rr, kdmp3, kdmp5, alpha, &dtrans);

                for k in 0..3 {
                    amat_sd[[k, jat, iat]] += wsw * (d_sd[k] + r_sd[k]);
                }
                for k in 0..3 {
                    for l in 0..3 {
                        amat_dd[[k, jat, l, iat]] += wsw * (d_dd[k][l] + r_dd[k][l]);
                    }
                }
                for m in 0..6 {
                    amat_sq[[m, jat, iat]] += wsw * (d_sq[m] + r_sq[m]);
                }
            }
        }
    }

    // dipole-dipole self energy
    let rr_dd = -2.0 / 3.0 * alpha * alpha * alpha / SQRT_PI;
    // charge-quadrupole (traceless) diagonal shift
    let rr_sq = 4.0 / 9.0 * alpha * alpha * alpha / SQRT_PI;
    for iat in 0..nat {
        for k in 0..3 {
            amat_dd[[k, iat, k, iat]] += 2.0 * rr_dd;
        }
        amat_sq[[0, iat, iat]] += rr_sq;
        amat_sq[[2, iat, iat]] += rr_sq;
        amat_sq[[5, iat, iat]] += rr_sq;
    }

    Ok(())
}

fn amat_sdq_rec_3d(
    rij: [f64; 3],
    volume: f64,
    alpha: f64,
    trans: &Array2<f64>,
) -> ([f64; 3], [[f64; 3]; 3], [f64; 6]) {
    let mut amat_sd = [0.0; 3];
    let mut amat_dd = [[0.0; 3]; 3];
    let mut amat_sq = [0.0; 6];

    let fac = 4.0 * PI / volume;
    amat_dd[0][0] = fac / 6.0;
    amat_dd[1][1] = fac / 6.0;
    amat_dd[2][2] = fac / 6.0;
    amat_sq[0] = -fac / 9.0;
    amat_sq[2] = -fac / 9.0;
    amat_sq[5] = -fac / 9.0;

    let alpha2 = alpha * alpha;
    for itr in 0..trans.ncols() {
        let vec = [trans[[0, itr]], trans[[1, itr]], trans[[2, itr]]];
        let g2 = dot3(vec, vec);
        if g2 < EPS {
            continue;
        }
        let gv = dot3(rij, vec);
        let expk = fac * (-0.25 * g2 / alpha2).exp() / g2;
        let sink = gv.sin() * expk;
        let cosk = gv.cos() * expk;

        for k in 0..3 {
            amat_sd[k] += 2.0 * vec[k] * sink;
        }
        for k in 0..3 {
            for l in 0..3 {
                amat_dd[k][l] += vec[k] * vec[l] * cosk;
            }
        }

        let x = vec[0];
        let y = vec[1];
        let z = vec[2];
        amat_sq[0] += x * x * cosk;
        amat_sq[1] += 2.0 * x * y * cosk;
        amat_sq[2] += y * y * cosk;
        amat_sq[3] += 2.0 * x * z * cosk;
        amat_sq[4] += 2.0 * y * z * cosk;
        amat_sq[5] += z * z * cosk;
    }

    (amat_sd, amat_dd, amat_sq)
}

fn amat_sdq_dir_3d(
    rij: [f64; 3],
    rr: f64,
    kdmp3: f64,
    kdmp5: f64,
    alpha: f64,
    trans: &Array2<f64>,
) -> ([f64; 3], [[f64; 3]; 3], [f64; 6]) {
    let mut amat_sd = [0.0; 3];
    let mut amat_dd = [[0.0; 3]; 3];
    let mut amat_sq = [0.0; 6];
    let alpha2 = alpha * alpha;

    for itr in 0..trans.ncols() {
        let vec = [
            rij[0] + trans[[0, itr]],
            rij[1] + trans[[1, itr]],
            rij[2] + trans[[2, itr]],
        ];
        let r1 = norm3(vec);
        if r1 < EPS {
            continue;
        }
        let g1 = 1.0 / r1;
        let g3 = g1 * g1 * g1;
        let g5 = g3 * g1 * g1;

        let fdmp3 = 1.0 / (1.0 + 6.0 * (rr / r1).powf(kdmp3));
        let fdmp5 = 1.0 / (1.0 + 6.0 * (rr / r1).powf(kdmp5));

        let arg = r1 * alpha;
        let arg2 = arg * arg;
        let expt = (-arg2).exp() / SQRT_PI;
        let erft = -libm::erf(arg) * g1;
        let e1 = g1 * g1 * (erft + 2.0 * expt * alpha);
        let e2 = g1 * g1 * (e1 + 4.0 * expt * alpha2 * alpha / 3.0);

        let tmp = fdmp3 * g3 + e1;
        for k in 0..3 {
            amat_sd[k] += vec[k] * tmp;
        }

        let diag_base = fdmp5 * g3 + e1;
        let term = g5 * fdmp5 + e2;
        for k in 0..3 {
            for l in 0..3 {
                let delta = if k == l { 1.0 } else { 0.0 };
                amat_dd[k][l] += delta * diag_base - vec[k] * vec[l] * (3.0 * term);
            }
        }

        let x = vec[0];
        let y = vec[1];
        let z = vec[2];
        let diag = diag_base / 3.0;
        amat_sq[0] += x * x * term - diag;
        amat_sq[1] += 2.0 * x * y * term;
        amat_sq[2] += y * y * term - diag;
        amat_sq[3] += 2.0 * x * z * term;
        amat_sq[4] += 2.0 * y * z * term;
        amat_sq[5] += z * z * term - diag;
    }

    (amat_sd, amat_dd, amat_sq)
}

fn get_dir_trans(lattice: &Array2<f64>, alpha: f64) -> Result<Array2<f64>> {
    let periodic = [true, true, true];
    let cutoff = get_dir_cutoff_charge(alpha, CONV);
    Ok(get_lattice_points_cutoff(
        &periodic,
        lattice.view(),
        cutoff,
    )?)
}

fn get_rec_trans(lattice: &Matrix3<f64>, alpha: f64, volume: f64) -> Result<Array2<f64>> {
    let inv = lattice
        .try_inverse()
        .ok_or_else(|| mctc::Error::InvalidInput("singular lattice".to_string()))?;
    let rec = TWO_PI * inv.transpose();
    let rec_arr = matrix3_to_array2(&rec);
    let periodic = [true, true, true];
    let cutoff = get_rec_cutoff_charge(alpha, volume, CONV);
    let full = get_lattice_points_cutoff(&periodic, rec_arr.view(), cutoff)?;
    if full.ncols() > 1 {
        Ok(full.slice(s![.., 1..]).to_owned())
    } else {
        Ok(Array2::zeros((3, 0)))
    }
}

// For alpha in multipole.f90 cache%update:
// get_alpha(lattice, alpha, multipole=.false.)
fn search_alpha_charge(lattice: &Array2<f64>, volume: f64) -> Option<f64> {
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
    let rec = matrix3_to_array2(&(TWO_PI * inv.transpose()));

    let rlen = min_column_norm(&rec)?;
    let dlen = min_column_norm(lattice)?;

    let alpha0 = EPS;
    let mut alpha = alpha0;
    let mut diff = rec_dir_diff_charge(alpha, rlen, dlen, volume);

    let mut stat = 0;
    while diff < -EPS && alpha <= f64::MAX / 2.0 {
        alpha *= 2.0;
        diff = rec_dir_diff_charge(alpha, rlen, dlen, volume);
    }
    if alpha > f64::MAX / 2.0 {
        stat = 1;
    } else if (alpha - alpha0).abs() < f64::EPSILON {
        stat = 2;
    }

    let mut alpl = 0.5 * alpha;
    let mut alpr = alpha;

    if stat == 0 {
        while diff < EPS && alpha <= f64::MAX / 2.0 {
            alpha *= 2.0;
            diff = rec_dir_diff_charge(alpha, rlen, dlen, volume);
        }
        if alpha > f64::MAX / 2.0 {
            stat = 3;
        } else {
            alpr = alpha;
        }
    }

    if stat == 0 {
        alpha = 0.5 * (alpl + alpr);
        diff = rec_dir_diff_charge(alpha, rlen, dlen, volume);
        let mut ibs = 0;
        while diff.abs() > EPS && ibs <= 30 {
            if diff < 0.0 {
                alpl = alpha;
            } else {
                alpr = alpha;
            }
            alpha = 0.5 * (alpl + alpr);
            diff = rec_dir_diff_charge(alpha, rlen, dlen, volume);
            ibs += 1;
        }
        if ibs > 30 {
            stat = 4;
        }
    }

    if stat == 0 {
        Some(alpha)
    } else {
        Some(0.25)
    }
}

fn get_dir_cutoff_charge(alpha: f64, conv: f64) -> f64 {
    search_cutoff(alpha, 0.0, conv, |dist, alp, _| {
        libm::erfc(alp * dist) / dist
    })
}

fn get_rec_cutoff_charge(alpha: f64, volume: f64, conv: f64) -> f64 {
    search_cutoff(alpha, volume, conv, |dist, alp, vol| {
        let g2 = dist * dist;
        4.0 * PI * (-0.25 * g2 / (alp * alp)).exp() / (vol * g2)
    })
}

fn search_cutoff<F>(alpha: f64, volume: f64, conv: f64, value_fn: F) -> f64
where
    F: Fn(f64, f64, f64) -> f64,
{
    let mut x = EPS;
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

fn rec_dir_diff_charge(alpha: f64, rlen: f64, dlen: f64, volume: f64) -> f64 {
    let rec = |dist: f64| {
        let g2 = dist * dist;
        4.0 * PI * (-0.25 * g2 / (alpha * alpha)).exp() / (volume * g2)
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

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;
    use ndarray::{Array2, Array3, Array4};

    fn zero_test_model(nat: usize) -> TbliteMultipole {
        TbliteMultipole {
            dkernel: vec![0.0; nat],
            qkernel: vec![0.0; nat],
            mrad: vec![0.0; nat],
            amat_sd: Array3::zeros((3, nat, nat)),
            amat_dd: Array4::zeros((3, nat, 3, nat)),
            amat_sq: Array3::zeros((6, nat, nat)),
        }
    }

    #[test]
    fn test_sd_and_sq_contractions_follow_tblite_blas_axes() {
        let mut model = zero_test_model(2);
        model.amat_sd[[1, 0, 1]] = 7.0;
        model.amat_sd[[2, 1, 0]] = -3.0;
        model.amat_sq[[4, 0, 1]] = 2.0;
        model.amat_sq[[0, 1, 0]] = -5.0;

        let charges = vec![11.0, 13.0];
        let mut dpat = Array2::zeros((3, 2));
        dpat[[1, 0]] = 5.0;
        dpat[[2, 1]] = -2.0;
        let mut qpat = Array2::zeros((6, 2));
        qpat[[0, 1]] = -19.0;
        qpat[[4, 0]] = 17.0;

        let mut vdp = Array2::zeros((3, 2));
        model.contract_sd_with_charges(&charges, 2, &mut vdp, 1.0);
        assert_eq!(vdp[[1, 0]], 91.0);
        assert_eq!(vdp[[2, 1]], -33.0);
        assert_eq!(vdp[[1, 1]], 0.0);
        assert_eq!(vdp[[2, 0]], 0.0);

        let mut vat = vec![0.0; 2];
        model.contract_sd_trans_with_dipoles(&dpat, 2, &mut vat, 1.0);
        assert_eq!(vat[0], 6.0);
        assert_eq!(vat[1], 35.0);

        let mut vqp = Array2::zeros((6, 2));
        model.contract_sq_with_charges(&charges, 2, &mut vqp, 1.0);
        assert_eq!(vqp[[4, 0]], 26.0);
        assert_eq!(vqp[[0, 1]], -55.0);
        assert_eq!(vqp[[4, 1]], 0.0);
        assert_eq!(vqp[[0, 0]], 0.0);

        vat.fill(0.0);
        model.contract_sq_trans_with_quadrupoles(&qpat, 2, &mut vat, 1.0);
        assert_eq!(vat[0], 95.0);
        assert_eq!(vat[1], 34.0);
    }

    #[test]
    fn test_dd_contraction_follows_tblite_blas_axes() {
        let mut model = zero_test_model(2);
        model.amat_dd[[2, 0, 1, 1]] = 4.0;
        model.amat_dd[[0, 1, 2, 0]] = -6.0;

        let dpat = Array2::from_shape_vec((3, 2), vec![0.0, 0.0, 0.0, 3.0, -2.0, 0.0]).unwrap();
        let mut vdp = Array2::zeros((3, 2));
        model.contract_dd_with_dipoles(&dpat, 2, &mut vdp, 1.0);

        assert_eq!(vdp[[2, 0]], 12.0);
        assert_eq!(vdp[[0, 1]], 12.0);
        assert_eq!(vdp[[2, 1]], 0.0);
        assert_eq!(vdp[[0, 0]], 0.0);
    }

    #[test]
    fn test_single_atom_has_zero_aes_and_kernel_potential_scaling() {
        let structure =
            Structure::new(vec![Element::Oxygen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let model = TbliteMultipole::from_gfn2(&structure, None).unwrap();

        let charges = vec![0.3];
        let dpat = Array2::from_shape_vec((3, 1), vec![0.2, -0.1, 0.05]).unwrap();
        // Fortran order (xx,xy,yy,xz,yz,zz)
        let qpat = Array2::from_shape_vec((6, 1), vec![0.3, -0.2, 0.1, 0.05, -0.07, 0.02]).unwrap();

        let e_aes = model.energy_aes(&charges, &dpat, &qpat);
        assert!(e_aes.abs() < 1.0e-14);

        let mut vat = vec![0.0];
        let mut vdp = Array2::zeros((3, 1));
        let mut vqp = Array2::zeros((6, 1));
        model.accumulate_potential(&charges, &dpat, &qpat, &mut vat, &mut vdp, &mut vqp);

        assert!(vat[0].abs() < 1.0e-14);
        assert!((vdp[[0, 0]] - 2.0 * model.dkernel[0] * dpat[[0, 0]]).abs() < 1.0e-12);
        assert!((vdp[[1, 0]] - 2.0 * model.dkernel[0] * dpat[[1, 0]]).abs() < 1.0e-12);
        assert!((vdp[[2, 0]] - 2.0 * model.dkernel[0] * dpat[[2, 0]]).abs() < 1.0e-12);

        let kq = 2.0 * model.qkernel[0];
        assert!((vqp[[0, 0]] - kq * 1.0 * qpat[[0, 0]]).abs() < 1.0e-12);
        assert!((vqp[[1, 0]] - kq * 2.0 * qpat[[1, 0]]).abs() < 1.0e-12);
        assert!((vqp[[2, 0]] - kq * 1.0 * qpat[[2, 0]]).abs() < 1.0e-12);
        assert!((vqp[[3, 0]] - kq * 2.0 * qpat[[3, 0]]).abs() < 1.0e-12);
        assert!((vqp[[4, 0]] - kq * 2.0 * qpat[[4, 0]]).abs() < 1.0e-12);
        assert!((vqp[[5, 0]] - kq * 1.0 * qpat[[5, 0]]).abs() < 1.0e-12);
    }

    #[test]
    fn test_two_atom_matrix_build_is_finite() {
        let structure = Structure::new(
            vec![Element::Titanium, Element::Oxygen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.2, 0.0, 0.0)],
        )
        .unwrap();
        let model = TbliteMultipole::from_gfn2(&structure, None).unwrap();
        assert!(model.amat_sd.iter().all(|v| v.is_finite()));
        assert!(model.amat_dd.iter().all(|v| v.is_finite()));
        assert!(model.amat_sq.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_energy_terms_match_fortran_total_formula() {
        let structure = Structure::new(
            vec![Element::Titanium, Element::Oxygen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.2, 0.8, -0.4)],
        )
        .unwrap();
        let model = TbliteMultipole::from_gfn2(&structure, None).unwrap();

        let charges = vec![0.35, -0.27];
        let dpat =
            Array2::from_shape_vec((3, 2), vec![0.12, -0.07, -0.03, 0.05, 0.08, -0.11]).unwrap();
        // Fortran order (xx, xy, yy, xz, yz, zz)
        let qpat = Array2::from_shape_vec(
            (6, 2),
            vec![
                0.21, -0.16, 0.04, 0.03, -0.02, 0.11, -0.09, 0.06, -0.05, 0.08, 0.07, -0.13,
            ],
        )
        .unwrap();

        let (e_aes, e_axc) = model.energy_terms(&charges, &dpat, &qpat);
        let e_total = model.energy_total_fortran(&charges, &dpat, &qpat);

        assert!(
            ((e_aes + e_axc) - e_total).abs() < 1.0e-12,
            "energy_terms={} energy_total_fortran={} diff={}",
            e_aes + e_axc,
            e_total,
            (e_aes + e_axc) - e_total
        );
    }
}
