// SPDX-License-Identifier: LGPL-3.0-or-later
//! One compiled packet loop shared by serial and parallel execution.
//!
//! Zero per-task heap allocations: each `(ij image, k)` segment filters in-cutoff
//! `ik` images directly into fixed 8-lane stack buffers (`[Real; 8]`), evaluates
//! unit-`c9` energy/forces inline via the SymPy-verified NEON/SIMD `atm` micro-kernels
//! (`sqrt(r2_jk)` plus one shared division per triangle), and multiplies by `c9`
//! once per `k` segment. Center-atom (`i`) and `j`-atom accumulators live in
//! registers across inner loops.
use super::{
    atm::{self, F64x2, DAMPING_RESCALE, LANE},
    tri, Accumulator, D3Model, PairTable, Real, Row, Task,
};

#[derive(Clone, Copy)]
pub(super) struct Kernel<'a> {
    pub n: usize,
    pub nt: usize,
    pub s9: Real,
    pub exponent: Real,
    pub third: Real,
    pub cutoff2: Real,
    pub cartesian_multiplicity: bool,
    pub cached: bool,
    pub rows: &'a [Row],
    pub differences: &'a [usize],
    pub model: &'a D3Model,
    pub pairs: &'a PairTable,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accum_grad_v2(
    fik: F64x2,
    fjk: F64x2,
    ix: F64x2,
    iy: F64x2,
    iz: F64x2,
    jx: F64x2,
    jy: F64x2,
    jz: F64x2,
    gik: &mut [F64x2; 3],
    gjk: &mut [F64x2; 3],
    s: &mut [F64x2; 6],
) {
    let gax = fik.mul(ix);
    let gay = fik.mul(iy);
    let gaz = fik.mul(iz);
    let gbx = fjk.mul(jx);
    let gby = fjk.mul(jy);
    let gbz = fjk.mul(jz);
    gik[0] = gik[0].add(gax);
    gik[1] = gik[1].add(gay);
    gik[2] = gik[2].add(gaz);
    gjk[0] = gjk[0].add(gbx);
    gjk[1] = gjk[1].add(gby);
    gjk[2] = gjk[2].add(gbz);
    s[0] = gbx.mul_add(jx, gax.mul_add(ix, s[0]));
    s[1] = gby.mul_add(jy, gay.mul_add(iy, s[1]));
    s[2] = gbz.mul_add(jz, gaz.mul_add(iz, s[2]));
    s[3] = gbx.mul_add(jy, gax.mul_add(iy, s[3]));
    s[4] = gbx.mul_add(jz, gax.mul_add(iz, s[4]));
    s[5] = gby.mul_add(jz, gay.mul_add(iz, s[5]));
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn flush_periodic_8<const D: bool>(
    r2_ij: Real,
    ir_ij: Real,
    ir2_ij: Real,
    exponent: Real,
    b_r2_ik: &[Real; LANE],
    b_r2_jk: &[Real; LANE],
    b_ir_ik: &[Real; LANE],
    b_pow: &[Real; LANE],
    b_ik_x: &[Real; LANE],
    b_ik_y: &[Real; LANE],
    b_ik_z: &[Real; LANE],
    b_jk_x: &[Real; LANE],
    b_jk_y: &[Real; LANE],
    b_jk_z: &[Real; LANE],
    energy_u: &mut Real,
    f_ij_u: &mut Real,
    g_ik_u: &mut [Real; 3],
    g_jk_u: &mut [Real; 3],
    s_u: &mut [Real; 6],
) {
    if !D {
        *energy_u += atm::eval_periodic_energy_8(r2_ij, ir_ij, b_r2_ik, b_r2_jk, b_ir_ik, b_pow);
        return;
    }
    let va = F64x2::splat(r2_ij);
    let v2a = F64x2::splat(r2_ij + r2_ij);
    let v83a = F64x2::splat((8.0 / 3.0) * r2_ij);
    let vir_ij = F64x2::splat(ir_ij);
    let vir2_ij = F64x2::splat(ir2_ij);
    let vexp = F64x2::splat(exponent);
    let v1 = F64x2::splat(1.0);
    let v6 = F64x2::splat(6.0);
    let vn15 = F64x2::splat(-1.5);
    let vthresh = F64x2::splat(1.0e150);
    let vrescale = F64x2::splat(DAMPING_RESCALE);
    let v0 = F64x2::splat(0.0);
    let mut ve = v0;
    let mut vfij = v0;
    let mut vgik = [v0; 3];
    let mut vgjk = [v0; 3];
    let mut vs = [v0; 6];
    macro_rules! pair {
        ($lo:literal, $hi:literal) => {{
            let (e, fij, fik, fjk) = atm::eval_periodic_grad_v2(
                va,
                v2a,
                v83a,
                vir_ij,
                vir2_ij,
                vexp,
                v1,
                v6,
                vn15,
                vthresh,
                vrescale,
                F64x2::load(b_r2_ik[$lo..$hi].try_into().unwrap()),
                F64x2::load(b_r2_jk[$lo..$hi].try_into().unwrap()),
                F64x2::load(b_ir_ik[$lo..$hi].try_into().unwrap()),
                F64x2::load(b_pow[$lo..$hi].try_into().unwrap()),
            );
            ve = ve.add(e);
            vfij = vfij.add(fij);
            accum_grad_v2(
                fik,
                fjk,
                F64x2::load(b_ik_x[$lo..$hi].try_into().unwrap()),
                F64x2::load(b_ik_y[$lo..$hi].try_into().unwrap()),
                F64x2::load(b_ik_z[$lo..$hi].try_into().unwrap()),
                F64x2::load(b_jk_x[$lo..$hi].try_into().unwrap()),
                F64x2::load(b_jk_y[$lo..$hi].try_into().unwrap()),
                F64x2::load(b_jk_z[$lo..$hi].try_into().unwrap()),
                &mut vgik,
                &mut vgjk,
                &mut vs,
            );
        }};
    }
    pair!(0, 2);
    pair!(2, 4);
    pair!(4, 6);
    pair!(6, 8);
    *energy_u += ve.hsum();
    *f_ij_u += vfij.hsum();
    for c in 0..3 {
        g_ik_u[c] += vgik[c].hsum();
        g_jk_u[c] += vgjk[c].hsum();
    }
    for c in 0..6 {
        s_u[c] += vs[c].hsum();
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn flush_periodic_tail<const D: bool>(
    cnt: usize,
    r2_ij: Real,
    ir_ij: Real,
    ir2_ij: Real,
    exponent: Real,
    b_r2_ik: &[Real; LANE],
    b_r2_jk: &[Real; LANE],
    b_ir_ik: &[Real; LANE],
    b_pow: &[Real; LANE],
    b_ik_x: &[Real; LANE],
    b_ik_y: &[Real; LANE],
    b_ik_z: &[Real; LANE],
    b_jk_x: &[Real; LANE],
    b_jk_y: &[Real; LANE],
    b_jk_z: &[Real; LANE],
    energy_u: &mut Real,
    f_ij_u: &mut Real,
    g_ik_u: &mut [Real; 3],
    g_jk_u: &mut [Real; 3],
    s_u: &mut [Real; 6],
) {
    let mut off = 0;
    if !D {
        if cnt >= 2 {
            let va = F64x2::splat(r2_ij);
            let v83a = F64x2::splat((8.0 / 3.0) * r2_ij);
            let vir_ij = F64x2::splat(ir_ij);
            let v1 = F64x2::splat(1.0);
            let v6 = F64x2::splat(6.0);
            let vthresh = F64x2::splat(1.0e150);
            let vrescale = F64x2::splat(DAMPING_RESCALE);
            let mut ve = F64x2::splat(0.0);
            while off + 2 <= cnt {
                ve = ve.add(atm::eval_periodic_energy_v2(
                    va,
                    v83a,
                    vir_ij,
                    v1,
                    v6,
                    vthresh,
                    vrescale,
                    F64x2::load(b_r2_ik[off..off + 2].try_into().unwrap()),
                    F64x2::load(b_r2_jk[off..off + 2].try_into().unwrap()),
                    F64x2::load(b_ir_ik[off..off + 2].try_into().unwrap()),
                    F64x2::load(b_pow[off..off + 2].try_into().unwrap()),
                ));
                off += 2;
            }
            *energy_u += ve.hsum();
        }
        if off < cnt {
            *energy_u += atm::eval_periodic_energy_1(
                r2_ij,
                ir_ij,
                b_r2_ik[off],
                b_r2_jk[off],
                b_ir_ik[off],
                b_pow[off],
            );
        }
        return;
    }

    if cnt >= 2 {
        let va = F64x2::splat(r2_ij);
        let v2a = F64x2::splat(r2_ij + r2_ij);
        let v83a = F64x2::splat((8.0 / 3.0) * r2_ij);
        let vir_ij = F64x2::splat(ir_ij);
        let vir2_ij = F64x2::splat(ir2_ij);
        let vexp = F64x2::splat(exponent);
        let v1 = F64x2::splat(1.0);
        let v6 = F64x2::splat(6.0);
        let vn15 = F64x2::splat(-1.5);
        let vthresh = F64x2::splat(1.0e150);
        let vrescale = F64x2::splat(DAMPING_RESCALE);
        let v0 = F64x2::splat(0.0);
        let mut ve = v0;
        let mut vfij = v0;
        let mut vgik = [v0; 3];
        let mut vgjk = [v0; 3];
        let mut vs = [v0; 6];
        while off + 2 <= cnt {
            let (e, fij, fik, fjk) = atm::eval_periodic_grad_v2(
                va,
                v2a,
                v83a,
                vir_ij,
                vir2_ij,
                vexp,
                v1,
                v6,
                vn15,
                vthresh,
                vrescale,
                F64x2::load(b_r2_ik[off..off + 2].try_into().unwrap()),
                F64x2::load(b_r2_jk[off..off + 2].try_into().unwrap()),
                F64x2::load(b_ir_ik[off..off + 2].try_into().unwrap()),
                F64x2::load(b_pow[off..off + 2].try_into().unwrap()),
            );
            ve = ve.add(e);
            vfij = vfij.add(fij);
            accum_grad_v2(
                fik,
                fjk,
                F64x2::load(b_ik_x[off..off + 2].try_into().unwrap()),
                F64x2::load(b_ik_y[off..off + 2].try_into().unwrap()),
                F64x2::load(b_ik_z[off..off + 2].try_into().unwrap()),
                F64x2::load(b_jk_x[off..off + 2].try_into().unwrap()),
                F64x2::load(b_jk_y[off..off + 2].try_into().unwrap()),
                F64x2::load(b_jk_z[off..off + 2].try_into().unwrap()),
                &mut vgik,
                &mut vgjk,
                &mut vs,
            );
            off += 2;
        }
        *energy_u += ve.hsum();
        *f_ij_u += vfij.hsum();
        for c in 0..3 {
            g_ik_u[c] += vgik[c].hsum();
            g_jk_u[c] += vgjk[c].hsum();
        }
        for c in 0..6 {
            s_u[c] += vs[c].hsum();
        }
    }
    if off < cnt {
        let (e, fij, a, b) = atm::eval_periodic_grad_1(
            r2_ij,
            ir_ij,
            ir2_ij,
            exponent,
            b_r2_ik[off],
            b_r2_jk[off],
            b_ir_ik[off],
            b_pow[off],
        );
        *energy_u += e;
        *f_ij_u += fij;
        let (ix, iy, iz) = (b_ik_x[off], b_ik_y[off], b_ik_z[off]);
        let (jx, jy, jz) = (b_jk_x[off], b_jk_y[off], b_jk_z[off]);
        let (gax, gay, gaz) = (a * ix, a * iy, a * iz);
        let (gbx, gby, gbz) = (b * jx, b * jy, b * jz);
        g_ik_u[0] += gax;
        g_ik_u[1] += gay;
        g_ik_u[2] += gaz;
        g_jk_u[0] += gbx;
        g_jk_u[1] += gby;
        g_jk_u[2] += gbz;
        s_u[0] += gax * ix + gbx * jx;
        s_u[1] += gay * iy + gby * jy;
        s_u[2] += gaz * iz + gbz * jz;
        s_u[3] += gax * iy + gbx * jy;
        s_u[4] += gax * iz + gbx * jz;
        s_u[5] += gay * iz + gby * jz;
    }
}

impl Kernel<'_> {
    // Kept out of scheduler code for instruction-cache locality.
    // Both 1T and multiworker execution call the same numerical machine code.
    #[inline(never)]
    pub(super) fn evaluate<const D: bool>(&self, task: &Task, storage: &mut [Real]) {
        if self.cached {
            self.evaluate_impl::<D, true>(task, storage);
        } else {
            self.evaluate_impl::<D, false>(task, storage);
        }
    }

    #[inline(never)]
    fn evaluate_impl<const D: bool, const CACHED: bool>(&self, task: &Task, storage: &mut [Real]) {
        let Self {
            n,
            nt,
            s9,
            exponent,
            third,
            cutoff2,
            cartesian_multiplicity,
            rows,
            differences,
            model,
            pairs,
            ..
        } = *self;
        let i = task.center;
        let row = &rows[i];
        let img = &row.images;
        let out = Accumulator::from_slice::<D>(storage, n);
        let ti = tri(i);

        let mut e_i_sum = 0.0;
        let mut dedcn_i = 0.0;
        let mut grad_i = [0.0; 3];
        let mut sigma_acc = [0.0; 6];

        for g in task.images.clone() {
            let j = img.atom[g] as usize;
            let c9_ij = -s9 * pairs.sc6[ti + j];
            if c9_ij == 0.0 {
                continue;
            }
            let tj = tri(j);
            let vij = img.vector(g);
            let (r2_ij, ir_ij, power_ij) = (img.r2[g], img.ir[g], img.power[g]);
            let ir2_ij = ir_ij * ir_ij;
            let difference_row = if CACHED {
                let t = img.translation[g] as usize;
                &differences[t * nt..(t + 1) * nt]
            } else {
                &[]
            };
            let words = nt.div_ceil(64);

            let mut e_ij_sum = 0.0;
            let mut dedcn_j_k = 0.0;
            let mut grad_j = [0.0; 3];

            // Images are grouped by basis index. Visit only occupied segments.
            let mut next = 0;
            while next < row.offsets[j + 1] {
                let start = next;
                let k = img.atom[start] as usize;
                let end = row.offsets[k + 1];
                next = end;
                let c9 = c9_ij * pairs.sc6[ti + k] * pairs.sc6[tj + k];
                if c9 == 0.0 {
                    continue;
                }

                let len = end - start;
                let dx = &img.dx[start..][..len];
                let dy = &img.dy[start..][..len];
                let dz = &img.dz[start..][..len];
                let r2s = &img.r2[start..][..len];
                let irs = &img.ir[start..][..len];
                let pows = &img.power[start..][..len];
                let trans = &img.translation[start..][..len];

                let mut b_r2_ik = [0.0; LANE];
                let mut b_r2_jk = [0.0; LANE];
                let mut b_ir_ik = [0.0; LANE];
                let mut b_pow = [0.0; LANE];
                let mut b_ik_x = [0.0; LANE];
                let mut b_ik_y = [0.0; LANE];
                let mut b_ik_z = [0.0; LANE];
                let mut b_jk_x = [0.0; LANE];
                let mut b_jk_y = [0.0; LANE];
                let mut b_jk_z = [0.0; LANE];
                let mut cnt = 0usize;
                let mut any_hit = false;

                let mut energy_u = 0.0;
                let (mut f_ij_u, mut g_ik_u, mut g_jk_u, mut s_u) =
                    (0.0, [0.0; 3], [0.0; 3], [0.0; 6]);

                for m in 0..len {
                    let ix = dx[m];
                    let iy = dy[m];
                    let iz = dz[m];
                    let jx = ix - vij[0];
                    let jy = iy - vij[1];
                    let jz = iz - vij[2];
                    let r2_jk = jx * jx + jy * jy + jz * jz;
                    if r2_jk > cutoff2 || r2_jk < Real::EPSILON {
                        continue;
                    }
                    let power_jk = if CACHED {
                        let lookup = difference_row[trans[m] as usize];
                        if lookup != usize::MAX {
                            rows[j].cached_power(k, lookup, words)
                        } else {
                            let r0_jk = (4.0 / 3.0) * model.vdw_radius(j, k);
                            atm::pair_power(r0_jk / r2_jk.sqrt(), third)
                        }
                    } else {
                        let r0_jk = (4.0 / 3.0) * model.vdw_radius(j, k);
                        atm::pair_power(r0_jk / r2_jk.sqrt(), third)
                    };
                    let mut power = power_ij * pows[m] * power_jk;
                    if !(power.is_finite() && power > 0.0) {
                        let r0 = ((4.0 / 3.0) * model.vdw_radius(j, i))
                            * ((4.0 / 3.0) * model.vdw_radius(i, k))
                            * ((4.0 / 3.0) * model.vdw_radius(j, k));
                        power = atm::combined_power(r2_ij, r2s[m], r2_jk, r0, third);
                    }
                    b_r2_ik[cnt] = r2s[m];
                    b_r2_jk[cnt] = r2_jk;
                    b_ir_ik[cnt] = irs[m];
                    b_pow[cnt] = power.min(atm::POWER_LIMIT);
                    if D {
                        b_ik_x[cnt] = ix;
                        b_ik_y[cnt] = iy;
                        b_ik_z[cnt] = iz;
                        b_jk_x[cnt] = jx;
                        b_jk_y[cnt] = jy;
                        b_jk_z[cnt] = jz;
                    }
                    cnt += 1;
                    if cnt == LANE {
                        any_hit = true;
                        flush_periodic_8::<D>(
                            r2_ij,
                            ir_ij,
                            ir2_ij,
                            exponent,
                            &b_r2_ik,
                            &b_r2_jk,
                            &b_ir_ik,
                            &b_pow,
                            &b_ik_x,
                            &b_ik_y,
                            &b_ik_z,
                            &b_jk_x,
                            &b_jk_y,
                            &b_jk_z,
                            &mut energy_u,
                            &mut f_ij_u,
                            &mut g_ik_u,
                            &mut g_jk_u,
                            &mut s_u,
                        );
                        cnt = 0;
                    }
                }
                if cnt > 0 {
                    any_hit = true;
                    flush_periodic_tail::<D>(
                        cnt,
                        r2_ij,
                        ir_ij,
                        ir2_ij,
                        exponent,
                        &b_r2_ik,
                        &b_r2_jk,
                        &b_ir_ik,
                        &b_pow,
                        &b_ik_x,
                        &b_ik_y,
                        &b_ik_z,
                        &b_jk_x,
                        &b_jk_y,
                        &b_jk_z,
                        &mut energy_u,
                        &mut f_ij_u,
                        &mut g_ik_u,
                        &mut g_jk_u,
                        &mut s_u,
                    );
                }
                if !any_hit {
                    continue;
                }

                let multiplicity = atm::triple_scale(i, j, k);
                let e = (0.375 * c9 * multiplicity) * energy_u;
                e_ij_sum += e;
                out.energies[k] -= e / 3.0;
                if D {
                    let gm = if cartesian_multiplicity {
                        multiplicity
                    } else {
                        1.0
                    };
                    let f_scale = -0.75 * c9;
                    let g_scale = f_scale * gm;
                    let s_scale = f_scale * multiplicity;
                    let g_ij_u = [f_ij_u * vij[0], f_ij_u * vij[1], f_ij_u * vij[2]];
                    for c in 0..3 {
                        grad_i[c] -= g_scale * (g_ij_u[c] + g_ik_u[c]);
                        grad_j[c] += g_scale * (g_ij_u[c] - g_jk_u[c]);
                        out.gradient[k][c] += g_scale * (g_ik_u[c] + g_jk_u[c]);
                    }
                    sigma_acc[0] += s_scale * (s_u[0] + g_ij_u[0] * vij[0]);
                    sigma_acc[1] += s_scale * (s_u[1] + g_ij_u[1] * vij[1]);
                    sigma_acc[2] += s_scale * (s_u[2] + g_ij_u[2] * vij[2]);
                    sigma_acc[3] += s_scale * (s_u[3] + g_ij_u[0] * vij[1]);
                    sigma_acc[4] += s_scale * (s_u[4] + g_ij_u[0] * vij[2]);
                    sigma_acc[5] += s_scale * (s_u[5] + g_ij_u[1] * vij[2]);
                    let ([d_ik, d_ki], [d_jk, d_kj]) = (pairs.dlog[ti + k], pairs.dlog[tj + k]);
                    dedcn_i -= 0.5 * e * d_ik;
                    dedcn_j_k -= 0.5 * e * d_jk;
                    out.dedcn[k] -= e * (0.5 * (d_ki + d_kj));
                }
            }

            e_i_sum += e_ij_sum;
            out.energies[j] -= e_ij_sum / 3.0;
            if D {
                let [d_ij, d_ji] = pairs.dlog[ti + j];
                dedcn_i -= 0.5 * e_ij_sum * d_ij;
                out.dedcn[j] += dedcn_j_k - 0.5 * e_ij_sum * d_ji;
                for c in 0..3 {
                    out.gradient[j][c] += grad_j[c];
                }
            }
        }

        out.energies[i] -= e_i_sum / 3.0;
        if D {
            out.dedcn[i] += dedcn_i;
            for c in 0..3 {
                out.gradient[i][c] += grad_i[c];
            }
            out.sigma[0][0] += sigma_acc[0];
            out.sigma[1][1] += sigma_acc[1];
            out.sigma[2][2] += sigma_acc[2];
            out.sigma[0][1] += sigma_acc[3];
            out.sigma[1][0] += sigma_acc[3];
            out.sigma[0][2] += sigma_acc[4];
            out.sigma[2][0] += sigma_acc[4];
            out.sigma[1][2] += sigma_acc[5];
            out.sigma[2][1] += sigma_acc[5];
        }
    }
}
