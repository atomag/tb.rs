// SPDX-License-Identifier: LGPL-3.0-or-later
//! One compiled packet loop shared by serial and parallel execution.
use super::{atm, geometry, norm2, Accumulator, D3Model, Real, Row, Task};

#[derive(Clone, Copy)]
pub(super) struct Kernel<'a> {
    pub n: usize,
    pub nt: usize,
    pub s9: Real,
    pub alp: Real,
    pub cutoff2: Real,
    pub cartesian_multiplicity: bool,
    pub cached: bool,
    pub rows: &'a [Row],
    pub differences: &'a [usize],
    pub model: &'a D3Model,
    pub c6: &'a [Real],
    pub dc6: &'a [Real],
}
impl Kernel<'_> {
    // This large loop is kept out of scheduler code for instruction-cache locality.
    // Both 1T and multiworker execution call the same numerical machine code.
    #[inline(never)]
    pub(super) fn evaluate<const D: bool>(&self, task: &Task, storage: &mut [Real]) {
        let Self {
            n,
            nt,
            s9,
            alp,
            cutoff2,
            cartesian_multiplicity,
            cached,
            rows,
            differences,
            model,
            c6,
            dc6,
        } = *self;
        let i = task.center;
        let row = &rows[i];
        let out = Accumulator::from_slice::<D>(storage, n);
        for ij in &row.images[task.images.clone()] {
            let j = ij.atom;
            let c6ij = c6[j * n + i];
            let r0ij = (4.0 / 3.0) * model.vdw_radius(j, i);
            for k in 0..=j {
                let c6ik = c6[i * n + k];
                let c6jk = c6[j * n + k];
                let c9 = -s9 * (c6ij * c6ik * c6jk).abs().sqrt();
                let r0 = r0ij
                    * ((4.0 / 3.0) * model.vdw_radius(i, k))
                    * ((4.0 / 3.0) * model.vdw_radius(j, k));
                let multiplicity = atm::triple_scale(i, j, k);
                let gm = if cartesian_multiplicity {
                    multiplicity
                } else {
                    1.0
                };
                let ci = if D {
                    0.5 * (dc6[i * n + j] / c6ij + dc6[i * n + k] / c6ik)
                } else {
                    0.0
                };
                let cj = if D {
                    0.5 * (dc6[j * n + i] / c6ij + dc6[j * n + k] / c6jk)
                } else {
                    0.0
                };
                let ck = if D {
                    0.5 * (dc6[k * n + i] / c6ik + dc6[k * n + j] / c6jk)
                } else {
                    0.0
                };
                for ik in &row.images[row.offsets[k]..row.offsets[k + 1]] {
                    let jk = [
                        ik.vector[0] - ij.vector[0],
                        ik.vector[1] - ij.vector[1],
                        ik.vector[2] - ij.vector[2],
                    ];
                    let r2jk = norm2(jk);
                    if r2jk > cutoff2 || r2jk < Real::EPSILON {
                        continue;
                    }
                    let mut cached_power = 0.0;
                    if cached {
                        let difference = differences[ij.translation * nt + ik.translation];
                        if difference != usize::MAX {
                            cached_power =
                                ij.power * ik.power * rows[j].powers[difference * (j + 1) + k];
                        }
                    }
                    let (ang, damp, r5, power) =
                        geometry(ij.r2, ik.r2, r2jk, r0, alp + 2.0, cached_power);
                    let e = ang * damp * c9 * multiplicity;
                    let ea = -e / 3.0;
                    out.energies[i] += ea;
                    out.energies[j] += ea;
                    out.energies[k] += ea;
                    if D {
                        let ddamp = -2.0 * (alp + 2.0) * power * damp * damp;
                        let dij = atm::angular_derivative(ij.r2, r2jk, ik.r2, r5);
                        let dik = atm::angular_derivative(ik.r2, r2jk, ij.r2, r5);
                        let djk = atm::angular_derivative(r2jk, ik.r2, ij.r2, r5);
                        let fij = c9 * (-dij * damp + ang * ddamp) / ij.r2;
                        let fik = c9 * (-dik * damp + ang * ddamp) / ik.r2;
                        let fjk = c9 * (-djk * damp + ang * ddamp) / r2jk;
                        let gij = ij.vector.map(|v| v * fij);
                        let gik = ik.vector.map(|v| v * fik);
                        let gjk = jk.map(|v| v * fjk);
                        for c in 0..3 {
                            out.gradient[i][c] -= gm * (gij[c] + gik[c]);
                            out.gradient[j][c] += gm * (gij[c] - gjk[c]);
                            out.gradient[k][c] += gm * (gik[c] + gjk[c]);
                        }
                        for r in 0..3 {
                            for c in 0..3 {
                                out.sigma[r][c] += multiplicity
                                    * (gij[r] * ij.vector[c]
                                        + gik[r] * ik.vector[c]
                                        + gjk[r] * jk[c]);
                            }
                        }
                        out.dedcn[i] -= e * ci;
                        out.dedcn[j] -= e * cj;
                        out.dedcn[k] -= e * ck;
                    }
                }
            }
        }
    }
}
