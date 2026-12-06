use crate::math::boys::boys_array_erfc;
use super::{
    big_sizes, boys_array, boys_array2, ensure_len, n_addr, norm2, sub, ClassAcc, IpAcc, PrimPair,
    QuartetHeader, ValueAcc, MAX_L, STRIP,
};

/// Contract an ordinary Coulomb shell quartet of VRR shape `(NE, NF)` with
/// `ne` or `nf` in `4..=6` into `c_ef` using the extended monomorphized kernel
/// [`vrr_big`]. The derivative four-lane sibling additionally accepts
/// `NE = 7`, while retaining `NF <= 6`. These d/f-heavy classes are where a
/// cc-pVTZ+ build spends most of its kernel time; the `<= 3`
/// [`contract_class`] does not cover them.
///
/// Identical strip-mining (header→Boys→VRR two-pass) and bit-identical
/// accumulation order to [`contract_class`]; the only structural difference is
/// that the VRR working tables live in the caller's reused arena slab `big`
/// (sized by [`big_sizes`]) rather than stack arrays, since the `(ff|ff)` tables
/// are ~480 KB.
#[allow(clippy::too_many_arguments)]
pub(super) fn contract_class_big<const NE: usize, const NF: usize>(
    bra_pairs: &[PrimPair],
    ket_pairs: &[PrimPair],
    c_ef: &mut [f64],
    big: &mut Vec<f64>,
    erfc_omega: Option<f64>,
) {
    let mut acc = ValueAcc { values: c_ef };
    contract_class_big_with_kernel::<NE, NF, _>(bra_pairs, ket_pairs, &mut acc, big, erfc_omega);
}

pub(super) fn contract_ip_class_big<const NE: usize, const NF: usize>(
    bra_pairs: &[PrimPair],
    ket_pairs: &[PrimPair],
    values: &mut [f64],
    a: &mut [f64],
    b: &mut [f64],
    big: &mut Vec<f64>,
) {
    let mut acc = IpAcc { values, a, b };
    contract_class_big_with::<NE, NF, _>(bra_pairs, ket_pairs, &mut acc, big);
}

macro_rules! define_scalar_big_driver {
    () => {
        pub(super) fn run<const NE: usize, const NF: usize, A: ClassAcc>(
            bra_pairs: &[PrimPair],
            ket_pairs: &[PrimPair],
            acc: &mut A,
            big: &mut Vec<f64>,
            erfc_omega: Option<f64>,
        ) {
            let lt = NE + NF;
            let (_sizes, total) = big_sizes::<NE, NF>();
            ensure_len(big, total);
            let buf = &mut big[..total];
            let mut hdr = [QuartetHeader::default(); STRIP];
            // Boys row length is `lt+1 ≤ 4·MAX_L+1`; the generic bound keeps it uniform.
            let mut fm = [[0.0f64; 4 * MAX_L + 1]; STRIP];
            for bra in bra_pairs {
                let bra_coef = bra.c1 * bra.c2;
                let (p, pc) = (bra.zeta, bra.center);
                let mut start = 0;
                while start < ket_pairs.len() {
                    let strip = &ket_pairs[start..(start + STRIP).min(ket_pairs.len())];
                    // Phase 1 — headers + Boys rows (lanes in pairs through `boys_array2`),
                    // exactly as in `contract_class`.
                    let header = |h: &mut QuartetHeader, ket: &PrimPair| -> f64 {
                        let (q, qc) = (ket.zeta, ket.center);
                        let pq = p + q;
                        let rho = p * q / pq;
                        let pq_vec = sub(pc, qc);
                        h.t = rho * norm2(pq_vec);
                        let w = [
                            (p * pc[0] + q * qc[0]) / pq,
                            (p * pc[1] + q * qc[1]) / pq,
                            (p * pc[2] + q * qc[2]) / pq,
                        ];
                        h.wp = sub(w, pc);
                        h.wq = sub(w, qc);
                        use std::f64::consts::PI;
                        h.pref =
                            2.0 * PI * PI * PI.sqrt() / (p * q * pq.sqrt()) * bra.kappa * ket.kappa;
                        h.inv_2pq = 0.5 / pq;
                        h.q_over_pq = q / pq;
                        h.p_over_pq = p / pq;
                        h.scale = (bra_coef * ket.c1) * ket.c2;
                        rho
                    };
                    let len = strip.len();
                    if let Some(omega) = erfc_omega {
                        for k in 0..len {
                            let rho = header(&mut hdr[k], &strip[k]);
                            boys_array_erfc(lt, hdr[k].t, rho, omega, &mut fm[k][..=lt]);
                        }
                    } else {
                        let mut k = 0;
                        while k + 2 <= len {
                            header(&mut hdr[k], &strip[k]);
                            header(&mut hdr[k + 1], &strip[k + 1]);
                            let (f0, f1) = fm.split_at_mut(k + 1);
                            boys_array2(
                                lt,
                                hdr[k].t,
                                hdr[k + 1].t,
                                &mut f0[k][..=lt],
                                &mut f1[0][..=lt],
                            );
                            k += 2;
                        }
                        if k < len {
                            header(&mut hdr[k], &strip[k]);
                            boys_array(lt, hdr[k].t, &mut fm[k][..=lt]);
                        }
                    }
                    // Phase 2 — VRR body per lane.
                    for (k, ket) in strip.iter().enumerate() {
                        acc.begin_quartet(bra, ket);
                        vrr_big::<NE, NF>(bra, ket, &hdr[k], &fm[k], buf);
                        extract_vrr_big::<NE, NF, _>(bra, ket, hdr[k].scale, buf, acc);
                        acc.finish_quartet(bra, ket);
                    }
                    start += STRIP;
                }
            }
        }
    };
}

mod ne0 {
    use super::{
        big_sizes, boys_array, boys_array2, boys_array_erfc, ensure_len, extract_vrr_big, norm2,
        sub, vrr_big, ClassAcc, PrimPair, QuartetHeader, MAX_L, STRIP,
    };
    define_scalar_big_driver!();
}
mod ne1 {
    use super::{
        big_sizes, boys_array, boys_array2, boys_array_erfc, ensure_len, extract_vrr_big, norm2,
        sub, vrr_big, ClassAcc, PrimPair, QuartetHeader, MAX_L, STRIP,
    };
    define_scalar_big_driver!();
}
mod ne2 {
    use super::{
        big_sizes, boys_array, boys_array2, boys_array_erfc, ensure_len, extract_vrr_big, norm2,
        sub, vrr_big, ClassAcc, PrimPair, QuartetHeader, MAX_L, STRIP,
    };
    define_scalar_big_driver!();
}
mod ne3 {
    use super::{
        big_sizes, boys_array, boys_array2, boys_array_erfc, ensure_len, extract_vrr_big, norm2,
        sub, vrr_big, ClassAcc, PrimPair, QuartetHeader, MAX_L, STRIP,
    };
    define_scalar_big_driver!();
}
mod ne4 {
    use super::{
        big_sizes, boys_array, boys_array2, boys_array_erfc, ensure_len, extract_vrr_big, norm2,
        sub, vrr_big, ClassAcc, PrimPair, QuartetHeader, MAX_L, STRIP,
    };
    define_scalar_big_driver!();
}
mod ne5 {
    use super::{
        big_sizes, boys_array, boys_array2, boys_array_erfc, ensure_len, extract_vrr_big, norm2,
        sub, vrr_big, ClassAcc, PrimPair, QuartetHeader, MAX_L, STRIP,
    };
    define_scalar_big_driver!();
}
mod ne6 {
    use super::{
        big_sizes, boys_array, boys_array2, boys_array_erfc, ensure_len, extract_vrr_big, norm2,
        sub, vrr_big, ClassAcc, PrimPair, QuartetHeader, MAX_L, STRIP,
    };
    define_scalar_big_driver!();
}
mod ne7 {
    use super::{
        big_sizes, boys_array, boys_array2, boys_array_erfc, ensure_len, extract_vrr_big, norm2,
        sub, vrr_big, ClassAcc, PrimPair, QuartetHeader, MAX_L, STRIP,
    };
    define_scalar_big_driver!();
}

#[inline(always)]
pub(super) fn contract_class_big_with<const NE: usize, const NF: usize, A: ClassAcc>(
    bra_pairs: &[PrimPair],
    ket_pairs: &[PrimPair],
    acc: &mut A,
    big: &mut Vec<f64>,
) {
    contract_class_big_with_kernel::<NE, NF, A>(bra_pairs, ket_pairs, acc, big, None);
}

#[inline(always)]
fn contract_class_big_with_kernel<const NE: usize, const NF: usize, A: ClassAcc>(
    bra_pairs: &[PrimPair],
    ket_pairs: &[PrimPair],
    acc: &mut A,
    big: &mut Vec<f64>,
    erfc_omega: Option<f64>,
) {
    if NE == 0 {
        ne0::run::<NE, NF, A>(bra_pairs, ket_pairs, acc, big, erfc_omega);
    } else if NE == 1 {
        ne1::run::<NE, NF, A>(bra_pairs, ket_pairs, acc, big, erfc_omega);
    } else if NE == 2 {
        ne2::run::<NE, NF, A>(bra_pairs, ket_pairs, acc, big, erfc_omega);
    } else if NE == 3 {
        ne3::run::<NE, NF, A>(bra_pairs, ket_pairs, acc, big, erfc_omega);
    } else if NE == 4 {
        ne4::run::<NE, NF, A>(bra_pairs, ket_pairs, acc, big, erfc_omega);
    } else if NE == 5 {
        ne5::run::<NE, NF, A>(bra_pairs, ket_pairs, acc, big, erfc_omega);
    } else if NE == 6 {
        ne6::run::<NE, NF, A>(bra_pairs, ket_pairs, acc, big, erfc_omega);
    } else if NE == 7 {
        ne7::run::<NE, NF, A>(bra_pairs, ket_pairs, acc, big, erfc_omega);
    } else {
        unreachable!();
    }
}

mod recurrence;

use recurrence::vrr_big;

#[inline(always)]
fn extract_big_level<A: ClassAcc>(
    bra: &PrimPair,
    ket: &PrimPair,
    n_e: usize,
    n_f: usize,
    cbase: usize,
    nck: usize,
    stride: usize,
    scale: f64,
    src: &[f64],
    acc: &mut A,
) {
    for ae in 0..n_e {
        for fw in 0..nck {
            acc.add(
                bra,
                ket,
                ae * n_f + cbase + fw,
                scale,
                src[(ae * nck + fw) * stride],
            );
        }
    }
}

fn extract_vrr_big<const NE: usize, const NF: usize, A: ClassAcc>(
    bra: &PrimPair,
    ket: &PrimPair,
    scale: f64,
    buf: &[f64],
    acc: &mut A,
) {
    let lt = NE + NF;
    let n_e = n_addr(NE);
    let n_f = n_addr(NF);
    let (sizes, _) = big_sizes::<NE, NF>();
    let (ea, r) = buf.split_at(sizes[0]);
    let (eb1, r) = r.split_at(sizes[1]);
    let (eb2, r) = r.split_at(sizes[2]);
    let (eb3, r) = r.split_at(sizes[3]);
    let (eb4, r) = r.split_at(sizes[4]);
    let (eb5, r) = r.split_at(sizes[5]);
    let (eb6, _) = r.split_at(sizes[6]);
    extract_big_level(bra, ket, n_e, n_f, 0, 1, lt + 1, scale, ea, acc);
    if NF >= 1 {
        extract_big_level(bra, ket, n_e, n_f, 1, 3, lt, scale, eb1, acc);
    }
    if NF >= 2 {
        extract_big_level(bra, ket, n_e, n_f, 4, 6, lt - 1, scale, eb2, acc);
    }
    if NF >= 3 {
        extract_big_level(bra, ket, n_e, n_f, 10, 10, lt - 2, scale, eb3, acc);
    }
    if NF >= 4 {
        extract_big_level(bra, ket, n_e, n_f, 20, 15, lt - 3, scale, eb4, acc);
    }
    if NF >= 5 {
        extract_big_level(bra, ket, n_e, n_f, 35, 21, lt - 4, scale, eb5, acc);
    }
    if NF >= 6 {
        extract_big_level(bra, ket, n_e, n_f, 56, 28, lt - 5, scale, eb6, acc);
    }
}
