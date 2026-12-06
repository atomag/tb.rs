use crate::ffi::*;

#[inline]
fn fabs(x: c_double) -> c_double {
    x.abs()
}

pub struct NiggliParams {
    pub A: c_double,
    pub B: c_double,
    pub C: c_double,
    pub eta: c_double,
    pub xi: c_double,
    pub zeta: c_double,
    pub eps: c_double,
    pub l: c_int,
    pub m: c_int,
    pub n: c_int,
    pub tmat: [c_double; 9],
    pub lattice: [c_double; 9],
}

static NUM_ATTEMPTS: std::sync::OnceLock<c_int> = std::sync::OnceLock::new();

fn get_num_attempts() -> c_int {
    *NUM_ATTEMPTS.get_or_init(|| {
        if let Ok(v) = std::env::var("SPGLIB_NUM_ATTEMPTS") {
            if let Ok(n) = v.parse::<c_int>() {
                if n > 0 && n < c_int::MAX {
                    return n;
                }
            }
        }
        1000 as c_int
    })
}

pub(crate) fn niggli_reduce(
    lattice_: &mut [c_double; 9],
    eps_: c_double,
    aperiodic_axis: c_int,
) -> c_int {
    let mut succeeded: c_int;
    let mut steps: [fn(&mut NiggliParams) -> c_int; 8] =
        [step1, step2, step3, step4, step5, step6, step7, step8];
    if aperiodic_axis != -1 as c_int {
        steps[1] = |_| 0;
    }
    succeeded = 0 as c_int;
    let mut p = initialize(lattice_, eps_);
    '_ret: {
        if (aperiodic_axis == 0 as c_int || aperiodic_axis == 1 as c_int)
            && layer_swap_axis(&mut p, aperiodic_axis) != 0
            || (aperiodic_axis == -1 as c_int || aperiodic_axis == 2 as c_int)
                && set_parameters(&mut p) != 0
        {
            let max_attempts: c_int = get_num_attempts();
            for _i in 0..max_attempts {
                let mut step_break: c_int = 0 as c_int;
                for j in 0..(8 as c_int) {
                    if steps[j as usize](&mut p) != 0 {
                        if reset(&mut p) == 0 {
                            break '_ret;
                        }
                        if j == 1 as c_int
                            || j == 4 as c_int
                            || j == 5 as c_int
                            || j == 6 as c_int
                            || j == 7 as c_int
                        {
                            step_break = 1 as c_int;
                            break;
                        }
                    }
                }
                if step_break == 0 {
                    succeeded = 1 as c_int;
                    break;
                }
            }
        }
    }
    finalize(lattice_, p);
    return succeeded;
}
fn initialize(lattice_: &[c_double; 9], eps_: c_double) -> NiggliParams {
    let tmat = [0.0f64; 9];
    let lattice = *lattice_;
    NiggliParams {
        A: 0.0f64,
        B: 0.0f64,
        C: 0.0f64,
        eta: 0.0f64,
        xi: 0.0f64,
        zeta: 0.0f64,
        eps: eps_,
        l: 0,
        m: 0,
        n: 0,
        tmat,
        lattice,
    }
}
fn layer_swap_axis(p: &mut NiggliParams, aperiodic_axis: c_int) -> c_int {
    if aperiodic_axis == 0 as c_int {
        p.tmat[0] = 0 as c_int as c_double;
        p.tmat[1] = 0 as c_int as c_double;
        p.tmat[2] = -1 as c_int as c_double;
        p.tmat[3] = 0 as c_int as c_double;
        p.tmat[4] = -1 as c_int as c_double;
        p.tmat[5] = 0 as c_int as c_double;
        p.tmat[6] = -1 as c_int as c_double;
        p.tmat[7] = 0 as c_int as c_double;
        p.tmat[8] = 0 as c_int as c_double;
    } else if aperiodic_axis == 1 as c_int {
        p.tmat[0] = -1 as c_int as c_double;
        p.tmat[1] = 0 as c_int as c_double;
        p.tmat[2] = 0 as c_int as c_double;
        p.tmat[3] = 0 as c_int as c_double;
        p.tmat[4] = 0 as c_int as c_double;
        p.tmat[5] = -1 as c_int as c_double;
        p.tmat[6] = 0 as c_int as c_double;
        p.tmat[7] = -1 as c_int as c_double;
        p.tmat[8] = 0 as c_int as c_double;
    }
    return reset(p);
}
fn finalize(lattice_: &mut [c_double; 9], p: NiggliParams) {
    *lattice_ = p.lattice;
}
fn reset(p: &mut NiggliParams) -> c_int {
    let mut lat_tmp = [0.0; 9];
    multiply_matrices_into(&mut lat_tmp, &p.lattice, &p.tmat);
    p.lattice = lat_tmp;
    return set_parameters(p);
}
fn set_parameters(p: &mut NiggliParams) -> c_int {
    let mut G = [0.0; 9];
    metric_into(&mut G, &p.lattice);
    p.A = G[0];
    p.B = G[4];
    p.C = G[8];
    p.xi = G[5] * 2 as c_int as c_double;
    p.eta = G[2] * 2 as c_int as c_double;
    p.zeta = G[1] * 2 as c_int as c_double;
    set_angle_types(p);
    return 1 as c_int;
}
fn set_angle_types(p: &mut NiggliParams) {
    p.l = 0 as c_int;
    p.m = 0 as c_int;
    p.n = 0 as c_int;
    if p.xi < -p.eps {
        p.l = -1 as c_int;
    }
    if p.xi > p.eps {
        p.l = 1 as c_int;
    }
    if p.eta < -p.eps {
        p.m = -1 as c_int;
    }
    if p.eta > p.eps {
        p.m = 1 as c_int;
    }
    if p.zeta < -p.eps {
        p.n = -1 as c_int;
    }
    if p.zeta > p.eps {
        p.n = 1 as c_int;
    }
}
fn step1(p: &mut NiggliParams) -> c_int {
    if p.A > p.B + p.eps || !(fabs(p.A - p.B) > p.eps) && fabs(p.xi) > fabs(p.eta) + p.eps {
        p.tmat[0] = 0 as c_int as c_double;
        p.tmat[1] = -1 as c_int as c_double;
        p.tmat[2] = 0 as c_int as c_double;
        p.tmat[3] = -1 as c_int as c_double;
        p.tmat[4] = 0 as c_int as c_double;
        p.tmat[5] = 0 as c_int as c_double;
        p.tmat[6] = 0 as c_int as c_double;
        p.tmat[7] = 0 as c_int as c_double;
        p.tmat[8] = -1 as c_int as c_double;
        return 1 as c_int;
    } else {
        return 0 as c_int;
    };
}
fn step2(p: &mut NiggliParams) -> c_int {
    if p.B > p.C + p.eps || !(fabs(p.B - p.C) > p.eps) && fabs(p.eta) > fabs(p.zeta) + p.eps {
        p.tmat[0] = -1 as c_int as c_double;
        p.tmat[1] = 0 as c_int as c_double;
        p.tmat[2] = 0 as c_int as c_double;
        p.tmat[3] = 0 as c_int as c_double;
        p.tmat[4] = 0 as c_int as c_double;
        p.tmat[5] = -1 as c_int as c_double;
        p.tmat[6] = 0 as c_int as c_double;
        p.tmat[7] = -1 as c_int as c_double;
        p.tmat[8] = 0 as c_int as c_double;
        return 1 as c_int;
    } else {
        return 0 as c_int;
    };
}
fn step3(p: &mut NiggliParams) -> c_int {
    let i: c_int;
    let j: c_int;
    let k: c_int;
    if p.l * p.m * p.n == 1 as c_int {
        if p.l == -1 as c_int {
            i = -1 as c_int;
        } else {
            i = 1 as c_int;
        }
        if p.m == -1 as c_int {
            j = -1 as c_int;
        } else {
            j = 1 as c_int;
        }
        if p.n == -1 as c_int {
            k = -1 as c_int;
        } else {
            k = 1 as c_int;
        }
        p.tmat[0] = i as c_double;
        p.tmat[1] = 0 as c_int as c_double;
        p.tmat[2] = 0 as c_int as c_double;
        p.tmat[3] = 0 as c_int as c_double;
        p.tmat[4] = j as c_double;
        p.tmat[5] = 0 as c_int as c_double;
        p.tmat[6] = 0 as c_int as c_double;
        p.tmat[7] = 0 as c_int as c_double;
        p.tmat[8] = k as c_double;
        return 1 as c_int;
    } else {
        return 0 as c_int;
    };
}
fn step4(p: &mut NiggliParams) -> c_int {
    let mut i: c_int;
    let mut j: c_int;
    let mut k: c_int;
    let mut r: c_int;
    if p.l == -1 as c_int && p.m == -1 as c_int && p.n == -1 as c_int {
        return 0 as c_int;
    }
    if p.l * p.m * p.n == 0 as c_int || p.l * p.m * p.n == -1 as c_int {
        i = 1 as c_int;
        j = 1 as c_int;
        k = 1 as c_int;
        r = -1 as c_int;
        if p.l == 1 as c_int {
            i = -1 as c_int;
        }
        if p.l == 0 as c_int {
            r = 0 as c_int;
        }
        if p.m == 1 as c_int {
            j = -1 as c_int;
        }
        if p.m == 0 as c_int {
            r = 1 as c_int;
        }
        if p.n == 1 as c_int {
            k = -1 as c_int;
        }
        if p.n == 0 as c_int {
            r = 2 as c_int;
        }
        if i * j * k == -1 as c_int {
            if r == 0 as c_int {
                i = -1 as c_int;
            }
            if r == 1 as c_int {
                j = -1 as c_int;
            }
            if r == 2 as c_int {
                k = -1 as c_int;
            }
        }
        p.tmat[0] = i as c_double;
        p.tmat[1] = 0 as c_int as c_double;
        p.tmat[2] = 0 as c_int as c_double;
        p.tmat[3] = 0 as c_int as c_double;
        p.tmat[4] = j as c_double;
        p.tmat[5] = 0 as c_int as c_double;
        p.tmat[6] = 0 as c_int as c_double;
        p.tmat[7] = 0 as c_int as c_double;
        p.tmat[8] = k as c_double;
        return 1 as c_int;
    } else {
        return 0 as c_int;
    };
}
fn step5(p: &mut NiggliParams) -> c_int {
    if fabs(p.xi) > p.B + p.eps
        || !(fabs(p.B - p.xi) > p.eps) && 2 as c_int as c_double * p.eta < p.zeta - p.eps
        || !(fabs(p.B + p.xi) > p.eps) && p.zeta < -p.eps
    {
        p.tmat[0] = 1 as c_int as c_double;
        p.tmat[1] = 0 as c_int as c_double;
        p.tmat[2] = 0 as c_int as c_double;
        p.tmat[3] = 0 as c_int as c_double;
        p.tmat[4] = 1 as c_int as c_double;
        p.tmat[5] = 0 as c_int as c_double;
        p.tmat[6] = 0 as c_int as c_double;
        p.tmat[7] = 0 as c_int as c_double;
        p.tmat[8] = 1 as c_int as c_double;
        if p.xi > 0 as c_int as c_double {
            p.tmat[5] = -1 as c_int as c_double;
        }
        if p.xi < 0 as c_int as c_double {
            p.tmat[5] = 1 as c_int as c_double;
        }
        return 1 as c_int;
    } else {
        return 0 as c_int;
    };
}
fn step6(p: &mut NiggliParams) -> c_int {
    if fabs(p.eta) > p.A + p.eps
        || !(fabs(p.A - p.eta) > p.eps) && 2 as c_int as c_double * p.xi < p.zeta - p.eps
        || !(fabs(p.A + p.eta) > p.eps) && p.zeta < -p.eps
    {
        p.tmat[0] = 1 as c_int as c_double;
        p.tmat[1] = 0 as c_int as c_double;
        p.tmat[2] = 0 as c_int as c_double;
        p.tmat[3] = 0 as c_int as c_double;
        p.tmat[4] = 1 as c_int as c_double;
        p.tmat[5] = 0 as c_int as c_double;
        p.tmat[6] = 0 as c_int as c_double;
        p.tmat[7] = 0 as c_int as c_double;
        p.tmat[8] = 1 as c_int as c_double;
        if p.eta > 0 as c_int as c_double {
            p.tmat[2] = -1 as c_int as c_double;
        }
        if p.eta < 0 as c_int as c_double {
            p.tmat[2] = 1 as c_int as c_double;
        }
        return 1 as c_int;
    } else {
        return 0 as c_int;
    };
}
fn step7(p: &mut NiggliParams) -> c_int {
    if fabs(p.zeta) > p.A + p.eps
        || !(fabs(p.A - p.zeta) > p.eps) && 2 as c_int as c_double * p.xi < p.eta - p.eps
        || !(fabs(p.A + p.zeta) > p.eps) && p.eta < -p.eps
    {
        p.tmat[0] = 1 as c_int as c_double;
        p.tmat[1] = 0 as c_int as c_double;
        p.tmat[2] = 0 as c_int as c_double;
        p.tmat[3] = 0 as c_int as c_double;
        p.tmat[4] = 1 as c_int as c_double;
        p.tmat[5] = 0 as c_int as c_double;
        p.tmat[6] = 0 as c_int as c_double;
        p.tmat[7] = 0 as c_int as c_double;
        p.tmat[8] = 1 as c_int as c_double;
        if p.zeta > 0 as c_int as c_double {
            p.tmat[1] = -1 as c_int as c_double;
        }
        if p.zeta < 0 as c_int as c_double {
            p.tmat[1] = 1 as c_int as c_double;
        }
        return 1 as c_int;
    } else {
        return 0 as c_int;
    };
}
fn step8(p: &mut NiggliParams) -> c_int {
    if p.xi + p.eta + p.zeta + p.A + p.B < -p.eps
        || !(fabs(p.xi + p.eta + p.zeta + p.A + p.B) > p.eps)
            && 2 as c_int as c_double * (p.A + p.eta) + p.zeta > p.eps
    {
        p.tmat[0] = 1 as c_int as c_double;
        p.tmat[1] = 0 as c_int as c_double;
        p.tmat[2] = 1 as c_int as c_double;
        p.tmat[3] = 0 as c_int as c_double;
        p.tmat[4] = 1 as c_int as c_double;
        p.tmat[5] = 1 as c_int as c_double;
        p.tmat[6] = 0 as c_int as c_double;
        p.tmat[7] = 0 as c_int as c_double;
        p.tmat[8] = 1 as c_int as c_double;
        return 1 as c_int;
    } else {
        return 0 as c_int;
    };
}
fn multiply_matrices_into(out: &mut [c_double; 9], left: &[c_double; 9], right: &[c_double; 9]) {
    let l0 = left[0];
    let l1 = left[1];
    let l2 = left[2];
    let l3 = left[3];
    let l4 = left[4];
    let l5 = left[5];
    let l6 = left[6];
    let l7 = left[7];
    let l8 = left[8];
    let r0 = right[0];
    let r1 = right[1];
    let r2 = right[2];
    let r3 = right[3];
    let r4 = right[4];
    let r5 = right[5];
    let r6 = right[6];
    let r7 = right[7];
    let r8 = right[8];

    out[0] = l0 * r0 + l1 * r3 + l2 * r6;
    out[1] = l0 * r1 + l1 * r4 + l2 * r7;
    out[2] = l0 * r2 + l1 * r5 + l2 * r8;
    out[3] = l3 * r0 + l4 * r3 + l5 * r6;
    out[4] = l3 * r1 + l4 * r4 + l5 * r7;
    out[5] = l3 * r2 + l4 * r5 + l5 * r8;
    out[6] = l6 * r0 + l7 * r3 + l8 * r6;
    out[7] = l6 * r1 + l7 * r4 + l8 * r7;
    out[8] = l6 * r2 + l7 * r5 + l8 * r8;
}
fn metric_into(out: &mut [c_double; 9], matrix: &[c_double; 9]) {
    let m0 = matrix[0];
    let m1 = matrix[1];
    let m2 = matrix[2];
    let m3 = matrix[3];
    let m4 = matrix[4];
    let m5 = matrix[5];
    let m6 = matrix[6];
    let m7 = matrix[7];
    let m8 = matrix[8];

    let g01 = m0 * m1 + m3 * m4 + m6 * m7;
    let g02 = m0 * m2 + m3 * m5 + m6 * m8;
    let g12 = m1 * m2 + m4 * m5 + m7 * m8;

    out[0] = m0 * m0 + m3 * m3 + m6 * m6;
    out[1] = g01;
    out[2] = g02;
    out[3] = g01;
    out[4] = m1 * m1 + m4 * m4 + m7 * m7;
    out[5] = g12;
    out[6] = g02;
    out[7] = g12;
    out[8] = m2 * m2 + m5 * m5 + m8 * m8;
}
