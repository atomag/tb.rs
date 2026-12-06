//! SI Eq. 116 uses quadrupole order (xx, xy, yy, xz, yz, zz).

use std::ops::{Add, Div, Mul, Neg, Sub};

type Real = f64;

pub struct AesMoment<T> {
    pub charge: T,
    pub dipole: [T; 3],
    pub quadrupole: [T; 6],
    pub scale: T,
}

pub fn aes_pair_rank_energy<T>(
    rvec: [T; 3],
    r2: T,
    r: T,
    [f3, f5, f7, f9]: [T; 4],
    [left, right]: [AesMoment<T>; 2],
) -> [T; 5]
where
    T: Copy
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Mul<Real, Output = T>
        + Div<Output = T>
        + Neg<Output = T>,
{
    let AesMoment {
        charge: qi,
        dipole: mui,
        quadrupole: ti,
        scale: si,
    } = left;
    let AesMoment {
        charge: qj,
        dipole: muj,
        quadrupole: tj,
        scale: sj,
    } = right;
    let r3 = r * r2;
    let r5 = r3 * r2;
    let r7 = r5 * r2;
    let r9 = r7 * r2;
    let r_mui = dot3(rvec, mui);
    let r_muj = dot3(rvec, muj);
    let ti_r = quadrupole_vector_contract(ti, rvec);
    let tj_r = quadrupole_vector_contract(tj, rvec);
    let ti_rr = dot3(rvec, ti_r);
    let tj_rr = dot3(rvec, tj_r);
    let ti_muj = dot3(ti_r, muj);
    let tj_mui = dot3(tj_r, mui);
    let ti_tj_rr = dot3(ti_r, tj_r);
    let ti_tj_trace = quadrupole_trace_product(ti, tj);
    let r4 = r2 * r2;

    let charge_dipole = f3 * (si * qj * r_mui - sj * qi * r_muj) / r3;
    let dipole_dipole = f5 * si * sj * (r2 * dot3(mui, muj) - r_mui * 3.0 * r_muj) / r5;
    let charge_quadrupole = f5 * (qj * ti_rr + qi * tj_rr) / r5;
    let dq_i = ti_rr * 5.0 * r_muj - ti_muj * 2.0 * r2;
    let dq_j = r_mui * 5.0 * tj_rr - tj_mui * 2.0 * r2;
    let dipole_quadrupole = -f7 * (sj * dq_i - si * dq_j) / r7;
    let quadrupole_quadrupole =
        f9 * (ti_rr * 35.0 * tj_rr - ti_tj_rr * 20.0 * r2 + ti_tj_trace * 3.0 * r4) / (r9 * 3.0);
    [
        charge_dipole,
        dipole_dipole,
        charge_quadrupole,
        dipole_quadrupole,
        quadrupole_quadrupole,
    ]
}

pub fn quadrupole_vector_contract<T>(q: [T; 6], v: [T; 3]) -> [T; 3]
where
    T: Copy + Add<Output = T> + Mul<Output = T>,
{
    [
        q[0] * v[0] + q[1] * v[1] + q[3] * v[2],
        q[1] * v[0] + q[2] * v[1] + q[4] * v[2],
        q[3] * v[0] + q[4] * v[1] + q[5] * v[2],
    ]
}

pub fn quadrupole_trace_product<T>(lhs: [T; 6], rhs: [T; 6]) -> T
where
    T: Copy + Add<Output = T> + Mul<Output = T> + Mul<Real, Output = T>,
{
    lhs[0] * rhs[0]
        + lhs[2] * rhs[2]
        + lhs[5] * rhs[5]
        + (lhs[1] * rhs[1] + lhs[3] * rhs[3] + lhs[4] * rhs[4]) * 2.0
}

pub fn dot3<T>(lhs: [T; 3], rhs: [T; 3]) -> T
where
    T: Copy + Add<Output = T> + Mul<Output = T>,
{
    lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2]
}

pub fn aes_damping_value(k: Real, ks: Real, distance: Real, reference_distance: Real) -> Real {
    0.5 * k * (1.0 - (-ks * (distance - reference_distance)).erf())
}
