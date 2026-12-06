use mctc::env::Real;

/// Closed-binary literal passed into `new_onsite_firstorder` as the erf scale.
pub const GXTB_TB1_ERF_SCALE: Real = 1.0;

/// Closed-binary literal passed into `new_onsite_firstorder` as the damping
/// strength for the discontinuity correction.  The generic first-order kernel
/// applies it as `0.5 * k_dis * (erf(q-k_s) + erf(q+k_s))`, so this value is
/// intentionally not doubled to mimic the printed SI Eq. 83b form.
pub const GXTB_TB1_DAMPING_STRENGTH: Real = 0.025;

/// Closed-binary literal passed into `new_onsite_firstorder` as the charge
/// offset `k^(1),s` in SI Eq. 83b.
pub const GXTB_TB1_CHARGE_OFFSET: Real = 0.666666666;

pub fn onsite_shell_energy(potential: Real, atom: Real, shell: Real) -> Real {
    potential * gxtb_tb1_discontinuity_switch(atom) * shell
}

/// Current-release first-order discontinuity switch in SI Eq. 83.
pub fn gxtb_tb1_discontinuity_switch(charge: Real) -> Real {
    gxtb_tb1_discontinuity_switch_with_weight(0.5, charge)
}

pub fn directed_cubic_energy<T: mctc::hyperdual::GeometryScalar>(
    squared: T, other: T, hubbard: Real, tau: T,
) -> T {
    tau * hubbard * squared * other * (1.0 / 3.0)
}

pub fn screened_pair_energy<T: mctc::hyperdual::GeometryScalar>(kernel: T, left: T, right: T) -> T {
    kernel * left * right
}

pub fn quartic_shell_energy<T: mctc::hyperdual::GeometryScalar>(charge: T, coefficient: Real) -> T {
    let squared = charge * charge;
    squared * squared * (coefficient / 24.0)
}

pub fn gxtb_tb1_discontinuity_switch_with_weight(weight: Real, charge: Real) -> Real {
    let minus = (charge - GXTB_TB1_CHARGE_OFFSET) * GXTB_TB1_ERF_SCALE;
    let plus = (charge + GXTB_TB1_CHARGE_OFFSET) * GXTB_TB1_ERF_SCALE;
    1.0 + weight * GXTB_TB1_DAMPING_STRENGTH * (minus.erf() + plus.erf())
}
