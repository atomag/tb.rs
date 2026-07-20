//! Source translation of std2 XsTDA density-density electron-repulsion integrals.

use std::f64::consts::PI;

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::Array2;
use tb::basis::r#type::Cgto;
use tb::error::{Error, Result};
use tb::integral::overlap::MLAO;

use super::basis::StdaBasis;
use super::cartesian::{std2_cartesian_exponents, CartesianAoBasis};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum CoulombOperator {
    Full,
    LongRange {
        omega: Real,
    },
    #[cfg(test)]
    ShortRange {
        omega: Real,
    },
}

fn boys_function(order: usize, argument: Real) -> Real {
    if argument < 0.0 {
        return Real::NAN;
    }
    if argument > 30.0 {
        let mut value = 0.5 * (PI / argument).sqrt() * libm::erf(argument.sqrt());
        if order == 0 {
            return value;
        }
        let exp_negative = (-argument).exp();
        for n in 0..order {
            value = ((2 * n + 1) as Real * value - exp_negative) / (2.0 * argument);
        }
        return value;
    }

    // Positive-term form of the Boys series. Unlike the alternating Taylor
    // series, this remains stable through the moderate arguments encountered
    // by the density-density kernel.
    let mut term = 1.0 / (2 * order + 1) as Real;
    let mut sum = term;
    for k in 0..512 {
        term *= 2.0 * argument / (2 * order + 2 * k + 3) as Real;
        sum += term;
        if term.abs() <= sum.abs() * 2.0e-16 {
            break;
        }
    }
    (-argument).exp() * sum
}

fn same_center_hermite_coefficients(total_angular: usize, exponent_sum: Real) -> Vec<Real> {
    let mut current = vec![1.0];
    for degree in 0..total_angular {
        let mut next = vec![0.0; degree + 2];
        for t in 0..=degree + 1 {
            if t > 0 {
                next[t] += current[t - 1] / (2.0 * exponent_sum);
            }
            if t + 1 < current.len() {
                next[t] += (t + 1) as Real * current[t + 1];
            }
        }
        current = next;
    }
    current
}

struct AuxiliaryHermite {
    tx: usize,
    ty: usize,
    tz: usize,
    nmax: usize,
    displacement: [Real; 3],
    rho: Real,
    argument: Real,
    scale: Real,
    values: Vec<Real>,
    computed: Vec<bool>,
}

impl AuxiliaryHermite {
    fn new(
        tx: usize,
        ty: usize,
        tz: usize,
        displacement: [Real; 3],
        rho: Real,
        scale: Real,
    ) -> Self {
        let nmax = tx + ty + tz;
        let argument = rho
            * (displacement[0] * displacement[0]
                + displacement[1] * displacement[1]
                + displacement[2] * displacement[2]);
        let size = (tx + 1) * (ty + 1) * (tz + 1) * (nmax + 1);
        Self {
            tx,
            ty,
            tz,
            nmax,
            displacement,
            rho,
            argument,
            scale,
            values: vec![0.0; size],
            computed: vec![false; size],
        }
    }

    fn index(&self, tx: usize, ty: usize, tz: usize, n: usize) -> usize {
        (((tx * (self.ty + 1) + ty) * (self.tz + 1) + tz) * (self.nmax + 1)) + n
    }

    fn value(&mut self, tx: usize, ty: usize, tz: usize, n: usize) -> Real {
        if tx > self.tx
            || ty > self.ty
            || tz > self.tz
            || n > self.nmax
            || tx + ty + tz + n > self.nmax
        {
            return 0.0;
        }
        let index = self.index(tx, ty, tz, n);
        if self.computed[index] {
            return self.values[index];
        }

        let result = if tx == 0 && ty == 0 && tz == 0 {
            self.scale * (-2.0 * self.rho).powi(n as i32) * boys_function(n, self.argument)
        } else if tx > 0 {
            let lower = if tx > 1 {
                (tx - 1) as Real * self.value(tx - 2, ty, tz, n + 1)
            } else {
                0.0
            };
            lower + self.displacement[0] * self.value(tx - 1, ty, tz, n + 1)
        } else if ty > 0 {
            let lower = if ty > 1 {
                (ty - 1) as Real * self.value(tx, ty - 2, tz, n + 1)
            } else {
                0.0
            };
            lower + self.displacement[1] * self.value(tx, ty - 1, tz, n + 1)
        } else {
            let lower = if tz > 1 {
                (tz - 1) as Real * self.value(tx, ty, tz - 2, n + 1)
            } else {
                0.0
            };
            lower + self.displacement[2] * self.value(tx, ty, tz - 1, n + 1)
        };

        self.values[index] = result;
        self.computed[index] = true;
        result
    }
}

fn primitive_density_eri_effective_range(
    a: Real,
    b: Real,
    c: Real,
    d: Real,
    left_angular: [usize; 3],
    right_angular: [usize; 3],
    left_center: [Real; 3],
    right_center: [Real; 3],
    range_theta: Real,
) -> Real {
    let p = a + b;
    let q = c + d;
    let rho = p * q / (p + q);
    if range_theta == 0.0 {
        return 0.0;
    }
    let effective_rho = rho * range_theta;
    let range_scale = range_theta.sqrt();
    let displacement = [
        left_center[0] - right_center[0],
        left_center[1] - right_center[1],
        left_center[2] - right_center[2],
    ];
    let left_x = same_center_hermite_coefficients(2 * left_angular[0], p);
    let left_y = same_center_hermite_coefficients(2 * left_angular[1], p);
    let left_z = same_center_hermite_coefficients(2 * left_angular[2], p);
    let right_x = same_center_hermite_coefficients(2 * right_angular[0], q);
    let right_y = same_center_hermite_coefficients(2 * right_angular[1], q);
    let right_z = same_center_hermite_coefficients(2 * right_angular[2], q);
    let tx = left_x.len() + right_x.len() - 2;
    let ty = left_y.len() + right_y.len() - 2;
    let tz = left_z.len() + right_z.len() - 2;
    let mut auxiliary = AuxiliaryHermite::new(tx, ty, tz, displacement, effective_rho, range_scale);
    let mut sum = 0.0;

    for (t, &ex_left) in left_x.iter().enumerate() {
        if ex_left == 0.0 {
            continue;
        }
        for (u, &ey_left) in left_y.iter().enumerate() {
            if ey_left == 0.0 {
                continue;
            }
            for (v, &ez_left) in left_z.iter().enumerate() {
                if ez_left == 0.0 {
                    continue;
                }
                for (tau, &ex_right) in right_x.iter().enumerate() {
                    if ex_right == 0.0 {
                        continue;
                    }
                    for (nu, &ey_right) in right_y.iter().enumerate() {
                        if ey_right == 0.0 {
                            continue;
                        }
                        for (phi, &ez_right) in right_z.iter().enumerate() {
                            if ez_right == 0.0 {
                                continue;
                            }
                            let parity = if (tau + nu + phi) % 2 == 0 { 1.0 } else { -1.0 };
                            sum += ex_left
                                * ey_left
                                * ez_left
                                * ex_right
                                * ey_right
                                * ez_right
                                * parity
                                * auxiliary.value(t + tau, u + nu, v + phi, 0);
                        }
                    }
                }
            }
        }
    }

    2.0 * PI.powf(2.5) / (p * q * (p + q).sqrt()) * sum
}

pub(crate) fn primitive_density_eri(
    a: Real,
    b: Real,
    c: Real,
    d: Real,
    left_angular: [usize; 3],
    right_angular: [usize; 3],
    left_center: [Real; 3],
    right_center: [Real; 3],
    operator: CoulombOperator,
) -> Real {
    match operator {
        CoulombOperator::Full => primitive_density_eri_effective_range(
            a,
            b,
            c,
            d,
            left_angular,
            right_angular,
            left_center,
            right_center,
            1.0,
        ),
        CoulombOperator::LongRange { omega } => {
            if omega == 0.0 {
                return 0.0;
            }
            let p = a + b;
            let q = c + d;
            let rho = p * q / (p + q);
            let theta = omega * omega / (omega * omega + rho);
            primitive_density_eri_effective_range(
                a,
                b,
                c,
                d,
                left_angular,
                right_angular,
                left_center,
                right_center,
                theta,
            )
        }
        #[cfg(test)]
        CoulombOperator::ShortRange { omega } => {
            let full = primitive_density_eri(
                a,
                b,
                c,
                d,
                left_angular,
                right_angular,
                left_center,
                right_center,
                CoulombOperator::Full,
            );
            let long_range = primitive_density_eri(
                a,
                b,
                c,
                d,
                left_angular,
                right_angular,
                left_center,
                right_center,
                CoulombOperator::LongRange { omega },
            );
            full - long_range
        }
    }
}

#[cfg(test)]
pub(crate) fn contracted_density_eri(
    left: &Cgto,
    left_angular: [usize; 3],
    left_center: [Real; 3],
    right: &Cgto,
    right_angular: [usize; 3],
    right_center: [Real; 3],
    operator: CoulombOperator,
) -> Real {
    debug_assert_eq!(left.nprim, left.exponents.len());
    debug_assert_eq!(left.nprim, left.coefficients.len());
    debug_assert_eq!(right.nprim, right.exponents.len());
    debug_assert_eq!(right.nprim, right.coefficients.len());
    let mut value = 0.0;
    for ip in 0..left.nprim {
        for jp in 0..left.nprim {
            let left_coefficient = left.coefficients[ip] * left.coefficients[jp];
            if left_coefficient == 0.0 {
                continue;
            }
            for kp in 0..right.nprim {
                for lp in 0..right.nprim {
                    let coefficient =
                        left_coefficient * right.coefficients[kp] * right.coefficients[lp];
                    if coefficient == 0.0 {
                        continue;
                    }
                    value += coefficient
                        * primitive_density_eri(
                            left.exponents[ip],
                            left.exponents[jp],
                            right.exponents[kp],
                            right.exponents[lp],
                            left_angular,
                            right_angular,
                            left_center,
                            right_center,
                            operator,
                        );
                }
            }
        }
    }
    value
}

/// Evaluate std2's full and long-range density integrals in one contraction.
///
/// The primitive order and the accumulation order within each operator remain
/// identical to two separate source calls. Only the shared contraction walk is
/// fused, so the shell coefficients and primitive indices are visited once.
pub(crate) fn contracted_density_eri_pair(
    left: &Cgto,
    left_angular: [usize; 3],
    left_center: [Real; 3],
    right: &Cgto,
    right_angular: [usize; 3],
    right_center: [Real; 3],
    omega: Real,
) -> (Real, Real) {
    debug_assert_eq!(left.nprim, left.exponents.len());
    debug_assert_eq!(left.nprim, left.coefficients.len());
    debug_assert_eq!(right.nprim, right.exponents.len());
    debug_assert_eq!(right.nprim, right.coefficients.len());
    let mut full = 0.0;
    let mut long_range = 0.0;
    for ip in 0..left.nprim {
        for jp in 0..left.nprim {
            let left_coefficient = left.coefficients[ip] * left.coefficients[jp];
            if left_coefficient == 0.0 {
                continue;
            }
            for kp in 0..right.nprim {
                for lp in 0..right.nprim {
                    let coefficient =
                        left_coefficient * right.coefficients[kp] * right.coefficients[lp];
                    if coefficient == 0.0 {
                        continue;
                    }
                    let arguments = (
                        left.exponents[ip],
                        left.exponents[jp],
                        right.exponents[kp],
                        right.exponents[lp],
                        left_angular,
                        right_angular,
                        left_center,
                        right_center,
                    );
                    full += coefficient
                        * primitive_density_eri(
                            arguments.0,
                            arguments.1,
                            arguments.2,
                            arguments.3,
                            arguments.4,
                            arguments.5,
                            arguments.6,
                            arguments.7,
                            CoulombOperator::Full,
                        );
                    long_range += coefficient
                        * primitive_density_eri(
                            arguments.0,
                            arguments.1,
                            arguments.2,
                            arguments.3,
                            arguments.4,
                            arguments.5,
                            arguments.6,
                            arguments.7,
                            CoulombOperator::LongRange { omega },
                        );
                }
            }
        }
    }
    (full, long_range)
}

/// Build std2's two AO density-density matrices used by `Xstda_mat_RSH2`.
///
/// Source: `ref/stda/xstd.f90` calls `two_elec_int` and
/// `two_elec_int_RSH` at lines 1531-1532 and 1623-1625. Both arrays contain
/// `(mu mu|nu nu)` in the source Cartesian order and are assigned to REAL*4.
/// Each reciprocal AO pair is evaluated once and mirrored; no nonzero
/// integral screening or fitted correction is applied.
pub(crate) fn density_kernels(
    basis: &StdaBasis,
    cart_basis: &CartesianAoBasis,
    structure: &Structure,
    omega: Real,
) -> Result<(Array2<f32>, Array2<f32>)> {
    if !omega.is_finite() || omega <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "XsTDA long-range density kernel requires positive finite omega, got {omega}"
        )));
    }
    if structure.natoms != structure.positions.len()
        || basis
            .shells()
            .iter()
            .any(|shell| shell.atom >= structure.natoms)
        || cart_basis.shell_offsets.len() != basis.shells().len()
    {
        return Err(Error::InvalidInput(
            "XsTDA density-kernel basis and structure dimensions are inconsistent".to_string(),
        ));
    }

    let mut ao_shell_local = Vec::with_capacity(cart_basis.nao);
    for (shell_index, shell) in basis.shells().iter().enumerate() {
        let expected_offset = ao_shell_local.len();
        if cart_basis.shell_offsets[shell_index] != expected_offset || shell.angular > 3 {
            return Err(Error::InvalidInput(
                "XsTDA Cartesian AO shell offsets or angular momenta are invalid".to_string(),
            ));
        }
        ao_shell_local.extend((0..MLAO[shell.angular]).map(|local| (shell_index, local)));
    }
    if ao_shell_local.len() != cart_basis.nao {
        return Err(Error::InvalidInput(format!(
            "XsTDA Cartesian AO map has {} entries, expected {}",
            ao_shell_local.len(),
            cart_basis.nao,
        )));
    }

    density_kernel_matrices(basis, cart_basis, structure, &ao_shell_local, omega)
}

fn density_kernel_matrices(
    basis: &StdaBasis,
    cart_basis: &CartesianAoBasis,
    structure: &Structure,
    ao_shell_local: &[(usize, usize)],
    omega: Real,
) -> Result<(Array2<f32>, Array2<f32>)> {
    #[derive(Clone, Copy)]
    struct KernelEntry {
        left: usize,
        right: usize,
        full: f32,
        long_range: f32,
    }

    let pairs = (0..cart_basis.nao)
        .flat_map(|left| (left..cart_basis.nao).map(move |right| (left, right)))
        .collect::<Vec<_>>();
    // `ref/stda/xstd.f90::Xstda_mat_RSH2` parallelizes both AO-integral
    // builders with OpenMP. Each pair is independent, so scoped workers retain
    // the exact scalar accumulation order of every integral. A modest work
    // floor avoids paying thread startup on tiny direct-kernel tests.
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .expect("XsTDA density-integral parallelism is unavailable");
    let worker_count = available.min(pairs.len().div_ceil(64)).max(1);
    let entries = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        let pairs = &pairs;
        for worker in 0..worker_count {
            handles.push(scope.spawn(move || -> Result<Vec<KernelEntry>> {
                let mut entries = Vec::with_capacity(pairs.len().div_ceil(worker_count));
                for &(left_ao, right_ao) in pairs.iter().skip(worker).step_by(worker_count) {
                    let (left_shell_index, left_local) = ao_shell_local[left_ao];
                    let left_shell = &basis.shells()[left_shell_index];
                    let left_position = &structure.positions[left_shell.atom];
                    let left_center = [left_position[0], left_position[1], left_position[2]];
                    let left_angular =
                        std2_cartesian_exponents(left_shell.angular, left_local);
                    let (right_shell_index, right_local) = ao_shell_local[right_ao];
                    let right_shell = &basis.shells()[right_shell_index];
                    let right_position = &structure.positions[right_shell.atom];
                    let right_center = [right_position[0], right_position[1], right_position[2]];
                    let right_angular =
                        std2_cartesian_exponents(right_shell.angular, right_local);
                    let (full, long_range) = contracted_density_eri_pair(
                        &left_shell.cgto,
                        left_angular,
                        left_center,
                        &right_shell.cgto,
                        right_angular,
                        right_center,
                        omega,
                    );
                    let full = full as f32;
                    let long_range = long_range as f32;
                    if !full.is_finite() || !long_range.is_finite() {
                        return Err(Error::Numerical(format!(
                            "XsTDA density kernels produced a non-finite value at ({left_ao},{right_ao})"
                        )));
                    }
                    entries.push(KernelEntry {
                        left: left_ao,
                        right: right_ao,
                        full,
                        long_range,
                    });
                }
                Ok(entries)
            }));
        }
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .expect("parallel XsTDA density-integral worker panicked")
            })
            .collect::<Result<Vec<_>>>()
    })?;

    let mut full = Array2::zeros((cart_basis.nao, cart_basis.nao));
    let mut long_range = Array2::zeros((cart_basis.nao, cart_basis.nao));
    for worker_entries in entries {
        for entry in worker_entries {
            full[[entry.left, entry.right]] = entry.full;
            full[[entry.right, entry.left]] = entry.full;
            long_range[[entry.left, entry.right]] = entry.long_range;
            long_range[[entry.right, entry.left]] = entry.long_range;
        }
    }
    Ok((full, long_range))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use mctc::io::{Element, Structure};
    use ndarray::Array2;
    use serde_json::Value;
    use tb::basis::r#type::Cgto;

    use super::{
        contracted_density_eri, contracted_density_eri_pair, density_kernels,
        primitive_density_eri, std2_cartesian_exponents, CoulombOperator,
    };
    use crate::basis::StdaBasis;
    use crate::cartesian::cartesian_ao_basis;

    const LEFT: [f64; 3] = [0.0, 0.0, 0.0];
    const RIGHT: [f64; 3] = [0.7, -0.2, 0.3];

    fn boys_zero(t: f64) -> f64 {
        if t.abs() < 1.0e-14 {
            1.0
        } else {
            0.5 * (PI / t).sqrt() * libm::erf(t.sqrt())
        }
    }

    #[test]
    fn primitive_ssss_full_and_erf_match_closed_forms() {
        let a: f64 = 0.8;
        let b: f64 = 0.6;
        let c: f64 = 1.1;
        let d: f64 = 0.9;
        let p = a + b;
        let q = c + d;
        let rho = p * q / (p + q);
        let r2 = LEFT
            .iter()
            .zip(RIGHT)
            .map(|(left, right)| (left - right).powi(2))
            .sum::<f64>();
        let prefactor = 2.0 * PI.powf(2.5) / (p * q * (p + q).sqrt());
        let expected_full = prefactor * boys_zero(rho * r2);
        let omega: f64 = 0.30;
        let theta = omega * omega / (omega * omega + rho);
        let expected_lr = prefactor * theta.sqrt() * boys_zero(theta * rho * r2);

        let full = primitive_density_eri(
            a,
            b,
            c,
            d,
            [0, 0, 0],
            [0, 0, 0],
            LEFT,
            RIGHT,
            CoulombOperator::Full,
        );
        let long_range = primitive_density_eri(
            a,
            b,
            c,
            d,
            [0, 0, 0],
            [0, 0, 0],
            LEFT,
            RIGHT,
            CoulombOperator::LongRange { omega },
        );

        assert!((full - expected_full).abs() < 1.0e-13);
        assert!((long_range - expected_lr).abs() < 1.0e-13);
    }

    #[test]
    fn range_operators_have_source_limits_and_decomposition() {
        let args = (0.8, 0.7, 1.1, 0.9, [1, 0, 0], [0, 1, 0]);
        let full = primitive_density_eri(
            args.0,
            args.1,
            args.2,
            args.3,
            args.4,
            args.5,
            LEFT,
            RIGHT,
            CoulombOperator::Full,
        );
        let lr_zero = primitive_density_eri(
            args.0,
            args.1,
            args.2,
            args.3,
            args.4,
            args.5,
            LEFT,
            RIGHT,
            CoulombOperator::LongRange { omega: 0.0 },
        );
        let lr_large = primitive_density_eri(
            args.0,
            args.1,
            args.2,
            args.3,
            args.4,
            args.5,
            LEFT,
            RIGHT,
            CoulombOperator::LongRange { omega: 1.0e8 },
        );
        let lr = primitive_density_eri(
            args.0,
            args.1,
            args.2,
            args.3,
            args.4,
            args.5,
            LEFT,
            RIGHT,
            CoulombOperator::LongRange { omega: 0.30 },
        );
        let sr = primitive_density_eri(
            args.0,
            args.1,
            args.2,
            args.3,
            args.4,
            args.5,
            LEFT,
            RIGHT,
            CoulombOperator::ShortRange { omega: 0.30 },
        );

        assert_eq!(lr_zero, 0.0);
        assert!((lr_large - full).abs() < 1.0e-12);
        assert!((sr + lr - full).abs() < 1.0e-12);
    }

    #[test]
    fn checked_in_libcint_s_p_d_f_density_values_are_reproduced() {
        let fixture: Value =
            serde_json::from_str(include_str!("../tests/fixtures/gxtb/xstda_libcint.json"))
                .unwrap();
        let left_shells = fixture["left_shells"].as_array().unwrap();
        let right_shells = fixture["right_shells"].as_array().unwrap();

        for record in fixture["records"].as_array().unwrap() {
            let angular = record["l"].as_u64().unwrap() as usize;
            let left = &left_shells[angular];
            let right = &right_shells[angular];
            let left_cgto = Cgto {
                angular,
                nprim: 1,
                exponents: vec![left["exponent"].as_f64().unwrap()],
                coefficients: vec![left["coefficient"].as_f64().unwrap()],
                gamma: 0.0,
            };
            let right_cgto = Cgto {
                angular,
                nprim: 1,
                exponents: vec![right["exponent"].as_f64().unwrap()],
                coefficients: vec![right["coefficient"].as_f64().unwrap()],
                gamma: 0.0,
            };
            let left_component =
                std2_cartesian_exponents(angular, record["left_std2"].as_u64().unwrap() as usize);
            let right_component =
                std2_cartesian_exponents(angular, record["right_std2"].as_u64().unwrap() as usize);

            for (field, operator) in [
                ("full", CoulombOperator::Full),
                ("long_range", CoulombOperator::LongRange { omega: 0.30 }),
                ("short_range", CoulombOperator::ShortRange { omega: 0.30 }),
            ] {
                let actual = contracted_density_eri(
                    &left_cgto,
                    left_component,
                    LEFT,
                    &right_cgto,
                    right_component,
                    RIGHT,
                    operator,
                ) as f32;
                let expected = record[field].as_f64().unwrap() as f32;
                assert!(
                    (actual - expected).abs() <= 2.0e-6,
                    "l={angular} components={left_component:?}/{right_component:?} {field}: actual={actual:.9} expected={expected:.9}"
                );
            }
        }
    }

    #[test]
    fn contracted_density_integrals_are_reciprocal_and_positive_on_diagonal() {
        let left = Cgto {
            angular: 2,
            nprim: 2,
            exponents: vec![0.9, 0.35],
            coefficients: vec![0.8, -0.2],
            gamma: 0.0,
        };
        let right = Cgto {
            angular: 1,
            nprim: 2,
            exponents: vec![1.2, 0.4],
            coefficients: vec![0.7, 0.3],
            gamma: 0.0,
        };
        let lr = CoulombOperator::LongRange { omega: 0.30 };
        let ab = contracted_density_eri(&left, [1, 1, 0], LEFT, &right, [0, 0, 1], RIGHT, lr);
        let ba = contracted_density_eri(&right, [0, 0, 1], RIGHT, &left, [1, 1, 0], LEFT, lr);
        let aa = contracted_density_eri(
            &left,
            [2, 0, 0],
            LEFT,
            &left,
            [2, 0, 0],
            LEFT,
            CoulombOperator::Full,
        );
        assert!((ab - ba).abs() < 1.0e-12);
        assert!(aa > 0.0);
    }

    #[test]
    fn fused_full_and_long_range_contraction_matches_separate_source_operators() {
        let left = Cgto {
            angular: 2,
            nprim: 2,
            exponents: vec![0.8, 0.23],
            coefficients: vec![0.7, -0.12],
            gamma: 0.0,
        };
        let right = Cgto {
            angular: 1,
            nprim: 2,
            exponents: vec![1.1, 0.31],
            coefficients: vec![0.6, 0.19],
            gamma: 0.0,
        };
        let left_angular = [1, 1, 0];
        let right_angular = [0, 0, 1];
        let omega = 0.30;
        let expected_full = contracted_density_eri(
            &left,
            left_angular,
            LEFT,
            &right,
            right_angular,
            RIGHT,
            CoulombOperator::Full,
        );
        let expected_lr = contracted_density_eri(
            &left,
            left_angular,
            LEFT,
            &right,
            right_angular,
            RIGHT,
            CoulombOperator::LongRange { omega },
        );

        let (full, long_range) = contracted_density_eri_pair(
            &left,
            left_angular,
            LEFT,
            &right,
            right_angular,
            RIGHT,
            omega,
        );

        assert_eq!(full.to_bits(), expected_full.to_bits());
        assert_eq!(long_range.to_bits(), expected_lr.to_bits());
    }

    #[test]
    fn production_density_kernels_match_complete_std2_sto3g_water_matrices() {
        const BOHR_PER_ANGSTROM: f64 = 1.889_726_124_620_440_4;

        fn shell(angular: usize, exponents: &[f64], coefficients: &[f64]) -> Cgto {
            Cgto {
                angular,
                nprim: exponents.len(),
                exponents: exponents.to_vec(),
                coefficients: coefficients.to_vec(),
                gamma: 0.0,
            }
        }

        fn fixture_matrix(fixture: &Value, key: &str) -> Array2<f32> {
            let rows = fixture[key].as_array().unwrap();
            Array2::from_shape_fn((rows.len(), rows.len()), |(row, column)| {
                let bits = u32::from_str_radix(rows[row][column].as_str().unwrap(), 16).unwrap();
                f32::from_bits(bits)
            })
        }

        let structure = Structure::new(
            vec![Element::O, Element::H, Element::H],
            vec![
                [0.0, 0.0, 0.119_603 * BOHR_PER_ANGSTROM].into(),
                [
                    0.0,
                    0.761_813 * BOHR_PER_ANGSTROM,
                    -0.478_410 * BOHR_PER_ANGSTROM,
                ]
                .into(),
                [
                    0.0,
                    -0.761_813 * BOHR_PER_ANGSTROM,
                    -0.478_410 * BOHR_PER_ANGSTROM,
                ]
                .into(),
            ],
        )
        .unwrap();
        let oxygen_core_exp = [130.709_321_4, 23.808_866_05, 6.443_608_313];
        let oxygen_core_coeff = [0.154_328_967_3, 0.535_328_142_3, 0.444_634_542_2];
        let oxygen_valence_exp = [5.033_151_319, 1.169_596_125, 0.380_388_960_0];
        let oxygen_valence_s_coeff = [-0.099_967_229_19, 0.399_512_826_1, 0.700_115_468_9];
        let oxygen_valence_p_coeff = [0.155_916_275_0, 0.607_683_718_6, 0.391_957_393_1];
        let hydrogen_exp = [3.425_250_914, 0.623_913_729_8, 0.168_855_404_0];
        let hydrogen_coeff = [0.154_328_967_3, 0.535_328_142_3, 0.444_634_542_2];
        let basis = StdaBasis::from_normalized_test_shells(
            structure.natoms,
            vec![
                (0, shell(0, &oxygen_core_exp, &oxygen_core_coeff)),
                (0, shell(0, &oxygen_valence_exp, &oxygen_valence_s_coeff)),
                (0, shell(1, &oxygen_valence_exp, &oxygen_valence_p_coeff)),
                (1, shell(0, &hydrogen_exp, &hydrogen_coeff)),
                (2, shell(0, &hydrogen_exp, &hydrogen_coeff)),
            ],
        )
        .unwrap();
        let cartesian = cartesian_ao_basis(&basis).unwrap();
        let (full, long_range) = density_kernels(&basis, &cartesian, &structure, 0.30).unwrap();

        let fixture: Value = serde_json::from_str(include_str!(
            "../tests/fixtures/gxtb/xstda_std2_boundary.json"
        ))
        .unwrap();
        let expected_full = fixture_matrix(&fixture, "u_full_f32_bits");
        let expected_long_range = fixture_matrix(&fixture, "u_lr_f32_bits");
        for ((row, column), &expected) in expected_full.indexed_iter() {
            assert!(
                (full[[row, column]] - expected).abs() <= 3.0e-6,
                "full ({row},{column}): {} != {expected}",
                full[[row, column]],
            );
        }
        for ((row, column), &expected) in expected_long_range.indexed_iter() {
            assert!(
                (long_range[[row, column]] - expected).abs() <= 3.0e-6,
                "long-range ({row},{column}): {} != {expected}",
                long_range[[row, column]],
            );
        }
    }
}
