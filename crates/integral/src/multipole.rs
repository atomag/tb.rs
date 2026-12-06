//! Cartesian multipole data for distant Coulomb interactions.
//!
//! The layout uses total degree first. Components inside one degree follow the
//! existing Cartesian shell order. This shared order lets RI-J pass one and
//! pass two use one interaction tensor without index conversion.

use crate::engine::os::{cartesian_moment_into, Prim};
use crate::integrals::to_func_1e;
use crate::shell::Basis;
use crate::spherical::shell_transform_ref;

/// One immutable total-degree Cartesian moment layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CartesianMomentLayout {
    order: usize,
    indices: Vec<[usize; 3]>,
}

/// Dense interaction tensor between two Cartesian moment vectors.
#[derive(Clone, Debug, PartialEq)]
pub struct CartesianCoulombTensor {
    moment_count: usize,
    values: Vec<f64>,
}

impl CartesianMomentLayout {
    /// Build all Cartesian multi-indices through `order`.
    #[must_use]
    pub fn new(order: usize) -> Self {
        let mut indices = Vec::with_capacity((order + 1) * (order + 2) * (order + 3) / 6);
        for degree in 0..=order {
            for x in (0..=degree).rev() {
                let remaining = degree - x;
                for y in (0..=remaining).rev() {
                    indices.push([x, y, remaining - y]);
                }
            }
        }
        Self { order, indices }
    }

    /// Maximum total degree in this layout.
    #[must_use]
    pub fn order(&self) -> usize {
        self.order
    }

    /// Cartesian multi-indices in total-degree component order.
    #[must_use]
    pub fn indices(&self) -> &[[usize; 3]] {
        &self.indices
    }

    /// Number of moments in this layout.
    #[must_use]
    pub fn len(&self) -> usize {
        self.indices.len()
    }

    /// Whether this layout contains no moments.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Build the Coulomb interaction tensor for `center_b - center_a`.
    ///
    /// The tensor contracts raw moments about both centers. The first moment
    /// vector belongs to center A. The second vector belongs to center B.
    #[must_use]
    pub fn coulomb_tensor(&self, center_b_minus_a: [f64; 3]) -> CartesianCoulombTensor {
        let distance_squared = center_b_minus_a
            .iter()
            .map(|value| value * value)
            .sum::<f64>();
        assert!(
            distance_squared.is_finite() && distance_squared > 0.0,
            "multipole centers must have a finite nonzero separation"
        );

        let taylor_layout = CartesianMomentLayout::new(self.order.saturating_mul(2));
        let taylor = inverse_distance_taylor(&taylor_layout, center_b_minus_a);

        let mut values = vec![0.0; self.len().saturating_mul(self.len())];
        for (left_index, &left) in self.indices.iter().enumerate() {
            let left_degree = left.iter().sum::<usize>();
            for (right_index, &right) in self.indices.iter().enumerate() {
                let total = [left[0] + right[0], left[1] + right[1], left[2] + right[2]];
                let taylor_index = moment_index(total);
                let component_choices = choose(total[0], left[0])
                    * choose(total[1], left[1])
                    * choose(total[2], left[2]);
                let left_sign = if left_degree & 1 == 0 { 1.0 } else { -1.0 };
                values[left_index * self.len() + right_index] =
                    left_sign * component_choices * taylor[taylor_index];
            }
        }
        CartesianCoulombTensor {
            moment_count: self.len(),
            values,
        }
    }

    /// Translate raw moments from one origin to another origin.
    ///
    /// `old_origin_minus_new` is the old origin minus the new origin.
    #[must_use]
    pub fn translate(&self, moments: &[f64], old_origin_minus_new: [f64; 3]) -> Vec<f64> {
        assert_eq!(moments.len(), self.len());
        let mut translated = vec![0.0; self.len()];
        for (target_index, &target) in self.indices.iter().enumerate() {
            for source_x in 0..=target[0] {
                for source_y in 0..=target[1] {
                    for source_z in 0..=target[2] {
                        let source = [source_x, source_y, source_z];
                        let source_index = moment_index(source);
                        let coefficient = choose(target[0], source[0])
                            * choose(target[1], source[1])
                            * choose(target[2], source[2])
                            * old_origin_minus_new[0].powi((target[0] - source[0]) as i32)
                            * old_origin_minus_new[1].powi((target[1] - source[1]) as i32)
                            * old_origin_minus_new[2].powi((target[2] - source[2]) as i32);
                        translated[target_index] += coefficient * moments[source_index];
                    }
                }
            }
        }
        translated
    }
}

impl CartesianCoulombTensor {
    /// Contract this tensor with two raw Cartesian moment vectors.
    #[must_use]
    pub fn contract(&self, left: &[f64], right: &[f64]) -> f64 {
        assert_eq!(left.len(), self.moment_count);
        assert_eq!(right.len(), self.moment_count);
        let mut value = 0.0;
        for (left_index, &left_moment) in left.iter().enumerate() {
            let row =
                &self.values[left_index * self.moment_count..(left_index + 1) * self.moment_count];
            for (&coefficient, &right_moment) in row.iter().zip(right) {
                value += left_moment * coefficient * right_moment;
            }
        }
        value
    }

    /// Dense row-major tensor values.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }
}

impl Basis {
    /// Integrate each function in one shell against all layout monomials.
    ///
    /// The result is function-major with one complete moment vector per basis
    /// function. `origin` uses bohr.
    ///
    /// # Panics
    /// Panics when `shell_index` is outside this basis.
    #[must_use]
    pub fn shell_multipole_moments(
        &self,
        layout: &CartesianMomentLayout,
        shell_index: usize,
        origin: [f64; 3],
    ) -> Vec<f64> {
        let shell = &self.shells()[shell_index];
        shell_multipole_moments(shell, layout, origin)
    }

    /// Integrate one shell pair against all layout monomials.
    ///
    /// The result is pair-major. Each `(function_i, function_j)` row stores one
    /// complete moment vector. `origin` uses bohr.
    ///
    /// # Panics
    /// Panics when either shell index is outside this basis.
    #[must_use]
    pub fn shell_pair_multipole_moments(
        &self,
        layout: &CartesianMomentLayout,
        shell_i: usize,
        shell_j: usize,
        origin: [f64; 3],
    ) -> Vec<f64> {
        let first = &self.shells()[shell_i];
        let second = &self.shells()[shell_j];
        shell_pair_multipole_moments(first, second, layout, origin)
    }
}

pub(crate) fn shell_multipole_moments(
    shell: &crate::Shell,
    layout: &CartesianMomentLayout,
    origin: [f64; 3],
) -> Vec<f64> {
    let mut result = vec![0.0; shell.n_func().saturating_mul(layout.len())];
    let dummy = Prim::new(0.0, origin, 0);
    for (moment_index, &powers) in layout.indices().iter().enumerate() {
        let mut cartesian = vec![0.0; shell.n_cart()];
        for primitive in 0..shell.n_prim() {
            cartesian_moment_into(
                shell.prim(primitive),
                dummy,
                origin,
                powers,
                shell.primitive_coeff(primitive),
                &mut cartesian,
            );
        }
        if let Some(transform) = shell_transform_ref(shell) {
            for output in 0..shell.n_func() {
                let mut value = 0.0;
                for input in 0..shell.n_cart() {
                    value += transform[output * shell.n_cart() + input] * cartesian[input];
                }
                result[output * layout.len() + moment_index] = value;
            }
        } else {
            for (output, &value) in cartesian.iter().enumerate() {
                result[output * layout.len() + moment_index] = value;
            }
        }
    }
    result
}

pub(crate) fn shell_pair_multipole_moments(
    first: &crate::Shell,
    second: &crate::Shell,
    layout: &CartesianMomentLayout,
    origin: [f64; 3],
) -> Vec<f64> {
    let pair_count = first.n_func().saturating_mul(second.n_func());
    let mut result = vec![0.0; pair_count.saturating_mul(layout.len())];
    for (moment_index, &powers) in layout.indices().iter().enumerate() {
        let mut cartesian = vec![0.0; first.n_cart().saturating_mul(second.n_cart())];
        for primitive_i in 0..first.n_prim() {
            for primitive_j in 0..second.n_prim() {
                cartesian_moment_into(
                    first.prim(primitive_i),
                    second.prim(primitive_j),
                    origin,
                    powers,
                    first.primitive_coeff(primitive_i) * second.primitive_coeff(primitive_j),
                    &mut cartesian,
                );
            }
        }
        let function_values = to_func_1e(cartesian, first, second);
        for (pair, &value) in function_values.iter().enumerate() {
            result[pair * layout.len() + moment_index] = value;
        }
    }
    result
}

fn choose(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    (0..k).fold(1.0, |value, index| {
        value * (n - index) as f64 / (index + 1) as f64
    })
}

pub(crate) fn moment_index(a: [usize; 3]) -> usize {
    let l = a.iter().sum::<usize>();
    let rest = a[1] + a[2];
    l * (l + 1) * (l + 2) / 6 + rest * (rest + 1) / 2 + a[2]
}

pub(crate) fn inverse_distance_taylor(
    layout: &CartesianMomentLayout,
    displacement: [f64; 3],
) -> Vec<f64> {
    let r2 = displacement.iter().map(|v| v * v).sum::<f64>();
    let mut result = vec![0.; layout.len()];
    result[0] = r2.sqrt().recip();
    // Compare homogeneous degrees in |R+t x|² g' = -(R·x+t x²) g for g=1/|R+t x|.
    for (i, &power) in layout.indices.iter().enumerate().skip(1) {
        let degree = power.iter().sum::<usize>() as f64;
        let mut linear = 0.;
        let mut quadratic = 0.;
        for axis in 0..3 {
            let mut prev = power;
            if prev[axis] == 0 {
                continue;
            }
            prev[axis] -= 1;
            linear += displacement[axis] * result[moment_index(prev)];
            if prev[axis] > 0 {
                prev[axis] -= 1;
                quadratic += result[moment_index(prev)];
            }
        }
        result[i] = -((2. * degree - 1.) * linear + (degree - 1.) * quadratic) / (degree * r2);
    }
    result
}
