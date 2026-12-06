//! Center derivatives of the three-center overlap, with the original shell norms.
use super::super::gaussian_3c_overlap_1d_table;
use crate::math::am::cart_components;
use crate::shell::Basis;
use crate::spherical::{shell_transform_ref, transform_block};

impl Basis {
    /// Differentiate the three-center overlap with respect to each shell center.
    ///
    /// The result is `[center][axis][i,j,p]`, with `p` fastest in each vector.
    /// Centers are ordered as bra, ket, auxiliary; axes are x, y, z.
    /// Each primitive uses `d/dA x^l exp(-alpha*x²) = 2alpha*x^(l+1)-l*x^(l-1)`.
    /// Raised and lowered powers retain the original primitive normalization.
    /// Contraction and spherical transforms use the original three shells.
    #[must_use]
    pub fn overlap_3c_grad_block(
        &self,
        aux: &Basis,
        ish: usize,
        jsh: usize,
        psh: usize,
    ) -> [[Vec<f64>; 3]; 3] {
        let shells = [&self.shells()[ish], &self.shells()[jsh], &aux.shells()[psh]];
        let components = shells.map(|shell| cart_components(shell.l()));
        let dimensions = shells.map(|shell| shell.n_cart());
        let maximum_powers = shells.map(|shell| shell.l() + 1);
        let length = dimensions.iter().product();
        let mut cartesian: [[Vec<f64>; 3]; 3] =
            std::array::from_fn(|_| std::array::from_fn(|_| vec![0.0; length]));
        let index = |powers: [usize; 3]| {
            (powers[0] * (maximum_powers[1] + 1) + powers[1]) * (maximum_powers[2] + 1) + powers[2]
        };

        for i in 0..shells[0].n_prim() {
            for j in 0..shells[1].n_prim() {
                for p in 0..shells[2].n_prim() {
                    let primitives = [i, j, p];
                    let exponents = std::array::from_fn(|c| shells[c].exponents()[primitives[c]]);
                    let scale = (0..3)
                        .map(|c| shells[c].primitive_coeff(primitives[c]))
                        .product::<f64>();
                    let tables: [Vec<f64>; 3] = std::array::from_fn(|axis| {
                        gaussian_3c_overlap_1d_table(
                            maximum_powers,
                            exponents,
                            shells.map(|shell| shell.center()[axis]),
                        )
                    });
                    for (fi, pi) in components[0].iter().enumerate() {
                        for (fj, pj) in components[1].iter().enumerate() {
                            for (fp, pp) in components[2].iter().enumerate() {
                                let powers = [pi, pj, pp];
                                let values: [f64; 3] = std::array::from_fn(|axis| {
                                    tables[axis][index(powers.map(|power| power[axis]))]
                                });
                                let entry = (fi * dimensions[1] + fj) * dimensions[2] + fp;
                                for center in 0..3 {
                                    for axis in 0..3 {
                                        let mut shifted = powers.map(|power| power[axis]);
                                        let power = shifted[center];
                                        shifted[center] += 1;
                                        let mut derivative =
                                            2.0 * exponents[center] * tables[axis][index(shifted)];
                                        if power > 0 {
                                            shifted[center] -= 2;
                                            derivative -=
                                                power as f64 * tables[axis][index(shifted)];
                                        }
                                        let mut value = scale * derivative;
                                        for other_axis in 0..3 {
                                            if other_axis != axis {
                                                value *= values[other_axis];
                                            }
                                        }
                                        cartesian[center][axis][entry] += value;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let transforms = shells.map(shell_transform_ref);
        cartesian.map(|axes| axes.map(|block| transform_block(block, &dimensions, &transforms)))
    }
}
