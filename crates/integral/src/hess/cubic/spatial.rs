use super::*;

impl Shell {
    /// Every spatial AO partial through order four at one point. Consecutive planes
    /// use increasing degree, then the standard Cartesian order within each degree.
    pub fn cubic_spatial(&self, relative: [f64; 3], out: &mut [f64]) -> Result<(), IntegralError> {
        self.spatial_partials(relative, 4, out)
    }
    /// Evaluate Cartesian derivatives through the requested order.
    pub fn spatial_partials(
        &self,
        relative: [f64; 3],
        order: usize,
        out: &mut [f64],
    ) -> Result<(), IntegralError> {
        let Some(&planes) = [1, 4, 10, 20, 35].get(order) else {
            return Err(invalid("unsupported spatial derivative order"));
        };
        if out.len() != planes * self.n_func() || relative.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid cubic AO point or output dimensions"));
        }
        out.fill(0.);
        let radius = relative.iter().map(|v| v * v).sum::<f64>();
        let nc = self.n_cart();
        let l = self.l();
        let mut cart = vec![0.; planes * nc];
        for (p, &alpha) in self.exponents().iter().enumerate() {
            let scale = self.primitive_coeff(p) * (-alpha * radius).exp();
            if scale == 0. {
                continue;
            }
            // d(xⁿ exp(−αx²))/dx = [n xⁿ⁻¹−2α xⁿ⁺¹] exp(−αx²).
            let tables = relative.map(|x| {
                let mut t = [[0.; MAX_L + 5]; 5];
                t[0][0] = 1.;
                for n in 1..=l + order {
                    t[0][n] = t[0][n - 1] * x;
                }
                for d in 1..=order {
                    for n in 0..=l + order - d {
                        t[d][n] = -2. * alpha * t[d - 1][n + 1]
                            + if n == 0 {
                                0.
                            } else {
                                n as f64 * t[d - 1][n - 1]
                            };
                    }
                }
                t
            });
            let mut i = 0;
            for degree in 0..=order {
                for &[x, y, z] in cart_components_ref(degree) {
                    for (mu, &[a, b, c]) in cart_components_ref(l).iter().enumerate() {
                        cart[i * nc + mu] +=
                            scale * tables[0][x][a] * tables[1][y][b] * tables[2][z][c];
                    }
                    i += 1;
                }
            }
        }
        if let Some(matrix) = shell_transform_ref(self) {
            for (input, output) in cart
                .chunks_exact(nc)
                .zip(out.chunks_exact_mut(self.n_func()))
            {
                for (s, row) in output.iter_mut().zip(matrix.chunks_exact(nc)) {
                    *s = row.iter().zip(input).map(|(x, y)| x * y).sum();
                }
            }
        } else {
            out.copy_from_slice(&cart);
        }
        Ok(())
    }
}
