//! Scalar orbital-angular-momentum matrices for an explicit L.S ECP operator.
use super::*;

/// Imaginary parts of Lx, Ly, Lz in the native real spherical-harmonic order.
pub fn angular_momentum_imaginary(l: usize) -> [Vec<f64>; 3] {
    let components = cart_components(l);
    let matrix = crate::math::solid_harmonics::c2s_matrix(l);
    let polynomials: Vec<Poly> = matrix
        .chunks(components.len())
        .map(|row| {
            let mut p: Poly = row
                .iter()
                .zip(&components)
                .map(|(&c, &powers)| (c, powers))
                .collect();
            let norm = omega2(&p, &p, [0; 3]).sqrt();
            p.iter_mut().for_each(|(c, _)| *c /= norm);
            p
        })
        .collect();
    angular_from_polynomials(&polynomials)
}

fn rsh_angular(l: usize) -> [Vec<f64>; 3] {
    let rsh = Rsh::new(l);
    angular_from_polynomials(&rsh.tables[l])
}

fn angular_from_polynomials(polynomials: &[Poly]) -> [Vec<f64>; 3] {
    let n = polynomials.len();
    std::array::from_fn(|axis| {
        let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
        let mut matrix = vec![0.0; n * n];
        for j in 0..n {
            let mut derivative = Vec::new();
            // L_axis = -i (r_a d_b - r_b d_a).
            for &(coefficient, powers) in &polynomials[j] {
                for (coordinate, direction, sign) in [(a, b, -1.0), (b, a, 1.0)] {
                    if powers[direction] != 0 {
                        let mut p = powers;
                        p[coordinate] += 1;
                        p[direction] -= 1;
                        derivative.push((sign * coefficient * powers[direction] as f64, p));
                    }
                }
            }
            for i in 0..n {
                matrix[i * n + j] = omega2(&polynomials[i], &derivative, [0; 3]);
            }
        }
        matrix
    })
}

impl Basis {
    /// Imaginary parts of <AO|sum_l U_l^SOC L_axis|AO>, with no spin factor.
    /// `semilocal[l]` supplies the SOC radial coefficient for channel l.
    /// Scalar local channels are not included. Multiply by i*sigma_axis/2.
    pub fn ecp_spin_orbit(&self, channels: &[Ecp]) -> Result<[Vec<f64>; 3], IntegralError> {
        let n = self.nao();
        let mut out = std::array::from_fn(|_| vec![0.0; n * n]);
        if channels.is_empty() {
            return Ok(out);
        }
        let lsh = self.shells().iter().map(Shell::l).max().unwrap_or(0);
        let lproj = channels
            .iter()
            .map(|e| e.semilocal.len())
            .max()
            .unwrap_or(0)
            .saturating_sub(1);
        if lsh > MAX_ECP_GRAD_L || lproj > 4 {
            return Err(IntegralError::AngularMomentumTooHighForGradient {
                l: lsh.max(lproj),
                max: 4,
            });
        }
        let rsh = Rsh::new((2 * lsh).max(lsh + lproj));
        let angular: Vec<_> = (0..=lproj).map(rsh_angular).collect();
        let offsets = self.offsets();
        let weights: Vec<Vec<_>> = self
            .shells()
            .iter()
            .map(|s| (0..s.n_prim()).map(|p| s.primitive_coeff(p)).collect())
            .collect();
        for (si, a) in self.shells().iter().enumerate() {
            for (sj, b) in self.shells().iter().enumerate().take(si + 1) {
                let mut blocks: [Vec<_>; 3] =
                    std::array::from_fn(|_| vec![0.0; a.n_cart() * b.n_cart()]);
                for ecp in channels {
                    assert!(
                        ecp.atom < self.atoms().len(),
                        "SOC ECP atom is outside the basis"
                    );
                    let c = self.atoms()[ecp.atom];
                    let sa = EcpSide {
                        l: a.l(),
                        cv: std::array::from_fn(|d| a.center()[d] - c[d]),
                        exps: a.exponents(),
                        wts: &weights[si],
                    };
                    let sb = EcpSide {
                        l: b.l(),
                        cv: std::array::from_fn(|d| b.center()[d] - c[d]),
                        exps: b.exponents(),
                        wts: &weights[sj],
                    };
                    for (l, radial) in ecp.semilocal.iter().enumerate().skip(1) {
                        if radial.is_empty() {
                            continue;
                        }
                        for axis in 0..3 {
                            type2_coupled_into(
                                l,
                                radial,
                                &sa,
                                &sb,
                                &rsh,
                                Some(&angular[l][axis]),
                                &mut blocks[axis],
                            );
                        }
                    }
                }
                for (axis, block) in blocks.into_iter().enumerate() {
                    let block = to_func_1e(block, a, b);
                    for i in 0..a.n_func() {
                        for j in 0..b.n_func() {
                            let value = if si == sj {
                                0.5 * (block[i * b.n_func() + j] - block[j * b.n_func() + i])
                            } else {
                                block[i * b.n_func() + j]
                            };
                            let (row, col) = (offsets[si] + i, offsets[sj] + j);
                            out[axis][row * n + col] = value;
                            out[axis][col * n + row] = -value;
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}
