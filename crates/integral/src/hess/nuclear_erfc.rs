//! Exact second derivatives of the screened nuclear attraction operator.
use super::{os, pair_hess_1e, IntegralError, Shell, MAX_HESS_L};

impl Shell {
    /// Bra/ket centre Hessian of an attractive erfc nuclear matrix.
    /// Blocks are [first centre, second centre, first axis, second axis],
    /// with row-major function pairs inside each block. Source-centre motion
    /// follows from d_source = -(d_bra + d_ket).
    pub fn nuclear_erfc_pair_hessian(
        &self,
        other: &Self,
        translation: [f64; 3],
        charges: &[([f64; 3], f64, f64)],
    ) -> Result<Vec<Vec<f64>>, IntegralError> {
        self.nuclear_erfc_pair_hessian_with_exponent_cutoff(
            other,
            translation,
            charges,
            f64::INFINITY,
        )
    }

    /// The same exact center response on a retained primitive Gaussian domain.
    /// Apply the original primitive exponent mask before angular raising.
    pub fn nuclear_erfc_pair_hessian_with_exponent_cutoff(
        &self,
        other: &Self,
        translation: [f64; 3],
        charges: &[([f64; 3], f64, f64)],
        exponent_cutoff: f64,
    ) -> Result<Vec<Vec<f64>>, IntegralError> {
        assert!(exponent_cutoff > 0.0);
        for shell in [self, other] {
            if shell.l() > MAX_HESS_L {
                return Err(IntegralError::AngularMomentumTooHighForHessian {
                    l: shell.l(),
                    max: MAX_HESS_L,
                });
            }
        }
        assert!(translation.iter().all(|x| x.is_finite()));
        assert!(charges.iter().all(|(center, charge, omega)| {
            center.iter().all(|x| x.is_finite())
                && charge.is_finite()
                && omega.is_finite()
                && *omega > 0.0
        }));
        let ket = other.translated(std::array::from_fn(|axis| {
            other.center()[axis] + translation[axis]
        }));
        let blocks = pair_hess_1e(self, &ket, |a, b, scale, out| {
            let distance: f64 = (0..3)
                .map(|axis| {
                    let delta = a.center[axis] - b.center[axis];
                    delta * delta
                })
                .sum();
            let argument = -a.exp * b.exp / (a.exp + b.exp) * distance;
            if (argument as f32) < -(exponent_cutoff as f32) {
                out.fill(0.0);
            } else {
                os::nuclear_erfc_correction_into(a, b, charges, -scale, out);
            }
        });
        Ok(blocks
            .into_iter()
            .map(|block| crate::integrals::to_func_1e(block, self, &ket))
            .collect())
    }
}
