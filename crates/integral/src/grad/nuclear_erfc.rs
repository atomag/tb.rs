//! Shell-pair derivatives of the attractive erfc nuclear operator.
use super::{os, pair_grad_1e, to_func_1e, IntegralError, Shell, MAX_GRAD_L};

impl Shell {
    /// Bra and ket center derivatives of an attractive erfc nuclear matrix.
    ///
    /// Both arrays contain three row-major function-pair blocks. All supplied
    /// charge centers are held fixed. Moving their complete set gives the
    /// negative sum of the two center derivatives by translation invariance.
    pub fn nuclear_erfc_pair_gradient(
        &self,
        other: &Self,
        translation: [f64; 3],
        charges: &[([f64; 3], f64, f64)],
    ) -> Result<([Vec<f64>; 3], [Vec<f64>; 3]), IntegralError> {
        self.nuclear_erfc_pair_gradient_with_exponent_cutoff(
            other,
            translation,
            charges,
            f64::INFINITY,
        )
    }

    /// The same exact center response on a retained primitive Gaussian domain.
    /// Apply the original primitive exponent mask before angular raising.
    pub fn nuclear_erfc_pair_gradient_with_exponent_cutoff(
        &self,
        other: &Self,
        translation: [f64; 3],
        charges: &[([f64; 3], f64, f64)],
        exponent_cutoff: f64,
    ) -> Result<([Vec<f64>; 3], [Vec<f64>; 3]), IntegralError> {
        assert!(exponent_cutoff > 0.0);
        for shell in [self, other] {
            if shell.l() > MAX_GRAD_L {
                return Err(IntegralError::AngularMomentumTooHighForGradient {
                    l: shell.l(),
                    max: MAX_GRAD_L,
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
        let (bra, ket_response) = pair_grad_1e(self, &ket, |a, b, scale, out| {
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
        Ok((
            bra.map(|block| to_func_1e(block, self, &ket)),
            ket_response.map(|block| to_func_1e(block, self, &ket)),
        ))
    }
}
