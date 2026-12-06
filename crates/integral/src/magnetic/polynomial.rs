use crate::engine::os::Prim;
use crate::math::am::{cart_index, n_cart};

pub(super) type Power = [usize; 3];
pub(super) type Expansion = Vec<(Power, f64)>;

// The affine multiplier is evaluated in coordinates relative to the ket center.
#[derive(Clone, Copy)]
pub(super) struct Linear {
    pub slope: [f64; 3],
    pub offset: f64,
}

impl Linear {
    pub(super) fn about(slope: [f64; 3], shift: [f64; 3]) -> Self {
        Self {
            slope,
            offset: slope.iter().zip(shift).map(|(a, b)| a * b).sum(),
        }
    }

    pub(super) fn times(self, terms: &[(Power, f64)]) -> Expansion {
        let mut result = Vec::with_capacity(4 * terms.len());
        for &(power, coefficient) in terms {
            if self.offset != 0.0 {
                result.push((power, self.offset * coefficient));
            }
            for (axis, slope) in self.slope.into_iter().enumerate() {
                if slope != 0.0 {
                    let mut raised = power;
                    raised[axis] += 1;
                    result.push((raised, slope * coefficient));
                }
            }
        }
        result
    }
}

pub(super) fn derivative(terms: &[(Power, f64)], exponent: f64, axis: usize) -> Expansion {
    let mut result = Vec::with_capacity(2 * terms.len());
    for &(power, coefficient) in terms {
        let mut raised = power;
        raised[axis] += 1;
        result.push((raised, -2.0 * exponent * coefficient));
        if power[axis] != 0 {
            let mut lowered = power;
            lowered[axis] -= 1;
            result.push((lowered, power[axis] as f64 * coefficient));
        }
    }
    result
}

pub(super) fn kinetic(power: Power, exponent: f64) -> Expansion {
    (0..3)
        .flat_map(|i| derivative(&derivative(&[(power, -0.5)], exponent, i), exponent, i))
        .collect()
}

pub(super) fn location(power: Power) -> (usize, usize) {
    (power.into_iter().sum(), cart_index(power))
}

pub(super) fn shifted(primitive: Prim, l: usize) -> Prim {
    Prim { l, ..primitive }
}

pub(super) fn pair_size(a: usize, b: usize) -> usize {
    n_cart(a) * n_cart(b)
}
