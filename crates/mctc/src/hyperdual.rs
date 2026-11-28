//! Two directional derivatives and their mixed derivative at one point.

use std::ops::{Add, Div, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug, Default)]
pub struct HyperDual {
    pub value: f64,
    pub x: f64,
    pub y: f64,
    pub xy: f64,
}

/// Scalar operations for analytical differentiation of real geometry kernels.
pub trait GeometryScalar:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Neg<Output = Self>
    + Mul<Output = Self>
    + Mul<f64, Output = Self>
    + Div<Output = Self>
{
    fn constant(value: f64) -> Self;
    fn recip(self) -> Self;
    fn exp(self) -> Self;
    fn powf(self, power: f64) -> Self;
}

impl GeometryScalar for f64 {
    fn constant(value: f64) -> Self {
        value
    }
    fn recip(self) -> Self {
        self.recip()
    }
    fn exp(self) -> Self {
        self.exp()
    }
    fn powf(self, power: f64) -> Self {
        self.powf(power)
    }
}

impl GeometryScalar for HyperDual {
    fn constant(value: f64) -> Self {
        Self::constant(value)
    }
    fn recip(self) -> Self {
        self.recip()
    }
    fn exp(self) -> Self {
        self.exp()
    }
    fn powf(self, power: f64) -> Self {
        self.powf(power)
    }
}

impl HyperDual {
    pub fn constant(value: f64) -> Self {
        Self {
            value,
            ..Self::default()
        }
    }

    pub fn compose(self, value: f64, first: f64, second: f64) -> Self {
        Self {
            value,
            x: first * self.x,
            y: first * self.y,
            xy: first * self.xy + second * self.x * self.y,
        }
    }

    pub fn recip(self) -> Self {
        let r = self.value.recip();
        self.compose(r, -r * r, 2. * r * r * r)
    }

    pub fn sqrt(self) -> Self {
        let r = self.value.sqrt();
        self.compose(r, 0.5 / r, -0.25 / (r * self.value))
    }

    pub fn erf(self) -> Self {
        let first = std::f64::consts::FRAC_2_SQRT_PI * (-self.value * self.value).exp();
        self.compose(libm::erf(self.value), first, -2. * self.value * first)
    }

    pub fn exp(self) -> Self {
        let value = self.value.exp();
        self.compose(value, value, value)
    }

    pub fn powf(self, power: f64) -> Self {
        let value = self.value.powf(power);
        let first = power * self.value.powf(power - 1.);
        self.compose(
            value,
            first,
            power * (power - 1.) * self.value.powf(power - 2.),
        )
    }
}

impl Add for HyperDual {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            value: self.value + rhs.value,
            x: self.x + rhs.x,
            y: self.y + rhs.y,
            xy: self.xy + rhs.xy,
        }
    }
}

impl Div for HyperDual {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        self * rhs.recip()
    }
}

impl Neg for HyperDual {
    type Output = Self;
    fn neg(self) -> Self {
        self * -1.
    }
}

impl Sub for HyperDual {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl Mul<f64> for HyperDual {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self {
            value: self.value * rhs,
            x: self.x * rhs,
            y: self.y * rhs,
            xy: self.xy * rhs,
        }
    }
}

impl Mul for HyperDual {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            value: self.value * rhs.value,
            x: self.x * rhs.value + self.value * rhs.x,
            y: self.y * rhs.value + self.value * rhs.y,
            xy: self.xy * rhs.value + self.x * rhs.y + self.y * rhs.x + self.value * rhs.xy,
        }
    }
}
