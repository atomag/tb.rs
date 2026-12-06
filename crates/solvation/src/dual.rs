//! Mixed directional derivatives through second order.
//!
//! Coefficients are actual derivatives, with no factorial normalization.
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Jet {
    pub v: f64,
    pub a: f64,
    pub b: f64,
    pub ab: f64,
}

impl Jet {
    #[inline]
    pub(crate) const fn constant(v: f64) -> Self {
        Self {
            v,
            a: 0.0,
            b: 0.0,
            ab: 0.0,
        }
    }

    #[inline]
    fn unary(self, value: f64, first: f64, second: f64) -> Self {
        Self {
            v: value,
            a: first * self.a,
            b: first * self.b,
            ab: first * self.ab + second * self.a * self.b,
        }
    }

    #[inline]
    pub(crate) fn exp(self) -> Self {
        let value = self.v.exp();
        self.unary(value, value, value)
    }

    #[inline]
    pub(crate) fn ln(self) -> Self {
        let inv = self.v.recip();
        self.unary(self.v.ln(), inv, -inv * inv)
    }

    #[inline]
    pub(crate) fn sqrt(self) -> Self {
        let value = self.v.sqrt();
        let first = 0.5 / value;
        self.unary(value, first, -0.5 * first / self.v)
    }

    #[inline]
    pub(crate) fn recip(self) -> Self {
        let value = self.v.recip();
        self.unary(value, -value * value, 2.0 * value * value * value)
    }

    #[inline]
    pub(crate) fn erf(self) -> Self {
        let first = 2.0 / std::f64::consts::PI.sqrt() * (-self.v * self.v).exp();
        self.unary(libm::erf(self.v), first, -2.0 * self.v * first)
    }
}

impl From<f64> for Jet {
    #[inline]
    fn from(value: f64) -> Self {
        Self::constant(value)
    }
}

impl Add for Jet {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            v: self.v + rhs.v,
            a: self.a + rhs.a,
            b: self.b + rhs.b,
            ab: self.ab + rhs.ab,
        }
    }
}

impl Sub for Jet {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            v: self.v - rhs.v,
            a: self.a - rhs.a,
            b: self.b - rhs.b,
            ab: self.ab - rhs.ab,
        }
    }
}

impl Mul for Jet {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            v: self.v * rhs.v,
            a: self.a * rhs.v + self.v * rhs.a,
            b: self.b * rhs.v + self.v * rhs.b,
            ab: self.ab * rhs.v + self.a * rhs.b + self.b * rhs.a + self.v * rhs.ab,
        }
    }
}

impl Div for Jet {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        self * rhs.recip()
    }
}

impl Neg for Jet {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            a: -self.a,
            b: -self.b,
            ab: -self.ab,
        }
    }
}

impl AddAssign for Jet {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Add<f64> for Jet {
    type Output = Self;
    #[inline]
    fn add(mut self, rhs: f64) -> Self {
        self.v += rhs;
        self
    }
}

impl Add<Jet> for f64 {
    type Output = Jet;
    #[inline]
    fn add(self, rhs: Jet) -> Jet {
        rhs + self
    }
}

impl Sub<f64> for Jet {
    type Output = Self;
    #[inline]
    fn sub(mut self, rhs: f64) -> Self {
        self.v -= rhs;
        self
    }
}

impl Sub<Jet> for f64 {
    type Output = Jet;
    #[inline]
    fn sub(self, rhs: Jet) -> Jet {
        -rhs + self
    }
}

impl Mul<f64> for Jet {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self {
            v: self.v * rhs,
            a: self.a * rhs,
            b: self.b * rhs,
            ab: self.ab * rhs,
        }
    }
}

impl Mul<Jet> for f64 {
    type Output = Jet;
    #[inline]
    fn mul(self, rhs: Jet) -> Jet {
        rhs * self
    }
}

impl Div<f64> for Jet {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f64) -> Self {
        self * rhs.recip()
    }
}

impl Div<Jet> for f64 {
    type Output = Jet;
    #[inline]
    fn div(self, rhs: Jet) -> Jet {
        rhs.recip() * self
    }
}
