use crate::engine::os_eri::ShellRef;

/// A positive Gaussian envelope for every AO product in a shell pair.
#[derive(Clone, Copy, Debug)]
pub(super) struct Extent {
    pub lo: [f64; 3],
    pub hi: [f64; 3],
    pub mass: f64,
    pub radius: f64,
    pub peak: f64,
    pub radial_exponent: f64,
}

impl Extent {
    pub(super) fn new(a: ShellRef<'_>, b: ShellRef<'_>, transform_norm: f64) -> Self {
        let lo = std::array::from_fn(|i| a.center[i].min(b.center[i]));
        let hi = std::array::from_fn(|i| a.center[i].max(b.center[i]));
        let distance = (0..3)
            .map(|i| a.center[i] - b.center[i])
            .fold(0.0_f64, f64::hypot);
        let mut mass = 0.0;
        let mut peak = 0.0;
        let mut radius = 0.0_f64;
        let mut exponent = f64::INFINITY;
        let radial = a.l == 0 && b.l == 0;
        for (&alpha, &ca) in a.exps.iter().zip(a.coeffs) {
            for (&beta, &cb) in b.exps.iter().zip(b.coeffs) {
                let p = alpha + beta;
                exponent = exponent.min(p);
                let overlap = -(alpha * (beta / p)) * distance.powi(2);
                let log_mass = log_mass(
                    [a.l, b.l],
                    p,
                    [beta / p * distance, alpha / p * distance],
                    overlap + ca.abs().ln() + cb.abs().ln(),
                    transform_norm,
                );
                let charge = rounded_up(if radial {
                    (overlap
                        + ca.abs().ln()
                        + cb.abs().ln()
                        + 1.5 * (std::f64::consts::PI.ln() - p.ln()))
                    .exp()
                } else {
                    log_mass.exp()
                });
                mass += charge;
                let envelope = if radial { p } else { p * 0.5 };
                peak += charge * (4.0 * envelope / std::f64::consts::PI).sqrt();
                // Outside this radius the envelope is bounded by a wider
                // Gaussian with half the exponent, times exp(-56).
                radius = radius.max((112.0 / envelope).sqrt());
            }
        }
        Self {
            lo,
            hi,
            mass: rounded_up(mass),
            radius: rounded_up(radius),
            peak: rounded_up(peak),
            radial_exponent: if radial { exponent } else { 0.0 },
        }
    }

    pub(super) fn union(self, other: Self) -> Self {
        Self {
            lo: std::array::from_fn(|i| self.lo[i].min(other.lo[i])),
            hi: std::array::from_fn(|i| self.hi[i].max(other.hi[i])),
            mass: self.mass.max(other.mass),
            radius: self.radius.max(other.radius),
            peak: self.peak.max(other.peak),
            radial_exponent: self.radial_exponent.min(other.radial_exponent),
        }
    }

    /// Bound 1/R for every pair of primitive centers in the two boxes.
    pub(super) fn inverse_gap(self, other: Self) -> f64 {
        let gaps = std::array::from_fn::<_, 3, _>(|i| {
            let x = self.lo[i] - other.hi[i];
            let y = other.lo[i] - self.hi[i];
            let roundoff = 32.0
                * f64::EPSILON
                * self.lo[i]
                    .abs()
                    .max(self.hi[i].abs())
                    .max(other.lo[i].abs())
                    .max(other.hi[i].abs());
            (x.max(y) - roundoff).max(0.0)
        });
        let [x, y, z] = gaps;
        let squared = x.mul_add(x, y.mul_add(y, z * z));
        // Use a lower bound on the norm if the squared norm overflows.
        let gap = if squared.is_finite() {
            squared.sqrt()
        } else {
            x.max(y).max(z)
        };
        rounded_up(gap.recip())
    }

    pub(super) fn center(self) -> [f64; 3] {
        std::array::from_fn(|i| self.lo[i].midpoint(self.hi[i]))
    }

    pub(super) fn reach(self) -> f64 {
        rounded_up(self.box_radius() + self.gaussian_radius())
    }

    pub(super) fn gaussian_radius(self) -> f64 {
        if self.radial_exponent > 0.0 {
            // The factor of two in the separation check supplies this half
            // radius. Then rho * gap² is at least 56 for two radial nodes.
            rounded_up((14.0 / self.radial_exponent).sqrt())
        } else {
            self.radius
        }
    }

    pub(super) fn box_radius(self) -> f64 {
        let center = self.center();
        (0..3)
            .map(|i| (center[i] - self.lo[i]).max(self.hi[i] - center[i]))
            .fold(0.0_f64, f64::hypot)
    }

    pub(super) fn point(self) -> bool {
        self.radial_exponent > 0.0 && self.lo == self.hi
    }
}

pub(super) fn primitive_bound(
    angular: [usize; 2],
    exponent: f64,
    shifts: [f64; 2],
    weight: f64,
    norm: f64,
) -> f64 {
    // The self-energy of a unit Gaussian with exponent p/2 is sqrt(p/pi).
    let log_energy = 0.25 * (exponent / std::f64::consts::PI).ln();
    let mass = log_mass(angular, exponent, shifts, weight.abs().ln(), norm);
    // For s products, the exact exponent is p. The charge decreases by
    // 2^(3/2) and the square root of the self-energy increases by 2^(1/4).
    let correction = if angular == [0; 2] {
        1.25 * std::f64::consts::LN_2
    } else {
        0.0
    };
    rounded_up((mass + log_energy - correction).exp())
}

fn log_mass(angular: [usize; 2], p: f64, shifts: [f64; 2], weight: f64, norm: f64) -> f64 {
    log_polynomial(angular[0], shifts[0], p)
        + log_polynomial(angular[1], shifts[1], p)
        + weight
        + 1.5 * ((2.0 * std::f64::consts::PI).ln() - p.ln())
        + norm.ln()
}

fn log_polynomial(l: usize, shift: f64, exponent: f64) -> f64 {
    if l == 0 {
        return 0.0;
    }
    // (r + shift)^l exp(-p r²/4) has its maximum at r(r + shift) = 2l/p.
    let scale = 2.0 * l as f64 / exponent;
    let r = (2.0 * scale) / (shift.hypot(2.0 * scale.sqrt()) + shift);
    l as f64 * (r + shift).ln() - 0.25 * exponent * r * r
}

fn rounded_up(value: f64) -> f64 {
    if value.is_finite() {
        // Keep underflow and cancellation in the screening bound conservative.
        (value * (1.0 + 256.0 * f64::EPSILON)).next_up()
    } else {
        f64::INFINITY
    }
}
