//! Real-space cutoff handling and cutoff functions
//!
//! Provides real-space cutoff handling and cutoff function implementations.

/// Cutoff type enumeration
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CutoffType {
    /// Shifted cutoff
    Shifted,
    /// Smooth cutoff
    Smooth,
    /// Tapered cutoff
    Tapered,
}

impl Default for CutoffType {
    fn default() -> Self {
        Self::Shifted
    }
}

/// Cutoff function parameters
#[derive(Debug, Clone)]
pub struct Cutoff {
    /// Cutoff radius
    pub radius: f64,
    /// Cutoff type
    pub kind: CutoffType,
    /// Optional taper radius for smooth cutoffs
    pub taper_radius: Option<f64>,
}

impl Cutoff {
    /// Create a new cutoff function
    pub fn new(radius: f64, kind: CutoffType) -> Self {
        Self {
            radius,
            kind,
            taper_radius: None,
        }
    }

    /// Create a tapered cutoff function
    pub fn with_taper(radius: f64, taper_radius: f64) -> Self {
        Self {
            radius,
            kind: CutoffType::Tapered,
            taper_radius: Some(taper_radius),
        }
    }

    /// Evaluate cutoff function at distance r
    pub fn evaluate(&self, r: f64) -> f64 {
        if r >= self.radius {
            return 0.0;
        }

        match self.kind {
            CutoffType::Shifted => 1.0,
            CutoffType::Smooth => self.smooth_cutoff(r),
            CutoffType::Tapered => self.tapered_cutoff(r),
        }
    }

    /// Evaluate derivative of cutoff function at distance r
    pub fn derivative(&self, r: f64) -> f64 {
        if r >= self.radius || r < 0.0 {
            return 0.0;
        }

        match self.kind {
            CutoffType::Shifted => 0.0,
            CutoffType::Smooth => self.smooth_cutoff_derivative(r),
            CutoffType::Tapered => self.tapered_cutoff_derivative(r),
        }
    }

    /// Smooth cutoff function
    fn smooth_cutoff(&self, r: f64) -> f64 {
        let t = r / self.radius;
        let t3 = t * t * t;
        let t4 = t3 * t;
        let t5 = t4 * t;
        1.0 - 6.0 * t5 + 15.0 * t4 - 10.0 * t3
    }

    /// Derivative of smooth cutoff function
    fn smooth_cutoff_derivative(&self, r: f64) -> f64 {
        let t = r / self.radius;
        let t2 = t * t;
        let t3 = t2 * t;
        let t4 = t3 * t;
        (-30.0 * t4 + 60.0 * t3 - 30.0 * t2) / self.radius
    }

    /// Tapered cutoff function
    fn tapered_cutoff(&self, r: f64) -> f64 {
        let r0 = self.taper_radius.unwrap_or(self.radius * 0.8);
        if r <= r0 {
            return 1.0;
        }

        let t = (r - r0) / (self.radius - r0);
        let t3 = t * t * t;
        let t4 = t3 * t;
        let t5 = t4 * t;
        1.0 - 6.0 * t5 + 15.0 * t4 - 10.0 * t3
    }

    /// Derivative of tapered cutoff function
    fn tapered_cutoff_derivative(&self, r: f64) -> f64 {
        let r0 = self.taper_radius.unwrap_or(self.radius * 0.8);
        if r <= r0 || r >= self.radius {
            return 0.0;
        }

        let dt = 1.0 / (self.radius - r0);
        let t = (r - r0) * dt;
        let t2 = t * t;
        let t3 = t2 * t;
        let t4 = t3 * t;
        (-30.0 * t4 + 60.0 * t3 - 30.0 * t2) * dt
    }
}

impl Default for Cutoff {
    fn default() -> Self {
        Self::new(10.0, CutoffType::Shifted)
    }
}

/// Calculate cutoff weight at distance r
pub fn cutoff_weight(r: f64, radius: f64) -> f64 {
    Cutoff::new(radius, CutoffType::Shifted).evaluate(r)
}

/// Calculate smooth cutoff weight at distance r
pub fn smooth_cutoff_weight(r: f64, radius: f64) -> f64 {
    Cutoff::new(radius, CutoffType::Smooth).evaluate(r)
}

/// Calculate tapered cutoff weight at distance r
pub fn tapered_cutoff_weight(r: f64, radius: f64, taper_radius: f64) -> f64 {
    Cutoff::with_taper(radius, taper_radius).evaluate(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cutoff_basic() {
        let cutoff = Cutoff::default();
        assert_eq!(cutoff.radius, 10.0);
        assert_eq!(cutoff.kind, CutoffType::Shifted);
        assert_eq!(cutoff.taper_radius, None);

        let shifted = Cutoff::new(8.0, CutoffType::Shifted);
        assert_eq!(shifted.radius, 8.0);
        assert_eq!(shifted.kind, CutoffType::Shifted);

        let tapered = Cutoff::with_taper(10.0, 8.0);
        assert_eq!(tapered.radius, 10.0);
        assert_eq!(tapered.kind, CutoffType::Tapered);
        assert_eq!(tapered.taper_radius, Some(8.0));
    }

    #[test]
    fn test_cutoff_evaluate() {
        let cutoff = Cutoff::new(2.0, CutoffType::Shifted);
        assert_eq!(cutoff.evaluate(0.0), 1.0);
        assert_eq!(cutoff.evaluate(1.0), 1.0);
        assert_eq!(cutoff.evaluate(2.0), 0.0);
        assert_eq!(cutoff.evaluate(3.0), 0.0);

        let smooth = Cutoff::new(2.0, CutoffType::Smooth);
        assert!((smooth.evaluate(0.0) - 1.0).abs() < 1e-12);
        assert!(smooth.evaluate(1.0) > 0.0);
        assert_eq!(smooth.evaluate(2.0), 0.0);
    }

    #[test]
    fn test_cutoff_derivative() {
        let shifted = Cutoff::new(2.0, CutoffType::Shifted);
        assert_eq!(shifted.derivative(0.0), 0.0);
        assert_eq!(shifted.derivative(1.0), 0.0);
        assert_eq!(shifted.derivative(2.0), 0.0);

        let smooth = Cutoff::new(2.0, CutoffType::Smooth);
        assert_eq!(smooth.derivative(0.0), 0.0);
        assert!(smooth.derivative(1.0) < 0.0);
        assert_eq!(smooth.derivative(2.0), 0.0);
    }

    #[test]
    fn test_tapered_cutoff() {
        let tapered = Cutoff::with_taper(2.0, 1.5);

        assert_eq!(tapered.evaluate(0.0), 1.0);
        assert_eq!(tapered.evaluate(1.5), 1.0);
        assert!(tapered.evaluate(1.75) < 1.0);
        assert_eq!(tapered.evaluate(2.0), 0.0);

        assert_eq!(tapered.derivative(0.0), 0.0);
        assert_eq!(tapered.derivative(1.5), 0.0);
        assert!(tapered.derivative(1.75) < 0.0);
        assert_eq!(tapered.derivative(2.0), 0.0);
    }
}
