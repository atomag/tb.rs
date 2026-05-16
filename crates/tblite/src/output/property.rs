//! Reference: tblite/src/tblite/output/property.f90
//!
//! Provides helper routines to print properties together with units

use std::fmt;

/// Simple derived type with formatted IO procedure to provide simple debug printing
#[derive(Debug, Clone, Default)]
pub struct Property {
    /// Label/name of the property
    pub label: String,
    /// Numeric value
    pub value: f64,
    /// Unit string
    pub unit: String,
}

impl Property {
    /// Create a new property instance
    pub fn new(label: impl Into<String>, value: f64, unit: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            value,
            unit: unit.into(),
        }
    }
}

impl fmt::Display for Property {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Fortran format: '(a, t25, es20.13, 1x, a)'
        // This means: label at start, tab to column 25, scientific notation, space, unit
        let value_str = format!("{:20.13e}", self.value);
        write!(f, "{:24} {} {}", self.label, value_str, self.unit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_property_creation() {
        let prop = Property::new("Energy", -12.5, "eV");
        assert_eq!(prop.label, "Energy");
        assert_eq!(prop.value, -12.5);
        assert_eq!(prop.unit, "eV");
    }

    #[test]
    fn test_property_display() {
        let prop = Property::new("Energy", -12.5, "eV");
        let output = format!("{}", prop);
        assert!(output.contains("Energy"));
        // Note: Rust's {:e} format produces "e1" not "e+01"
        assert!(output.contains("-1.2500000000000e1"));
        assert!(output.contains("eV"));
    }
}
