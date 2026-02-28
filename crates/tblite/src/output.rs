//! Output formatting utilities
//!
//! Provides formatted output for results and energy components printing.

use std::fmt;
use std::io::Write;

/// Energy components structure
#[derive(Debug, Clone, Default)]
pub struct EnergyComponents {
    /// Electronic energy
    pub electronic: f64,
    /// Dispersion energy
    pub dispersion: f64,
    /// Repulsion energy
    pub repulsion: f64,
    /// Electrostatic energy
    pub electrostatic: f64,
    /// Total energy
    pub total: f64,
}

impl EnergyComponents {
    /// Create a new energy components instance
    pub fn new() -> Self {
        Self::default()
    }

    /// Calculate total energy from components
    pub fn calculate_total(&mut self) {
        self.total = self.electronic + self.dispersion + self.repulsion + self.electrostatic;
    }
}

impl fmt::Display for EnergyComponents {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "=================================")?;
        writeln!(f, "         ENERGY COMPONENTS       ")?;
        writeln!(f, "=================================")?;
        writeln!(f, "Electronic:      {:12.6} eV", self.electronic)?;
        writeln!(f, "Dispersion:      {:12.6} eV", self.dispersion)?;
        writeln!(f, "Repulsion:       {:12.6} eV", self.repulsion)?;
        writeln!(f, "Electrostatic:   {:12.6} eV", self.electrostatic)?;
        writeln!(f, "---------------------------------")?;
        writeln!(f, "Total:           {:12.6} eV", self.total)
    }
}

/// Output formatter for results
pub struct OutputFormatter {
    /// Indentation level
    indent: usize,
}

impl OutputFormatter {
    /// Create a new output formatter
    pub fn new() -> Self {
        Self { indent: 0 }
    }

    /// Increase indentation level
    pub fn indent(&mut self) {
        self.indent += 2;
    }

    /// Decrease indentation level
    pub fn dedent(&mut self) {
        if self.indent >= 2 {
            self.indent -= 2;
        }
    }

    /// Write formatted text
    pub fn write(&self, text: &str) -> String {
        let indent = " ".repeat(self.indent);
        text.lines()
            .map(|line| {
                if line.is_empty() {
                    "".to_string()
                } else {
                    format!("{}{}", indent, line)
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Write section header
    pub fn write_header(&self, title: &str) -> String {
        let header = format!("{}", title);
        let line = "=".repeat(header.len());
        format!("{}\n{}\n{}", line, self.write(&header), line)
    }
}

impl Default for OutputFormatter {
    fn default() -> Self {
        Self::new()
    }
}

/// Print formatted energy components
pub fn print_energy_components(components: &EnergyComponents) {
    println!("{}", components);
}

/// Print results with indentation
pub fn print_indented(text: &str, indent: usize) {
    let indent_str = " ".repeat(indent);
    for line in text.lines() {
        println!("{}{}", indent_str, line);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_energy_components() {
        let mut components = EnergyComponents::new();
        components.electronic = -10.0;
        components.dispersion = -0.5;
        components.repulsion = 0.2;
        components.electrostatic = -2.0;
        components.calculate_total();

        assert_eq!(components.total, -12.3);
    }

    #[test]
    fn test_energy_components_display() {
        let mut components = EnergyComponents::new();
        components.electronic = -10.0;
        components.dispersion = -0.5;
        components.repulsion = 0.2;
        components.electrostatic = -2.0;
        components.calculate_total();

        let output = format!("{}", components);
        assert!(output.contains("Electronic:"));
        assert!(output.contains("-10.000000"));
        assert!(output.contains("Total:"));
        assert!(output.contains("-12.300000"));
    }

    #[test]
    fn test_output_formatter() {
        let mut formatter = OutputFormatter::new();
        let text = "Hello\nWorld";
        let indented = formatter.write(text);
        assert_eq!(indented, "Hello\nWorld");

        formatter.indent();
        let indented2 = formatter.write(text);
        assert_eq!(indented2, "  Hello\n  World");

        formatter.dedent();
        let indented3 = formatter.write(text);
        assert_eq!(indented3, "Hello\nWorld");
    }

    #[test]
    fn test_output_formatter_header() {
        let formatter = OutputFormatter::new();
        let header = formatter.write_header("TEST SECTION");
        assert!(header.contains("TEST SECTION"));
        assert!(header.contains("===="));
    }
}
