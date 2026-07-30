//! Reference: tblite/src/tblite/output/format.f90
//!
//! Provides conversion routines from intrinsic data types to string

/// Convert a real value to a string using the given format
///
/// # Arguments
/// * `val` - The f64 value to format
/// * `format` - A format string (e.g., "es20.13", "f12.6")
///
/// # Returns
/// Formatted string, or "*" if formatting fails
pub fn format_string_real(val: f64, format: &str) -> String {
    format_string_impl(val, format)
}

/// Convert an integer value to a string using the given format
///
/// # Arguments
/// * `val` - The integer value to format
/// * `format` - A format string (e.g., "i8", "i12")
///
/// # Returns
/// Formatted string, or "*" if formatting fails
pub fn format_string_int(val: i32, format: &str) -> String {
    // For integers, we use a simpler approach since Rust's format!
    // doesn't support Fortran-style format strings directly
    match parse_int_format(format) {
        Some(width) => format!("{:>width$}", val, width = width),
        None => "*".to_string(),
    }
}

fn format_string_impl(val: f64, format: &str) -> String {
    // Parse Fortran-style format string like "es20.13" or "f12.6"
    let format_str = format.trim();

    if format_str.starts_with("es") || format_str.starts_with("ES") {
        // Scientific notation: es20.13 -> 20 total width, 13 decimal places
        let parts = &format_str[2..].split('.').collect::<Vec<_>>();
        if parts.len() == 2 {
            let width: usize = parts[0].parse().unwrap_or(20);
            let decimals: usize = parts[1].parse().unwrap_or(13);
            let formatted = format!("{:.*e}", decimals, val);
            // Pad to width if needed
            if formatted.len() < width {
                format!("{}{}", " ".repeat(width - formatted.len()), formatted)
            } else {
                formatted
            }
        } else {
            format!("{:20.13e}", val)
        }
    } else if format_str.starts_with('f') || format_str.starts_with('F') {
        // Fixed notation: f12.6 -> 12 total width, 6 decimal places
        let parts = &format_str[1..].split('.').collect::<Vec<_>>();
        if parts.len() == 2 {
            let decimals: usize = parts[1].parse().unwrap_or(6);
            format!("{:.decimals$}", val, decimals = decimals)
        } else {
            format!("{:.6}", val)
        }
    } else {
        // Fallback
        format!("{:e}", val)
    }
}

fn parse_int_format(format: &str) -> Option<usize> {
    // Parse simple integer format like "i8" or "i12"
    let format_trimmed = format.trim();
    if format_trimmed.starts_with('i') || format_trimmed.starts_with('I') {
        format_trimmed[1..].parse().ok()
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    // The literal is a deliberately truncated 15-digit decimal used to exercise
    // the formatter, not an approximation of PI; substituting the std constant
    // would change the input under test.
    #[allow(clippy::approx_constant)]
    fn test_format_string_real_scientific() {
        let result = format_string_real(3.14159265358979, "es20.13");
        assert!(result.contains("3.1415926535898"));
    }

    #[test]
    // Truncated decimal exercising the fixed-point formatter, not PI.
    #[allow(clippy::approx_constant)]
    fn test_format_string_real_fixed() {
        let result = format_string_real(3.14159, "f12.6");
        assert!(result.contains("3.141590"));
    }

    #[test]
    fn test_format_string_int() {
        let result = format_string_int(42, "i8");
        assert_eq!(result.trim(), "42");
        assert_eq!(result.len(), 8);
    }

    #[test]
    fn test_format_string_int_wide() {
        let result = format_string_int(12345, "i10");
        assert_eq!(result.trim(), "12345");
        assert_eq!(result.len(), 10);
    }
}
