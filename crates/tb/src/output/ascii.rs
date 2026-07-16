//! Reference: tblite/src/tblite/output/ascii.f90
//!
//! Provides routines for terminal or text file output

use std::io::{self, Write};

/// Auto-ev conversion factor (from mctc_io_convert)
const AUTO_EV: f64 = 27.211386245988; // 1 Eh in eV

/// Write ASCII table for molecular orbital levels
///
/// # Arguments
/// * `emo` - Orbital energies (nao x nspin)
/// * `focc` - Occupation numbers (nao x nspin)
/// * `range` - Number of orbitals above and below HOMO to show
pub fn ascii_levels<W: Write>(
    writer: &mut W,
    _verbosity: i32,
    emo: &[Vec<f64>],
    focc: &[Vec<f64>],
    range: i32,
) -> io::Result<()> {
    let nspin = emo.len();
    if nspin == 0 || emo[0].is_empty() {
        return Ok(());
    }

    for spin in 0..nspin {
        let nel: f64 = focc[spin].iter().sum();
        let mut homo = nel.floor() as i32;
        if nel % 1.0 > 0.5 {
            homo += 1;
        }

        let nao = emo[spin].len();
        let minorb = ((homo - (range + 1)).max(1)) as usize;
        let maxorb = (homo + range).min(nao as i32 - 1) as usize;
        let homo_idx = homo as usize - 1; // 0-indexed
        let gap = if homo_idx + 1 < nao {
            emo[spin][homo_idx + 1] - emo[spin][homo_idx.max(0)]
        } else {
            0.0
        };

        writeln!(writer, "{}", "-".repeat(66))?;
        writeln!(
            writer,
            "{:7} {:14} {:21} {:21}",
            "#", "Occupation", "Energy/Eh", "Energy/eV"
        )?;
        writeln!(writer, "{}", "-".repeat(66))?;

        if minorb > 1 {
            write_line(writer, 1, &focc[spin], &emo[spin], homo_idx)?;
            if minorb > 2 {
                writeln!(writer, "{:7} {:14} {:21} {:21}", "...", "...", "...", "...")?;
            }
        }

        for iorb in minorb..=maxorb {
            write_line(writer, iorb + 1, &focc[spin], &emo[spin], homo_idx)?;
        }

        if maxorb < nao - 1 {
            if maxorb < nao - 2 {
                if focc[spin][maxorb] > (1.0e-7_f64).sqrt() {
                    writeln!(writer, "{:7} {:14} {:21} {:21}", "...", "...", "...", "...")?;
                } else {
                    writeln!(writer, "{:7} {:14} {:21} {:21}", "...", "", "...", "...")?;
                }
            }
            write_line(writer, nao, &focc[spin], &emo[spin], homo_idx)?;
        }

        writeln!(writer, "{}", "-".repeat(66))?;
        writeln!(writer, "HL-Gap{:21} {:18.4} eV", gap, gap * AUTO_EV)?;
        writeln!(writer, "{}", "-".repeat(66))?;
        writeln!(writer)?;
    }

    Ok(())
}

fn write_line<W: Write>(
    writer: &mut W,
    iorb: usize,
    focc: &[f64],
    emo: &[f64],
    homo_idx: usize,
) -> io::Result<()> {
    let occ = focc[iorb - 1];
    let energy = emo[iorb - 1];

    if occ < 1.0e-7 {
        write!(
            writer,
            "{:7}{:14}{:21.7}{:21.4}",
            iorb,
            "",
            energy,
            energy * AUTO_EV
        )?;
    } else {
        write!(
            writer,
            "{:7}{:14.4}{:21.7}{:21.4}",
            iorb,
            occ,
            energy,
            energy * AUTO_EV
        )?;
    }

    if iorb - 1 == homo_idx {
        writeln!(writer, "  (HOMO)")?;
    } else if iorb - 1 == homo_idx + 1 {
        writeln!(writer, "  (LUMO)")?;
    } else {
        writeln!(writer)?;
    }

    Ok(())
}

/// Write ASCII table for atomic dipole moments
pub fn ascii_dipole_moments<W: Write>(
    writer: &mut W,
    _verbosity: i32,
    symbols: &[&str],
    atomic_numbers: &[i32],
    dpat: &[Vec<f64>],
    dpmom: &[f64],
) -> io::Result<()> {
    let nat = symbols.len();

    writeln!(writer, "Atomic dipole moments (in atomic units):")?;
    writeln!(writer, "{}", "-".repeat(57))?;
    writeln!(
        writer,
        "{:6} {:4} {:5} {:12} {:12} {:12}",
        "#", "Z", "", "x", "y", "z"
    )?;
    writeln!(writer, "{}", "-".repeat(57))?;

    for iat in 0..nat {
        writeln!(
            writer,
            "{:6} {:4} {:4} {:12.6} {:12.6} {:12.6}",
            iat + 1,
            atomic_numbers[iat],
            symbols[iat],
            dpat[0][iat],
            dpat[1][iat],
            dpat[2][iat]
        )?;
    }

    writeln!(writer, "{}", "-".repeat(57))?;
    writeln!(
        writer,
        " {:15} {:12.6} {:12.6} {:12.6}",
        "total", dpmom[0], dpmom[1], dpmom[2]
    )?;
    writeln!(writer, "{}", "-".repeat(57))?;
    writeln!(writer)?;

    Ok(())
}

/// Write ASCII table for atomic charges
pub fn ascii_atomic_charges<W: Write>(
    writer: &mut W,
    _verbosity: i32,
    symbols: &[&str],
    atomic_numbers: &[i32],
    qat: &[f64],
) -> io::Result<()> {
    let nat = symbols.len();

    writeln!(writer, "Atomic charges (in atomic units):")?;
    writeln!(writer, "{}", "-".repeat(57))?;
    writeln!(writer, "{:6} {:4} {:7} {:12}", "#", "Z", "", "q")?;
    writeln!(writer, "{}", "-".repeat(57))?;

    for iat in 0..nat {
        writeln!(
            writer,
            "{:6} {:4} {:4} {:12.6}",
            iat + 1,
            atomic_numbers[iat],
            symbols[iat],
            qat[iat]
        )?;
    }

    writeln!(writer, "{}", "-".repeat(57))?;
    writeln!(writer)?;

    Ok(())
}

/// Write ASCII table for atomic quadrupole moments
pub fn ascii_quadrupole_moments<W: Write>(
    writer: &mut W,
    _verbosity: i32,
    symbols: &[&str],
    atomic_numbers: &[i32],
    qpat: &[Vec<f64>],
    qpmom: &[f64],
) -> io::Result<()> {
    let nat = symbols.len();

    writeln!(writer, "Atomic quadrupole moments (in atomic units):")?;
    writeln!(writer, "{}", "-".repeat(83))?;
    writeln!(
        writer,
        "{:6} {:4} {:5} {:10} {:10} {:10} {:10} {:10} {:10}",
        "#", "Z", "", "xx", "xy", "yy", "xz", "yz", "zz"
    )?;
    writeln!(writer, "{}", "-".repeat(83))?;

    for iat in 0..nat {
        writeln!(
            writer,
            "{:6} {:4} {:4} {:10.4} {:10.4} {:10.4} {:10.4} {:10.4} {:10.4}",
            iat + 1,
            atomic_numbers[iat],
            symbols[iat],
            qpat[0][iat],
            qpat[1][iat],
            qpat[2][iat],
            qpat[3][iat],
            qpat[4][iat],
            qpat[5][iat]
        )?;
    }

    writeln!(writer, "{}", "-".repeat(83))?;
    writeln!(
        writer,
        " {:15} {:10.4} {:10.4} {:10.4} {:10.4} {:10.4} {:10.4}",
        "total", qpmom[0], qpmom[1], qpmom[2], qpmom[3], qpmom[4], qpmom[5]
    )?;
    writeln!(writer, "{}", "-".repeat(83))?;
    writeln!(writer)?;

    Ok(())
}

/// Write results in JSON format
pub fn json_results<W: Write>(
    writer: &mut W,
    indentation: Option<&str>,
    energy: Option<f64>,
    gradient: Option<&[Vec<f64>]>,
    sigma: Option<&[Vec<f64>]>,
    energies: Option<&[f64]>,
    charges: Option<&[f64]>,
) -> io::Result<()> {
    let _verbosity = 0; // Currently unused but kept for API compatibility
                        // suppress warning
    let _ = _verbosity;
    let indent = indentation.unwrap_or("");

    write!(writer, "{{")?;
    if !indent.is_empty() {
        writeln!(writer)?;
    }

    // Version would come from get_tblite_version - using placeholder
    write!(writer, "\"{}\": \"{}\"", "version", "0.1.0")?;

    if let Some(e) = energy {
        write!(writer, ",")?;
        if !indent.is_empty() {
            writeln!(writer)?;
        }
        write!(writer, "\"{}\": {:25.16}", "energy", e)?;
    }

    if let Some(en) = energies {
        write!(writer, ",")?;
        if !indent.is_empty() {
            writeln!(writer)?;
        }
        write!(writer, "\"{}\": ", "energies")?;
        write_json_array(writer, en, indent)?;
    }

    if let Some(s) = sigma {
        write!(writer, ",")?;
        if !indent.is_empty() {
            writeln!(writer)?;
        }
        write!(writer, "\"{}\": ", "virial")?;
        let flat: Vec<f64> = s.iter().flatten().copied().collect();
        write_json_array(writer, &flat, indent)?;
    }

    if let Some(g) = gradient {
        write!(writer, ",")?;
        if !indent.is_empty() {
            writeln!(writer)?;
        }
        write!(writer, "\"{}\": ", "gradient")?;
        let flat: Vec<f64> = g.iter().flatten().copied().collect();
        write_json_array(writer, &flat, indent)?;
    }

    if let Some(c) = charges {
        write!(writer, ",")?;
        if !indent.is_empty() {
            writeln!(writer)?;
        }
        write!(writer, "\"{}\": ", "charges")?;
        write_json_array(writer, c, indent)?;
    }

    if !indent.is_empty() {
        writeln!(writer)?;
    }
    writeln!(writer, "}}")?;

    Ok(())
}

fn write_json_array<W: Write>(writer: &mut W, array: &[f64], indent: &str) -> io::Result<()> {
    write!(writer, "[")?;
    let sub_indent = if indent.is_empty() {
        "".to_string()
    } else {
        format!("{}  ", indent)
    };

    for (i, val) in array.iter().enumerate() {
        if i > 0 {
            write!(writer, ",")?;
        }
        if !indent.is_empty() {
            writeln!(writer)?;
            write!(writer, "{}", sub_indent)?;
        }
        write!(writer, "{:23.16}", val)?;
    }

    if !indent.is_empty() {
        writeln!(writer)?;
        write!(writer, "{}", indent)?;
    }
    write!(writer, "]")?;

    Ok(())
}

/// Write results in tagged format
pub fn tagged_result<W: Write>(
    writer: &mut W,
    energy: Option<f64>,
    gradient: Option<&[Vec<f64>]>,
    sigma: Option<&[Vec<f64>]>,
    energies: Option<&[f64]>,
) -> io::Result<()> {
    if let Some(e) = energy {
        writeln!(writer, "{}:{}:{}:", "energy", "real", "0")?;
        writeln!(writer, "{:24.16}{:24.16}{:24.16}", e, e, e)?;
    }

    if let Some(en) = energies {
        writeln!(writer, "{}:{}:{}:{}", "energies", "real", "1", en.len())?;
        writeln!(
            writer,
            "{:24.16}{:24.16}{:24.16}",
            en[0],
            en.get(1).unwrap_or(&0.0),
            en.get(2).unwrap_or(&0.0)
        )?;
    }

    if let Some(g) = gradient {
        writeln!(
            writer,
            "{}:{}:{}:{},{}",
            "gradient",
            "real",
            "2",
            g.len(),
            g[0].len()
        )?;
        for row in g {
            writeln!(
                writer,
                "{:24.16}{:24.16}{:24.16}",
                row[0],
                row.get(1).unwrap_or(&0.0),
                row.get(2).unwrap_or(&0.0)
            )?;
        }
    }

    if let Some(s) = sigma {
        writeln!(
            writer,
            "{}:{}:{}:{},{}",
            "virial",
            "real",
            "2",
            s.len(),
            s[0].len()
        )?;
        for row in s {
            writeln!(
                writer,
                "{:24.16}{:24.16}{:24.16}",
                row[0],
                row.get(1).unwrap_or(&0.0),
                row.get(2).unwrap_or(&0.0)
            )?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ascii_levels_basic() {
        let mut output = Vec::new();
        let emo = vec![vec![-10.0, -5.0, 0.0, 5.0]];
        let focc = vec![vec![2.0, 2.0, 0.0, 0.0]];

        ascii_levels(&mut output, 0, &emo, &focc, 2).unwrap();
        let result = String::from_utf8(output).unwrap();
        assert!(result.contains("Occupation"));
        assert!(result.contains("Energy/Eh"));
    }

    #[test]
    fn test_ascii_atomic_charges() {
        let mut output = Vec::new();
        let symbols = vec!["H", "O", "H"];
        let atomic_numbers = vec![1, 8, 1];
        let charges = vec![0.5, -1.0, 0.5];

        ascii_atomic_charges(&mut output, 0, &symbols, &atomic_numbers, &charges).unwrap();
        let result = String::from_utf8(output).unwrap();
        assert!(result.contains("Atomic charges"));
        assert!(result.contains("0.500000"));
    }

    #[test]
    fn test_json_results_basic() {
        let mut output = Vec::new();
        json_results(&mut output, Some("  "), Some(-10.0), None, None, None, None).unwrap();
        let result = String::from_utf8(output).unwrap();
        assert!(result.contains("\"energy\""));
        assert!(result.contains("-10."));
    }

    #[test]
    fn test_tagged_result_basic() {
        let mut output = Vec::new();
        tagged_result(&mut output, Some(-10.0), None, None, None).unwrap();
        let result = String::from_utf8(output).unwrap();
        assert!(result.contains("energy"));
        assert!(result.contains("real"));
    }
}
