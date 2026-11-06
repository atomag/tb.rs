use crate::basis::BasisSet;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use mctc::env::Real;
use mctc::io::Structure;
use std::io::Write;

/// Write a deterministic Molden file from the accepted xTB wavefunction.
///
/// `[Atoms]` contains nuclear atomic numbers, as specified by the Molden format,
/// independently of the valence-only occupations in the electronic state.
/// Source: <https://www.theochem.ru.nl/molden/molden_format.html>; consumers such
/// as `ref/stda/readbasmold.f::readmold` use this integer to select element data.
pub fn write_molden<W: Write>(
    mut writer: W,
    structure: &Structure,
    basis: &BasisSet,
    wavefunction: &ElectronicState,
    title: &str,
) -> Result<()> {
    let ao_order = validate_and_build_molden_ao_order(structure, basis, wavefunction)?;
    writeln!(writer, "[Molden Format]")?;
    writeln!(writer, "[Title]")?;
    writeln!(writer, " {title}")?;
    writeln!(writer, "[Atoms] AU")?;
    for (index, (element, position)) in structure
        .elements
        .iter()
        .zip(structure.positions.iter())
        .enumerate()
    {
        writeln!(
            writer,
            "{:<2} {:>6} {:>5} {:>22.14E} {:>22.14E} {:>22.14E}",
            element.symbol(),
            index + 1,
            element.atomic_number(),
            position.x,
            position.y,
            position.z
        )?;
    }

    writeln!(writer, "[GTO]")?;
    for atom in 0..structure.natoms {
        writeln!(writer, "{:>6} 0", atom + 1)?;
        let first_shell = basis.ish_at[atom];
        for shell in first_shell..first_shell + basis.nsh_at[atom] {
            let cgto = basis.shell_cgto(shell)?;
            let label = angular_label(cgto.angular)?;
            writeln!(writer, "{label} {:>5}    1.00", cgto.nprim)?;
            for primitive in 0..cgto.nprim {
                writeln!(
                    writer,
                    " {:>22.14E} {:>22.14E}",
                    cgto.exponents[primitive],
                    molden_primitive(
                        cgto.exponents[primitive],
                        cgto.angular,
                        cgto.coefficients[primitive]
                    )
                )?;
            }
        }
        writeln!(writer)?;
    }
    if basis.maxl >= 2 {
        writeln!(writer, "[5D]")?;
    }
    if basis.maxl >= 3 {
        writeln!(writer, "[7F]")?;
    }
    if basis.maxl >= 4 {
        writeln!(writer, "[9G]")?;
    }
    writeln!(writer, "[MO]")?;

    if wavefunction.nspin <= 1 {
        write_mo_channel(&mut writer, wavefunction, &ao_order, 0, "Alpha", true)?;
    } else {
        write_mo_channel(&mut writer, wavefunction, &ao_order, 0, "Alpha", false)?;
        write_mo_channel(&mut writer, wavefunction, &ao_order, 1, "Beta", false)?;
    }
    Ok(())
}

pub(crate) fn molden_primitive(exponent: Real, angular: usize, coefficient: Real) -> Real {
    // Native coefficients include primitive normalization from basis/slater.rs.
    // Molden readers apply that normalization from the exponents.
    let normalization = (2.0 * exponent / std::f64::consts::PI).powf(0.75)
        * (4.0 * exponent).powf(angular as Real / 2.0)
        / crate::basis::slater_data::DF_FACTORIAL[angular].sqrt();
    coefficient / normalization
}

/// Validate a Molden request without writing or opening an output file.
pub fn validate_molden(
    structure: &Structure,
    basis: &BasisSet,
    wavefunction: &ElectronicState,
) -> Result<()> {
    validate_and_build_molden_ao_order(structure, basis, wavefunction).map(|_| ())
}

fn validate_and_build_molden_ao_order(
    structure: &Structure,
    basis: &BasisSet,
    wavefunction: &ElectronicState,
) -> Result<Vec<usize>> {
    if structure.natoms == 0
        || structure.elements.len() != structure.natoms
        || structure.positions.len() != structure.natoms
    {
        return Err(Error::InvalidInput(
            "Molden output requires a non-empty consistent structure".to_string(),
        ));
    }
    if wavefunction.n0at.len() != structure.natoms
        || wavefunction
            .n0at
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(Error::InvalidInput(
            "Molden output requires one finite non-negative reference occupation per atom"
                .to_string(),
        ));
    }
    if basis.nsh_at.len() != structure.natoms || basis.ish_at.len() != structure.natoms {
        return Err(Error::InvalidInput(
            "Molden output basis atom-shell mapping is inconsistent".to_string(),
        ));
    }
    let nao = basis.nao();
    let nspin = wavefunction.nspin.max(1);
    if wavefunction.coeff.len() < nspin || wavefunction.emo.len() < nspin {
        return Err(Error::InvalidInput(
            "Molden output wavefunction is missing spin channels".to_string(),
        ));
    }
    for spin in 0..nspin {
        let coefficients = &wavefunction.coeff[spin];
        if coefficients.nrows() != nao || wavefunction.emo[spin].len() < coefficients.ncols() {
            return Err(Error::InvalidInput(format!(
                "Molden MO channel {spin} dimensions do not match the AO basis"
            )));
        }
    }
    let occupation_channels = if nspin == 1 { 2 } else { nspin };
    if wavefunction.focc.len() < occupation_channels {
        return Err(Error::InvalidInput(
            "Molden output wavefunction is missing occupation channels".to_string(),
        ));
    }
    for spin in 0..occupation_channels {
        let orbitals = wavefunction.coeff[spin.min(nspin - 1)].ncols();
        if wavefunction.focc[spin].len() < orbitals {
            return Err(Error::InvalidInput(format!(
                "Molden occupation channel {spin} is shorter than its MO channel"
            )));
        }
    }

    let mut order = Vec::with_capacity(nao);
    for shell in 0..basis.nsh() {
        let cgto = basis.shell_cgto(shell)?;
        if cgto.nprim > cgto.exponents.len() || cgto.nprim > cgto.coefficients.len() {
            return Err(Error::InvalidInput(format!(
                "Molden shell {shell} primitive arrays are shorter than nprim"
            )));
        }
        let offset = *basis.iao_sh.get(shell).ok_or_else(|| {
            Error::InvalidInput(format!("basis is missing AO offset for shell {shell}"))
        })?;
        let internal_offsets: &[usize] = match cgto.angular {
            0 => &[0],
            // Internal p order is y,z,x; Molden is x,y,z.
            1 => &[2, 0, 1],
            // Internal 5d order is xy,yz,z2,xz,x2-y2; Molden is
            // d0,d+1,d-1,d+2,d-2.
            2 => &[2, 3, 1, 4, 0],
            // Internal f order is m=-3..3; Molden is
            // f0,f+1,f-1,f+2,f-2,f+3,f-3.
            3 => &[3, 4, 2, 5, 1, 6, 0],
            // Internal g order is m=-4..4; Molden follows the same
            // 0,+1,-1,+2,-2,... convention.
            4 => &[4, 5, 3, 6, 2, 7, 1, 8, 0],
            angular => {
                return Err(Error::InvalidInput(format!(
                    "Molden output supports spherical shells through g, got l={angular}"
                )))
            }
        };
        let expected = internal_offsets.len();
        if basis.nao_sh.get(shell).copied() != Some(expected) || offset + expected > nao {
            return Err(Error::InvalidInput(format!(
                "Molden shell {shell} AO extent is inconsistent with l={}",
                cgto.angular
            )));
        }
        order.extend(internal_offsets.iter().map(|local| offset + local));
    }
    if order.len() != nao {
        return Err(Error::InvalidInput(format!(
            "Molden AO order covers {} functions, expected {nao}",
            order.len()
        )));
    }
    Ok(order)
}

fn angular_label(angular: usize) -> Result<&'static str> {
    match angular {
        0 => Ok("s"),
        1 => Ok("p"),
        2 => Ok("d"),
        3 => Ok("f"),
        4 => Ok("g"),
        _ => Err(Error::InvalidInput(format!(
            "Molden output supports angular momentum through g, got l={angular}"
        ))),
    }
}

fn write_mo_channel<W: Write>(
    writer: &mut W,
    wavefunction: &ElectronicState,
    ao_order: &[usize],
    spin: usize,
    spin_label: &str,
    restricted: bool,
) -> Result<()> {
    let coefficients = wavefunction
        .coeff
        .get(spin)
        .ok_or_else(|| Error::InvalidInput(format!("missing Molden coefficient channel {spin}")))?;
    let energies = wavefunction
        .emo
        .get(spin)
        .or_else(|| wavefunction.emo.first())
        .ok_or_else(|| Error::InvalidInput(format!("missing Molden energy channel {spin}")))?;
    if coefficients.nrows() != ao_order.len() || energies.len() < coefficients.ncols() {
        return Err(Error::InvalidInput(format!(
            "Molden MO channel {spin} dimensions do not match the AO basis"
        )));
    }
    for orbital in 0..coefficients.ncols() {
        writeln!(writer, "Sym=     {}a", orbital + 1)?;
        writeln!(writer, "Ene= {:>22.14E}", energies[orbital])?;
        writeln!(writer, "Spin= {spin_label}")?;
        writeln!(
            writer,
            "Occup= {:>14.8}",
            molden_occupation(wavefunction, spin, orbital, restricted)
        )?;
        for (molden_ao, &internal_ao) in ao_order.iter().enumerate() {
            writeln!(
                writer,
                "{:>6} {:>24.16E}",
                molden_ao + 1,
                coefficients[[internal_ao, orbital]]
            )?;
        }
    }
    Ok(())
}

fn molden_occupation(
    wavefunction: &ElectronicState,
    spin: usize,
    orbital: usize,
    restricted: bool,
) -> Real {
    if restricted {
        wavefunction
            .focc
            .iter()
            .take(2)
            .filter_map(|channel| channel.get(orbital))
            .sum()
    } else {
        wavefunction
            .focc
            .get(spin)
            .and_then(|channel| channel.get(orbital))
            .copied()
            .unwrap_or(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BasisSet;
    use crate::electronic::ElectronicState;
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;

    fn water() -> Structure {
        Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap()
    }

    fn first_mo_coefficients(text: &str) -> Vec<f64> {
        let mut lines = text.lines();
        while !lines.next().is_some_and(|line| line.starts_with("Sym=")) {}
        for _ in 0..3 {
            lines.next();
        }
        lines
            .take_while(|line| !line.starts_with("Sym="))
            .filter_map(|line| line.split_whitespace().nth(1))
            .map(|value| value.parse::<f64>().unwrap())
            .collect()
    }

    #[test]
    fn molden_contraction_norm() {
        let structure = water();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let wavefunction = ElectronicState::new(&basis, &structure).unwrap();
        let mut output = Vec::new();
        write_molden(
            &mut output,
            &structure,
            &basis,
            &wavefunction,
            "normalization",
        )
        .unwrap();
        let text = String::from_utf8(output).unwrap();
        let mut lines = text
            .lines()
            .skip_while(|line| !line.trim_start().starts_with("s "));
        let nprim: usize = lines
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let primitives = lines
            .take(nprim)
            .map(|line| {
                let row = line
                    .split_whitespace()
                    .map(|value| value.parse::<Real>().unwrap())
                    .collect::<Vec<_>>();
                (row[0], row[1])
            })
            .collect::<Vec<_>>();
        let cgto = basis.shell_cgto(0).unwrap();
        let mut native_norm = 0.0;
        let mut molden_norm = 0.0;
        for (i, &(a, c)) in primitives.iter().enumerate() {
            for (j, &(b, d)) in primitives.iter().enumerate() {
                native_norm += cgto.coefficients[i]
                    * cgto.coefficients[j]
                    * (std::f64::consts::PI / (a + b)).powf(1.5);
                molden_norm += c * d * (2.0 * (a * b).sqrt() / (a + b)).powf(1.5);
            }
        }
        assert!((native_norm - molden_norm).abs() < 1.0e-12);
    }

    #[test]
    fn restricted_molden_writes_spherical_basis_and_reorders_internal_p_aos() {
        let structure = water();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut wavefunction = ElectronicState::new(&basis, &structure).unwrap();
        wavefunction.n0at = vec![6.0, 1.0, 1.0];
        for row in 0..basis.nao() {
            wavefunction.coeff[0][[row, 0]] = (row + 1) as f64;
        }
        wavefunction.emo[0][0] = -0.5;
        wavefunction.focc[0][0] = 1.0;
        wavefunction.focc[1][0] = 1.0;

        let mut output = Vec::new();
        write_molden(
            &mut output,
            &structure,
            &basis,
            &wavefunction,
            "shared xTB output",
        )
        .unwrap();
        let text = String::from_utf8(output).unwrap();

        assert!(text.starts_with("[Molden Format]\n[Title]\n shared xTB output\n"));
        assert!(text.contains("[Atoms] AU\n"));
        assert!(text.contains("[GTO]\n"));
        assert!(!text.contains("[5D]\n"));
        assert!(text.contains("O       1     8"));
        assert!(text.contains("Spin= Alpha\nOccup=     2.00000000\n"));

        let oxygen_p_shell = (0..basis.nsh())
            .find(|&shell| basis.shell_cgto(shell).unwrap().angular == 1)
            .unwrap();
        let offset = basis.iao_sh[oxygen_p_shell];
        let coefficients = first_mo_coefficients(&text);
        assert_eq!(
            &coefficients[offset..offset + 3],
            &[
                (offset + 3) as f64,
                (offset + 1) as f64,
                (offset + 2) as f64
            ]
        );
    }

    #[test]
    fn unrestricted_molden_writes_alpha_and_beta_orbitals_separately() {
        let mut structure =
            Structure::new(vec![Element::Oxygen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        structure.num_unpaired = 2;
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut wavefunction = ElectronicState::new(&basis, &structure).unwrap();
        wavefunction.n0at[0] = 6.0;
        wavefunction.nuhf = 2.0;
        wavefunction.initialize_occupation(6, 2);
        wavefunction.focc[0][0] = 1.0;
        wavefunction.focc[1][0] = 1.0;

        let mut output = Vec::new();
        write_molden(&mut output, &structure, &basis, &wavefunction, "open shell").unwrap();
        let text = String::from_utf8(output).unwrap();

        assert_eq!(text.matches("Spin= Alpha").count(), basis.nao());
        assert_eq!(text.matches("Spin= Beta").count(), basis.nao());
        assert!(text.contains("Spin= Alpha\nOccup=     1.00000000\n"));
        assert!(text.contains("Spin= Beta\nOccup=     1.00000000\n"));
    }

    #[test]
    fn heavy_gxtb_molden_writes_spherical_f_shells() {
        let structure =
            Structure::new(vec![Element::Cerium], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let calculator = crate::xtb::gxtb::GxtbSystem::new(
            &structure,
            crate::xtb::gxtb::ResponseLevel::Gradient,
        )
        .unwrap();
        let mut wavefunction = ElectronicState::new(&calculator.basis, &structure).unwrap();
        wavefunction.n0at[0] = 4.0;
        let f_shell = (0..calculator.basis.nsh())
            .find(|&shell| calculator.basis.shell_cgto(shell).unwrap().angular == 3)
            .expect("Ce g-xTB basis contains an f shell");
        let offset = calculator.basis.iao_sh[f_shell];
        for local in 0..7 {
            wavefunction.coeff[0][[offset + local, 0]] = (local + 1) as f64;
        }

        let mut output = Vec::new();
        write_molden(
            &mut output,
            &structure,
            &calculator.basis,
            &wavefunction,
            "Ce g-xTB",
        )
        .unwrap();
        let text = String::from_utf8(output).unwrap();
        assert!(text.contains("Ce      1    58"));
        assert!(text.contains("[5D]\n"));
        assert!(text.contains("\nf     "));
        assert!(text.contains("[7F]\n"));
        let coefficients = first_mo_coefficients(&text);
        assert_eq!(
            &coefficients[offset..offset + 7],
            &[4.0, 5.0, 3.0, 6.0, 2.0, 7.0, 1.0]
        );
    }
}
