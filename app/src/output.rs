use super::*;

pub(super) enum RunOutput {
    Energy(EnergyResult),
    Gradient(GradientResult),
}

impl RunOutput {
    pub(super) fn energy(&self) -> &EnergyResult {
        match self {
            Self::Energy(result) => result,
            Self::Gradient(result) => &result.energy,
        }
    }

    pub(super) fn gradient(&self) -> Option<&Array2<Real>> {
        match self {
            Self::Energy(_) => None,
            Self::Gradient(result) => Some(&result.gradient),
        }
    }

    pub(super) fn virial(&self) -> Option<&Array2<Real>> {
        match self {
            Self::Energy(_) => None,
            Self::Gradient(result) => result.deformation_derivative.as_ref(),
        }
    }
}

pub(super) fn print_energy_summary(result: &EnergyResult) {
    let ev = result.total * 27.211_386_245_988;
    let kcal = result.total * 627.509_608_030_592_7;
    println!("Total Energy: {:+.12} Ha", result.total);
    println!("             {:>12.12} eV", ev);
    println!("             {:>12.12} kcal/mol", kcal);
    println!("SCF Energy:   {:+.12} Ha", result.electronic);
    println!("Classical:    {:+.12} Ha", result.pre_scf);
    println!("Converged: {}", result.convergence.converged);
    println!("Iterations: {}", result.convergence.iterations);
}

pub(super) fn print_result_summary(result: &RunOutput) {
    print_energy_summary(result.energy());
    if let Some(gradient) = result.gradient() {
        let norm = (gradient.iter().map(|value| value * value).sum::<Real>()).sqrt();
        println!("Gradient norm: {:.6e} (Hartree/bohr)", norm);
    }
}

pub(super) fn print_gradient_summary(result: &GradientResult) {
    print_energy_summary(&result.energy);
    let norm = (result
        .gradient
        .iter()
        .map(|value| value * value)
        .sum::<Real>())
    .sqrt();
    println!("Gradient norm: {:.6e} (Hartree/bohr)", norm);
}

pub(super) fn write_energy_output(path: &PathBuf, result: &EnergyResult) -> Result<()> {
    let output = format!(
        "total_energy_ha={:.16}\nscf_energy_ha={:.16}\nclassical_energy_ha={:.16}\nconverged={}\niterations={}\n",
        result.total,
        result.electronic,
        result.pre_scf,
        result.convergence.converged,
        result.convergence.iterations,
    );
    std::fs::write(path, output)
        .with_context(|| format!("failed to write energy output to {}", path.display()))
}

#[cfg(feature = "json-output")]
pub(super) fn write_json(path: &PathBuf, result: &RunOutput) -> Result<()> {
    let mut payload = serde_json::Map::new();
    payload.insert("version".to_string(), json!(env!("CARGO_PKG_VERSION")));
    payload.insert("energy".to_string(), json!(result.energy().total));
    if let Some(virial) = result.virial() {
        payload.insert("virial".to_string(), json!(flatten_array2(virial)));
    }
    if let Some(gradient) = result.gradient() {
        payload.insert("gradient".to_string(), json!(flatten_array2(gradient)));
    }
    let content =
        serde_json::to_string_pretty(&payload).context("failed to serialize run JSON output")?;
    std::fs::write(path, format!("{content}\n"))
        .with_context(|| format!("failed to write JSON run output to {}", path.display()))
}

pub(super) fn write_tagged(path: &PathBuf, result: &RunOutput) -> Result<()> {
    let file = std::fs::File::create(path)
        .with_context(|| format!("failed to create tagged run output {}", path.display()))?;
    let mut writer = BufWriter::new(file);
    write_tagged_scalar(&mut writer, "energy", result.energy().total)?;
    if let Some(gradient) = result.gradient() {
        write_tagged_matrix(&mut writer, "gradient", gradient)?;
    }
    if let Some(virial) = result.virial() {
        write_tagged_matrix(&mut writer, "virial", virial)?;
    }
    writer
        .flush()
        .with_context(|| format!("failed to flush tagged run output {}", path.display()))
}

pub(super) fn write_tagged_scalar<W: Write>(writer: &mut W, name: &str, value: Real) -> Result<()> {
    writeln!(writer, "{name: <19}:real:0").context("failed to write tagged scalar header")?;
    writeln!(writer, "{value:24.16E}").context("failed to write tagged scalar value")?;
    Ok(())
}

pub(super) fn write_tagged_matrix<W: Write>(
    writer: &mut W,
    name: &str,
    matrix: &Array2<Real>,
) -> Result<()> {
    writeln!(
        writer,
        "{name: <19}:real:2:{},{}",
        matrix.nrows(),
        matrix.ncols()
    )
    .context("failed to write tagged matrix header")?;
    for value in matrix.iter() {
        writeln!(writer, "{value:24.16E}").context("failed to write tagged matrix value")?;
    }
    Ok(())
}

#[cfg(feature = "json-output")]
pub(super) fn flatten_array2(matrix: &Array2<Real>) -> Vec<Real> {
    matrix.iter().copied().collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OrbitalSelector {
    OneBased(usize),
    HomoOffset(usize),
    LumoOffset(usize),
}

impl OrbitalSelector {
    pub(super) fn resolve(self, wavefunction: &ElectronicState, spin: usize) -> Result<usize> {
        let occupations = wavefunction
            .focc
            .get(spin)
            .ok_or_else(|| anyhow!("orbital selector spin channel {spin} is out of range"))?;
        let orbitals = wavefunction
            .coeff
            .get(spin)
            .or_else(|| wavefunction.coeff.first())
            .map(|coefficients| coefficients.ncols())
            .ok_or_else(|| anyhow!("orbital selector requires MO coefficients"))?;
        match self {
            Self::OneBased(index) => {
                let index = index
                    .checked_sub(1)
                    .ok_or_else(|| anyhow!("orbital indices are one-based and must be positive"))?;
                (index < orbitals).then_some(index).ok_or_else(|| {
                    anyhow!("orbital index {} exceeds {orbitals} orbitals", index + 1)
                })
            }
            Self::HomoOffset(_) | Self::LumoOffset(_) => {
                let homo = occupations
                    .iter()
                    .take(orbitals)
                    .rposition(|occupation| *occupation > 0.5)
                    .ok_or_else(|| anyhow!("cannot resolve HOMO from empty occupations"))?;
                let index = match self {
                    Self::HomoOffset(offset) => homo.checked_sub(offset),
                    Self::LumoOffset(offset) => homo.checked_add(1 + offset),
                    Self::OneBased(_) => unreachable!(),
                }
                .filter(|index| *index < orbitals)
                .ok_or_else(|| anyhow!("orbital frontier selector is out of range"))?;
                Ok(index)
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct OrbitalCubeSpec {
    pub(super) spin: usize,
    pub(super) selector: OrbitalSelector,
    pub(super) path: PathBuf,
}

pub(super) fn parse_orbital_cube_spec(spec: &str) -> Result<OrbitalCubeSpec> {
    let mut fields = spec.splitn(3, ':');
    let spin = match fields
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "alpha" | "a" | "0" => 0,
        "beta" | "b" | "1" => 1,
        value => {
            return Err(anyhow!(
                "invalid orbital-cube spin '{value}'; use alpha or beta"
            ))
        }
    };
    let selector_text = fields
        .next()
        .ok_or_else(|| anyhow!("orbital cube requires SPIN:SELECTOR:FILE"))?
        .trim()
        .to_ascii_lowercase();
    let path = fields
        .next()
        .filter(|path| !path.trim().is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| anyhow!("orbital cube requires a non-empty output path"))?;
    let selector = if selector_text == "homo" {
        OrbitalSelector::HomoOffset(0)
    } else if selector_text == "lumo" {
        OrbitalSelector::LumoOffset(0)
    } else if let Some(offset) = selector_text.strip_prefix("homo-") {
        OrbitalSelector::HomoOffset(
            offset
                .parse()
                .map_err(|error| anyhow!("invalid HOMO offset '{offset}': {error}"))?,
        )
    } else if let Some(offset) = selector_text.strip_prefix("lumo+") {
        OrbitalSelector::LumoOffset(
            offset
                .parse()
                .map_err(|error| anyhow!("invalid LUMO offset '{offset}': {error}"))?,
        )
    } else {
        OrbitalSelector::OneBased(
            selector_text
                .parse()
                .map_err(|error| anyhow!("invalid orbital selector '{selector_text}': {error}"))?,
        )
    };
    Ok(OrbitalCubeSpec {
        spin,
        selector,
        path,
    })
}

pub(super) fn print_hessian_summary(hessian: &Array2<Real>) {
    let max_abs = hessian.iter().fold(
        0.0_f64,
        |acc: Real, value| if value.abs() > acc { value.abs() } else { acc },
    );
    println!(
        "Computed Hessian: {} x {}",
        hessian.nrows(),
        hessian.ncols()
    );
    println!("Max |Hessian| = {max_abs:.6e} Ha/bohr^2");
}

pub(super) fn dump_matrix_text(path: &PathBuf, matrix: &Array2<Real>) -> Result<()> {
    let mut output = String::new();
    output.push_str(&format!(
        "# Hessian (Hartree/bohr^2) {} x {}\n",
        matrix.nrows(),
        matrix.ncols()
    ));
    for row in matrix.rows() {
        for value in row {
            output.push_str(&format!("{:18.10} ", value));
        }
        output.push('\n');
    }
    std::fs::write(path, output)
        .with_context(|| format!("failed to write Hessian output to {}", path.display()))?;
    println!("Saved Hessian to {}", path.display());
    Ok(())
}

pub(super) fn write_xyz_frame(
    writer: &mut BufWriter<std::fs::File>,
    structure: &Structure,
    time_fs: Real,
    energy: Real,
) -> Result<()> {
    const BOHR_TO_ANGSTROM: Real = 0.529_177_210_92;
    writeln!(writer, "{}", structure.natoms)?;
    writeln!(
        writer,
        "tb.rs MD step t={} fs E={:+.10} Ha",
        time_fs, energy
    )?;
    for (element, pos) in structure.elements.iter().zip(structure.positions.iter()) {
        writeln!(
            writer,
            "{:<2} {:>20.12} {:>20.12} {:>20.12}",
            element.symbol(),
            pos.x * BOHR_TO_ANGSTROM,
            pos.y * BOHR_TO_ANGSTROM,
            pos.z * BOHR_TO_ANGSTROM
        )?;
    }
    writer.flush()?;
    Ok(())
}
