use crate::{Atoms, Error, RegularGrid, Result};
use mctc::env::Real;

#[derive(Debug, Clone, PartialEq)]
pub struct HirshfeldAnalysis {
    pub populations: Vec<Real>,
    pub charges: Vec<Real>,
    pub stockholder_weights: Vec<RegularGrid>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HirshfeldIReferences {
    pub neutral: Vec<RegularGrid>,
    pub cation: Vec<RegularGrid>,
    pub anion: Vec<RegularGrid>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HirshfeldISettings {
    pub max_iterations: usize,
    pub charge_tolerance: Real,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HirshfeldIAnalysis {
    pub analysis: HirshfeldAnalysis,
    pub iterations: usize,
    pub converged: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MbisAnalysis {
    pub atom_populations: Vec<Real>,
    pub atom_charges: Vec<Real>,
    pub shell_populations: Vec<Vec<Real>>,
    pub shell_widths_bohr: Vec<Vec<Real>>,
    pub shell_weights: Vec<Vec<RegularGrid>>,
    pub iterations: usize,
    pub converged: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MbisSettings {
    pub max_iterations: usize,
    pub population_tolerance: Real,
    pub width_tolerance: Real,
    pub initial_width_bohr: Real,
    pub min_width_bohr: Real,
}

impl Default for MbisSettings {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            population_tolerance: 1.0e-6,
            width_tolerance: 1.0e-6,
            initial_width_bohr: 1.0,
            min_width_bohr: 1.0e-4,
        }
    }
}

impl Default for HirshfeldISettings {
    fn default() -> Self {
        Self {
            max_iterations: 50,
            charge_tolerance: 1.0e-6,
        }
    }
}

impl HirshfeldAnalysis {
    pub fn populations_from_reference_densities(
        atoms: &Atoms,
        molecular_density: &RegularGrid,
        atomic_reference_densities: &[RegularGrid],
    ) -> Result<(Vec<Real>, Vec<Real>)> {
        if atomic_reference_densities.len() != atoms.len() {
            return Err(Error::InvalidInput(format!(
                "Hirshfeld reference density count {} does not match atom count {}",
                atomic_reference_densities.len(),
                atoms.len()
            )));
        }
        let populations =
            stockholder_populations_only(molecular_density, atomic_reference_densities)?;
        let charges = charges_from_populations(atoms, &populations);
        Ok((populations, charges))
    }

    pub fn from_reference_densities(
        atoms: &Atoms,
        molecular_density: &RegularGrid,
        atomic_reference_densities: &[RegularGrid],
    ) -> Result<Self> {
        if atomic_reference_densities.len() != atoms.len() {
            return Err(Error::InvalidInput(format!(
                "Hirshfeld reference density count {} does not match atom count {}",
                atomic_reference_densities.len(),
                atoms.len()
            )));
        }
        let (populations, stockholder_weights) =
            stockholder_populations(molecular_density, atomic_reference_densities)?;
        let charges = charges_from_populations(atoms, &populations);
        Ok(Self {
            populations,
            charges,
            stockholder_weights,
        })
    }
}

impl HirshfeldIReferences {
    pub fn new(
        neutral: Vec<RegularGrid>,
        cation: Vec<RegularGrid>,
        anion: Vec<RegularGrid>,
    ) -> Result<Self> {
        if neutral.is_empty() || cation.len() != neutral.len() || anion.len() != neutral.len() {
            return Err(Error::InvalidInput(
                "Hirshfeld-I references require matching non-empty neutral/cation/anion grids"
                    .to_string(),
            ));
        }
        for index in 0..neutral.len() {
            neutral[index].ensure_compatible(&cation[index])?;
            neutral[index].ensure_compatible(&anion[index])?;
        }
        Ok(Self {
            neutral,
            cation,
            anion,
        })
    }

    fn interpolate(&self, charges: &[Real]) -> Result<Vec<RegularGrid>> {
        if charges.len() != self.neutral.len() {
            return Err(Error::InvalidInput(format!(
                "Hirshfeld-I charge count {} does not match reference count {}",
                charges.len(),
                self.neutral.len()
            )));
        }
        let mut grids = Vec::with_capacity(charges.len());
        for (index, &charge) in charges.iter().enumerate() {
            if !charge.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "Hirshfeld-I charge {index} is not finite: {charge}"
                )));
            }
            let q = charge.clamp(-1.0, 1.0);
            let grid = if q >= 0.0 {
                blend_grids(&self.neutral[index], &self.cation[index], q)?
            } else {
                blend_grids(&self.neutral[index], &self.anion[index], -q)?
            };
            grids.push(grid);
        }
        Ok(grids)
    }
}

impl HirshfeldIAnalysis {
    pub fn run(
        atoms: &Atoms,
        molecular_density: &RegularGrid,
        references: &HirshfeldIReferences,
        settings: HirshfeldISettings,
    ) -> Result<Self> {
        if settings.max_iterations == 0
            || settings.charge_tolerance <= 0.0
            || !settings.charge_tolerance.is_finite()
        {
            return Err(Error::InvalidInput(
                "Hirshfeld-I settings require positive max_iterations and charge_tolerance"
                    .to_string(),
            ));
        }
        if references.neutral.len() != atoms.len() {
            return Err(Error::InvalidInput(format!(
                "Hirshfeld-I reference count {} does not match atom count {}",
                references.neutral.len(),
                atoms.len()
            )));
        }

        let mut reference_grids = references.neutral.clone();
        let mut previous_charges: Option<Vec<Real>> = None;
        let mut last = None;
        for iteration in 1..=settings.max_iterations {
            let analysis = HirshfeldAnalysis::from_reference_densities(
                atoms,
                molecular_density,
                &reference_grids,
            )?;
            if let Some(previous) = previous_charges.as_ref() {
                let delta = max_abs_delta(previous, &analysis.charges);
                if delta <= settings.charge_tolerance {
                    return Ok(Self {
                        analysis,
                        iterations: iteration,
                        converged: true,
                    });
                }
            }

            let next_references = references.interpolate(&analysis.charges)?;
            if grids_equal(&reference_grids, &next_references) {
                return Ok(Self {
                    analysis,
                    iterations: iteration,
                    converged: true,
                });
            }
            previous_charges = Some(analysis.charges.clone());
            reference_grids = next_references;
            last = Some(analysis);
        }

        Ok(Self {
            analysis: last.ok_or_else(|| {
                Error::InvalidInput("Hirshfeld-I did not perform any iterations".to_string())
            })?,
            iterations: settings.max_iterations,
            converged: false,
        })
    }
}

impl MbisAnalysis {
    pub fn from_shell_reference_densities(
        atoms: &Atoms,
        molecular_density: &RegularGrid,
        shell_reference_densities: &[Vec<RegularGrid>],
    ) -> Result<Self> {
        if shell_reference_densities.len() != atoms.len() {
            return Err(Error::InvalidInput(format!(
                "MBIS shell reference atom count {} does not match atom count {}",
                shell_reference_densities.len(),
                atoms.len()
            )));
        }
        let mut flat_refs = Vec::new();
        let mut shell_counts = Vec::with_capacity(shell_reference_densities.len());
        for (atom, shells) in shell_reference_densities.iter().enumerate() {
            if shells.is_empty() {
                return Err(Error::InvalidInput(format!(
                    "MBIS atom {atom} has no shell reference densities"
                )));
            }
            shell_counts.push(shells.len());
            flat_refs.extend(shells.iter().cloned());
        }
        let (flat_populations, flat_weights) =
            stockholder_populations(molecular_density, &flat_refs)?;

        let mut shell_populations = Vec::with_capacity(atoms.len());
        let mut shell_weights = Vec::with_capacity(atoms.len());
        let mut atom_populations = vec![0.0; atoms.len()];
        let mut offset = 0;
        for (atom, &count) in shell_counts.iter().enumerate() {
            let populations = flat_populations[offset..offset + count].to_vec();
            atom_populations[atom] = populations.iter().sum();
            shell_populations.push(populations);
            shell_weights.push(flat_weights[offset..offset + count].to_vec());
            offset += count;
        }
        let atom_charges = charges_from_populations(atoms, &atom_populations);

        Ok(Self {
            atom_populations,
            atom_charges,
            shell_populations,
            shell_widths_bohr: shell_counts.iter().map(|&count| vec![0.0; count]).collect(),
            shell_weights,
            iterations: 1,
            converged: true,
        })
    }

    pub fn run_slater_model(
        atoms: &Atoms,
        molecular_density: &RegularGrid,
        shell_counts: &[usize],
        settings: MbisSettings,
    ) -> Result<Self> {
        run_slater_model_impl(atoms, molecular_density, shell_counts, settings, true)
    }

    pub fn run_slater_model_populations(
        atoms: &Atoms,
        molecular_density: &RegularGrid,
        shell_counts: &[usize],
        settings: MbisSettings,
    ) -> Result<Self> {
        run_slater_model_impl(atoms, molecular_density, shell_counts, settings, false)
    }
}

fn run_slater_model_impl(
    atoms: &Atoms,
    molecular_density: &RegularGrid,
    shell_counts: &[usize],
    settings: MbisSettings,
    store_weights: bool,
) -> Result<MbisAnalysis> {
    validate_mbis_settings(settings)?;
    validate_nonnegative_density("MBIS molecular density", molecular_density.values())?;
    if shell_counts.len() != atoms.len() {
        return Err(Error::InvalidInput(format!(
            "MBIS shell-count atom count {} does not match atom count {}",
            shell_counts.len(),
            atoms.len()
        )));
    }
    if let Some((atom, _)) = shell_counts
        .iter()
        .enumerate()
        .find(|(_, count)| **count == 0)
    {
        return Err(Error::InvalidInput(format!(
            "MBIS atom {atom} must have at least one shell"
        )));
    }

    let atom_numbers = atoms.numbers();
    let mut shell_populations = atom_numbers
        .iter()
        .zip(shell_counts.iter())
        .map(|(&number, &count)| vec![Real::from(number) / count as Real; count])
        .collect::<Vec<_>>();
    let mut shell_widths_bohr = shell_counts
        .iter()
        .map(|&count| vec![settings.initial_width_bohr; count])
        .collect::<Vec<_>>();

    let mut iterations = 0;
    let mut converged = false;
    for iteration in 1..=settings.max_iterations {
        let step = mbis_slater_step(
            atoms,
            molecular_density,
            shell_counts,
            &shell_populations,
            &shell_widths_bohr,
            settings.min_width_bohr,
            false,
        )?;
        let population_delta = max_abs_delta_nested(&shell_populations, &step.shell_populations);
        let width_delta = max_abs_delta_nested(&shell_widths_bohr, &step.shell_widths_bohr);
        shell_populations = step.shell_populations;
        shell_widths_bohr = step.shell_widths_bohr;
        iterations = iteration;
        if population_delta <= settings.population_tolerance
            && width_delta <= settings.width_tolerance
        {
            converged = true;
            break;
        }
    }

    let shell_weights = if store_weights {
        let final_step = mbis_slater_step(
            atoms,
            molecular_density,
            shell_counts,
            &shell_populations,
            &shell_widths_bohr,
            settings.min_width_bohr,
            true,
        )?;
        final_step.shell_weights
    } else {
        Vec::new()
    };
    let atom_populations = shell_populations
        .iter()
        .map(|shells| shells.iter().sum())
        .collect::<Vec<_>>();
    let atom_charges = charges_from_populations(atoms, &atom_populations);

    Ok(MbisAnalysis {
        atom_populations,
        atom_charges,
        shell_populations,
        shell_widths_bohr,
        shell_weights,
        iterations,
        converged,
    })
}

struct MbisSlaterStep {
    shell_populations: Vec<Vec<Real>>,
    shell_widths_bohr: Vec<Vec<Real>>,
    shell_weights: Vec<Vec<RegularGrid>>,
}

fn validate_mbis_settings(settings: MbisSettings) -> Result<()> {
    if settings.max_iterations == 0
        || settings.population_tolerance <= 0.0
        || settings.width_tolerance <= 0.0
        || settings.initial_width_bohr <= 0.0
        || settings.min_width_bohr <= 0.0
        || !settings.population_tolerance.is_finite()
        || !settings.width_tolerance.is_finite()
        || !settings.initial_width_bohr.is_finite()
        || !settings.min_width_bohr.is_finite()
    {
        return Err(Error::InvalidInput(
            "MBIS settings require positive finite tolerances and shell widths".to_string(),
        ));
    }
    Ok(())
}

fn validate_nonnegative_density(label: &str, values: &[Real]) -> Result<()> {
    for (index, &value) in values.iter().enumerate() {
        if value < -1.0e-12 {
            return Err(Error::InvalidInput(format!(
                "{label} contains a negative value at index {index}: {value}"
            )));
        }
    }
    Ok(())
}

fn mbis_slater_step(
    atoms: &Atoms,
    molecular_density: &RegularGrid,
    shell_counts: &[usize],
    shell_populations: &[Vec<Real>],
    shell_widths_bohr: &[Vec<Real>],
    min_width_bohr: Real,
    store_weights: bool,
) -> Result<MbisSlaterStep> {
    let mut new_populations = shell_counts
        .iter()
        .map(|&count| vec![0.0; count])
        .collect::<Vec<_>>();
    let mut radial_moments = shell_counts
        .iter()
        .map(|&count| vec![0.0; count])
        .collect::<Vec<_>>();
    let mut weight_values = store_weights.then(|| {
        shell_counts
            .iter()
            .map(|&count| vec![vec![0.0; molecular_density.len()]; count])
            .collect::<Vec<_>>()
    });
    let shell_offsets = shell_offsets(shell_counts);
    let mut reference_values = vec![0.0; shell_counts.iter().sum()];
    let voxel = molecular_density.voxel_volume();

    for grid_index in 0..molecular_density.len() {
        let point = molecular_density.point_flat(grid_index)?;
        let mut promolecular = 0.0;
        for atom in 0..atoms.len() {
            let position = atoms.positions()[atom];
            let distance = distance(point, [position.x, position.y, position.z]);
            for shell in 0..shell_counts[atom] {
                let flat = shell_offsets[atom] + shell;
                let population = shell_populations[atom][shell].max(0.0);
                let width = shell_widths_bohr[atom][shell].max(min_width_bohr);
                let value = population * normalized_slater_density(distance, width);
                reference_values[flat] = value;
                promolecular += value;
            }
        }
        if promolecular <= 1.0e-300 {
            continue;
        }

        let rho = molecular_density.values()[grid_index].max(0.0);
        for atom in 0..atoms.len() {
            let position = atoms.positions()[atom];
            let point_distance = distance(point, [position.x, position.y, position.z]);
            for shell in 0..shell_counts[atom] {
                let flat = shell_offsets[atom] + shell;
                let weight = reference_values[flat] / promolecular;
                if let Some(weight_values) = weight_values.as_mut() {
                    weight_values[atom][shell][grid_index] = weight;
                }
                let contribution = weight * rho * voxel;
                new_populations[atom][shell] += contribution;
                radial_moments[atom][shell] += contribution * point_distance;
            }
        }
    }

    let mut new_widths = shell_counts
        .iter()
        .map(|&count| vec![min_width_bohr; count])
        .collect::<Vec<_>>();
    for atom in 0..atoms.len() {
        for shell in 0..shell_counts[atom] {
            let population = new_populations[atom][shell];
            if population > 1.0e-30 {
                new_widths[atom][shell] =
                    (radial_moments[atom][shell] / (3.0 * population)).max(min_width_bohr);
            }
        }
    }

    let mut shell_weights = Vec::new();
    if let Some(weight_values) = weight_values {
        shell_weights.reserve(atoms.len());
        for atom_values in weight_values {
            let mut atom_weights = Vec::with_capacity(atom_values.len());
            for values in atom_values {
                atom_weights.push(RegularGrid::new(
                    molecular_density.origin(),
                    molecular_density.axes(),
                    molecular_density.shape(),
                    values,
                )?);
            }
            shell_weights.push(atom_weights);
        }
    }

    Ok(MbisSlaterStep {
        shell_populations: new_populations,
        shell_widths_bohr: new_widths,
        shell_weights,
    })
}

fn normalized_slater_density(radius: Real, width: Real) -> Real {
    (-radius / width).exp() / (8.0 * std::f64::consts::PI * width.powi(3))
}

fn shell_offsets(shell_counts: &[usize]) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(shell_counts.len());
    let mut offset = 0;
    for &count in shell_counts {
        offsets.push(offset);
        offset += count;
    }
    offsets
}

fn distance(point: [Real; 3], position: [Real; 3]) -> Real {
    let dx = point[0] - position[0];
    let dy = point[1] - position[1];
    let dz = point[2] - position[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn stockholder_populations(
    molecular_density: &RegularGrid,
    reference_densities: &[RegularGrid],
) -> Result<(Vec<Real>, Vec<RegularGrid>)> {
    validate_stockholder_inputs(molecular_density, reference_densities)?;

    let nrefs = reference_densities.len();
    let ngrid = molecular_density.len();
    let mut populations = vec![0.0; nrefs];
    let mut weights = vec![vec![0.0; ngrid]; nrefs];
    let voxel = molecular_density.voxel_volume();

    for index in 0..ngrid {
        let promolecular = reference_densities
            .iter()
            .map(|reference| reference.values()[index].max(0.0))
            .sum::<Real>();
        if promolecular <= 1.0e-30 {
            continue;
        }
        let rho = molecular_density.values()[index];
        for (iref, reference) in reference_densities.iter().enumerate() {
            let weight = reference.values()[index].max(0.0) / promolecular;
            weights[iref][index] = weight;
            populations[iref] += weight * rho * voxel;
        }
    }

    let mut weight_grids = Vec::with_capacity(nrefs);
    for values in weights {
        weight_grids.push(RegularGrid::new(
            molecular_density.origin(),
            molecular_density.axes(),
            molecular_density.shape(),
            values,
        )?);
    }
    Ok((populations, weight_grids))
}

fn stockholder_populations_only(
    molecular_density: &RegularGrid,
    reference_densities: &[RegularGrid],
) -> Result<Vec<Real>> {
    validate_stockholder_inputs(molecular_density, reference_densities)?;

    let nrefs = reference_densities.len();
    let ngrid = molecular_density.len();
    let mut populations = vec![0.0; nrefs];
    let voxel = molecular_density.voxel_volume();

    for index in 0..ngrid {
        let promolecular = reference_densities
            .iter()
            .map(|reference| reference.values()[index].max(0.0))
            .sum::<Real>();
        if promolecular <= 1.0e-30 {
            continue;
        }
        let rho = molecular_density.values()[index];
        for (iref, reference) in reference_densities.iter().enumerate() {
            let weight = reference.values()[index].max(0.0) / promolecular;
            populations[iref] += weight * rho * voxel;
        }
    }
    Ok(populations)
}

fn validate_stockholder_inputs(
    molecular_density: &RegularGrid,
    reference_densities: &[RegularGrid],
) -> Result<()> {
    if reference_densities.is_empty() {
        return Err(Error::InvalidInput(
            "stockholder analysis requires at least one reference density".to_string(),
        ));
    }
    for reference in reference_densities {
        molecular_density.ensure_compatible(reference)?;
    }
    Ok(())
}

fn charges_from_populations(atoms: &Atoms, populations: &[Real]) -> Vec<Real> {
    atoms
        .numbers()
        .iter()
        .zip(populations.iter())
        .map(|(number, population)| Real::from(*number) - population)
        .collect()
}

fn blend_grids(neutral: &RegularGrid, charged: &RegularGrid, amount: Real) -> Result<RegularGrid> {
    neutral.ensure_compatible(charged)?;
    let keep = 1.0 - amount;
    let values = neutral
        .values()
        .iter()
        .zip(charged.values().iter())
        .map(|(neutral, charged)| keep * neutral + amount * charged)
        .collect();
    RegularGrid::new(neutral.origin(), neutral.axes(), neutral.shape(), values)
}

fn max_abs_delta(left: &[Real], right: &[Real]) -> Real {
    left.iter()
        .zip(right.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, Real::max)
}

fn max_abs_delta_nested(left: &[Vec<Real>], right: &[Vec<Real>]) -> Real {
    left.iter()
        .zip(right.iter())
        .map(|(left, right)| max_abs_delta(left, right))
        .fold(0.0, Real::max)
}

fn grids_equal(left: &[RegularGrid], right: &[RegularGrid]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right.iter())
            .all(|(left, right)| left == right)
}
