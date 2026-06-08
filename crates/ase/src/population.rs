use crate::electronic::ProjectionLabel;
use crate::{Atoms, Error, Result};
use mctc::env::Real;
use ndarray::{linalg::general_mat_mul, s, Array2, Array3, ArrayView1};
use tblite::wavefunction::Wavefunction;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrbitalCompositionMethod {
    Mulliken,
    SquaredCoefficients,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PopulationAnalysis {
    atomic_electrons: Vec<Real>,
    atomic_charges: Vec<Real>,
    shell_electrons: Vec<Real>,
    overlap_population: Array2<Real>,
    mayer_bond_orders: Array2<Real>,
}

pub type MullikenPopulation = PopulationAnalysis;

#[derive(Debug, Clone, PartialEq)]
pub struct OrbitalComposition {
    method: OrbitalCompositionMethod,
    labels: Vec<ProjectionLabel>,
    // Shape is (spin, orbital, projection component). Current tb.rs
    // wavefunctions are Gamma-only, so no k-point axis is present here.
    weights: Array3<Real>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MappingKind {
    Atom,
    Shell,
}

impl PopulationAnalysis {
    pub fn mulliken(atoms: &Atoms, wfn: &Wavefunction, overlap: &Array2<Real>) -> Result<Self> {
        let natoms = atoms.len();
        validate_square_matrix("overlap", overlap)?;
        let densities = density_channels(wfn, overlap.dim())?;
        let nao = overlap.nrows();
        validate_mapping("AO-to-atom", &wfn.ao_to_atom, nao)?;
        validate_mapping("AO-to-shell", &wfn.ao_to_shell, nao)?;

        let nshells = component_count(&wfn.ao_to_shell)?;
        let (atomic_electrons, shell_electrons, overlap_population, mayer_bond_orders) =
            accumulate_population_matrices(
                densities,
                overlap,
                &wfn.ao_to_atom,
                &wfn.ao_to_shell,
                natoms,
                nshells,
            );

        let numbers = atoms.numbers();
        let atomic_charges = atomic_electrons
            .iter()
            .zip(numbers.iter())
            .map(|(electrons, number)| Real::from(*number) - electrons)
            .collect();

        Ok(Self {
            atomic_electrons,
            atomic_charges,
            shell_electrons,
            overlap_population,
            mayer_bond_orders,
        })
    }

    pub fn atomic_electrons(&self) -> &[Real] {
        &self.atomic_electrons
    }

    pub fn atomic_charges(&self) -> &[Real] {
        &self.atomic_charges
    }

    pub fn shell_electrons(&self) -> &[Real] {
        &self.shell_electrons
    }

    pub fn overlap_population(&self) -> &Array2<Real> {
        &self.overlap_population
    }

    pub fn mayer_bond_orders(&self) -> &Array2<Real> {
        &self.mayer_bond_orders
    }
}

impl OrbitalComposition {
    pub fn from_wavefunction_atoms(
        wfn: &Wavefunction,
        overlap: &Array2<Real>,
        method: OrbitalCompositionMethod,
    ) -> Result<Self> {
        Self::from_wavefunction(wfn, overlap, method, MappingKind::Atom)
    }

    pub fn from_wavefunction_shells(
        wfn: &Wavefunction,
        overlap: &Array2<Real>,
        method: OrbitalCompositionMethod,
    ) -> Result<Self> {
        Self::from_wavefunction(wfn, overlap, method, MappingKind::Shell)
    }

    fn from_wavefunction(
        wfn: &Wavefunction,
        overlap: &Array2<Real>,
        method: OrbitalCompositionMethod,
        kind: MappingKind,
    ) -> Result<Self> {
        validate_square_matrix("overlap", overlap)?;
        let mapping = mapping_for(wfn, kind)?;
        let nao = overlap.nrows();
        validate_mapping(mapping_name(kind), mapping, nao)?;
        let ncomponents = component_count(mapping)?;
        let nspins = wfn.coeff.len();
        if nspins == 0 {
            return Err(Error::MissingProperty(
                "wavefunction coefficients".to_string(),
            ));
        }
        let norbitals = wfn.coeff[0].ncols();
        if norbitals == 0 {
            return Err(Error::MissingProperty("wavefunction orbitals".to_string()));
        }

        let mut weights = Array3::<Real>::zeros((nspins, norbitals, ncomponents));
        let mut scratch = vec![0.0; ncomponents];
        let mut overlap_coeff = (method == OrbitalCompositionMethod::Mulliken)
            .then(|| Array2::<Real>::zeros((nao, norbitals)));
        for (spin, coeff) in wfn.coeff.iter().enumerate() {
            if coeff.nrows() != nao || coeff.ncols() != norbitals {
                return Err(Error::InvalidInput(format!(
                    "coefficient shape mismatch for spin {spin}: got ({}, {}), expected ({nao}, {norbitals})",
                    coeff.nrows(),
                    coeff.ncols()
                )));
            }

            if let Some(overlap_coeff) = overlap_coeff.as_mut() {
                general_mat_mul(1.0, overlap, coeff, 0.0, overlap_coeff);
            }
            for orbital in 0..norbitals {
                scratch.fill(0.0);
                match method {
                    OrbitalCompositionMethod::Mulliken => {
                        let overlap_coeff = overlap_coeff
                            .as_ref()
                            .expect("Mulliken composition allocated S*C scratch");
                        for mu in 0..nao {
                            scratch[mapping[mu]] +=
                                coeff[[mu, orbital]] * overlap_coeff[[mu, orbital]];
                        }
                    }
                    OrbitalCompositionMethod::SquaredCoefficients => {
                        for mu in 0..nao {
                            let c = coeff[[mu, orbital]];
                            scratch[mapping[mu]] += c * c;
                        }
                    }
                }
                normalize_projection(&mut scratch);
                for component in 0..ncomponents {
                    weights[[spin, orbital, component]] = scratch[component];
                }
            }
        }

        Ok(Self {
            method,
            labels: labels_for(kind, ncomponents),
            weights,
        })
    }

    pub fn method(&self) -> OrbitalCompositionMethod {
        self.method
    }

    pub fn labels(&self) -> &[ProjectionLabel] {
        &self.labels
    }

    pub fn weights(&self) -> &Array3<Real> {
        &self.weights
    }

    pub fn nspins(&self) -> usize {
        self.weights.shape()[0]
    }

    pub fn norbitals(&self) -> usize {
        self.weights.shape()[1]
    }

    pub fn ncomponents(&self) -> usize {
        self.weights.shape()[2]
    }

    pub fn weight(&self, spin: usize, orbital: usize, component: usize) -> Result<Real> {
        self.weights
            .get((spin, orbital, component))
            .copied()
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "orbital composition index out of bounds: spin={spin}, orbital={orbital}, component={component}"
                ))
            })
    }

    pub fn orbital_weights(&self, spin: usize, orbital: usize) -> Result<ArrayView1<'_, Real>> {
        if spin >= self.nspins() || orbital >= self.norbitals() {
            return Err(Error::InvalidInput(format!(
                "orbital composition index out of bounds: spin={spin}, orbital={orbital}"
            )));
        }
        Ok(self.weights.slice(s![spin, orbital, ..]))
    }
}

fn density_channels(wfn: &Wavefunction, expected_dim: (usize, usize)) -> Result<&[Array2<Real>]> {
    let first = wfn
        .density
        .first()
        .ok_or_else(|| Error::MissingProperty("wavefunction density".to_string()))?;
    validate_square_matrix("density channel 0", first)?;
    if first.dim() != expected_dim {
        return Err(Error::InvalidInput(format!(
            "density/overlap shape mismatch: density {:?}, overlap {:?}",
            first.dim(),
            expected_dim
        )));
    }
    for (spin, channel) in wfn.density.iter().enumerate() {
        if channel.dim() != expected_dim {
            return Err(Error::InvalidInput(format!(
                "density channel {spin} shape {:?} does not match overlap {:?}",
                channel.dim(),
                expected_dim
            )));
        }
    }
    Ok(&wfn.density)
}

fn accumulate_population_matrices(
    densities: &[Array2<Real>],
    overlap: &Array2<Real>,
    ao_to_atom: &[usize],
    ao_to_shell: &[usize],
    natoms: usize,
    nshells: usize,
) -> (Vec<Real>, Vec<Real>, Array2<Real>, Array2<Real>) {
    let nao = overlap.nrows();
    let mut atomic_electrons = vec![0.0; natoms];
    let mut shell_electrons = vec![0.0; nshells];
    let mut ordered = Array2::<Real>::zeros((natoms, natoms));
    let mut mayer_bond_orders = Array2::<Real>::zeros((natoms, natoms));
    let mut ps = Array2::<Real>::zeros((nao, nao));
    let mayer_scale = if densities.len() == 1 { 0.5 } else { 1.0 };

    for density in densities {
        general_mat_mul(1.0, density, overlap, 0.0, &mut ps);
        accumulate_mayer_from_ps(&ps, ao_to_atom, natoms, mayer_scale, &mut mayer_bond_orders);

        for mu in 0..nao {
            let atom_mu = ao_to_atom[mu];
            for nu in 0..nao {
                let value = density[[mu, nu]] * overlap[[mu, nu]];
                let atom_nu = ao_to_atom[nu];
                if atom_nu < natoms {
                    atomic_electrons[atom_nu] += value;
                }
                let shell_nu = ao_to_shell[nu];
                if shell_nu < nshells {
                    shell_electrons[shell_nu] += value;
                }
                if atom_mu < natoms && atom_nu < natoms {
                    ordered[[atom_mu, atom_nu]] += value;
                }
            }
        }
    }

    let mut population = ordered.clone();
    for atom_a in 0..natoms {
        for atom_b in atom_a + 1..natoms {
            let pair = ordered[[atom_a, atom_b]] + ordered[[atom_b, atom_a]];
            population[[atom_a, atom_b]] = pair;
            population[[atom_b, atom_a]] = pair;
        }
    }
    (
        atomic_electrons,
        shell_electrons,
        population,
        mayer_bond_orders,
    )
}

fn accumulate_mayer_from_ps(
    ps: &Array2<Real>,
    ao_to_atom: &[usize],
    natoms: usize,
    scale: Real,
    bond_orders: &mut Array2<Real>,
) {
    let nao = ps.nrows();
    for mu in 0..nao {
        let atom_mu = ao_to_atom[mu];
        if atom_mu >= natoms {
            continue;
        }
        for nu in 0..nao {
            let atom_nu = ao_to_atom[nu];
            if atom_nu >= natoms {
                continue;
            }
            bond_orders[[atom_mu, atom_nu]] += scale * ps[[mu, nu]] * ps[[nu, mu]];
        }
    }
}

fn validate_square_matrix(name: &str, matrix: &Array2<Real>) -> Result<()> {
    if matrix.nrows() == 0 || matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(format!(
            "{name} must be a non-empty square matrix, got {:?}",
            matrix.dim()
        )));
    }
    Ok(())
}

fn validate_mapping(name: &str, mapping: &[usize], nao: usize) -> Result<()> {
    if mapping.len() != nao {
        return Err(Error::InvalidInput(format!(
            "{name} length {} does not match AO count {nao}",
            mapping.len()
        )));
    }
    Ok(())
}

fn component_count(mapping: &[usize]) -> Result<usize> {
    mapping
        .iter()
        .copied()
        .max()
        .map(|value| value + 1)
        .ok_or_else(|| Error::MissingProperty("AO projection map".to_string()))
}

fn mapping_for(wfn: &Wavefunction, kind: MappingKind) -> Result<&[usize]> {
    let mapping = match kind {
        MappingKind::Atom => &wfn.ao_to_atom,
        MappingKind::Shell => &wfn.ao_to_shell,
    };
    if mapping.is_empty() {
        return Err(Error::MissingProperty(mapping_name(kind).to_string()));
    }
    Ok(mapping)
}

fn mapping_name(kind: MappingKind) -> &'static str {
    match kind {
        MappingKind::Atom => "AO-to-atom",
        MappingKind::Shell => "AO-to-shell",
    }
}

fn labels_for(kind: MappingKind, ncomponents: usize) -> Vec<ProjectionLabel> {
    (0..ncomponents)
        .map(|index| match kind {
            MappingKind::Atom => ProjectionLabel::Atom(index),
            MappingKind::Shell => ProjectionLabel::Shell(index),
        })
        .collect()
}

fn normalize_projection(values: &mut [Real]) {
    let sum: Real = values.iter().sum();
    if sum.abs() > 1.0e-14 {
        for value in values {
            *value /= sum;
        }
    }
}
