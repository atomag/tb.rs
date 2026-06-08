use crate::electronic::ProjectionLabel;
use crate::{Error, OrbitalComposition, PopulationAnalysis, Result};
use mctc::env::Real;
use ndarray::{Array2, Array3};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fragment {
    name: String,
    atoms: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FragmentAnalysis {
    fragments: Vec<Fragment>,
    fragment_electrons: Vec<Real>,
    fragment_charges: Vec<Real>,
    fragment_overlap_population: Array2<Real>,
    fragment_mayer_bond_orders: Array2<Real>,
}

impl Fragment {
    pub fn new<S, I>(name: S, atoms: I) -> Self
    where
        S: Into<String>,
        I: IntoIterator<Item = usize>,
    {
        let mut atoms = atoms.into_iter().collect::<Vec<_>>();
        atoms.sort_unstable();
        atoms.dedup();
        Self {
            name: name.into(),
            atoms,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn atoms(&self) -> &[usize] {
        &self.atoms
    }
}

impl FragmentAnalysis {
    pub fn from_population(
        population: &PopulationAnalysis,
        fragments: Vec<Fragment>,
    ) -> Result<Self> {
        validate_fragments(&fragments, population.atomic_electrons().len())?;
        let nfrags = fragments.len();
        let mut atom_to_fragment = vec![usize::MAX; population.atomic_electrons().len()];
        for (fragment_index, fragment) in fragments.iter().enumerate() {
            for &atom in &fragment.atoms {
                atom_to_fragment[atom] = fragment_index;
            }
        }

        let mut fragment_electrons = vec![0.0; nfrags];
        let mut fragment_charges = vec![0.0; nfrags];
        for (atom, &fragment) in atom_to_fragment.iter().enumerate() {
            if fragment == usize::MAX {
                continue;
            }
            fragment_electrons[fragment] += population.atomic_electrons()[atom];
            fragment_charges[fragment] += population.atomic_charges()[atom];
        }

        let fragment_overlap_population =
            group_atom_pair_matrix(population.overlap_population(), &atom_to_fragment, nfrags)?;
        let fragment_mayer_bond_orders =
            group_atom_pair_matrix(population.mayer_bond_orders(), &atom_to_fragment, nfrags)?;

        Ok(Self {
            fragments,
            fragment_electrons,
            fragment_charges,
            fragment_overlap_population,
            fragment_mayer_bond_orders,
        })
    }

    pub fn orbital_fragment_weights(
        composition: &OrbitalComposition,
        atom_to_fragment: &[usize],
    ) -> Result<Array3<Real>> {
        let nfrags = atom_to_fragment
            .iter()
            .copied()
            .max()
            .map(|value| value + 1)
            .ok_or_else(|| Error::InvalidInput("atom-to-fragment map is empty".to_string()))?;
        let mut weights =
            Array3::<Real>::zeros((composition.nspins(), composition.norbitals(), nfrags));
        for (component, label) in composition.labels().iter().enumerate() {
            let ProjectionLabel::Atom(atom) = *label else {
                return Err(Error::InvalidInput(
                    "orbital fragment weights require atom-projected composition".to_string(),
                ));
            };
            let Some(&fragment) = atom_to_fragment.get(atom) else {
                return Err(Error::InvalidInput(format!(
                    "atom-to-fragment map is missing atom {atom}"
                )));
            };
            for spin in 0..composition.nspins() {
                for orbital in 0..composition.norbitals() {
                    weights[[spin, orbital, fragment]] +=
                        composition.weights()[[spin, orbital, component]];
                }
            }
        }
        Ok(weights)
    }

    pub fn fragments(&self) -> &[Fragment] {
        &self.fragments
    }

    pub fn fragment_electrons(&self) -> &[Real] {
        &self.fragment_electrons
    }

    pub fn fragment_charges(&self) -> &[Real] {
        &self.fragment_charges
    }

    pub fn fragment_overlap_population(&self) -> &Array2<Real> {
        &self.fragment_overlap_population
    }

    pub fn fragment_mayer_bond_orders(&self) -> &Array2<Real> {
        &self.fragment_mayer_bond_orders
    }
}

fn validate_fragments(fragments: &[Fragment], natoms: usize) -> Result<()> {
    if fragments.is_empty() {
        return Err(Error::InvalidInput(
            "fragment analysis requires at least one fragment".to_string(),
        ));
    }
    let mut seen = vec![false; natoms];
    for fragment in fragments {
        if fragment.name.is_empty() {
            return Err(Error::InvalidInput(
                "fragment names must not be empty".to_string(),
            ));
        }
        if fragment.atoms.is_empty() {
            return Err(Error::InvalidInput(format!(
                "fragment '{}' does not contain any atoms",
                fragment.name
            )));
        }
        for &atom in &fragment.atoms {
            if atom >= natoms {
                return Err(Error::InvalidInput(format!(
                    "fragment '{}' atom index {atom} out of bounds for {natoms} atoms",
                    fragment.name
                )));
            }
            if seen[atom] {
                return Err(Error::InvalidInput(format!(
                    "atom {atom} appears in more than one fragment"
                )));
            }
            seen[atom] = true;
        }
    }
    Ok(())
}

fn group_atom_pair_matrix(
    matrix: &Array2<Real>,
    atom_to_fragment: &[usize],
    nfrags: usize,
) -> Result<Array2<Real>> {
    if matrix.dim() != (atom_to_fragment.len(), atom_to_fragment.len()) {
        return Err(Error::InvalidInput(format!(
            "atom pair matrix shape {:?} does not match atom count {}",
            matrix.dim(),
            atom_to_fragment.len()
        )));
    }
    let mut grouped = Array2::<Real>::zeros((nfrags, nfrags));
    for atom_i in 0..atom_to_fragment.len() {
        let frag_i = atom_to_fragment[atom_i];
        if frag_i == usize::MAX {
            continue;
        }
        for atom_j in 0..atom_to_fragment.len() {
            let frag_j = atom_to_fragment[atom_j];
            if frag_j == usize::MAX {
                continue;
            }
            grouped[[frag_i, frag_j]] += matrix[[atom_i, atom_j]];
        }
    }
    Ok(grouped)
}
