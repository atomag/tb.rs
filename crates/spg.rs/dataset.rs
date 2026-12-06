use crate::src::spglib::{spg_get_dataset_owned, SpglibDataset};
use core::ffi::c_char;
use core::fmt;

pub type Result<T> = core::result::Result<T, Error>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    EmptyCell,
    InvalidSymprec,
    MismatchedLengths { positions: usize, types: usize },
    TooManyAtoms { atoms: usize },
    InvalidDatasetCount { field: &'static str, value: i32 },
    MissingDatasetField { field: &'static str },
    SearchFailed,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyCell => write!(f, "cell must contain at least one atom"),
            Self::InvalidSymprec => write!(f, "symprec must be finite and positive"),
            Self::MismatchedLengths { positions, types } => write!(
                f,
                "positions/types length mismatch: {positions} positions, {types} types"
            ),
            Self::TooManyAtoms { atoms } => write!(f, "atom count {atoms} exceeds i32::MAX"),
            Self::InvalidDatasetCount { field, value } => {
                write!(f, "spglib returned negative {field} count: {value}")
            }
            Self::MissingDatasetField { field } => {
                write!(f, "spglib returned null {field} pointer")
            }
            Self::SearchFailed => write!(f, "spglib symmetry search failed"),
        }
    }
}

impl std::error::Error for Error {}

#[derive(Debug, Clone, PartialEq)]
pub struct CellInput {
    pub lattice: [[f64; 3]; 3],
    pub positions: Vec<[f64; 3]>,
    pub types: Vec<i32>,
}

pub struct Dataset {
    spacegroup_number: i32,
    hall_number: i32,
    international_symbol: String,
    hall_symbol: String,
    choice: String,
    transformation_matrix: [[f64; 3]; 3],
    origin_shift: [f64; 3],
    n_atoms: usize,
    wyckoffs: Vec<i32>,
    site_symmetry_symbols: Vec<String>,
    equivalent_atoms: Vec<i32>,
    crystallographic_orbits: Vec<i32>,
    primitive_lattice: [[f64; 3]; 3],
    mapping_to_primitive: Vec<i32>,
    n_operations: usize,
    rotations: Vec<[[i32; 3]; 3]>,
    translations: Vec<[f64; 3]>,
    n_std_atoms: usize,
    std_lattice: [[f64; 3]; 3],
    std_types: Vec<i32>,
    std_positions: Vec<[f64; 3]>,
    std_rotation_matrix: [[f64; 3]; 3],
    std_mapping_to_primitive: Vec<i32>,
    pointgroup_symbol: String,
}

impl Dataset {
    pub fn new(cell: &CellInput, symprec: f64) -> Result<Self> {
        validate_cell(cell, symprec)?;
        let raw = spg_get_dataset_owned(&cell.lattice, &cell.positions, &cell.types, symprec)
            .ok_or(Error::SearchFailed)?;
        Self::from_raw(raw)
    }

    pub fn spacegroup_number(&self) -> i32 {
        self.spacegroup_number
    }

    pub fn hall_number(&self) -> i32 {
        self.hall_number
    }

    pub fn international_symbol(&self) -> &str {
        &self.international_symbol
    }

    pub fn hall_symbol(&self) -> &str {
        &self.hall_symbol
    }

    pub fn choice(&self) -> &str {
        &self.choice
    }

    pub fn transformation_matrix(&self) -> &[[f64; 3]; 3] {
        &self.transformation_matrix
    }

    pub fn origin_shift(&self) -> &[f64; 3] {
        &self.origin_shift
    }

    pub fn n_atoms(&self) -> usize {
        self.n_atoms
    }

    pub fn wyckoffs(&self) -> &[i32] {
        &self.wyckoffs
    }

    pub fn site_symmetry_symbols(&self) -> &[String] {
        &self.site_symmetry_symbols
    }

    pub fn equivalent_atoms(&self) -> &[i32] {
        &self.equivalent_atoms
    }

    pub fn crystallographic_orbits(&self) -> &[i32] {
        &self.crystallographic_orbits
    }

    pub fn primitive_lattice(&self) -> &[[f64; 3]; 3] {
        &self.primitive_lattice
    }

    pub fn mapping_to_primitive(&self) -> &[i32] {
        &self.mapping_to_primitive
    }

    pub fn n_operations(&self) -> usize {
        self.n_operations
    }

    pub fn rotations(&self) -> &[[[i32; 3]; 3]] {
        &self.rotations
    }

    pub fn translations(&self) -> &[[f64; 3]] {
        &self.translations
    }

    pub fn n_std_atoms(&self) -> usize {
        self.n_std_atoms
    }

    pub fn std_lattice(&self) -> &[[f64; 3]; 3] {
        &self.std_lattice
    }

    pub fn std_types(&self) -> &[i32] {
        &self.std_types
    }

    pub fn std_positions(&self) -> &[[f64; 3]] {
        &self.std_positions
    }

    pub fn std_rotation_matrix(&self) -> &[[f64; 3]; 3] {
        &self.std_rotation_matrix
    }

    pub fn std_mapping_to_primitive(&self) -> &[i32] {
        &self.std_mapping_to_primitive
    }

    pub fn pointgroup_symbol(&self) -> &str {
        &self.pointgroup_symbol
    }

    fn from_raw(mut raw: SpglibDataset) -> Result<Self> {
        let n_operations = count_from_raw("operation", raw.n_operations)?;
        let n_atoms = count_from_raw("atom", raw.n_atoms)?;
        let n_std_atoms = count_from_raw("standard atom", raw.n_std_atoms)?;

        let site_symmetry_symbols = std::mem::take(&mut raw.site_symmetry_symbols)
            .iter()
            .map(fixed_cstr)
            .collect();

        Ok(Self {
            spacegroup_number: raw.spacegroup_number,
            hall_number: raw.hall_number,
            international_symbol: fixed_cstr(&raw.international_symbol),
            hall_symbol: fixed_cstr(&raw.hall_symbol),
            choice: fixed_cstr(&raw.choice),
            transformation_matrix: raw.transformation_matrix,
            origin_shift: raw.origin_shift,
            n_atoms,
            wyckoffs: std::mem::take(&mut raw.wyckoffs),
            site_symmetry_symbols,
            equivalent_atoms: std::mem::take(&mut raw.equivalent_atoms),
            crystallographic_orbits: std::mem::take(&mut raw.crystallographic_orbits),
            primitive_lattice: raw.primitive_lattice,
            mapping_to_primitive: std::mem::take(&mut raw.mapping_to_primitive),
            n_operations,
            rotations: std::mem::take(&mut raw.rotations),
            translations: std::mem::take(&mut raw.translations),
            n_std_atoms,
            std_lattice: raw.std_lattice,
            std_types: std::mem::take(&mut raw.std_types),
            std_positions: std::mem::take(&mut raw.std_positions),
            std_rotation_matrix: raw.std_rotation_matrix,
            std_mapping_to_primitive: std::mem::take(&mut raw.std_mapping_to_primitive),
            pointgroup_symbol: fixed_cstr(&raw.pointgroup_symbol),
        })
    }
}

impl fmt::Debug for Dataset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dataset")
            .field("spacegroup_number", &self.spacegroup_number())
            .field("hall_number", &self.hall_number())
            .field("international_symbol", &self.international_symbol())
            .field("hall_symbol", &self.hall_symbol())
            .field("pointgroup_symbol", &self.pointgroup_symbol())
            .field("n_atoms", &self.n_atoms())
            .field("n_operations", &self.n_operations())
            .field("n_std_atoms", &self.n_std_atoms())
            .finish()
    }
}

fn validate_cell(cell: &CellInput, symprec: f64) -> Result<()> {
    if !symprec.is_finite() || symprec <= 0.0 {
        return Err(Error::InvalidSymprec);
    }
    if cell.positions.is_empty() {
        return Err(Error::EmptyCell);
    }
    if cell.positions.len() != cell.types.len() {
        return Err(Error::MismatchedLengths {
            positions: cell.positions.len(),
            types: cell.types.len(),
        });
    }
    if cell.positions.len() > i32::MAX as usize {
        return Err(Error::TooManyAtoms {
            atoms: cell.positions.len(),
        });
    }
    Ok(())
}

fn count_from_raw(field: &'static str, value: i32) -> Result<usize> {
    if value < 0 {
        return Err(Error::InvalidDatasetCount { field, value });
    }
    Ok(value as usize)
}

fn fixed_cstr<const N: usize>(value: &[c_char; N]) -> String {
    let bytes: Vec<_> = value
        .iter()
        .copied()
        .take_while(|&byte| byte != 0)
        .map(|byte| byte as u8)
        .collect();
    String::from_utf8_lossy(&bytes).trim_end().to_owned()
}
