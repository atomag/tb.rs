use crate::Atoms;
use mctc::env::Real;
use mctc::io::PeriodicBoundary;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AtomsCacheKey {
    numbers: Vec<u8>,
    positions: Vec<[u64; 3]>,
    cell: Option<[[u64; 3]; 3]>,
    pbc: PeriodicBoundary,
    charge: u64,
    unpaired: usize,
}

impl AtomsCacheKey {
    pub(crate) fn new(atoms: &Atoms) -> Self {
        Self {
            numbers: atoms.numbers(),
            positions: atoms
                .positions()
                .iter()
                .map(|position| {
                    [
                        real_bits(position.x),
                        real_bits(position.y),
                        real_bits(position.z),
                    ]
                })
                .collect(),
            cell: atoms.cell().map(cell_key),
            pbc: atoms.pbc(),
            charge: real_bits(atoms.charge()),
            unpaired: atoms.unpaired(),
        }
    }

    pub(crate) fn matches_atoms(&self, atoms: &Atoms) -> bool {
        let structure = atoms.structure();
        if self.numbers.len() != structure.elements.len()
            || self.positions.len() != structure.positions.len()
        {
            return false;
        }
        if !self
            .numbers
            .iter()
            .zip(structure.elements.iter())
            .all(|(number, element)| *number == element.atomic_number())
        {
            return false;
        }
        if !self
            .positions
            .iter()
            .zip(structure.positions.iter())
            .all(|(stored, position)| {
                *stored
                    == [
                        real_bits(position.x),
                        real_bits(position.y),
                        real_bits(position.z),
                    ]
            })
        {
            return false;
        }

        self.cell == atoms.cell().map(cell_key)
            && self.pbc == atoms.pbc()
            && self.charge == real_bits(atoms.charge())
            && self.unpaired == atoms.unpaired()
    }
}

fn real_bits(value: Real) -> u64 {
    if value == 0.0 {
        0.0f64.to_bits()
    } else {
        value.to_bits()
    }
}

fn cell_key(cell: &nalgebra::Matrix3<Real>) -> [[u64; 3]; 3] {
    [
        [
            real_bits(cell[(0, 0)]),
            real_bits(cell[(0, 1)]),
            real_bits(cell[(0, 2)]),
        ],
        [
            real_bits(cell[(1, 0)]),
            real_bits(cell[(1, 1)]),
            real_bits(cell[(1, 2)]),
        ],
        [
            real_bits(cell[(2, 0)]),
            real_bits(cell[(2, 1)]),
            real_bits(cell[(2, 2)]),
        ],
    ]
}
