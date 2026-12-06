//! Coordinate file parsers use angstrom at the file boundary.
pub mod gaussian;
pub mod mol2;
pub mod pdb;
pub mod pdbx;
pub mod sdf;
use crate::topology::Topology;

#[derive(Debug, Clone, PartialEq)]
pub struct MolecularFrame {
    pub symbols: Vec<String>,
    pub positions: Vec<[f64; 3]>,
    pub cell: Option<[[f64; 3]; 3]>,
    pub topology: Topology,
}

impl MolecularFrame {
    pub fn validate(&self) -> crate::Result<()> {
        if self.symbols.len() != self.positions.len()
            || self.positions.iter().flatten().any(|v| !v.is_finite())
            || self.cell.iter().flatten().flatten().any(|v| !v.is_finite())
        {
            return Err(crate::invalid("invalid molecular frame geometry"));
        }
        if let Some([a, b, c]) = self.cell {
            let volume = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0]);
            if !volume.is_finite() || volume == 0.0 {
                return Err(crate::invalid(
                    "molecular file formats require a nondegenerate crystallographic cell",
                ));
            }
        }
        self.topology.validate(self.symbols.len())
    }
}
