use crate::{f64_values, invalid, string, Result};
use hdf5_lite::{EditSession, File};
use serde::{Deserialize, Serialize};

/// Cell vectors are rows. Positions and cell vectors use Bohr.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Structure {
    pub atomic_numbers: Vec<u64>,
    pub positions: Vec<[f64; 3]>,
    pub cell: Option<[[f64; 3]; 3]>,
    pub periodic: [bool; 3],
    pub charge: f64,
    pub unpaired: u64,
}

impl Structure {
    pub fn validate(&self) -> Result<()> {
        if self.atomic_numbers.is_empty()
            || self.atomic_numbers.len() != self.positions.len()
            || self.atomic_numbers.iter().any(|&z| z == 0 || z > 118)
            || self.positions.iter().flatten().any(|x| !x.is_finite())
            || !self.charge.is_finite()
            || self.cell.iter().flatten().flatten().any(|x| !x.is_finite())
        {
            return Err(invalid(
                "structure requires real elements and finite geometry",
            ));
        }
        if self.periodic.iter().any(|&x| x) {
            let cell = self
                .cell
                .ok_or_else(|| invalid("periodic structure requires a cell"))?;
            if determinant(cell).abs() <= f64::MIN_POSITIVE {
                return Err(invalid("periodic cell must be nonsingular"));
            }
        }
        Ok(())
    }

    pub(crate) fn stage(&self, edit: &mut EditSession) -> Result<()> {
        self.validate()?;
        edit.create_group("atomli/structure");
        let n = self.positions.len() as u64;
        edit.create_dataset("atomli/structure/atomic_numbers")
            .with_u64_data(&self.atomic_numbers)
            .with_shape(&[n]);
        let positions: Vec<f64> = self.positions.iter().flatten().copied().collect();
        edit.create_dataset("atomli/structure/positions")
            .with_f64_data(&positions)
            .with_shape(&[n, 3]);
        if let Some(cell) = self.cell {
            let values: Vec<f64> = cell.into_iter().flatten().collect();
            edit.create_dataset("atomli/structure/cell")
                .with_f64_data(&values)
                .with_shape(&[3, 3]);
        }
        edit.create_dataset("atomli/structure/pbc")
            .with_u64_data(&self.periodic.map(u64::from))
            .with_shape(&[3]);
        edit.create_dataset("atomli/structure/charge")
            .with_f64_data(&[self.charge])
            .with_shape(&[]);
        edit.create_dataset("atomli/structure/unpaired")
            .with_u64_data(&[self.unpaired])
            .with_shape(&[]);
        for (name, value) in [
            ("length_unit", "bohr"),
            ("cell_axes", "lattice_vector,cartesian_component"),
        ] {
            edit.create_dataset(&format!("atomli/structure/{name}"))
                .with_vlen_strings(&[value])
                .with_shape(&[]);
        }
        Ok(())
    }

    pub fn read(file: &File) -> Result<Self> {
        if string(file, "atomli/structure/length_unit")? != "bohr"
            || string(file, "atomli/structure/cell_axes")? != "lattice_vector,cartesian_component"
        {
            return Err(invalid("unsupported structure units or cell layout"));
        }
        let numbers = file.dataset("atomli/structure/atomic_numbers")?;
        let atomic_numbers = numbers.read_u64()?;
        if numbers.shape()? != [atomic_numbers.len() as u64] {
            return Err(invalid("atomic numbers must have one axis"));
        }
        let values = f64_values(
            file,
            "atomli/structure/positions",
            &[atomic_numbers.len() as u64, 3],
        )?;
        let positions = values.chunks_exact(3).map(|v| [v[0], v[1], v[2]]).collect();
        let cell = if file.dataset("atomli/structure/cell").is_ok() {
            let values = f64_values(file, "atomli/structure/cell", &[3, 3])?;
            Some(std::array::from_fn(|i| {
                std::array::from_fn(|j| values[3 * i + j])
            }))
        } else {
            None
        };
        let pbc = file.dataset("atomli/structure/pbc")?;
        let flags = pbc.read_u64()?;
        if pbc.shape()? != [3] || flags.len() != 3 || flags.iter().any(|&x| x > 1) {
            return Err(invalid("pbc requires three boolean flags"));
        }
        let spin = file.dataset("atomli/structure/unpaired")?;
        let spin_values = spin.read_u64()?;
        if !spin.shape()?.is_empty() || spin_values.len() != 1 {
            return Err(invalid("unpaired must be a scalar"));
        }
        let result = Self {
            atomic_numbers,
            positions,
            cell,
            periodic: std::array::from_fn(|i| flags[i] != 0),
            charge: f64_values(file, "atomli/structure/charge", &[])?[0],
            unpaired: spin_values[0],
        };
        result.validate()?;
        Ok(result)
    }
}

pub(crate) fn determinant(a: [[f64; 3]; 3]) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}
