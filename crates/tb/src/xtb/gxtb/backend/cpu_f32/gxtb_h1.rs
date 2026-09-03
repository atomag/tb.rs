use crate::error::{Error, Result};

/// Prepared finite static H1 inputs for the released g-xTB local-origin writer.
///
/// This is a separately named released-binary boundary. It is absent from the
/// rendered SI Eq. 64 EHT expression and must not be presented as paper theory.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbH1LocalCenteredInputF32 {
    pub nao: u32,
    pub atom_count: u32,
    pub ao_atoms: Vec<u32>,
    pub positions: Vec<[f32; 3]>,
    pub field: Vec<[f32; 3]>,
    /// Row-major AO overlap matrix.
    pub overlap: Vec<f32>,
    /// Row-major column-origin dipoles, packed xyz per AO pair.
    pub dipole_col: Vec<[f32; 3]>,
}

pub(crate) fn validate_gxtb_h1_local_centered_input_f32(
    input: &GxtbH1LocalCenteredInputF32,
) -> Result<usize> {
    if input.nao == 0 || input.atom_count == 0 {
        return Err(Error::InvalidInput(
            "native-f32 released g-xTB static H1 needs positive AO and atom counts".to_string(),
        ));
    }
    let nao = input.nao as usize;
    let atom_count = input.atom_count as usize;
    let matrix_len = nao.checked_mul(nao).ok_or_else(|| {
        Error::InvalidInput(
            "native-f32 released g-xTB static H1 extent overflows usize".to_string(),
        )
    })?;
    if input.ao_atoms.len() != nao {
        return Err(Error::InvalidInput(format!(
            "native-f32 released g-xTB static H1 needs {nao} AO atom owners, got {}",
            input.ao_atoms.len()
        )));
    }
    if input.positions.len() != atom_count || input.field.len() != atom_count {
        return Err(Error::InvalidInput(format!(
            "native-f32 released g-xTB static H1 needs {atom_count} positions and fields, got {} and {}",
            input.positions.len(),
            input.field.len()
        )));
    }
    if input.overlap.len() != matrix_len || input.dipole_col.len() != matrix_len {
        return Err(Error::InvalidInput(format!(
            "native-f32 released g-xTB static H1 needs {matrix_len} overlap and dipole records, got {} and {}",
            input.overlap.len(),
            input.dipole_col.len()
        )));
    }
    for (ao, &atom) in input.ao_atoms.iter().enumerate() {
        if atom as usize >= atom_count {
            return Err(Error::InvalidInput(format!(
                "native-f32 released g-xTB static H1 AO {ao} owner {atom} exceeds {atom_count} atoms"
            )));
        }
    }
    if !input
        .positions
        .iter()
        .flatten()
        .all(|value| value.is_finite())
        || !input.field.iter().flatten().all(|value| value.is_finite())
        || !input.overlap.iter().all(|value| value.is_finite())
        || !input
            .dipole_col
            .iter()
            .flatten()
            .all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(
            "native-f32 released g-xTB static H1 inputs must be finite".to_string(),
        ));
    }
    Ok(matrix_len)
}

#[inline]
fn directed_local_centered_correction_f32(
    input: &GxtbH1LocalCenteredInputF32,
    row: usize,
    col: usize,
) -> f32 {
    let nao = input.nao as usize;
    let row_atom = input.ao_atoms[row] as usize;
    let col_atom = input.ao_atoms[col] as usize;
    let row_position = input.positions[row_atom];
    let col_position = input.positions[col_atom];
    let shift = [
        col_position[0] - row_position[0],
        col_position[1] - row_position[1],
        col_position[2] - row_position[2],
    ];
    let index = row * nao + col;
    let overlap = input.overlap[index];
    let dipole_col = input.dipole_col[index];
    let mut correction = 0.0_f32;
    for component in 0..3 {
        let dipole_row = shift[component].mul_add(overlap, dipole_col[component]);
        let pair = input.field[col_atom][component].mul_add(
            dipole_col[component],
            input.field[row_atom][component] * dipole_row,
        );
        correction = (-0.5_f32).mul_add(pair, correction);
    }
    correction
}

/// Evaluate the released static H1 local-origin AO matrix in native f32.
///
/// The operation order mirrors `apply_gxtb_h0_local_centered_anisotropy_field`:
/// first evaluate every directed AO pair, then restore symmetry by half-sum.
pub(crate) fn gxtb_h1_local_centered_matrix_f32(
    input: &GxtbH1LocalCenteredInputF32,
) -> Result<Vec<f32>> {
    let matrix_len = validate_gxtb_h1_local_centered_input_f32(input)?;
    let nao = input.nao as usize;
    let mut directed = vec![0.0_f32; matrix_len];
    for row in 0..nao {
        for col in 0..nao {
            directed[row * nao + col] = directed_local_centered_correction_f32(input, row, col);
        }
    }
    let mut output = vec![0.0_f32; matrix_len];
    for row in 0..nao {
        for col in 0..nao {
            output[row * nao + col] = 0.5 * (directed[row * nao + col] + directed[col * nao + row]);
        }
    }
    if !output.iter().all(|value| value.is_finite()) {
        return Err(Error::Numerical(
            "native-f32 released g-xTB static H1 produced a non-finite matrix".to_string(),
        ));
    }
    Ok(output)
}
