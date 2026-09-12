use super::{
    gxtb_diatomic_scaled_overlap_blocks_f32, gxtb_eht_assemble_ao_blocks_f32,
    gxtb_eht_shell_pair_factors_f32, gxtb_multipole_shell_pairs_f32, gxtb_qvszp_prepare_shells_f32,
    gxtb_spherical_count_f32, validate_gxtb_eht_shell_pair_inputs_f32,
    validate_gxtb_qvszp_shell_inputs_f32, GxtbDiatomicOverlapBlockF32, GxtbEhtAoBlockF32,
    GxtbEhtPairF32, GxtbEhtShellF32, GxtbGaussianShellF32, GxtbMultipolePairF32, GxtbQvszpAtomF32,
    GxtbQvszpShellInputF32,
};
use crate::error::{Error, Result};

/// One offsite atom-pair request for the resident q-vSZP-to-H0 pipeline.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbQvszpH0AtomPairF32 {
    pub row_atom: u32,
    pub col_atom: u32,
    /// `R_col - R_row` in the same directed convention as the multipole owner.
    pub displacement: [f32; 3],
    /// Sigma, pi, and delta diatomic-frame overlap scales.
    pub diatomic_scales: [f32; 3],
    /// Row-major shell-pair Wolfsberg factors.
    pub hscale: Vec<f32>,
    pub intcut: f32,
}

/// One completed offsite H0 atom block in cumulative tblite AO order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbQvszpH0AtomPairOutputF32 {
    pub row_atom: u32,
    pub col_atom: u32,
    pub row_shell_count: u32,
    pub col_shell_count: u32,
    pub hamiltonian: Vec<f32>,
}

#[derive(Debug, Clone)]
pub(crate) struct GxtbQvszpH0BlockLayoutF32 {
    pub row_shells: Vec<usize>,
    pub col_shells: Vec<usize>,
    pub value_offset: usize,
    pub factor_offset: usize,
    pub multipole_pair_offset: usize,
    pub row_dimension: usize,
    pub col_dimension: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct GxtbQvszpH0PlanF32 {
    pub block_layouts: Vec<GxtbQvszpH0BlockLayoutF32>,
    pub eht_pairs: Vec<GxtbEhtPairF32>,
    pub pair_count: usize,
    pub total_values: usize,
    pub total_multipole_values: usize,
}

#[inline]
fn cumulative_dimension(shell_count: usize) -> Result<usize> {
    if !(1..=4).contains(&shell_count) {
        return Err(Error::InvalidInput(format!(
            "native-f32 resident g-xTB H0 requires one contiguous s/p/d/f shell sequence, got {shell_count} shells"
        )));
    }
    shell_count.checked_mul(shell_count).ok_or_else(|| {
        Error::InvalidInput(
            "native-f32 resident g-xTB H0 cumulative dimension overflows usize".to_string(),
        )
    })
}

fn build_gxtb_qvszp_h0_plan_f32(
    atoms: &[GxtbQvszpAtomF32],
    qvszp_shells: &[GxtbQvszpShellInputF32],
    eht_shells: &[GxtbEhtShellF32],
    atom_pairs: &[GxtbQvszpH0AtomPairF32],
    collect_pair_records: bool,
) -> Result<(GxtbQvszpH0PlanF32, Vec<GxtbMultipolePairF32>)> {
    validate_gxtb_qvszp_shell_inputs_f32(atoms, qvszp_shells)?;
    if eht_shells.len() != qvszp_shells.len() {
        return Err(Error::InvalidInput(format!(
            "native-f32 resident g-xTB H0 needs one EHT shell per q-vSZP shell: {} versus {}",
            eht_shells.len(),
            qvszp_shells.len()
        )));
    }

    let mut shells_by_atom = vec![Vec::<usize>::new(); atoms.len()];
    for (shell_index, shell) in qvszp_shells.iter().enumerate() {
        shells_by_atom[shell.atom as usize].push(shell_index);
    }
    for (atom, shells) in shells_by_atom.iter_mut().enumerate() {
        shells.sort_unstable_by_key(|&shell| qvszp_shells[shell].angular);
        for (local_shell, &shell) in shells.iter().enumerate() {
            if qvszp_shells[shell].angular as usize != local_shell {
                return Err(Error::InvalidInput(format!(
                    "native-f32 resident g-xTB H0 atom {atom} shell sequence must be contiguous s/p/d/f; local shell {local_shell} has angular {}",
                    qvszp_shells[shell].angular
                )));
            }
        }
    }

    let mut block_layouts = Vec::with_capacity(atom_pairs.len());
    let mut multipole_pairs = Vec::new();
    let mut multipole_pair_count = 0usize;
    let mut eht_pairs = Vec::new();
    let mut total_values = 0usize;
    let mut total_multipole_values = 0usize;

    for (block_index, block) in atom_pairs.iter().enumerate() {
        let row_atom = block.row_atom as usize;
        let col_atom = block.col_atom as usize;
        let row_shells = shells_by_atom.get(row_atom).ok_or_else(|| {
            Error::InvalidInput(format!(
                "native-f32 resident g-xTB H0 block {block_index} row atom {row_atom} is out of range"
            ))
        })?;
        let col_shells = shells_by_atom.get(col_atom).ok_or_else(|| {
            Error::InvalidInput(format!(
                "native-f32 resident g-xTB H0 block {block_index} column atom {col_atom} is out of range"
            ))
        })?;
        if row_shells.is_empty() || col_shells.is_empty() {
            return Err(Error::InvalidInput(format!(
                "native-f32 resident g-xTB H0 block {block_index} references an atom without q-vSZP shells"
            )));
        }
        let row_dimension = cumulative_dimension(row_shells.len())?;
        let col_dimension = cumulative_dimension(col_shells.len())?;
        let factor_count = row_shells
            .len()
            .checked_mul(col_shells.len())
            .ok_or_else(|| {
                Error::InvalidInput(
                    "native-f32 resident g-xTB H0 shell-factor extent overflows usize".to_string(),
                )
            })?;
        let block_value_count = row_dimension.checked_mul(col_dimension).ok_or_else(|| {
            Error::InvalidInput(
                "native-f32 resident g-xTB H0 block extent overflows usize".to_string(),
            )
        })?;
        let distance_squared = block
            .displacement
            .iter()
            .map(|value| value * value)
            .sum::<f32>();
        if block.hscale.len() != factor_count
            || !block.hscale.iter().all(|value| value.is_finite())
            || !block.displacement.iter().all(|value| value.is_finite())
            || !distance_squared.is_finite()
            || distance_squared <= f32::MIN_POSITIVE
            || !block.diatomic_scales.iter().all(|value| value.is_finite())
            || !block.intcut.is_finite()
            || block.intcut <= 0.0
        {
            return Err(Error::InvalidInput(format!(
                "native-f32 resident g-xTB H0 block {block_index} has invalid geometry, scales, screening, or shell factors"
            )));
        }
        let distance = distance_squared.sqrt();
        let factor_offset = multipole_pair_count;
        let multipole_pair_offset = multipole_pair_count;
        for (local_row, &row_shell) in row_shells.iter().enumerate() {
            for (local_col, &col_shell) in col_shells.iter().enumerate() {
                multipole_pair_count = multipole_pair_count.checked_add(1).ok_or_else(|| {
                    Error::InvalidInput(
                        "native-f32 resident g-xTB H0 multipole-pair count overflows usize"
                            .to_string(),
                    )
                })?;
                if collect_pair_records {
                    multipole_pairs.push(GxtbMultipolePairF32 {
                        row_shell: row_shell as u32,
                        col_shell: col_shell as u32,
                        displacement: block.displacement,
                        intcut: block.intcut,
                    });
                    eht_pairs.push(GxtbEhtPairF32 {
                        shell_a: col_shell as u32,
                        shell_b: row_shell as u32,
                        distance,
                        hscale: block.hscale[local_row * col_shells.len() + local_col],
                    });
                }
                total_multipole_values = total_multipole_values
                    .checked_add(
                        gxtb_spherical_count_f32(qvszp_shells[row_shell].angular)
                            * gxtb_spherical_count_f32(qvszp_shells[col_shell].angular),
                    )
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "native-f32 resident g-xTB H0 multipole extent overflows usize"
                                .to_string(),
                        )
                    })?;
            }
        }
        block_layouts.push(GxtbQvszpH0BlockLayoutF32 {
            row_shells: row_shells.clone(),
            col_shells: col_shells.clone(),
            value_offset: total_values,
            factor_offset,
            multipole_pair_offset,
            row_dimension,
            col_dimension,
        });
        total_values = total_values.checked_add(block_value_count).ok_or_else(|| {
            Error::InvalidInput(
                "native-f32 resident g-xTB H0 packed value extent overflows usize".to_string(),
            )
        })?;
    }

    if collect_pair_records && !eht_pairs.is_empty() {
        validate_gxtb_eht_shell_pair_inputs_f32(eht_shells, &eht_pairs)?;
    }
    Ok((
        GxtbQvszpH0PlanF32 {
            block_layouts,
            eht_pairs,
            pair_count: multipole_pair_count,
            total_values,
            total_multipole_values,
        },
        multipole_pairs,
    ))
}

pub(crate) fn validate_gxtb_qvszp_h0_inputs_f32(
    atoms: &[GxtbQvszpAtomF32],
    qvszp_shells: &[GxtbQvszpShellInputF32],
    eht_shells: &[GxtbEhtShellF32],
    atom_pairs: &[GxtbQvszpH0AtomPairF32],
) -> Result<GxtbQvszpH0PlanF32> {
    build_gxtb_qvszp_h0_plan_f32(atoms, qvszp_shells, eht_shells, atom_pairs, false)
        .map(|(plan, _)| plan)
}

/// Compose q-vSZP basis preparation through final offsite H0 AO blocks in native f32.
pub(crate) fn gxtb_qvszp_h0_atom_pairs_f32(
    atoms: &[GxtbQvszpAtomF32],
    qvszp_shells: &[GxtbQvszpShellInputF32],
    eht_shells: &[GxtbEhtShellF32],
    atom_pairs: &[GxtbQvszpH0AtomPairF32],
) -> Result<Vec<GxtbQvszpH0AtomPairOutputF32>> {
    let (plan, multipole_pairs) =
        build_gxtb_qvszp_h0_plan_f32(atoms, qvszp_shells, eht_shells, atom_pairs, true)?;
    if atom_pairs.is_empty() {
        return Ok(Vec::new());
    }
    let prepared_shells = gxtb_qvszp_prepare_shells_f32(atoms, qvszp_shells)?;
    let gaussian_shells = prepared_shells
        .iter()
        .map(|shell| GxtbGaussianShellF32 {
            angular: shell.angular,
            exponents: shell.exponents.clone(),
            coefficients: shell.coefficients.clone(),
        })
        .collect::<Vec<_>>();
    debug_assert_eq!(multipole_pairs.len(), plan.pair_count);
    debug_assert_eq!(plan.eht_pairs.len(), plan.pair_count);
    let multipole_blocks = gxtb_multipole_shell_pairs_f32(&gaussian_shells, &multipole_pairs)?;

    let mut raw_overlap_blocks = Vec::with_capacity(atom_pairs.len());
    for (block, layout) in atom_pairs.iter().zip(&plan.block_layouts) {
        let mut overlap = vec![0.0_f32; layout.row_dimension * layout.col_dimension];
        let mut pair_index = layout.multipole_pair_offset;
        for &row_shell in &layout.row_shells {
            let row_angular = qvszp_shells[row_shell].angular as usize;
            let row_offset = row_angular * row_angular;
            let rows = 2 * row_angular + 1;
            for &col_shell in &layout.col_shells {
                let col_angular = qvszp_shells[col_shell].angular as usize;
                let col_offset = col_angular * col_angular;
                let cols = 2 * col_angular + 1;
                let source = &multipole_blocks[pair_index];
                for row in 0..rows {
                    for col in 0..cols {
                        overlap[(row_offset + row) * layout.col_dimension + col_offset + col] =
                            source.values[row * cols + col].overlap;
                    }
                }
                pair_index += 1;
            }
        }
        raw_overlap_blocks.push(GxtbDiatomicOverlapBlockF32 {
            row_shell_count: layout.row_shells.len() as u32,
            col_shell_count: layout.col_shells.len() as u32,
            displacement: block.displacement,
            scales: block.diatomic_scales,
            overlap,
        });
    }

    let scaled_overlap_blocks = gxtb_diatomic_scaled_overlap_blocks_f32(&raw_overlap_blocks)?;
    let factors = gxtb_eht_shell_pair_factors_f32(eht_shells, &plan.eht_pairs)?;
    let eht_blocks = scaled_overlap_blocks
        .iter()
        .zip(&plan.block_layouts)
        .map(|(scaled, layout)| {
            let factor_count = layout.row_shells.len() * layout.col_shells.len();
            GxtbEhtAoBlockF32 {
                row_shell_count: layout.row_shells.len() as u32,
                col_shell_count: layout.col_shells.len() as u32,
                scaled_overlap: scaled.overlap.clone(),
                shell_factors: factors[layout.factor_offset..layout.factor_offset + factor_count]
                    .iter()
                    .map(|factor| factor.hamiltonian_factor)
                    .collect(),
            }
        })
        .collect::<Vec<_>>();
    let hamiltonians = gxtb_eht_assemble_ao_blocks_f32(&eht_blocks)?;
    Ok(atom_pairs
        .iter()
        .zip(&plan.block_layouts)
        .zip(hamiltonians)
        .map(
            |((block, layout), hamiltonian)| GxtbQvszpH0AtomPairOutputF32 {
                row_atom: block.row_atom,
                col_atom: block.col_atom,
                row_shell_count: layout.row_shells.len() as u32,
                col_shell_count: layout.col_shells.len() as u32,
                hamiltonian,
            },
        )
        .collect())
}
