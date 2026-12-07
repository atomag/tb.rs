#[cfg(test)]
use super::{
    gxtb_acp_hamiltonian_f32, gxtb_acp_weights_f32, gxtb_multipole_shell_pairs_f32,
    gxtb_qvszp_prepare_shells_f32, GxtbAcpContractionF32, GxtbGaussianShellF32,
    GxtbMultipolePairF32,
};
use super::{
    gxtb_spherical_count_f32, validate_gxtb_acp_weight_inputs_f32,
    validate_gxtb_qvszp_shell_inputs_f32, GxtbAcpWeightInputF32, GxtbQvszpAtomF32,
    GxtbQvszpShellInputF32,
};
use crate::error::{Error, Result};

const ACP_DFACT_F32: [f32; 4] = [1.0, 1.0, 3.0, 15.0];

/// One g-xTB ACP radial projector channel from SI Sec. 1.8 Eq. 79.
///
/// The Gaussian primitive carries only the positive normalization coefficient.
/// The signed Eq. 80 channel level remains in `weight` and is expanded over all
/// `2l+1` spherical auxiliary functions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbAcpProjectorF32 {
    pub atom: u32,
    pub angular: u32,
    pub exponent: f32,
    pub weight: GxtbAcpWeightInputF32,
}

/// Complete finite resident ACP result in production AO/auxiliary orientation.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbAcpQvszpOutputF32 {
    pub nao: u32,
    pub naux: u32,
    /// Row-major `[nao, naux]` projector overlap.
    pub overlap: Vec<f32>,
    /// Signed CN-scaled Eq. 80 level for each auxiliary function.
    pub weights: Vec<f32>,
    /// Row-major `[nao, nao]` ACP Hamiltonian.
    pub hamiltonian: Vec<f32>,
}

/// Final-only output of the resident WebGPU ACP route.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbAcpQvszpHamiltonianF32 {
    pub nao: u32,
    pub naux: u32,
    pub hamiltonian: Vec<f32>,
}

#[derive(Debug, Clone)]
pub(crate) struct GxtbAcpQvszpPlanF32 {
    pub ao_offsets: Vec<usize>,
    pub aux_offsets: Vec<usize>,
    pub expanded_weight_inputs: Vec<GxtbAcpWeightInputF32>,
    pub ao_primitive_count: usize,
    pub nao: usize,
    pub naux: usize,
}

#[inline]
pub(crate) fn gxtb_acp_primitive_normalization_f32(angular: u32, exponent: f32) -> Result<f32> {
    if angular > 3 || !exponent.is_finite() || exponent <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "native-f32 g-xTB ACP primitive received angular={angular}, exponent={exponent}"
        )));
    }
    // Evaluate in f64: an f32 pi alone biases every projector by -2e-8.
    let exponent = f64::from(exponent);
    Ok(((2.0 * exponent / std::f64::consts::PI).powf(0.75)
        * (4.0 * exponent).sqrt().powi(angular as i32)
        / f64::from(ACP_DFACT_F32[angular as usize]).sqrt()) as f32)
}

pub(crate) fn validate_gxtb_acp_qvszp_inputs_f32(
    atoms: &[GxtbQvszpAtomF32],
    positions: &[[f32; 3]],
    qvszp_shells: &[GxtbQvszpShellInputF32],
    projectors: &[GxtbAcpProjectorF32],
    intcut: f32,
) -> Result<GxtbAcpQvszpPlanF32> {
    let ao_primitive_count = validate_gxtb_qvszp_shell_inputs_f32(atoms, qvszp_shells)?;
    if positions.len() != atoms.len() || !positions.iter().flatten().all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(format!(
            "native-f32 resident ACP needs {} finite atom positions, got {}",
            atoms.len(),
            positions.len()
        )));
    }
    if qvszp_shells.is_empty() || projectors.is_empty() {
        return Err(Error::InvalidInput(
            "native-f32 resident ACP needs nonempty q-vSZP and projector shell sets".to_string(),
        ));
    }
    if !intcut.is_finite() || intcut <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "native-f32 resident ACP integral screening must be positive, got {intcut}"
        )));
    }

    let mut ao_offsets = Vec::with_capacity(qvszp_shells.len());
    let mut nao = 0usize;
    for shell in qvszp_shells {
        ao_offsets.push(nao);
        nao = nao
            .checked_add(gxtb_spherical_count_f32(shell.angular))
            .ok_or_else(|| {
                Error::InvalidInput("native-f32 resident ACP AO extent overflows usize".to_string())
            })?;
    }

    let mut aux_offsets = Vec::with_capacity(projectors.len());
    let mut naux = 0usize;
    let mut expanded_weight_inputs = Vec::new();
    for (projector_index, projector) in projectors.iter().enumerate() {
        if projector.atom as usize >= atoms.len() || projector.angular > 3 {
            return Err(Error::InvalidInput(format!(
                "native-f32 resident ACP projector {projector_index} has invalid atom or angular momentum"
            )));
        }
        gxtb_acp_primitive_normalization_f32(projector.angular, projector.exponent)?;
        validate_gxtb_acp_weight_inputs_f32(std::slice::from_ref(&projector.weight))?;
        aux_offsets.push(naux);
        let count = gxtb_spherical_count_f32(projector.angular);
        naux = naux.checked_add(count).ok_or_else(|| {
            Error::InvalidInput(
                "native-f32 resident ACP auxiliary extent overflows usize".to_string(),
            )
        })?;
        expanded_weight_inputs.extend(std::iter::repeat_n(projector.weight, count));
    }

    projectors
        .len()
        .checked_mul(qvszp_shells.len())
        .ok_or_else(|| {
            Error::InvalidInput(
                "native-f32 resident ACP shell-pair extent overflows usize".to_string(),
            )
        })?;
    nao.checked_mul(naux).ok_or_else(|| {
        Error::InvalidInput("native-f32 resident ACP overlap extent overflows usize".to_string())
    })?;
    Ok(GxtbAcpQvszpPlanF32 {
        ao_offsets,
        aux_offsets,
        expanded_weight_inputs,
        ao_primitive_count,
        nao,
        naux,
    })
}

/// Compose q-vSZP shell roots, ACP projector overlap, Eq. 80 weights, and HACP.
#[cfg(test)]
pub(crate) fn gxtb_acp_from_qvszp_f32(
    atoms: &[GxtbQvszpAtomF32],
    positions: &[[f32; 3]],
    qvszp_shells: &[GxtbQvszpShellInputF32],
    projectors: &[GxtbAcpProjectorF32],
    intcut: f32,
) -> Result<GxtbAcpQvszpOutputF32> {
    let plan =
        validate_gxtb_acp_qvszp_inputs_f32(atoms, positions, qvszp_shells, projectors, intcut)?;
    let prepared_ao_shells = gxtb_qvszp_prepare_shells_f32(atoms, qvszp_shells)?;
    let mut gaussian_shells = prepared_ao_shells
        .iter()
        .map(|shell| GxtbGaussianShellF32 {
            angular: shell.angular,
            exponents: shell.exponents.clone(),
            coefficients: shell.coefficients.clone(),
        })
        .collect::<Vec<_>>();
    for projector in projectors {
        gaussian_shells.push(GxtbGaussianShellF32 {
            angular: projector.angular,
            exponents: vec![projector.exponent],
            coefficients: vec![gxtb_acp_primitive_normalization_f32(
                projector.angular,
                projector.exponent,
            )?],
        });
    }

    let pair_count = projectors
        .len()
        .checked_mul(qvszp_shells.len())
        .ok_or_else(|| {
            Error::InvalidInput(
                "native-f32 resident ACP shell-pair extent overflows usize".to_string(),
            )
        })?;
    let mut overlap_pairs = Vec::with_capacity(pair_count);
    let auxiliary_shell_base = qvszp_shells.len();
    for (projector_index, projector) in projectors.iter().enumerate() {
        let auxiliary_position = positions[projector.atom as usize];
        for (ao_shell_index, ao_shell) in qvszp_shells.iter().enumerate() {
            let ao_position = positions[ao_shell.atom as usize];
            overlap_pairs.push(GxtbMultipolePairF32 {
                row_shell: ao_shell_index as u32,
                col_shell: (auxiliary_shell_base + projector_index) as u32,
                displacement: [
                    auxiliary_position[0] - ao_position[0],
                    auxiliary_position[1] - ao_position[1],
                    auxiliary_position[2] - ao_position[2],
                ],
                intcut,
            });
        }
    }
    let overlap_blocks = gxtb_multipole_shell_pairs_f32(&gaussian_shells, &overlap_pairs)?;
    let mut overlap = vec![0.0_f32; plan.nao * plan.naux];
    let mut pair_index = 0usize;
    for (projector_index, projector) in projectors.iter().enumerate() {
        let aux_offset = plan.aux_offsets[projector_index];
        let aux_count = gxtb_spherical_count_f32(projector.angular);
        for (ao_shell_index, ao_shell) in qvszp_shells.iter().enumerate() {
            let ao_offset = plan.ao_offsets[ao_shell_index];
            let ao_count = gxtb_spherical_count_f32(ao_shell.angular);
            let block = &overlap_blocks[pair_index];
            for ao in 0..ao_count {
                for aux in 0..aux_count {
                    overlap[(ao_offset + ao) * plan.naux + aux_offset + aux] =
                        block.values[ao * aux_count + aux].overlap;
                }
            }
            pair_index += 1;
        }
    }

    let weights = gxtb_acp_weights_f32(&plan.expanded_weight_inputs)?
        .into_iter()
        .map(|output| output.weight)
        .collect::<Vec<_>>();
    let hamiltonian = gxtb_acp_hamiltonian_f32(&GxtbAcpContractionF32 {
        nao: plan.nao as u32,
        naux: plan.naux as u32,
        overlap: overlap.clone(),
        weights: weights.clone(),
    })?;
    Ok(GxtbAcpQvszpOutputF32 {
        nao: plan.nao as u32,
        naux: plan.naux as u32,
        overlap,
        weights,
        hamiltonian,
    })
}
