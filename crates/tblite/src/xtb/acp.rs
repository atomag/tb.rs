//! Atomic correction potential (ACP) support for g-xTB.
//!
//! References: g-xTB paper Sec. 2.4 and SI Sec. 1.8. The SI introduces ACPs as
//! one-electron potentials analogous to ECPs (Eq. 72), evaluates their energy as
//! `Tr(H_ACP o P)` (Eq. 75c), reduces the g-xTB operator to an auxiliary-overlap
//! product `H_ACP = S_ACP S_ACP^T` (Eq. 78c), defines each auxiliary Gaussian
//! projector in Eq. 79, and scales the projector coefficient by CN in Eq. 80.
//!
//! `AcpParameters::from_gxtb_tables` installs the real g-xTB ACP defaults
//! extracted from the Linux x86_64 `tblite_xtb_gxtb` object. Raw generated C and
//! decompiler reports remain outside production Rust.

use crate::basis::r#type::Cgto;
use crate::basis::BasisSet;
use crate::integral::overlap::{overlap_cgto, MAXL, MSAO};
use crate::xtb::gxtb_xtb_param_data;
use mctc::env::{Error, Real, Result};
use mctc::io::Structure;
use ndarray::{Array2, ArrayView2};

/// Global atomic correction potential parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcpGlobalParameters {
    /// Global CN scaling parameter `k_ACP,CN` in g-xTB SI Eq. 80.
    pub coefficient_cn_scale: Real,
}

/// One angular-momentum ACP projector channel for an element.
///
/// In the SI notation this is one `l` channel of the auxiliary projector
/// `theta_A,l,m` from Eq. 79. The stored coefficient is the base
/// `c_ACP,0`; `AcpModel::overlap_matrix` applies the environment scaling from
/// Eq. 80 before building the AO-auxiliary overlap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcpChannelParameters {
    /// Spherical angular momentum channel.
    pub angular: usize,
    /// Base auxiliary projector coefficient `c_ACP,0`.
    pub coefficient: Real,
    /// Auxiliary projector exponent `xi_ACP`.
    pub exponent: Real,
}

/// Element-wise atomic correction potential projector table.
#[derive(Debug, Clone, PartialEq)]
pub struct AcpElementParameters {
    pub atomic_number: usize,
    /// Element-average CN, `CN_avg,A`, used in the SI Eq. 80 scaling.
    pub average_coordination_number: Real,
    pub channels: Vec<AcpChannelParameters>,
}

/// Complete table-driven atomic correction potential parameter set.
#[derive(Debug, Clone, PartialEq)]
pub struct AcpParameters {
    pub global: AcpGlobalParameters,
    pub elements: Vec<AcpElementParameters>,
}

impl AcpParameters {
    /// Build the production g-xTB ACP table extracted from the xTB g-xTB binary.
    ///
    /// The theory is SI Sec. 1.8: Eq. 72 defines the ACP/ECP potential family,
    /// Eq. 79 defines each auxiliary Gaussian projector, and Eq. 78c reduces the
    /// operator to `H_ACP = S_ACP S_ACP^T`.  The compiled `add_acp` slice copies
    /// `pa_nacp`, `pa_l_acp`, `ps_acp_exp`, and `ps_acp_level` directly into
    /// `tblite_acp_type::new_acp`; duplicate angular channels are therefore
    /// preserved exactly instead of collapsed into an s/p/d/f set.
    pub fn from_gxtb_tables() -> Self {
        let mut elements = Vec::with_capacity(gxtb_xtb_param_data::MAX_ELEM);
        for z0 in 0..gxtb_xtb_param_data::MAX_ELEM {
            let nchannels = gxtb_xtb_param_data::ACP_NCHANNELS[z0];
            let mut channels = Vec::with_capacity(nchannels);
            for channel_idx in 0..nchannels {
                channels.push(AcpChannelParameters {
                    angular: gxtb_xtb_param_data::ACP_ANGULAR[z0][channel_idx],
                    coefficient: gxtb_xtb_param_data::ACP_LEVEL[z0][channel_idx],
                    exponent: gxtb_xtb_param_data::ACP_EXPONENT[z0][channel_idx],
                });
            }

            elements.push(AcpElementParameters {
                atomic_number: z0 + 1,
                average_coordination_number: gxtb_xtb_param_data::CN_AVERAGE[z0],
                channels,
            });
        }

        Self {
            global: AcpGlobalParameters {
                coefficient_cn_scale: gxtb_xtb_param_data::ACP_COEFFICIENT_CN_SCALE,
            },
            elements,
        }
    }
}

/// Table-driven atomic correction potential model for a fixed parameter set.
#[derive(Debug, Clone, PartialEq)]
pub struct AcpModel {
    parameters: AcpParameters,
    element_index: Vec<Option<usize>>,
}

impl AcpModel {
    pub fn new(parameters: AcpParameters) -> Result<Self> {
        validate_global(parameters.global)?;
        let max_atomic_number = parameters
            .elements
            .iter()
            .map(|element| element.atomic_number)
            .max()
            .unwrap_or(0);
        let mut element_index = vec![None; max_atomic_number + 1];

        for (idx, element) in parameters.elements.iter().enumerate() {
            validate_element(element)?;
            if element_index[element.atomic_number].replace(idx).is_some() {
                return Err(Error::InvalidInput(format!(
                    "duplicate ACP parameters for element {}",
                    element.atomic_number
                )));
            }
        }

        Ok(Self {
            parameters,
            element_index,
        })
    }

    /// Build the ACP Hamiltonian `H_ACP = S_ACP S_ACP^T` from SI Eq. 78c.
    pub fn hamiltonian(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
    ) -> Result<Array2<Real>> {
        let overlap = self.overlap_matrix(structure, basis, coordination_numbers)?;
        Ok(acp_hamiltonian_from_overlap(overlap.view()))
    }

    /// Build the AO-by-auxiliary ACP overlap matrix `S_ACP`.
    ///
    /// Rows are production AOs and columns are the auxiliary functions
    /// `theta_A,l,m` from SI Eq. 79. Each channel gets its CN-scaled coefficient
    /// from Eq. 80 before calling the normal contracted-Gaussian overlap kernel.
    pub fn overlap_matrix(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
    ) -> Result<Array2<Real>> {
        self.validate_inputs(structure, basis, coordination_numbers)?;
        let naux = self.auxiliary_count(structure)?;
        let mut overlap = Array2::zeros((basis.nao, naux));
        if naux == 0 {
            return Ok(overlap);
        }

        let ntypes = basis.nsh_id.len().max(1);
        let mut aux_offset = 0usize;
        for aux_atom in 0..structure.natoms {
            let element =
                self.element_parameters(structure.elements[aux_atom].atomic_number() as usize)?;
            let cn = coordination_numbers[aux_atom];
            for channel in &element.channels {
                // SI Eq. 80: c_ACP(CN_A) = c_ACP,0 *
                // (1 + k_ACP,CN * CN_A / CN_avg,A).
                let coefficient = acp_scaled_projector_coefficient(
                    channel.coefficient,
                    cn,
                    element.average_coordination_number,
                    self.parameters.global.coefficient_cn_scale,
                )?;
                // SI Eq. 79: one auxiliary Gaussian projector theta_A,l,m.
                // g-xTB stores one radial Gaussian per angular channel; the
                // spherical/cartesian multiplicity comes from `MSAO[l]`.
                let aux_cgto = Cgto {
                    angular: channel.angular,
                    nprim: 1,
                    exponents: vec![channel.exponent],
                    coefficients: vec![coefficient],
                    gamma: 0.0,
                };
                let naux_channel = MSAO[channel.angular];

                for ao_atom in 0..structure.natoms {
                    let shell_start = basis.ish_at[ao_atom];
                    let nshell = basis.nsh_at[ao_atom];
                    for local_shell in 0..nshell {
                        let global_shell = shell_start + local_shell;
                        let shell_type = basis.sh2type[global_shell];
                        let cgto_index = local_shell * ntypes + shell_type;
                        let ao_cgto = basis
                            .cgtos
                            .get(cgto_index)
                            .and_then(|cgtos| cgtos.first())
                            .ok_or_else(|| {
                                Error::InvalidInput(format!(
                                    "missing AO CGTO for atom {ao_atom} shell {local_shell}"
                                ))
                            })?;
                        let vec = position_difference(structure, ao_atom, aux_atom);
                        let r2 = dot(vec, vec);
                        // This is the `S_ACP` block in SI Eq. 78c:
                        // <theta_A,l,m | phi_mu>. The generic overlap kernel
                        // keeps normalization and angular ordering consistent
                        // with the rest of the AO infrastructure.
                        let block = overlap_cgto(&aux_cgto, ao_cgto, r2, &vec, basis.intcut);
                        let ao_offset = basis.iao_sh[global_shell];
                        let nao_shell = basis.nao_sh[global_shell];

                        for aux_func in 0..naux_channel {
                            for ao_func in 0..nao_shell {
                                overlap[[ao_offset + ao_func, aux_offset + aux_func]] =
                                    block[[aux_func, ao_func]];
                            }
                        }
                    }
                }

                aux_offset += naux_channel;
            }
        }

        Ok(overlap)
    }

    fn validate_inputs(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
    ) -> Result<()> {
        if structure.natoms != structure.elements.len()
            || structure.natoms != structure.positions.len()
        {
            return Err(Error::InvalidInput(
                "ACP structure atom count is inconsistent".to_string(),
            ));
        }
        if coordination_numbers.len() != structure.natoms {
            return Err(Error::InvalidInput(format!(
                "ACP needs {} coordination numbers, got {}",
                structure.natoms,
                coordination_numbers.len()
            )));
        }
        if !coordination_numbers.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "ACP coordination numbers contain non-finite values".to_string(),
            ));
        }
        if basis.nsh_at.len() != structure.natoms
            || basis.ish_at.len() != structure.natoms
            || basis.atomic_numbers.len() != structure.natoms
        {
            return Err(Error::InvalidInput(
                "ACP basis atom count does not match structure".to_string(),
            ));
        }
        for (iat, element) in structure.elements.iter().enumerate() {
            let atomic_number = element.atomic_number() as usize;
            if basis.atomic_numbers[iat] != atomic_number {
                return Err(Error::InvalidInput(format!(
                    "ACP basis atom {iat} element does not match structure"
                )));
            }
            self.element_parameters(atomic_number)?;
        }
        Ok(())
    }

    fn auxiliary_count(&self, structure: &Structure) -> Result<usize> {
        let mut count = 0usize;
        for element in &structure.elements {
            let params = self.element_parameters(element.atomic_number() as usize)?;
            for channel in &params.channels {
                count += MSAO[channel.angular];
            }
        }
        Ok(count)
    }

    fn element_parameters(&self, atomic_number: usize) -> Result<&AcpElementParameters> {
        self.element_index
            .get(atomic_number)
            .and_then(|index| index.map(|idx| &self.parameters.elements[idx]))
            .ok_or_else(|| {
                Error::InvalidInput(format!("No ACPs defined for element {atomic_number}"))
            })
    }
}

/// CN-scaled atomic correction potential auxiliary coefficient.
///
/// Implements g-xTB SI Eq. 80:
/// `c_ACP = c_ACP,0 * (1 + k_ACP,CN * CN_A / CN_avg,A)`.
pub fn acp_scaled_projector_coefficient(
    coefficient: Real,
    coordination_number: Real,
    average_coordination_number: Real,
    coefficient_cn_scale: Real,
) -> Result<Real> {
    if !coefficient.is_finite()
        || !coordination_number.is_finite()
        || !average_coordination_number.is_finite()
        || !coefficient_cn_scale.is_finite()
    {
        return Err(Error::InvalidInput(
            "ACP coefficient scaling inputs must be finite".to_string(),
        ));
    }
    if average_coordination_number <= 0.0 {
        return Err(Error::InvalidInput(
            "ACP average coordination number must be positive".to_string(),
        ));
    }

    Ok(coefficient
        * (1.0 + coefficient_cn_scale * coordination_number / average_coordination_number))
}

/// Build `H_ACP = S_ACP S_ACP^T` from an AO-by-auxiliary overlap matrix.
///
/// This is the reduced g-xTB ACP Hamiltonian in SI Eq. 78c after moving from the
/// spherical projector expression to the auxiliary matrix representation.
pub fn acp_hamiltonian_from_overlap(overlap: ArrayView2<'_, Real>) -> Array2<Real> {
    overlap.dot(&overlap.t())
}

/// Evaluate `E_ACP = Tr(H_ACP o P)` for a density matrix in AO order.
///
/// This follows SI Eq. 75c. The Hadamard-product trace form matches the rest of
/// the tight-binding energy code where AO matrices are accumulated explicitly.
pub fn acp_energy(
    hamiltonian: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
) -> Result<Real> {
    if hamiltonian.dim() != density.dim() {
        return Err(Error::InvalidInput(format!(
            "ACP energy needs matching matrix dimensions, got {:?} and {:?}",
            hamiltonian.dim(),
            density.dim()
        )));
    }

    let mut energy = 0.0;
    for ((row, col), value) in hamiltonian.indexed_iter() {
        energy += value * density[[row, col]];
    }
    Ok(energy)
}

fn validate_global(global: AcpGlobalParameters) -> Result<()> {
    if global.coefficient_cn_scale.is_finite() {
        Ok(())
    } else {
        Err(Error::InvalidInput(
            "ACP global parameters contain non-finite values".to_string(),
        ))
    }
}

fn validate_element(element: &AcpElementParameters) -> Result<()> {
    if element.atomic_number == 0 {
        return Err(Error::InvalidInput(
            "ACP atomic number must be positive".to_string(),
        ));
    }
    if !element.average_coordination_number.is_finite()
        || element.average_coordination_number <= 0.0
    {
        return Err(Error::InvalidInput(format!(
            "ACP element {} average CN must be positive",
            element.atomic_number
        )));
    }
    if element.channels.is_empty() {
        return Err(Error::InvalidInput(format!(
            "No ACPs defined for element {}",
            element.atomic_number
        )));
    }
    for channel in &element.channels {
        validate_channel(element.atomic_number, channel)?;
    }
    Ok(())
}

fn validate_channel(atomic_number: usize, channel: &AcpChannelParameters) -> Result<()> {
    if channel.angular > MAXL {
        return Err(Error::InvalidInput(format!(
            "Invalid ACP angular momentum for element {atomic_number}: {}",
            channel.angular
        )));
    }
    if !channel.coefficient.is_finite() {
        return Err(Error::InvalidInput(format!(
            "No ACP coefficients for element {atomic_number}"
        )));
    }
    if !channel.exponent.is_finite() || channel.exponent <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "No ACP exponents for element {atomic_number}"
        )));
    }
    Ok(())
}

fn position_difference(structure: &Structure, lhs: usize, rhs: usize) -> [Real; 3] {
    let lhs = structure.positions[lhs];
    let rhs = structure.positions[rhs];
    [lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z]
}

fn dot(lhs: [Real; 3], rhs: [Real; 3]) -> Real {
    lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2]
}
