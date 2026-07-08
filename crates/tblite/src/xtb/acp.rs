//! Atomic correction potential (ACP) support for g-xTB.
//!
//! References: g-xTB paper Sec. 2.4 and SI Sec. 1.8. The SI introduces ACPs as
//! one-electron potentials analogous to ECPs (Eq. 72), evaluates their energy as
//! `Tr(H_ACP o P)` (Eq. 75c), reduces the g-xTB operator to an auxiliary-overlap
//! product `H_ACP = S_ACP S_ACP^T` (Eq. 78c), defines each auxiliary Gaussian
//! projector in Eq. 79, and scales the projector coefficient by CN in Eq. 80.
//! The closed g-xTB implementation stores the signed ACP channel level separately
//! from the auxiliary CGTO coefficient argument, giving the equivalent production
//! form `H_ACP = S_ACP diag(c_ACP) S_ACP^T`.  The Rust overlap kernel expects
//! primitive-normalized CGTO coefficients, so the unit coefficient seen at the
//! `new_cgto` call boundary is materialized with the same primitive Gaussian
//! normalization used by q-vSZP descriptors.
//!
//! `AcpParameters::from_gxtb_tables` installs the real g-xTB ACP defaults
//! extracted from the Linux x86_64 `tblite_xtb_gxtb` object. Raw generated C and
//! decompiler reports remain outside production Rust.

use crate::basis::r#type::Cgto;
use crate::basis::BasisSet;
use crate::integral::multipole_grad::multipole_grad_cgto;
use crate::integral::overlap::{overlap_cgto, MAXL, MSAO};
use crate::xtb::gxtb_xtb_param_data;
use mctc::env::{Error, Real, Result};
use mctc::io::{PeriodicBoundary, Structure};
use ndarray::{Array1, Array2, ArrayView2, ArrayView3};

/// Global atomic correction potential parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcpGlobalParameters {
    /// Global CN scaling parameter `k_ACP,CN` in g-xTB SI Eq. 80.
    pub coefficient_cn_scale: Real,
}

/// One angular-momentum ACP projector channel for an element.
///
/// In the SI notation this is one `l` channel of the auxiliary projector
/// `theta_A,l,m` from Eq. 79. The stored coefficient is the signed base channel
/// level `c_ACP,0`; `AcpModel::hamiltonian` applies the environment scaling from
/// Eq. 80 as a diagonal weight between the two auxiliary-overlap factors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcpChannelParameters {
    /// Spherical angular momentum channel.
    pub angular: usize,
    /// Signed base auxiliary projector level `c_ACP,0`.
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

/// Recovered finite ACP source product.
///
/// This object is the explicit finite-molecule source boundary for SI Eq. 78c:
/// the AO-by-auxiliary projector overlap `S_ACP`, the signed CN-scaled diagonal
/// projector levels, and the final dense `H_ACP = S_ACP diag(c_ACP) S_ACP^T`.
#[derive(Debug, Clone, PartialEq)]
pub struct AcpProjectorSource {
    /// AO-by-auxiliary overlap matrix `S_ACP`.
    pub overlap: Array2<Real>,
    /// CN-scaled signed auxiliary weights, one value per auxiliary column.
    pub weights: Array1<Real>,
    /// Dense ACP Hamiltonian contribution.
    pub hamiltonian: Array2<Real>,
}

/// Candidate contractions for periodic g-xTB ACP image handling.
///
/// The paper-level ACP expression is an auxiliary-overlap product, SI Eq. 78c.
/// For periodic systems the paper does not specify how a finite image set is
/// contracted at Gamma, so the recovery harness keeps the plausible contractions
/// switchable.  `Binary3dStubZero` is intentionally not a theory variant; it is
/// the Fe3O4/PBC behavior recovered from the Linux x86_64 xtb --gxtb binary,
/// where the 3D ACP overlap producer returns a zero buffer before the DGEMM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbPbcAcpContraction {
    /// Form `S_Gamma = sum_T S_T`, then `H = S_Gamma W S_Gamma^T`.
    SumOverlapThenContract,
    /// Form and sum `H = sum_T S_T W S_T^T`.
    SumImageHamiltonians,
    /// Form `H = 1/2 (S_0 W S_Gamma^T + S_Gamma W S_0^T)`.
    CentralImageSymmetric,
    /// Recovered binary-parity behavior for Fe3O4/PBC: no ACP addend.
    Binary3dStubZero,
    /// Form `H = S_0 W S_0^T`.
    CentralOnly,
}

impl Default for GxtbPbcAcpContraction {
    fn default() -> Self {
        Self::SumOverlapThenContract
    }
}

impl GxtbPbcAcpContraction {
    /// Select the recovered binary-facing ACP contraction policy for a structure.
    ///
    /// Finite molecules use the SI Eq. 78c finite projector product. Periodic
    /// systems use the recovered xTB `--gxtb` 3D ACP behavior, where the ACP
    /// producer returns an all-zero contribution before the H0 add.
    pub fn binary_for_structure(structure: &Structure) -> Self {
        if structure.periodic == PeriodicBoundary::None {
            Self::SumOverlapThenContract
        } else {
            Self::Binary3dStubZero
        }
    }

    /// Paper-aligned finite/Gamma-point extension of SI Eq. 78c.
    pub fn paper_gamma_default() -> Self {
        Self::SumOverlapThenContract
    }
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

    /// Build the ACP Hamiltonian from SI Eq. 78c.
    ///
    /// The paper writes the reduced operator as `S_ACP S_ACP^T` after
    /// symmetrically splitting the Gaussian coefficient. The closed g-xTB
    /// object instead builds unit-coefficient auxiliary CGTOs and keeps the
    /// signed channel levels in a separate matrix, which is numerically
    /// `S_ACP diag(c_ACP) S_ACP^T` and preserves negative ACP levels.
    pub fn hamiltonian(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
    ) -> Result<Array2<Real>> {
        Ok(self
            .projector_source(structure, basis, coordination_numbers)?
            .hamiltonian)
    }

    /// Build the finite-molecule ACP source product.
    ///
    /// This closes the finite ACP projector generator: the AO-by-auxiliary
    /// projector overlap is built from the finite structure, the signed
    /// CN-scaled levels are expanded to auxiliary columns, and the final
    /// Hamiltonian is contracted as `S_ACP diag(c_ACP) S_ACP^T`.
    pub fn projector_source(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
    ) -> Result<AcpProjectorSource> {
        let overlap = self.overlap_matrix(structure, basis, coordination_numbers)?;
        let weights_vec = self.auxiliary_weights(structure, coordination_numbers)?;
        let weights = Array1::from_vec(weights_vec);
        let hamiltonian = acp_hamiltonian_from_weighted_overlap(
            overlap.view(),
            weights
                .as_slice()
                .expect("owned ACP auxiliary weights are contiguous"),
        )?;
        Ok(AcpProjectorSource {
            overlap,
            weights,
            hamiltonian,
        })
    }

    /// Fixed-density finite-molecule ACP nuclear gradient.
    ///
    /// This differentiates the recovered finite ACP product
    /// `E_ACP = Tr[P S_ACP diag(c_ACP(CN)) S_ACP^T]` at fixed density.
    /// The explicit projector-overlap derivative is accumulated on the AO and
    /// auxiliary centers, while the CN-dependent coefficient derivative is
    /// applied through the supplied `dCN/dR` tensor with layout
    /// `[cartesian, moved_atom, cn_atom]`.
    pub fn fixed_density_gradient(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        density: ArrayView2<'_, Real>,
        coordination_number_derivatives: ArrayView3<'_, Real>,
    ) -> Result<Array2<Real>> {
        self.validate_inputs(structure, basis, coordination_numbers)?;
        if density.nrows() != basis.nao || density.ncols() != basis.nao {
            return Err(Error::InvalidInput(format!(
                "ACP fixed-density gradient needs a {}x{} density matrix, got {:?}",
                basis.nao,
                basis.nao,
                density.dim()
            )));
        }
        if coordination_number_derivatives.dim() != (3, structure.natoms, structure.natoms) {
            return Err(Error::InvalidInput(format!(
                "ACP fixed-density gradient needs dCN/dR with shape (3, {}, {}), got {:?}",
                structure.natoms,
                structure.natoms,
                coordination_number_derivatives.dim()
            )));
        }

        let source = self.projector_source(structure, basis, coordination_numbers)?;
        let projected = density.dot(&source.overlap);
        let mut gradient = Array2::zeros((structure.natoms, 3));

        let ntypes = basis.nsh_id.len().max(1);
        let mut aux_offset = 0usize;
        for aux_atom in 0..structure.natoms {
            let element =
                self.element_parameters(structure.elements[aux_atom].atomic_number() as usize)?;
            for channel in &element.channels {
                let aux_cgto = Cgto {
                    angular: channel.angular,
                    nprim: 1,
                    exponents: vec![channel.exponent],
                    coefficients: vec![acp_primitive_gaussian_normalization(
                        channel.angular,
                        channel.exponent,
                    )?],
                    gamma: 0.0,
                };
                let naux_channel = MSAO[channel.angular];

                for ao_atom in 0..structure.natoms {
                    let shell_start = basis.ish_at[ao_atom];
                    let nshell = basis.nsh_at[ao_atom];
                    let vec = position_difference(structure, ao_atom, aux_atom);
                    let r2 = dot(vec, vec);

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
                                    "missing AO CGTO for ACP gradient atom {ao_atom} shell {local_shell}"
                                ))
                            })?;
                        let (_s, _d, _q, dstmp, _dd_i, _dd_j, _dq_i, _dq_j) =
                            multipole_grad_cgto(&aux_cgto, ao_cgto, r2, &vec, basis.intcut);
                        let ao_offset = basis.iao_sh[global_shell];
                        let nao_shell = basis.nao_sh[global_shell];

                        for aux_func in 0..naux_channel {
                            let aux_col = aux_offset + aux_func;
                            let weight = source.weights[aux_col];
                            for ao_func in 0..nao_shell {
                                let ao_row = ao_offset + ao_func;
                                let prefactor = 2.0 * weight * projected[[ao_row, aux_col]];
                                for dir in 0..3 {
                                    let d_overlap = dstmp[dir][[aux_func, ao_func]];
                                    gradient[[ao_atom, dir]] += prefactor * d_overlap;
                                    gradient[[aux_atom, dir]] -= prefactor * d_overlap;
                                }
                            }
                        }
                    }
                }

                aux_offset += naux_channel;
            }
        }

        let weight_derivatives = self.auxiliary_weight_cn_derivatives(structure)?;
        let d_edcn = acp_energy_cn_derivative_from_weighted_overlap(
            source.overlap.view(),
            weight_derivatives.view(),
            density,
        )?;
        for moved_atom in 0..structure.natoms {
            for cn_atom in 0..structure.natoms {
                let response = d_edcn[cn_atom];
                if response.abs() <= 0.0 {
                    continue;
                }
                for dir in 0..3 {
                    gradient[[moved_atom, dir]] +=
                        response * coordination_number_derivatives[[dir, moved_atom, cn_atom]];
                }
            }
        }

        Ok(gradient)
    }

    /// Build the periodic ACP Hamiltonian from an explicit lattice-image set.
    ///
    /// The default is the paper-faithful Gamma-point hypothesis: first form the
    /// lattice-summed AO-by-auxiliary overlap `S_ACP^Gamma = sum_T S_ACP(T)` and
    /// then apply the recovered dense product
    /// `H_ACP = S_ACP^Gamma diag(c_ACP) S_ACP^{Gamma,T}`.
    pub fn hamiltonian_with_translations(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        translations: ArrayView2<'_, Real>,
    ) -> Result<Array2<Real>> {
        self.hamiltonian_with_translations_and_contraction(
            structure,
            basis,
            coordination_numbers,
            translations,
            GxtbPbcAcpContraction::SumOverlapThenContract,
        )
    }

    /// Build the periodic ACP Hamiltonian with an explicit contraction policy.
    ///
    /// `Binary3dStubZero` is retained only as a binary-parity switch for the
    /// recovered xtb --gxtb Fe3O4/PBC behavior.  The other variants are the
    /// plausible lattice contractions of SI Eq. 78c for theory-aligned work.
    pub fn hamiltonian_with_translations_and_contraction(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        translations: ArrayView2<'_, Real>,
        contraction: GxtbPbcAcpContraction,
    ) -> Result<Array2<Real>> {
        self.validate_inputs(structure, basis, coordination_numbers)?;
        validate_translation_rows(translations)?;
        let weights = self.auxiliary_weights(structure, coordination_numbers)?;

        match contraction {
            GxtbPbcAcpContraction::SumOverlapThenContract => self
                .hamiltonian_from_lattice_summed_overlap(
                    structure,
                    basis,
                    coordination_numbers,
                    translations,
                    &weights,
                ),
            GxtbPbcAcpContraction::SumImageHamiltonians => self
                .hamiltonian_from_image_hamiltonian_sum(structure, basis, translations, &weights),
            GxtbPbcAcpContraction::CentralImageSymmetric => self
                .hamiltonian_from_central_image_symmetric_overlap(
                    structure,
                    basis,
                    coordination_numbers,
                    translations,
                    &weights,
                ),
            GxtbPbcAcpContraction::Binary3dStubZero => Ok(Array2::zeros((basis.nao, basis.nao))),
            GxtbPbcAcpContraction::CentralOnly => {
                self.hamiltonian(structure, basis, coordination_numbers)
            }
        }
    }

    /// Build the AO-by-auxiliary ACP overlap matrix `S_ACP`.
    ///
    /// Rows are production AOs and columns are the auxiliary functions
    /// `theta_A,l,m` from SI Eq. 79. The closed g-xTB `add_acp` slice passes a
    /// unit contraction coefficient to `new_cgto` and stores `ps_acp_level`
    /// separately; therefore the signed level is applied later in
    /// `AcpModel::hamiltonian`, not embedded in this overlap. The coefficient
    /// below is only the primitive normalization required by the Rust CGTO
    /// overlap convention.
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
            for channel in &element.channels {
                // SI Eq. 79: one auxiliary Gaussian projector theta_A,l,m.
                // g-xTB stores one radial Gaussian per angular channel; the
                // spherical/cartesian multiplicity comes from `MSAO[l]`.
                let aux_cgto = Cgto {
                    angular: channel.angular,
                    nprim: 1,
                    exponents: vec![channel.exponent],
                    coefficients: vec![acp_primitive_gaussian_normalization(
                        channel.angular,
                        channel.exponent,
                    )?],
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

    /// Derivative of the AO-by-auxiliary ACP overlap with respect to the
    /// q-vSZP effective-charge descriptor of one AO atom.
    ///
    /// The auxiliary projectors and CN-dependent diagonal levels are held fixed.
    /// Only the contracted AO CGTO coefficients of `atom` are differentiated.
    pub(crate) fn overlap_matrix_basis_derivative_for_atom(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        atom: usize,
        derivative_cgtos: &[Cgto],
    ) -> Result<Array2<Real>> {
        self.validate_inputs(structure, basis, coordination_numbers)?;
        if atom >= structure.natoms {
            return Err(Error::InvalidInput(format!(
                "ACP q-vSZP basis derivative atom {atom} out of range for {} atoms",
                structure.natoms
            )));
        }
        if derivative_cgtos.len() != basis.nsh_at[atom] {
            return Err(Error::InvalidInput(format!(
                "ACP q-vSZP basis derivative atom {atom} needs {} derivative shells, got {}",
                basis.nsh_at[atom],
                derivative_cgtos.len()
            )));
        }

        let naux = self.auxiliary_count(structure)?;
        let mut derivative = Array2::zeros((basis.nao, naux));
        if naux == 0 {
            return Ok(derivative);
        }

        let shell_start = basis.ish_at[atom];
        let nshell = basis.nsh_at[atom];
        let mut aux_offset = 0usize;
        for aux_atom in 0..structure.natoms {
            let element =
                self.element_parameters(structure.elements[aux_atom].atomic_number() as usize)?;
            for channel in &element.channels {
                let aux_cgto = Cgto {
                    angular: channel.angular,
                    nprim: 1,
                    exponents: vec![channel.exponent],
                    coefficients: vec![acp_primitive_gaussian_normalization(
                        channel.angular,
                        channel.exponent,
                    )?],
                    gamma: 0.0,
                };
                let naux_channel = MSAO[channel.angular];
                let vec = position_difference(structure, atom, aux_atom);
                let r2 = dot(vec, vec);

                for local_shell in 0..nshell {
                    let global_shell = shell_start + local_shell;
                    let ao_cgto = derivative_cgtos.get(local_shell).ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing ACP q-vSZP basis derivative CGTO for atom {atom} shell {local_shell}"
                        ))
                    })?;
                    let block = overlap_cgto(&aux_cgto, ao_cgto, r2, &vec, basis.intcut);
                    let ao_offset = basis.iao_sh[global_shell];
                    let nao_shell = basis.nao_sh[global_shell];

                    for aux_func in 0..naux_channel {
                        for ao_func in 0..nao_shell {
                            derivative[[ao_offset + ao_func, aux_offset + aux_func]] =
                                block[[aux_func, ao_func]];
                        }
                    }
                }

                aux_offset += naux_channel;
            }
        }

        Ok(derivative)
    }

    fn hamiltonian_from_lattice_summed_overlap(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        _coordination_numbers: &[Real],
        translations: ArrayView2<'_, Real>,
        weights: &[Real],
    ) -> Result<Array2<Real>> {
        let overlap = self.overlap_matrix_with_translations(structure, basis, translations)?;
        acp_hamiltonian_from_weighted_overlap(overlap.view(), weights)
    }

    fn hamiltonian_from_image_hamiltonian_sum(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        translations: ArrayView2<'_, Real>,
        weights: &[Real],
    ) -> Result<Array2<Real>> {
        let mut hamiltonian = Array2::zeros((basis.nao, basis.nao));
        for image in 0..translations.nrows() {
            let mut translation = Array2::zeros((1, 3));
            translation[[0, 0]] = translations[[image, 0]];
            translation[[0, 1]] = translations[[image, 1]];
            translation[[0, 2]] = translations[[image, 2]];

            let overlap =
                self.overlap_matrix_with_translations(structure, basis, translation.view())?;
            let image_hamiltonian = acp_hamiltonian_from_weighted_overlap(overlap.view(), weights)?;
            hamiltonian += &image_hamiltonian;
        }
        Ok(hamiltonian)
    }

    fn hamiltonian_from_central_image_symmetric_overlap(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        translations: ArrayView2<'_, Real>,
        weights: &[Real],
    ) -> Result<Array2<Real>> {
        let central = self.overlap_matrix(structure, basis, coordination_numbers)?;
        let summed = self.overlap_matrix_with_translations(structure, basis, translations)?;
        let weighted_central = acp_weighted_overlap_columns(central.view(), weights)?;
        let mut hamiltonian = weighted_central.dot(&summed.t());
        let transpose = hamiltonian.t().to_owned();
        hamiltonian += &transpose;
        hamiltonian.mapv_inplace(|value| 0.5 * value);
        Ok(hamiltonian)
    }

    /// Build the Gamma-point AO-by-auxiliary ACP overlap from explicit images.
    ///
    /// This is the periodic analogue of SI Eq. 78c: each `S_ACP` column is the
    /// lattice sum of the overlap between a central-cell AO and the translated
    /// auxiliary projector channel.
    pub fn overlap_matrix_with_translations(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        translations: ArrayView2<'_, Real>,
    ) -> Result<Array2<Real>> {
        validate_translation_rows(translations)?;
        let naux = self.auxiliary_count(structure)?;
        let mut overlap = Array2::zeros((basis.nao, naux));
        if naux == 0 {
            return Ok(overlap);
        }
        let ntypes = basis.nsh_id.len().max(1);

        for image in 0..translations.nrows() {
            let translation = [
                translations[[image, 0]],
                translations[[image, 1]],
                translations[[image, 2]],
            ];
            let mut aux_offset = 0usize;
            for aux_atom in 0..structure.natoms {
                let element =
                    self.element_parameters(structure.elements[aux_atom].atomic_number() as usize)?;
                for channel in &element.channels {
                    let aux_cgto = Cgto {
                        angular: channel.angular,
                        nprim: 1,
                        exponents: vec![channel.exponent],
                        coefficients: vec![acp_primitive_gaussian_normalization(
                            channel.angular,
                            channel.exponent,
                        )?],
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
                            let vec = translated_position_difference(
                                structure,
                                ao_atom,
                                aux_atom,
                                translation,
                            );
                            let r2 = dot(vec, vec);
                            let block = overlap_cgto(&aux_cgto, ao_cgto, r2, &vec, basis.intcut);
                            let ao_offset = basis.iao_sh[global_shell];
                            let nao_shell = basis.nao_sh[global_shell];

                            for aux_func in 0..naux_channel {
                                for ao_func in 0..nao_shell {
                                    overlap[[ao_offset + ao_func, aux_offset + aux_func]] +=
                                        block[[aux_func, ao_func]];
                                }
                            }
                        }
                    }
                    aux_offset += naux_channel;
                }
            }
        }

        Ok(overlap)
    }

    fn auxiliary_weights(
        &self,
        structure: &Structure,
        coordination_numbers: &[Real],
    ) -> Result<Vec<Real>> {
        let mut weights = Vec::with_capacity(self.auxiliary_count(structure)?);
        for aux_atom in 0..structure.natoms {
            let element =
                self.element_parameters(structure.elements[aux_atom].atomic_number() as usize)?;
            let cn = coordination_numbers[aux_atom];
            for channel in &element.channels {
                // SI Eq. 80: c_ACP(CN_A) = c_ACP,0 *
                // (1 + k_ACP,CN * CN_A / CN_avg,A). The x64 binary keeps this
                // value as the signed diagonal level used between overlap
                // factors, matching `get_acp`'s `S^T * weighted_S` DGEMM.
                let level = acp_scaled_projector_coefficient(
                    channel.coefficient,
                    cn,
                    element.average_coordination_number,
                    self.parameters.global.coefficient_cn_scale,
                )?;
                for _ in 0..MSAO[channel.angular] {
                    weights.push(level);
                }
            }
        }
        Ok(weights)
    }

    /// Expand SI Eq. 80 `dc_ACP/dCN_A` derivatives to auxiliary columns.
    ///
    /// This is the CN-dependent part of the ACP gradient/potential chain:
    /// `dH_ACP/dCN_A = S_ACP diag(dc_ACP/dCN_A) S_ACP^T`. The Cartesian
    /// gradient path still has to multiply this scalar response by the chosen
    /// CN derivative and by the explicit binary-compatibility gradient wiring.
    pub fn auxiliary_weight_cn_derivatives(&self, structure: &Structure) -> Result<Array2<Real>> {
        if structure.natoms != structure.elements.len()
            || structure.natoms != structure.positions.len()
        {
            return Err(Error::InvalidInput(
                "ACP structure atom count is inconsistent".to_string(),
            ));
        }

        let naux = self.auxiliary_count(structure)?;
        let mut derivatives = Array2::zeros((structure.natoms, naux));
        let mut aux_offset = 0usize;
        for aux_atom in 0..structure.natoms {
            let element =
                self.element_parameters(structure.elements[aux_atom].atomic_number() as usize)?;
            for channel in &element.channels {
                let derivative = acp_scaled_projector_coefficient_cn_derivative(
                    channel.coefficient,
                    element.average_coordination_number,
                    self.parameters.global.coefficient_cn_scale,
                )?;
                let naux_channel = MSAO[channel.angular];
                for aux_func in 0..naux_channel {
                    derivatives[[aux_atom, aux_offset + aux_func]] = derivative;
                }
                aux_offset += naux_channel;
            }
        }

        Ok(derivatives)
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
/// Recovery ledger, 2026-07:
/// This is the SI Eq. 80 ACP coefficient response.  It is CN-driven rather than
/// density-matrix driven; accepted-density replay changes ACP through the
/// descriptor basis while holding this internal-CN projector scale fixed.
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

/// Derivative of SI Eq. 80 with respect to the atom coordination number.
///
/// `d c_ACP(CN_A) / d CN_A = c_ACP,0 * k_ACP,CN / CN_avg,A`.
pub fn acp_scaled_projector_coefficient_cn_derivative(
    coefficient: Real,
    average_coordination_number: Real,
    coefficient_cn_scale: Real,
) -> Result<Real> {
    if !coefficient.is_finite()
        || !average_coordination_number.is_finite()
        || !coefficient_cn_scale.is_finite()
    {
        return Err(Error::InvalidInput(
            "ACP coefficient derivative inputs must be finite".to_string(),
        ));
    }
    if average_coordination_number <= 0.0 {
        return Err(Error::InvalidInput(
            "ACP average coordination number must be positive".to_string(),
        ));
    }

    Ok(coefficient * coefficient_cn_scale / average_coordination_number)
}

fn acp_weighted_overlap_columns(
    overlap: ArrayView2<'_, Real>,
    weights: &[Real],
) -> Result<Array2<Real>> {
    if overlap.ncols() != weights.len() {
        return Err(Error::InvalidInput(format!(
            "ACP weighted overlap needs {} weights, got {}",
            overlap.ncols(),
            weights.len()
        )));
    }
    if !weights.iter().all(|weight| weight.is_finite()) {
        return Err(Error::InvalidInput(
            "ACP weighted overlap contains non-finite weights".to_string(),
        ));
    }

    let mut weighted = overlap.to_owned();
    for aux in 0..weighted.ncols() {
        let weight = weights[aux];
        for row in 0..weighted.nrows() {
            weighted[[row, aux]] *= weight;
        }
    }
    Ok(weighted)
}

/// Build `H_ACP = S_ACP S_ACP^T` from an AO-by-auxiliary overlap matrix.
///
/// This is the reduced g-xTB ACP Hamiltonian in SI Eq. 78c after moving from the
/// spherical projector expression to the auxiliary matrix representation.
pub fn acp_hamiltonian_from_overlap(overlap: ArrayView2<'_, Real>) -> Array2<Real> {
    overlap.dot(&overlap.t())
}

/// Build `H_ACP = S_ACP diag(c_ACP) S_ACP^T` from an AO-by-auxiliary overlap.
///
/// This is the production g-xTB form observed in the x64 `get_acp` object: the
/// auxiliary overlap is built from unit-coefficient CGTOs and the signed
/// `ps_acp_level` values weight each auxiliary column before the final DGEMM.
pub fn acp_hamiltonian_from_weighted_overlap(
    overlap: ArrayView2<'_, Real>,
    weights: &[Real],
) -> Result<Array2<Real>> {
    if overlap.ncols() != weights.len() {
        return Err(Error::InvalidInput(format!(
            "ACP weighted Hamiltonian needs {} weights, got {}",
            overlap.ncols(),
            weights.len()
        )));
    }
    if !weights.iter().all(|weight| weight.is_finite()) {
        return Err(Error::InvalidInput(
            "ACP weighted Hamiltonian contains non-finite weights".to_string(),
        ));
    }

    let nao = overlap.nrows();
    let mut hamiltonian = Array2::zeros((nao, nao));
    for aux in 0..overlap.ncols() {
        let weight = weights[aux];
        if weight == 0.0 {
            continue;
        }
        for row in 0..nao {
            let left = overlap[[row, aux]] * weight;
            if left == 0.0 {
                continue;
            }
            for col in 0..nao {
                hamiltonian[[row, col]] += left * overlap[[col, aux]];
            }
        }
    }

    Ok(hamiltonian)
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

/// Contract `dH_ACP/dCN_A` with an AO density matrix.
///
/// With `H_ACP = S_ACP diag(c_ACP) S_ACP^T`, SI Eq. 75c gives
/// `dE_ACP/dCN_A = sum_r dc_r/dCN_A * sum_mu,nu S_mu,r P_mu,nu S_nu,r`.
/// The `weight_derivatives_by_atom` matrix is atom-by-auxiliary and is usually
/// produced by [`AcpModel::auxiliary_weight_cn_derivatives`].
pub fn acp_energy_cn_derivative_from_weighted_overlap(
    overlap: ArrayView2<'_, Real>,
    weight_derivatives_by_atom: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
) -> Result<Array1<Real>> {
    if density.nrows() != density.ncols() || density.nrows() != overlap.nrows() {
        return Err(Error::InvalidInput(format!(
            "ACP CN derivative needs density shape {:?} compatible with overlap shape {:?}",
            density.dim(),
            overlap.dim()
        )));
    }
    if weight_derivatives_by_atom.ncols() != overlap.ncols() {
        return Err(Error::InvalidInput(format!(
            "ACP CN derivative needs {} auxiliary derivative columns, got {}",
            overlap.ncols(),
            weight_derivatives_by_atom.ncols()
        )));
    }
    if !overlap.iter().all(|value| value.is_finite())
        || !density.iter().all(|value| value.is_finite())
        || !weight_derivatives_by_atom
            .iter()
            .all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(
            "ACP CN derivative inputs must be finite".to_string(),
        ));
    }

    let mut derivative = Array1::zeros(weight_derivatives_by_atom.nrows());
    for aux in 0..overlap.ncols() {
        let mut density_projection = 0.0;
        for row in 0..overlap.nrows() {
            let left = overlap[[row, aux]];
            if left == 0.0 {
                continue;
            }
            for col in 0..overlap.nrows() {
                density_projection += left * density[[row, col]] * overlap[[col, aux]];
            }
        }
        if density_projection == 0.0 {
            continue;
        }
        for atom in 0..weight_derivatives_by_atom.nrows() {
            derivative[atom] += weight_derivatives_by_atom[[atom, aux]] * density_projection;
        }
    }

    Ok(derivative)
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

/// Primitive normalization recovered from the binary `set_acp_prim_` helper.
///
/// The decompiled routine computes `(2*xi/pi)^(3/4) * sqrt((4*xi)^l / (2l-1)!!)`
/// for the auxiliary Gaussian before the signed ACP channel level is applied as
/// the diagonal weight in `H_ACP = S_ACP diag(c_ACP) S_ACP^T`.
pub fn acp_primitive_gaussian_normalization(angular: usize, exponent: Real) -> Result<Real> {
    const DFACT: [Real; 8] = [1.0, 1.0, 3.0, 15.0, 105.0, 945.0, 10395.0, 135135.0];
    if angular >= DFACT.len() {
        return Err(Error::InvalidInput(format!(
            "ACP primitive normalization does not cover angular momentum {angular}"
        )));
    }
    if exponent <= 0.0 || !exponent.is_finite() {
        return Err(Error::InvalidInput(format!(
            "ACP primitive normalization received invalid exponent {exponent}"
        )));
    }

    Ok((2.0 * exponent / std::f64::consts::PI).powf(0.75)
        * (4.0 * exponent).sqrt().powi(angular as i32)
        / DFACT[angular].sqrt())
}

fn position_difference(structure: &Structure, lhs: usize, rhs: usize) -> [Real; 3] {
    translated_position_difference(structure, lhs, rhs, [0.0, 0.0, 0.0])
}

fn translated_position_difference(
    structure: &Structure,
    lhs: usize,
    rhs: usize,
    translation: [Real; 3],
) -> [Real; 3] {
    let lhs = structure.positions[lhs];
    let rhs = structure.positions[rhs];
    [
        lhs.x - rhs.x - translation[0],
        lhs.y - rhs.y - translation[1],
        lhs.z - rhs.z - translation[2],
    ]
}

fn validate_translation_rows(translations: ArrayView2<'_, Real>) -> Result<()> {
    if translations.ncols() != 3 {
        return Err(Error::InvalidInput(format!(
            "ACP translations must have 3 columns, got {}",
            translations.ncols()
        )));
    }
    if !translations.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(
            "ACP translations contain non-finite values".to_string(),
        ));
    }
    Ok(())
}

fn dot(lhs: [Real; 3], rhs: [Real; 3]) -> Real {
    lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2]
}
