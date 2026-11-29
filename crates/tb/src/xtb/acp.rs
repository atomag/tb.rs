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
use crate::integral::overlap::{
    overlap_cgto, overlap_grad_and_right_coefficient_derivative_weighted_contract_cgto,
    overlap_grad_cgto, MAXL, MSAO,
};
use crate::xtb::gxtb_xtb_param_data;
use mctc::env::{Error, Real, Result};
use mctc::io::{PeriodicBoundary, Structure};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayView3, Axis};

mod curvature;
pub(crate) use curvature::AcpNuclearResponse;
mod periodic;
mod projection;
pub(crate) use periodic::AcpPeriodicResponse;

const ACP_PROJECT_MIN_TOTAL_TERMS: usize = 1_000_000;
const ACP_PROJECT_MIN_TERMS_PER_WORKER: usize = 500_000;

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

/// One nonzero AO-shell by auxiliary-channel block of `S_ACP`.
///
/// Values keep the integral kernel's native `[auxiliary, AO]` orientation.
/// Fully screened shell pairs have no block at all.
#[derive(Debug, Clone, PartialEq)]
struct AcpProjectorOverlapBlock {
    ao_offset: usize,
    aux_offset: usize,
    values: Array2<Real>,
}

/// Recovered finite ACP source product.
///
/// This object is the explicit finite-molecule source boundary for SI Eq. 78c.
/// It retains only screened shell blocks of the AO-by-auxiliary projector
/// overlap and the signed CN-scaled diagonal levels. The dense `H_ACP` is
/// consumed into the combined one-electron owner during preparation and is not
/// duplicated here.
#[derive(Debug, Clone, PartialEq)]
pub struct AcpProjectorSource {
    nao: usize,
    naux: usize,
    overlap_blocks: Vec<AcpProjectorOverlapBlock>,
    /// Number of sparse multiply-add terms needed for one output AO row.
    projection_terms_per_target: usize,
    /// CN-scaled signed auxiliary weights, one value per auxiliary column.
    pub weights: Array1<Real>,
    /// Exact image support used by the periodic forward projector.
    periodic_images: Option<Vec<[Real; 3]>>,
}

impl AcpProjectorSource {
    pub fn nao(&self) -> usize {
        self.nao
    }

    pub fn naux(&self) -> usize {
        self.naux
    }

    pub fn overlap_block_count(&self) -> usize {
        self.overlap_blocks.len()
    }

    /// Materialize `S_ACP` for diagnostics and public replay only.
    ///
    /// Normal runtime uses sparse shell blocks for Hamiltonian and derivative
    /// contractions.
    pub fn materialize_overlap(&self) -> Array2<Real> {
        let mut overlap = Array2::zeros((self.nao, self.naux));
        for block in &self.overlap_blocks {
            for aux in 0..block.values.nrows() {
                for ao in 0..block.values.ncols() {
                    overlap[[block.ao_offset + ao, block.aux_offset + aux]] =
                        block.values[[aux, ao]];
                }
            }
        }
        overlap
    }

    /// Form `P*S_ACP` without allocating the dense sparse source matrix.
    pub fn project_density(&self, density: ArrayView2<'_, Real>) -> Result<Array2<Real>> {
        if density.dim() != (self.nao, self.nao) {
            return Err(Error::InvalidInput(format!(
                "ACP sparse projection needs density shape ({}, {}), got {:?}",
                self.nao,
                self.nao,
                density.dim()
            )));
        }
        if !density.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "ACP sparse projection density contains non-finite values".to_string(),
            ));
        }
        let mut projected = Array2::zeros((self.nao, self.naux));
        let total_terms = self.nao.saturating_mul(self.projection_terms_per_target);
        if total_terms < ACP_PROJECT_MIN_TOTAL_TERMS {
            self.project_density_generic_serial(density, &mut projected);
            return Ok(projected);
        }

        let Some(density_data) = density.as_slice() else {
            self.project_density_generic_serial(density, &mut projected);
            return Ok(projected);
        };
        let workers =
            crate::parallel::thread_count(self.nao, total_terms, ACP_PROJECT_MIN_TERMS_PER_WORKER);
        if workers == 1 {
            self.project_density_slice_rows(
                density_data,
                projected
                    .as_slice_mut()
                    .expect("ACP projection output must be standard-layout"),
                0,
                self.nao,
            );
        } else {
            self.project_density_slice_rows_parallel(density_data, &mut projected, workers);
        }
        Ok(projected)
    }

    fn project_density_generic_serial(
        &self,
        density: ArrayView2<'_, Real>,
        projected: &mut Array2<Real>,
    ) {
        for block in &self.overlap_blocks {
            for target_ao in 0..self.nao {
                for aux in 0..block.values.nrows() {
                    let mut contribution = 0.0;
                    for source_ao in 0..block.values.ncols() {
                        contribution += density[[target_ao, block.ao_offset + source_ao]]
                            * block.values[[aux, source_ao]];
                    }
                    projected[[target_ao, block.aux_offset + aux]] += contribution;
                }
            }
        }
    }

    fn project_density_slice_rows(
        &self,
        density_data: &[Real],
        output_data: &mut [Real],
        first_target: usize,
        row_count: usize,
    ) {
        debug_assert_eq!(density_data.len(), self.nao * self.nao);
        debug_assert_eq!(output_data.len(), row_count * self.naux);
        for block in &self.overlap_blocks {
            let nsource = block.values.ncols();
            let naux_block = block.values.nrows();
            let block_data = block
                .values
                .as_slice()
                .expect("ACP sparse overlap blocks must be standard-layout");
            for local_target in 0..row_count {
                let target_ao = first_target + local_target;
                let density_row = &density_data[target_ao * self.nao..(target_ao + 1) * self.nao];
                let output_row =
                    &mut output_data[local_target * self.naux..(local_target + 1) * self.naux];
                let density_segment = &density_row[block.ao_offset..block.ao_offset + nsource];
                for aux in 0..naux_block {
                    let values = &block_data[aux * nsource..(aux + 1) * nsource];
                    let mut contribution = 0.0;
                    for source_ao in 0..nsource {
                        contribution += density_segment[source_ao] * values[source_ao];
                    }
                    output_row[block.aux_offset + aux] += contribution;
                }
            }
        }
    }

    fn project_density_slice_rows_parallel(
        &self,
        density_data: &[Real],
        projected: &mut Array2<Real>,
        workers: usize,
    ) {
        debug_assert!(workers > 1 && workers <= self.nao);
        let chunk_rows = self.nao.div_ceil(workers);
        let chunk_count = self.nao.div_ceil(chunk_rows);
        std::thread::scope(|scope| {
            let mut caller_chunk = None;
            for (chunk_index, mut output) in projected
                .axis_chunks_iter_mut(Axis(0), chunk_rows)
                .enumerate()
            {
                let first_target = chunk_index * chunk_rows;
                if chunk_index + 1 == chunk_count {
                    caller_chunk = Some((first_target, output));
                    break;
                }
                scope.spawn(move || {
                    let row_count = output.nrows();
                    let output_data = output
                        .as_slice_mut()
                        .expect("ACP row chunks must be standard-layout");
                    self.project_density_slice_rows(
                        density_data,
                        output_data,
                        first_target,
                        row_count,
                    );
                });
            }
            if let Some((first_target, mut output)) = caller_chunk {
                let row_count = output.nrows();
                let output_data = output
                    .as_slice_mut()
                    .expect("ACP caller row chunk must be standard-layout");
                self.project_density_slice_rows(density_data, output_data, first_target, row_count);
            }
        });
    }

    /// Build `H_ACP = S_ACP diag(c_ACP) S_ACP^T` from nonzero shell blocks.
    pub fn hamiltonian(&self) -> Result<Array2<Real>> {
        let mut hamiltonian = Array2::zeros((self.nao, self.nao));
        self.accumulate_hamiltonian_into(&mut hamiltonian)?;
        Ok(hamiltonian)
    }

    /// Accumulate `H_ACP = S_ACP diag(c_ACP) S_ACP^T` in-place into `hamiltonian`.
    pub fn accumulate_hamiltonian_into(&self, hamiltonian: &mut Array2<Real>) -> Result<()> {
        if self.weights.len() != self.naux || !self.weights.iter().all(|weight| weight.is_finite())
        {
            return Err(Error::InvalidInput(format!(
                "ACP sparse source has {} weights for {} auxiliary functions",
                self.weights.len(),
                self.naux
            )));
        }
        if hamiltonian.dim() != (self.nao, self.nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB one-electron H0 dimensions {:?} and ACP dimensions {:?} do not match",
                hamiltonian.dim(),
                (self.nao, self.nao)
            )));
        }
        let mut group_start = 0usize;
        while group_start < self.overlap_blocks.len() {
            let aux_offset = self.overlap_blocks[group_start].aux_offset;
            let naux = self.overlap_blocks[group_start].values.nrows();
            let mut group_end = group_start + 1;
            while group_end < self.overlap_blocks.len()
                && self.overlap_blocks[group_end].aux_offset == aux_offset
                && self.overlap_blocks[group_end].values.nrows() == naux
            {
                group_end += 1;
            }
            for left in &self.overlap_blocks[group_start..group_end] {
                for right in &self.overlap_blocks[group_start..group_end] {
                    for left_ao in 0..left.values.ncols() {
                        for right_ao in 0..right.values.ncols() {
                            let mut value = 0.0;
                            for aux in 0..naux {
                                value += left.values[[aux, left_ao]]
                                    * self.weights[aux_offset + aux]
                                    * right.values[[aux, right_ao]];
                            }
                            hamiltonian[[left.ao_offset + left_ao, right.ao_offset + right_ao]] +=
                                value;
                        }
                    }
                }
            }
            group_start = group_end;
        }
        Ok(())
    }

    fn energy_cn_derivative_from_projected(
        &self,
        projected: ArrayView2<'_, Real>,
        weight_derivatives_by_atom: ArrayView2<'_, Real>,
    ) -> Result<Array1<Real>> {
        if projected.dim() != (self.nao, self.naux)
            || weight_derivatives_by_atom.ncols() != self.naux
        {
            return Err(Error::InvalidInput(format!(
                "ACP sparse CN derivative needs projected ({}, {}) and {} auxiliary derivative columns, got {:?} and {}",
                self.nao,
                self.naux,
                self.naux,
                projected.dim(),
                weight_derivatives_by_atom.ncols()
            )));
        }
        if !projected.iter().all(|value| value.is_finite())
            || !weight_derivatives_by_atom
                .iter()
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "ACP sparse CN derivative inputs must be finite".to_string(),
            ));
        }
        let mut density_projection = Array1::<Real>::zeros(self.naux);
        for block in &self.overlap_blocks {
            for aux in 0..block.values.nrows() {
                for ao in 0..block.values.ncols() {
                    density_projection[block.aux_offset + aux] += block.values[[aux, ao]]
                        * projected[[block.ao_offset + ao, block.aux_offset + aux]];
                }
            }
        }
        let mut derivative = Array1::zeros(weight_derivatives_by_atom.nrows());
        for aux in 0..self.naux {
            let projection = density_projection[aux];
            if projection == 0.0 {
                continue;
            }
            for atom in 0..weight_derivatives_by_atom.nrows() {
                derivative[atom] += weight_derivatives_by_atom[[atom, aux]] * projection;
            }
        }
        Ok(derivative)
    }

    #[cfg(test)]
    fn retained_dense_ao_matrix_count_for_test(&self) -> usize {
        0
    }
}

/// Product-rule split of the finite fixed-density ACP derivative.
#[derive(Debug, Clone, PartialEq)]
pub struct AcpFixedDensityGradientComponents {
    /// Derivative of the AO-by-auxiliary projector overlaps at fixed weights.
    pub auxiliary_overlap: Array2<Real>,
    /// Derivative of the CN-scaled projector weights at fixed overlaps.
    pub cn_coefficient: Array2<Real>,
}

/// Exact finite ACP derivative products sharing one AO--auxiliary traversal.
///
/// The Cartesian component differentiates nuclear centers, while the scalar
/// vector differentiates q-vSZP AO contraction coefficients atom by atom.
/// Both are contractions of SI Eq. 78c with the same prepared `P*S_ACP`
/// product and therefore share the primitive overlap recurrence exactly.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AcpFusedFixedDensityAndBasisDerivative {
    pub fixed_density: AcpFixedDensityGradientComponents,
    pub projected_overlap_basis_derivative: Array1<Real>,
}

impl AcpFixedDensityGradientComponents {
    pub fn total(&self) -> Array2<Real> {
        &self.auxiliary_overlap + &self.cn_coefficient
    }
}

/// Candidate contractions for periodic g-xTB ACP image handling.
///
/// The paper-level ACP expression is an auxiliary-overlap product, SI Eq. 78c.
/// For periodic systems the paper does not specify how a finite image set is
/// contracted at Gamma, so the recovery harness keeps the plausible contractions
/// switchable.  `ZeroPeriodicContribution` is intentionally not a theory variant; it is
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
    ZeroPeriodicContribution,
    /// Form `H = S_0 W S_0^T`.
    CentralOnly,
}

impl Default for GxtbPbcAcpContraction {
    fn default() -> Self {
        Self::SumOverlapThenContract
    }
}

impl GxtbPbcAcpContraction {
    /// Select the finite or Bloch-periodized SI Eq. 78 projector product.
    /// The historical released periodic zero stub remains an explicitly named
    /// audit contraction. It is never the physical Hamiltonian default.
    pub fn for_structure(_structure: &Structure) -> Self {
        Self::SumOverlapThenContract
    }

    /// Paper-aligned finite/Gamma-point extension of SI Eq. 78c.
    pub fn screened_gamma_default() -> Self {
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
        self.projector_source(structure, basis, coordination_numbers)?
            .hamiltonian()
    }

    /// Build the finite or Gamma-periodic ACP source product.
    /// The periodic source sums all Gaussian-supported lattice images BEFORE
    /// contracting `S_ACP diag(c_ACP) S_ACP^T`, and retains that image support
    /// for analytical responses. The finite execution path is unchanged.
    pub fn projector_source(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
    ) -> Result<AcpProjectorSource> {
        if structure.periodic != PeriodicBoundary::None {
            return self.periodic_projector_source(structure, basis, coordination_numbers);
        }
        let (naux, projection_terms_per_target, overlap_blocks) =
            self.projector_overlap_blocks(structure, basis, coordination_numbers)?;
        let weights_vec = self.auxiliary_weights(structure, coordination_numbers)?;
        let weights = Array1::from_vec(weights_vec);
        Ok(AcpProjectorSource {
            nao: basis.nao,
            naux,
            overlap_blocks,
            projection_terms_per_target,
            weights,
            periodic_images: None,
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
        Ok(self
            .fixed_density_gradient_components(
                structure,
                basis,
                coordination_numbers,
                density,
                coordination_number_derivatives,
            )?
            .total())
    }

    /// Split the fixed-density ACP derivative into the two physical owners
    /// present in SI Eqs. 78c and 80 and in the released ACP writer.
    pub fn fixed_density_gradient_components(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        density: ArrayView2<'_, Real>,
        coordination_number_derivatives: ArrayView3<'_, Real>,
    ) -> Result<AcpFixedDensityGradientComponents> {
        let source = self.projector_source(structure, basis, coordination_numbers)?;
        self.fixed_density_gradient_components_from_projector_source(
            structure,
            basis,
            coordination_numbers,
            &source,
            density,
            coordination_number_derivatives,
        )
    }

    /// Evaluate the finite ACP derivative from the immutable projector source
    /// used to assemble the forward one-electron Hamiltonian.
    ///
    /// The released ACP writer retains this overlap/weight product across the
    /// forward and derivative boundaries. Normal g-xTB runtime uses this entry
    /// point to avoid rebuilding the same AO-by-auxiliary integrals after SCF.
    pub fn fixed_density_gradient_components_from_projector_source(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        source: &AcpProjectorSource,
        density: ArrayView2<'_, Real>,
        coordination_number_derivatives: ArrayView3<'_, Real>,
    ) -> Result<AcpFixedDensityGradientComponents> {
        Ok(self
            .fixed_density_gradient_components_and_basis_derivative_impl(
                structure,
                basis,
                coordination_numbers,
                source,
                density,
                coordination_number_derivatives,
                None,
            )?
            .fixed_density)
    }

    /// Evaluate the finite Cartesian ACP derivative and all q-vSZP
    /// coefficient derivatives in one AO--auxiliary shell traversal.
    ///
    /// This is an execution fusion only: both outputs retain the equations,
    /// weights, screening, and contraction order of their independent entry
    /// points.  Normal finite g-xTB uses it because both owners consume the
    /// same final charge density and prepared projector source.
    pub(crate) fn fixed_density_gradient_components_and_basis_derivative_from_projector_source(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        source: &AcpProjectorSource,
        density: ArrayView2<'_, Real>,
        coordination_number_derivatives: ArrayView3<'_, Real>,
        derivative_cgtos: &[Vec<Cgto>],
    ) -> Result<AcpFusedFixedDensityAndBasisDerivative> {
        self.fixed_density_gradient_components_and_basis_derivative_impl(
            structure,
            basis,
            coordination_numbers,
            source,
            density,
            coordination_number_derivatives,
            Some(derivative_cgtos),
        )
    }

    fn fixed_density_gradient_components_and_basis_derivative_impl(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        source: &AcpProjectorSource,
        density: ArrayView2<'_, Real>,
        coordination_number_derivatives: ArrayView3<'_, Real>,
        derivative_cgtos: Option<&[Vec<Cgto>]>,
    ) -> Result<AcpFusedFixedDensityAndBasisDerivative> {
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

        if source.nao != basis.nao || source.weights.len() != source.naux {
            return Err(Error::InvalidInput(format!(
                "prepared sparse ACP projector source is incompatible with basis: S=({}, {}), weights={}, nao={}",
                source.nao,
                source.naux,
                source.weights.len(),
                basis.nao
            )));
        }
        if let Some(derivative_cgtos) = derivative_cgtos {
            if derivative_cgtos.len() != structure.natoms {
                return Err(Error::InvalidInput(format!(
                    "fused ACP derivative needs {} atomic CGTO groups, got {}",
                    structure.natoms,
                    derivative_cgtos.len()
                )));
            }
            for (atom, shells) in derivative_cgtos.iter().enumerate() {
                if shells.len() != basis.nsh_at[atom] {
                    return Err(Error::InvalidInput(format!(
                        "fused ACP derivative atom {atom} needs {} derivative shells, got {}",
                        basis.nsh_at[atom],
                        shells.len()
                    )));
                }
            }
        }
        let auxiliary_atom_counts = structure
            .elements
            .iter()
            .map(|element| {
                Ok(self
                    .element_parameters(element.atomic_number() as usize)?
                    .channels
                    .iter()
                    .map(|channel| MSAO[channel.angular])
                    .sum())
            })
            .collect::<Result<Vec<usize>>>()?;
        let projected = source.project_density_on_support(density, &auxiliary_atom_counts)?;
        let mut auxiliary_overlap = Array2::zeros((structure.natoms, 3));
        let mut projected_overlap_basis_derivative = Array1::zeros(structure.natoms);
        let mut projected_offset = 0;
        let mut block_index = 0;

        {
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
                            // The source-translated overlap-gradient recurrence skips a primitive pair when
                            // `a_i*a_j*r^2/(a_i+a_j) > intcut`. If every primitive
                            // pair is skipped, all eight returned blocks are exact
                            // zeros; avoid allocating and transforming those zero
                            // tensors for distant molecule copies.
                            if acp_cgto_pair_fully_screened(&aux_cgto, ao_cgto, r2, basis.intcut) {
                                continue;
                            }
                            let ao_offset = basis.iao_sh[global_shell];
                            let nao_shell = basis.nao_sh[global_shell];
                            let block =
                                source.overlap_blocks.get(block_index).ok_or_else(|| {
                                    Error::InvalidInput(
                                        "ACP derivative support differs from its prepared source"
                                            .to_string(),
                                    )
                                })?;
                            if block.ao_offset != ao_offset
                                || block.aux_offset != aux_offset
                                || block.values.dim() != (naux_channel, nao_shell)
                            {
                                return Err(Error::InvalidInput(
                                    "ACP derivative support differs from its prepared source"
                                        .to_string(),
                                ));
                            }
                            let projected_block =
                                &projected[projected_offset..projected_offset + block.values.len()];
                            projected_offset += block.values.len();
                            block_index += 1;

                            if let Some(derivative_cgtos) = derivative_cgtos {
                                const MAX_SPHERICAL_PAIR: usize = MSAO[4] * MSAO[4];
                                let weight_count = naux_channel * nao_shell;
                                debug_assert!(weight_count <= MAX_SPHERICAL_PAIR);
                                let mut shell_weights = [0.0; MAX_SPHERICAL_PAIR];
                                for aux_func in 0..naux_channel {
                                    let aux_col = aux_offset + aux_func;
                                    let weight = source.weights[aux_col];
                                    for ao_func in 0..nao_shell {
                                        shell_weights[aux_func * nao_shell + ao_func] = 2.0
                                            * weight
                                            * projected_block[aux_func * nao_shell + ao_func];
                                    }
                                }
                                let (gradient_adjoint, basis_derivative_adjoint) =
                                overlap_grad_and_right_coefficient_derivative_weighted_contract_cgto(
                                    &aux_cgto,
                                    ao_cgto,
                                    &derivative_cgtos[ao_atom][local_shell],
                                    r2,
                                    &vec,
                                    basis.intcut,
                                    &shell_weights[..weight_count],
                                )?;
                                projected_overlap_basis_derivative[ao_atom] +=
                                    basis_derivative_adjoint;
                                for dir in 0..3 {
                                    auxiliary_overlap[[ao_atom, dir]] += gradient_adjoint[dir];
                                    auxiliary_overlap[[aux_atom, dir]] -= gradient_adjoint[dir];
                                }
                            } else {
                                let (_overlap, dstmp) =
                                    overlap_grad_cgto(&aux_cgto, ao_cgto, r2, &vec, basis.intcut);
                                for aux_func in 0..naux_channel {
                                    let aux_col = aux_offset + aux_func;
                                    let weight = source.weights[aux_col];
                                    for ao_func in 0..nao_shell {
                                        let prefactor = 2.0
                                            * weight
                                            * projected_block[aux_func * nao_shell + ao_func];
                                        for dir in 0..3 {
                                            let d_overlap = dstmp[dir][[aux_func, ao_func]];
                                            auxiliary_overlap[[ao_atom, dir]] +=
                                                prefactor * d_overlap;
                                            auxiliary_overlap[[aux_atom, dir]] -=
                                                prefactor * d_overlap;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    aux_offset += naux_channel;
                }
            }
        }
        if block_index != source.overlap_blocks.len() || projected_offset != projected.len() {
            return Err(Error::InvalidInput(
                "ACP derivative support differs from its prepared source".to_string(),
            ));
        }

        let weight_derivatives = self.auxiliary_weight_cn_derivatives(structure)?;
        let d_edcn = source.energy_cn_derivative_from_supported_projection(
            &projected,
            weight_derivatives.view(),
        )?;
        let mut cn_coefficient = Array2::zeros((structure.natoms, 3));
        for moved_atom in 0..structure.natoms {
            for cn_atom in 0..structure.natoms {
                let response = d_edcn[cn_atom];
                if response.abs() <= 0.0 {
                    continue;
                }
                for dir in 0..3 {
                    cn_coefficient[[moved_atom, dir]] +=
                        response * coordination_number_derivatives[[dir, moved_atom, cn_atom]];
                }
            }
        }

        Ok(AcpFusedFixedDensityAndBasisDerivative {
            fixed_density: AcpFixedDensityGradientComponents {
                auxiliary_overlap,
                cn_coefficient,
            },
            projected_overlap_basis_derivative,
        })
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
    /// `ZeroPeriodicContribution` is retained only as a binary-parity switch for the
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
            GxtbPbcAcpContraction::ZeroPeriodicContribution => {
                Ok(Array2::zeros((basis.nao, basis.nao)))
            }
            GxtbPbcAcpContraction::CentralOnly => {
                let overlap = self.overlap_matrix(structure, basis, coordination_numbers)?;
                acp_hamiltonian_from_weighted_overlap(overlap.view(), &weights)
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
        let (naux, projection_terms_per_target, overlap_blocks) =
            self.projector_overlap_blocks(structure, basis, coordination_numbers)?;
        Ok(AcpProjectorSource {
            nao: basis.nao,
            naux,
            overlap_blocks,
            projection_terms_per_target,
            weights: Array1::zeros(naux),
            periodic_images: None,
        }
        .materialize_overlap())
    }

    fn projector_overlap_blocks(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
    ) -> Result<(usize, usize, Vec<AcpProjectorOverlapBlock>)> {
        self.validate_inputs(structure, basis, coordination_numbers)?;

        let naux = self.auxiliary_count(structure)?;
        if naux == 0 {
            return Ok((0, 0, Vec::new()));
        }

        let mut overlap_blocks = Vec::new();
        let mut projection_terms_per_target = 0usize;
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
                        // Every primitive pair is exactly skipped by the
                        // checked-in overlap recurrence beyond this boundary.
                        // Avoid allocating and transforming an all-zero shell
                        // block, which is common for replicated molecules.
                        if acp_cgto_pair_fully_screened(&aux_cgto, ao_cgto, r2, basis.intcut) {
                            continue;
                        }
                        let block = overlap_cgto(&aux_cgto, ao_cgto, r2, &vec, basis.intcut);
                        let ao_offset = basis.iao_sh[global_shell];
                        debug_assert_eq!(block.dim(), (naux_channel, basis.nao_sh[global_shell]));
                        projection_terms_per_target =
                            projection_terms_per_target.saturating_add(block.len());
                        overlap_blocks.push(AcpProjectorOverlapBlock {
                            ao_offset,
                            aux_offset,
                            values: block,
                        });
                    }
                }

                aux_offset += naux_channel;
            }
        }

        Ok((naux, projection_terms_per_target, overlap_blocks))
    }

    /// Derivative of the AO-by-auxiliary ACP overlap with respect to the
    /// q-vSZP effective-charge descriptor of one AO atom.
    ///
    /// The auxiliary projectors and CN-dependent diagonal levels are held fixed.
    /// Only the contracted AO CGTO coefficients of `atom` are differentiated.
    #[cfg(test)]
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

    /// Contract the q-vSZP AO-basis derivative of `S_ACP` directly with the
    /// already formed `P S_ACP` product from SI Eq. 75c.
    ///
    /// Only rows owned by `atom` can be nonzero.  The former runtime route
    /// materialized a full `nao x naux` zero matrix for every atom before
    /// immediately reducing it to this scalar.  This traversal performs the
    /// same shell-local overlap calls and summation order without that matrix.
    pub(crate) fn projected_overlap_basis_derivative_energy_for_atom(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        atom: usize,
        derivative_cgtos: &[Cgto],
        projected: ArrayView2<'_, Real>,
        weights: ArrayView1<'_, Real>,
    ) -> Result<Real> {
        self.validate_inputs(structure, basis, coordination_numbers)?;
        if atom >= structure.natoms {
            return Err(Error::InvalidInput(format!(
                "ACP q-vSZP contracted derivative atom {atom} out of range for {} atoms",
                structure.natoms
            )));
        }
        if derivative_cgtos.len() != basis.nsh_at[atom] {
            return Err(Error::InvalidInput(format!(
                "ACP q-vSZP contracted derivative atom {atom} needs {} derivative shells, got {}",
                basis.nsh_at[atom],
                derivative_cgtos.len()
            )));
        }
        let naux = self.auxiliary_count(structure)?;
        if projected.dim() != (basis.nao, naux) || weights.len() != naux {
            return Err(Error::InvalidInput(format!(
                "ACP q-vSZP contracted derivative needs projected shape ({}, {naux}) and {naux} weights, got {:?} and {}",
                basis.nao,
                projected.dim(),
                weights.len()
            )));
        }
        if !projected.iter().all(|value| value.is_finite())
            || !weights.iter().all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "ACP q-vSZP contracted derivative inputs must be finite".to_string(),
            ));
        }

        let shell_start = basis.ish_at[atom];
        let nshell = basis.nsh_at[atom];
        let mut value = 0.0;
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

                for (local_shell, ao_cgto) in derivative_cgtos.iter().enumerate().take(nshell) {
                    if acp_cgto_pair_fully_screened(&aux_cgto, ao_cgto, r2, basis.intcut) {
                        continue;
                    }
                    let global_shell = shell_start + local_shell;
                    let block = overlap_cgto(&aux_cgto, ao_cgto, r2, &vec, basis.intcut);
                    let ao_offset = basis.iao_sh[global_shell];
                    let nao_shell = basis.nao_sh[global_shell];

                    for aux_func in 0..naux_channel {
                        let aux_col = aux_offset + aux_func;
                        let weight = weights[aux_col];
                        if weight == 0.0 {
                            continue;
                        }
                        for ao_func in 0..nao_shell {
                            let ao_row = ao_offset + ao_func;
                            value += 2.0
                                * weight
                                * projected[[ao_row, aux_col]]
                                * block[[aux_func, ao_func]];
                        }
                    }
                }

                aux_offset += naux_channel;
            }
        }

        Ok(value)
    }

    /// Contract all q-vSZP AO-basis derivatives of `S_ACP` in one traversal.
    ///
    /// The per-atom diagnostic entry above validates the same `P*S_ACP`
    /// matrix, rebuilds every auxiliary CGTO, and recounts auxiliary columns
    /// once for every atom.  Normal runtime owns all atomic derivative CGTOs at
    /// once, so the exact SI Eq. 78c contraction can share those invariants and
    /// retain the same per-atom auxiliary/channel/shell summation order.
    pub(crate) fn projected_overlap_basis_derivative_energy_all_atoms(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        derivative_cgtos: &[Vec<Cgto>],
        projected: ArrayView2<'_, Real>,
        weights: ArrayView1<'_, Real>,
    ) -> Result<Array1<Real>> {
        self.validate_inputs(structure, basis, coordination_numbers)?;
        if derivative_cgtos.len() != structure.natoms {
            return Err(Error::InvalidInput(format!(
                "ACP q-vSZP batched derivative needs {} atomic CGTO groups, got {}",
                structure.natoms,
                derivative_cgtos.len()
            )));
        }
        for (atom, shells) in derivative_cgtos.iter().enumerate() {
            if shells.len() != basis.nsh_at[atom] {
                return Err(Error::InvalidInput(format!(
                    "ACP q-vSZP batched derivative atom {atom} needs {} shells, got {}",
                    basis.nsh_at[atom],
                    shells.len()
                )));
            }
        }
        let naux = self.auxiliary_count(structure)?;
        if projected.dim() != (basis.nao, naux) || weights.len() != naux {
            return Err(Error::InvalidInput(format!(
                "ACP q-vSZP batched derivative needs projected shape ({}, {naux}) and {naux} weights, got {:?} and {}",
                basis.nao,
                projected.dim(),
                weights.len()
            )));
        }
        if !projected.iter().all(|value| value.is_finite())
            || !weights.iter().all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "ACP q-vSZP batched derivative inputs must be finite".to_string(),
            ));
        }

        let mut values = Array1::<Real>::zeros(structure.natoms);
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

                for atom in 0..structure.natoms {
                    let vec = position_difference(structure, atom, aux_atom);
                    let r2 = dot(vec, vec);
                    let shell_start = basis.ish_at[atom];
                    for (local_shell, ao_cgto) in derivative_cgtos[atom].iter().enumerate() {
                        if acp_cgto_pair_fully_screened(&aux_cgto, ao_cgto, r2, basis.intcut) {
                            continue;
                        }
                        let global_shell = shell_start + local_shell;
                        let block = overlap_cgto(&aux_cgto, ao_cgto, r2, &vec, basis.intcut);
                        let ao_offset = basis.iao_sh[global_shell];
                        let nao_shell = basis.nao_sh[global_shell];
                        for aux_func in 0..naux_channel {
                            let aux_col = aux_offset + aux_func;
                            let weight = weights[aux_col];
                            if weight == 0.0 {
                                continue;
                            }
                            for ao_func in 0..nao_shell {
                                let ao_row = ao_offset + ao_func;
                                values[atom] += 2.0
                                    * weight
                                    * projected[[ao_row, aux_col]]
                                    * block[[aux_func, ao_func]];
                            }
                        }
                    }
                }
                aux_offset += naux_channel;
            }
        }
        Ok(values)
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

fn acp_cgto_pair_fully_screened(left: &Cgto, right: &Cgto, r2: Real, intcut: Real) -> bool {
    left.exponents.iter().all(|&left_exponent| {
        right.exponents.iter().all(|&right_exponent| {
            let sum = left_exponent + right_exponent;
            left_exponent * right_exponent * r2 / sum > intcut
        })
    })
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

    // Named x64 `get_acp` boundary: the released implementation scales the
    // auxiliary columns and hands the final contraction to DGEMM.  Use the
    // same staged algorithm on ndarray's pure-Rust matrix backend instead of
    // accumulating one rank-1 outer product at a time in Rust.
    let weighted = acp_weighted_overlap_columns(overlap, weights)?;
    Ok(weighted.dot(&overlap.t()))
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

    let projected = density.dot(&overlap);
    acp_energy_cn_derivative_from_projected_overlap(
        overlap,
        projected.view(),
        weight_derivatives_by_atom,
    )
}

/// Contract ACP coefficient derivatives using a previously formed `P S_ACP`.
///
/// The released ACP boundary forms this same dense product before its gradient
/// traversal. Reusing it preserves SI Eqs. 75c/80 exactly while avoiding a
/// second cubic AO contraction in the final derivative path.
pub fn acp_energy_cn_derivative_from_projected_overlap(
    overlap: ArrayView2<'_, Real>,
    projected: ArrayView2<'_, Real>,
    weight_derivatives_by_atom: ArrayView2<'_, Real>,
) -> Result<Array1<Real>> {
    if projected.dim() != overlap.dim() {
        return Err(Error::InvalidInput(format!(
            "ACP projected CN derivative needs projected shape {:?} matching overlap {:?}",
            projected.dim(),
            overlap.dim()
        )));
    }
    if weight_derivatives_by_atom.ncols() != overlap.ncols() {
        return Err(Error::InvalidInput(format!(
            "ACP projected CN derivative needs {} auxiliary derivative columns, got {}",
            overlap.ncols(),
            weight_derivatives_by_atom.ncols()
        )));
    }
    if !overlap.iter().all(|value| value.is_finite())
        || !projected.iter().all(|value| value.is_finite())
        || !weight_derivatives_by_atom
            .iter()
            .all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(
            "ACP projected CN derivative inputs must be finite".to_string(),
        ));
    }

    let mut derivative = Array1::zeros(weight_derivatives_by_atom.nrows());
    for aux in 0..overlap.ncols() {
        let mut density_projection = 0.0;
        for row in 0..overlap.nrows() {
            density_projection += overlap[[row, aux]] * projected[[row, aux]];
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

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;
    use ndarray::array;

    #[test]
    fn projector_source_contains_only_forward_products() {
        let source = AcpProjectorSource {
            nao: 1,
            naux: 1,
            overlap_blocks: vec![AcpProjectorOverlapBlock {
                ao_offset: 0,
                aux_offset: 0,
                values: array![[0.5]],
            }],
            projection_terms_per_target: 1,
            weights: array![2.0],
            periodic_images: None,
        };
        assert_eq!(
            source.retained_dense_ao_matrix_count_for_test(),
            0,
            "the prepared ACP source must not retain either dense S_ACP or H_ACP"
        );
        assert_eq!(source.materialize_overlap(), array![[0.5]]);
        assert_eq!(source.hamiltonian().unwrap(), array![[0.5]]);
    }

    #[test]
    fn project_density_row_partitions_match_generic_bitwise() {
        let source = AcpProjectorSource {
            nao: 17,
            naux: 9,
            overlap_blocks: vec![
                AcpProjectorOverlapBlock {
                    ao_offset: 0,
                    aux_offset: 1,
                    values: array![[0.5, -0.25, 0.75], [0.125, 0.375, -0.625]],
                },
                AcpProjectorOverlapBlock {
                    ao_offset: 7,
                    aux_offset: 4,
                    values: array![[0.2, -0.4], [-0.3, 0.6], [0.7, 0.1], [-0.8, 0.9]],
                },
                AcpProjectorOverlapBlock {
                    ao_offset: 14,
                    aux_offset: 0,
                    values: array![[0.33, -0.11, 0.22]],
                },
            ],
            projection_terms_per_target: 17,
            weights: Array1::zeros(9),
            periodic_images: None,
        };
        let density = Array2::from_shape_fn((17, 17), |(row, col)| {
            ((row * 37 + col * 19 + 11) as Real).sin() * 0.25
        });
        let mut expected = Array2::zeros((17, 9));
        source.project_density_generic_serial(density.view(), &mut expected);
        let density_data = density.as_slice().unwrap();

        for workers in [1usize, 2, 3, 4, 7, 16] {
            let mut actual = Array2::zeros((17, 9));
            if workers == 1 {
                source.project_density_slice_rows(
                    density_data,
                    actual.as_slice_mut().unwrap(),
                    0,
                    17,
                );
            } else {
                source.project_density_slice_rows_parallel(density_data, &mut actual, workers);
            }
            for ((row, col), &value) in actual.indexed_iter() {
                assert_eq!(
                    value.to_bits(),
                    expected[[row, col]].to_bits(),
                    "ACP projection mismatch at ({row},{col}) with {workers} workers"
                );
            }
        }
    }

    #[test]
    fn project_density_nonstandard_view_uses_exact_generic_result() {
        let model = AcpModel::new(AcpParameters {
            global: AcpGlobalParameters {
                coefficient_cn_scale: 0.0,
            },
            elements: vec![AcpElementParameters {
                atomic_number: 1,
                average_coordination_number: 1.0,
                channels: vec![AcpChannelParameters {
                    angular: 0,
                    coefficient: -0.4,
                    exponent: 0.8,
                }],
            }],
        })
        .unwrap();
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.7, 0.1, -0.2)],
        )
        .unwrap();
        let cgto = Cgto {
            angular: 0,
            nprim: 1,
            exponents: vec![1.1],
            coefficients: vec![0.7],
            gamma: 0.0,
        };
        let basis =
            BasisSet::from_atom_cgtos(&structure, vec![vec![cgto.clone()], vec![cgto]]).unwrap();
        let source = model
            .projector_source(&structure, &basis, &[0.0, 0.0])
            .unwrap();
        let density_storage = array![[0.8, -0.1], [0.2, 0.45]];
        let density = density_storage.t();
        assert!(density.as_slice().is_none());
        let mut expected = Array2::zeros((2, source.naux));
        source.project_density_generic_serial(density, &mut expected);
        let actual = source.project_density(density).unwrap();
        for ((row, col), &value) in actual.indexed_iter() {
            assert_eq!(value.to_bits(), expected[[row, col]].to_bits());
        }
    }

    #[test]
    fn projected_qvszp_derivative_contracts_without_a_full_matrix() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.7, 0.1, -0.2)],
        )
        .unwrap();
        let cgto = Cgto {
            angular: 0,
            nprim: 2,
            exponents: vec![1.1, 0.35],
            coefficients: vec![0.7, -0.2],
            gamma: 0.0,
        };
        let basis =
            BasisSet::from_atom_cgtos(&structure, vec![vec![cgto.clone()], vec![cgto.clone()]])
                .unwrap();
        let model = AcpModel::new(AcpParameters {
            global: AcpGlobalParameters {
                coefficient_cn_scale: 0.0,
            },
            elements: vec![AcpElementParameters {
                atomic_number: 1,
                average_coordination_number: 1.0,
                channels: vec![AcpChannelParameters {
                    angular: 0,
                    coefficient: -0.4,
                    exponent: 0.8,
                }],
            }],
        })
        .unwrap();
        let derivative_cgtos = vec![Cgto {
            angular: 0,
            nprim: 2,
            exponents: vec![1.1, 0.35],
            coefficients: vec![0.13, -0.47],
            gamma: 0.0,
        }];
        let projected = array![[0.3, -0.7], [1.2, 0.4]];
        let weights = array![-0.4, 0.25];
        let full = model
            .overlap_matrix_basis_derivative_for_atom(
                &structure,
                &basis,
                &[0.0, 0.0],
                1,
                &derivative_cgtos,
            )
            .unwrap();
        let expected = full
            .iter()
            .zip(projected.iter())
            .enumerate()
            .map(|(flat, (derivative, projected))| {
                let aux = flat % full.ncols();
                2.0 * weights[aux] * projected * derivative
            })
            .sum::<Real>();

        let actual = model
            .projected_overlap_basis_derivative_energy_for_atom(
                &structure,
                &basis,
                &[0.0, 0.0],
                1,
                &derivative_cgtos,
                projected.view(),
                weights.view(),
            )
            .unwrap();

        assert!((actual - expected).abs() <= 1.0e-15);

        let batched = model
            .projected_overlap_basis_derivative_energy_all_atoms(
                &structure,
                &basis,
                &[0.0, 0.0],
                &[derivative_cgtos.clone(), derivative_cgtos.clone()],
                projected.view(),
                weights.view(),
            )
            .unwrap();
        for atom in 0..structure.natoms {
            let per_atom = model
                .projected_overlap_basis_derivative_energy_for_atom(
                    &structure,
                    &basis,
                    &[0.0, 0.0],
                    atom,
                    &derivative_cgtos,
                    projected.view(),
                    weights.view(),
                )
                .unwrap();
            assert!((batched[atom] - per_atom).abs() <= 1.0e-15);
        }

        let derivative_groups = vec![derivative_cgtos.clone(), derivative_cgtos.clone()];
        let density = array![[0.8, -0.1], [-0.1, 0.45]];
        let source = model
            .projector_source(&structure, &basis, &[0.0, 0.0])
            .unwrap();
        let source_projected = source.project_density(density.view()).unwrap();
        let dcndr = ndarray::Array3::<Real>::zeros((3, structure.natoms, structure.natoms));
        let independent_gradient = model
            .fixed_density_gradient_components_from_projector_source(
                &structure,
                &basis,
                &[0.0, 0.0],
                &source,
                density.view(),
                dcndr.view(),
            )
            .unwrap();
        let independent_basis = model
            .projected_overlap_basis_derivative_energy_all_atoms(
                &structure,
                &basis,
                &[0.0, 0.0],
                &derivative_groups,
                source_projected.view(),
                source.weights.view(),
            )
            .unwrap();
        let fused = model
            .fixed_density_gradient_components_and_basis_derivative_from_projector_source(
                &structure,
                &basis,
                &[0.0, 0.0],
                &source,
                density.view(),
                dcndr.view(),
                &derivative_groups,
            )
            .unwrap();
        let fused_fixed_density = fused.fixed_density.total();
        let independent_fixed_density = independent_gradient.total();
        for (actual, expected) in fused_fixed_density
            .iter()
            .zip(independent_fixed_density.iter())
        {
            assert!((actual - expected).abs() <= 2.0e-14);
        }
        for (actual, expected) in fused
            .projected_overlap_basis_derivative
            .iter()
            .zip(independent_basis.iter())
        {
            assert!((actual - expected).abs() <= 2.0e-14);
        }
    }
}
