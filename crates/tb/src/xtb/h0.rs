//! Core Hamiltonian (H0) implementation
//!
//! Reference: tblite/src/tblite/xtb/h0.f90
//!
//! This module implements the tight-binding Hamiltonian parameters
//! and construction for GFN methods.

use crate::basis::r#type::Cgto;
use crate::basis::BasisSet;
use crate::ceh::diat_trafo::{diat_trafo_grad_tblite_source, diat_trafo_released_gxtb};
use crate::cutoff::lattice_translations_for_cutoff;
use crate::integral::multipole::{
    multipole_cgto_into, shift_operator_values as shift_multipole_operator_values,
    MultipoleCgtoWorkspace,
};
use crate::integral::multipole_grad::{
    multipole_coefficient_derivative_h0_weighted_contract_spd,
    multipole_grad_cgto_h0_weighted_contract_generic_into,
    multipole_grad_cgto_h0_weighted_contract_spd_into, multipole_grad_cgto_released_gxtb,
    MultipoleGradH0DirectWorkspace, MultipoleGradH0Workspace,
};
use crate::integral::overlap::{
    form_product, horizontal_shift, overlap_1d, overlap_cgto,
    overlap_grad_and_both_coefficient_derivatives_cgto_released_gxtb,
    overlap_grad_cgto_released_gxtb, overlap_left_and_right_coefficient_derivatives_cgto, LMAP, LX,
    MAXL, MAXL2, MLAO, MSAO, SMAP, SQRT_PI3,
};
use crate::parallel::{balanced_ranges, thread_count};
use crate::periodic_pair::{PeriodicPair, PeriodicPairList};
use crate::scf::potential::FinalizedScfPotential;
use crate::xtb::gfn1::Gfn1Parameters;
use crate::xtb::ipea1::Ipea1Parameters;
use crate::xtb::spec::{BondType, HamiltonianSpec};
use crate::xtb::{gfn2_basis_data, gfn2_h0_data, gxtb_param_data, gxtb_xtb_param_data};
use mctc::data::{atomic_radius, covalent_radius_full, pauling_en};
use mctc::env::{Error, Real, Result};
use mctc::io::{Element, Structure};
use ndarray::{Array1, Array2, Array3, Array4, ArrayView1, ArrayView2};
use sha2::{Digest, Sha256};
use std::mem::size_of;
use std::ops::Range;
use std::time::Duration;

use crate::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AoShellBlockSpan {
    pub row_shell: usize,
    pub col_shell: usize,
    pub row_start: usize,
    pub col_start: usize,
    pub nrows: usize,
    pub ncols: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellColumnIndex<T> {
    offsets: Vec<u32>,
    entries: Vec<T>,
}

impl<T> ShellColumnIndex<T> {
    fn from_columns(columns: Vec<Vec<T>>) -> Self {
        let mut offsets = Vec::with_capacity(columns.len() + 1);
        let total_entries = columns.iter().map(Vec::len).sum();
        let mut entries = Vec::with_capacity(total_entries);
        offsets.push(0);
        for column in columns {
            entries.extend(column);
            offsets.push(u32::try_from(entries.len()).expect("shell-column index exceeds u32"));
        }
        Self { offsets, entries }
    }

    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn total_entries(&self) -> usize {
        self.entries.len()
    }

    pub fn column(&self, shell: usize) -> &[T] {
        if shell + 1 >= self.offsets.len() {
            return &self.entries[0..0];
        }
        let start = self.offsets[shell] as usize;
        let end = self.offsets[shell + 1] as usize;
        &self.entries[start..end]
    }

    fn offset_count(&self) -> usize {
        self.offsets.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultipoleFockRef {
    pub block_idx: usize,
    pub transposed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SparseShellColumnDescriptor {
    pub col_shell: usize,
    pub col_start: usize,
    pub ncols: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SparseMultipoleFockDescriptor {
    pub block_idx: usize,
    pub reverse_idx: Option<usize>,
    pub transposed: bool,
    pub col_shell: usize,
    pub row_shell: usize,
    pub col_start: usize,
    pub row_start: usize,
    pub col_len: usize,
    pub row_len: usize,
}

#[derive(Debug, Clone)]
pub struct SparseMultipoleBlock {
    pub span: AoShellBlockSpan,
    pub reverse_block: Option<usize>,
    value_start: usize,
}

impl SparseMultipoleBlock {
    fn zeroed(span: AoShellBlockSpan, values: &mut Vec<Real>) -> Self {
        let value_start = values.len();
        values.resize(value_start + Self::value_len_for_span(span), 0.0);
        Self {
            span,
            reverse_block: None,
            value_start,
        }
    }

    fn from_component_arrays(
        span: AoShellBlockSpan,
        dipole: [Vec<Real>; 3],
        quadrupole: [Vec<Real>; 6],
        values: &mut Vec<Real>,
    ) -> Self {
        let block_len = span.nrows * span.ncols;
        let block = Self::zeroed(span, values);
        for component in 0..3 {
            let start = component * block_len;
            let dst_start = block.value_start + start;
            values[dst_start..dst_start + block_len].copy_from_slice(&dipole[component]);
        }
        for component in 0..6 {
            let start = (3 + component) * block_len;
            let dst_start = block.value_start + start;
            values[dst_start..dst_start + block_len].copy_from_slice(&quadrupole[component]);
        }
        block
    }

    fn value_len_for_span(span: AoShellBlockSpan) -> usize {
        9 * span.nrows * span.ncols
    }

    fn block_len(&self) -> usize {
        self.span.nrows * self.span.ncols
    }

    #[inline]
    fn component_index(&self, component: usize, row_offset: usize, col_offset: usize) -> usize {
        component * self.block_len() + row_offset * self.span.ncols + col_offset
    }

    #[inline]
    fn value_index(&self, component: usize, row_offset: usize, col_offset: usize) -> usize {
        self.value_start + self.component_index(component, row_offset, col_offset)
    }

    #[inline]
    #[cfg(test)]
    fn add_dipole_value(
        &self,
        storage: &mut [Real],
        component: usize,
        row_offset: usize,
        col_offset: usize,
        value: Real,
    ) {
        let idx = self.value_index(component, row_offset, col_offset);
        storage[idx] += value;
    }

    #[inline]
    #[cfg(test)]
    fn add_quadrupole_value(
        &self,
        storage: &mut [Real],
        component: usize,
        row_offset: usize,
        col_offset: usize,
        value: Real,
    ) {
        let idx = self.value_index(3 + component, row_offset, col_offset);
        storage[idx] += value;
    }

    #[inline]
    fn add_multipole_values(
        &self,
        storage: &mut [Real],
        row_offset: usize,
        col_offset: usize,
        dipole_values: [Real; 3],
        quadrupole_values: [Real; 6],
    ) {
        let block_len = self.block_len();
        let value_idx = row_offset * self.span.ncols + col_offset;
        for component in 0..3 {
            storage[self.value_start + component * block_len + value_idx] +=
                dipole_values[component];
        }
        for component in 0..6 {
            storage[self.value_start + (3 + component) * block_len + value_idx] +=
                quadrupole_values[component];
        }
    }

    pub(crate) fn dipole_value(
        &self,
        storage: &[Real],
        component: usize,
        row_offset: usize,
        col_offset: usize,
    ) -> Real {
        storage[self.value_index(component, row_offset, col_offset)]
    }

    pub(crate) fn quadrupole_value(
        &self,
        storage: &[Real],
        component: usize,
        row_offset: usize,
        col_offset: usize,
    ) -> Real {
        storage[self.value_index(3 + component, row_offset, col_offset)]
    }

    pub(crate) fn reverse<'a>(
        &'a self,
        integrals: &'a HamiltonianIntegrals,
    ) -> Option<&'a SparseMultipoleBlock> {
        self.reverse_block
            .and_then(|idx| integrals.multipole_blocks.get(idx))
    }
}

/// Multipole integral bundle used by Hamiltonian assembly.
#[derive(Debug, Clone)]
pub struct HamiltonianIntegrals {
    /// Overlap matrix
    pub overlap: Array2<Real>,
    /// Nonzero overlap shell blocks keyed by AO-column shell.
    pub overlap_shells: ShellColumnIndex<AoShellBlockSpan>,
    /// Sparse dipole/quadrupole shell blocks.
    pub multipole_blocks: Vec<SparseMultipoleBlock>,
    /// Packed dipole/quadrupole values for all sparse multipole blocks.
    multipole_values: Vec<Real>,
    /// Multipole block indices keyed by AO-column shell.
    pub multipole_shells: ShellColumnIndex<usize>,
    /// Multipole traversal refs keyed by AO-column shell for sparse Fock assembly.
    pub multipole_fock_shells: ShellColumnIndex<MultipoleFockRef>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct H0PreparedMetadataKey {
    natoms: usize,
    elements: Vec<Element>,
    element_map: Vec<Element>,
    h0_ptr: usize,
    mshell: usize,
    ntyp: usize,
    nsh: usize,
    nao: usize,
    intcut_bits: u64,
    nsh_at: Vec<usize>,
    ish_at: Vec<usize>,
    sh2type: Vec<usize>,
    nao_sh: Vec<usize>,
    iao_sh: Vec<usize>,
    nsh_id: Vec<usize>,
    cgtos_ptr: usize,
    cgtos_len: usize,
}

/// Reusable basis/element metadata for H0 forward and derivative kernels.
#[derive(Debug, Clone, Default)]
pub(crate) struct H0PreparedMetadata {
    key: Option<H0PreparedMetadataKey>,
    atom_type_indices: Vec<usize>,
    shell_cgto_indices: Vec<usize>,
    shell_meta: Vec<H0ShellMeta>,
    shell_pair_screening_cutoff2: Vec<Real>,
}

impl H0PreparedMetadata {
    fn ensure(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        h0: &CoreHamiltonian,
    ) -> Result<()> {
        let key = H0PreparedMetadataKey::from_inputs(structure, basis, h0);
        if self.key.as_ref() == Some(&key) {
            return Ok(());
        }

        prepare_atom_type_indices(structure, basis, h0, &mut self.atom_type_indices)?;
        prepare_shell_cgto_indices(basis, &mut self.shell_cgto_indices)?;
        prepare_shell_metadata(basis, h0, &self.atom_type_indices, &mut self.shell_meta)?;
        prepare_shell_pair_screening_cutoffs(
            basis,
            &self.shell_cgto_indices,
            basis.intcut,
            &mut self.shell_pair_screening_cutoff2,
        )?;
        self.key = Some(key);
        Ok(())
    }

    #[inline]
    fn atom_type_indices(&self) -> &[usize] {
        &self.atom_type_indices
    }

    #[inline]
    fn shell_cgto_indices(&self) -> &[usize] {
        &self.shell_cgto_indices
    }

    #[inline]
    fn shell_meta(&self) -> &[H0ShellMeta] {
        &self.shell_meta
    }

    #[inline]
    fn shell_pair_screening_cutoff2(&self) -> &[Real] {
        &self.shell_pair_screening_cutoff2
    }
}

impl H0PreparedMetadataKey {
    fn from_inputs(structure: &Structure, basis: &BasisSet, h0: &CoreHamiltonian) -> Self {
        Self {
            natoms: structure.natoms,
            elements: structure.elements.clone(),
            element_map: h0.element_map.clone(),
            h0_ptr: h0 as *const CoreHamiltonian as usize,
            mshell: h0.mshell,
            ntyp: h0.ntyp,
            nsh: basis.nsh,
            nao: basis.nao(),
            intcut_bits: basis.intcut.to_bits(),
            nsh_at: basis.nsh_at.clone(),
            ish_at: basis.ish_at.clone(),
            sh2type: basis.sh2type.clone(),
            nao_sh: basis.nao_sh.clone(),
            iao_sh: basis.iao_sh.clone(),
            nsh_id: basis.nsh_id.clone(),
            cgtos_ptr: basis.cgtos.as_ptr() as usize,
            cgtos_len: basis.cgtos.len(),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct SparseIntegralKernelCache {
    overlap_columns: Vec<Option<SparseShellColumnDescriptor>>,
    multipole_columns: Vec<Option<SparseShellColumnDescriptor>>,
}

impl SparseIntegralKernelCache {
    pub(crate) fn from_integrals(integrals: &HamiltonianIntegrals) -> Self {
        let mut overlap_columns = vec![None; integrals.overlap_shells.len()];
        for col_shell in 0..integrals.overlap_shells.len() {
            if let Some(span) = integrals.overlap_blocks(col_shell).first() {
                overlap_columns[col_shell] = Some(SparseShellColumnDescriptor {
                    col_shell,
                    col_start: span.col_start,
                    ncols: span.ncols,
                });
            }
        }

        let mut multipole_columns = vec![None; integrals.multipole_shells.len()];
        for col_shell in 0..integrals.multipole_shells.len() {
            let block_ids = integrals.multipole_block_ids(col_shell);
            if let Some(first) = block_ids.first() {
                let block = &integrals.multipole_blocks[*first];
                multipole_columns[col_shell] = Some(SparseShellColumnDescriptor {
                    col_shell,
                    col_start: block.span.col_start,
                    ncols: block.span.ncols,
                });
            }
        }

        Self {
            overlap_columns,
            multipole_columns,
        }
    }

    pub(crate) fn overlap_column(&self, col_shell: usize) -> Option<SparseShellColumnDescriptor> {
        self.overlap_columns.get(col_shell).copied().flatten()
    }

    pub(crate) fn multipole_column(&self, col_shell: usize) -> Option<SparseShellColumnDescriptor> {
        self.multipole_columns.get(col_shell).copied().flatten()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MullikenProjectionCache {
    shell_of_ao: Vec<Option<usize>>,
    charge_shell_of_ao: Vec<Option<usize>>,
    dipole_atom_of_ao: Vec<Option<usize>>,
    quadrupole_atom_of_ao: Vec<Option<usize>>,
}

impl MullikenProjectionCache {
    pub(crate) fn from_layout(
        ao_to_shell: &[usize],
        ao_to_atom: &[usize],
        qsh_len: usize,
        dipole_nat: usize,
        quadrupole_nat: usize,
        nao: usize,
    ) -> Self {
        let mut shell_of_ao = vec![None; nao];
        let mut charge_shell_of_ao = vec![None; nao];
        let mut dipole_atom_of_ao = vec![None; nao];
        let mut quadrupole_atom_of_ao = vec![None; nao];

        for mu in 0..nao {
            if let Some(&shell) = ao_to_shell.get(mu) {
                shell_of_ao[mu] = Some(shell);
                if shell < qsh_len {
                    charge_shell_of_ao[mu] = Some(shell);
                }
            }
            if let Some(&atom) = ao_to_atom.get(mu) {
                if atom < dipole_nat {
                    dipole_atom_of_ao[mu] = Some(atom);
                }
                if atom < quadrupole_nat {
                    quadrupole_atom_of_ao[mu] = Some(atom);
                }
            }
        }

        Self {
            shell_of_ao,
            charge_shell_of_ao,
            dipole_atom_of_ao,
            quadrupole_atom_of_ao,
        }
    }

    pub(crate) fn from_basis(basis: &BasisSet, nsh: usize, nat: usize) -> Self {
        Self::from_layout(&basis.ao2sh, &basis.ao2at, nsh, nat, nat, basis.nao())
    }

    #[inline]
    pub(crate) fn shell_of_ao(&self, ao: usize) -> Option<usize> {
        self.shell_of_ao.get(ao).copied().flatten()
    }

    #[inline]
    pub(crate) fn charge_shell_of_ao(&self, ao: usize) -> Option<usize> {
        self.charge_shell_of_ao.get(ao).copied().flatten()
    }

    #[inline]
    pub(crate) fn dipole_atom_of_ao(&self, ao: usize) -> Option<usize> {
        self.dipole_atom_of_ao.get(ao).copied().flatten()
    }

    #[inline]
    pub(crate) fn quadrupole_atom_of_ao(&self, ao: usize) -> Option<usize> {
        self.quadrupole_atom_of_ao.get(ao).copied().flatten()
    }
}

impl HamiltonianIntegrals {
    pub(crate) fn empty() -> Self {
        Self {
            overlap: Array2::zeros((0, 0)),
            overlap_shells: ShellColumnIndex::from_columns(Vec::new()),
            multipole_blocks: Vec::new(),
            multipole_values: Vec::new(),
            multipole_shells: ShellColumnIndex::from_columns(Vec::new()),
            multipole_fock_shells: ShellColumnIndex::from_columns(Vec::new()),
        }
    }

    pub fn from_dense(
        basis: &BasisSet,
        overlap: Array2<Real>,
        dipole: [Array2<Real>; 3],
        quadrupole: [Array2<Real>; 6],
    ) -> Self {
        let mut overlap_shells = vec![Vec::new(); basis.nsh];
        let mut multipole_blocks = Vec::new();
        let mut multipole_values = Vec::new();

        for col_shell in 0..basis.nsh {
            let col_start = basis.iao_sh[col_shell];
            let ncols = basis.nao_sh[col_shell];
            for row_shell in 0..basis.nsh {
                let row_start = basis.iao_sh[row_shell];
                let nrows = basis.nao_sh[row_shell];
                let span = AoShellBlockSpan {
                    row_shell,
                    col_shell,
                    row_start,
                    col_start,
                    nrows,
                    ncols,
                };
                if dense_overlap_block_nonzero(&overlap, span) {
                    overlap_shells[col_shell].push(span);
                }
                if let Some(block) = sparse_multipole_block_from_dense(
                    span,
                    &dipole,
                    &quadrupole,
                    &mut multipole_values,
                ) {
                    multipole_blocks.push(block);
                }
            }
        }

        sort_and_dedup_overlap_columns(&mut overlap_shells);
        let mut multipole_blocks = multipole_blocks;
        finalize_multipole_blocks(basis.nsh, &mut multipole_blocks);
        let multipole_shells = build_multipole_shell_index(basis.nsh, &multipole_blocks);
        let multipole_fock_shells = build_multipole_fock_index(basis.nsh, &multipole_blocks);
        Self {
            overlap,
            overlap_shells: ShellColumnIndex::from_columns(overlap_shells),
            multipole_blocks,
            multipole_values,
            multipole_shells,
            multipole_fock_shells,
        }
    }

    #[inline]
    pub(crate) fn dipole_value(
        &self,
        block: &SparseMultipoleBlock,
        component: usize,
        row_offset: usize,
        col_offset: usize,
    ) -> Real {
        block.dipole_value(&self.multipole_values, component, row_offset, col_offset)
    }

    #[inline]
    pub(crate) fn quadrupole_value(
        &self,
        block: &SparseMultipoleBlock,
        component: usize,
        row_offset: usize,
        col_offset: usize,
    ) -> Real {
        block.quadrupole_value(&self.multipole_values, component, row_offset, col_offset)
    }

    pub(crate) fn overlap_blocks(&self, col_shell: usize) -> &[AoShellBlockSpan] {
        self.overlap_shells.column(col_shell)
    }

    pub(crate) fn multipole_block_ids(&self, col_shell: usize) -> &[usize] {
        self.multipole_shells.column(col_shell)
    }

    pub(crate) fn multipole_fock_refs(&self, col_shell: usize) -> &[MultipoleFockRef] {
        self.multipole_fock_shells.column(col_shell)
    }

    pub(crate) fn multipole_fock_descriptor(
        &self,
        fock_ref: MultipoleFockRef,
    ) -> Option<SparseMultipoleFockDescriptor> {
        let block = self.multipole_blocks.get(fock_ref.block_idx)?;
        let (col_shell, row_shell, col_start, row_start, col_len, row_len) = if fock_ref.transposed
        {
            (
                block.span.row_shell,
                block.span.col_shell,
                block.span.row_start,
                block.span.col_start,
                block.span.nrows,
                block.span.ncols,
            )
        } else {
            (
                block.span.col_shell,
                block.span.row_shell,
                block.span.col_start,
                block.span.row_start,
                block.span.ncols,
                block.span.nrows,
            )
        };

        Some(SparseMultipoleFockDescriptor {
            block_idx: fock_ref.block_idx,
            reverse_idx: block.reverse_block,
            transposed: fock_ref.transposed,
            col_shell,
            row_shell,
            col_start,
            row_start,
            col_len,
            row_len,
        })
    }

    pub fn materialize_dipole_dense(&self, nao: usize) -> [Array2<Real>; 3] {
        let mut dense = std::array::from_fn(|_| Array2::zeros((nao, nao)));
        for block in &self.multipole_blocks {
            for row_offset in 0..block.span.nrows {
                let row = block.span.row_start + row_offset;
                for col_offset in 0..block.span.ncols {
                    let col = block.span.col_start + col_offset;
                    for (component, matrix) in dense.iter_mut().enumerate() {
                        matrix[[row, col]] +=
                            self.dipole_value(block, component, row_offset, col_offset);
                    }
                }
            }
        }
        dense
    }

    pub fn materialize_quadrupole_dense(&self, nao: usize) -> [Array2<Real>; 6] {
        let mut dense = std::array::from_fn(|_| Array2::zeros((nao, nao)));
        for block in &self.multipole_blocks {
            for row_offset in 0..block.span.nrows {
                let row = block.span.row_start + row_offset;
                for col_offset in 0..block.span.ncols {
                    let col = block.span.col_start + col_offset;
                    for (component, matrix) in dense.iter_mut().enumerate() {
                        matrix[[row, col]] +=
                            self.quadrupole_value(block, component, row_offset, col_offset);
                    }
                }
            }
        }
        dense
    }

    /// Materialize the AO-side multipole descriptors in the global origin
    /// convention used by the recovered closed-binary `addanisotropich1_`
    /// replay.
    ///
    /// Sparse multipole blocks are stored in the atom-centered convention used
    /// by the CAMM/Mulliken moment builder: for each AO pair the origin is the
    /// column AO atom.  The `setvsdq_` potential buffers recovered from g-xTB
    /// are already global-origin descriptor potentials.  Replaying
    /// `addanisotropich1_` therefore requires shifting the AO descriptors to
    /// the same global-origin convention without changing the stored local
    /// integrals consumed by CAMM construction.
    ///
    /// The quadrupole channel keeps the internal packed traceless descriptor
    /// ordering `[xx, xy, xz, yy, yz, zz]`, matching the packed values stored
    /// in `multipole_values`.
    pub fn materialize_global_origin_multipoles_dense(
        &self,
        basis: &BasisSet,
        structure: &Structure,
    ) -> Result<([Array2<Real>; 3], [Array2<Real>; 6])> {
        let nao = basis.nao();
        if self.overlap.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "global-origin multipole materialization overlap shape mismatch: got {:?}, expected ({nao}, {nao})",
                self.overlap.dim()
            )));
        }
        let ao_atom = h0_ao_atom_map(basis, structure.natoms)?;
        let mut dipole = std::array::from_fn(|_| Array2::zeros((nao, nao)));
        let mut quadrupole = std::array::from_fn(|_| Array2::zeros((nao, nao)));

        for block in &self.multipole_blocks {
            for row_offset in 0..block.span.nrows {
                let row = block.span.row_start + row_offset;
                for col_offset in 0..block.span.ncols {
                    let col = block.span.col_start + col_offset;
                    let col_atom = ao_atom[col];
                    let position = structure.positions[col_atom];
                    let r = [position.x, position.y, position.z];
                    let s = self.overlap[[row, col]];

                    let d_local = [
                        self.dipole_value(block, 0, row_offset, col_offset),
                        self.dipole_value(block, 1, row_offset, col_offset),
                        self.dipole_value(block, 2, row_offset, col_offset),
                    ];
                    for component in 0..3 {
                        dipole[component][[row, col]] += d_local[component] + r[component] * s;
                    }

                    let qxx_shift = 2.0 * r[0] * d_local[0] + r[0] * r[0] * s;
                    let qxy_shift = r[0] * d_local[1] + r[1] * d_local[0] + r[0] * r[1] * s;
                    let qxz_shift = r[0] * d_local[2] + r[2] * d_local[0] + r[0] * r[2] * s;
                    let qyy_shift = 2.0 * r[1] * d_local[1] + r[1] * r[1] * s;
                    let qyz_shift = r[1] * d_local[2] + r[2] * d_local[1] + r[1] * r[2] * s;
                    let qzz_shift = 2.0 * r[2] * d_local[2] + r[2] * r[2] * s;
                    let trace_shift = 0.5 * (qxx_shift + qyy_shift + qzz_shift);
                    let q_shift = [
                        1.5 * qxx_shift - trace_shift,
                        1.5 * qxy_shift,
                        1.5 * qxz_shift,
                        1.5 * qyy_shift - trace_shift,
                        1.5 * qyz_shift,
                        1.5 * qzz_shift - trace_shift,
                    ];

                    for component in 0..6 {
                        quadrupole[component][[row, col]] += self
                            .quadrupole_value(block, component, row_offset, col_offset)
                            + q_shift[component];
                    }
                }
            }
        }

        Ok((dipole, quadrupole))
    }

    pub(crate) fn debug_sparse_summary_if_requested(&self, label: &str) {
        if diagnostic_env_var_os!("TB_DEBUG_SPARSE_INTS").is_none() {
            return;
        }

        let nao = self.overlap.nrows();
        let overlap_spans = self.overlap_shells.total_entries();
        let multipole_refs = self.multipole_shells.total_entries();
        let multipole_fock_refs = self.multipole_fock_shells.total_entries();
        let block_entries = self
            .multipole_blocks
            .iter()
            .map(|block| block.span.nrows * block.span.ncols)
            .sum::<usize>();
        let value_count = self.multipole_values.len();
        let dense_multipole_values = 9usize.saturating_mul(nao).saturating_mul(nao);
        let dense_multipole_mib =
            (dense_multipole_values * size_of::<Real>()) as f64 / (1024.0 * 1024.0);
        let sparse_value_mib = (value_count * size_of::<Real>()) as f64 / (1024.0 * 1024.0);
        let overlap_index_mib = ((overlap_spans * size_of::<AoShellBlockSpan>())
            + (self.overlap_shells.offset_count() * size_of::<u32>()))
            as f64
            / (1024.0 * 1024.0);
        let multipole_ref_mib = ((multipole_refs * size_of::<usize>())
            + (self.multipole_shells.offset_count() * size_of::<u32>()))
            as f64
            / (1024.0 * 1024.0);
        let multipole_fock_ref_mib = ((multipole_fock_refs * size_of::<MultipoleFockRef>())
            + (self.multipole_fock_shells.offset_count() * size_of::<u32>()))
            as f64
            / (1024.0 * 1024.0);
        let multipole_meta_mib = (self.multipole_blocks.len() * size_of::<SparseMultipoleBlock>())
            as f64
            / (1024.0 * 1024.0);
        let sparse_total_mib = sparse_value_mib
            + overlap_index_mib
            + multipole_ref_mib
            + multipole_fock_ref_mib
            + multipole_meta_mib;

        eprintln!(
            "DBG_SPARSE_INTS label={} nao={} overlap_spans={} multipole_blocks={} multipole_refs={} multipole_fock_refs={} block_entries={} dense_mp_mib={:.3} sparse_values_mib={:.3} sparse_meta_mib={:.3} overlap_index_mib={:.3} multipole_ref_mib={:.3} multipole_fock_ref_mib={:.3} sparse_total_mib={:.3}",
            label,
            nao,
            overlap_spans,
            self.multipole_blocks.len(),
            multipole_refs,
            multipole_fock_refs,
            block_entries,
            dense_multipole_mib,
            sparse_value_mib,
            multipole_meta_mib,
            overlap_index_mib,
            multipole_ref_mib,
            multipole_fock_ref_mib,
            sparse_total_mib
        );
    }
}

fn sort_and_dedup_overlap_columns(columns: &mut [Vec<AoShellBlockSpan>]) {
    for spans in columns {
        spans.sort_by_key(|span| span.row_start);
        spans.dedup();
    }
}

fn translation_rows_from_view(translations: ArrayView2<'_, Real>) -> Result<Vec<[Real; 3]>> {
    if translations.ncols() != 3 {
        return Err(Error::InvalidInput(format!(
            "H0 translations must have 3 columns, got {}",
            translations.ncols()
        )));
    }
    if !translations.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(
            "H0 translations contain non-finite values".to_string(),
        ));
    }
    Ok((0..translations.nrows())
        .map(|row| {
            [
                translations[[row, 0]],
                translations[[row, 1]],
                translations[[row, 2]],
            ]
        })
        .collect())
}

#[inline]
fn shell_pair_key(nsh: usize, row_shell: usize, col_shell: usize) -> usize {
    debug_assert!(row_shell < nsh);
    debug_assert!(col_shell < nsh);
    col_shell * nsh + row_shell
}

#[inline]
fn span_shell_pair_key(nsh: usize, span: AoShellBlockSpan) -> usize {
    shell_pair_key(nsh, span.row_shell, span.col_shell)
}

fn finalize_multipole_blocks(nsh: usize, blocks: &mut Vec<SparseMultipoleBlock>) {
    blocks.sort_by_key(|block| (block.span.col_shell, block.span.row_start));

    let mut block_by_shell_pair = vec![usize::MAX; nsh * nsh];
    for (idx, block) in blocks.iter().enumerate() {
        block_by_shell_pair[span_shell_pair_key(nsh, block.span)] = idx;
    }

    for block in blocks.iter_mut() {
        let reverse_span = AoShellBlockSpan {
            row_shell: block.span.col_shell,
            col_shell: block.span.row_shell,
            row_start: block.span.col_start,
            col_start: block.span.row_start,
            nrows: block.span.ncols,
            ncols: block.span.nrows,
        };
        let reverse_idx = block_by_shell_pair[span_shell_pair_key(nsh, reverse_span)];
        block.reverse_block = (reverse_idx != usize::MAX).then_some(reverse_idx);
    }
}

fn build_multipole_shell_index(
    nsh: usize,
    blocks: &[SparseMultipoleBlock],
) -> ShellColumnIndex<usize> {
    let mut columns = vec![Vec::new(); nsh];
    for (idx, block) in blocks.iter().enumerate() {
        columns[block.span.col_shell].push(idx);
    }
    ShellColumnIndex::from_columns(columns)
}

fn build_multipole_fock_index(
    nsh: usize,
    blocks: &[SparseMultipoleBlock],
) -> ShellColumnIndex<MultipoleFockRef> {
    let mut columns = vec![Vec::new(); nsh];
    for (idx, block) in blocks.iter().enumerate() {
        columns[block.span.col_shell].push(MultipoleFockRef {
            block_idx: idx,
            transposed: false,
        });
        if block.span.row_shell != block.span.col_shell && block.reverse_block.is_none() {
            columns[block.span.row_shell].push(MultipoleFockRef {
                block_idx: idx,
                transposed: true,
            });
        }
    }
    for refs in &mut columns {
        refs.sort_by_key(|entry| {
            let span = blocks[entry.block_idx].span;
            if entry.transposed {
                span.col_start
            } else {
                span.row_start
            }
        });
    }
    ShellColumnIndex::from_columns(columns)
}

fn dense_overlap_block_nonzero(overlap: &Array2<Real>, span: AoShellBlockSpan) -> bool {
    // One sliced view instead of a strided `[[row, col]]` lookup per element.
    // `ArrayView2::iter` walks the block in the same row-major order the nested
    // loops did, and `any` short-circuits at the same element.
    overlap
        .slice(ndarray::s![
            span.row_start..span.row_start + span.nrows,
            span.col_start..span.col_start + span.ncols
        ])
        .iter()
        .any(|&value| value != 0.0)
}

fn sparse_multipole_block_from_dense(
    span: AoShellBlockSpan,
    dipole: &[Array2<Real>; 3],
    quadrupole: &[Array2<Real>; 6],
    values: &mut Vec<Real>,
) -> Option<SparseMultipoleBlock> {
    if span.nrows == 0 || span.ncols == 0 {
        return None;
    }
    let mut dipole_values: [Vec<Real>; 3] =
        std::array::from_fn(|_| vec![0.0; span.nrows * span.ncols]);
    let mut quadrupole_values: [Vec<Real>; 6] =
        std::array::from_fn(|_| vec![0.0; span.nrows * span.ncols]);
    let mut any_nonzero = false;

    // Copy each component block through one sliced view rather than a strided
    // `[[row, col]]` lookup per element. Every destination element is written
    // exactly once and `any_nonzero` is a commutative OR, so visiting components
    // outermost instead of innermost produces identical results.
    let block = ndarray::s![
        span.row_start..span.row_start + span.nrows,
        span.col_start..span.col_start + span.ncols
    ];
    let mut copy_component = |source: &Array2<Real>, target: &mut Vec<Real>| {
        for (target_row, source_row) in target
            .chunks_exact_mut(span.ncols)
            .zip(source.slice(block).rows())
        {
            for (target_value, &value) in target_row.iter_mut().zip(source_row) {
                *target_value = value;
                any_nonzero |= value != 0.0;
            }
        }
    };
    for (source, target) in dipole.iter().zip(dipole_values.iter_mut()) {
        copy_component(source, target);
    }
    for (source, target) in quadrupole.iter().zip(quadrupole_values.iter_mut()) {
        copy_component(source, target);
    }

    any_nonzero.then(|| {
        SparseMultipoleBlock::from_component_arrays(span, dipole_values, quadrupole_values, values)
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum H0MultipoleWriteSide {
    Forward,
    Reverse,
}

struct SparseMultipoleShellPairWriter<'a> {
    accumulator: &'a mut SparseIntegralAccumulator,
    span: AoShellBlockSpan,
    reverse_span: AoShellBlockSpan,
    forward_block_idx: Option<usize>,
    reverse_block_idx: Option<usize>,
}

impl<'a> SparseMultipoleShellPairWriter<'a> {
    fn new(
        accumulator: &'a mut SparseIntegralAccumulator,
        span: AoShellBlockSpan,
        reverse_span: AoShellBlockSpan,
    ) -> Self {
        Self {
            accumulator,
            span,
            reverse_span,
            forward_block_idx: None,
            reverse_block_idx: None,
        }
    }

    #[inline]
    fn add_forward(
        &mut self,
        row_offset: usize,
        col_offset: usize,
        dipole_values: [Real; 3],
        quadrupole_values: [Real; 6],
    ) {
        self.accumulator.add_multipole_entry_cached(
            &mut self.forward_block_idx,
            self.span,
            row_offset,
            col_offset,
            dipole_values,
            quadrupole_values,
        );
    }

    #[inline]
    fn add_reverse(
        &mut self,
        row_offset: usize,
        col_offset: usize,
        dipole_values: [Real; 3],
        quadrupole_values: [Real; 6],
    ) {
        self.accumulator.add_multipole_entry_cached(
            &mut self.reverse_block_idx,
            self.reverse_span,
            row_offset,
            col_offset,
            dipole_values,
            quadrupole_values,
        );
    }
}

enum H0MultipoleWriter<'a> {
    Dense {
        dipole: &'a mut [Array2<Real>; 3],
        quadrupole: &'a mut [Array2<Real>; 6],
    },
    Sparse(SparseMultipoleShellPairWriter<'a>),
}

impl<'a> H0MultipoleWriter<'a> {
    #[inline]
    fn add(
        &mut self,
        side: H0MultipoleWriteSide,
        row: usize,
        col: usize,
        row_offset: usize,
        col_offset: usize,
        dipole_values: [Real; 3],
        quadrupole_values: [Real; 6],
    ) {
        match self {
            H0MultipoleWriter::Dense { dipole, quadrupole } => {
                for component in 0..3 {
                    dipole[component][[row, col]] += dipole_values[component];
                }
                for component in 0..6 {
                    quadrupole[component][[row, col]] += quadrupole_values[component];
                }
            }
            H0MultipoleWriter::Sparse(writer) => match side {
                H0MultipoleWriteSide::Forward => {
                    writer.add_forward(row_offset, col_offset, dipole_values, quadrupole_values)
                }
                H0MultipoleWriteSide::Reverse => {
                    writer.add_reverse(row_offset, col_offset, dipole_values, quadrupole_values)
                }
            },
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_h0_shell_pair_generic(
    overlap: &mut Array2<Real>,
    hamiltonian: &mut Array2<Real>,
    multipole_writer: &mut H0MultipoleWriter<'_>,
    span: AoShellBlockSpan,
    hij: Real,
    reverse_shift: Option<&[Real; 3]>,
    s_block: &Array2<Real>,
    d_block: &[Array2<Real>; 3],
    q_block: &[Array2<Real>; 6],
) -> (bool, bool) {
    let mut overlap_nonzero = false;
    let mut reverse_overlap_nonzero = false;

    for row_offset in 0..span.nrows {
        let row = span.row_start + row_offset;
        for col_offset in 0..span.ncols {
            let col = span.col_start + col_offset;
            let s = s_block[[row_offset, col_offset]];
            overlap[[row, col]] += s;
            hamiltonian[[row, col]] += hij * s;
            overlap_nonzero |= s != 0.0;

            let d_values = [
                d_block[0][[row_offset, col_offset]],
                d_block[1][[row_offset, col_offset]],
                d_block[2][[row_offset, col_offset]],
            ];
            let q_values = [
                q_block[0][[row_offset, col_offset]],
                q_block[1][[row_offset, col_offset]],
                q_block[2][[row_offset, col_offset]],
                q_block[3][[row_offset, col_offset]],
                q_block[4][[row_offset, col_offset]],
                q_block[5][[row_offset, col_offset]],
            ];

            multipole_writer.add(
                H0MultipoleWriteSide::Forward,
                row,
                col,
                row_offset,
                col_offset,
                d_values,
                q_values,
            );

            if let Some(shift_vec) = reverse_shift {
                let (dj, qj) = shift_operator_values(shift_vec, s, &d_values, &q_values);
                overlap[[col, row]] += s;
                hamiltonian[[col, row]] += hij * s;
                reverse_overlap_nonzero |= s != 0.0;

                multipole_writer.add(
                    H0MultipoleWriteSide::Reverse,
                    col,
                    row,
                    col_offset,
                    row_offset,
                    dj,
                    qj,
                );
            }
        }
    }

    (overlap_nonzero, reverse_overlap_nonzero)
}

#[derive(Clone, Copy, Debug, Default)]
struct H0ForwardOneDimMoment {
    m0: Real,
    m1: Real,
    m2: Real,
}

const H0_FORWARD_ONE_DIM_CACHE_ANGULAR: usize = 3;
const H0_FORWARD_MULTIPOLE_COMPONENTS: usize = 10;
const H0_FORWARD_MAX_CART_BLOCK: usize = 36;
/// Cartesian functions in the largest shell this kernel accepts (`d`, six terms).
const H0_FORWARD_MAX_CART_ROWS: usize = 6;

/// The one-dimensional moment cube this kernel rebuilds per primitive pair,
/// indexed `[cartesian direction][li][lj]`.
type H0ForwardOneDimCube = [[[H0ForwardOneDimMoment; H0_FORWARD_ONE_DIM_CACHE_ANGULAR];
    H0_FORWARD_ONE_DIM_CACHE_ANGULAR]; 3];

/// Fetch the three one-dimensional moments selected by a Cartesian exponent pair.
///
/// The `min` calls are value-preserving: this kernel rejects shells above `l = 2`
/// up front, and a Cartesian exponent component of an angular-`L` shell never
/// exceeds `L` (`test_h0_forward_index_clamps_are_no_ops` pins that against
/// [`LX`]). They exist so the optimizer can prove the cube indices
/// are in range, since the exponents reach this point through a stack array that
/// loses their range.
#[inline(always)]
fn h0_forward_one_dim_moments(
    one_dim: &H0ForwardOneDimCube,
    li_cart: &[usize; 3],
    lj_cart: &[usize; 3],
) -> (
    H0ForwardOneDimMoment,
    H0ForwardOneDimMoment,
    H0ForwardOneDimMoment,
) {
    const LAST: usize = H0_FORWARD_ONE_DIM_CACHE_ANGULAR - 1;
    (
        one_dim[0][li_cart[0].min(LAST)][lj_cart[0].min(LAST)],
        one_dim[1][li_cart[1].min(LAST)][lj_cart[1].min(LAST)],
        one_dim[2][li_cart[2].min(LAST)][lj_cart[2].min(LAST)],
    )
}
#[cfg(test)]
const H0_FORWARD_MAX_SPH_BLOCK: usize = 25;

#[inline(always)]
fn h0_forward_1d_moments(
    li: usize,
    lj: usize,
    rpi: Real,
    rpj: Real,
    s1d: &[Real; MAXL2 + 3],
) -> H0ForwardOneDimMoment {
    let mut vv = [0.0; MAXL2 + 1];
    let mut vi = [0.0; MAXL + 1];
    let mut vj = [0.0; MAXL + 1];
    vi[li] = 1.0;
    vj[lj] = 1.0;

    horizontal_shift(rpi, li, &mut vi);
    horizontal_shift(rpj, lj, &mut vj);
    form_product(&vi, &vj, li, lj, &mut vv);

    let mut moment = H0ForwardOneDimMoment::default();
    for l in 0..=li + lj {
        let coeff = vv[l];
        moment.m0 += s1d[l] * coeff;
        moment.m1 += s1d[l + 1] * coeff;
        moment.m2 += s1d[l + 2] * coeff;
    }
    moment
}

#[inline]
fn h0_forward_fill_d_trafo_terms(
    row: usize,
    s3: Real,
    s3_4: Real,
    idx: &mut [usize; 3],
    coeff: &mut [Real; 3],
) -> usize {
    match row {
        0 => {
            idx[0] = 3;
            coeff[0] = s3;
            1
        }
        1 => {
            idx[0] = 5;
            coeff[0] = s3;
            1
        }
        2 => {
            idx[0] = 0;
            idx[1] = 1;
            idx[2] = 2;
            coeff[0] = -0.5;
            coeff[1] = -0.5;
            coeff[2] = 1.0;
            3
        }
        3 => {
            idx[0] = 4;
            coeff[0] = s3;
            1
        }
        4 => {
            idx[0] = 0;
            idx[1] = 1;
            coeff[0] = s3_4;
            coeff[1] = -s3_4;
            2
        }
        _ => 0,
    }
}

#[cfg(test)]
#[inline]
fn h0_forward_transform0_into(
    lj: usize,
    li: usize,
    cart: &[Real; H0_FORWARD_MAX_CART_BLOCK],
    sphr: &mut [Real; H0_FORWARD_MAX_SPH_BLOCK],
) {
    let rows = MSAO[lj];
    let cols = MSAO[li];
    let cart_cols = MLAO[li];
    for value in &mut sphr[..rows * cols] {
        *value = 0.0;
    }
    let out_idx = |row: usize, col: usize| row * cols + col;
    let cart_idx = |row: usize, col: usize| row * cart_cols + col;
    let s3: Real = 3.0f64.sqrt();
    let s3_4: Real = s3 * 0.5;

    match (li, lj) {
        (0 | 1, 0 | 1) => {
            for row in 0..rows {
                for col in 0..cols {
                    sphr[out_idx(row, col)] = cart[cart_idx(row, col)];
                }
            }
        }
        (0 | 1, 2) => {
            let n_i = if li == 0 { 1 } else { 3 };
            for i in 0..n_i {
                sphr[out_idx(0, i)] = s3 * cart[cart_idx(3, i)];
                sphr[out_idx(1, i)] = s3 * cart[cart_idx(5, i)];
                sphr[out_idx(2, i)] =
                    -0.5 * cart[cart_idx(0, i)] - 0.5 * cart[cart_idx(1, i)] + cart[cart_idx(2, i)];
                sphr[out_idx(3, i)] = s3 * cart[cart_idx(4, i)];
                sphr[out_idx(4, i)] = s3_4 * cart[cart_idx(0, i)] - s3_4 * cart[cart_idx(1, i)];
            }
        }
        (2, 0 | 1) => {
            let n_j = if lj == 0 { 1 } else { 3 };
            for j in 0..n_j {
                sphr[out_idx(j, 0)] = s3 * cart[cart_idx(j, 3)];
                sphr[out_idx(j, 1)] = s3 * cart[cart_idx(j, 5)];
                sphr[out_idx(j, 2)] =
                    -0.5 * cart[cart_idx(j, 0)] - 0.5 * cart[cart_idx(j, 1)] + cart[cart_idx(j, 2)];
                sphr[out_idx(j, 3)] = s3 * cart[cart_idx(j, 4)];
                sphr[out_idx(j, 4)] = s3_4 * cart[cart_idx(j, 0)] - s3_4 * cart[cart_idx(j, 1)];
            }
        }
        (2, 2) => {
            let mut j_idx = [0usize; 3];
            let mut j_coeff = [0.0; 3];
            let mut i_idx = [0usize; 3];
            let mut i_coeff = [0.0; 3];
            for j in 0..5 {
                let nj = h0_forward_fill_d_trafo_terms(j, s3, s3_4, &mut j_idx, &mut j_coeff);
                for i in 0..5 {
                    let ni = h0_forward_fill_d_trafo_terms(i, s3, s3_4, &mut i_idx, &mut i_coeff);
                    let mut sum = 0.0;
                    for jt in 0..nj {
                        let jj = j_idx[jt];
                        let dj = j_coeff[jt];
                        for it in 0..ni {
                            let ii = i_idx[it];
                            let di = i_coeff[it];
                            sum += dj * cart[cart_idx(jj, ii)] * di;
                        }
                    }
                    sphr[out_idx(j, i)] = sum;
                }
            }
        }
        _ => unreachable!("direct H0 forward path only supports s/p/d shell pairs"),
    }
}

#[inline]
fn cgto_pair_all_primitives_screened(cgto_j: &Cgto, cgto_i: &Cgto, r2: Real, intcut: Real) -> bool {
    for ip in 0..cgto_i.nprim {
        let ai = cgto_i.exponents[ip];
        for jp in 0..cgto_j.nprim {
            let aj = cgto_j.exponents[jp];
            let est = ai * aj * r2 / (ai + aj);
            if est <= intcut {
                return false;
            }
        }
    }
    true
}

#[derive(Clone, Copy, Debug, Default)]
struct H0ForwardTrafoTerms {
    n: usize,
    idx: [usize; 3],
    coeff: [Real; 3],
}

#[inline(always)]
fn h0_forward_spd_trafo_terms(
    angular: usize,
    spherical: usize,
    s3: Real,
    s3_4: Real,
) -> H0ForwardTrafoTerms {
    let mut terms = H0ForwardTrafoTerms::default();
    terms.n = if angular == 2 {
        h0_forward_fill_d_trafo_terms(spherical, s3, s3_4, &mut terms.idx, &mut terms.coeff)
    } else {
        terms.idx[0] = spherical;
        terms.coeff[0] = 1.0;
        1
    };
    terms
}

#[inline(always)]
fn h0_forward_fill_shell_trafo_terms(
    angular: usize,
    count: usize,
    out: &mut [H0ForwardTrafoTerms; 5],
) {
    let s3: Real = 3.0f64.sqrt();
    let s3_4: Real = 0.5 * s3;
    for (spherical, term) in out.iter_mut().enumerate().take(count) {
        *term = h0_forward_spd_trafo_terms(angular, spherical, s3, s3_4);
    }
}

/// Narrow a Cartesian block offset to the block's fixed capacity.
///
/// Every offset reaching this kernel is built from an s/p/d shell pair, so it is
/// at most `6 * 6 - 1 = 35` and the clamp preserves it. It is applied once per
/// offset so the ten per-component reads that follow need no bounds check.
#[inline(always)]
fn h0_forward_cart_index(index: usize) -> usize {
    debug_assert!(index < H0_FORWARD_MAX_CART_BLOCK);
    index.min(H0_FORWARD_MAX_CART_BLOCK - 1)
}

#[inline(always)]
fn h0_forward_transform_cart_block_values(
    cart_cols: usize,
    row_terms: &H0ForwardTrafoTerms,
    col_terms: &H0ForwardTrafoTerms,
    cart: &[[Real; H0_FORWARD_MAX_CART_BLOCK]; H0_FORWARD_MULTIPOLE_COMPONENTS],
    out: &mut [Real; H0_FORWARD_MULTIPOLE_COMPONENTS],
) {
    let r0 = row_terms.idx[0] * cart_cols;
    let c0 = col_terms.idx[0];
    match (row_terms.n, col_terms.n) {
        (1, 1) => {
            let idx0 = h0_forward_cart_index(r0 + c0);
            let scale0 = row_terms.coeff[0] * col_terms.coeff[0];
            for (value, cart_component) in out.iter_mut().zip(cart) {
                *value = scale0 * cart_component[idx0];
            }
        }
        (2, 1) => {
            let idx0 = h0_forward_cart_index(r0 + c0);
            let idx1 = h0_forward_cart_index(row_terms.idx[1] * cart_cols + c0);
            let scale0 = row_terms.coeff[0] * col_terms.coeff[0];
            let scale1 = row_terms.coeff[1] * col_terms.coeff[0];
            for (value, cart_component) in out.iter_mut().zip(cart) {
                *value = scale0 * cart_component[idx0] + scale1 * cart_component[idx1];
            }
        }
        (3, 1) => {
            let idx0 = h0_forward_cart_index(r0 + c0);
            let idx1 = h0_forward_cart_index(row_terms.idx[1] * cart_cols + c0);
            let idx2 = h0_forward_cart_index(row_terms.idx[2] * cart_cols + c0);
            let scale0 = row_terms.coeff[0] * col_terms.coeff[0];
            let scale1 = row_terms.coeff[1] * col_terms.coeff[0];
            let scale2 = row_terms.coeff[2] * col_terms.coeff[0];
            for (value, cart_component) in out.iter_mut().zip(cart) {
                *value = scale0 * cart_component[idx0]
                    + scale1 * cart_component[idx1]
                    + scale2 * cart_component[idx2];
            }
        }
        (1, 2) => {
            let idx0 = h0_forward_cart_index(r0 + c0);
            let idx1 = h0_forward_cart_index(r0 + col_terms.idx[1]);
            let scale0 = row_terms.coeff[0] * col_terms.coeff[0];
            let scale1 = row_terms.coeff[0] * col_terms.coeff[1];
            for (value, cart_component) in out.iter_mut().zip(cart) {
                *value = scale0 * cart_component[idx0] + scale1 * cart_component[idx1];
            }
        }
        (1, 3) => {
            let idx0 = h0_forward_cart_index(r0 + c0);
            let idx1 = h0_forward_cart_index(r0 + col_terms.idx[1]);
            let idx2 = h0_forward_cart_index(r0 + col_terms.idx[2]);
            let scale0 = row_terms.coeff[0] * col_terms.coeff[0];
            let scale1 = row_terms.coeff[0] * col_terms.coeff[1];
            let scale2 = row_terms.coeff[0] * col_terms.coeff[2];
            for (value, cart_component) in out.iter_mut().zip(cart) {
                *value = scale0 * cart_component[idx0]
                    + scale1 * cart_component[idx1]
                    + scale2 * cart_component[idx2];
            }
        }
        _ => {
            for (value, cart_component) in out.iter_mut().zip(cart) {
                let mut sum = 0.0;
                for (&jj, &dj) in row_terms
                    .idx
                    .iter()
                    .zip(row_terms.coeff.iter())
                    .take(row_terms.n)
                {
                    let row_start = jj * cart_cols;
                    for (&ii, &di) in col_terms
                        .idx
                        .iter()
                        .zip(col_terms.coeff.iter())
                        .take(col_terms.n)
                    {
                        sum += dj * cart_component[h0_forward_cart_index(row_start + ii)] * di;
                    }
                }
                *value = sum;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn accumulate_h0_shell_pair_direct_spd_from_cart(
    overlap: &mut Array2<Real>,
    hamiltonian: &mut Array2<Real>,
    multipole_writer: &mut H0MultipoleWriter<'_>,
    span: AoShellBlockSpan,
    hij: Real,
    reverse_shift: Option<&[Real; 3]>,
    lj: usize,
    li: usize,
    cart: &[[Real; H0_FORWARD_MAX_CART_BLOCK]; H0_FORWARD_MULTIPOLE_COMPONENTS],
) -> (bool, bool) {
    let mut overlap_nonzero = false;
    let mut reverse_overlap_nonzero = false;
    let mut values = [0.0; H0_FORWARD_MULTIPOLE_COMPONENTS];
    let cart_cols = MLAO[li];
    let direct_copy = lj <= 1 && li <= 1;
    let mut row_terms = [H0ForwardTrafoTerms::default(); 5];
    let mut col_terms = [H0ForwardTrafoTerms::default(); 5];
    if !direct_copy {
        h0_forward_fill_shell_trafo_terms(lj, span.nrows, &mut row_terms);
        h0_forward_fill_shell_trafo_terms(li, span.ncols, &mut col_terms);
    }

    for (row_offset, row_term) in row_terms.iter().enumerate().take(span.nrows) {
        let row = span.row_start + row_offset;
        for (col_offset, col_term) in col_terms.iter().enumerate().take(span.ncols) {
            let col = span.col_start + col_offset;
            if direct_copy {
                // `row_offset < nrows <= 6` and `col_offset < ncols <= 6` for the
                // s/p/d blocks this kernel handles, so the clamp preserves the
                // index; it lets the ten component reads below drop their checks.
                debug_assert!(row_offset * cart_cols + col_offset < H0_FORWARD_MAX_CART_BLOCK);
                let idx = (row_offset * cart_cols + col_offset).min(H0_FORWARD_MAX_CART_BLOCK - 1);
                for (value, component) in values.iter_mut().zip(cart) {
                    *value = component[idx];
                }
            } else {
                h0_forward_transform_cart_block_values(
                    cart_cols,
                    row_term,
                    col_term,
                    cart,
                    &mut values,
                );
            }

            let s = values[0];
            overlap[[row, col]] += s;
            hamiltonian[[row, col]] += hij * s;
            overlap_nonzero |= s != 0.0;

            let d_values = [values[1], values[2], values[3]];
            let qxx = values[4];
            let qxy = values[5];
            let qxz = values[6];
            let qyy = values[7];
            let qyz = values[8];
            let qzz = values[9];
            let tr = 0.5 * (qxx + qyy + qzz);
            let q_values = [
                1.5 * qxx - tr,
                1.5 * qxy,
                1.5 * qxz,
                1.5 * qyy - tr,
                1.5 * qyz,
                1.5 * qzz - tr,
            ];

            multipole_writer.add(
                H0MultipoleWriteSide::Forward,
                row,
                col,
                row_offset,
                col_offset,
                d_values,
                q_values,
            );

            if let Some(shift_vec) = reverse_shift {
                let (dj, qj) = shift_operator_values(shift_vec, s, &d_values, &q_values);
                overlap[[col, row]] += s;
                hamiltonian[[col, row]] += hij * s;
                reverse_overlap_nonzero |= s != 0.0;

                multipole_writer.add(
                    H0MultipoleWriteSide::Reverse,
                    col,
                    row,
                    col_offset,
                    row_offset,
                    dj,
                    qj,
                );
            }
        }
    }

    (overlap_nonzero, reverse_overlap_nonzero)
}

#[inline]
fn cgto_pair_screening_cutoff2(cgto_j: &Cgto, cgto_i: &Cgto, intcut: Real) -> Real {
    let mut min_factor = Real::INFINITY;
    // Slice the exponent tables to `nprim` once; traversal order is unchanged.
    let exponents_i = &cgto_i.exponents[..cgto_i.nprim];
    let exponents_j = &cgto_j.exponents[..cgto_j.nprim];
    for &ai in exponents_i {
        for &aj in exponents_j {
            let denom = ai + aj;
            if denom > 0.0 {
                min_factor = min_factor.min(ai * aj / denom);
            }
        }
    }

    if !min_factor.is_finite() {
        return Real::NEG_INFINITY;
    }
    if min_factor <= 0.0 {
        return Real::INFINITY;
    }
    intcut / min_factor
}

#[allow(clippy::too_many_arguments)]
fn accumulate_h0_shell_pair_direct_spd(
    overlap: &mut Array2<Real>,
    hamiltonian: &mut Array2<Real>,
    multipole_writer: &mut H0MultipoleWriter<'_>,
    span: AoShellBlockSpan,
    hij: Real,
    reverse_shift: Option<&[Real; 3]>,
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> Option<(bool, bool)> {
    if cgto_i.angular > 2 || cgto_j.angular > 2 {
        return None;
    }
    debug_assert!(!cgto_pair_all_primitives_screened(
        cgto_j, cgto_i, r2, intcut,
    ));

    let li = cgto_i.angular;
    let lj = cgto_j.angular;
    let rows = MSAO[lj];
    let cols = MSAO[li];
    let cart_rows = MLAO[lj];
    let cart_cols = MLAO[li];
    debug_assert_eq!(span.nrows, rows);
    debug_assert_eq!(span.ncols, cols);

    let mut cart = [[0.0; H0_FORWARD_MAX_CART_BLOCK]; H0_FORWARD_MULTIPOLE_COMPONENTS];
    let max_lsum = li + lj;
    let mut primitive_contributed = false;

    // The Cartesian exponent tables depend only on the shell angular momenta, so
    // hoist them out of the primitive loops. Values and order are unchanged.
    let mut li_cart_table = [[0usize; 3]; H0_FORWARD_MAX_CART_ROWS];
    let mut lj_cart_table = [[0usize; 3]; H0_FORWARD_MAX_CART_ROWS];
    for (cart_index, entry) in li_cart_table.iter_mut().enumerate().take(cart_cols) {
        let idx = cart_index + LMAP[li];
        *entry = [LX[0][idx], LX[1][idx], LX[2][idx]];
    }
    for (cart_index, entry) in lj_cart_table.iter_mut().enumerate().take(cart_rows) {
        let idx = cart_index + LMAP[lj];
        *entry = [LX[0][idx], LX[1][idx], LX[2][idx]];
    }

    // Slice the primitive tables to `nprim` once; traversal order is unchanged.
    let exponents_i = &cgto_i.exponents[..cgto_i.nprim];
    let coefficients_i = &cgto_i.coefficients[..cgto_i.nprim];
    let exponents_j = &cgto_j.exponents[..cgto_j.nprim];
    let coefficients_j = &cgto_j.coefficients[..cgto_j.nprim];

    for (&ai, &ci) in exponents_i.iter().zip(coefficients_i) {
        for (&aj, &cj) in exponents_j.iter().zip(coefficients_j) {
            let eab = ai + aj;
            let oab: Real = 1.0 / eab;
            let est = ai * aj * r2 * oab;
            if est > intcut {
                continue;
            }

            let oab_sqrt = oab.sqrt();
            let pre = (-est).exp() * SQRT_PI3 * oab_sqrt * oab_sqrt * oab_sqrt;
            primitive_contributed = true;
            let rpi = [-vec[0] * aj * oab, -vec[1] * aj * oab, -vec[2] * aj * oab];
            let rpj = [vec[0] * ai * oab, vec[1] * ai * oab, vec[2] * ai * oab];

            let mut s1d = [0.0; MAXL2 + 3];
            for (l, value) in s1d.iter_mut().enumerate().take(max_lsum + 3) {
                *value = overlap_1d(l, eab);
            }
            let cc = ci * cj * pre;

            let mut one_dim = [[[H0ForwardOneDimMoment::default(); H0_FORWARD_ONE_DIM_CACHE_ANGULAR];
                H0_FORWARD_ONE_DIM_CACHE_ANGULAR]; 3];
            for dim in 0..3 {
                for li_1d in 0..=li {
                    for lj_1d in 0..=lj {
                        one_dim[dim][li_1d][lj_1d] =
                            h0_forward_1d_moments(li_1d, lj_1d, rpi[dim], rpj[dim], &s1d);
                    }
                }
            }

            for (mlj, lj_cart) in lj_cart_table.iter().enumerate().take(cart_rows) {
                let row_offset = mlj * cart_cols;
                for (mli, li_cart) in li_cart_table.iter().enumerate().take(cart_cols) {
                    let (mx, my, mz) = h0_forward_one_dim_moments(&one_dim, li_cart, lj_cart);

                    let overlap_value = mx.m0 * my.m0 * mz.m0;
                    let mx1 = mx.m1 * my.m0 * mz.m0;
                    let my1 = mx.m0 * my.m1 * mz.m0;
                    let mz1 = mx.m0 * my.m0 * mz.m1;
                    let mxx = mx.m2 * my.m0 * mz.m0;
                    let myy = mx.m0 * my.m2 * mz.m0;
                    let mzz = mx.m0 * my.m0 * mz.m2;
                    let mxy = mx.m1 * my.m1 * mz.m0;
                    let mxz = mx.m1 * my.m0 * mz.m1;
                    let myz = mx.m0 * my.m1 * mz.m1;

                    let px = rpi[0];
                    let py = rpi[1];
                    let pz = rpi[2];

                    let dipole_x = (mx.m1 + px * mx.m0) * my.m0 * mz.m0;
                    let dipole_y = mx.m0 * (my.m1 + py * my.m0) * mz.m0;
                    let dipole_z = mx.m0 * my.m0 * (mz.m1 + pz * mz.m0);

                    let xx = px * px * overlap_value + 2.0 * px * mx1 + mxx;
                    let yy = py * py * overlap_value + 2.0 * py * my1 + myy;
                    let zz = pz * pz * overlap_value + 2.0 * pz * mz1 + mzz;
                    let xy = px * py * overlap_value + px * my1 + py * mx1 + mxy;
                    let xz = px * pz * overlap_value + px * mz1 + pz * mx1 + mxz;
                    let yz = py * pz * overlap_value + py * mz1 + pz * my1 + myz;

                    // `mlj < cart_rows <= 6` and `mli < cart_cols <= 6` for s/p/d
                    // shells, so `idx <= 35` and the clamp preserves the value; it
                    // is written this way so the ten component writes below need
                    // no bounds check.
                    debug_assert!(row_offset + mli < H0_FORWARD_MAX_CART_BLOCK);
                    let idx = (row_offset + mli).min(H0_FORWARD_MAX_CART_BLOCK - 1);
                    cart[0][idx] += cc * overlap_value;
                    cart[1][idx] += cc * dipole_x;
                    cart[2][idx] += cc * dipole_y;
                    cart[3][idx] += cc * dipole_z;
                    cart[4][idx] += cc * xx;
                    cart[5][idx] += cc * xy;
                    cart[6][idx] += cc * xz;
                    cart[7][idx] += cc * yy;
                    cart[8][idx] += cc * yz;
                    cart[9][idx] += cc * zz;
                }
            }
        }
    }

    if !primitive_contributed {
        return Some((false, false));
    }

    let result = accumulate_h0_shell_pair_direct_spd_from_cart(
        overlap,
        hamiltonian,
        multipole_writer,
        span,
        hij,
        reverse_shift,
        lj,
        li,
        &cart,
    );

    Some(result)
}

/// Result of a concrete Hamiltonian assembly.
#[derive(Debug, Clone)]
pub struct HamiltonianAssembly {
    /// Assembled Hamiltonian matrix.
    pub hamiltonian: Array2<Real>,
}

/// Dense Fortran-like H0 assembly outputs prior to Rust sparse materialization.
#[derive(Debug, Clone)]
struct DenseH0Assembly {
    overlap: Array2<Real>,
    #[cfg(test)]
    dipole: Option<[Array2<Real>; 3]>,
    #[cfg(test)]
    quadrupole: Option<[Array2<Real>; 6]>,
    hamiltonian: Array2<Real>,
}

#[derive(Debug)]
struct SparseIntegralAccumulator {
    nsh: usize,
    overlap_columns: Vec<Vec<AoShellBlockSpan>>,
    overlap_seen: Vec<bool>,
    multipole_blocks: Vec<SparseMultipoleBlock>,
    multipole_values: Vec<Real>,
    multipole_index: Vec<usize>,
}

impl SparseIntegralAccumulator {
    fn new(nsh: usize, nao: usize) -> Self {
        const PREALLOC_LIMIT_BYTES: usize = 1024 * 1024;

        let shell_pair_count = nsh
            .checked_mul(nsh)
            .expect("basis shell-pair index overflow");
        let dense_value_count = 9usize.saturating_mul(nao).saturating_mul(nao);
        let dense_value_bytes = dense_value_count.saturating_mul(size_of::<Real>());
        let initial_value_capacity = if dense_value_bytes <= PREALLOC_LIMIT_BYTES {
            dense_value_count
        } else {
            0
        };
        let block_metadata_bytes =
            shell_pair_count.saturating_mul(size_of::<SparseMultipoleBlock>());
        let initial_block_capacity = if block_metadata_bytes <= PREALLOC_LIMIT_BYTES {
            shell_pair_count
        } else {
            0
        };
        Self {
            nsh,
            overlap_columns: vec![Vec::new(); nsh],
            // A shell-pair span is uniquely identified by (column shell, row shell)
            // after construction, so dense tables avoid hashing every periodic hit.
            overlap_seen: vec![false; shell_pair_count],
            multipole_blocks: Vec::with_capacity(initial_block_capacity),
            multipole_values: Vec::with_capacity(initial_value_capacity),
            multipole_index: vec![usize::MAX; shell_pair_count],
        }
    }

    #[inline]
    fn key(&self, span: AoShellBlockSpan) -> usize {
        span_shell_pair_key(self.nsh, span)
    }

    fn reverse_span(span: AoShellBlockSpan) -> AoShellBlockSpan {
        AoShellBlockSpan {
            row_shell: span.col_shell,
            col_shell: span.row_shell,
            row_start: span.col_start,
            col_start: span.row_start,
            nrows: span.ncols,
            ncols: span.nrows,
        }
    }

    fn ensure_block(&mut self, span: AoShellBlockSpan) -> usize {
        let key = self.key(span);
        let existing = self.multipole_index[key];
        if existing != usize::MAX {
            return existing;
        }

        let idx = self.multipole_blocks.len();
        let reverse_span = Self::reverse_span(span);
        let mut block = SparseMultipoleBlock::zeroed(span, &mut self.multipole_values);
        if reverse_span == span {
            block.reverse_block = Some(idx);
        } else {
            let reverse_idx = self.multipole_index[self.key(reverse_span)];
            if reverse_idx != usize::MAX {
                block.reverse_block = Some(reverse_idx);
                self.multipole_blocks[reverse_idx].reverse_block = Some(idx);
            }
        }
        self.multipole_blocks.push(block);
        self.multipole_index[key] = idx;
        idx
    }

    fn add_multipole_entry_cached(
        &mut self,
        cached_block_idx: &mut Option<usize>,
        span: AoShellBlockSpan,
        row_offset: usize,
        col_offset: usize,
        dipole_values: [Real; 3],
        quadrupole_values: [Real; 6],
    ) {
        let any_nonzero = dipole_values.iter().any(|&value| value != 0.0)
            || quadrupole_values.iter().any(|&value| value != 0.0);
        if !any_nonzero {
            return;
        }

        let block_idx = match *cached_block_idx {
            Some(idx) => idx,
            None => {
                let idx = self.ensure_block(span);
                *cached_block_idx = Some(idx);
                idx
            }
        };
        self.multipole_blocks[block_idx].add_multipole_values(
            &mut self.multipole_values,
            row_offset,
            col_offset,
            dipole_values,
            quadrupole_values,
        );
    }

    fn record_overlap_span(&mut self, span: AoShellBlockSpan) {
        let key = self.key(span);
        if !self.overlap_seen[key] {
            self.overlap_seen[key] = true;
            self.overlap_columns[span.col_shell].push(span);
        }
    }

    fn into_integrals(self, overlap: Array2<Real>, nsh: usize) -> HamiltonianIntegrals {
        let multipole_shells = build_multipole_shell_index(nsh, &self.multipole_blocks);
        let multipole_fock_shells = build_multipole_fock_index(nsh, &self.multipole_blocks);
        HamiltonianIntegrals {
            overlap,
            overlap_shells: ShellColumnIndex::from_columns(self.overlap_columns),
            multipole_blocks: self.multipole_blocks,
            multipole_values: self.multipole_values,
            multipole_shells,
            multipole_fock_shells,
        }
    }
}

/// Core Hamiltonian containing TB parameters
///
/// Reference: tblite/src/tblite/xtb/h0.f90 (tb_hamiltonian type)
#[derive(Debug, Clone)]
pub struct CoreHamiltonian {
    /// Internal method tag for behavior that differs by xTB flavor.
    method: CoreMethod,

    /// Number of unique element types
    pub ntyp: usize,
    /// Maximum number of shells per element
    pub mshell: usize,
    /// Mapping from Element to type index
    pub element_map: Vec<Element>,

    // Self-energy (atomic levels)
    /// Self-energy for each shell and element type [mshell, ntyp]
    pub selfenergy: Array2<Real>,

    // CN-dependent shifts
    /// Coordination number shift [mshell, ntyp]
    pub kcn: Array2<Real>,
    /// Energy shift for EN-weighted CN [mshell, ntyp]
    pub kcn_en: Array2<Real>,

    // Charge-dependent shifts
    /// First-order charge shift [mshell, ntyp]
    pub kq1: Array2<Real>,
    /// Second-order charge shift [mshell, ntyp]
    pub kq2: Array2<Real>,

    // Hamiltonian scaling
    /// Off-diagonal scaling [mshell, mshell, ntyp, ntyp]
    pub hscale: Array4<Real>,
    /// Square-root distance scaling polynomial slot [mshell, ntyp].
    ///
    /// This is the legacy GFN `get_shpoly` slot. The closed g-xTB spec maps this
    /// slot to `tblite_xtb_spec_mp_get_shpoly_`, which zero-fills the array.
    pub shpoly: Array2<Real>,
    /// Linear distance scaling polynomial slot [mshell, ntyp].
    ///
    /// The closed generic H0 object stores this after `shpoly`; g-xTB fills it
    /// through `get_shpoly2`.
    pub shpoly2: Array2<Real>,
    /// Quadratic-distance scaling polynomial slot [mshell, ntyp].
    ///
    /// The closed generic H0 object stores this after `shpoly2`; g-xTB fills it
    /// through `get_shpoly4`.
    pub shpoly4: Array2<Real>,

    // Atomic radii
    /// Atomic radii for each element type `[ntyp]`.
    pub rad: Array1<Real>,

    // Reference occupations
    /// Reference occupation for each shell [mshell, ntyp]
    pub refocc: Array2<Real>,

    // Diatomic scaling (sigma, pi, delta)
    /// Sigma scaling [ntyp, ntyp]
    pub ksig: Array2<Real>,
    /// Pi scaling [ntyp, ntyp]
    pub kpi: Array2<Real>,
    /// Delta scaling [ntyp, ntyp]
    pub kdel: Array2<Real>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CoreMethod {
    Gfn2,
    Gfn1,
    Ipea1,
    Gxtb,
}

impl CoreHamiltonian {
    /// Compact bit-exact provenance digest for prepared-graph validation.
    ///
    /// The digest covers every field that can affect H0 construction, including
    /// array shapes and exact IEEE-754 payload bits. Retaining only the digest
    /// avoids keeping a second full Hamiltonian parameter graph solely to detect
    /// mutation of the public calculator model.
    pub(crate) fn provenance_digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"tb.rs/CoreHamiltonian/provenance/v1");

        let method_tag = match self.method {
            CoreMethod::Gfn2 => 0_u8,
            CoreMethod::Gfn1 => 1_u8,
            CoreMethod::Ipea1 => 2_u8,
            CoreMethod::Gxtb => 3_u8,
        };
        hasher.update([method_tag]);
        update_digest_usize(&mut hasher, self.ntyp);
        update_digest_usize(&mut hasher, self.mshell);

        hasher.update(b"element_map");
        update_digest_usize(&mut hasher, self.element_map.len());
        for element in &self.element_map {
            update_digest_usize(&mut hasher, usize::from(element.atomic_number()));
        }

        macro_rules! digest_real_array {
            ($label:literal, $array:expr) => {{
                hasher.update($label.as_bytes());
                update_digest_usize(&mut hasher, $array.ndim());
                for &extent in $array.shape() {
                    update_digest_usize(&mut hasher, extent);
                }
                for &value in $array.iter() {
                    hasher.update(value.to_bits().to_le_bytes());
                }
            }};
        }

        digest_real_array!("selfenergy", self.selfenergy);
        digest_real_array!("kcn", self.kcn);
        digest_real_array!("kcn_en", self.kcn_en);
        digest_real_array!("kq1", self.kq1);
        digest_real_array!("kq2", self.kq2);
        digest_real_array!("hscale", self.hscale);
        digest_real_array!("shpoly", self.shpoly);
        digest_real_array!("shpoly2", self.shpoly2);
        digest_real_array!("shpoly4", self.shpoly4);
        digest_real_array!("rad", self.rad);
        digest_real_array!("refocc", self.refocc);
        digest_real_array!("ksig", self.ksig);
        digest_real_array!("kpi", self.kpi);
        digest_real_array!("kdel", self.kdel);

        hasher.finalize().into()
    }
}

fn update_digest_usize(hasher: &mut Sha256, value: usize) {
    hasher.update(value.to_le_bytes());
}

struct H0ParameterTables<'a> {
    method: CoreMethod,
    selfenergy: &'a [Vec<Real>],
    kcn: &'a [Vec<Real>],
    kq1: &'a [Vec<Real>],
    kq2: &'a [Vec<Real>],
    hscale: &'a [Vec<Vec<Vec<Real>>>],
    shpoly: &'a [Vec<Real>],
    refocc: &'a [Vec<Real>],
    ksig: &'a [Vec<Real>],
    kpi: &'a [Vec<Real>],
    kdel: &'a [Vec<Real>],
    angular_shell_values: bool,
}

/// Caller-supplied H0 parameter tables for the g-xTB Hamiltonian shape.
///
/// This is intentionally table-only: real g-xTB defaults must come from the
/// extracted parameter source, not from synthetic placeholders.
#[derive(Debug, Clone, Copy)]
pub struct GxtbH0ParameterTables<'a> {
    pub selfenergy: &'a [Vec<Real>],
    pub kcn: &'a [Vec<Real>],
    pub kq1: &'a [Vec<Real>],
    pub kq2: &'a [Vec<Real>],
    pub hscale: &'a [Vec<Vec<Vec<Real>>>],
    pub shpoly: &'a [Vec<Real>],
    pub shpoly2: &'a [Vec<Real>],
    pub shpoly4: &'a [Vec<Real>],
    pub refocc: &'a [Vec<Real>],
    pub ksig: &'a [Vec<Real>],
    pub kpi: &'a [Vec<Real>],
    pub kdel: &'a [Vec<Real>],
    pub angular_shell_values: bool,
}

#[inline]
fn gxtb_element_index(atomic_number: usize) -> Option<usize> {
    if (1..=gxtb_xtb_param_data::MAX_ELEM).contains(&atomic_number) {
        Some(atomic_number - 1)
    } else {
        None
    }
}

#[inline]
fn gxtb_shell_index(atomic_number: usize, shell: usize) -> Option<(usize, usize)> {
    let z0 = gxtb_element_index(atomic_number)?;
    if shell < gxtb_xtb_param_data::NSHELL[z0] && shell < gxtb_xtb_param_data::MAX_SHELL {
        Some((z0, shell))
    } else {
        None
    }
}

/// Number of H0 shells in the compiled g-xTB parameter table for an element.
pub fn gxtb_h0_shell_count(atomic_number: usize) -> Option<usize> {
    gxtb_element_index(atomic_number).map(|z0| gxtb_xtb_param_data::NSHELL[z0])
}

/// g-xTB H0 shell self-energy table (`ps_h0_selfenergy`).
///
/// This is the shell level used by the extended-Hueckel-like H0 contribution in
/// g-xTB SI Sec. 1.7 before its CN/charge shifts are applied.
pub fn gxtb_h0_selfenergy(atomic_number: usize, shell: usize) -> Option<Real> {
    let (z0, shell) = gxtb_shell_index(atomic_number, shell)?;
    Some(gxtb_xtb_param_data::H0_SELFENERGY[z0][shell])
}

/// g-xTB H0 CN shift table (`ps_h0_selfenergy_cn`).
pub fn gxtb_h0_cn_shift(atomic_number: usize, shell: usize) -> Option<Real> {
    let (z0, shell) = gxtb_shell_index(atomic_number, shell)?;
    Some(gxtb_xtb_param_data::H0_CN_SHIFT[z0][shell])
}

/// g-xTB shell-wise reference occupation (`ps_reference_occ`).
pub fn gxtb_h0_reference_occ(atomic_number: usize, shell: usize) -> Option<Real> {
    let (z0, shell) = gxtb_shell_index(atomic_number, shell)?;
    Some(gxtb_xtb_param_data::H0_REFERENCE_OCC[z0][shell])
}

/// g-xTB q-vSZP shell exponent scaling (`ps_h0_qvszp_exp_scal`).
pub fn gxtb_h0_qvszp_exp_scale(atomic_number: usize, shell: usize) -> Option<Real> {
    let (z0, shell) = gxtb_shell_index(atomic_number, shell)?;
    Some(gxtb_xtb_param_data::H0_QVSZP_EXP_SCALE[z0][shell])
}

/// g-xTB angular Wolfsberg scaling from `new_gxtb_h0spec`.
///
/// In the g-xTB SI Sec. 1.7.1, Eq. 64, the off-atom extended-Hueckel H0 entry
/// contains an angular-momentum dependent global Wolfsberg parameter `k_W`.
/// The x64 `new_gxtb_h0spec` constructor builds the 4x4 `s,p,d,f` matrix from
/// `pg_h0_kshell`: all pairs are arithmetic means of the diagonal entries,
/// except the d/f cross terms, which are multiplied by 1.5 after averaging.
pub fn gxtb_h0_angular_hscale(angular_i: usize, angular_j: usize) -> Option<Real> {
    if angular_i >= gxtb_xtb_param_data::MAX_SHELL || angular_j >= gxtb_xtb_param_data::MAX_SHELL {
        return None;
    }

    let base = 0.5
        * (gxtb_xtb_param_data::H0_KSHELL_GLOBAL[angular_i]
            + gxtb_xtb_param_data::H0_KSHELL_GLOBAL[angular_j]);
    if (angular_i == 2 && angular_j == 3) || (angular_i == 3 && angular_j == 2) {
        Some(1.5 * base)
    } else {
        Some(base)
    }
}

const GXTB_H0_SHPOLY4_SCALE: Real = 0.0804696812;
const GXTB_H0_RADIUS_H: Real = 0.7615595574470001;
const GXTB_H0_RADIUS_F: Real = 0.9448629745;
const GXTB_H0_RADIUS_NE: Real = 1.15273282889;
const GXTB_H0_COVALENT_AATOAU: Real = 1.889_725_949;
const MCTC_COVALENT_FULL_AATOAU: Real = 1.889_726_124_620_440_4;

/// g-xTB H0 radius from the decompiled `get_rad` accessor.
///
/// The live H0 object stores the Pyykko covalent radius for ordinary elements
/// with the older `aatoau` conversion used by the closed binary, and applies
/// explicit H/F/Ne overrides. These radii define the covalent-distance scale in
/// g-xTB SI Sec. 1.7 Eq. 67 for the H0 shell polynomial.
pub fn gxtb_h0_radius(atomic_number: usize) -> Option<Real> {
    gxtb_element_index(atomic_number)?;
    match atomic_number {
        1 => Some(GXTB_H0_RADIUS_H),
        9 => Some(GXTB_H0_RADIUS_F),
        10 => Some(GXTB_H0_RADIUS_NE),
        _ => Some(
            covalent_radius_full(atomic_number)
                * (GXTB_H0_COVALENT_AATOAU / MCTC_COVALENT_FULL_AATOAU),
        ),
    }
}

/// g-xTB H0 shell-polynomial coefficient from `get_shpoly2`.
///
/// The x64 accessor computes `2 * pa_h0_shpoly2[Z] * pg_h0_shpoly2[l]`, where
/// `l` is the angular momentum of the q-vSZP shell. Despite the compiled
/// accessor name, g-xTB SI Sec. 1.7 Eq. 67 uses this coefficient in a
/// first-order shell polynomial in `R_AB / R_AB^cov`.
pub fn gxtb_h0_shpoly2(atomic_number: usize, angular: usize) -> Option<Real> {
    let z0 = gxtb_element_index(atomic_number)?;
    if angular < gxtb_xtb_param_data::MAX_SHELL {
        Some(
            2.0 * gxtb_xtb_param_data::H0_SHPOLY2_ATOM[z0]
                * gxtb_xtb_param_data::H0_SHPOLY2_GLOBAL[angular],
        )
    } else {
        None
    }
}

/// g-xTB H0 shell-polynomial coefficient from the decompiled `get_shpoly4`.
///
/// The accessor does not read an independent table. It derives this slot from
/// the same element and angular tables as `get_shpoly2`, with the compiled scale
/// `0.0804696812`. The generic H0 object consumes both `shpoly2` and this slot;
/// keeping the accessor explicit prevents hiding that binary detail behind the
/// paper-level first-order notation in SI Eq. 67.
pub fn gxtb_h0_shpoly4(atomic_number: usize, angular: usize) -> Option<Real> {
    let z0 = gxtb_element_index(atomic_number)?;
    if angular < gxtb_xtb_param_data::MAX_SHELL {
        Some(
            GXTB_H0_SHPOLY4_SCALE
                * gxtb_xtb_param_data::H0_SHPOLY2_ATOM[z0]
                * gxtb_xtb_param_data::H0_SHPOLY2_GLOBAL[angular],
        )
    } else {
        None
    }
}

/// Binary H0 anisotropy steepness written by `gxtb::get_anisotropy`.
///
/// Static recovery of `tblite_xtb_gxtb_mp_get_anisotropy_` shows that the
/// constructor stores `1.5` into the scalar argument consumed by
/// `tblite_xtb_h0_mp_get_anisotropy_`.  This is a binary-parity descriptor,
/// separate from the paper-level internal CN steepness used for Eq. 47 CN.
const GXTB_H0_BINARY_ANISOTROPY_STEEPNESS: Real = 1.5;
/// Pair cutoff used by the H0 anisotropy recovery helper when only an explicit
/// translation list is supplied instead of the binary adjacency list.
const GXTB_H0_BINARY_ANISOTROPY_CUTOFF: Real = 30.0;

#[inline]
fn gxtb_table_element_index(atomic_number: usize) -> Result<usize> {
    atomic_number.checked_sub(1).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB binary H0 table lookup requires one-based atomic numbers, got {atomic_number}"
        ))
    })
}

/// Recovered `get_anisotropy` pair scale.
///
/// The closed binary constructs an atom-type pair matrix by calling
/// `new_average(id=0)`, i.e. the arithmetic average helper, on
/// `pa_h0_dip_scale(Z_A)` and `pa_h0_dip_scale(Z_B)`.
pub fn gxtb_h0_binary_anisotropy_pair_scale(
    atomic_number_i: usize,
    atomic_number_j: usize,
) -> Result<Real> {
    let zi = gxtb_table_element_index(atomic_number_i)?;
    let zj = gxtb_table_element_index(atomic_number_j)?;
    let si = gxtb_xtb_param_data::H0_DIPOLE_SCALE
        .get(zi)
        .copied()
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB H0 anisotropy pa_h0_dip_scale table does not cover Z={atomic_number_i}"
            ))
        })?;
    let sj = gxtb_xtb_param_data::H0_DIPOLE_SCALE
        .get(zj)
        .copied()
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB H0 anisotropy pa_h0_dip_scale table does not cover Z={atomic_number_j}"
            ))
        })?;
    Ok(0.5 * (si + sj))
}

#[inline]
fn gxtb_vdw_pair_table_index(zi: usize, zj: usize) -> Option<usize> {
    if zi == 0 || zj == 0 || zi > gxtb_param_data::MAX_ELEM || zj > gxtb_param_data::MAX_ELEM {
        return None;
    }
    let (large, small) = if zi > zj { (zi, zj) } else { (zj, zi) };
    Some(small + large * (large - 1) / 2 - 1)
}

/// Recovered H0 anisotropy reference distance.
///
/// `new_hamiltonian` calls `get_anisotropy` followed by `get_rvdw`; the runtime
/// H0 anisotropy producer consumes the former as the scale matrix and the latter
/// as the `R0_AB` matrix in
/// `0.5 * scale_AB * (1 + erf(-1.5 * (R_AB - R0_AB)))`.
pub fn gxtb_h0_binary_anisotropy_reference_distance(
    atomic_number_i: usize,
    atomic_number_j: usize,
) -> Result<Real> {
    let zi0 = gxtb_table_element_index(atomic_number_i)?;
    let zj0 = gxtb_table_element_index(atomic_number_j)?;
    let pair_index = gxtb_vdw_pair_table_index(atomic_number_i, atomic_number_j).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB H0 anisotropy vdW pair radius is not tabulated for Z={atomic_number_i}, Z={atomic_number_j}"
        ))
    })?;
    let pair_radius = gxtb_param_data::VDW_RAD_PAIR
        .get(pair_index)
        .copied()
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB H0 anisotropy vdW pair table index {pair_index} is out of bounds"
            ))
        })?;
    let si = gxtb_xtb_param_data::REP_RVDW_SCALE
        .get(zi0)
        .copied()
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB H0 anisotropy pa_rvdw_scale table does not cover Z={atomic_number_i}"
            ))
        })?;
    let sj = gxtb_xtb_param_data::REP_RVDW_SCALE
        .get(zj0)
        .copied()
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB H0 anisotropy pa_rvdw_scale table does not cover Z={atomic_number_j}"
            ))
        })?;
    Ok(pair_radius * 0.5 * (si + sj))
}

/// Released-binary H0 vector callback.
///
/// This callback is not present in the rendered SI Eq. 64 H0 expression.  It
/// is retained as separately named binary behavior because the released x86
/// `get_hamiltonian` entry consumes its `(3,nat)` output.
///
/// Static recovery of `tblite_xtb_h0_mp_get_anisotropy_.A` gives the scale
/// construction
///
/// `scale_AB = arithmetic_average(pa_h0_dip_scale[A], pa_h0_dip_scale[B])`.
///
/// The H0-side producer then applies the damped pair vector
///
/// `F_A += scale_AB * 0.5 * (1 + erf(-1.5 * (R_AB - R0_AB))) * R_AB`,
///
/// with `R0_AB` supplied by `get_rvdw`.  The recovered producer visits each
/// distinct central-cell atom pair once (`jat < iat`) and receives neither a
/// lattice nor an image list — the released binary's field is molecular-only.
///
/// For periodic structures that molecular-only sum is simply wrong: an atom at
/// a cell corner sees partners in one octant only, so every atom in a perfect
/// crystal acquires a large spurious field along its cell-diagonal direction
/// (±15–20 eV/Å forces on rocksalt MgO), polarizing the SCF density and
/// breaking inversion symmetry the lattice demands.  This producer therefore
/// extends the recovered pair kernel over the full bounded lattice-image set:
/// each unordered pair {A, B} contributes once per image translation `T` with
/// `R_AB = r_A - r_B - T`.  Same-atom image pairs (A == B, T != 0) cancel
/// exactly over ±T and are skipped.  For molecules the translation list is the
/// single zero vector, reproducing the released binary bit-for-bit.
pub fn gxtb_h0_binary_anisotropy_field(structure: &Structure) -> Result<Array2<Real>> {
    if structure.natoms != structure.elements.len() || structure.natoms != structure.positions.len()
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB H0 anisotropy field needs matching atom/element/position counts: natoms={}, elements={}, positions={}",
            structure.natoms,
            structure.elements.len(),
            structure.positions.len()
        )));
    }
    let atomic_numbers = structure
        .elements
        .iter()
        .map(|element| element.atomic_number() as usize)
        .collect::<Vec<_>>();
    for (iat, position) in structure.positions.iter().enumerate() {
        if !position.x.is_finite() || !position.y.is_finite() || !position.z.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB H0 anisotropy field position for atom {iat} contains a non-finite value"
            )));
        }
    }

    let cutoff2 = GXTB_H0_BINARY_ANISOTROPY_CUTOFF * GXTB_H0_BINARY_ANISOTROPY_CUTOFF;
    let translations =
        crate::xtb::gxtb::gxtb_lattice_translations(structure, GXTB_H0_BINARY_ANISOTROPY_CUTOFF)
            .map_err(|error| Error::InvalidInput(error.to_string()))?;
    let mut field = Array2::zeros((structure.natoms, 3));

    for iat in 0..structure.natoms {
        let position_i = structure.positions[iat];
        for jat in 0..iat {
            let position_j = structure.positions[jat];
            let pair_scale =
                gxtb_h0_binary_anisotropy_pair_scale(atomic_numbers[iat], atomic_numbers[jat])?;
            let reference_distance = gxtb_h0_binary_anisotropy_reference_distance(
                atomic_numbers[iat],
                atomic_numbers[jat],
            )?;
            for itr in 0..translations.nrows() {
                let rvec = [
                    position_i.x - position_j.x - translations[[itr, 0]],
                    position_i.y - position_j.y - translations[[itr, 1]],
                    position_i.z - position_j.z - translations[[itr, 2]],
                ];
                let r2 = rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2];
                if r2 <= Real::EPSILON || r2 > cutoff2 {
                    continue;
                }
                let distance = r2.sqrt();
                let count = 0.5
                    * (1.0
                        + libm::erf(
                            -GXTB_H0_BINARY_ANISOTROPY_STEEPNESS * (distance - reference_distance),
                        ));
                let prefactor = pair_scale * count;
                for component in 0..3 {
                    let contribution = prefactor * rvec[component];
                    // x86 `.A` worker 0x136e739..0x136e868 accumulates
                    // `-prefactor*rvec` for iat and atomically adds
                    // `+prefactor*rvec` for jat, with `rvec = r_i - r_j` (here
                    // per lattice image, `rvec = r_i - r_j - T`).
                    field[[iat, component]] -= contribution;
                    field[[jat, component]] += contribution;
                }
            }
        }
    }

    Ok(field)
}

fn h0_ao_atom_map(basis: &BasisSet, natoms: usize) -> Result<Vec<usize>> {
    let nao = basis.nao();
    let mut ao_atom = vec![usize::MAX; nao];
    for atom in 0..natoms {
        let shell_start = basis.ish_at[atom];
        let shell_count = basis.nsh_at[atom];
        for local_shell in 0..shell_count {
            let shell = shell_start + local_shell;
            let ao_start = basis.iao_sh[shell];
            let ao_count = basis.nao_sh[shell];
            for local_ao in 0..ao_count {
                let ao = ao_start + local_ao;
                if ao >= nao {
                    return Err(Error::InvalidInput(format!(
                        "AO index {ao} for atom {atom} exceeds basis AO count {nao}"
                    )));
                }
                ao_atom[ao] = atom;
            }
        }
    }
    if let Some((ao, _)) = ao_atom
        .iter()
        .enumerate()
        .find(|(_, atom)| **atom == usize::MAX)
    {
        return Err(Error::InvalidInput(format!(
            "basis AO {ao} was not assigned to any atom"
        )));
    }
    Ok(ao_atom)
}

/// Matrix sources for the recovered scalar/vector/tensor H1 lowering contract.
///
/// Binary recovery note. The current released tblite SCF path constructs
/// scalar, dipole/vector, and quadrupole/tensor atom potentials, lowers the
/// scalar path separately, then calls `add_vmp_to_h1` once for dipoles and once
/// for quadrupoles. The recovered AO-pair contract uses the same symmetric
/// half-sum rule for every component:
///
/// `H_ij += 0.5 * (V_A + V_B) * I_ij`, `i in A`, `j in B`.
///
/// The vector and quadrupole loops apply this component-wise with three dipole
/// and six quadrupole integral matrices. The static H0 vector writer uses a
/// different local-centered convention and is not represented by the two
/// dynamic rank call sites.
#[derive(Clone, Copy)]
pub struct GxtbAddAnisotropicH1MatrixSources<'a> {
    pub scalar_potential: Option<ArrayView1<'a, Real>>,
    pub scalar_integral: Option<ArrayView2<'a, Real>>,
    pub vector_potential: Option<ArrayView2<'a, Real>>,
    pub vector_integrals: Option<&'a [Array2<Real>; 3]>,
    pub quadrupole_potential: Option<ArrayView2<'a, Real>>,
    pub quadrupole_integrals: Option<&'a [Array2<Real>; 6]>,
}

impl<'a> Default for GxtbAddAnisotropicH1MatrixSources<'a> {
    fn default() -> Self {
        Self {
            scalar_potential: None,
            scalar_integral: None,
            vector_potential: None,
            vector_integrals: None,
            quadrupole_potential: None,
            quadrupole_integrals: None,
        }
    }
}

pub const GXTB_ADD_VMP_TO_H1_CALL_DIPOLE: u64 = 0x100151258;
pub const GXTB_ADD_VMP_TO_H1_CALL_QUADRUPOLE: u64 = 0x100151280;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbAddVmpToH1Rank {
    Dipole,
    Quadrupole,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbAddVmpToH1CallSite {
    pub call_address: u64,
    pub add_pot_to_h1_symbol_offset: u64,
    pub rank: GxtbAddVmpToH1Rank,
    pub components: usize,
    pub integral_descriptor_offset: u64,
    pub potential_descriptor_offset: u64,
    pub packed_target: &'static str,
}

/// Return the released `add_pot_to_h1` call-site order for multipole lowering.
///
/// ARM64 disassembly of `tblite_scf_potential::add_pot_to_h1` shows two calls
/// to the same `add_vmp_to_h1` lowerer.  The first passes the three-component
/// dipole descriptors; the second passes the six-component quadrupole
/// descriptors.  Both pass the same packed H1 target descriptor.  These are
/// multipole-rank calls, not per-spin calls; spin traversal lives inside the
/// lowerer and must not be inferred from the number of call sites.
pub fn gxtb_add_vmp_to_h1_recovered_rank_call_sites() -> [GxtbAddVmpToH1CallSite; 2] {
    [
        GxtbAddVmpToH1CallSite {
            call_address: GXTB_ADD_VMP_TO_H1_CALL_DIPOLE,
            add_pot_to_h1_symbol_offset: 0x410,
            rank: GxtbAddVmpToH1Rank::Dipole,
            components: 3,
            integral_descriptor_offset: 0xb0,
            potential_descriptor_offset: 0x110,
            packed_target: "shared packed H1 descriptor",
        },
        GxtbAddVmpToH1CallSite {
            call_address: GXTB_ADD_VMP_TO_H1_CALL_QUADRUPOLE,
            add_pot_to_h1_symbol_offset: 0x438,
            rank: GxtbAddVmpToH1Rank::Quadrupole,
            components: 6,
            integral_descriptor_offset: 0x120,
            potential_descriptor_offset: 0x180,
            packed_target: "shared packed H1 descriptor",
        },
    ]
}

/// Apply the recovered closed-binary `addanisotropich1_` scalar/vector/tensor AO loop.
///
/// This is intentionally source-neutral: the caller decides whether the scalar,
/// vector, or quadrupole potentials are H0, AES, ACP-response, or another
/// one-electron source.  The binary operator itself only sees atom-indexed
/// potentials and AO-pair integral blocks and applies the half-sum contraction.
pub fn apply_gxtb_addanisotropich1_matrix(
    hamiltonian: &mut Array2<Real>,
    basis: &BasisSet,
    sources: GxtbAddAnisotropicH1MatrixSources<'_>,
) -> Result<()> {
    let nao = basis.nao();
    if hamiltonian.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB addanisotropich1 expected Hamiltonian dimensions ({nao}, {nao}), got {:?}",
            hamiltonian.dim()
        )));
    }

    let inferred_natoms = sources
        .scalar_potential
        .as_ref()
        .map(|potential| potential.len())
        .or_else(|| {
            sources
                .vector_potential
                .as_ref()
                .map(|potential| potential.nrows())
        })
        .or_else(|| {
            sources
                .quadrupole_potential
                .as_ref()
                .map(|potential| potential.nrows())
        })
        .unwrap_or_else(|| basis.nsh_at.len());

    if let Some(potential) = sources.scalar_potential.as_ref() {
        if potential.len() != inferred_natoms {
            return Err(Error::InvalidInput(format!(
                "g-xTB addanisotropich1 scalar potential has {} atoms but expected {inferred_natoms}",
                potential.len()
            )));
        }
        if !potential.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "g-xTB addanisotropich1 scalar potential contains non-finite values".to_string(),
            ));
        }
    }
    match (
        sources.scalar_potential.as_ref(),
        sources.scalar_integral.as_ref(),
    ) {
        (Some(_), Some(integral)) => {
            if integral.dim() != (nao, nao) {
                return Err(Error::InvalidInput(format!(
                    "g-xTB addanisotropich1 scalar integral expected dimensions ({nao}, {nao}), got {:?}",
                    integral.dim()
                )));
            }
        }
        (None, None) => {}
        _ => {
            return Err(Error::InvalidInput(
                "g-xTB addanisotropich1 scalar potential and scalar integral must be supplied together"
                    .to_string(),
            ));
        }
    }

    if let Some(potential) = sources.vector_potential.as_ref() {
        if potential.dim() != (inferred_natoms, 3) {
            return Err(Error::InvalidInput(format!(
                "g-xTB addanisotropich1 vector potential expected dimensions ({inferred_natoms}, 3), got {:?}",
                potential.dim()
            )));
        }
        if !potential.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "g-xTB addanisotropich1 vector potential contains non-finite values".to_string(),
            ));
        }
    }
    match (
        sources.vector_potential.as_ref(),
        sources.vector_integrals.as_ref(),
    ) {
        (Some(_), Some(integrals)) => {
            for (component, matrix) in integrals.iter().enumerate() {
                if matrix.dim() != (nao, nao) {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB addanisotropich1 vector integral[{component}] expected dimensions ({nao}, {nao}), got {:?}",
                        matrix.dim()
                    )));
                }
            }
        }
        (None, None) => {}
        _ => {
            return Err(Error::InvalidInput(
                "g-xTB addanisotropich1 vector potential and vector integrals must be supplied together"
                    .to_string(),
            ));
        }
    }

    if let Some(potential) = sources.quadrupole_potential.as_ref() {
        if potential.dim() != (inferred_natoms, 6) {
            return Err(Error::InvalidInput(format!(
                "g-xTB addanisotropich1 quadrupole potential expected dimensions ({inferred_natoms}, 6), got {:?}",
                potential.dim()
            )));
        }
        if !potential.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "g-xTB addanisotropich1 quadrupole potential contains non-finite values"
                    .to_string(),
            ));
        }
    }
    match (
        sources.quadrupole_potential.as_ref(),
        sources.quadrupole_integrals.as_ref(),
    ) {
        (Some(_), Some(integrals)) => {
            for (component, matrix) in integrals.iter().enumerate() {
                if matrix.dim() != (nao, nao) {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB addanisotropich1 quadrupole integral[{component}] expected dimensions ({nao}, {nao}), got {:?}",
                        matrix.dim()
                    )));
                }
            }
        }
        (None, None) => {}
        _ => {
            return Err(Error::InvalidInput(
                "g-xTB addanisotropich1 quadrupole potential and quadrupole integrals must be supplied together"
                    .to_string(),
            ));
        }
    }

    let ao_atom = h0_ao_atom_map(basis, inferred_natoms)?;
    for row in 0..nao {
        let row_atom = ao_atom[row];
        for col in 0..nao {
            let col_atom = ao_atom[col];
            let mut correction = 0.0;

            if let (Some(potential), Some(integral)) = (
                sources.scalar_potential.as_ref(),
                sources.scalar_integral.as_ref(),
            ) {
                correction +=
                    0.5 * (potential[row_atom] + potential[col_atom]) * integral[[row, col]];
            }

            if let (Some(potential), Some(integrals)) = (
                sources.vector_potential.as_ref(),
                sources.vector_integrals.as_ref(),
            ) {
                for component in 0..3 {
                    correction += 0.5
                        * (potential[[row_atom, component]] + potential[[col_atom, component]])
                        * integrals[component][[row, col]];
                }
            }

            if let (Some(potential), Some(integrals)) = (
                sources.quadrupole_potential.as_ref(),
                sources.quadrupole_integrals.as_ref(),
            ) {
                for component in 0..6 {
                    correction += 0.5
                        * (potential[[row_atom, component]] + potential[[col_atom, component]])
                        * integrals[component][[row, col]];
                }
            }

            hamiltonian[[row, col]] += correction;
        }
    }

    // The Fortran code writes through a packed/symmetric AO-pair index.  We run
    // over dense row/column matrices in Rust and explicitly restore symmetry.
    let symmetrized = (&*hamiltonian + &hamiltonian.t()) * 0.5;
    *hamiltonian = symmetrized;
    Ok(())
}

/// Apply one released density-dependent AES multipole rank to the AO Fock matrix.
///
/// Unlike the static `addanisotropich1` half-sum helper, the live
/// `add_vmp_to_h1` rank calls consume directed atom-centered integrals.  The
/// transpose-paired contraction is
/// `-0.5 * (V_B I_{mu,nu} + V_A I_{nu,mu})` for AO centers `A` and `B`.
pub fn apply_gxtb_dynamic_multipole_rank_matrix(
    hamiltonian: &mut Array2<Real>,
    basis: &BasisSet,
    potential: ArrayView2<'_, Real>,
    integrals: &[Array2<Real>],
) -> Result<()> {
    let nao = basis.nao();
    let nat = basis.nsh_at.len();
    let components = integrals.len();
    if hamiltonian.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB dynamic multipole rank expected Hamiltonian dimensions ({nao}, {nao}), got {:?}",
            hamiltonian.dim()
        )));
    }
    if potential.dim() != (nat, components) {
        return Err(Error::InvalidInput(format!(
            "g-xTB dynamic multipole potential expected dimensions ({nat}, {components}), got {:?}",
            potential.dim()
        )));
    }
    if !potential.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(
            "g-xTB dynamic multipole potential contains non-finite values".to_string(),
        ));
    }
    for (component, integral) in integrals.iter().enumerate() {
        if integral.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB dynamic multipole integral[{component}] expected dimensions ({nao}, {nao}), got {:?}",
                integral.dim()
            )));
        }
    }

    let ao_atom = h0_ao_atom_map(basis, nat)?;
    for row in 0..nao {
        let row_atom = ao_atom[row];
        for col in 0..nao {
            let col_atom = ao_atom[col];
            let mut correction = 0.0;
            for component in 0..components {
                correction -= 0.5
                    * (potential[[col_atom, component]] * integrals[component][[row, col]]
                        + potential[[row_atom, component]] * integrals[component][[col, row]]);
            }
            hamiltonian[[row, col]] += correction;
        }
    }
    Ok(())
}

/// Apply a recovered binary vector-loop specialization to an H0 matrix.
///
/// This is retained as an audit/probe route for the H0 CN-gradient dipole field.
/// The later `scf_` rank calls use the generic directed multipole lowering;
/// they are separate from this static H0 half-sum field.
pub fn apply_gxtb_h0_binary_anisotropy_field(
    hamiltonian: &mut Array2<Real>,
    basis: &BasisSet,
    field: ArrayView2<'_, Real>,
    dipole: &[Array2<Real>; 3],
) -> Result<()> {
    apply_gxtb_addanisotropich1_matrix(
        hamiltonian,
        basis,
        GxtbAddAnisotropicH1MatrixSources {
            vector_potential: Some(field),
            vector_integrals: Some(dipole),
            ..Default::default()
        },
    )
}

/// Apply the static H0 vector field in the local-center convention used by
/// `tblite_xtb_h0::get_hamiltonian`.
///
/// The binary contracts the dipole descriptor once about the column AO atom
/// and once after shifting its origin to the row AO atom:
///
/// `H[row,col] -= 0.5 * (F_col . D_col + F_row . D_row)`
///
/// with `D_row = D_col + (R_col - R_row) * S`.  This is not the global-origin
/// directed convention used by the later AES `add_vmp_to_h1` rank calls.
/// Keeping the two operators separate is required for both same-center and
/// offsite parity.  The subtraction is explicit in the released x86 offsite
/// worker (`get_hamiltonian_.A`, `local_a0 = -0.5*(...)`) and in the separate
/// onsite worker; it is not inferred from the matrix residual.
pub fn apply_gxtb_h0_local_centered_anisotropy_field(
    hamiltonian: &mut Array2<Real>,
    basis: &BasisSet,
    structure: &Structure,
    field: ArrayView2<'_, Real>,
    integrals: &HamiltonianIntegrals,
) -> Result<()> {
    let nao = basis.nao();
    if hamiltonian.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB local-centered H0 anisotropy expected Hamiltonian dimensions ({nao}, {nao}), got {:?}",
            hamiltonian.dim()
        )));
    }
    if field.dim() != (structure.natoms, 3) {
        return Err(Error::InvalidInput(format!(
            "g-xTB local-centered H0 anisotropy field expected dimensions ({}, 3), got {:?}",
            structure.natoms,
            field.dim()
        )));
    }
    if !field.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(
            "g-xTB local-centered H0 anisotropy field contains non-finite values".to_string(),
        ));
    }
    if integrals.overlap.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB local-centered H0 anisotropy overlap expected dimensions ({nao}, {nao}), got {:?}",
            integrals.overlap.dim()
        )));
    }

    let ao_atom = h0_ao_atom_map(basis, structure.natoms)?;
    let dipole = integrals.materialize_dipole_dense(nao);
    for row in 0..nao {
        let row_atom = ao_atom[row];
        let row_position = structure.positions[row_atom];
        for col in 0..nao {
            let col_atom = ao_atom[col];
            let col_position = structure.positions[col_atom];
            let shift = [
                col_position.x - row_position.x,
                col_position.y - row_position.y,
                col_position.z - row_position.z,
            ];
            let overlap = integrals.overlap[[row, col]];
            let mut correction = 0.0;
            for component in 0..3 {
                let dipole_col = dipole[component][[row, col]];
                let dipole_row = dipole_col + shift[component] * overlap;
                correction -= 0.5
                    * (field[[col_atom, component]] * dipole_col
                        + field[[row_atom, component]] * dipole_row);
            }
            hamiltonian[[row, col]] += correction;
        }
    }

    let symmetrized = (&*hamiltonian + &hamiltonian.t()) * 0.5;
    *hamiltonian = symmetrized;
    Ok(())
}

/// Contract the fixed AO density into the atom-local dipole coefficients that
/// multiply the recovered static H0 anisotropy field.
///
/// This is the adjoint of `apply_gxtb_h0_local_centered_anisotropy_field` with
/// respect to its `field` input. Keeping it explicit mirrors the released
/// separation between the H0 Hamiltonian writer and the later anisotropy-field
/// writer.
pub fn gxtb_h0_local_centered_anisotropy_field_adjoint(
    basis: &BasisSet,
    structure: &Structure,
    integrals: &HamiltonianIntegrals,
    density: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    let nao = basis.nao();
    if density.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB H0 anisotropy density expected ({nao}, {nao}), got {:?}",
            density.dim()
        )));
    }
    let ao_atom = h0_ao_atom_map(basis, structure.natoms)?;
    let dipole = integrals.materialize_dipole_dense(nao);
    let mut adjoint = Array2::<Real>::zeros((structure.natoms, 3));
    for row in 0..nao {
        let row_atom = ao_atom[row];
        let row_position = structure.positions[row_atom];
        for col in 0..nao {
            let col_atom = ao_atom[col];
            let col_position = structure.positions[col_atom];
            let shift = [
                col_position.x - row_position.x,
                col_position.y - row_position.y,
                col_position.z - row_position.z,
            ];
            let weight = 0.5 * density[[row, col]];
            let overlap = integrals.overlap[[row, col]];
            for component in 0..3 {
                let dipole_col = dipole[component][[row, col]];
                let dipole_row = dipole_col + shift[component] * overlap;
                adjoint[[col_atom, component]] -= weight * dipole_col;
                adjoint[[row_atom, component]] -= weight * dipole_row;
            }
        }
    }
    Ok(adjoint)
}

/// Derivative of the local-centered static H0 anisotropy operator with the
/// anisotropy field and AO density held fixed.
///
/// The released H0 gradient writer consumes this response before the distinct
/// `get_anisotropy_gradient` field-coordinate writer.  `multipole_grad_cgto`
/// supplies both local-origin dipole derivatives: `ddtmpi` about the column
/// atom and `ddtmpj` about the row atom.  The latter already contains the
/// product rule for `D_row = D_col + (R_col - R_row) S`, including the explicit
/// center-shift and overlap terms.
pub fn gxtb_h0_local_centered_anisotropy_fixed_field_derivative(
    basis: &BasisSet,
    structure: &Structure,
    context: &HamiltonianDerivativeContext,
    field: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
) -> Result<GxtbCartesianDerivativeComponent> {
    let nat = structure.natoms;
    let nao = basis.nao();
    if basis.nsh_at.len() != nat || basis.ish_at.len() != nat {
        return Err(Error::InvalidInput(format!(
            "g-xTB fixed-field H0 anisotropy basis atom map does not match atom count {nat}"
        )));
    }
    if field.dim() != (nat, 3) {
        return Err(Error::InvalidInput(format!(
            "g-xTB fixed-field H0 anisotropy field expected ({nat}, 3), got {:?}",
            field.dim()
        )));
    }
    if density.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB fixed-field H0 anisotropy density expected ({nao}, {nao}), got {:?}",
            density.dim()
        )));
    }
    if !field
        .iter()
        .chain(density.iter())
        .all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(
            "g-xTB fixed-field H0 anisotropy inputs contain non-finite values".to_string(),
        ));
    }

    let mut shell_cgto_indices = Vec::new();
    prepare_shell_cgto_indices(basis, &mut shell_cgto_indices)?;
    let mut result = GxtbCartesianDerivativeComponent::zeros(nat);

    for iat in 0..nat {
        let is = basis.ish_at[iat];
        for &pair in context.atom_pairs_for_atom(iat) {
            let (jat, vec) = context.atom_pair_vector(structure, iat, pair);
            let js = basis.ish_at[jat];
            let r2 = vec.iter().map(|value| value * value).sum::<Real>();

            for local_ish in 0..basis.nsh_at[iat] {
                let ish = is + local_ish;
                let ii = basis.iao_sh[ish];
                let cgto_i = basis
                    .cgtos
                    .get(shell_cgto_indices[ish])
                    .and_then(|shells| shells.first())
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing column CGTO for fixed-field H0 anisotropy shell {ish}"
                        ))
                    })?;
                for local_jsh in 0..basis.nsh_at[jat] {
                    let jsh = js + local_jsh;
                    let jj = basis.iao_sh[jsh];
                    let cgto_j = basis
                        .cgtos
                        .get(shell_cgto_indices[jsh])
                        .and_then(|shells| shells.first())
                        .ok_or_else(|| {
                            Error::InvalidInput(format!(
                                "missing row CGTO for fixed-field H0 anisotropy shell {jsh}"
                            ))
                        })?;
                    let (_overlap, _dipole, _quadrupole, _doverlap, ddtmpi, ddtmpj, _, _) =
                        multipole_grad_cgto_released_gxtb(cgto_j, cgto_i, r2, &vec, basis.intcut);
                    let nao_i = basis.nao_sh[ish];
                    let nao_j = basis.nao_sh[jsh];
                    debug_assert_eq!(ddtmpi[0][0].dim(), (nao_j, nao_i));

                    let mut pair_gradient = [0.0; 3];
                    for mu in 0..nao_i {
                        let col = ii + mu;
                        for nu in 0..nao_j {
                            let row = jj + nu;
                            // Preserve the directed density contraction from
                            // ref/tblite/src/tblite/xtb/h0.f90:
                            // `pij = pmat(jj+jao, ii+iao, 1)`. The released
                            // traversal owns the reverse atom/image direction
                            // separately; pre-symmetrizing this AO weight halves
                            // an isolated directed boundary capture.
                            let weight = density[[row, col]];
                            if weight == 0.0 {
                                continue;
                            }
                            for dir in 0..3 {
                                for component in 0..3 {
                                    pair_gradient[dir] -= weight
                                        * (field[[iat, component]]
                                            * ddtmpi[dir][component][[nu, mu]]
                                            + field[[jat, component]]
                                                * ddtmpj[dir][component][[nu, mu]]);
                                }
                            }
                        }
                    }

                    for dir in 0..3 {
                        result.gradient[[iat, dir]] += pair_gradient[dir];
                        result.gradient[[jat, dir]] -= pair_gradient[dir];
                    }
                    for row in 0..3 {
                        for col in 0..3 {
                            result.sigma[[row, col]] += 0.5
                                * (vec[row] * pair_gradient[col] + pair_gradient[row] * vec[col]);
                        }
                    }
                }
            }
        }
    }

    Ok(result)
}

/// Derivative of the recovered static H0 anisotropy field at fixed AO dipole
/// adjoint.
///
/// The released `get_anisotropy_gradient` is a distinct gradient-only writer;
/// the live molecular capture shows no sigma mutation. Accordingly this owner
/// returns an exact-zero sigma. Integral/shift response of the local dipole
/// adjoint belongs to the preceding H0 Hamiltonian writer.
pub fn gxtb_h0_anisotropy_field_gradient(
    structure: &Structure,
    field_adjoint: ArrayView2<'_, Real>,
) -> Result<GxtbCartesianDerivativeComponent> {
    if field_adjoint.dim() != (structure.natoms, 3) {
        return Err(Error::InvalidInput(format!(
            "g-xTB H0 anisotropy field adjoint expected ({}, 3), got {:?}",
            structure.natoms,
            field_adjoint.dim()
        )));
    }
    let atomic_numbers = structure
        .elements
        .iter()
        .map(|element| element.atomic_number() as usize)
        .collect::<Vec<_>>();
    let cutoff2 = GXTB_H0_BINARY_ANISOTROPY_CUTOFF * GXTB_H0_BINARY_ANISOTROPY_CUTOFF;
    let translations =
        crate::xtb::gxtb::gxtb_lattice_translations(structure, GXTB_H0_BINARY_ANISOTROPY_CUTOFF)
            .map_err(|error| Error::InvalidInput(error.to_string()))?;
    let mut result = GxtbCartesianDerivativeComponent::zeros(structure.natoms);
    for iat in 0..structure.natoms {
        let position_i = structure.positions[iat];
        for jat in 0..iat {
            let position_j = structure.positions[jat];
            let pair_scale =
                gxtb_h0_binary_anisotropy_pair_scale(atomic_numbers[iat], atomic_numbers[jat])?;
            let reference_distance = gxtb_h0_binary_anisotropy_reference_distance(
                atomic_numbers[iat],
                atomic_numbers[jat],
            )?;
            // The released x86 `get_anisotropy_gradient` outlined worker
            // (FUN_01371eb1) traverses only the central-cell lower triangle
            // (`jat < iat`) with no translation list; like the field producer
            // above, the pair kernel is extended over the bounded lattice-image
            // set so the derivative matches the periodic-corrected field
            // (molecules keep the single zero translation and the released
            // behavior).  Same-atom image pairs contribute no position
            // derivative (`rvec = -T` is position-independent) and stay
            // excluded.  Its scalar contraction uses field[j]-field[i] and
            // accumulates the resulting pair vector into i while subtracting
            // it from j.
            let adjoint_difference = [
                field_adjoint[[jat, 0]] - field_adjoint[[iat, 0]],
                field_adjoint[[jat, 1]] - field_adjoint[[iat, 1]],
                field_adjoint[[jat, 2]] - field_adjoint[[iat, 2]],
            ];
            for itr in 0..translations.nrows() {
                let rvec = [
                    position_i.x - position_j.x - translations[[itr, 0]],
                    position_i.y - position_j.y - translations[[itr, 1]],
                    position_i.z - position_j.z - translations[[itr, 2]],
                ];
                let r2 = rvec.iter().map(|value| value * value).sum::<Real>();
                if r2 <= Real::EPSILON || r2 > cutoff2 {
                    continue;
                }
                let distance = r2.sqrt();
                let argument =
                    GXTB_H0_BINARY_ANISOTROPY_STEEPNESS * (distance - reference_distance);
                let count = 0.5 * (1.0 + libm::erf(-argument));
                let count_derivative = -GXTB_H0_BINARY_ANISOTROPY_STEEPNESS
                    / std::f64::consts::PI.sqrt()
                    * (-argument * argument).exp();
                let dot = adjoint_difference[0] * rvec[0]
                    + adjoint_difference[1] * rvec[1]
                    + adjoint_difference[2] * rvec[2];
                for component in 0..3 {
                    let pair_gradient = pair_scale
                        * (count * adjoint_difference[component]
                            + count_derivative * dot * rvec[component] / distance);
                    result.gradient[[iat, component]] += pair_gradient;
                    result.gradient[[jat, component]] -= pair_gradient;
                }
            }
        }
    }
    Ok(result)
}

#[inline]
fn gxtb_diatomic_channel(bond_type: BondType) -> usize {
    match bond_type {
        BondType::Sigma => 0,
        BondType::Pi => 1,
        BondType::Delta => 2,
    }
}

#[inline]
fn harmonic_mean(lhs: Real, rhs: Real) -> Real {
    if lhs == 0.0 || rhs == 0.0 {
        0.0
    } else {
        2.0 / (1.0 / lhs + 1.0 / rhs)
    }
}

/// g-xTB H0 diatomic shell-pair scale from `get_diat_scale`.
///
/// The decompiled x64 accessor uses harmonic means of the element-wise
/// sigma/pi/delta entries in `ps_h0_diat_scale`, matching the SI H0 shell-pair
/// averaging behavior rather than arithmetic or geometric averaging.
pub fn gxtb_h0_diatomic_scale(
    atomic_number_i: usize,
    atomic_number_j: usize,
    bond_type: BondType,
) -> Option<Real> {
    let zi = gxtb_element_index(atomic_number_i)?;
    let zj = gxtb_element_index(atomic_number_j)?;
    let channel = gxtb_diatomic_channel(bond_type);
    let lhs = gxtb_xtb_param_data::H0_DIAT_SCALE[zi][channel];
    let rhs = gxtb_xtb_param_data::H0_DIAT_SCALE[zj][channel];
    Some(harmonic_mean(lhs, rhs))
}

fn shell_cutoff_radius(atomic_number: usize) -> Real {
    // Match the Fortran tb_h0spec default, which sources radii from get_atomic_rad.
    let radius = atomic_radius(atomic_number);
    if radius > 0.0 {
        radius
    } else {
        5.0
    }
}

#[inline]
fn h0_basis_shell_angular(
    basis: &BasisSet,
    ntyp: usize,
    type_idx: usize,
    shell: usize,
) -> Option<usize> {
    let idx = shell * ntyp + type_idx;
    basis
        .cgtos
        .get(idx)
        .and_then(|shells| shells.first())
        .map(|cgto| cgto.angular)
}

#[inline]
fn h0_shell_value_index(
    basis: &BasisSet,
    ntyp: usize,
    type_idx: usize,
    shell: usize,
    angular_shell_values: bool,
) -> Option<usize> {
    if angular_shell_values {
        if shell < basis.nsh_id[type_idx] {
            h0_basis_shell_angular(basis, ntyp, type_idx, shell)
        } else {
            None
        }
    } else {
        Some(shell)
    }
}

fn fill_h0_shell_table_from_parameter_values(
    basis: &BasisSet,
    element_map: &[Element],
    values: &[Vec<Real>],
    angular_shell_values: bool,
    target: &mut Array2<Real>,
) {
    let ntyp = element_map.len().max(1);
    let mshell = target.nrows();
    for (type_idx, &element) in element_map.iter().enumerate() {
        let z = element.atomic_number() as usize;
        if z >= values.len() {
            continue;
        }
        for shell in 0..mshell {
            if let Some(param_idx) =
                h0_shell_value_index(basis, ntyp, type_idx, shell, angular_shell_values)
            {
                if param_idx < values[z].len() {
                    target[[shell, type_idx]] = values[z][param_idx];
                }
            }
        }
    }
}

fn gxtb_h0_basis_type_elements(structure: &Structure, basis: &BasisSet) -> Result<Vec<Element>> {
    let ntyp = basis.nsh_id.len();
    if ntyp == 0 {
        return Err(Error::InvalidInput(
            "g-xTB H0 needs a q-vSZP basis with at least one basis type".to_string(),
        ));
    }
    if basis.atom_types.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB H0 basis atom-type map length {} does not match atom count {}",
            basis.atom_types.len(),
            structure.natoms
        )));
    }

    let mut elements_by_type = vec![None; ntyp];
    for (iat, &element) in structure.elements.iter().enumerate() {
        let type_idx = basis.atom_types[iat];
        if type_idx >= ntyp {
            return Err(Error::InvalidInput(format!(
                "g-xTB H0 basis atom {iat} references invalid basis type {type_idx}"
            )));
        }
        match elements_by_type[type_idx] {
            Some(existing) if existing != element => {
                return Err(Error::InvalidInput(format!(
                    "g-xTB H0 basis type {type_idx} is assigned to both {existing:?} and {element:?}"
                )));
            }
            Some(_) => {}
            None => elements_by_type[type_idx] = Some(element),
        }
    }

    elements_by_type
        .into_iter()
        .enumerate()
        .map(|(type_idx, element)| {
            element.ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB H0 basis type {type_idx} is not assigned to any atom"
                ))
            })
        })
        .collect()
}

#[inline]
fn gfn2_h0_kdiag(l: usize) -> Real {
    if l == 0 {
        1.85
    } else {
        2.23
    }
}

#[inline]
fn gfn2_h0_kshell(k: usize, l: usize) -> Real {
    if (k == 2 && (l == 0 || l == 1)) || (l == 2 && (k == 0 || k == 1)) {
        2.0
    } else {
        (gfn2_h0_kdiag(l) + gfn2_h0_kdiag(k)) * 0.5
    }
}

#[inline]
fn gfn2_h0_hscale(iz: usize, jz: usize, ish: usize, jsh: usize) -> Real {
    if iz == 0
        || jz == 0
        || iz > gfn2_basis_data::MAX_ELEM
        || jz > gfn2_basis_data::MAX_ELEM
        || ish >= gfn2_basis_data::NSHELL[iz]
        || jsh >= gfn2_basis_data::NSHELL[jz]
    {
        return 0.0;
    }

    let il = gfn2_basis_data::ANG_SHELL[iz][ish];
    let jl = gfn2_basis_data::ANG_SHELL[jz][jsh];
    let zeta_i = gfn2_basis_data::ZETA[iz][ish] as Real;
    let zeta_j = gfn2_basis_data::ZETA[jz][jsh] as Real;
    let denom = zeta_i + zeta_j;
    if denom <= 0.0 {
        return 0.0;
    }

    let pref = 2.0 * (zeta_i * zeta_j).sqrt() / denom;
    let zij = pref.powf(0.5);
    let enp = 1.0 + 0.02 * (pauling_en(iz) - pauling_en(jz)).powi(2);
    zij * gfn2_h0_kshell(jl, il) * enp
}

impl CoreHamiltonian {
    fn from_parameter_tables(
        structure: &Structure,
        basis: &BasisSet,
        tables: H0ParameterTables<'_>,
    ) -> Result<Self> {
        let unique_elements = get_unique_elements(structure);
        let ntyp = unique_elements.len().max(1);
        let mshell = basis.max_shell_per_element();

        let mut selfenergy = Array2::zeros((mshell, ntyp));
        let mut kcn = Array2::zeros((mshell, ntyp));
        let kcn_en = Array2::zeros((mshell, ntyp));
        let mut kq1 = Array2::zeros((mshell, ntyp));
        let mut kq2 = Array2::zeros((mshell, ntyp));
        let mut hscale = Array4::zeros((mshell, mshell, ntyp, ntyp));
        let mut shpoly = Array2::zeros((mshell, ntyp));
        let shpoly2 = Array2::zeros((mshell, ntyp));
        let shpoly4 = Array2::zeros((mshell, ntyp));
        let mut rad = Array1::zeros(ntyp);
        let mut refocc = Array2::zeros((mshell, ntyp));
        let mut ksig = Array2::ones((ntyp, ntyp));
        let mut kpi = Array2::ones((ntyp, ntyp));
        let mut kdel = Array2::ones((ntyp, ntyp));

        for (type_idx, &element) in unique_elements.iter().enumerate() {
            let z = element.atomic_number() as usize;
            rad[[type_idx]] = shell_cutoff_radius(z);

            for shell in 0..mshell {
                if shell < tables.selfenergy[z].len() {
                    selfenergy[[shell, type_idx]] = tables.selfenergy[z][shell];
                }
                if shell < tables.kq1[z].len() {
                    kq1[[shell, type_idx]] = tables.kq1[z][shell];
                }
                if shell < tables.kq2[z].len() {
                    kq2[[shell, type_idx]] = tables.kq2[z][shell];
                }

                if let Some(param_idx) =
                    h0_shell_value_index(basis, ntyp, type_idx, shell, tables.angular_shell_values)
                {
                    if param_idx < tables.kcn[z].len() {
                        kcn[[shell, type_idx]] = tables.kcn[z][param_idx];
                    }
                    if param_idx < tables.shpoly[z].len() {
                        shpoly[[shell, type_idx]] = tables.shpoly[z][param_idx];
                    }
                    if param_idx < tables.refocc[z].len() {
                        refocc[[shell, type_idx]] = tables.refocc[z][param_idx];
                    }
                }
            }

            for (other_type_idx, &other_element) in unique_elements.iter().enumerate() {
                let other_z = other_element.atomic_number() as usize;

                for shell_i in 0..mshell {
                    for shell_j in 0..mshell {
                        if shell_i < tables.hscale[z][other_z].len()
                            && shell_j < tables.hscale[z][other_z][shell_i].len()
                        {
                            hscale[[shell_i, shell_j, type_idx, other_type_idx]] =
                                tables.hscale[z][other_z][shell_i][shell_j];
                        }
                    }
                }

                ksig[[type_idx, other_type_idx]] = tables.ksig[z][other_z];
                kpi[[type_idx, other_type_idx]] = tables.kpi[z][other_z];
                kdel[[type_idx, other_type_idx]] = tables.kdel[z][other_z];
            }
        }

        Ok(Self {
            method: tables.method,
            ntyp,
            mshell,
            element_map: unique_elements,
            selfenergy,
            kcn,
            kcn_en,
            kq1,
            kq2,
            hscale,
            shpoly,
            shpoly2,
            shpoly4,
            rad,
            refocc,
            ksig,
            kpi,
            kdel,
        })
    }

    /// Create a new GFN2-xTB Hamiltonian
    ///
    /// # Arguments
    /// * `structure` - Molecular structure
    /// * `basis` - Basis set
    pub fn new_gfn2(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        let unique_elements = get_unique_elements(structure);
        let ntyp = unique_elements.len().max(1);
        let mshell = basis.max_shell_per_element();

        let mut selfenergy = Array2::zeros((mshell, ntyp));
        let mut kcn = Array2::zeros((mshell, ntyp));
        let kcn_en = Array2::zeros((mshell, ntyp));
        let kq1 = Array2::zeros((mshell, ntyp));
        let kq2 = Array2::zeros((mshell, ntyp));
        let mut hscale = Array4::zeros((mshell, mshell, ntyp, ntyp));
        let mut shpoly = Array2::zeros((mshell, ntyp));
        let shpoly2 = Array2::zeros((mshell, ntyp));
        let shpoly4 = Array2::zeros((mshell, ntyp));
        let mut rad = Array1::zeros(ntyp);
        let mut refocc = Array2::zeros((mshell, ntyp));
        let ksig = Array2::ones((ntyp, ntyp));
        let kpi = Array2::ones((ntyp, ntyp));
        let kdel = Array2::ones((ntyp, ntyp));

        for (type_idx, &element) in unique_elements.iter().enumerate() {
            let z = element.atomic_number() as usize;
            if z == 0 || z > gfn2_basis_data::MAX_ELEM {
                continue;
            }
            rad[[type_idx]] = shell_cutoff_radius(z);

            for shell in 0..mshell {
                if shell < gfn2_basis_data::MAX_SHELL {
                    selfenergy[[shell, type_idx]] = gfn2_h0_data::GFN2_SELFENERGY[z][shell];
                }
                if let Some(param_idx) = h0_shell_value_index(basis, ntyp, type_idx, shell, true) {
                    if param_idx < gfn2_basis_data::MAX_SHELL {
                        kcn[[shell, type_idx]] = gfn2_h0_data::GFN2_KCN[z][param_idx];
                        shpoly[[shell, type_idx]] = gfn2_h0_data::GFN2_SHPOLY[z][param_idx];
                        refocc[[shell, type_idx]] = gfn2_h0_data::GFN2_REFOCC[z][param_idx];
                    }
                }
            }

            for (other_type_idx, &other_element) in unique_elements.iter().enumerate() {
                let other_z = other_element.atomic_number() as usize;
                for shell_i in 0..mshell {
                    for shell_j in 0..mshell {
                        hscale[[shell_i, shell_j, type_idx, other_type_idx]] =
                            gfn2_h0_hscale(z, other_z, shell_i, shell_j);
                    }
                }
            }
        }

        Ok(Self {
            method: CoreMethod::Gfn2,
            ntyp,
            mshell,
            element_map: unique_elements,
            selfenergy,
            kcn,
            kcn_en,
            kq1,
            kq2,
            hscale,
            shpoly,
            shpoly2,
            shpoly4,
            rad,
            refocc,
            ksig,
            kpi,
            kdel,
        })
    }

    /// Create a new GFN1-xTB Hamiltonian
    pub fn new_gfn1(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        let params = Gfn1Parameters::default();
        Self::from_parameter_tables(
            structure,
            basis,
            H0ParameterTables {
                method: CoreMethod::Gfn1,
                selfenergy: &params.selfenergy,
                kcn: &params.kcn,
                kq1: &params.kq1,
                kq2: &params.kq2,
                hscale: &params.hscale,
                shpoly: &params.shpoly,
                refocc: &params.refocc,
                ksig: &params.ksig,
                kpi: &params.kpi,
                kdel: &params.kdel,
                angular_shell_values: false,
            },
        )
    }

    /// Create a new IPEA1-xTB Hamiltonian
    pub fn new_ipea1(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        let params = Ipea1Parameters::default();
        Self::from_parameter_tables(
            structure,
            basis,
            H0ParameterTables {
                method: CoreMethod::Ipea1,
                selfenergy: &params.selfenergy,
                kcn: &params.kcn,
                kq1: &params.kq1,
                kq2: &params.kq2,
                hscale: &params.hscale,
                shpoly: &params.shpoly,
                refocc: &params.refocc,
                ksig: &params.ksig,
                kpi: &params.kpi,
                kdel: &params.kdel,
                angular_shell_values: false,
            },
        )
    }

    /// Create a new g-xTB H0 object from the real extracted g-xTB tables.
    ///
    /// This mirrors the closed `new_gxtb_h0spec`/H0 accessor split:
    ///
    /// - SI Sec. 1.7.1, Eq. 65 shell levels are copied by q-vSZP shell index
    ///   from `ps_h0_selfenergy` and `ps_h0_selfenergy_cn`.
    /// - SI Eq. 67 prints a first-order shell polynomial in `R_AB/R_AB^cov`.
    ///   The closed generic H0 object has a wider contract: a zero base
    ///   square-root slot plus decompiled `get_shpoly2` and `get_shpoly4`
    ///   slots for the linear and quadratic-distance terms.
    /// - SI Eq. 64 global Wolfsberg scaling uses the angular matrix recovered
    ///   from decompiled `new_gxtb_h0spec`/`get_hscale`.
    /// - Diatomic-frame sigma/pi/delta scales use decompiled `get_diat_scale`.
    ///
    /// g-xTB has no GFN-style H0 charge-shift accessor in the recovered x64
    /// spec object; charge dependence enters the q-vSZP basis update instead.
    pub fn new_gxtb(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        let element_map = gxtb_h0_basis_type_elements(structure, basis)?;
        let ntyp = element_map.len();
        let mshell = basis.max_shell_per_element();

        let mut selfenergy = Array2::zeros((mshell, ntyp));
        let mut kcn = Array2::zeros((mshell, ntyp));
        let kcn_en = Array2::zeros((mshell, ntyp));
        let kq1 = Array2::zeros((mshell, ntyp));
        let kq2 = Array2::zeros((mshell, ntyp));
        let mut hscale = Array4::zeros((mshell, mshell, ntyp, ntyp));
        let shpoly = Array2::zeros((mshell, ntyp));
        let mut shpoly2 = Array2::zeros((mshell, ntyp));
        let mut shpoly4 = Array2::zeros((mshell, ntyp));
        let mut rad = Array1::zeros(ntyp);
        let mut refocc = Array2::zeros((mshell, ntyp));
        let mut ksig = Array2::ones((ntyp, ntyp));
        let mut kpi = Array2::ones((ntyp, ntyp));
        let mut kdel = Array2::ones((ntyp, ntyp));

        for (type_idx, &element) in element_map.iter().enumerate() {
            let z = element.atomic_number() as usize;
            let z0 = gxtb_element_index(z).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB H0 has no parameter table for atomic number {z}"
                ))
            })?;
            let basis_shells = *basis.nsh_id.get(type_idx).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB H0 basis is missing shell count for element type {type_idx}"
                ))
            })?;
            let expected_shells = gxtb_xtb_param_data::NSHELL[z0];
            if basis_shells != expected_shells {
                return Err(Error::InvalidInput(format!(
                    "g-xTB H0 needs q-vSZP shell layout for atomic number {z}: expected {expected_shells} shells, got {basis_shells}"
                )));
            }

            rad[[type_idx]] = gxtb_h0_radius(z).ok_or_else(|| {
                Error::InvalidInput(format!("g-xTB H0 missing radius for atomic number {z}"))
            })?;
            for shell in 0..basis_shells {
                let angular =
                    h0_basis_shell_angular(basis, ntyp, type_idx, shell).ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "g-xTB H0 could not read angular momentum for type {type_idx} shell {shell}"
                        ))
                    })?;
                selfenergy[[shell, type_idx]] = gxtb_h0_selfenergy(z, shell).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB H0 missing selfenergy for atomic number {z} shell {shell}"
                    ))
                })?;
                kcn[[shell, type_idx]] = gxtb_h0_cn_shift(z, shell).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB H0 missing CN shift for atomic number {z} shell {shell}"
                    ))
                })?;
                shpoly2[[shell, type_idx]] = gxtb_h0_shpoly2(z, angular).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB H0 missing shpoly2 for atomic number {z} angular momentum {angular}"
                    ))
                })?;
                shpoly4[[shell, type_idx]] = gxtb_h0_shpoly4(z, angular).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB H0 missing shpoly4 for atomic number {z} angular momentum {angular}"
                    ))
                })?;
                refocc[[shell, type_idx]] = gxtb_h0_reference_occ(z, shell).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB H0 missing reference occupation for atomic number {z} shell {shell}"
                    ))
                })?;
            }

            for (other_type_idx, &other_element) in element_map.iter().enumerate() {
                let other_z = other_element.atomic_number() as usize;
                let other_z0 = gxtb_element_index(other_z).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB H0 has no parameter table for atomic number {other_z}"
                    ))
                })?;
                let other_basis_shells = *basis.nsh_id.get(other_type_idx).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB H0 basis is missing shell count for element type {other_type_idx}"
                    ))
                })?;
                let other_expected_shells = gxtb_xtb_param_data::NSHELL[other_z0];
                if other_basis_shells != other_expected_shells {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB H0 needs q-vSZP shell layout for atomic number {other_z}: expected {other_expected_shells} shells, got {other_basis_shells}"
                    )));
                }

                for shell_i in 0..basis_shells {
                    let angular_i =
                        h0_basis_shell_angular(basis, ntyp, type_idx, shell_i).ok_or_else(
                            || {
                                Error::InvalidInput(format!(
                                    "g-xTB H0 could not read angular momentum for type {type_idx} shell {shell_i}"
                                ))
                            },
                        )?;
                    for shell_j in 0..other_basis_shells {
                        let angular_j = h0_basis_shell_angular(
                            basis,
                            ntyp,
                            other_type_idx,
                            shell_j,
                        )
                        .ok_or_else(|| {
                            Error::InvalidInput(format!(
                                "g-xTB H0 could not read angular momentum for type {other_type_idx} shell {shell_j}"
                            ))
                        })?;
                        hscale[[shell_i, shell_j, type_idx, other_type_idx]] =
                            gxtb_h0_angular_hscale(angular_i, angular_j).ok_or_else(|| {
                                Error::InvalidInput(format!(
                                    "g-xTB H0 missing hscale for angular momenta {angular_i}/{angular_j}"
                                ))
                            })?;
                    }
                }

                ksig[[type_idx, other_type_idx]] =
                    gxtb_h0_diatomic_scale(z, other_z, BondType::Sigma).ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "g-xTB H0 missing sigma scale for atomic numbers {z}/{other_z}"
                        ))
                    })?;
                kpi[[type_idx, other_type_idx]] = gxtb_h0_diatomic_scale(z, other_z, BondType::Pi)
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "g-xTB H0 missing pi scale for atomic numbers {z}/{other_z}"
                        ))
                    })?;
                kdel[[type_idx, other_type_idx]] =
                    gxtb_h0_diatomic_scale(z, other_z, BondType::Delta).ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "g-xTB H0 missing delta scale for atomic numbers {z}/{other_z}"
                        ))
                    })?;
            }
        }

        Ok(Self {
            method: CoreMethod::Gxtb,
            ntyp,
            mshell,
            element_map,
            selfenergy,
            kcn,
            kcn_en,
            kq1,
            kq2,
            hscale,
            shpoly,
            shpoly2,
            shpoly4,
            rad,
            refocc,
            ksig,
            kpi,
            kdel,
        })
    }

    /// Create a g-xTB-shaped Hamiltonian from caller-supplied parameter tables.
    ///
    /// This wires g-xTB into the existing H0 infrastructure without installing
    /// provisional parameter values. Use it with real extracted g-xTB tables.
    pub fn new_gxtb_from_tables(
        structure: &Structure,
        basis: &BasisSet,
        tables: GxtbH0ParameterTables<'_>,
    ) -> Result<Self> {
        let mut h0 = Self::from_parameter_tables(
            structure,
            basis,
            H0ParameterTables {
                method: CoreMethod::Gxtb,
                selfenergy: tables.selfenergy,
                kcn: tables.kcn,
                kq1: tables.kq1,
                kq2: tables.kq2,
                hscale: tables.hscale,
                shpoly: tables.shpoly,
                refocc: tables.refocc,
                ksig: tables.ksig,
                kpi: tables.kpi,
                kdel: tables.kdel,
                angular_shell_values: tables.angular_shell_values,
            },
        )?;
        fill_h0_shell_table_from_parameter_values(
            basis,
            &h0.element_map,
            tables.shpoly2,
            tables.angular_shell_values,
            &mut h0.shpoly2,
        );
        fill_h0_shell_table_from_parameter_values(
            basis,
            &h0.element_map,
            tables.shpoly4,
            tables.angular_shell_values,
            &mut h0.shpoly4,
        );
        Ok(h0)
    }

    /// Returns true when this Hamiltonian was constructed from GFN2 parameters.
    pub fn is_gfn2(&self) -> bool {
        matches!(self.method, CoreMethod::Gfn2)
    }

    /// Returns true when this Hamiltonian was constructed with g-xTB H0 tables.
    pub fn is_gxtb(&self) -> bool {
        matches!(self.method, CoreMethod::Gxtb)
    }

    fn shell_polynomial_factors(distance: Real, rad_sum: Real) -> (Real, Real, Real) {
        // SI Sec. 1.7.1 Eqs. 66-67 describe the first-order g-xTB term.
        // The closed generic H0 worker also consumes the legacy square-root
        // slot and the decompiled `get_shpoly4` slot with these three factors.
        let scaled_distance = (distance / rad_sum.max(1.0e-12)).max(0.0);
        (
            scaled_distance.sqrt(),
            scaled_distance,
            distance * scaled_distance,
        )
    }

    // Recovery ledger, 2026-07:
    /// EHT/H0 response owns two independent surfaces: shell levels shifted by
    /// internal CN (SI Eq. 65) and the shell-polynomial distance gate (SI Eq. 67).
    /// The binary call path initializes this layer before SCF and does not rebase
    /// it after density refresh. The recovered generic-H0 square-root/linear/
    /// quadratic replay is now the production default because `new_gxtb_h0spec`
    /// exposes both `get_shpoly2` and `get_shpoly4` as live generic-H0 slots.
    fn shell_polynomial_value(
        &self,
        element_type: usize,
        shell: usize,
        sqrt_arg: Real,
        linear_arg: Real,
        quadratic_arg: Real,
    ) -> Real {
        // Released `new_gxtb_h0spec` exposes all three generic-H0 slots.  This
        // evidence-bound combination is the only runtime owner; former
        // recovery-time candidate modes are intentionally unavailable.
        1.0 + self.get_shpoly(element_type, shell) * sqrt_arg
            + self.get_shpoly2(element_type, shell) * linear_arg
            + self.get_shpoly4(element_type, shell) * quadratic_arg
    }

    fn shell_polynomial_radial_derivative(
        &self,
        element_type: usize,
        shell: usize,
        d_sqrt_arg_dr: Real,
        d_linear_arg_dr: Real,
        d_quadratic_arg_dr: Real,
    ) -> Real {
        self.get_shpoly(element_type, shell) * d_sqrt_arg_dr
            + self.get_shpoly2(element_type, shell) * d_linear_arg_dr
            + self.get_shpoly4(element_type, shell) * d_quadratic_arg_dr
    }

    /// Rendered SI Sec. 1.7 Eq. 67 paper-only projection.
    ///
    /// The released generic-H0 worker consumes additional square-root and
    /// quadratic slots, so keep the printed paper equation separately named
    /// and test-only rather than exposing it as a runtime selector.
    #[cfg(test)]
    fn paper_linear_shell_polynomial_value(
        &self,
        element_type: usize,
        shell: usize,
        linear_arg: Real,
    ) -> Real {
        1.0 + self.get_shpoly2(element_type, shell) * linear_arg
    }

    #[cfg(test)]
    fn paper_linear_shell_polynomial_radial_derivative(
        &self,
        element_type: usize,
        shell: usize,
        d_linear_arg_dr: Real,
    ) -> Real {
        self.get_shpoly2(element_type, shell) * d_linear_arg_dr
    }

    /// Build Hamiltonian matrix from overlap and parameters
    pub fn build_hamiltonian(
        &self,
        overlap: &Array2<Real>,
        species: &[Element],
        shell_offsets: &[usize],
    ) -> Array2<Real> {
        let mut hamiltonian = overlap.clone();

        // Apply diagonal scaling
        for i in 0..species.len() {
            let element_i = species[i];
            let type_i = self
                .element_map
                .iter()
                .position(|&e| e == element_i)
                .unwrap_or_else(|| {
                    panic!(
                        "Hamiltonian has no parameters for atomic number {}",
                        element_i.atomic_number()
                    )
                });
            let shell_start = shell_offsets[i];
            let shell_end = shell_offsets[i + 1];

            for ish in 0..(shell_end - shell_start) {
                let diag_index = shell_start + ish;
                let selfenergy = self.get_selfenergy(type_i, ish);
                hamiltonian[[diag_index, diag_index]] = selfenergy;
            }
        }

        // Apply off-diagonal scaling
        for i in 0..species.len() {
            let element_i = species[i];
            let type_i = self
                .element_map
                .iter()
                .position(|&e| e == element_i)
                .unwrap_or_else(|| {
                    panic!(
                        "Hamiltonian has no parameters for atomic number {}",
                        element_i.atomic_number()
                    )
                });
            let shell_start_i = shell_offsets[i];
            let shell_end_i = shell_offsets[i + 1];

            for j in (i + 1)..species.len() {
                let element_j = species[j];
                let type_j = self
                    .element_map
                    .iter()
                    .position(|&e| e == element_j)
                    .unwrap_or_else(|| {
                        panic!(
                            "Hamiltonian has no parameters for atomic number {}",
                            element_j.atomic_number()
                        )
                    });
                let shell_start_j = shell_offsets[j];
                let shell_end_j = shell_offsets[j + 1];

                for ish in 0..(shell_end_i - shell_start_i) {
                    let si = shell_start_i + ish;
                    for jsh in 0..(shell_end_j - shell_start_j) {
                        let sj = shell_start_j + jsh;

                        let hscale = self.get_hscale(type_i, type_j, ish, jsh);
                        hamiltonian[[si, sj]] = hscale * overlap[[si, sj]];
                        hamiltonian[[sj, si]] = hamiltonian[[si, sj]];
                    }
                }
            }
        }

        hamiltonian
    }

    /// Get shell self-energy in batch form (Fortran-style), optionally including
    /// CN/EN and charge dependent terms and their first derivatives.
    pub fn get_selfenergy_batch(
        &self,
        elements: &[Element],
        shells: &[usize],
        cn: Option<&[Real]>,
        en: Option<&[Real]>,
        q: Option<&[Real]>,
        mut dsedcn: Option<&mut [Real]>,
        mut dsedq: Option<&mut [Real]>,
    ) -> Vec<Real> {
        let n = elements.len();
        assert_eq!(
            shells.len(),
            n,
            "selfenergy batch needs one shell index per element"
        );
        if let Some(cn) = cn {
            assert_eq!(cn.len(), n, "selfenergy batch CN length mismatch");
        }
        if let Some(en) = en {
            assert_eq!(en.len(), n, "selfenergy batch EN length mismatch");
        }
        if let Some(q) = q {
            assert_eq!(q.len(), n, "selfenergy batch charge length mismatch");
        }
        if let Some(out) = dsedcn.as_ref() {
            assert_eq!(out.len(), n, "selfenergy dsedcn output length mismatch");
        }
        if let Some(out) = dsedq.as_ref() {
            assert_eq!(out.len(), n, "selfenergy dsedq output length mismatch");
        }

        let mut values = vec![0.0; n];
        self.get_selfenergy_batch_into(
            elements,
            shells,
            cn,
            en,
            q,
            &mut values,
            dsedcn.take(),
            dsedq.take(),
        )
        .expect("allocated selfenergy batch output must match input slices");

        values
    }

    pub fn get_selfenergy_batch_into(
        &self,
        elements: &[Element],
        shells: &[usize],
        cn: Option<&[Real]>,
        en: Option<&[Real]>,
        q: Option<&[Real]>,
        values: &mut [Real],
        dsedcn: Option<&mut [Real]>,
        dsedq: Option<&mut [Real]>,
    ) -> Result<()> {
        let n = elements.len();
        if shells.len() != n {
            return Err(Error::InvalidInput(format!(
                "selfenergy shell index length {} does not match element length {n}",
                shells.len()
            )));
        }
        for (name, len) in [
            ("coordination-number", cn.map(|v| v.len())),
            ("electronegativity", en.map(|v| v.len())),
            ("charge", q.map(|v| v.len())),
        ] {
            if let Some(len) = len {
                if len != n {
                    return Err(Error::InvalidInput(format!(
                        "selfenergy {name} length {len} does not match element length {n}"
                    )));
                }
            }
        }

        if values.len() != n {
            return Err(Error::InvalidInput(format!(
                "selfenergy output length {} does not match required {}",
                values.len(),
                n
            )));
        }
        if let Some(out) = dsedcn.as_ref() {
            if out.len() != n {
                return Err(Error::InvalidInput(format!(
                    "selfenergy dsedcn length {} does not match required {}",
                    out.len(),
                    n
                )));
            }
        }
        if let Some(out) = dsedq.as_ref() {
            if out.len() != n {
                return Err(Error::InvalidInput(format!(
                    "selfenergy dsedq length {} does not match required {}",
                    out.len(),
                    n
                )));
            }
        }

        let mut dsedcn = dsedcn;
        let mut dsedq = dsedq;

        values.iter_mut().for_each(|value| *value = 0.0);
        if let Some(out) = dsedcn.as_deref_mut() {
            out.iter_mut().for_each(|value| *value = 0.0);
        }
        if let Some(out) = dsedq.as_deref_mut() {
            out.iter_mut().for_each(|value| *value = 0.0);
        }

        for (i, (&element, &sh)) in elements.iter().zip(shells).enumerate() {
            let et = self
                .element_map
                .iter()
                .position(|&e| e == element)
                .unwrap_or_else(|| {
                    panic!(
                        "Hamiltonian has no parameters for atomic number {}",
                        element.atomic_number()
                    )
                });
            assert!(
                sh < self.mshell,
                "Hamiltonian has no parameter slot for shell {sh}"
            );

            let mut value = self.selfenergy[[sh, et]];
            let mut d_cn = 0.0;
            let mut d_q = 0.0;

            if let Some(cn_vals) = cn {
                let cn_i = cn_vals[i];
                value -= self.kcn[[sh, et]] * cn_i;
                d_cn -= self.kcn[[sh, et]];

                if let Some(en_vals) = en {
                    let en_i = en_vals[i];
                    value -= self.kcn_en[[sh, et]] * cn_i * en_i;
                    d_cn -= self.kcn_en[[sh, et]] * en_i;
                }
            }

            if let Some(q_vals) = q {
                let q_i = q_vals[i];
                value -= self.kq1[[sh, et]] * q_i + self.kq2[[sh, et]] * q_i * q_i;
                d_q -= self.kq1[[sh, et]] + 2.0 * self.kq2[[sh, et]] * q_i;
            }

            values[i] = value;
            if let Some(out) = dsedcn.as_deref_mut() {
                out[i] = d_cn;
            }
            if let Some(out) = dsedq.as_deref_mut() {
                out[i] = d_q;
            }
        }

        Ok(())
    }

    /// Assemble a Hamiltonian matrix from an optional base matrix and multipole
    /// integrals. Off-diagonal shell couplings are built from overlap, hscale and
    /// shell-distance scaling.
    pub fn assemble_hamiltonian(
        &self,
        base: Option<&Array2<Real>>,
        integrals: HamiltonianIntegrals,
        structure: &Structure,
        basis: &BasisSet,
    ) -> Result<HamiltonianAssembly> {
        self.assemble_hamiltonian_with_shell_selfenergy(base, integrals, structure, basis, None)
    }

    /// Assemble a Hamiltonian matrix while optionally overriding per-shell self energies.
    /// When `shell_selfenergy` is provided, it must be sized as `basis.nsh` and indexed by
    /// global shell id (`ish`).
    pub fn assemble_hamiltonian_with_shell_selfenergy(
        &self,
        base: Option<&Array2<Real>>,
        integrals: HamiltonianIntegrals,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
    ) -> Result<HamiltonianAssembly> {
        self.assemble_hamiltonian_with_shell_selfenergy_ref(
            base,
            &integrals,
            structure,
            basis,
            shell_selfenergy,
        )
    }

    pub fn assemble_hamiltonian_with_shell_selfenergy_and_translations(
        &self,
        base: Option<&Array2<Real>>,
        integrals: HamiltonianIntegrals,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
        translations: ArrayView2<'_, Real>,
    ) -> Result<HamiltonianAssembly> {
        self.assemble_hamiltonian_with_shell_selfenergy_ref_with_translations(
            base,
            &integrals,
            structure,
            basis,
            shell_selfenergy,
            translations,
        )
    }

    pub(crate) fn assemble_hamiltonian_with_shell_selfenergy_ref(
        &self,
        base: Option<&Array2<Real>>,
        integrals: &HamiltonianIntegrals,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
    ) -> Result<HamiltonianAssembly> {
        let cutoff = basis.realspace_cutoff(None);
        let translations_vec = lattice_translations_for_cutoff(structure, cutoff)?;
        let mut translations = Array2::zeros((translations_vec.len(), 3));
        for (row, translation) in translations_vec.iter().enumerate() {
            translations[[row, 0]] = translation[0];
            translations[[row, 1]] = translation[1];
            translations[[row, 2]] = translation[2];
        }
        self.assemble_hamiltonian_with_shell_selfenergy_ref_with_translations(
            base,
            integrals,
            structure,
            basis,
            shell_selfenergy,
            translations.view(),
        )
    }

    pub(crate) fn assemble_hamiltonian_with_shell_selfenergy_ref_with_translations(
        &self,
        base: Option<&Array2<Real>>,
        integrals: &HamiltonianIntegrals,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
        translations: ArrayView2<'_, Real>,
    ) -> Result<HamiltonianAssembly> {
        let nao = basis.nao();
        if integrals.overlap.nrows() != nao || integrals.overlap.ncols() != nao {
            return Err(Error::InvalidInput(format!(
                "overlap dimensions {}x{} do not match basis nao {}",
                integrals.overlap.nrows(),
                integrals.overlap.ncols(),
                nao
            )));
        }

        let shell_selfenergy = if let Some(se) = shell_selfenergy {
            if se.len() != basis.nsh {
                return Err(Error::InvalidInput(format!(
                    "shell_selfenergy length {} does not match basis shells {}",
                    se.len(),
                    basis.nsh
                )));
            }
            Some(se)
        } else {
            None
        };

        let mut hamiltonian = if let Some(base_h) = base {
            if base_h.nrows() != nao || base_h.ncols() != nao {
                return Err(Error::InvalidInput(format!(
                    "base Hamiltonian dimensions {}x{} do not match basis nao {}",
                    base_h.nrows(),
                    base_h.ncols(),
                    nao
                )));
            }
            base_h.clone()
        } else {
            Array2::zeros((nao, nao))
        };

        let mut atom_type_indices = Vec::new();
        prepare_atom_type_indices(structure, basis, self, &mut atom_type_indices)?;

        let cutoff = basis.realspace_cutoff(None);
        let cutoff2 = cutoff * cutoff;
        let translations = translation_rows_from_view(translations)?;
        let ntyp_basis = basis.nsh_id.len().max(1);

        // Fortran-style AO Hamiltonian assembly:
        // hij = 0.5 * (self_i + self_j) * hscale * shpoly    for inter-atomic terms
        // hij = 0.5 * (self_i + self_j)                      for onsite terms
        // H(mu,nu) += S(mu,nu) * hij
        for iat in 0..structure.natoms {
            let type_i = atom_type_indices[iat];
            let is = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];
            let pos_i = structure.positions[iat];

            for jat in 0..structure.natoms {
                let type_j = atom_type_indices[jat];
                let js = basis.ish_at[jat];
                let nsh_j = basis.nsh_at[jat];
                let pos_j = structure.positions[jat];

                for tr in &translations {
                    let dx = pos_i.x - pos_j.x - tr[0];
                    let dy = pos_i.y - pos_j.y - tr[1];
                    let dz = pos_i.z - pos_j.z - tr[2];
                    let r2 = dx * dx + dy * dy + dz * dz;
                    if r2 > cutoff2 {
                        continue;
                    }
                    let distance = r2.sqrt();
                    let rvec = [dx, dy, dz];

                    // In periodic systems, only (i == j, T = 0) is onsite.
                    // Self-image terms (i == j, T != 0) are interatomic.
                    let is_onsite = iat == jat
                        && tr[0].abs() < 1.0e-12
                        && tr[1].abs() < 1.0e-12
                        && tr[2].abs() < 1.0e-12;
                    let gxtb_scaled_overlap = if self.is_gxtb() && !is_onsite {
                        Some(gxtb_diatomic_scaled_overlap_block(
                            basis, iat, jat, type_i, type_j, r2, &rvec, self,
                        )?)
                    } else {
                        None
                    };

                    for local_ish in 0..nsh_i {
                        let ish = is + local_ish;
                        let iao_i = basis.iao_sh[ish];
                        let nao_i = basis.nao_sh[ish];
                        let se_i = shell_selfenergy
                            .map(|se| se[ish])
                            .unwrap_or_else(|| self.get_selfenergy(type_i, local_ish));
                        let ish_type = basis.sh2type[ish];
                        let idx_i = local_ish * ntyp_basis + ish_type;
                        let cgto_i =
                            basis
                                .cgtos
                                .get(idx_i)
                                .and_then(|shells| shells.first())
                                .ok_or_else(|| {
                                    Error::InvalidInput(format!(
                                        "missing CGTO for shell i: atom={iat} shell={local_ish} type={ish_type}"
                                    ))
                                })?;

                        for local_jsh in 0..nsh_j {
                            let jsh = js + local_jsh;
                            let iao_j = basis.iao_sh[jsh];
                            let nao_j = basis.nao_sh[jsh];
                            let se_j = shell_selfenergy
                                .map(|se| se[jsh])
                                .unwrap_or_else(|| self.get_selfenergy(type_j, local_jsh));
                            let jsh_type = basis.sh2type[jsh];
                            let idx_j = local_jsh * ntyp_basis + jsh_type;
                            let cgto_j = basis
                                .cgtos
                                .get(idx_j)
                                .and_then(|shells| shells.first())
                                .ok_or_else(|| {
                                    Error::InvalidInput(format!(
                                        "missing CGTO for shell j: atom={jat} shell={local_jsh} type={jsh_type}"
                                    ))
                                })?;

                            let mut hij = 0.5 * (se_i + se_j);

                            if !is_onsite {
                                // Fortran orientation for H(row=j,col=i):
                                // hscale(jsh, ish, jzp, izp)
                                let hscale = self.get_hscale(type_j, type_i, local_jsh, local_ish);
                                let rad_i = self.rad[type_i];
                                let rad_j = self.rad[type_j];
                                let rad_sum = (rad_i + rad_j).max(1.0e-12);
                                let (sqrt_arg, linear_arg, quadratic_arg) =
                                    Self::shell_polynomial_factors(distance, rad_sum);
                                let shpoly_i = self.shell_polynomial_value(
                                    type_i,
                                    local_ish,
                                    sqrt_arg,
                                    linear_arg,
                                    quadratic_arg,
                                );
                                let shpoly_j = self.shell_polynomial_value(
                                    type_j,
                                    local_jsh,
                                    sqrt_arg,
                                    linear_arg,
                                    quadratic_arg,
                                );
                                let shpoly = shpoly_i * shpoly_j;
                                hij *= hscale * shpoly;
                            }

                            if hij == 0.0 {
                                continue;
                            }

                            if let Some(scaled_overlap) = gxtb_scaled_overlap.as_ref() {
                                let row_offset = SMAP[local_jsh];
                                let col_offset = SMAP[local_ish];
                                for mu in 0..nao_i {
                                    for nu in 0..nao_j {
                                        let row = iao_j + nu;
                                        let col = iao_i + mu;
                                        hamiltonian[[row, col]] += hij
                                            * scaled_overlap[[row_offset + nu, col_offset + mu]];
                                    }
                                }
                            } else {
                                let s = overlap_cgto(cgto_j, cgto_i, r2, &rvec, basis.intcut);
                                for mu in 0..nao_i {
                                    for nu in 0..nao_j {
                                        let row = iao_j + nu;
                                        let col = iao_i + mu;
                                        hamiltonian[[row, col]] += hij * s[[nu, mu]];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Keep numerical symmetry robust against roundoff.
        hamiltonian = (&hamiltonian + &hamiltonian.t()) * 0.5;

        Ok(HamiltonianAssembly { hamiltonian })
    }

    /// Build overlap, dipole, quadrupole and H0 together in one forward traversal.
    ///
    /// This mirrors tblite's `get_hamiltonian` structure:
    /// - offsite shell pairs over an adjacency list
    /// - onsite shell pairs in a dedicated zero-vector pass
    fn build_h0_dense_reference_impl(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
        realspace_cutoff: Option<Real>,
        mut sparse_accumulator: Option<&mut SparseIntegralAccumulator>,
        symmetrize_hamiltonian: bool,
        metadata_cache: Option<&mut H0PreparedMetadata>,
        mut timing: Option<&mut H0ForwardTimingSummary>,
    ) -> Result<DenseH0Assembly> {
        if let Some(se) = shell_selfenergy {
            if se.len() != basis.nsh {
                return Err(Error::InvalidInput(format!(
                    "shell_selfenergy length {} does not match basis shells {}",
                    se.len(),
                    basis.nsh
                )));
            }
        }

        let nao = basis.nao();
        let mut overlap = Array2::zeros((nao, nao));
        let collect_dense_multipoles = sparse_accumulator.is_none();
        let mut dipole =
            collect_dense_multipoles.then(|| std::array::from_fn(|_| Array2::zeros((nao, nao))));
        let mut quadrupole =
            collect_dense_multipoles.then(|| std::array::from_fn(|_| Array2::zeros((nao, nao))));
        let mut hamiltonian: Array2<Real> = Array2::zeros((nao, nao));

        let cutoff = realspace_cutoff.unwrap_or_else(|| basis.realspace_cutoff(None));
        if !cutoff.is_finite() || cutoff <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "H0 real-space cutoff must be positive and finite, got {cutoff}"
            )));
        }
        let adjacency_started = timing.as_ref().map(|_| Instant::now());
        let periodic_pairs = PeriodicPairList::new(structure, cutoff)?;
        if let (Some(stats), Some(started)) = (timing.as_deref_mut(), adjacency_started) {
            stats.adjacency_time += started.elapsed();
        }

        let mut local_metadata = H0PreparedMetadata::default();
        let metadata = if let Some(cache) = metadata_cache {
            cache.ensure(structure, basis, self)?;
            cache
        } else {
            local_metadata.ensure(structure, basis, self)?;
            &mut local_metadata
        };
        let atom_type_indices = metadata.atom_type_indices();
        let shell_cgto_indices = metadata.shell_cgto_indices();
        let shell_pair_screening_cutoff2 = metadata.shell_pair_screening_cutoff2();
        let mut multipole_workspace = MultipoleCgtoWorkspace::default();

        let nat = structure.natoms;

        let offsite_started = timing.as_ref().map(|_| Instant::now());
        for iat in 0..nat {
            let type_i = atom_type_indices[iat];
            let is = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];
            for &pair in periodic_pairs.pairs_for_atom(iat) {
                if pair.is_central_self() {
                    continue;
                }
                let jat = pair.jat;
                let type_j = atom_type_indices[jat];
                let js = basis.ish_at[jat];
                let nsh_j = basis.nsh_at[jat];
                let vec = pair.displacement(structure);
                let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
                if r2 <= Real::EPSILON {
                    continue;
                }
                let distance = r2.sqrt();
                let (sqrt_arg, linear_arg, quadratic_arg) =
                    Self::shell_polynomial_factors(distance, self.rad[type_j] + self.rad[type_i]);
                let gxtb_scaled_overlap = if self.is_gxtb() {
                    Some(gxtb_diatomic_scaled_overlap_block(
                        basis, iat, jat, type_i, type_j, r2, &vec, self,
                    )?)
                } else {
                    None
                };

                for local_ish in 0..nsh_i {
                    let ish = is + local_ish;
                    let iao_i = basis.iao_sh[ish];
                    let se_i = shell_selfenergy
                        .map(|se| se[ish])
                        .unwrap_or_else(|| self.get_selfenergy(type_i, local_ish));
                    let idx_i = shell_cgto_indices[ish];
                    let cgto_i = basis
                        .cgtos
                        .get(idx_i)
                        .and_then(|shells| shells.first())
                        .ok_or_else(|| {
                            Error::InvalidInput(format!(
                                "missing CGTO for shell i: atom={iat} shell={local_ish} idx={idx_i}"
                            ))
                        })?;
                    let shpoly_i = self.shell_polynomial_value(
                        type_i,
                        local_ish,
                        sqrt_arg,
                        linear_arg,
                        quadratic_arg,
                    );
                    let nao_i = basis.nao_sh[ish];

                    for local_jsh in 0..nsh_j {
                        let jsh = js + local_jsh;
                        let se_j = shell_selfenergy
                            .map(|se| se[jsh])
                            .unwrap_or_else(|| self.get_selfenergy(type_j, local_jsh));
                        let hscale = self.get_hscale(type_j, type_i, local_jsh, local_ish);
                        let shpoly_j = self.shell_polynomial_value(
                            type_j,
                            local_jsh,
                            sqrt_arg,
                            linear_arg,
                            quadratic_arg,
                        );
                        let hij = 0.5 * (se_i + se_j) * hscale * shpoly_i * shpoly_j;
                        if hij == 0.0 {
                            continue;
                        }

                        let iao_j = basis.iao_sh[jsh];
                        let nao_j = basis.nao_sh[jsh];
                        let idx_j = shell_cgto_indices[jsh];
                        let cgto_j = basis
                            .cgtos
                            .get(idx_j)
                            .and_then(|shells| shells.first())
                            .ok_or_else(|| {
                                Error::InvalidInput(format!(
                                "missing CGTO for shell j: atom={jat} shell={local_jsh} idx={idx_j}"
                            ))
                            })?;
                        if r2 > shell_pair_screening_cutoff2[shell_pair_key(basis.nsh, jsh, ish)] {
                            continue;
                        }

                        let span = AoShellBlockSpan {
                            row_shell: jsh,
                            col_shell: ish,
                            row_start: iao_j,
                            col_start: iao_i,
                            nrows: nao_j,
                            ncols: nao_i,
                        };
                        let reverse_span = SparseIntegralAccumulator::reverse_span(span);
                        let reverse_shift = (iat != jat).then_some(&vec);
                        let raw_overlap_hij = if gxtb_scaled_overlap.is_some() {
                            // g-xTB H0 uses the diatomic-frame scaled overlap in
                            // Eq. 64 / SI Eq. 63.  The fused H0 path must still
                            // materialize raw overlap, dipole, and quadrupole
                            // integrals for the non-H0 terms, so suppress only
                            // the raw-overlap Hamiltonian accumulation here.
                            0.0
                        } else {
                            hij
                        };
                        let (overlap_nonzero, reverse_overlap_nonzero) = {
                            let mut multipole_writer = if let (Some(dipole), Some(quadrupole)) =
                                (dipole.as_mut(), quadrupole.as_mut())
                            {
                                H0MultipoleWriter::Dense { dipole, quadrupole }
                            } else {
                                let acc = sparse_accumulator.as_deref_mut().ok_or_else(|| {
                                    Error::InvalidInput(
                                        "missing H0 multipole integral writer".to_string(),
                                    )
                                })?;
                                H0MultipoleWriter::Sparse(SparseMultipoleShellPairWriter::new(
                                    acc,
                                    span,
                                    reverse_span,
                                ))
                            };

                            if let Some(result) = accumulate_h0_shell_pair_direct_spd(
                                &mut overlap,
                                &mut hamiltonian,
                                &mut multipole_writer,
                                span,
                                raw_overlap_hij,
                                reverse_shift,
                                cgto_j,
                                cgto_i,
                                r2,
                                &vec,
                                basis.intcut,
                            ) {
                                if let Some(stats) = timing.as_deref_mut() {
                                    stats.direct_spd_shell_pairs += 1;
                                }
                                result
                            } else {
                                if let Some(stats) = timing.as_deref_mut() {
                                    stats.generic_shell_pairs += 1;
                                }
                                multipole_cgto_into(
                                    cgto_j,
                                    cgto_i,
                                    r2,
                                    &vec,
                                    basis.intcut,
                                    &mut multipole_workspace,
                                );
                                accumulate_h0_shell_pair_generic(
                                    &mut overlap,
                                    &mut hamiltonian,
                                    &mut multipole_writer,
                                    span,
                                    raw_overlap_hij,
                                    reverse_shift,
                                    &multipole_workspace.overlap,
                                    &multipole_workspace.dipole,
                                    &multipole_workspace.quadrupole,
                                )
                            }
                        };

                        if let Some(scaled_overlap) = gxtb_scaled_overlap.as_ref() {
                            let row_offset = SMAP[local_jsh];
                            let col_offset = SMAP[local_ish];
                            for row_local in 0..span.nrows {
                                let row = span.row_start + row_local;
                                for col_local in 0..span.ncols {
                                    let col = span.col_start + col_local;
                                    let value = hij
                                        * scaled_overlap
                                            [[row_offset + row_local, col_offset + col_local]];
                                    hamiltonian[[row, col]] += value;
                                    if reverse_shift.is_some() {
                                        hamiltonian[[col, row]] += value;
                                    }
                                }
                            }
                        }

                        if let Some(acc) = sparse_accumulator.as_deref_mut() {
                            if overlap_nonzero {
                                acc.record_overlap_span(span);
                            }
                            if reverse_overlap_nonzero {
                                acc.record_overlap_span(reverse_span);
                            }
                        }
                    }
                }
            }
        }

        if let (Some(stats), Some(started)) = (timing.as_deref_mut(), offsite_started) {
            stats.dense_offsite_time += started.elapsed();
        }

        let vec0 = [0.0, 0.0, 0.0];
        let onsite_started = timing.as_ref().map(|_| Instant::now());
        for iat in 0..nat {
            let type_i = atom_type_indices[iat];
            let is = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];
            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let iao_i = basis.iao_sh[ish];
                let se_i = shell_selfenergy
                    .map(|se| se[ish])
                    .unwrap_or_else(|| self.get_selfenergy(type_i, local_ish));
                let idx_i = shell_cgto_indices[ish];
                let cgto_i = basis
                    .cgtos
                    .get(idx_i)
                    .and_then(|shells| shells.first())
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing onsite CGTO for shell i: atom={iat} shell={local_ish} idx={idx_i}"
                        ))
                    })?;

                for local_jsh in 0..=local_ish {
                    if let Some(stats) = timing.as_deref_mut() {
                        stats.dense_onsite_shell_pairs += 1;
                    }
                    let jsh = is + local_jsh;
                    let iao_j = basis.iao_sh[jsh];
                    let nao_i = basis.nao_sh[ish];
                    let nao_j = basis.nao_sh[jsh];
                    let se_j = shell_selfenergy
                        .map(|se| se[jsh])
                        .unwrap_or_else(|| self.get_selfenergy(type_i, local_jsh));
                    let idx_j = shell_cgto_indices[jsh];
                    let cgto_j = basis
                        .cgtos
                        .get(idx_j)
                        .and_then(|shells| shells.first())
                        .ok_or_else(|| {
                            Error::InvalidInput(format!(
                            "missing onsite CGTO for shell j: atom={iat} shell={local_jsh} idx={idx_j}"
                        ))
                        })?;
                    if shell_pair_screening_cutoff2[shell_pair_key(basis.nsh, jsh, ish)] < 0.0 {
                        continue;
                    }

                    let hij = 0.5 * (se_i + se_j);
                    if hij == 0.0 {
                        continue;
                    }

                    let span = AoShellBlockSpan {
                        row_shell: jsh,
                        col_shell: ish,
                        row_start: iao_j,
                        col_start: iao_i,
                        nrows: nao_j,
                        ncols: nao_i,
                    };
                    let reverse_span = SparseIntegralAccumulator::reverse_span(span);
                    let reverse_shift = (local_ish != local_jsh).then_some(&vec0);
                    let (overlap_nonzero, reverse_overlap_nonzero) = {
                        let mut multipole_writer = if let (Some(dipole), Some(quadrupole)) =
                            (dipole.as_mut(), quadrupole.as_mut())
                        {
                            H0MultipoleWriter::Dense { dipole, quadrupole }
                        } else {
                            let acc = sparse_accumulator.as_deref_mut().ok_or_else(|| {
                                Error::InvalidInput(
                                    "missing H0 multipole integral writer".to_string(),
                                )
                            })?;
                            H0MultipoleWriter::Sparse(SparseMultipoleShellPairWriter::new(
                                acc,
                                span,
                                reverse_span,
                            ))
                        };

                        if let Some(result) = accumulate_h0_shell_pair_direct_spd(
                            &mut overlap,
                            &mut hamiltonian,
                            &mut multipole_writer,
                            span,
                            hij,
                            reverse_shift,
                            cgto_j,
                            cgto_i,
                            0.0,
                            &vec0,
                            basis.intcut,
                        ) {
                            if let Some(stats) = timing.as_deref_mut() {
                                stats.direct_spd_shell_pairs += 1;
                            }
                            result
                        } else {
                            if let Some(stats) = timing.as_deref_mut() {
                                stats.generic_shell_pairs += 1;
                            }
                            multipole_cgto_into(
                                cgto_j,
                                cgto_i,
                                0.0,
                                &vec0,
                                basis.intcut,
                                &mut multipole_workspace,
                            );
                            accumulate_h0_shell_pair_generic(
                                &mut overlap,
                                &mut hamiltonian,
                                &mut multipole_writer,
                                span,
                                hij,
                                reverse_shift,
                                &multipole_workspace.overlap,
                                &multipole_workspace.dipole,
                                &multipole_workspace.quadrupole,
                            )
                        }
                    };

                    if let Some(acc) = sparse_accumulator.as_deref_mut() {
                        if overlap_nonzero {
                            acc.record_overlap_span(span);
                        }
                        if reverse_overlap_nonzero {
                            acc.record_overlap_span(reverse_span);
                        }
                    }
                }
            }
        }

        if let (Some(stats), Some(started)) = (timing.as_deref_mut(), onsite_started) {
            stats.dense_onsite_time += started.elapsed();
        }

        if symmetrize_hamiltonian {
            let sym_started = timing.as_ref().map(|_| Instant::now());
            #[cfg(debug_assertions)]
            {
                let mut asym: Real = 0.0;
                for (x, y) in hamiltonian.iter().zip(hamiltonian.t().iter()) {
                    let diff: Real = (x - y).abs();
                    asym = asym.max(diff);
                }
                debug_assert!(
                    asym < 1.0e-12,
                    "forward dense H0 lost symmetry before finalize: {asym:.3e}"
                );
            }
            if let (Some(stats), Some(started)) = (timing.as_deref_mut(), sym_started) {
                stats.symmetrize_time += started.elapsed();
            }
        }

        Ok(DenseH0Assembly {
            overlap,
            #[cfg(test)]
            dipole,
            #[cfg(test)]
            quadrupole,
            hamiltonian,
        })
    }

    #[cfg(test)]
    fn build_h0_dense_reference(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
    ) -> Result<DenseH0Assembly> {
        self.build_h0_dense_reference_impl(
            structure,
            basis,
            shell_selfenergy,
            None,
            None,
            true,
            None,
            None,
        )
    }

    #[cfg(test)]
    fn build_h0_dense_reference_without_symmetrize(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
    ) -> Result<DenseH0Assembly> {
        self.build_h0_dense_reference_impl(
            structure,
            basis,
            shell_selfenergy,
            None,
            None,
            false,
            None,
            None,
        )
    }

    #[cfg(test)]
    pub(crate) fn build_integrals_and_hamiltonian_fused(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
    ) -> Result<(HamiltonianIntegrals, Array2<Real>)> {
        self.build_integrals_and_hamiltonian_fused_with_metadata_cache(
            structure,
            basis,
            shell_selfenergy,
            None,
        )
    }

    pub(crate) fn build_integrals_and_hamiltonian_fused_with_metadata_cache(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
        metadata_cache: Option<&mut H0PreparedMetadata>,
    ) -> Result<(HamiltonianIntegrals, Array2<Real>)> {
        self.build_integrals_and_hamiltonian_fused_with_metadata_cache_and_cutoff(
            structure,
            basis,
            shell_selfenergy,
            None,
            metadata_cache,
        )
    }

    /// Build the g-xTB H0 overlap bundle and H_EHT without evaluating unused
    /// H0-basis dipole/quadrupole integrals.
    ///
    /// The descriptor-adapted H0 basis only supplies scaled overlaps to
    /// H_EHT. Density-dependent SCF multipoles belong to the separate normal
    /// q-vSZP basis. The former production setup nevertheless ran the full
    /// multipole recurrence for the H0 basis and discarded those tensors.
    /// This exact overlap-only traversal retains the public H0 overlap bundle
    /// while leaving its unused multipole block lists empty.
    pub(crate) fn build_gxtb_overlap_and_hamiltonian_fused(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: &[Real],
    ) -> Result<(HamiltonianIntegrals, Array2<Real>)> {
        self.build_gxtb_overlap_and_hamiltonian_fused_at_cutoff(
            structure,
            basis,
            shell_selfenergy,
            basis.realspace_cutoff(None),
        )
    }

    /// Build the H0 overlap and EHT matrix at a caller-owned periodic boundary.
    pub(crate) fn build_gxtb_overlap_and_hamiltonian_fused_at_cutoff(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: &[Real],
        realspace_cutoff: Real,
    ) -> Result<(HamiltonianIntegrals, Array2<Real>)> {
        let (integrals, hamiltonian) = self
            .build_gxtb_overlap_and_hamiltonian_at_cutoff_impl::<true>(
                structure,
                basis,
                shell_selfenergy,
                realspace_cutoff,
            )?;
        Ok((
            integrals.expect("retained-overlap H0 traversal must return its integral bundle"),
            hamiltonian,
        ))
    }

    /// Build only H_EHT at a caller-owned periodic boundary.
    ///
    /// Calculator runtime keeps the final one-electron matrix and the separate
    /// normal-q-vSZP SCF integral bundle. It has no owner for the H0 overlap, so
    /// this mode omits the dense overlap matrix, raw-block clones, and sparse
    /// overlap-span ledger at their producer.
    pub(crate) fn build_gxtb_hamiltonian_only_at_cutoff(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: &[Real],
        realspace_cutoff: Real,
    ) -> Result<Array2<Real>> {
        let (integrals, hamiltonian) = self
            .build_gxtb_overlap_and_hamiltonian_at_cutoff_impl::<false>(
                structure,
                basis,
                shell_selfenergy,
                realspace_cutoff,
            )?;
        debug_assert!(integrals.is_none());
        Ok(hamiltonian)
    }

    fn build_gxtb_overlap_and_hamiltonian_at_cutoff_impl<const RETAIN_OVERLAP: bool>(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: &[Real],
        realspace_cutoff: Real,
    ) -> Result<(Option<HamiltonianIntegrals>, Array2<Real>)> {
        if !realspace_cutoff.is_finite() || realspace_cutoff <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB H0 cutoff must be positive and finite, got {realspace_cutoff}"
            )));
        }
        if !self.is_gxtb() {
            return Err(Error::InvalidInput(
                "specialized H0 construction is defined only for g-xTB".to_string(),
            ));
        }
        if shell_selfenergy.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB H0 needs {} shell energies, got {}",
                basis.nsh,
                shell_selfenergy.len()
            )));
        }

        let nao = basis.nao();
        let mut overlap = RETAIN_OVERLAP.then(|| Array2::<Real>::zeros((nao, nao)));
        let mut hamiltonian = Array2::<Real>::zeros((nao, nao));
        let mut accumulator =
            RETAIN_OVERLAP.then(|| SparseIntegralAccumulator::new(basis.nsh, nao));
        let periodic_pairs = PeriodicPairList::new(structure, realspace_cutoff)?;
        let mut metadata = H0PreparedMetadata::default();
        metadata.ensure(structure, basis, self)?;
        let atom_type_indices = metadata.atom_type_indices();
        let shell_cgto_indices = metadata.shell_cgto_indices();
        let shell_pair_screening_cutoff2 = metadata.shell_pair_screening_cutoff2();

        for iat in 0..structure.natoms {
            let type_i = atom_type_indices[iat];
            let is = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];
            for &pair in periodic_pairs.pairs_for_atom(iat) {
                if pair.is_central_self() {
                    continue;
                }
                let jat = pair.jat;
                let type_j = atom_type_indices[jat];
                let js = basis.ish_at[jat];
                let nsh_j = basis.nsh_at[jat];
                let vec = pair.displacement(structure);
                let r2 = vec.iter().map(|value| value * value).sum::<Real>();
                if r2 <= Real::EPSILON {
                    continue;
                }
                let distance = r2.sqrt();
                let (sqrt_arg, linear_arg, quadratic_arg) =
                    Self::shell_polynomial_factors(distance, self.rad[type_j] + self.rad[type_i]);
                let (raw, scaled) = gxtb_diatomic_overlap_blocks(
                    basis,
                    iat,
                    jat,
                    type_i,
                    type_j,
                    r2,
                    &vec,
                    self,
                    RETAIN_OVERLAP,
                )?;

                for local_ish in 0..nsh_i {
                    let ish = is + local_ish;
                    let iao_i = basis.iao_sh[ish];
                    let nao_i = basis.nao_sh[ish];
                    let shpoly_i = self.shell_polynomial_value(
                        type_i,
                        local_ish,
                        sqrt_arg,
                        linear_arg,
                        quadratic_arg,
                    );
                    for local_jsh in 0..nsh_j {
                        let jsh = js + local_jsh;
                        if r2 > shell_pair_screening_cutoff2[shell_pair_key(basis.nsh, jsh, ish)] {
                            continue;
                        }
                        let iao_j = basis.iao_sh[jsh];
                        let nao_j = basis.nao_sh[jsh];
                        let shpoly_j = self.shell_polynomial_value(
                            type_j,
                            local_jsh,
                            sqrt_arg,
                            linear_arg,
                            quadratic_arg,
                        );
                        let hij = 0.5
                            * (shell_selfenergy[ish] + shell_selfenergy[jsh])
                            * self.get_hscale(type_j, type_i, local_jsh, local_ish)
                            * shpoly_i
                            * shpoly_j;
                        if hij == 0.0 {
                            continue;
                        }
                        let span = AoShellBlockSpan {
                            row_shell: jsh,
                            col_shell: ish,
                            row_start: iao_j,
                            col_start: iao_i,
                            nrows: nao_j,
                            ncols: nao_i,
                        };
                        let mut nonzero = false;
                        for nu in 0..nao_j {
                            for mu in 0..nao_i {
                                let row = iao_j + nu;
                                let col = iao_i + mu;
                                let block_row = SMAP[local_jsh] + nu;
                                let block_col = SMAP[local_ish] + mu;
                                if RETAIN_OVERLAP {
                                    let raw_value = raw.as_ref().expect(
                                        "retained-overlap H0 traversal requires raw blocks",
                                    )[[block_row, block_col]];
                                    overlap
                                        .as_mut()
                                        .expect("retained-overlap H0 traversal requires output")
                                        [[row, col]] += raw_value;
                                    nonzero |= raw_value != 0.0;
                                }
                                let value = hij * scaled[[block_row, block_col]];
                                hamiltonian[[row, col]] += value;
                                if iat != jat {
                                    if RETAIN_OVERLAP {
                                        let raw_value = raw.as_ref().expect(
                                            "retained-overlap H0 traversal requires raw blocks",
                                        )[[block_row, block_col]];
                                        overlap.as_mut().expect(
                                            "retained-overlap H0 traversal requires output",
                                        )[[col, row]] += raw_value;
                                    }
                                    hamiltonian[[col, row]] += value;
                                }
                            }
                        }
                        if RETAIN_OVERLAP && nonzero {
                            let accumulator = accumulator
                                .as_mut()
                                .expect("retained-overlap H0 traversal requires sparse spans");
                            accumulator.record_overlap_span(span);
                            if iat != jat {
                                accumulator.record_overlap_span(
                                    SparseIntegralAccumulator::reverse_span(span),
                                );
                            }
                        }
                    }
                }
            }
        }

        let zero = [0.0; 3];
        for iat in 0..structure.natoms {
            let is = basis.ish_at[iat];
            for local_ish in 0..basis.nsh_at[iat] {
                let ish = is + local_ish;
                let iao_i = basis.iao_sh[ish];
                let nao_i = basis.nao_sh[ish];
                let cgto_i = basis
                    .cgtos
                    .get(shell_cgto_indices[ish])
                    .and_then(|shells| shells.first())
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing onsite specialized H0 column CGTO shell={ish}"
                        ))
                    })?;
                for local_jsh in 0..=local_ish {
                    let jsh = is + local_jsh;
                    if shell_pair_screening_cutoff2[shell_pair_key(basis.nsh, jsh, ish)] < 0.0 {
                        continue;
                    }
                    let iao_j = basis.iao_sh[jsh];
                    let nao_j = basis.nao_sh[jsh];
                    let cgto_j = basis
                        .cgtos
                        .get(shell_cgto_indices[jsh])
                        .and_then(|shells| shells.first())
                        .ok_or_else(|| {
                            Error::InvalidInput(format!(
                                "missing onsite specialized H0 row CGTO shell={jsh}"
                            ))
                        })?;
                    let block = overlap_cgto(cgto_j, cgto_i, 0.0, &zero, basis.intcut);
                    let hij = 0.5 * (shell_selfenergy[ish] + shell_selfenergy[jsh]);
                    if hij == 0.0 {
                        continue;
                    }
                    let span = AoShellBlockSpan {
                        row_shell: jsh,
                        col_shell: ish,
                        row_start: iao_j,
                        col_start: iao_i,
                        nrows: nao_j,
                        ncols: nao_i,
                    };
                    let mut nonzero = false;
                    for nu in 0..nao_j {
                        for mu in 0..nao_i {
                            let row = iao_j + nu;
                            let col = iao_i + mu;
                            let value = block[[nu, mu]];
                            if RETAIN_OVERLAP {
                                overlap
                                    .as_mut()
                                    .expect("retained-overlap H0 traversal requires output")
                                    [[row, col]] += value;
                                nonzero |= value != 0.0;
                            }
                            hamiltonian[[row, col]] += hij * value;
                            if local_ish != local_jsh {
                                if RETAIN_OVERLAP {
                                    overlap
                                        .as_mut()
                                        .expect("retained-overlap H0 traversal requires output")
                                        [[col, row]] += value;
                                }
                                hamiltonian[[col, row]] += hij * value;
                            }
                        }
                    }
                    if RETAIN_OVERLAP && nonzero {
                        let accumulator = accumulator
                            .as_mut()
                            .expect("retained-overlap H0 traversal requires sparse spans");
                        accumulator.record_overlap_span(span);
                        if local_ish != local_jsh {
                            accumulator
                                .record_overlap_span(SparseIntegralAccumulator::reverse_span(span));
                        }
                    }
                }
            }
        }

        let integrals = if RETAIN_OVERLAP {
            Some(
                accumulator
                    .expect("retained-overlap H0 traversal requires sparse spans")
                    .into_integrals(
                        overlap.expect("retained-overlap H0 traversal requires output"),
                        basis.nsh,
                    ),
            )
        } else {
            None
        };
        Ok((integrals, hamiltonian))
    }

    /// Build the fused H0/integral bundle with a caller-owned periodic boundary.
    ///
    /// Checked-in `tblite/xtb/singlepoint.f90:220-230` computes one cutoff from
    /// the calculator basis, constructs one adjacency list, and passes that list
    /// into `get_hamiltonian`. The released g-xTB basis then supplies its
    /// H0-adapted q-vSZP exponent payload inside the retained image blocks; it
    /// does not widen the caller's image list from those adapted exponents.
    /// `mno2_h0_periodic_cutoff_topology.json` pins this distinction at 8,100
    /// released calls versus the formerly wider 8,704-call Rust traversal.
    pub(crate) fn build_integrals_and_hamiltonian_fused_at_cutoff(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
        realspace_cutoff: Real,
        metadata_cache: Option<&mut H0PreparedMetadata>,
    ) -> Result<(HamiltonianIntegrals, Array2<Real>)> {
        self.build_integrals_and_hamiltonian_fused_with_metadata_cache_and_cutoff(
            structure,
            basis,
            shell_selfenergy,
            Some(realspace_cutoff),
            metadata_cache,
        )
    }

    fn build_integrals_and_hamiltonian_fused_with_metadata_cache_and_cutoff(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
        realspace_cutoff: Option<Real>,
        metadata_cache: Option<&mut H0PreparedMetadata>,
    ) -> Result<(HamiltonianIntegrals, Array2<Real>)> {
        let mut timing = H0ForwardTimingSummary::from_env();
        let total_started = timing.as_ref().map(|_| Instant::now());
        let mut sparse_accumulator = SparseIntegralAccumulator::new(basis.nsh, basis.nao());
        let dense = self.build_h0_dense_reference_impl(
            structure,
            basis,
            shell_selfenergy,
            realspace_cutoff,
            Some(&mut sparse_accumulator),
            true,
            metadata_cache,
            timing.as_mut(),
        )?;
        let DenseH0Assembly {
            overlap,
            hamiltonian,
            ..
        } = dense;
        let sparse_started = timing.as_ref().map(|_| Instant::now());
        let integrals = sparse_accumulator.into_integrals(overlap, basis.nsh);
        if let (Some(stats), Some(started)) = (timing.as_mut(), sparse_started) {
            stats.sparse_materialization_time += started.elapsed();
        }
        if let (Some(stats), Some(started)) = (timing.as_mut(), total_started) {
            stats.total_time += started.elapsed();
            stats.emit();
        }
        Ok((integrals, hamiltonian))
    }

    /// Get self-energy for shell
    pub fn get_selfenergy(&self, element_type: usize, shell: usize) -> Real {
        if element_type < self.ntyp && shell < self.mshell {
            self.selfenergy[[shell, element_type]]
        } else {
            0.0
        }
    }

    /// Apply coordination number shift
    pub fn apply_cn_shift(&self, element_type: usize, shell: usize, cn: Real) -> Real {
        // CN-dependent energy shift
        if element_type < self.ntyp && shell < self.mshell {
            self.kcn[[shell, element_type]] * cn
        } else {
            0.0
        }
    }

    /// Apply EN-weighted coordination number shift
    pub fn apply_cn_en_shift(&self, element_type: usize, shell: usize, cn: Real, en: Real) -> Real {
        // EN-weighted CN-dependent energy shift
        if element_type < self.ntyp && shell < self.mshell {
            self.kcn_en[[shell, element_type]] * cn * en
        } else {
            0.0
        }
    }

    /// Apply charge-dependent shift
    pub fn apply_charge_shift(&self, element_type: usize, shell: usize, q: Real) -> Real {
        // First-order charge shift: kq1 * q
        // Second-order: kq2 * q^2
        if element_type < self.ntyp && shell < self.mshell {
            self.kq1[[shell, element_type]] * q + self.kq2[[shell, element_type]] * q * q
        } else {
            0.0
        }
    }

    /// Get Hamiltonian scaling factor
    pub fn get_hscale(
        &self,
        element_i: usize,
        element_j: usize,
        shell_i: usize,
        shell_j: usize,
    ) -> Real {
        if shell_i < self.mshell
            && shell_j < self.mshell
            && element_i < self.ntyp
            && element_j < self.ntyp
        {
            self.hscale[[shell_i, shell_j, element_i, element_j]]
        } else {
            0.0
        }
    }

    /// Get shell polynomial (distance scaling)
    pub fn get_shpoly(&self, element_type: usize, shell: usize) -> Real {
        if element_type < self.ntyp && shell < self.mshell {
            self.shpoly[[shell, element_type]]
        } else {
            0.0
        }
    }

    /// Get second shell polynomial slot (linear distance scaling)
    pub fn get_shpoly2(&self, element_type: usize, shell: usize) -> Real {
        if element_type < self.ntyp && shell < self.mshell {
            self.shpoly2[[shell, element_type]]
        } else {
            0.0
        }
    }

    /// Get fourth shell polynomial slot (closed g-xTB quadratic-distance scaling)
    pub fn get_shpoly4(&self, element_type: usize, shell: usize) -> Real {
        if element_type < self.ntyp && shell < self.mshell {
            self.shpoly4[[shell, element_type]]
        } else {
            0.0
        }
    }

    /// Get reference occupation
    pub fn get_reference_occ(&self, element_type: usize, shell: usize) -> Real {
        if element_type < self.ntyp && shell < self.mshell {
            self.refocc[[shell, element_type]]
        } else {
            0.0
        }
    }

    /// Get diatomic scaling factors
    pub fn get_diatomic_scale(
        &self,
        element_i: usize,
        element_j: usize,
        bond_type: crate::xtb::spec::BondType,
    ) -> Real {
        if element_i >= self.ntyp || element_j >= self.ntyp {
            return 1.0;
        }
        match bond_type {
            crate::xtb::spec::BondType::Sigma => self.ksig[[element_i, element_j]],
            crate::xtb::spec::BondType::Pi => self.kpi[[element_i, element_j]],
            crate::xtb::spec::BondType::Delta => self.kdel[[element_i, element_j]],
        }
    }

    /// Compute Hamiltonian gradient and stress tensor
    ///
    /// This computes:
    /// - Electronic gradient: dE/dr
    /// - Electronic stress tensor: dE/depsilon
    ///
    /// Reference: tblite/src/tblite/xtb/h0.f90::get_hamiltonian_gradient
    pub fn get_hamiltonian_gradient(
        &self,
        structure: &Structure,
        context: &HamiltonianDerivativeContext,
        basis: &BasisSet,
        spin_inputs: &HamiltonianSpinInputs<'_>,
        pot: &FinalizedScfPotential<'_>,
        shell_selfenergy: &[Real],
        dsedcn: &[Real],
        workspace: &mut HamiltonianGradientWorkspace,
    ) -> Result<HamiltonianGradientResult> {
        let nat = structure.natoms;
        let mut gradient = Array2::zeros((nat, 3));
        let mut sigma = Array2::zeros((3, 3));
        let mut d_edcn = Array1::zeros(nat);
        self.get_hamiltonian_gradient_into(
            structure,
            context,
            basis,
            spin_inputs,
            pot,
            shell_selfenergy,
            dsedcn,
            &mut d_edcn,
            &mut gradient,
            &mut sigma,
            workspace,
        )?;
        Ok(HamiltonianGradientResult {
            gradient,
            sigma,
            d_edcn,
        })
    }

    pub fn get_hamiltonian_gradient_into(
        &self,
        structure: &Structure,
        context: &HamiltonianDerivativeContext,
        basis: &BasisSet,
        spin_inputs: &HamiltonianSpinInputs<'_>,
        pot: &FinalizedScfPotential<'_>,
        shell_selfenergy: &[Real],
        dsedcn: &[Real],
        d_edcn: &mut Array1<Real>,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
        workspace: &mut HamiltonianGradientWorkspace,
    ) -> Result<()> {
        self.get_hamiltonian_gradient_into_with_multipole_basis(
            structure,
            context,
            basis,
            basis,
            None,
            None,
            spin_inputs,
            pot,
            shell_selfenergy,
            dsedcn,
            d_edcn,
            gradient,
            sigma,
            workspace,
        )
    }

    /// Released g-xTB H0 derivative traversal with distinct integral bases.
    ///
    /// Dynamic x86 capture at the H0 worker's `multipole_grad_cgto` boundary
    /// proves that the EHT term receives the H0-adapted q-vSZP basis while the
    /// multipole and raw-overlap derivative terms receive the normal SCF
    /// q-vSZP basis. Both bases must retain the same AO and shell ordering.
    #[allow(clippy::too_many_arguments)]
    pub fn get_gxtb_hamiltonian_gradient_into_dual_basis(
        &self,
        structure: &Structure,
        h0_context: &HamiltonianDerivativeContext,
        h0_basis: &BasisSet,
        scf_basis: &BasisSet,
        spin_inputs: &HamiltonianSpinInputs<'_>,
        pot: &FinalizedScfPotential<'_>,
        shell_selfenergy: &[Real],
        dsedcn: &[Real],
        d_edcn: &mut Array1<Real>,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
        workspace: &mut HamiltonianGradientWorkspace,
    ) -> Result<()> {
        if !self.is_gxtb() {
            return Err(Error::InvalidInput(
                "dual-basis Hamiltonian gradients are defined only for g-xTB".to_string(),
            ));
        }
        if h0_basis.nao != scf_basis.nao
            || h0_basis.nsh != scf_basis.nsh
            || h0_basis.nsh_at != scf_basis.nsh_at
            || h0_basis.iao_sh != scf_basis.iao_sh
            || h0_basis.nao_sh != scf_basis.nao_sh
        {
            return Err(Error::InvalidInput(format!(
                "g-xTB dual derivative bases do not share AO/shell ordering: h0=({},{}) scf=({},{})",
                h0_basis.nao, h0_basis.nsh, scf_basis.nao, scf_basis.nsh
            )));
        }
        self.get_hamiltonian_gradient_into_with_multipole_basis(
            structure,
            h0_context,
            h0_basis,
            scf_basis,
            None,
            None,
            spin_inputs,
            pot,
            shell_selfenergy,
            dsedcn,
            d_edcn,
            gradient,
            sigma,
            workspace,
        )
    }

    /// Released g-xTB H0 derivative and H0-adapted q-vSZP coefficient
    /// response in one atom-pair traversal.
    ///
    /// Both products consume the same H0 basis, geometry, shell energies, and
    /// accepted density.  The standalone adjoint routine remains the focused
    /// oracle; normal runtime uses this fused form to avoid replaying the
    /// complete H0 pair graph after the Cartesian derivative.
    #[allow(clippy::too_many_arguments)]
    pub fn get_gxtb_hamiltonian_gradient_and_qvszp_adjoint_into_dual_basis(
        &self,
        structure: &Structure,
        h0_context: &HamiltonianDerivativeContext,
        h0_basis: &BasisSet,
        scf_basis: &BasisSet,
        spin_inputs: &HamiltonianSpinInputs<'_>,
        pot: &FinalizedScfPotential<'_>,
        shell_selfenergy: &[Real],
        dsedcn: &[Real],
        h0_derivative_cgtos: &[Vec<Cgto>],
        h0_qeff_adjoint: &mut Array1<Real>,
        d_edcn: &mut Array1<Real>,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
        workspace: &mut HamiltonianGradientWorkspace,
    ) -> Result<()> {
        if !self.is_gxtb() {
            return Err(Error::InvalidInput(
                "fused q-vSZP Hamiltonian gradients are defined only for g-xTB".to_string(),
            ));
        }
        if h0_basis.nao != scf_basis.nao
            || h0_basis.nsh != scf_basis.nsh
            || h0_basis.nsh_at != scf_basis.nsh_at
            || h0_basis.iao_sh != scf_basis.iao_sh
            || h0_basis.nao_sh != scf_basis.nao_sh
        {
            return Err(Error::InvalidInput(format!(
                "g-xTB fused q-vSZP derivative bases do not share AO/shell ordering: h0=({},{}) scf=({},{})",
                h0_basis.nao, h0_basis.nsh, scf_basis.nao, scf_basis.nsh
            )));
        }
        self.get_hamiltonian_gradient_into_with_multipole_basis(
            structure,
            h0_context,
            h0_basis,
            scf_basis,
            Some(h0_derivative_cgtos),
            Some(h0_qeff_adjoint),
            spin_inputs,
            pot,
            shell_selfenergy,
            dsedcn,
            d_edcn,
            gradient,
            sigma,
            workspace,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn get_hamiltonian_gradient_into_with_multipole_basis(
        &self,
        structure: &Structure,
        context: &HamiltonianDerivativeContext,
        basis: &BasisSet,
        multipole_basis: &BasisSet,
        h0_derivative_cgtos: Option<&[Vec<Cgto>]>,
        mut h0_qeff_adjoint: Option<&mut Array1<Real>>,
        spin_inputs: &HamiltonianSpinInputs<'_>,
        pot: &FinalizedScfPotential<'_>,
        shell_selfenergy: &[Real],
        dsedcn: &[Real],
        d_edcn: &mut Array1<Real>,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
        workspace: &mut HamiltonianGradientWorkspace,
    ) -> Result<()> {
        let nat = structure.natoms;
        if gradient.dim() != (nat, 3) {
            return Err(Error::InvalidInput(format!(
                "gradient buffer has shape {:?}, expected ({nat}, 3)",
                gradient.dim()
            )));
        }
        if sigma.dim() != (3, 3) {
            return Err(Error::InvalidInput(format!(
                "sigma buffer has shape {:?}, expected (3, 3)",
                sigma.dim()
            )));
        }
        if d_edcn.len() != nat {
            return Err(Error::InvalidInput(format!(
                "d_edcn buffer has length {}, expected {nat}",
                d_edcn.len()
            )));
        }
        if h0_derivative_cgtos.is_some() != h0_qeff_adjoint.is_some() {
            return Err(Error::InvalidInput(
                "g-xTB fused q-vSZP derivative needs both derivative CGTOs and an adjoint output"
                    .to_string(),
            ));
        }
        if let Some(derivative_cgtos) = h0_derivative_cgtos {
            if derivative_cgtos.len() != nat {
                return Err(Error::InvalidInput(format!(
                    "g-xTB fused q-vSZP derivative has {} atom CGTO lists, expected {nat}",
                    derivative_cgtos.len()
                )));
            }
            let adjoint = h0_qeff_adjoint
                .as_deref_mut()
                .expect("validated q-vSZP adjoint output");
            if adjoint.len() != nat {
                return Err(Error::InvalidInput(format!(
                    "g-xTB fused q-vSZP adjoint has length {}, expected {nat}",
                    adjoint.len()
                )));
            }
            adjoint.fill(0.0);
        }
        d_edcn.fill(0.0);
        let mut timing = H0GradientTimingSummary::from_env();
        let total_started = timing.as_ref().map(|_| Instant::now());
        if pot.nspin == 0 {
            return Err(Error::InvalidInput(
                "missing potential channels for Hamiltonian gradient".to_string(),
            ));
        }

        if shell_selfenergy.len() != basis.nsh || dsedcn.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "shell derivative inputs do not match basis shells: selfenergy={} dsedcn={} nsh={}",
                shell_selfenergy.len(),
                dsedcn.len(),
                basis.nsh
            )));
        }

        let magnet_density = spin_inputs.magnet_density;
        let vao_charge = pot.vao.column(0).to_vec();
        let vao_magnet = if pot.nspin > 1 {
            magnet_density.map(|_| pot.vao.column(1).to_vec())
        } else {
            None
        };
        let atom_potentials = build_h0_derivative_atom_potentials(pot, nat);

        let prep_started = timing.as_ref().map(|_| Instant::now());
        workspace.h0_metadata.ensure(structure, basis, self)?;
        ensure_h0_derivative_recurrence_support(basis, workspace.h0_metadata.shell_meta())?;
        let multipole_shell_pair_screening_cutoff2 = if std::ptr::eq(basis, multipole_basis) {
            None
        } else {
            let mut shell_cgto_indices = Vec::new();
            let mut cutoff2 = Vec::new();
            prepare_shell_cgto_indices(multipole_basis, &mut shell_cgto_indices)?;
            prepare_shell_pair_screening_cutoffs(
                multipole_basis,
                &shell_cgto_indices,
                multipole_basis.intcut,
                &mut cutoff2,
            )?;
            Some(cutoff2)
        };
        let multipole_shell_pair_screening_cutoff2 = multipole_shell_pair_screening_cutoff2
            .as_deref()
            .unwrap_or_else(|| workspace.h0_metadata.shell_pair_screening_cutoff2());
        if let (Some(stats), Some(started)) = (timing.as_mut(), prep_started) {
            stats.preparation_time += started.elapsed();
        }

        let atom_work = context.atom_work();
        let total_work = context.total_shell_pair_work();
        let thread_count = thread_count(nat, total_work, 20_000);
        let ranges = balanced_ranges(atom_work, thread_count);
        let collect_timing = timing.is_some();
        let partials = if ranges.len() == 1 {
            let range = ranges
                .into_iter()
                .next()
                .expect("non-empty H0 gradient range");
            vec![h0_gradient_partial_for_range(
                range,
                self,
                structure,
                basis,
                multipole_basis,
                context,
                workspace.h0_metadata.atom_type_indices(),
                workspace.h0_metadata.shell_meta(),
                workspace.h0_metadata.shell_pair_screening_cutoff2(),
                multipole_shell_pair_screening_cutoff2,
                h0_derivative_cgtos,
                *spin_inputs,
                vao_charge.as_slice(),
                vao_magnet.as_deref(),
                &atom_potentials,
                shell_selfenergy,
                dsedcn,
                collect_timing,
            )]
        } else {
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(ranges.len());
                for range in ranges {
                    let vao_magnet = vao_magnet.as_deref();
                    let vao_charge = vao_charge.as_slice();
                    let atom_type_indices = workspace.h0_metadata.atom_type_indices();
                    let shell_meta = workspace.h0_metadata.shell_meta();
                    let shell_pair_screening_cutoff2 =
                        workspace.h0_metadata.shell_pair_screening_cutoff2();
                    let multipole_shell_pair_screening_cutoff2 =
                        multipole_shell_pair_screening_cutoff2;
                    let atom_potentials = &atom_potentials;
                    handles.push(scope.spawn(move || {
                        h0_gradient_partial_for_range(
                            range,
                            self,
                            structure,
                            basis,
                            multipole_basis,
                            context,
                            atom_type_indices,
                            shell_meta,
                            shell_pair_screening_cutoff2,
                            multipole_shell_pair_screening_cutoff2,
                            h0_derivative_cgtos,
                            *spin_inputs,
                            vao_charge,
                            vao_magnet,
                            atom_potentials,
                            shell_selfenergy,
                            dsedcn,
                            collect_timing,
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|handle| handle.join().expect("parallel H0 gradient worker panicked"))
                    .collect::<Vec<_>>()
            })
        };
        for partial in partials {
            let partial = partial?;
            let d_edcn_slice = d_edcn
                .as_slice_mut()
                .expect("Hamiltonian dE/dCN buffer is contiguous");
            partial.add_to(gradient, sigma, d_edcn_slice);
            if let Some(adjoint) = h0_qeff_adjoint.as_deref_mut() {
                for atom in 0..nat {
                    adjoint[atom] += partial.h0_qeff_adjoint[atom];
                }
            }
            if let Some(stats) = timing.as_mut() {
                stats.merge_worker(&partial.timing);
            }
        }

        for iat in 0..nat {
            let is = basis.ish_at[iat];
            for local_ish in 0..basis.nsh_at[iat] {
                let ish = is + local_ish;
                let ii = basis.iao_sh[ish];
                let mut dcni = 0.0;
                for iao in 0..basis.nao_sh[ish] {
                    dcni += dsedcn[ish] * spin_inputs.charge_density.value(ii + iao, ii + iao);
                }
                d_edcn[iat] += dcni;
            }
        }

        if let (Some(stats), Some(started)) = (timing.as_mut(), total_started) {
            stats.total_time = started.elapsed();
            stats.emit();
        }

        Ok(())
    }

    /// Split the finite g-xTB EHT fixed-density derivative into its three
    /// product-rule owners.
    ///
    /// The released H0 Hamiltonian writer evaluates these terms in one worker,
    /// but O11 needs each physical source to be independently testable:
    ///
    /// 1. derivative of the diatomic-frame scaled AO overlap;
    /// 2. derivative of the shell-distance polynomial;
    /// 3. derivative of the CN-dependent shell self energies.
    ///
    /// The first two owners return Cartesian gradient and strain derivatives.
    /// The third returns `dE/dCN`; the driver applies the single shared CN
    /// Jacobian exactly once.  Their sum is the EHT-only subset already present
    /// in `get_hamiltonian_gradient_into`; no runtime selection is introduced.
    pub fn gxtb_fixed_density_eht_derivative_components(
        &self,
        structure: &Structure,
        context: &HamiltonianDerivativeContext,
        basis: &BasisSet,
        charge_density: HamiltonianMatrixInput<'_>,
        shell_selfenergy: &[Real],
        dsedcn: &[Real],
    ) -> Result<GxtbEhtDerivativeComponents> {
        if !self.is_gxtb() {
            return Err(Error::InvalidInput(
                "split EHT derivative components are defined only for g-xTB".to_string(),
            ));
        }
        if charge_density.dim() != (basis.nao, basis.nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB split EHT derivative density has shape {:?}, expected ({}, {})",
                charge_density.dim(),
                basis.nao,
                basis.nao
            )));
        }
        if shell_selfenergy.len() != basis.nsh || dsedcn.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB split EHT derivative shell inputs do not match basis: selfenergy={} dsedcn={} nsh={}",
                shell_selfenergy.len(),
                dsedcn.len(),
                basis.nsh
            )));
        }

        let mut atom_type_indices = Vec::new();
        prepare_atom_type_indices(structure, basis, self, &mut atom_type_indices)?;
        gxtb_eht_derivative_components_for_range(
            0..structure.natoms,
            self,
            structure,
            basis,
            context,
            &atom_type_indices,
            charge_density,
            shell_selfenergy,
            dsedcn,
        )
    }
}

/// Exact density/X-matrix input used by Hamiltonian derivatives.
#[derive(Debug, Clone, Copy)]
pub enum HamiltonianMatrixInput<'a> {
    Materialized(&'a Array2<Real>),
    Sum(&'a Array2<Real>, &'a Array2<Real>),
    Difference(&'a Array2<Real>, &'a Array2<Real>),
    Sum3(&'a Array2<Real>, &'a Array2<Real>, &'a Array2<Real>),
    DifferencePlus(&'a Array2<Real>, &'a Array2<Real>, &'a Array2<Real>),
}

impl<'a> HamiltonianMatrixInput<'a> {
    pub fn materialized(matrix: &'a Array2<Real>) -> Self {
        Self::Materialized(matrix)
    }

    pub fn sum(left: &'a Array2<Real>, right: &'a Array2<Real>) -> Self {
        debug_assert_eq!(left.dim(), right.dim());
        Self::Sum(left, right)
    }

    pub fn difference(left: &'a Array2<Real>, right: &'a Array2<Real>) -> Self {
        debug_assert_eq!(left.dim(), right.dim());
        Self::Difference(left, right)
    }

    pub fn plus(self, matrix: &'a Array2<Real>) -> Self {
        debug_assert_eq!(self.dim(), matrix.dim());
        match self {
            Self::Materialized(left) => Self::Sum(left, matrix),
            Self::Sum(left, right) => Self::Sum3(left, right, matrix),
            Self::Difference(left, right) => Self::DifferencePlus(left, right, matrix),
            Self::Sum3(_, _, _) | Self::DifferencePlus(_, _, _) => {
                panic!("Hamiltonian matrix input supports one appended adjoint")
            }
        }
    }

    #[inline]
    pub fn dim(self) -> (usize, usize) {
        match self {
            Self::Materialized(matrix) => matrix.dim(),
            Self::Sum(left, _)
            | Self::Difference(left, _)
            | Self::Sum3(left, _, _)
            | Self::DifferencePlus(left, _, _) => left.dim(),
        }
    }

    #[inline]
    pub fn value(self, row: usize, col: usize) -> Real {
        match self {
            Self::Materialized(matrix) => matrix[[row, col]],
            Self::Sum(left, right) => left[[row, col]] + right[[row, col]],
            Self::Difference(left, right) => left[[row, col]] - right[[row, col]],
            Self::Sum3(left, right, third) => {
                left[[row, col]] + right[[row, col]] + third[[row, col]]
            }
            Self::DifferencePlus(left, right, third) => {
                left[[row, col]] - right[[row, col]] + third[[row, col]]
            }
        }
    }
}

/// Spin-resolved density/X-matrix views for Hamiltonian derivatives.
#[derive(Debug, Clone, Copy)]
pub struct HamiltonianSpinInputs<'a> {
    pub charge_density: HamiltonianMatrixInput<'a>,
    pub magnet_density: Option<HamiltonianMatrixInput<'a>>,
    pub charge_xmat: HamiltonianMatrixInput<'a>,
}

impl<'a> HamiltonianSpinInputs<'a> {
    pub fn restricted(density: &'a Array2<Real>, xmat: &'a Array2<Real>) -> Self {
        Self {
            charge_density: HamiltonianMatrixInput::materialized(density),
            magnet_density: None,
            charge_xmat: HamiltonianMatrixInput::materialized(xmat),
        }
    }

    pub fn unrestricted(
        charge_density: &'a Array2<Real>,
        magnet_density: &'a Array2<Real>,
        charge_xmat: &'a Array2<Real>,
    ) -> Self {
        Self {
            charge_density: HamiltonianMatrixInput::materialized(charge_density),
            magnet_density: Some(HamiltonianMatrixInput::materialized(magnet_density)),
            charge_xmat: HamiltonianMatrixInput::materialized(charge_xmat),
        }
    }

    pub fn unrestricted_factorized(
        density_alpha: &'a Array2<Real>,
        density_beta: &'a Array2<Real>,
        xmat_alpha: &'a Array2<Real>,
        xmat_beta: &'a Array2<Real>,
    ) -> Self {
        Self {
            charge_density: HamiltonianMatrixInput::sum(density_alpha, density_beta),
            magnet_density: Some(HamiltonianMatrixInput::difference(
                density_alpha,
                density_beta,
            )),
            charge_xmat: HamiltonianMatrixInput::sum(xmat_alpha, xmat_beta),
        }
    }
}

/// Reusable scratch for Hamiltonian-gradient kernel and loop metadata.
#[derive(Debug, Clone, Default)]
pub struct HamiltonianGradientWorkspace {
    h0_metadata: H0PreparedMetadata,
}

#[derive(Debug, Clone, Copy, Default)]
struct H0ShellMeta {
    cgto_index: usize,
    iao_start: usize,
    nao: usize,
    shpoly: Real,
}

#[derive(Debug, Default, Clone)]
struct H0GradientTimingSummary {
    total_time: Duration,
    preparation_time: Duration,
    kernel_time: Duration,
    contraction_time: Duration,
    atom_pairs: usize,
    shell_pair_candidates: usize,
    shell_pairs: usize,
    kernel_calls: usize,
}

#[derive(Debug, Default, Clone)]
struct H0ForwardTimingSummary {
    total_time: Duration,
    translations_time: Duration,
    adjacency_time: Duration,
    dense_offsite_time: Duration,
    dense_onsite_time: Duration,
    dense_onsite_shell_pairs: usize,
    direct_spd_shell_pairs: usize,
    generic_shell_pairs: usize,
    sparse_materialization_time: Duration,
    symmetrize_time: Duration,
}

impl H0ForwardTimingSummary {
    fn from_env() -> Option<Self> {
        diagnostic_env_var_os!("TB_DEBUG_H0_FORWARD_TIMING").map(|_| Self::default())
    }

    fn emit(&self) {
        eprintln!(
            "DBG_H0_FORWARD total_ms={:.3}",
            1_000.0 * self.total_time.as_secs_f64()
        );
        eprintln!(
            "DBG_H0_FORWARD_BUCKET name=translations total_ms={:.3}",
            1_000.0 * self.translations_time.as_secs_f64()
        );
        eprintln!(
            "DBG_H0_FORWARD_BUCKET name=adjacency total_ms={:.3}",
            1_000.0 * self.adjacency_time.as_secs_f64()
        );
        eprintln!(
            "DBG_H0_FORWARD_BUCKET name=dense_offsite total_ms={:.3}",
            1_000.0 * self.dense_offsite_time.as_secs_f64()
        );
        eprintln!(
            "DBG_H0_FORWARD_BUCKET name=dense_onsite total_ms={:.3}",
            1_000.0 * self.dense_onsite_time.as_secs_f64()
        );
        eprintln!(
            "DBG_H0_FORWARD_COUNTER name=dense_onsite_shell_pairs total={}",
            self.dense_onsite_shell_pairs
        );
        eprintln!(
            "DBG_H0_FORWARD_COUNTER name=direct_spd_shell_pairs total={}",
            self.direct_spd_shell_pairs
        );
        eprintln!(
            "DBG_H0_FORWARD_COUNTER name=generic_shell_pairs total={}",
            self.generic_shell_pairs
        );
        eprintln!(
            "DBG_H0_FORWARD_BUCKET name=sparse_materialization total_ms={:.3}",
            1_000.0 * self.sparse_materialization_time.as_secs_f64()
        );
        eprintln!(
            "DBG_H0_FORWARD_BUCKET name=symmetrize total_ms={:.3}",
            1_000.0 * self.symmetrize_time.as_secs_f64()
        );
    }
}

#[derive(Debug, Clone)]
struct H0DerivativeAtomPotentials {
    vdp: Vec<[Real; 3]>,
    vqp: Vec<[Real; 6]>,
}

#[derive(Debug, Clone)]
struct H0GradientPartial {
    gradient: Vec<Real>,
    sigma: [Real; 9],
    d_edcn: Vec<Real>,
    h0_qeff_adjoint: Vec<Real>,
    timing: H0GradientTimingSummary,
}

impl H0GradientPartial {
    fn new(nat: usize, collect_timing: bool) -> Self {
        Self {
            gradient: vec![0.0; 3 * nat],
            sigma: [0.0; 9],
            d_edcn: vec![0.0; nat],
            h0_qeff_adjoint: vec![0.0; nat],
            timing: if collect_timing {
                H0GradientTimingSummary::default()
            } else {
                H0GradientTimingSummary {
                    total_time: Duration::ZERO,
                    preparation_time: Duration::ZERO,
                    kernel_time: Duration::ZERO,
                    contraction_time: Duration::ZERO,
                    atom_pairs: 0,
                    shell_pair_candidates: 0,
                    shell_pairs: 0,
                    kernel_calls: 0,
                }
            },
        }
    }

    fn add_gradient_pair(&mut self, iat: usize, jat: usize, d_g: &[Real; 3]) {
        // `iat == jat` is reachable for a periodic self-pair and must still cancel,
        // so the two atom rows are updated through the same buffer rather than
        // split into disjoint borrows.
        for (dir, &value) in d_g.iter().enumerate() {
            self.gradient[3 * iat + dir] += value;
            self.gradient[3 * jat + dir] -= value;
        }
    }

    fn add_sigma_pair(&mut self, vec: &[Real; 3], d_g: &[Real; 3]) {
        for row in 0..3 {
            for col in 0..3 {
                self.sigma[3 * row + col] += 0.5 * (vec[row] * d_g[col] + d_g[row] * vec[col]);
            }
        }
    }

    fn add_to(&self, gradient: &mut Array2<Real>, sigma: &mut Array2<Real>, d_edcn: &mut [Real]) {
        for (iat, value) in self.d_edcn.iter().enumerate() {
            d_edcn[iat] += value;
        }
        for iat in 0..d_edcn.len() {
            for dir in 0..3 {
                gradient[[iat, dir]] += self.gradient[3 * iat + dir];
            }
        }
        for row in 0..3 {
            for col in 0..3 {
                sigma[[row, col]] += self.sigma[3 * row + col];
            }
        }
    }
}

fn build_h0_derivative_atom_potentials(
    pot: &FinalizedScfPotential<'_>,
    nat: usize,
) -> H0DerivativeAtomPotentials {
    let mut vdp = Vec::with_capacity(nat);
    let mut vqp = Vec::with_capacity(nat);
    for iat in 0..nat {
        vdp.push([
            pot.vdp[[0, iat, 0]],
            pot.vdp[[1, iat, 0]],
            pot.vdp[[2, iat, 0]],
        ]);
        vqp.push([
            pot.vqp[[0, iat, 0]],
            pot.vqp[[1, iat, 0]],
            pot.vqp[[2, iat, 0]],
            pot.vqp[[3, iat, 0]],
            pot.vqp[[4, iat, 0]],
            pot.vqp[[5, iat, 0]],
        ]);
    }
    H0DerivativeAtomPotentials { vdp, vqp }
}

impl H0GradientTimingSummary {
    fn from_env() -> Option<Self> {
        diagnostic_env_var_os!("TB_DEBUG_H0_TIMING").map(|_| Self::default())
    }

    fn emit(&self) {
        eprintln!(
            "DBG_H0_TIMING total_ms={:.3} atom_pairs={} shell_pair_candidates={} shell_pairs={} kernel_calls={}",
            1_000.0 * self.total_time.as_secs_f64(),
            self.atom_pairs,
            self.shell_pair_candidates,
            self.shell_pairs,
            self.kernel_calls
        );
        eprintln!(
            "DBG_H0_BUCKET name=prepare total_ms={:.3}",
            1_000.0 * self.preparation_time.as_secs_f64()
        );
        eprintln!(
            "DBG_H0_BUCKET name=kernel total_ms={:.3}",
            1_000.0 * self.kernel_time.as_secs_f64()
        );
        eprintln!(
            "DBG_H0_BUCKET name=contraction total_ms={:.3}",
            1_000.0 * self.contraction_time.as_secs_f64()
        );
    }

    fn merge_worker(&mut self, worker: &H0GradientTimingSummary) {
        self.kernel_time += worker.kernel_time;
        self.contraction_time += worker.contraction_time;
        self.atom_pairs += worker.atom_pairs;
        self.shell_pair_candidates += worker.shell_pair_candidates;
        self.shell_pairs += worker.shell_pairs;
        self.kernel_calls += worker.kernel_calls;
    }
}

#[allow(clippy::too_many_arguments)]
fn h0_gradient_partial_for_range(
    atom_range: Range<usize>,
    h0: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    multipole_basis: &BasisSet,
    context: &HamiltonianDerivativeContext,
    atom_type_indices: &[usize],
    shell_meta: &[H0ShellMeta],
    shell_pair_screening_cutoff2: &[Real],
    multipole_shell_pair_screening_cutoff2: &[Real],
    h0_derivative_cgtos: Option<&[Vec<Cgto>]>,
    spin_inputs: HamiltonianSpinInputs<'_>,
    vao_charge: &[Real],
    vao_magnet: Option<&[Real]>,
    atom_potentials: &H0DerivativeAtomPotentials,
    shell_selfenergy: &[Real],
    dsedcn: &[Real],
    collect_timing: bool,
) -> Result<H0GradientPartial> {
    let nat = structure.natoms;
    let charge_xmat = spin_inputs.charge_xmat;
    if let (Some(magnet_density), Some(vao_magnet)) = (spin_inputs.magnet_density, vao_magnet) {
        let spin = H0UnrestrictedSpinContraction {
            charge_density: spin_inputs.charge_density,
            magnet_density,
            vao_charge,
            vao_magnet,
        };
        h0_gradient_partial_for_range_with_spin(
            atom_range,
            h0,
            nat,
            structure,
            basis,
            multipole_basis,
            context,
            atom_type_indices,
            shell_meta,
            shell_pair_screening_cutoff2,
            multipole_shell_pair_screening_cutoff2,
            h0_derivative_cgtos,
            &spin,
            charge_xmat,
            atom_potentials,
            shell_selfenergy,
            dsedcn,
            collect_timing,
        )
    } else {
        let spin = H0RestrictedSpinContraction {
            charge_density: spin_inputs.charge_density,
            vao_charge,
        };
        h0_gradient_partial_for_range_with_spin(
            atom_range,
            h0,
            nat,
            structure,
            basis,
            multipole_basis,
            context,
            atom_type_indices,
            shell_meta,
            shell_pair_screening_cutoff2,
            multipole_shell_pair_screening_cutoff2,
            h0_derivative_cgtos,
            &spin,
            charge_xmat,
            atom_potentials,
            shell_selfenergy,
            dsedcn,
            collect_timing,
        )
    }
}

#[derive(Debug, Clone)]
struct H0MultipoleGradDirectWorkspaceCache {
    entries: Vec<MultipoleGradH0DirectWorkspace>,
    generic: MultipoleGradH0Workspace,
}

impl Default for H0MultipoleGradDirectWorkspaceCache {
    fn default() -> Self {
        let count = (MAXL + 1) * (MAXL + 1);
        Self {
            entries: (0..count)
                .map(|_| MultipoleGradH0DirectWorkspace::default())
                .collect(),
            generic: MultipoleGradH0Workspace::default(),
        }
    }
}

impl H0MultipoleGradDirectWorkspaceCache {
    #[inline]
    fn direct_mut(
        &mut self,
        angular_j: usize,
        angular_i: usize,
    ) -> &mut MultipoleGradH0DirectWorkspace {
        debug_assert!(angular_j <= MAXL);
        debug_assert!(angular_i <= MAXL);
        let idx = angular_j * (MAXL + 1) + angular_i;
        &mut self.entries[idx]
    }

    #[inline]
    fn direct_and_generic_mut(
        &mut self,
        angular_j: usize,
        angular_i: usize,
    ) -> (
        &mut MultipoleGradH0DirectWorkspace,
        &mut MultipoleGradH0Workspace,
    ) {
        debug_assert!(angular_j <= MAXL);
        debug_assert!(angular_i <= MAXL);
        let idx = angular_j * (MAXL + 1) + angular_i;
        (&mut self.entries[idx], &mut self.generic)
    }
}

#[inline]
fn can_use_direct_h0_derivative_shell(cgto: &Cgto) -> bool {
    cgto.angular <= 2
}

fn ensure_h0_derivative_recurrence_support(
    basis: &BasisSet,
    shell_meta: &[H0ShellMeta],
) -> Result<()> {
    for (ish, meta) in shell_meta.iter().enumerate().take(basis.nsh) {
        let cgto = basis
            .cgtos
            .get(meta.cgto_index)
            .and_then(|shells| shells.first())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing CGTO while validating H0 derivative shell support: shell={ish}"
                ))
            })?;
        if cgto.angular > MAXL {
            return Err(Error::InvalidInput(format!(
                "H0 derivative recurrence supports angular momentum up to l={MAXL}, got shell={ish} l={}",
                cgto.angular,
            )));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn prepare_h0_direct_weights_with_spin<S: H0SpinContraction>(
    workspace: &mut MultipoleGradH0DirectWorkspace,
    angular_j: usize,
    angular_i: usize,
    spin: &S,
    charge_xmat: HamiltonianMatrixInput<'_>,
    ii: usize,
    jj: usize,
    nao_i: usize,
    nao_j: usize,
    pair_multiplicity: Real,
    hij: Real,
) -> bool {
    workspace.ensure_dims_from_angular(angular_j, angular_i);
    debug_assert_eq!(workspace.nao_i_stride(), nao_i);
    let pair_scale = 0.5 * pair_multiplicity;

    // Both weight buffers are laid out `[jao][iao]` with row stride `nao_i`, so a
    // `chunks_exact_mut(nao_i)` walk visits them contiguously. That means running
    // `jao` outside `iao` rather than the reverse; every destination element is
    // written exactly once from pure reads, and the only cross-element state is a
    // commutative OR, so the values produced are identical.
    let row_stride = nao_i.max(1);

    if angular_j <= 1 && angular_i <= 1 {
        let mut any_cart_weight = false;
        {
            let (cart_density, cart_dstmp_coeff) = workspace.cartesian_weight_buffers_mut();
            for (jao, (density_row, coeff_row)) in cart_density
                .chunks_exact_mut(row_stride)
                .zip(cart_dstmp_coeff.chunks_exact_mut(row_stride))
                .take(nao_j)
                .enumerate()
            {
                let row = jj + jao;
                for (iao, (density, coeff)) in
                    density_row.iter_mut().zip(coeff_row.iter_mut()).enumerate()
                {
                    let col = ii + iao;
                    let (pij, overlap_force) = spin.density_and_overlap_force_at(row, col);
                    let hpij = pij * hij;
                    let dstmp_coeff = pair_scale
                        * (overlap_force + 2.0 * hpij - 2.0 * charge_xmat.value(row, col));
                    *density = pair_scale * pij;
                    *coeff = dstmp_coeff;
                    any_cart_weight |= pij != 0.0 || dstmp_coeff != 0.0;
                }
            }
        }
        workspace.set_cart_weights_nonzero(any_cart_weight);
        return any_cart_weight;
    }

    let mut any_spherical_weight = false;
    {
        let (sph_density, sph_dstmp_coeff) = workspace.spherical_weight_buffers_mut();
        for (jao, (density_row, coeff_row)) in sph_density
            .chunks_exact_mut(row_stride)
            .zip(sph_dstmp_coeff.chunks_exact_mut(row_stride))
            .take(nao_j)
            .enumerate()
        {
            let row = jj + jao;
            for (iao, (density, coeff)) in
                density_row.iter_mut().zip(coeff_row.iter_mut()).enumerate()
            {
                let col = ii + iao;
                let (pij, overlap_force) = spin.density_and_overlap_force_at(row, col);
                let hpij = pij * hij;
                let dstmp_coeff =
                    pair_scale * (overlap_force + 2.0 * hpij - 2.0 * charge_xmat.value(row, col));
                *density = pair_scale * pij;
                *coeff = dstmp_coeff;
                any_spherical_weight |= pij != 0.0 || dstmp_coeff != 0.0;
            }
        }
    }

    if any_spherical_weight {
        workspace.back_transform_spherical_weights(angular_j, angular_i);
        workspace.cart_weights_nonzero()
    } else {
        workspace.mark_cart_weights_zero();
        false
    }
}

#[allow(clippy::too_many_arguments)]

fn gxtb_eht_derivative_components_for_range(
    atom_range: Range<usize>,
    h0: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    context: &HamiltonianDerivativeContext,
    atom_type_indices: &[usize],
    charge_density: HamiltonianMatrixInput<'_>,
    shell_selfenergy: &[Real],
    dsedcn: &[Real],
) -> Result<GxtbEhtDerivativeComponents> {
    let nat = structure.natoms;
    let mut scaled_overlap = H0GradientPartial::new(nat, false);
    let mut shell_distance_polynomial = H0GradientPartial::new(nat, false);
    let mut d_edcn = Array1::<Real>::zeros(nat);

    for iat in atom_range {
        let type_i = atom_type_indices[iat];
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];

        for &pair in context.atom_pairs_for_atom(iat) {
            let (jat, vec) = context.atom_pair_vector(structure, iat, pair);
            let type_j = atom_type_indices[jat];
            let js = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
            let distance = r2.sqrt();
            if distance <= 1.0e-14 {
                continue;
            }
            let pair_factor = pair.multiplicity;

            let rad_sum = (h0.rad[type_j] + h0.rad[type_i]).max(1.0e-12);
            let sqrt_arg = (distance / rad_sum).sqrt();
            let linear_arg = distance / rad_sum;
            let quadratic_arg = distance * distance / rad_sum;
            let d_sqrt_arg_dr = if sqrt_arg.abs() > 1.0e-16 {
                0.5 / (rad_sum * sqrt_arg)
            } else {
                0.0
            };
            let d_linear_arg_dr = 1.0 / rad_sum;
            let d_quadratic_arg_dr = 2.0 * distance / rad_sum;
            let overlap_block = gxtb_diatomic_scaled_overlap_block_with_raw_gradient(
                basis, iat, jat, type_i, type_j, r2, &vec, h0,
            )?;

            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let ii = basis.iao_sh[ish];
                let nao_i = basis.nao_sh[ish];
                let iaosh = SMAP[local_ish];
                for local_jsh in 0..nsh_j {
                    let jsh = js + local_jsh;
                    let jj = basis.iao_sh[jsh];
                    let nao_j = basis.nao_sh[jsh];
                    let jaosh = SMAP[local_jsh];
                    let hscale = h0.hscale[[local_jsh, local_ish, type_j, type_i]];
                    let shpolyi = h0.shell_polynomial_value(
                        type_i,
                        local_ish,
                        sqrt_arg,
                        linear_arg,
                        quadratic_arg,
                    );
                    let shpolyj = h0.shell_polynomial_value(
                        type_j,
                        local_jsh,
                        sqrt_arg,
                        linear_arg,
                        quadratic_arg,
                    );
                    let dshpolyi_dr = h0.shell_polynomial_radial_derivative(
                        type_i,
                        local_ish,
                        d_sqrt_arg_dr,
                        d_linear_arg_dr,
                        d_quadratic_arg_dr,
                    );
                    let dshpolyj_dr = h0.shell_polynomial_radial_derivative(
                        type_j,
                        local_jsh,
                        d_sqrt_arg_dr,
                        d_linear_arg_dr,
                        d_quadratic_arg_dr,
                    );
                    let shpoly = shpolyi * shpolyj;
                    let dshpoly_dr = dshpolyi_dr * shpolyj + shpolyi * dshpolyj_dr;
                    let hs = hscale * shpoly;
                    let hij = 0.5 * (shell_selfenergy[ish] + shell_selfenergy[jsh]) * hs;
                    let dhij_dr =
                        0.5 * (shell_selfenergy[ish] + shell_selfenergy[jsh]) * hscale * dshpoly_dr;
                    let dhdcni = 0.5 * dsedcn[ish] * hs;
                    let dhdcnj = 0.5 * dsedcn[jsh] * hs;
                    let mut overlap_force = [0.0; 3];
                    let mut polynomial_force = [0.0; 3];
                    let mut dcni = 0.0;
                    let mut dcnj = 0.0;

                    for mu in 0..nao_i {
                        for nu in 0..nao_j {
                            let row = jj + nu;
                            let col = ii + mu;
                            let density = charge_density.value(row, col);
                            let block_row = jaosh + nu;
                            let block_col = iaosh + mu;
                            let overlap = overlap_block.scaled_overlap[[block_row, block_col]];
                            dcni += pair_factor * density * overlap * dhdcni;
                            dcnj += pair_factor * density * overlap * dhdcnj;
                            for dir in 0..3 {
                                overlap_force[dir] += pair_factor
                                    * density
                                    * hij
                                    * overlap_block.scaled_doverlap[[dir, block_row, block_col]];
                                polynomial_force[dir] +=
                                    pair_factor * density * overlap * dhij_dr * vec[dir] / distance;
                            }
                        }
                    }
                    d_edcn[iat] += dcni;
                    d_edcn[jat] += dcnj;
                    scaled_overlap.add_gradient_pair(iat, jat, &overlap_force);
                    scaled_overlap.add_sigma_pair(&vec, &overlap_force);
                    shell_distance_polynomial.add_gradient_pair(iat, jat, &polynomial_force);
                    shell_distance_polynomial.add_sigma_pair(&vec, &polynomial_force);
                }
            }
        }
    }

    for iat in 0..nat {
        let is = basis.ish_at[iat];
        for local_ish in 0..basis.nsh_at[iat] {
            let ish = is + local_ish;
            let ii = basis.iao_sh[ish];
            for iao in 0..basis.nao_sh[ish] {
                d_edcn[iat] += dsedcn[ish] * charge_density.value(ii + iao, ii + iao);
            }
        }
    }

    let mut scaled_overlap_result = GxtbCartesianDerivativeComponent::zeros(nat);
    let mut shell_polynomial_result = GxtbCartesianDerivativeComponent::zeros(nat);
    let mut unused_cn = vec![0.0; nat];
    scaled_overlap.add_to(
        &mut scaled_overlap_result.gradient,
        &mut scaled_overlap_result.sigma,
        &mut unused_cn,
    );
    unused_cn.fill(0.0);
    shell_distance_polynomial.add_to(
        &mut shell_polynomial_result.gradient,
        &mut shell_polynomial_result.sigma,
        &mut unused_cn,
    );

    Ok(GxtbEhtDerivativeComponents {
        scaled_overlap: scaled_overlap_result,
        shell_distance_polynomial: shell_polynomial_result,
        cn_shell_energy_d_edcn: d_edcn,
    })
}

#[allow(clippy::too_many_arguments)]
fn gxtb_h0_gradient_partial_for_range_with_spin<S: H0SpinContraction>(
    atom_range: Range<usize>,
    h0: &CoreHamiltonian,
    nat: usize,
    structure: &Structure,
    basis: &BasisSet,
    multipole_basis: &BasisSet,
    context: &HamiltonianDerivativeContext,
    atom_type_indices: &[usize],
    shell_meta: &[H0ShellMeta],
    shell_pair_screening_cutoff2: &[Real],
    multipole_shell_pair_screening_cutoff2: &[Real],
    h0_derivative_cgtos: Option<&[Vec<Cgto>]>,
    spin: &S,
    charge_xmat: HamiltonianMatrixInput<'_>,
    atom_potentials: &H0DerivativeAtomPotentials,
    shell_selfenergy: &[Real],
    dsedcn: &[Real],
    collect_timing: bool,
) -> Result<H0GradientPartial> {
    let mut partial = H0GradientPartial::new(nat, collect_timing);
    let mut multipole_grad_direct_workspaces = H0MultipoleGradDirectWorkspaceCache::default();

    for iat in atom_range {
        let type_i = atom_type_indices[iat];
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];

        for &pair in context.atom_pairs_for_atom(iat) {
            let (jat, vec) = context.atom_pair_vector(structure, iat, pair);
            let type_j = atom_type_indices[jat];
            let js = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
            let distance = r2.sqrt();

            if distance <= 1.0e-14 {
                continue;
            }
            let pair_factor = pair.multiplicity;

            if collect_timing {
                partial.timing.atom_pairs += 1;
                partial.timing.shell_pair_candidates += nsh_i * nsh_j;
            }

            let rad_sum = (h0.rad[type_j] + h0.rad[type_i]).max(1.0e-12);
            let sqrt_arg = (distance / rad_sum).sqrt();
            let linear_arg = distance / rad_sum;
            let quadratic_arg = distance * distance / rad_sum;
            let d_sqrt_arg_dr = if sqrt_arg.abs() > 1.0e-16 {
                0.5 / (rad_sum * sqrt_arg)
            } else {
                0.0
            };
            let d_linear_arg_dr = 1.0 / rad_sum;
            let d_quadratic_arg_dr = 2.0 * distance / rad_sum;

            let overlap_block =
                gxtb_diatomic_scaled_overlap_block_with_raw_gradient_and_basis_derivatives(
                    basis,
                    iat,
                    jat,
                    type_i,
                    type_j,
                    r2,
                    &vec,
                    h0,
                    h0_derivative_cgtos,
                )?;
            let block_overlap = &overlap_block.scaled_overlap;
            let block_doverlap = &overlap_block.scaled_doverlap;

            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let meta_i = shell_meta[ish];
                let ii = basis.iao_sh[ish];
                let nao_i = basis.nao_sh[ish];
                let iaosh = SMAP[local_ish];
                let multipole_cgto_i = &multipole_basis.cgtos[meta_i.cgto_index][0];

                for local_jsh in 0..nsh_j {
                    let jsh = js + local_jsh;
                    let meta_j = shell_meta[jsh];

                    let pair_key = shell_pair_key(basis.nsh, jsh, ish);
                    // The released fused worker evaluates the H0-adapted EHT
                    // block and the normal-q-vSZP overlap/multipole block with
                    // their own primitive screening. Keep the shell pair when
                    // either basis remains active; using only the H0 cutoff
                    // drops the more diffuse normal-basis tail.
                    if r2 > shell_pair_screening_cutoff2[pair_key]
                        && r2 > multipole_shell_pair_screening_cutoff2[pair_key]
                    {
                        continue;
                    }

                    let jj = basis.iao_sh[jsh];
                    let nao_j = basis.nao_sh[jsh];
                    let jaosh = SMAP[local_jsh];
                    let multipole_cgto_j = &multipole_basis.cgtos[meta_j.cgto_index][0];

                    if collect_timing {
                        partial.timing.shell_pairs += 1;
                    }

                    debug_assert!(local_jsh < h0.mshell && local_ish < h0.mshell);
                    let hscale = h0.hscale[[local_jsh, local_ish, type_j, type_i]];
                    let shpolyi = h0.shell_polynomial_value(
                        type_i,
                        local_ish,
                        sqrt_arg,
                        linear_arg,
                        quadratic_arg,
                    );
                    let shpolyj = h0.shell_polynomial_value(
                        type_j,
                        local_jsh,
                        sqrt_arg,
                        linear_arg,
                        quadratic_arg,
                    );
                    let dshpolyi_dr = h0.shell_polynomial_radial_derivative(
                        type_i,
                        local_ish,
                        d_sqrt_arg_dr,
                        d_linear_arg_dr,
                        d_quadratic_arg_dr,
                    );
                    let dshpolyj_dr = h0.shell_polynomial_radial_derivative(
                        type_j,
                        local_jsh,
                        d_sqrt_arg_dr,
                        d_linear_arg_dr,
                        d_quadratic_arg_dr,
                    );

                    let shpoly = shpolyi * shpolyj;
                    let dshpoly_dr = dshpolyi_dr * shpolyj + shpolyi * dshpolyj_dr;
                    let hs = hscale * shpoly;
                    let dhs_dr = hscale * dshpoly_dr;
                    let hij = 0.5 * (shell_selfenergy[ish] + shell_selfenergy[jsh]) * hs;
                    let dhij_dr = 0.5 * (shell_selfenergy[ish] + shell_selfenergy[jsh]) * dhs_dr;
                    let dhdcni = 0.5 * dsedcn[ish] * hs;
                    let dhdcnj = 0.5 * dsedcn[jsh] * hs;

                    let mut d_g = [0.0; 3];
                    let mut dcni = 0.0;
                    let mut dcnj = 0.0;

                    for mu in 0..nao_i {
                        for nu in 0..nao_j {
                            let row = jj + nu;
                            let col = ii + mu;
                            let (density, _) = spin.density_and_overlap_force_at(row, col);
                            if let (Some(derivative_i), Some(derivative_j)) = (
                                overlap_block.h0_basis_derivative_i.as_ref(),
                                overlap_block.h0_basis_derivative_j.as_ref(),
                            ) {
                                let density_weight = if pair.is_same_atom() {
                                    spin.charge_density_at(row, col)
                                } else {
                                    spin.charge_density_at(row, col)
                                        + spin.charge_density_at(col, row)
                                };
                                partial.h0_qeff_adjoint[iat] +=
                                    density_weight * hij * derivative_i[[jaosh + nu, iaosh + mu]];
                                partial.h0_qeff_adjoint[jat] +=
                                    density_weight * hij * derivative_j[[jaosh + nu, iaosh + mu]];
                            }

                            // g-xTB splits the one-electron Lagrangian at this boundary:
                            // only the EHT Hamiltonian term contracts the
                            // diatomic-frame-scaled derivative dS^sc.  The raw
                            // overlap/Pulay term is contracted together with
                            // the normal-basis multipoles below; that kernel
                            // already evaluates the identical overlap-gradient
                            // recurrence, so a second normal-basis atom-block
                            // build here would be duplicate work.
                            let scaled_h0_force = pair_factor * density * hij;
                            let scaled_overlap = block_overlap[[jaosh + nu, iaosh + mu]];

                            dcni += pair_factor * density * scaled_overlap * dhdcni;
                            dcnj += pair_factor * density * scaled_overlap * dhdcnj;

                            for dir in 0..3 {
                                let dscaled = block_doverlap[[dir, jaosh + nu, iaosh + mu]];
                                let dhij = dhij_dr * vec[dir] / distance;
                                d_g[dir] += scaled_h0_force * dscaled
                                    + pair_factor * density * scaled_overlap * dhij;
                            }
                        }
                    }

                    // The released g-xTB H0 worker keeps the diatomic-frame
                    // EHT overlap response above, but it still contracts the
                    // ordinary AO dipole/quadrupole integral derivatives with
                    // the accepted density and final multipole potentials.
                    // The old specialized branch returned before this shared
                    // contraction and silently dropped both response owners.
                    if can_use_direct_h0_derivative_shell(multipole_cgto_j)
                        && can_use_direct_h0_derivative_shell(multipole_cgto_i)
                    {
                        let direct_workspace = multipole_grad_direct_workspaces
                            .direct_mut(multipole_cgto_j.angular, multipole_cgto_i.angular);
                        prepare_h0_direct_weights_with_spin(
                            direct_workspace,
                            multipole_cgto_j.angular,
                            multipole_cgto_i.angular,
                            spin,
                            charge_xmat,
                            ii,
                            jj,
                            nao_i,
                            nao_j,
                            pair_factor,
                            0.0,
                        );
                        let has_direct_weights = direct_workspace.cart_weights_nonzero();
                        if has_direct_weights {
                            let mut unused_dcni = 0.0;
                            let mut unused_dcnj = 0.0;
                            multipole_grad_cgto_h0_weighted_contract_spd_into(
                                multipole_cgto_j,
                                multipole_cgto_i,
                                r2,
                                &vec,
                                multipole_basis.intcut,
                                &atom_potentials.vdp[iat],
                                &atom_potentials.vdp[jat],
                                &atom_potentials.vqp[iat],
                                &atom_potentials.vqp[jat],
                                direct_workspace.cart_dstmp_coeff(),
                                direct_workspace.cart_density(),
                                0.0,
                                0.0,
                                0.0,
                                &[0.0; 3],
                                &mut d_g,
                                &mut unused_dcni,
                                &mut unused_dcnj,
                            );
                        }
                    } else {
                        let (direct_workspace, generic_workspace) =
                            multipole_grad_direct_workspaces.direct_and_generic_mut(
                                multipole_cgto_j.angular,
                                multipole_cgto_i.angular,
                            );
                        prepare_h0_direct_weights_with_spin(
                            direct_workspace,
                            multipole_cgto_j.angular,
                            multipole_cgto_i.angular,
                            spin,
                            charge_xmat,
                            ii,
                            jj,
                            nao_i,
                            nao_j,
                            pair_factor,
                            0.0,
                        );
                        let has_direct_weights = direct_workspace.cart_weights_nonzero();
                        if has_direct_weights {
                            let mut unused_dcni = 0.0;
                            let mut unused_dcnj = 0.0;
                            multipole_grad_cgto_h0_weighted_contract_generic_into(
                                multipole_cgto_j,
                                multipole_cgto_i,
                                r2,
                                &vec,
                                multipole_basis.intcut,
                                &atom_potentials.vdp[iat],
                                &atom_potentials.vdp[jat],
                                &atom_potentials.vqp[iat],
                                &atom_potentials.vqp[jat],
                                direct_workspace.spherical_dstmp_coeff(),
                                direct_workspace.spherical_density(),
                                0.0,
                                0.0,
                                0.0,
                                &[0.0; 3],
                                &mut d_g,
                                &mut unused_dcni,
                                &mut unused_dcnj,
                                generic_workspace,
                            );
                        }
                    }

                    partial.d_edcn[iat] += dcni;
                    partial.d_edcn[jat] += dcnj;
                    partial.add_gradient_pair(iat, jat, &d_g);
                    partial.add_sigma_pair(&vec, &d_g);
                }
            }
        }
    }

    Ok(partial)
}

fn h0_gradient_partial_for_range_with_spin<S: H0SpinContraction>(
    atom_range: Range<usize>,
    h0: &CoreHamiltonian,
    nat: usize,
    structure: &Structure,
    basis: &BasisSet,
    multipole_basis: &BasisSet,
    context: &HamiltonianDerivativeContext,
    atom_type_indices: &[usize],
    shell_meta: &[H0ShellMeta],
    shell_pair_screening_cutoff2: &[Real],
    multipole_shell_pair_screening_cutoff2: &[Real],
    h0_derivative_cgtos: Option<&[Vec<Cgto>]>,
    spin: &S,
    charge_xmat: HamiltonianMatrixInput<'_>,
    atom_potentials: &H0DerivativeAtomPotentials,
    shell_selfenergy: &[Real],
    dsedcn: &[Real],
    collect_timing: bool,
) -> Result<H0GradientPartial> {
    if h0.is_gxtb() {
        return gxtb_h0_gradient_partial_for_range_with_spin(
            atom_range,
            h0,
            nat,
            structure,
            basis,
            multipole_basis,
            context,
            atom_type_indices,
            shell_meta,
            shell_pair_screening_cutoff2,
            multipole_shell_pair_screening_cutoff2,
            h0_derivative_cgtos,
            spin,
            charge_xmat,
            atom_potentials,
            shell_selfenergy,
            dsedcn,
            collect_timing,
        );
    }

    let mut partial = H0GradientPartial::new(nat, collect_timing);
    let mut multipole_grad_direct_workspaces = H0MultipoleGradDirectWorkspaceCache::default();

    for iat in atom_range {
        let type_i = atom_type_indices[iat];
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];

        for &pair in context.atom_pairs_for_atom(iat) {
            let (jat, vec) = context.atom_pair_vector(structure, iat, pair);
            let type_j = atom_type_indices[jat];
            let js = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];

            let rr = ((r2.sqrt()) / (h0.rad[type_j] + h0.rad[type_i]).max(1.0e-12)).sqrt();

            // Slice the per-shell tables to this atom's shell block once, so the
            // shell loops walk slices of matching length instead of recomputing a
            // global shell index for every lookup. `shell_pair_key` is
            // column-major in `ish`, so one column slice serves the whole inner
            // loop. Traversal order is unchanged.
            let shell_meta_i = &shell_meta[is..is + nsh_i];
            let selfenergy_i = &shell_selfenergy[is..is + nsh_i];
            let dsedcn_i = &dsedcn[is..is + nsh_i];
            let shell_meta_j = &shell_meta[js..js + nsh_j];
            let selfenergy_j = &shell_selfenergy[js..js + nsh_j];
            let dsedcn_j = &dsedcn[js..js + nsh_j];

            for (local_ish, ((&meta_i, &selfenergy_ish), &dsedcn_ish)) in shell_meta_i
                .iter()
                .zip(selfenergy_i)
                .zip(dsedcn_i)
                .enumerate()
            {
                let ish = is + local_ish;
                let ii = meta_i.iao_start;
                let nao_i = meta_i.nao;
                let cgto_i = &basis.cgtos[meta_i.cgto_index][0];
                let shpolyi = 1.0 + meta_i.shpoly * rr;
                let screening_column =
                    &shell_pair_screening_cutoff2[shell_pair_key(basis.nsh, 0, ish)..][..basis.nsh];
                let screening_j = &screening_column[js..js + nsh_j];

                for (local_jsh, (((&meta_j, &selfenergy_jsh), &dsedcn_jsh), &screening)) in
                    shell_meta_j
                        .iter()
                        .zip(selfenergy_j)
                        .zip(dsedcn_j)
                        .zip(screening_j)
                        .enumerate()
                {
                    let jj = meta_j.iao_start;
                    let nao_j = meta_j.nao;
                    let cgto_j = &basis.cgtos[meta_j.cgto_index][0];

                    if r2 > screening {
                        continue;
                    }

                    let vdp_i = &atom_potentials.vdp[iat];
                    let vdp_j = &atom_potentials.vdp[jat];
                    let vqp_i = &atom_potentials.vqp[iat];
                    let vqp_j = &atom_potentials.vqp[jat];

                    if collect_timing {
                        partial.timing.shell_pairs += 1;
                    }
                    let shpolyj = 1.0 + meta_j.shpoly * rr;
                    let shpoly = shpolyi * shpolyj;
                    let dshpoly =
                        (shpolyi * meta_j.shpoly + shpolyj * meta_i.shpoly) * 0.5 * rr / r2;
                    let dsv_scale = if shpoly.abs() > 1.0e-16 {
                        dshpoly / shpoly
                    } else {
                        0.0
                    };
                    let dsv = [dsv_scale * vec[0], dsv_scale * vec[1], dsv_scale * vec[2]];

                    debug_assert!(local_jsh < h0.mshell && local_ish < h0.mshell);
                    let hscale = h0.hscale[[local_jsh, local_ish, type_j, type_i]];
                    let hs = hscale * shpoly;
                    let hij = 0.5 * (selfenergy_ish + selfenergy_jsh) * hs;
                    let dhdcni = dsedcn_ish * hs;
                    let dhdcnj = dsedcn_jsh * hs;
                    let mut d_g = [0.0; 3];
                    let mut dcni = 0.0;
                    let mut dcnj = 0.0;

                    let contraction_started = collect_timing.then(Instant::now);
                    let kernel_started;
                    if can_use_direct_h0_derivative_shell(cgto_j)
                        && can_use_direct_h0_derivative_shell(cgto_i)
                    {
                        let direct_workspace = multipole_grad_direct_workspaces
                            .direct_mut(cgto_j.angular, cgto_i.angular);
                        let has_direct_weights = prepare_h0_direct_weights_with_spin(
                            direct_workspace,
                            cgto_j.angular,
                            cgto_i.angular,
                            spin,
                            charge_xmat,
                            ii,
                            jj,
                            nao_i,
                            nao_j,
                            pair.multiplicity,
                            hij,
                        );
                        if let Some(started) = contraction_started {
                            partial.timing.contraction_time += started.elapsed();
                        }
                        kernel_started = collect_timing.then(Instant::now);
                        if has_direct_weights {
                            multipole_grad_cgto_h0_weighted_contract_spd_into(
                                cgto_j,
                                cgto_i,
                                r2,
                                &vec,
                                basis.intcut,
                                vdp_i,
                                vdp_j,
                                vqp_i,
                                vqp_j,
                                direct_workspace.cart_dstmp_coeff(),
                                direct_workspace.cart_density(),
                                hij,
                                dhdcni,
                                dhdcnj,
                                &dsv,
                                &mut d_g,
                                &mut dcni,
                                &mut dcnj,
                            );
                        }
                    } else {
                        let (direct_workspace, generic_workspace) =
                            multipole_grad_direct_workspaces
                                .direct_and_generic_mut(cgto_j.angular, cgto_i.angular);
                        let has_direct_weights = prepare_h0_direct_weights_with_spin(
                            direct_workspace,
                            cgto_j.angular,
                            cgto_i.angular,
                            spin,
                            charge_xmat,
                            ii,
                            jj,
                            nao_i,
                            nao_j,
                            pair.multiplicity,
                            hij,
                        );
                        if let Some(started) = contraction_started {
                            partial.timing.contraction_time += started.elapsed();
                        }
                        kernel_started = collect_timing.then(Instant::now);
                        if has_direct_weights {
                            multipole_grad_cgto_h0_weighted_contract_generic_into(
                                cgto_j,
                                cgto_i,
                                r2,
                                &vec,
                                basis.intcut,
                                vdp_i,
                                vdp_j,
                                vqp_i,
                                vqp_j,
                                direct_workspace.spherical_dstmp_coeff(),
                                direct_workspace.spherical_density(),
                                hij,
                                dhdcni,
                                dhdcnj,
                                &dsv,
                                &mut d_g,
                                &mut dcni,
                                &mut dcnj,
                                generic_workspace,
                            );
                        }
                    }
                    if let Some(started) = kernel_started {
                        partial.timing.kernel_calls += 1;
                        partial.timing.kernel_time += started.elapsed();
                    }

                    partial.d_edcn[iat] += dcni;
                    partial.d_edcn[jat] += dcnj;
                    partial.add_gradient_pair(iat, jat, &d_g);
                    partial.add_sigma_pair(&vec, &d_g);
                }
            }
        }
    }

    Ok(partial)
}

fn prepare_atom_type_indices(
    structure: &Structure,
    basis: &BasisSet,
    h0: &CoreHamiltonian,
    out: &mut Vec<usize>,
) -> Result<()> {
    out.clear();
    out.reserve(structure.natoms);
    if matches!(h0.method, CoreMethod::Gxtb) {
        if basis.atom_types.len() != structure.natoms {
            return Err(Error::InvalidInput(format!(
                "g-xTB H0 basis atom-type map length {} does not match atom count {}",
                basis.atom_types.len(),
                structure.natoms
            )));
        }
        for (iat, &type_idx) in basis.atom_types.iter().enumerate() {
            if type_idx >= h0.ntyp {
                return Err(Error::InvalidInput(format!(
                    "g-xTB H0 basis atom {iat} references type {type_idx}, but Hamiltonian has {} types",
                    h0.ntyp
                )));
            }
            out.push(type_idx);
        }
        return Ok(());
    }

    for iat in 0..structure.natoms {
        let elem = structure.elements[iat];
        let Some(type_idx) = h0.element_map.iter().position(|&e| e == elem) else {
            return Err(Error::InvalidInput(format!(
                "missing element mapping for atom {iat} ({elem:?}) in Hamiltonian gradient"
            )));
        };
        out.push(type_idx);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]

fn gxtb_diatomic_scaled_overlap_block(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    type_i: usize,
    type_j: usize,
    r2: Real,
    rvec: &[Real; 3],
    h0: &CoreHamiltonian,
) -> Result<Array2<Real>> {
    let (_, scaled) =
        gxtb_diatomic_overlap_blocks(basis, iat, jat, type_i, type_j, r2, rvec, h0, false)?;
    Ok(scaled)
}

#[allow(clippy::too_many_arguments)]
fn gxtb_diatomic_overlap_blocks(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    type_i: usize,
    type_j: usize,
    r2: Real,
    rvec: &[Real; 3],
    h0: &CoreHamiltonian,
    retain_raw: bool,
) -> Result<(Option<Array2<Real>>, Array2<Real>)> {
    let ntyp_basis = basis.nsh_id.len().max(1);
    let is = basis.ish_at[iat];
    let js = basis.ish_at[jat];
    let nsh_i = basis.nsh_at[iat];
    let nsh_j = basis.nsh_at[jat];
    if nsh_i >= SMAP.len() || nsh_j >= SMAP.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB diatomic H0 transform supports up to {} contiguous angular shells, got atoms {iat}/{jat} with {nsh_i}/{nsh_j}",
            SMAP.len() - 1
        )));
    }

    let mut block_overlap = Array2::zeros((SMAP[nsh_j], SMAP[nsh_i]));
    for local_ish in 0..nsh_i {
        let ish = is + local_ish;
        let ish_type = basis.sh2type[ish];
        let idx_i = local_ish * ntyp_basis + ish_type;
        let cgto_i = basis
            .cgtos
            .get(idx_i)
            .and_then(|shells| shells.first())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing CGTO for g-xTB H0 column shell: atom={iat} shell={local_ish} type={ish_type}"
                ))
            })?;
        if cgto_i.angular != local_ish {
            return Err(Error::InvalidInput(format!(
                "g-xTB diatomic H0 transform needs shell index to match angular momentum on atom {iat}: shell {local_ish} has l={}",
                cgto_i.angular
            )));
        }
        let iaosh = SMAP[local_ish];
        let nao_i = basis.nao_sh[ish];

        for local_jsh in 0..nsh_j {
            let jsh = js + local_jsh;
            let jsh_type = basis.sh2type[jsh];
            let idx_j = local_jsh * ntyp_basis + jsh_type;
            let cgto_j = basis
                .cgtos
                .get(idx_j)
                .and_then(|shells| shells.first())
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing CGTO for g-xTB H0 row shell: atom={jat} shell={local_jsh} type={jsh_type}"
                    ))
                })?;
            if cgto_j.angular != local_jsh {
                return Err(Error::InvalidInput(format!(
                    "g-xTB diatomic H0 transform needs shell index to match angular momentum on atom {jat}: shell {local_jsh} has l={}",
                    cgto_j.angular
                )));
            }
            let jaosh = SMAP[local_jsh];
            let nao_j = basis.nao_sh[jsh];
            let s = overlap_cgto(cgto_j, cgto_i, r2, rvec, basis.intcut);
            for mu in 0..nao_i {
                for nu in 0..nao_j {
                    block_overlap[[jaosh + nu, iaosh + mu]] = s[[nu, mu]];
                }
            }
        }
    }

    let raw_overlap = retain_raw.then(|| block_overlap.clone());
    let transform_vec = *rvec;
    diat_trafo_released_gxtb(
        &mut block_overlap,
        &transform_vec,
        h0.get_diatomic_scale(type_j, type_i, BondType::Sigma),
        h0.get_diatomic_scale(type_j, type_i, BondType::Pi),
        h0.get_diatomic_scale(type_j, type_i, BondType::Delta),
        nsh_j,
        nsh_i,
    );
    Ok((raw_overlap, block_overlap))
}

fn gxtb_diatomic_scaled_overlap_basis_derivative_block(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    type_i: usize,
    type_j: usize,
    r2: Real,
    rvec: &[Real; 3],
    h0: &CoreHamiltonian,
    target_atom: usize,
    derivative_cgtos: &[Vec<Cgto>],
) -> Result<Array2<Real>> {
    let ntyp_basis = basis.nsh_id.len().max(1);
    let is = basis.ish_at[iat];
    let js = basis.ish_at[jat];
    let nsh_i = basis.nsh_at[iat];
    let nsh_j = basis.nsh_at[jat];
    if nsh_i >= SMAP.len() || nsh_j >= SMAP.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB q-vSZP diatomic basis derivative supports up to {} contiguous angular shells, got atoms {iat}/{jat} with {nsh_i}/{nsh_j}",
            SMAP.len() - 1
        )));
    }

    let mut block_derivative = Array2::zeros((SMAP[nsh_j], SMAP[nsh_i]));
    for local_ish in 0..nsh_i {
        let ish = is + local_ish;
        let ish_type = basis.sh2type[ish];
        let idx_i = local_ish * ntyp_basis + ish_type;
        let cgto_i = basis
            .cgtos
            .get(idx_i)
            .and_then(|shells| shells.first())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing CGTO for g-xTB H0 q-vSZP derivative column shell: atom={iat} shell={local_ish} type={ish_type}"
                ))
            })?;
        let dcgto_i = if iat == target_atom {
            Some(
                derivative_cgtos
                    .get(iat)
                    .and_then(|shells| shells.get(local_ish))
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                    "missing g-xTB q-vSZP derivative CGTO for column atom={iat} shell={local_ish}"
                ))
                    })?,
            )
        } else {
            None
        };
        let iaosh = SMAP[local_ish];
        let nao_i = basis.nao_sh[ish];

        for local_jsh in 0..nsh_j {
            let jsh = js + local_jsh;
            let jsh_type = basis.sh2type[jsh];
            let idx_j = local_jsh * ntyp_basis + jsh_type;
            let cgto_j = basis
                .cgtos
                .get(idx_j)
                .and_then(|shells| shells.first())
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing CGTO for g-xTB H0 q-vSZP derivative row shell: atom={jat} shell={local_jsh} type={jsh_type}"
                    ))
                })?;
            let dcgto_j = if jat == target_atom {
                Some(
                    derivative_cgtos
                        .get(jat)
                        .and_then(|shells| shells.get(local_jsh))
                        .ok_or_else(|| {
                            Error::InvalidInput(format!(
                        "missing g-xTB q-vSZP derivative CGTO for row atom={jat} shell={local_jsh}"
                    ))
                        })?,
                )
            } else {
                None
            };
            let jaosh = SMAP[local_jsh];
            let nao_j = basis.nao_sh[jsh];

            if let Some(dcgto_i) = dcgto_i {
                let ds = overlap_cgto(cgto_j, dcgto_i, r2, rvec, basis.intcut);
                for mu in 0..nao_i {
                    for nu in 0..nao_j {
                        block_derivative[[jaosh + nu, iaosh + mu]] += ds[[nu, mu]];
                    }
                }
            }
            if let Some(dcgto_j) = dcgto_j {
                let ds = overlap_cgto(dcgto_j, cgto_i, r2, rvec, basis.intcut);
                for mu in 0..nao_i {
                    for nu in 0..nao_j {
                        block_derivative[[jaosh + nu, iaosh + mu]] += ds[[nu, mu]];
                    }
                }
            }
        }
    }

    let transform_vec = *rvec;
    diat_trafo_released_gxtb(
        &mut block_derivative,
        &transform_vec,
        h0.get_diatomic_scale(type_j, type_i, BondType::Sigma),
        h0.get_diatomic_scale(type_j, type_i, BondType::Pi),
        h0.get_diatomic_scale(type_j, type_i, BondType::Delta),
        nsh_j,
        nsh_i,
    );
    Ok(block_derivative)
}

fn gxtb_diatomic_scaled_overlap_both_basis_derivative_blocks(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    type_i: usize,
    type_j: usize,
    r2: Real,
    rvec: &[Real; 3],
    h0: &CoreHamiltonian,
    derivative_cgtos: &[Vec<Cgto>],
) -> Result<(Array2<Real>, Array2<Real>)> {
    let ntyp_basis = basis.nsh_id.len().max(1);
    let is = basis.ish_at[iat];
    let js = basis.ish_at[jat];
    let nsh_i = basis.nsh_at[iat];
    let nsh_j = basis.nsh_at[jat];
    if nsh_i >= SMAP.len() || nsh_j >= SMAP.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB paired q-vSZP derivative supports up to {} contiguous angular shells, got atoms {iat}/{jat} with {nsh_i}/{nsh_j}",
            SMAP.len() - 1
        )));
    }
    let mut derivative_i_block = Array2::zeros((SMAP[nsh_j], SMAP[nsh_i]));
    let mut derivative_j_block = Array2::zeros((SMAP[nsh_j], SMAP[nsh_i]));

    for local_ish in 0..nsh_i {
        let ish = is + local_ish;
        let idx_i = local_ish * ntyp_basis + basis.sh2type[ish];
        let cgto_i = basis
            .cgtos
            .get(idx_i)
            .and_then(|shells| shells.first())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing paired q-vSZP derivative column CGTO atom={iat} shell={local_ish}"
                ))
            })?;
        let derivative_i = derivative_cgtos
            .get(iat)
            .and_then(|shells| shells.get(local_ish))
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing paired q-vSZP column derivative CGTO atom={iat} shell={local_ish}"
                ))
            })?;
        let iaosh = SMAP[local_ish];
        let nao_i = basis.nao_sh[ish];

        for local_jsh in 0..nsh_j {
            let jsh = js + local_jsh;
            let idx_j = local_jsh * ntyp_basis + basis.sh2type[jsh];
            let cgto_j = basis
                .cgtos
                .get(idx_j)
                .and_then(|shells| shells.first())
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing paired q-vSZP derivative row CGTO atom={jat} shell={local_jsh}"
                    ))
                })?;
            let derivative_j = derivative_cgtos
                .get(jat)
                .and_then(|shells| shells.get(local_jsh))
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing paired q-vSZP row derivative CGTO atom={jat} shell={local_jsh}"
                    ))
                })?;
            let jaosh = SMAP[local_jsh];
            let nao_j = basis.nao_sh[jsh];
            let (left, right) = overlap_left_and_right_coefficient_derivatives_cgto(
                cgto_j,
                cgto_i,
                derivative_j,
                derivative_i,
                r2,
                rvec,
                basis.intcut,
            )?;
            for mu in 0..nao_i {
                for nu in 0..nao_j {
                    derivative_j_block[[jaosh + nu, iaosh + mu]] = left[[nu, mu]];
                    derivative_i_block[[jaosh + nu, iaosh + mu]] = right[[nu, mu]];
                }
            }
        }
    }

    let transform_vec = *rvec;
    for block in [&mut derivative_i_block, &mut derivative_j_block] {
        diat_trafo_released_gxtb(
            block,
            &transform_vec,
            h0.get_diatomic_scale(type_j, type_i, BondType::Sigma),
            h0.get_diatomic_scale(type_j, type_i, BondType::Pi),
            h0.get_diatomic_scale(type_j, type_i, BondType::Delta),
            nsh_j,
            nsh_i,
        );
    }
    Ok((derivative_i_block, derivative_j_block))
}

pub(crate) fn gxtb_h0_qvszp_basis_derivative_hamiltonian(
    h0: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    shell_selfenergy: &[Real],
    target_atom: usize,
    derivative_cgtos: &[Vec<Cgto>],
) -> Result<Array2<Real>> {
    gxtb_h0_qvszp_basis_derivative_hamiltonian_with_same_atom(
        h0,
        structure,
        basis,
        shell_selfenergy,
        target_atom,
        derivative_cgtos,
        true,
    )
}

#[cfg(test)]
pub(crate) fn gxtb_h0_qvszp_released_offsite_basis_derivative_hamiltonian(
    h0: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    shell_selfenergy: &[Real],
    target_atom: usize,
    derivative_cgtos: &[Vec<Cgto>],
) -> Result<Array2<Real>> {
    gxtb_h0_qvszp_basis_derivative_hamiltonian_with_same_atom(
        h0,
        structure,
        basis,
        shell_selfenergy,
        target_atom,
        derivative_cgtos,
        false,
    )
}

/// Contract every SI Eqs. 63/64/68 q-vSZP H0 basis derivative with one AO
/// density in a single image-complete pair traversal.
///
/// This execution form avoids rebuilding the periodic pair list, H0 metadata,
/// and a full AO derivative matrix separately for every target atom.
pub(crate) fn gxtb_h0_qvszp_basis_derivative_adjoint(
    h0: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    shell_selfenergy: &[Real],
    derivative_cgtos: &[Vec<Cgto>],
    density: ArrayView2<'_, Real>,
) -> Result<Array1<Real>> {
    // SI Eqs. 63/64/68 differentiate the same image-summed H0 trace energy;
    // translated same-atom blocks are therefore retained in this production
    // adjoint.
    gxtb_h0_qvszp_basis_derivative_adjoint_with_same_atom(
        h0,
        structure,
        basis,
        shell_selfenergy,
        derivative_cgtos,
        density,
        true,
    )
}

#[cfg(test)]
pub(crate) fn gxtb_h0_qvszp_released_offsite_basis_derivative_adjoint(
    h0: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    shell_selfenergy: &[Real],
    derivative_cgtos: &[Vec<Cgto>],
    density: ArrayView2<'_, Real>,
) -> Result<Array1<Real>> {
    gxtb_h0_qvszp_basis_derivative_adjoint_with_same_atom(
        h0,
        structure,
        basis,
        shell_selfenergy,
        derivative_cgtos,
        density,
        false,
    )
}

fn gxtb_h0_qvszp_basis_derivative_adjoint_with_same_atom(
    h0: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    shell_selfenergy: &[Real],
    derivative_cgtos: &[Vec<Cgto>],
    density: ArrayView2<'_, Real>,
    include_same_atom: bool,
) -> Result<Array1<Real>> {
    if derivative_cgtos.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB contracted H0 q-vSZP derivative CGTO atom count {} is inconsistent with {} atoms",
            derivative_cgtos.len(),
            structure.natoms
        )));
    }
    if shell_selfenergy.len() != basis.nsh || density.dim() != (basis.nao(), basis.nao()) {
        return Err(Error::InvalidInput(format!(
            "g-xTB contracted H0 q-vSZP derivative needs {} shell energies and density ({},{}), got {} and {:?}",
            basis.nsh,
            basis.nao(),
            basis.nao(),
            shell_selfenergy.len(),
            density.dim()
        )));
    }

    let cutoff = basis.realspace_cutoff(None);
    let periodic_pairs = PeriodicPairList::new(structure, cutoff)?;
    let mut metadata = H0PreparedMetadata::default();
    metadata.ensure(structure, basis, h0)?;
    let atom_type_indices = metadata.atom_type_indices();
    let shell_pair_screening_cutoff2 = metadata.shell_pair_screening_cutoff2();
    let mut adjoint = Array1::<Real>::zeros(structure.natoms);

    for iat in 0..structure.natoms {
        let type_i = atom_type_indices[iat];
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];
        for &pair in periodic_pairs.pairs_for_atom(iat) {
            if pair.is_central_self() {
                continue;
            }
            let jat = pair.jat;
            if !include_same_atom && iat == jat {
                continue;
            }
            let type_j = atom_type_indices[jat];
            let js = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let rvec = pair.displacement(structure);
            let r2 = rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2];
            if r2 <= Real::EPSILON {
                continue;
            }
            let distance = r2.sqrt();
            let (sqrt_arg, linear_arg, quadratic_arg) = CoreHamiltonian::shell_polynomial_factors(
                distance,
                h0.rad[type_j] + h0.rad[type_i],
            );
            let (derivative_i, derivative_j) =
                gxtb_diatomic_scaled_overlap_both_basis_derivative_blocks(
                    basis,
                    iat,
                    jat,
                    type_i,
                    type_j,
                    r2,
                    &rvec,
                    h0,
                    derivative_cgtos,
                )?;

            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let iao_i = basis.iao_sh[ish];
                let nao_i = basis.nao_sh[ish];
                let se_i = shell_selfenergy[ish];
                let shpoly_i = h0.shell_polynomial_value(
                    type_i,
                    local_ish,
                    sqrt_arg,
                    linear_arg,
                    quadratic_arg,
                );
                for local_jsh in 0..nsh_j {
                    let jsh = js + local_jsh;
                    if r2 > shell_pair_screening_cutoff2[shell_pair_key(basis.nsh, jsh, ish)] {
                        continue;
                    }
                    let iao_j = basis.iao_sh[jsh];
                    let nao_j = basis.nao_sh[jsh];
                    let se_j = shell_selfenergy[jsh];
                    let hscale = h0.get_hscale(type_j, type_i, local_jsh, local_ish);
                    let shpoly_j = h0.shell_polynomial_value(
                        type_j,
                        local_jsh,
                        sqrt_arg,
                        linear_arg,
                        quadratic_arg,
                    );
                    let hij = 0.5 * (se_i + se_j) * hscale * shpoly_i * shpoly_j;
                    if hij == 0.0 {
                        continue;
                    }
                    let row_offset = SMAP[local_jsh];
                    let col_offset = SMAP[local_ish];
                    for mu in 0..nao_i {
                        for nu in 0..nao_j {
                            let row = iao_j + nu;
                            let col = iao_i + mu;
                            let density_weight = if pair.is_same_atom() {
                                density[[row, col]]
                            } else {
                                density[[row, col]] + density[[col, row]]
                            };
                            adjoint[iat] += density_weight
                                * hij
                                * derivative_i[[row_offset + nu, col_offset + mu]];
                            adjoint[jat] += density_weight
                                * hij
                                * derivative_j[[row_offset + nu, col_offset + mu]];
                        }
                    }
                }
            }
        }
    }

    Ok(adjoint)
}

fn gxtb_h0_qvszp_basis_derivative_hamiltonian_with_same_atom(
    h0: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    shell_selfenergy: &[Real],
    target_atom: usize,
    derivative_cgtos: &[Vec<Cgto>],
    include_same_atom: bool,
) -> Result<Array2<Real>> {
    if target_atom >= structure.natoms || derivative_cgtos.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB H0 q-vSZP basis derivative target {target_atom} or derivative CGTO atom count {} is inconsistent with {} atoms",
            derivative_cgtos.len(),
            structure.natoms
        )));
    }
    if shell_selfenergy.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB H0 q-vSZP derivative needs {} shell self-energies, got {}",
            basis.nsh,
            shell_selfenergy.len()
        )));
    }

    let cutoff = basis.realspace_cutoff(None);
    let periodic_pairs = PeriodicPairList::new(structure, cutoff)?;
    let mut metadata = H0PreparedMetadata::default();
    metadata.ensure(structure, basis, h0)?;
    let atom_type_indices = metadata.atom_type_indices();
    let shell_pair_screening_cutoff2 = metadata.shell_pair_screening_cutoff2();
    let ntyp_basis = basis.nsh_id.len().max(1);
    let mut hamiltonian = Array2::zeros((basis.nao(), basis.nao()));

    for iat in 0..structure.natoms {
        let type_i = atom_type_indices[iat];
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];
        for &pair in periodic_pairs.pairs_for_atom(iat) {
            if pair.is_central_self() {
                continue;
            }
            let jat = pair.jat;
            if iat != target_atom && jat != target_atom {
                continue;
            }
            if !include_same_atom && iat == jat {
                continue;
            }
            let type_j = atom_type_indices[jat];
            let js = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];

            let rvec = pair.displacement(structure);
            let r2 = rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2];
            if r2 <= Real::EPSILON {
                continue;
            }
            let distance = r2.sqrt();
            let (sqrt_arg, linear_arg, quadratic_arg) = CoreHamiltonian::shell_polynomial_factors(
                distance,
                h0.rad[type_j] + h0.rad[type_i],
            );
            let scaled_derivative = gxtb_diatomic_scaled_overlap_basis_derivative_block(
                basis,
                iat,
                jat,
                type_i,
                type_j,
                r2,
                &rvec,
                h0,
                target_atom,
                derivative_cgtos,
            )?;

            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let iao_i = basis.iao_sh[ish];
                let nao_i = basis.nao_sh[ish];
                let se_i = shell_selfenergy[ish];
                let shpoly_i = h0.shell_polynomial_value(
                    type_i,
                    local_ish,
                    sqrt_arg,
                    linear_arg,
                    quadratic_arg,
                );

                for local_jsh in 0..nsh_j {
                    let jsh = js + local_jsh;
                    if r2 > shell_pair_screening_cutoff2[shell_pair_key(basis.nsh, jsh, ish)] {
                        continue;
                    }
                    let iao_j = basis.iao_sh[jsh];
                    let nao_j = basis.nao_sh[jsh];
                    let se_j = shell_selfenergy[jsh];
                    let hscale = h0.get_hscale(type_j, type_i, local_jsh, local_ish);
                    let shpoly_j = h0.shell_polynomial_value(
                        type_j,
                        local_jsh,
                        sqrt_arg,
                        linear_arg,
                        quadratic_arg,
                    );
                    let hij = 0.5 * (se_i + se_j) * hscale * shpoly_i * shpoly_j;
                    if hij == 0.0 {
                        continue;
                    }

                    let row_offset = SMAP[local_jsh];
                    let col_offset = SMAP[local_ish];
                    for mu in 0..nao_i {
                        for nu in 0..nao_j {
                            let row = iao_j + nu;
                            let col = iao_i + mu;
                            let value = hij * scaled_derivative[[row_offset + nu, col_offset + mu]];
                            hamiltonian[[row, col]] += value;
                            if !pair.is_same_atom() {
                                hamiltonian[[col, row]] += value;
                            }
                        }
                    }
                }
            }
        }
    }

    if include_same_atom {
        let iat = target_atom;
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];
        let vec0 = [0.0, 0.0, 0.0];
        for local_ish in 0..nsh_i {
            let ish = is + local_ish;
            let iao_i = basis.iao_sh[ish];
            let nao_i = basis.nao_sh[ish];
            let se_i = shell_selfenergy[ish];
            let ish_type = basis.sh2type[ish];
            let idx_i = local_ish * ntyp_basis + ish_type;
            let cgto_i = basis
            .cgtos
            .get(idx_i)
            .and_then(|shells| shells.first())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing onsite CGTO for g-xTB H0 q-vSZP derivative column atom={iat} shell={local_ish}"
                ))
            })?;
            let dcgto_i = derivative_cgtos[iat].get(local_ish).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing onsite H0 q-vSZP derivative CGTO atom={iat} shell={local_ish}"
                ))
            })?;

            for local_jsh in 0..=local_ish {
                let jsh = is + local_jsh;
                let iao_j = basis.iao_sh[jsh];
                let nao_j = basis.nao_sh[jsh];
                let se_j = shell_selfenergy[jsh];
                let jsh_type = basis.sh2type[jsh];
                let idx_j = local_jsh * ntyp_basis + jsh_type;
                let cgto_j = basis
                .cgtos
                .get(idx_j)
                .and_then(|shells| shells.first())
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing onsite CGTO for g-xTB H0 q-vSZP derivative row atom={iat} shell={local_jsh}"
                    ))
                })?;
                let dcgto_j = derivative_cgtos[iat].get(local_jsh).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing onsite H0 q-vSZP derivative CGTO atom={iat} shell={local_jsh}"
                    ))
                })?;
                let hij = 0.5 * (se_i + se_j);
                if hij == 0.0 {
                    continue;
                }
                let ds_i = overlap_cgto(cgto_j, dcgto_i, 0.0, &vec0, basis.intcut);
                let ds_j = overlap_cgto(dcgto_j, cgto_i, 0.0, &vec0, basis.intcut);
                for mu in 0..nao_i {
                    for nu in 0..nao_j {
                        let row = iao_j + nu;
                        let col = iao_i + mu;
                        let value = hij * (ds_i[[nu, mu]] + ds_j[[nu, mu]]);
                        hamiltonian[[row, col]] += value;
                        if local_ish != local_jsh {
                            hamiltonian[[col, row]] += value;
                        }
                    }
                }
            }
        }
    }

    Ok(hamiltonian)
}

#[derive(Debug, Clone)]
struct GxtbDiatomicOverlapGradientBlock {
    scaled_overlap: Array2<Real>,
    scaled_doverlap: Array3<Real>,
    h0_basis_derivative_i: Option<Array2<Real>>,
    h0_basis_derivative_j: Option<Array2<Real>>,
}

#[cfg(test)]
fn gxtb_diatomic_scaled_overlap_block_with_gradient(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    type_i: usize,
    type_j: usize,
    r2: Real,
    rvec: &[Real; 3],
    h0: &CoreHamiltonian,
) -> Result<(Array2<Real>, Array3<Real>)> {
    let block = gxtb_diatomic_scaled_overlap_block_with_raw_gradient(
        basis, iat, jat, type_i, type_j, r2, rvec, h0,
    )?;
    Ok((block.scaled_overlap, block.scaled_doverlap))
}

fn gxtb_diatomic_scaled_overlap_block_with_raw_gradient(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    type_i: usize,
    type_j: usize,
    r2: Real,
    rvec: &[Real; 3],
    h0: &CoreHamiltonian,
) -> Result<GxtbDiatomicOverlapGradientBlock> {
    gxtb_diatomic_scaled_overlap_block_with_raw_gradient_and_basis_derivatives(
        basis, iat, jat, type_i, type_j, r2, rvec, h0, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn gxtb_diatomic_scaled_overlap_block_with_raw_gradient_and_basis_derivatives(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    type_i: usize,
    type_j: usize,
    r2: Real,
    rvec: &[Real; 3],
    h0: &CoreHamiltonian,
    derivative_cgtos: Option<&[Vec<Cgto>]>,
) -> Result<GxtbDiatomicOverlapGradientBlock> {
    let ntyp_basis = basis.nsh_id.len().max(1);
    let is = basis.ish_at[iat];
    let js = basis.ish_at[jat];
    let nsh_i = basis.nsh_at[iat];
    let nsh_j = basis.nsh_at[jat];
    if nsh_i >= SMAP.len() || nsh_j >= SMAP.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB diatomic H0 gradient transform supports up to {} contiguous angular shells, got atoms {iat}/{jat} with {nsh_i}/{nsh_j}",
            SMAP.len() - 1
        )));
    }

    let mut block_overlap = Array2::zeros((SMAP[nsh_j], SMAP[nsh_i]));
    let mut block_doverlap = Array3::zeros((3, SMAP[nsh_j], SMAP[nsh_i]));
    let mut derivative_i_block =
        derivative_cgtos.map(|_| Array2::zeros((SMAP[nsh_j], SMAP[nsh_i])));
    let mut derivative_j_block =
        derivative_cgtos.map(|_| Array2::zeros((SMAP[nsh_j], SMAP[nsh_i])));

    for local_ish in 0..nsh_i {
        let ish = is + local_ish;
        let ish_type = basis.sh2type[ish];
        let idx_i = local_ish * ntyp_basis + ish_type;
        let cgto_i = basis
            .cgtos
            .get(idx_i)
            .and_then(|shells| shells.first())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing CGTO for g-xTB H0 gradient column shell: atom={iat} shell={local_ish} type={ish_type}"
                ))
            })?;
        if cgto_i.angular != local_ish {
            return Err(Error::InvalidInput(format!(
                "g-xTB diatomic H0 gradient transform needs shell index to match angular momentum on atom {iat}: shell {local_ish} has l={}",
                cgto_i.angular
            )));
        }
        let iaosh = SMAP[local_ish];
        let nao_i = basis.nao_sh[ish];

        for local_jsh in 0..nsh_j {
            let jsh = js + local_jsh;
            let jsh_type = basis.sh2type[jsh];
            let idx_j = local_jsh * ntyp_basis + jsh_type;
            let cgto_j = basis
                .cgtos
                .get(idx_j)
                .and_then(|shells| shells.first())
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing CGTO for g-xTB H0 gradient row shell: atom={jat} shell={local_jsh} type={jsh_type}"
                    ))
                })?;
            if cgto_j.angular != local_jsh {
                return Err(Error::InvalidInput(format!(
                    "g-xTB diatomic H0 gradient transform needs shell index to match angular momentum on atom {jat}: shell {local_jsh} has l={}",
                    cgto_j.angular
                )));
            }
            let jaosh = SMAP[local_jsh];
            let nao_j = basis.nao_sh[jsh];

            // The released H0-adapted EHT path calls
            // `overlap_grad_cgto`, not `multipole_grad_cgto`. Use the direct
            // source translation so dipole/quadrupole tensors are never built
            // for this overlap-only block.
            let fused_derivatives = if let Some(derivative_cgtos) = derivative_cgtos {
                let derivative_i = derivative_cgtos
                    .get(iat)
                    .and_then(|shells| shells.get(local_ish))
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing fused q-vSZP column derivative CGTO atom={iat} shell={local_ish}"
                        ))
                    })?;
                let derivative_j = derivative_cgtos
                    .get(jat)
                    .and_then(|shells| shells.get(local_jsh))
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing fused q-vSZP row derivative CGTO atom={jat} shell={local_jsh}"
                        ))
                    })?;
                Some(
                    overlap_grad_and_both_coefficient_derivatives_cgto_released_gxtb(
                        cgto_j,
                        cgto_i,
                        derivative_j,
                        derivative_i,
                        r2,
                        rvec,
                        basis.intcut,
                    )?,
                )
            } else {
                None
            };
            let (stmp, dstmp, derivative_j, derivative_i) =
                if let Some((stmp, dstmp, derivative_j, derivative_i)) = fused_derivatives {
                    (stmp, dstmp, Some(derivative_j), Some(derivative_i))
                } else {
                    let (stmp, dstmp) =
                        overlap_grad_cgto_released_gxtb(cgto_j, cgto_i, r2, rvec, basis.intcut);
                    (stmp, dstmp, None, None)
                };
            if stmp.nrows() != nao_j || stmp.ncols() != nao_i {
                return Err(Error::InvalidInput(format!(
                    "g-xTB H0 overlap-gradient shape mismatch for atom pair {iat}/{jat} shells {local_ish}/{local_jsh}: basis expects {nao_j}x{nao_i}, kernel returned {}x{}",
                    stmp.nrows(),
                    stmp.ncols()
                )));
            }

            for mu in 0..nao_i {
                for nu in 0..nao_j {
                    block_overlap[[jaosh + nu, iaosh + mu]] = stmp[[nu, mu]];
                    for dir in 0..3 {
                        block_doverlap[[dir, jaosh + nu, iaosh + mu]] = dstmp[dir][[nu, mu]];
                    }
                    if let (Some(target), Some(source)) =
                        (derivative_i_block.as_mut(), derivative_i.as_ref())
                    {
                        target[[jaosh + nu, iaosh + mu]] = source[[nu, mu]];
                    }
                    if let (Some(target), Some(source)) =
                        (derivative_j_block.as_mut(), derivative_j.as_ref())
                    {
                        target[[jaosh + nu, iaosh + mu]] = source[[nu, mu]];
                    }
                }
            }
        }
    }

    let mut scaled_doverlap = block_doverlap;
    let transform_vec = *rvec;
    diat_trafo_grad_tblite_source(
        &mut block_overlap,
        &mut scaled_doverlap,
        &transform_vec,
        h0.get_diatomic_scale(type_j, type_i, BondType::Sigma),
        h0.get_diatomic_scale(type_j, type_i, BondType::Pi),
        h0.get_diatomic_scale(type_j, type_i, BondType::Delta),
        nsh_j,
        nsh_i,
    );
    for block in [&mut derivative_i_block, &mut derivative_j_block] {
        if let Some(block) = block.as_mut() {
            diat_trafo_released_gxtb(
                block,
                &transform_vec,
                h0.get_diatomic_scale(type_j, type_i, BondType::Sigma),
                h0.get_diatomic_scale(type_j, type_i, BondType::Pi),
                h0.get_diatomic_scale(type_j, type_i, BondType::Delta),
                nsh_j,
                nsh_i,
            );
        }
    }
    Ok(GxtbDiatomicOverlapGradientBlock {
        scaled_overlap: block_overlap,
        scaled_doverlap,
        h0_basis_derivative_i: derivative_i_block,
        h0_basis_derivative_j: derivative_j_block,
    })
}

/// One shell-pair block contribution from the recovered binary-style g-xTB H0 pair traversal.
///
/// `iat` is the column/Ket atom and `jat` is the row/Bra atom, matching the
/// Fortran `get_hamiltonian` storage convention
/// `hamiltonian(jj+jao, ii+iao) += block_overlap(jaosh+jao, iaosh+iao) * hij`.
/// For `iat != jat`, the closed H0 producer mirrors the same transformed block
/// into the transpose entry after the atom-pair contribution is formed.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbH0PairBlockContribution {
    pub iat: usize,
    pub jat: usize,
    pub translation_index: usize,
    pub translation: [Real; 3],
    pub vector: [Real; 3],
    pub distance: Real,
    pub row_shell: usize,
    pub col_shell: usize,
    pub local_row_shell: usize,
    pub local_col_shell: usize,
    pub row_start: usize,
    pub col_start: usize,
    pub nrows: usize,
    pub ncols: usize,
    pub hfactor: Real,
    /// Cartesian derivative of the shell-distance polynomial divided by the
    /// polynomial itself. This is the released caller's `dsv` vector and is
    /// kept on the diagnostic boundary so forward and derivative prefactors
    /// can be checked independently of the overlap kernel.
    pub shell_distance_derivative: [Real; 3],
    pub values: Vec<Real>,
}

impl GxtbH0PairBlockContribution {
    pub fn value(&self, row_local: usize, col_local: usize) -> Real {
        self.values[row_local * self.ncols + col_local]
    }

    pub fn frobenius_norm(&self) -> Real {
        self.values
            .iter()
            .map(|value| value * value)
            .sum::<Real>()
            .sqrt()
    }

    pub fn max_abs(&self) -> Real {
        self.values
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()))
    }

    pub fn mirrors_to_transpose(&self) -> bool {
        self.iat != self.jat
    }
}

/// Recovered binary-style g-xTB H0 pair/block contributions.
///
/// This is a diagnostic decomposition of the same CEH/tblite-style H0 pair
/// producer recovered from the closed binary and from the open tblite H0 source:
///
/// 1. traverse the half neighbor list (`complete = false`);
/// 2. build one full atom-pair raw overlap block over all shells;
/// 3. transform and scale that full block in the diatomic frame once;
/// 4. apply the shell-pair H0 prefactor to slices of the transformed block;
/// 5. mirror the already transformed contribution for `iat != jat`.
///
/// The function intentionally omits the onsite diagonal pass because the
/// Fe3O4/PBC H0 diagonal is already parity-closed; it isolates the pair/block
/// part that controls the remaining off-diagonal residual.
pub fn gxtb_h0_pair_block_contributions(
    h0: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    shell_selfenergy: &[Real],
) -> Result<Vec<GxtbH0PairBlockContribution>> {
    if !h0.is_gxtb() {
        return Err(Error::InvalidInput(
            "g-xTB H0 pair/block diagnostics require a g-xTB CoreHamiltonian".to_string(),
        ));
    }
    if shell_selfenergy.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "shell selfenergy length {} does not match basis shells {}",
            shell_selfenergy.len(),
            basis.nsh
        )));
    }

    let cutoff = basis.realspace_cutoff(None);
    let periodic_pairs = PeriodicPairList::new(structure, cutoff)?;

    let mut metadata = H0PreparedMetadata::default();
    metadata.ensure(structure, basis, h0)?;
    let atom_type_indices = metadata.atom_type_indices();
    let shell_pair_screening_cutoff2 = metadata.shell_pair_screening_cutoff2();

    let nat = structure.natoms;
    let mut contributions = Vec::new();

    for iat in 0..nat {
        let type_i = atom_type_indices[iat];
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];
        for &pair in periodic_pairs.pairs_for_atom(iat) {
            if pair.is_central_self() {
                continue;
            }
            let jat = pair.jat;
            let type_j = atom_type_indices[jat];
            let js = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let translation = pair.cartesian_translation(structure);
            let pos_i = structure.positions[iat];
            let pos_j = structure.positions[jat];
            let vec = [
                pos_i.x - pos_j.x - translation[0],
                pos_i.y - pos_j.y - translation[1],
                pos_i.z - pos_j.z - translation[2],
            ];
            let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
            if r2 <= Real::EPSILON {
                continue;
            }
            let distance = r2.sqrt();
            let (sqrt_arg, linear_arg, quadratic_arg) = CoreHamiltonian::shell_polynomial_factors(
                distance,
                h0.rad[type_j] + h0.rad[type_i],
            );
            let rad_sum = (h0.rad[type_j] + h0.rad[type_i]).max(1.0e-12);
            let d_sqrt_arg_dr = if sqrt_arg.abs() > 1.0e-16 {
                0.5 / (rad_sum * sqrt_arg)
            } else {
                0.0
            };
            let d_linear_arg_dr = 1.0 / rad_sum;
            let d_quadratic_arg_dr = 2.0 * distance / rad_sum;
            let scaled_overlap =
                gxtb_diatomic_scaled_overlap_block(basis, iat, jat, type_i, type_j, r2, &vec, h0)?;

            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let iao_i = basis.iao_sh[ish];
                let nao_i = basis.nao_sh[ish];
                let se_i = shell_selfenergy[ish];
                let shpoly_i = h0.shell_polynomial_value(
                    type_i,
                    local_ish,
                    sqrt_arg,
                    linear_arg,
                    quadratic_arg,
                );
                let dshpoly_i_dr = h0.shell_polynomial_radial_derivative(
                    type_i,
                    local_ish,
                    d_sqrt_arg_dr,
                    d_linear_arg_dr,
                    d_quadratic_arg_dr,
                );

                for local_jsh in 0..nsh_j {
                    let jsh = js + local_jsh;
                    let iao_j = basis.iao_sh[jsh];
                    let nao_j = basis.nao_sh[jsh];
                    if r2 > shell_pair_screening_cutoff2[shell_pair_key(basis.nsh, jsh, ish)] {
                        continue;
                    }
                    let se_j = shell_selfenergy[jsh];
                    let hscale = h0.get_hscale(type_j, type_i, local_jsh, local_ish);
                    let shpoly_j = h0.shell_polynomial_value(
                        type_j,
                        local_jsh,
                        sqrt_arg,
                        linear_arg,
                        quadratic_arg,
                    );
                    let dshpoly_j_dr = h0.shell_polynomial_radial_derivative(
                        type_j,
                        local_jsh,
                        d_sqrt_arg_dr,
                        d_linear_arg_dr,
                        d_quadratic_arg_dr,
                    );
                    let shpoly = shpoly_i * shpoly_j;
                    let dshpoly_dr = dshpoly_i_dr * shpoly_j + shpoly_i * dshpoly_j_dr;
                    let dsv_scale = if shpoly.abs() > 1.0e-16 {
                        dshpoly_dr / (shpoly * distance)
                    } else {
                        0.0
                    };
                    let shell_distance_derivative =
                        [dsv_scale * vec[0], dsv_scale * vec[1], dsv_scale * vec[2]];
                    let hfactor = 0.5 * (se_i + se_j) * hscale * shpoly;
                    if hfactor == 0.0 {
                        continue;
                    }

                    let row_offset = SMAP[local_jsh];
                    let col_offset = SMAP[local_ish];
                    let mut values = Vec::with_capacity(nao_j * nao_i);
                    for row_local in 0..nao_j {
                        for col_local in 0..nao_i {
                            values.push(
                                hfactor
                                    * scaled_overlap
                                        [[row_offset + row_local, col_offset + col_local]],
                            );
                        }
                    }

                    contributions.push(GxtbH0PairBlockContribution {
                        iat,
                        jat,
                        translation_index: pair.translation_index,
                        translation,
                        vector: vec,
                        distance,
                        row_shell: jsh,
                        col_shell: ish,
                        local_row_shell: local_jsh,
                        local_col_shell: local_ish,
                        row_start: iao_j,
                        col_start: iao_i,
                        nrows: nao_j,
                        ncols: nao_i,
                        hfactor,
                        shell_distance_derivative,
                        values,
                    });
                }
            }
        }
    }

    Ok(contributions)
}

fn prepare_shell_metadata(
    basis: &BasisSet,
    h0: &CoreHamiltonian,
    atom_type_indices: &[usize],
    out: &mut Vec<H0ShellMeta>,
) -> Result<()> {
    out.resize(
        basis.nsh,
        H0ShellMeta {
            cgto_index: usize::MAX,
            ..H0ShellMeta::default()
        },
    );
    let ntyp_basis = basis.nsh_id.len().max(1);

    for iat in 0..basis.nsh_at.len() {
        let type_idx = atom_type_indices[iat];
        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat];
        for local_ish in 0..nsh {
            let ish = is + local_ish;
            let sh_type = basis.sh2type[ish];
            let idx = local_ish * ntyp_basis + sh_type;
            let Some(cgto_vec) = basis.cgtos.get(idx) else {
                return Err(Error::InvalidInput(format!(
                    "missing CGTO index for shell {ish}: local_shell={local_ish} shell_type={sh_type} idx={idx}"
                )));
            };
            if cgto_vec.is_empty() {
                return Err(Error::InvalidInput(format!(
                    "empty CGTO vector for shell {ish}: local_shell={local_ish} shell_type={sh_type} idx={idx}"
                )));
            }
            out[ish] = H0ShellMeta {
                cgto_index: idx,
                iao_start: basis.iao_sh[ish],
                nao: basis.nao_sh[ish],
                shpoly: h0.get_shpoly(type_idx, local_ish),
            };
        }
    }
    if let Some((ish, _)) = out
        .iter()
        .enumerate()
        .find(|(_, meta)| meta.cgto_index == usize::MAX)
    {
        return Err(Error::InvalidInput(format!(
            "incomplete shell-to-CGTO map: shell {ish} was not assigned"
        )));
    }
    Ok(())
}

fn prepare_shell_cgto_indices(basis: &BasisSet, out: &mut Vec<usize>) -> Result<()> {
    out.resize(basis.nsh, usize::MAX);
    let ntyp_basis = basis.nsh_id.len().max(1);

    for iat in 0..basis.nsh_at.len() {
        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat];
        for local_ish in 0..nsh {
            let ish = is + local_ish;
            let sh_type = basis.sh2type[ish];
            let idx = local_ish * ntyp_basis + sh_type;
            let Some(cgto_vec) = basis.cgtos.get(idx) else {
                return Err(Error::InvalidInput(format!(
                    "missing CGTO index for shell {ish}: local_shell={local_ish} shell_type={sh_type} idx={idx}"
                )));
            };
            if cgto_vec.is_empty() {
                return Err(Error::InvalidInput(format!(
                    "empty CGTO vector for shell {ish}: local_shell={local_ish} shell_type={sh_type} idx={idx}"
                )));
            }
            out[ish] = idx;
        }
    }
    if let Some((ish, _)) = out.iter().enumerate().find(|(_, idx)| **idx == usize::MAX) {
        return Err(Error::InvalidInput(format!(
            "incomplete shell-to-CGTO map: shell {ish} was not assigned"
        )));
    }
    Ok(())
}

fn prepare_shell_pair_screening_cutoffs(
    basis: &BasisSet,
    shell_cgto_indices: &[usize],
    intcut: Real,
    out: &mut Vec<Real>,
) -> Result<()> {
    if shell_cgto_indices.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "shell CGTO index length {} does not match basis shells {}",
            shell_cgto_indices.len(),
            basis.nsh
        )));
    }
    out.resize(basis.nsh * basis.nsh, Real::NEG_INFINITY);
    // `shell_pair_key` lays the table out column-major, so one `chunks_exact_mut`
    // walk over `out` visits exactly the `col_shell` blocks in order and each
    // block is indexed by `row_shell` alone. Traversal order is unchanged.
    for (col_shell, (column, &cgto_index_i)) in out
        .chunks_exact_mut(basis.nsh.max(1))
        .zip(shell_cgto_indices)
        .enumerate()
    {
        let cgto_i = basis
            .cgtos
            .get(cgto_index_i)
            .and_then(|shells| shells.first())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing CGTO for shell-pair screening column shell {col_shell}"
                ))
            })?;
        for (row_shell, (entry, &cgto_index_j)) in
            column.iter_mut().zip(shell_cgto_indices).enumerate()
        {
            let cgto_j = basis
                .cgtos
                .get(cgto_index_j)
                .and_then(|shells| shells.first())
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing CGTO for shell-pair screening row shell {row_shell}"
                    ))
                })?;
            *entry = cgto_pair_screening_cutoff2(cgto_j, cgto_i, intcut);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
trait H0SpinContraction {
    fn charge_density_at(&self, row: usize, col: usize) -> Real;
    fn density_and_overlap_force_at(&self, row: usize, col: usize) -> (Real, Real);
}

struct H0RestrictedSpinContraction<'a> {
    charge_density: HamiltonianMatrixInput<'a>,
    vao_charge: &'a [Real],
}

impl H0SpinContraction for H0RestrictedSpinContraction<'_> {
    #[inline]
    fn charge_density_at(&self, row: usize, col: usize) -> Real {
        self.charge_density.value(row, col)
    }

    #[inline]
    fn density_and_overlap_force_at(&self, row: usize, col: usize) -> (Real, Real) {
        let charge_density = self.charge_density.value(row, col);
        let force = -charge_density * (self.vao_charge[row] + self.vao_charge[col]);
        (charge_density, force)
    }
}

struct H0UnrestrictedSpinContraction<'a> {
    charge_density: HamiltonianMatrixInput<'a>,
    magnet_density: HamiltonianMatrixInput<'a>,
    vao_charge: &'a [Real],
    vao_magnet: &'a [Real],
}

impl H0SpinContraction for H0UnrestrictedSpinContraction<'_> {
    #[inline]
    fn charge_density_at(&self, row: usize, col: usize) -> Real {
        self.charge_density.value(row, col)
    }

    #[inline]
    fn density_and_overlap_force_at(&self, row: usize, col: usize) -> (Real, Real) {
        let (charge_density, magnet_density) = match (self.charge_density, self.magnet_density) {
            (
                HamiltonianMatrixInput::Sum(charge_left, charge_right),
                HamiltonianMatrixInput::Difference(magnet_left, magnet_right),
            ) if std::ptr::eq(charge_left, magnet_left)
                && std::ptr::eq(charge_right, magnet_right) =>
            {
                let left = charge_left[[row, col]];
                let right = charge_right[[row, col]];
                (left + right, left - right)
            }
            _ => (
                self.charge_density.value(row, col),
                self.magnet_density.value(row, col),
            ),
        };
        let charge_force = -charge_density * (self.vao_charge[row] + self.vao_charge[col]);
        let magnet_force = -magnet_density * (self.vao_magnet[row] + self.vao_magnet[col]);
        (charge_density, charge_force + magnet_force)
    }
}

/// Recover the normal-basis q-vSZP coefficient adjoint produced inside the
/// released H0 traversal.
///
/// This is the coefficient-space counterpart of the local tblite
/// `get_hamiltonian_gradient` contraction: the normal q-vSZP basis owns the
/// raw overlap (final AO potential plus Pulay) and multipole-potential terms,
/// while the H0-adapted basis owns the scaled EHT overlap separately. Keeping
/// this contraction on the H0 pair list is essential; replaying an assembled
/// orthogonal Fock after the traversal changes both ownership and periodic
/// image multiplicity.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gxtb_h0_qvszp_normal_effective_charge_adjoint(
    h0: &CoreHamiltonian,
    structure: &Structure,
    h0_basis: &BasisSet,
    normal_basis: &BasisSet,
    context: &HamiltonianDerivativeContext,
    spin_inputs: HamiltonianSpinInputs<'_>,
    potential: &FinalizedScfPotential<'_>,
    derivative_cgtos: &[Vec<Cgto>],
) -> Result<Array1<Real>> {
    if !h0.is_gxtb() {
        return Err(Error::InvalidInput(
            "q-vSZP H0 coefficient adjoints are defined only for g-xTB".to_string(),
        ));
    }
    if h0_basis.nao != normal_basis.nao
        || h0_basis.nsh != normal_basis.nsh
        || h0_basis.nsh_at != normal_basis.nsh_at
        || h0_basis.iao_sh != normal_basis.iao_sh
        || h0_basis.nao_sh != normal_basis.nao_sh
    {
        return Err(Error::InvalidInput(
            "q-vSZP H0 coefficient-adjoint bases do not share AO/shell ordering".to_string(),
        ));
    }
    if derivative_cgtos.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "q-vSZP derivative CGTO atom count {} does not match {} atoms",
            derivative_cgtos.len(),
            structure.natoms
        )));
    }

    // The normal q-vSZP coefficient adjoint is emitted by the released
    // worker's normal-basis `multipole_grad_cgto` phase. Its primitive screen
    // therefore belongs to `normal_basis`; the distinct H0-adapted overlap
    // callback has a separate adjoint below. Reusing the H0 cutoff here drops
    // the more diffuse normal-basis long-range response.
    let mut normal_shell_cgto_indices = Vec::new();
    let mut shell_pair_screening_cutoff2 = Vec::new();
    prepare_shell_cgto_indices(normal_basis, &mut normal_shell_cgto_indices)?;
    prepare_shell_pair_screening_cutoffs(
        normal_basis,
        &normal_shell_cgto_indices,
        normal_basis.intcut,
        &mut shell_pair_screening_cutoff2,
    )?;
    let atom_potentials = build_h0_derivative_atom_potentials(potential, structure.natoms);
    // Argument-9 mutation at the released x86 H0 boundary proves that this
    // static field contributes to the normal q-vSZP coefficient callback in
    // addition to its Cartesian integral and field-coordinate writers.  With
    // argument 9 zeroed, the complete NaCoO2 tail equals the Rust result that
    // omits this term; restoring it accounts for the entire tail delta.  The
    // contraction below uses the same recovered local-origin dipole operator
    // as the forward H0 field, with no fitted scale or residual correction.
    let anisotropy_field = gxtb_h0_binary_anisotropy_field(structure)?;
    let vao_charge = potential.vao.column(0).to_vec();
    let vao_magnet = if potential.nspin > 1 {
        spin_inputs
            .magnet_density
            .map(|_| potential.vao.column(1).to_vec())
    } else {
        None
    };

    if let (Some(magnet_density), Some(vao_magnet)) =
        (spin_inputs.magnet_density, vao_magnet.as_deref())
    {
        let spin = H0UnrestrictedSpinContraction {
            charge_density: spin_inputs.charge_density,
            magnet_density,
            vao_charge: &vao_charge,
            vao_magnet,
        };
        gxtb_h0_qvszp_normal_adjoint_with_spin(
            structure,
            h0_basis,
            normal_basis,
            context,
            &shell_pair_screening_cutoff2,
            &spin,
            spin_inputs.charge_xmat,
            &atom_potentials,
            anisotropy_field.view(),
            derivative_cgtos,
        )
    } else {
        let spin = H0RestrictedSpinContraction {
            charge_density: spin_inputs.charge_density,
            vao_charge: &vao_charge,
        };
        gxtb_h0_qvszp_normal_adjoint_with_spin(
            structure,
            h0_basis,
            normal_basis,
            context,
            &shell_pair_screening_cutoff2,
            &spin,
            spin_inputs.charge_xmat,
            &atom_potentials,
            anisotropy_field.view(),
            derivative_cgtos,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn gxtb_h0_qvszp_normal_adjoint_with_spin<S: H0SpinContraction>(
    structure: &Structure,
    h0_basis: &BasisSet,
    normal_basis: &BasisSet,
    context: &HamiltonianDerivativeContext,
    shell_pair_screening_cutoff2: &[Real],
    spin: &S,
    charge_xmat: HamiltonianMatrixInput<'_>,
    atom_potentials: &H0DerivativeAtomPotentials,
    anisotropy_field: ArrayView2<'_, Real>,
    derivative_cgtos: &[Vec<Cgto>],
) -> Result<Array1<Real>> {
    let nat = structure.natoms;
    let mut adjoint = Array1::<Real>::zeros(nat);
    let debug_channels = diagnostic_env_var_os!("TB_DEBUG_QVSZP_ADJOINT").is_some();
    let mut offsite_scalar = debug_channels.then(|| Array1::<Real>::zeros(nat));
    let mut offsite_pulay = debug_channels.then(|| Array1::<Real>::zeros(nat));
    let mut offsite_dipole = debug_channels.then(|| Array1::<Real>::zeros(nat));
    let mut offsite_anisotropy = debug_channels.then(|| Array1::<Real>::zeros(nat));
    let mut offsite_quadrupole = debug_channels.then(|| Array1::<Real>::zeros(nat));
    let mut onsite_scalar = debug_channels.then(|| Array1::<Real>::zeros(nat));
    let mut onsite_pulay = debug_channels.then(|| Array1::<Real>::zeros(nat));
    let mut onsite_dipole = debug_channels.then(|| Array1::<Real>::zeros(nat));
    let mut onsite_anisotropy = debug_channels.then(|| Array1::<Real>::zeros(nat));
    let mut onsite_quadrupole = debug_channels.then(|| Array1::<Real>::zeros(nat));
    let ntyp_basis = normal_basis.nsh_id.len().max(1);
    let mut workspace = MultipoleCgtoWorkspace::default();
    let mut direct_workspaces = H0MultipoleGradDirectWorkspaceCache::default();

    for iat in 0..nat {
        let is = normal_basis.ish_at[iat];
        let nsh_i = normal_basis.nsh_at[iat];
        for &pair in context.atom_pairs_for_atom(iat) {
            let (jat, vec) = context.atom_pair_vector(structure, iat, pair);
            let js = normal_basis.ish_at[jat];
            let nsh_j = normal_basis.nsh_at[jat];
            let r2 = vec.iter().map(|value| value * value).sum::<Real>();
            if r2 <= Real::EPSILON {
                continue;
            }

            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let ii = normal_basis.iao_sh[ish];
                let nao_i = normal_basis.nao_sh[ish];
                let idx_i = local_ish * ntyp_basis + normal_basis.sh2type[ish];
                let cgto_i = normal_basis
                    .cgtos
                    .get(idx_i)
                    .and_then(|shells| shells.first())
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing normal q-vSZP column CGTO atom={iat} shell={local_ish}"
                        ))
                    })?;

                for local_jsh in 0..nsh_j {
                    let jsh = js + local_jsh;
                    if r2 > shell_pair_screening_cutoff2[shell_pair_key(h0_basis.nsh, jsh, ish)] {
                        continue;
                    }
                    let jj = normal_basis.iao_sh[jsh];
                    let nao_j = normal_basis.nao_sh[jsh];
                    let idx_j = local_jsh * ntyp_basis + normal_basis.sh2type[jsh];
                    let cgto_j = normal_basis
                        .cgtos
                        .get(idx_j)
                        .and_then(|shells| shells.first())
                        .ok_or_else(|| {
                            Error::InvalidInput(format!(
                                "missing normal q-vSZP row CGTO atom={jat} shell={local_jsh}"
                            ))
                        })?;

                    let derivative_i = derivative_cgtos[iat].get(local_ish).ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing normal q-vSZP column derivative CGTO atom={iat} shell={local_ish}"
                        ))
                    })?;
                    let derivative_j = derivative_cgtos[jat].get(local_jsh).ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing normal q-vSZP row derivative CGTO atom={jat} shell={local_jsh}"
                        ))
                    })?;

                    // The coefficient derivative changes only contraction
                    // coefficients; exponents and primitive recurrence are
                    // identical for its row and column owners.  Contract both
                    // adjoints directly in one primitive-pair traversal.  The
                    // detailed debug ledger keeps the materialized path below
                    // so its separate scalar/dipole/quadrupole channels remain
                    // inspectable.
                    if !debug_channels
                        && can_use_direct_h0_derivative_shell(cgto_j)
                        && can_use_direct_h0_derivative_shell(cgto_i)
                    {
                        let direct_workspace =
                            direct_workspaces.direct_mut(cgto_j.angular, cgto_i.angular);
                        let has_weights = prepare_h0_direct_weights_with_spin(
                            direct_workspace,
                            cgto_j.angular,
                            cgto_i.angular,
                            spin,
                            charge_xmat,
                            ii,
                            jj,
                            nao_i,
                            nao_j,
                            pair.multiplicity,
                            0.0,
                        );
                        if has_weights {
                            let vdp_i = std::array::from_fn(|component| {
                                atom_potentials.vdp[iat][component]
                                    + anisotropy_field[[iat, component]]
                            });
                            let vdp_j = std::array::from_fn(|component| {
                                atom_potentials.vdp[jat][component]
                                    + anisotropy_field[[jat, component]]
                            });
                            let (row_adjoint, column_adjoint) =
                                multipole_coefficient_derivative_h0_weighted_contract_spd(
                                    cgto_j,
                                    cgto_i,
                                    derivative_j,
                                    derivative_i,
                                    r2,
                                    &vec,
                                    normal_basis.intcut,
                                    &vdp_i,
                                    &vdp_j,
                                    &atom_potentials.vqp[iat],
                                    &atom_potentials.vqp[jat],
                                    direct_workspace.cart_dstmp_coeff(),
                                    direct_workspace.cart_density(),
                                );
                            adjoint[iat] += column_adjoint;
                            adjoint[jat] += row_adjoint;
                        }
                        continue;
                    }

                    let pair_scale = 0.5 * pair.multiplicity;
                    let mut contract = |target: usize, row_cgto: &Cgto, col_cgto: &Cgto| {
                        multipole_cgto_into(
                            row_cgto,
                            col_cgto,
                            r2,
                            &vec,
                            normal_basis.intcut,
                            &mut workspace,
                        );
                        for mu in 0..nao_i {
                            for nu in 0..nao_j {
                                let row = jj + nu;
                                let col = ii + mu;
                                let overlap = workspace.overlap[[nu, mu]];
                                let dip_i = std::array::from_fn::<_, 3, _>(|component| {
                                    workspace.dipole[component][[nu, mu]]
                                });
                                let quad_i = std::array::from_fn::<_, 6, _>(|component| {
                                    workspace.quadrupole[component][[nu, mu]]
                                });
                                let (dip_j, quad_j) =
                                    shift_multipole_operator_values(&vec, overlap, &dip_i, &quad_i);
                                let (density, overlap_force) =
                                    spin.density_and_overlap_force_at(row, col);
                                let scalar_value = pair_scale * overlap_force * overlap;
                                let pulay_value =
                                    pair_scale * -2.0 * charge_xmat.value(row, col) * overlap;
                                let overlap_value = scalar_value + pulay_value;
                                let mut dipole_value = 0.0;
                                let mut anisotropy_value = 0.0;
                                for component in 0..3 {
                                    dipole_value -= pair_scale
                                        * density
                                        * (dip_i[component] * atom_potentials.vdp[iat][component]
                                            + dip_j[component]
                                                * atom_potentials.vdp[jat][component]);
                                    anisotropy_value -= pair_scale
                                        * density
                                        * (dip_i[component] * anisotropy_field[[iat, component]]
                                            + dip_j[component]
                                                * anisotropy_field[[jat, component]]);
                                }
                                let mut quadrupole_value = 0.0;
                                for component in 0..6 {
                                    quadrupole_value -= pair_scale
                                        * density
                                        * (quad_i[component] * atom_potentials.vqp[iat][component]
                                            + quad_j[component]
                                                * atom_potentials.vqp[jat][component]);
                                }
                                if let Some(channel) = offsite_scalar.as_mut() {
                                    channel[target] += scalar_value;
                                }
                                if let Some(channel) = offsite_pulay.as_mut() {
                                    channel[target] += pulay_value;
                                }
                                if let Some(channel) = offsite_dipole.as_mut() {
                                    channel[target] += dipole_value;
                                }
                                if let Some(channel) = offsite_anisotropy.as_mut() {
                                    channel[target] += anisotropy_value;
                                }
                                if let Some(channel) = offsite_quadrupole.as_mut() {
                                    channel[target] += quadrupole_value;
                                }
                                adjoint[target] += overlap_value
                                    + dipole_value
                                    + anisotropy_value
                                    + quadrupole_value;
                            }
                        }
                    };

                    contract(iat, cgto_j, derivative_i);
                    contract(jat, derivative_j, cgto_i);
                }
            }
        }
    }

    // The released coordinate traversal rejects every `iat == jat` neighbour,
    // including non-zero periodic images.  The coefficient callback has one
    // separate zero-translation onsite owner, however: changing a q-vSZP
    // contraction changes both the overlap and atom-centred dipole/quadrupole
    // blocks between shells on that atom.  Ghidra's released x86 worker shows
    // the onsite `multipole_grad_cgto` overlap output contracted with the same
    // finalized AO scalar potential and energy-weighted density used by the
    // offsite normal-basis phase before the q-vSZP accumulators are updated.
    // These coefficient derivatives are absent from the coordinate traversal
    // above and must not be confused with periodic self images.
    let zero = [0.0, 0.0, 0.0];
    for iat in 0..nat {
        let is = normal_basis.ish_at[iat];
        let nsh_i = normal_basis.nsh_at[iat];
        for local_ish in 0..nsh_i {
            let ish = is + local_ish;
            let ii = normal_basis.iao_sh[ish];
            let nao_i = normal_basis.nao_sh[ish];
            let idx_i = local_ish * ntyp_basis + normal_basis.sh2type[ish];
            let cgto_i = normal_basis
                .cgtos
                .get(idx_i)
                .and_then(|shells| shells.first())
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing onsite normal q-vSZP column CGTO atom={iat} shell={local_ish}"
                    ))
                })?;
            let derivative_i = derivative_cgtos[iat].get(local_ish).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing onsite normal q-vSZP column derivative CGTO atom={iat} shell={local_ish}"
                ))
            })?;

            for local_jsh in 0..nsh_i {
                let jsh = is + local_jsh;
                if shell_pair_screening_cutoff2[shell_pair_key(h0_basis.nsh, jsh, ish)] < 0.0 {
                    continue;
                }
                let jj = normal_basis.iao_sh[jsh];
                let nao_j = normal_basis.nao_sh[jsh];
                let idx_j = local_jsh * ntyp_basis + normal_basis.sh2type[jsh];
                let cgto_j = normal_basis
                    .cgtos
                    .get(idx_j)
                    .and_then(|shells| shells.first())
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing onsite normal q-vSZP row CGTO atom={iat} shell={local_jsh}"
                        ))
                    })?;
                let derivative_j = derivative_cgtos[iat].get(local_jsh).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing onsite normal q-vSZP row derivative CGTO atom={iat} shell={local_jsh}"
                    ))
                })?;

                if !debug_channels
                    && can_use_direct_h0_derivative_shell(cgto_j)
                    && can_use_direct_h0_derivative_shell(cgto_i)
                {
                    let direct_workspace =
                        direct_workspaces.direct_mut(cgto_j.angular, cgto_i.angular);
                    let has_weights = prepare_h0_direct_weights_with_spin(
                        direct_workspace,
                        cgto_j.angular,
                        cgto_i.angular,
                        spin,
                        charge_xmat,
                        ii,
                        jj,
                        nao_i,
                        nao_j,
                        2.0,
                        0.0,
                    );
                    if has_weights {
                        let vdp = std::array::from_fn(|component| {
                            atom_potentials.vdp[iat][component] + anisotropy_field[[iat, component]]
                        });
                        let zero_vdp = [0.0; 3];
                        let zero_vqp = [0.0; 6];
                        let (row_adjoint, column_adjoint) =
                            multipole_coefficient_derivative_h0_weighted_contract_spd(
                                cgto_j,
                                cgto_i,
                                derivative_j,
                                derivative_i,
                                0.0,
                                &zero,
                                normal_basis.intcut,
                                &vdp,
                                &zero_vdp,
                                &atom_potentials.vqp[iat],
                                &zero_vqp,
                                direct_workspace.cart_dstmp_coeff(),
                                direct_workspace.cart_density(),
                            );
                        adjoint[iat] += row_adjoint + column_adjoint;
                    }
                    continue;
                }

                let mut contract = |row_cgto: &Cgto, col_cgto: &Cgto| {
                    multipole_cgto_into(
                        row_cgto,
                        col_cgto,
                        0.0,
                        &zero,
                        normal_basis.intcut,
                        &mut workspace,
                    );
                    for mu in 0..nao_i {
                        for nu in 0..nao_j {
                            let row = jj + nu;
                            let col = ii + mu;
                            let (density, overlap_force) =
                                spin.density_and_overlap_force_at(row, col);
                            let overlap = workspace.overlap[[nu, mu]];
                            let scalar_value = overlap_force * overlap;
                            let pulay_value = -2.0 * charge_xmat.value(row, col) * overlap;
                            let overlap_value = scalar_value + pulay_value;
                            let mut dipole_value = 0.0;
                            let mut anisotropy_value = 0.0;
                            for component in 0..3 {
                                dipole_value -= density
                                    * workspace.dipole[component][[nu, mu]]
                                    * atom_potentials.vdp[iat][component];
                                anisotropy_value -= density
                                    * workspace.dipole[component][[nu, mu]]
                                    * anisotropy_field[[iat, component]];
                            }
                            let mut quadrupole_value = 0.0;
                            for component in 0..6 {
                                quadrupole_value -= density
                                    * workspace.quadrupole[component][[nu, mu]]
                                    * atom_potentials.vqp[iat][component];
                            }
                            if let Some(channel) = onsite_scalar.as_mut() {
                                channel[iat] += scalar_value;
                            }
                            if let Some(channel) = onsite_pulay.as_mut() {
                                channel[iat] += pulay_value;
                            }
                            if let Some(channel) = onsite_dipole.as_mut() {
                                channel[iat] += dipole_value;
                            }
                            if let Some(channel) = onsite_anisotropy.as_mut() {
                                channel[iat] += anisotropy_value;
                            }
                            if let Some(channel) = onsite_quadrupole.as_mut() {
                                channel[iat] += quadrupole_value;
                            }
                            adjoint[iat] +=
                                overlap_value + dipole_value + anisotropy_value + quadrupole_value;
                        }
                    }
                };
                contract(cgto_j, derivative_i);
                contract(derivative_j, cgto_i);
            }
        }
    }

    if debug_channels {
        eprintln!("DBG_QVSZP_OFFSITE_SCALAR {offsite_scalar:?}");
        eprintln!("DBG_QVSZP_OFFSITE_PULAY {offsite_pulay:?}");
        eprintln!("DBG_QVSZP_OFFSITE_DIPOLE {offsite_dipole:?}");
        eprintln!("DBG_QVSZP_OFFSITE_ANISOTROPY {offsite_anisotropy:?}");
        eprintln!("DBG_QVSZP_OFFSITE_QUADRUPOLE {offsite_quadrupole:?}");
        eprintln!("DBG_QVSZP_ONSITE_SCALAR {onsite_scalar:?}");
        eprintln!("DBG_QVSZP_ONSITE_PULAY {onsite_pulay:?}");
        eprintln!("DBG_QVSZP_ONSITE_DIPOLE {onsite_dipole:?}");
        eprintln!("DBG_QVSZP_ONSITE_ANISOTROPY {onsite_anisotropy:?}");
        eprintln!("DBG_QVSZP_ONSITE_QUADRUPOLE {onsite_quadrupole:?}");
    }

    Ok(adjoint)
}

/// Result from Hamiltonian gradient calculation
#[derive(Debug, Clone)]
pub struct HamiltonianGradientResult {
    /// Electronic gradient [natoms, 3]
    pub gradient: Array2<Real>,
    /// Electronic stress tensor [3, 3]
    pub sigma: Array2<Real>,
    /// Derivative of the electronic energy with respect to coordination number `[natoms]`.
    pub d_edcn: Array1<Real>,
}

/// One named Cartesian derivative owner in the finite g-xTB H0 ladder.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbCartesianDerivativeComponent {
    pub gradient: Array2<Real>,
    pub sigma: Array2<Real>,
}

impl GxtbCartesianDerivativeComponent {
    fn zeros(natoms: usize) -> Self {
        Self {
            gradient: Array2::zeros((natoms, 3)),
            sigma: Array2::zeros((3, 3)),
        }
    }
}

/// Product-rule split of the finite fixed-density g-xTB EHT derivative.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbEhtDerivativeComponents {
    /// Scaled AO-overlap and diatomic-frame transformation response.
    pub scaled_overlap: GxtbCartesianDerivativeComponent,
    /// Explicit shell-distance polynomial response.
    pub shell_distance_polynomial: GxtbCartesianDerivativeComponent,
    /// CN shell-energy response before applying the shared CN Jacobian.
    pub cn_shell_energy_d_edcn: Array1<Real>,
}

/// Driver-owned canonical periodic traversal for the H0 derivative path.
#[derive(Debug, Clone)]
pub struct HamiltonianDerivativeContext {
    /// Offsite atom/image records generated by [`PeriodicPairList`].
    atom_pairs: Vec<PeriodicPair>,
    /// Prefix offsets into `atom_pairs`, one range per source atom.
    atom_pair_offsets: Vec<usize>,
    /// Shell-pair work units per source atom, after self/zero-distance pairs are removed.
    atom_work: Vec<usize>,
    total_shell_pair_work: usize,
}

impl HamiltonianDerivativeContext {
    #[inline]
    fn atom_pairs_for_atom(&self, iat: usize) -> &[PeriodicPair] {
        let start = self.atom_pair_offsets[iat];
        let end = self.atom_pair_offsets[iat + 1];
        &self.atom_pairs[start..end]
    }

    #[inline]
    fn atom_pair_vector(
        &self,
        structure: &Structure,
        iat: usize,
        pair: PeriodicPair,
    ) -> (usize, [Real; 3]) {
        debug_assert_eq!(pair.iat, iat);
        debug_assert!(pair.jat < structure.natoms);
        (pair.jat, pair.displacement(structure))
    }

    #[inline]
    fn atom_work(&self) -> &[usize] {
        &self.atom_work
    }

    #[inline]
    fn total_shell_pair_work(&self) -> usize {
        self.total_shell_pair_work
    }

    /// Return a diagnostic context containing exactly one already-released
    /// atom/image pair, selected by its physical displacement.
    ///
    /// This does not construct a new traversal or alter the normal runtime
    /// route. It narrows an existing context so provenance-bound binary
    /// captures can replay one deferred worker reduction without duplicating
    /// the H0 contraction.
    pub(crate) fn isolated_pair_matching_vector(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        iat: usize,
        jat: usize,
        target_vector: [Real; 3],
    ) -> Result<Self> {
        if iat >= structure.natoms || jat >= structure.natoms {
            return Err(Error::InvalidInput(format!(
                "H0 diagnostic pair atom indices ({iat}, {jat}) exceed {} atoms",
                structure.natoms
            )));
        }
        if basis.nsh_at.len() != structure.natoms {
            return Err(Error::InvalidInput(format!(
                "H0 diagnostic pair basis atom count {} does not match {} atoms",
                basis.nsh_at.len(),
                structure.natoms
            )));
        }

        let tolerance = 2.0e-12;
        let mut matched = None;
        for &pair in self.atom_pairs_for_atom(iat) {
            if pair.jat != jat {
                continue;
            }
            let (_, vector) = self.atom_pair_vector(structure, iat, pair);
            let max_error = vector
                .iter()
                .zip(target_vector.iter())
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f64, Real::max);
            if max_error <= tolerance {
                if matched.replace(pair).is_some() {
                    return Err(Error::InvalidInput(format!(
                        "H0 diagnostic pair ({iat}, {jat}) vector {target_vector:?} is ambiguous"
                    )));
                }
            }
        }
        let pair = matched.ok_or_else(|| {
            Error::InvalidInput(format!(
                "H0 diagnostic pair ({iat}, {jat}) vector {target_vector:?} is absent from the released traversal"
            ))
        })?;

        let nat = structure.natoms;
        let mut atom_pairs = Vec::with_capacity(1);
        let mut atom_pair_offsets = Vec::with_capacity(nat + 1);
        let mut atom_work = vec![0usize; nat];
        for atom in 0..nat {
            atom_pair_offsets.push(atom_pairs.len());
            if atom == iat {
                atom_pairs.push(pair);
                atom_work[atom] = basis.nsh_at[iat] * basis.nsh_at[jat];
            }
        }
        atom_pair_offsets.push(atom_pairs.len());

        Ok(Self {
            atom_pairs,
            atom_pair_offsets,
            total_shell_pair_work: atom_work[iat],
            atom_work,
        })
    }
}

pub(crate) fn build_hamiltonian_derivative_context(
    structure: &Structure,
    basis: &BasisSet,
    accuracy: Real,
) -> Result<HamiltonianDerivativeContext> {
    let cutoff = basis.realspace_cutoff(Some(accuracy));
    build_hamiltonian_derivative_context_with_cutoff(structure, basis, cutoff)
}

pub(crate) fn build_hamiltonian_derivative_context_with_cutoff(
    structure: &Structure,
    basis: &BasisSet,
    cutoff: Real,
) -> Result<HamiltonianDerivativeContext> {
    let pair_list = PeriodicPairList::new(structure, cutoff)?;
    let nat = structure.natoms;
    let mut atom_pairs = Vec::with_capacity(pair_list.pairs().len().saturating_sub(nat));
    let mut atom_pair_offsets = Vec::with_capacity(nat + 1);
    let mut atom_work = vec![0usize; nat];
    let mut total_shell_pair_work = 0usize;

    for iat in 0..nat {
        atom_pair_offsets.push(atom_pairs.len());
        let nsh_i = basis.nsh_at[iat];
        for &pair in pair_list.pairs_for_atom(iat) {
            if pair.is_central_self() {
                continue;
            }
            let pair_work = nsh_i * basis.nsh_at[pair.jat];
            atom_work[iat] += pair_work;
            total_shell_pair_work += pair_work;
            atom_pairs.push(pair);
        }
    }
    atom_pair_offsets.push(atom_pairs.len());
    atom_pairs.shrink_to_fit();

    Ok(HamiltonianDerivativeContext {
        atom_pairs,
        atom_pair_offsets,
        atom_work,
        total_shell_pair_work,
    })
}

fn shift_operator_values(
    vec: &[Real; 3],
    s: Real,
    di: &[Real; 3],
    qi: &[Real; 6],
) -> ([Real; 3], [Real; 6]) {
    let dj = [di[0] + vec[0] * s, di[1] + vec[1] * s, di[2] + vec[2] * s];

    let qxx = 2.0 * vec[0] * di[0] + vec[0] * vec[0] * s;
    let qyy = 2.0 * vec[1] * di[1] + vec[1] * vec[1] * s;
    let qzz = 2.0 * vec[2] * di[2] + vec[2] * vec[2] * s;
    let qxy = vec[0] * di[1] + vec[1] * di[0] + vec[0] * vec[1] * s;
    let qxz = vec[0] * di[2] + vec[2] * di[0] + vec[0] * vec[2] * s;
    let qyz = vec[1] * di[2] + vec[2] * di[1] + vec[1] * vec[2] * s;
    let tr = 0.5 * (qxx + qyy + qzz);

    // Internal order: [xx, xy, xz, yy, yz, zz].
    let qj = [
        qi[0] + 1.5 * qxx - tr,
        qi[1] + 1.5 * qxy,
        qi[2] + 1.5 * qxz,
        qi[3] + 1.5 * qyy - tr,
        qi[4] + 1.5 * qyz,
        qi[5] + 1.5 * qzz - tr,
    ];

    (dj, qj)
}

/// Get unique elements from structure
fn get_unique_elements(structure: &Structure) -> Vec<mctc::io::Element> {
    let mut unique = Vec::new();
    for &element in &structure.elements {
        if !unique.contains(&element) {
            unique.push(element);
        }
    }
    unique
}

impl HamiltonianSpec for CoreHamiltonian {
    fn get_selfenergy(&self, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element.atomic_number()
                )
            });
        self.get_selfenergy(element_type, shell) as f64
    }

    fn get_cnshift(&self, cn: f64, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element.atomic_number()
                )
            });
        self.apply_cn_shift(element_type, shell, cn as Real) as f64
    }

    fn get_cnenshift(&self, cn: f64, en: f64, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element.atomic_number()
                )
            });
        self.apply_cn_en_shift(element_type, shell, cn as Real, en as Real) as f64
    }

    fn get_q1shift(&self, q: f64, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element.atomic_number()
                )
            });
        self.kq1[[shell, element_type]] as f64 * q
    }

    fn get_q2shift(&self, q: f64, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element.atomic_number()
                )
            });
        self.kq2[[shell, element_type]] as f64 * q * q
    }

    fn get_hscale(
        &self,
        element_i: Element,
        element_j: Element,
        shell_i: usize,
        shell_j: usize,
    ) -> f64 {
        let type_i = self
            .element_map
            .iter()
            .position(|&e| e == element_i)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element_i.atomic_number()
                )
            });
        let type_j = self
            .element_map
            .iter()
            .position(|&e| e == element_j)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element_j.atomic_number()
                )
            });
        self.get_hscale(type_i, type_j, shell_i, shell_j) as f64
    }

    fn get_shpoly(&self, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element.atomic_number()
                )
            });
        self.get_shpoly(element_type, shell) as f64
    }

    fn get_reference_occ(&self, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element.atomic_number()
                )
            });
        self.get_reference_occ(element_type, shell) as f64
    }

    fn get_diat_scale(&self, element_i: Element, element_j: Element, bond_type: BondType) -> f64 {
        let type_i = self
            .element_map
            .iter()
            .position(|&e| e == element_i)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element_i.atomic_number()
                )
            });
        let type_j = self
            .element_map
            .iter()
            .position(|&e| e == element_j)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element_j.atomic_number()
                )
            });
        self.get_diatomic_scale(type_i, type_j, bond_type) as f64
    }
}

#[cfg(test)]
#[path = "test_hamiltonian.rs"]
mod test_hamiltonian;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scf::dense_fock::{DenseFockContribution, DenseFockInput};
    use crate::scf::fock::{
        apply_prepared_density_dependent_potential_from_scratch_integrals,
        prepare_shell_potential_for_fock,
    };
    use crate::scf::geometry::build_integral_bundle_for_structure;
    use crate::scf::potential::{Potential, ScfPotentialScratch};
    use crate::xtb::gfn2::Gfn2Parameters;
    use crate::xtb::qvszp::{gxtb_qvszp_basis_table, QvszpBasisTable};
    use mctc::data::atomic_radius;
    use mctc::io::{read_structure, CoordinateUnit, Element, Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};
    use ndarray::{array, Array1, Array2, ArrayView1, ArrayView2};
    use std::fs;
    use std::path::{Path, PathBuf};

    /// Pins the two invariants the s/p/d forward kernel's index narrowing relies
    /// on: no Cartesian exponent component of an angular-`L` shell exceeds `L`
    /// (so the moment-cube clamp never fires), and no s/p/d Cartesian block offset
    /// reaches the block capacity (so [`h0_forward_cart_index`] never fires).
    #[test]
    fn test_h0_forward_index_clamps_are_no_ops() {
        for (angular, &cart_count) in MLAO.iter().enumerate().take(3) {
            for cart in 0..cart_count {
                let idx = cart + LMAP[angular];
                let exponents = [LX[0][idx], LX[1][idx], LX[2][idx]];
                assert_eq!(
                    exponents[0] + exponents[1] + exponents[2],
                    angular,
                    "angular={angular} cart={cart} exponents={exponents:?}"
                );
                for &component in &exponents {
                    assert!(
                        component < H0_FORWARD_ONE_DIM_CACHE_ANGULAR,
                        "angular={angular} cart={cart} component={component}"
                    );
                }
            }
        }

        for (lj, &cart_rows) in MLAO.iter().enumerate().take(3) {
            for (li, &cart_cols) in MLAO.iter().enumerate().take(3) {
                assert!(cart_rows <= H0_FORWARD_MAX_CART_ROWS);
                assert!(cart_cols <= H0_FORWARD_MAX_CART_ROWS);
                for mlj in 0..cart_rows {
                    for mli in 0..cart_cols {
                        let flat = mlj * cart_cols + mli;
                        assert!(
                            flat < H0_FORWARD_MAX_CART_BLOCK,
                            "lj={lj} li={li} mlj={mlj} mli={mli} flat={flat}"
                        );
                        assert_eq!(h0_forward_cart_index(flat), flat);
                    }
                }
            }
        }
    }

    fn zeroed_test_multipole_block(span: AoShellBlockSpan) -> (SparseMultipoleBlock, Vec<Real>) {
        let mut values = Vec::new();
        let block = SparseMultipoleBlock::zeroed(span, &mut values);
        (block, values)
    }

    fn screening_test_cgto(exponents: &[Real]) -> Cgto {
        Cgto {
            angular: 0,
            nprim: exponents.len(),
            exponents: exponents.to_vec(),
            coefficients: vec![1.0; exponents.len()],
            gamma: 0.0,
        }
    }

    #[test]
    fn test_shell_pair_screening_respects_cutoff_boundary() {
        let cgto_i = screening_test_cgto(&[1.0, 4.0]);
        let cgto_j = screening_test_cgto(&[2.0]);
        let intcut = 10.0;

        assert!(!cgto_pair_all_primitives_screened(
            &cgto_j, &cgto_i, 15.0, intcut,
        ));
        assert!(cgto_pair_all_primitives_screened(
            &cgto_j, &cgto_i, 20.0, intcut,
        ));
    }

    #[test]
    fn test_shell_pair_screening_cutoff_matches_primitive_screening() {
        let cgto_i = screening_test_cgto(&[0.4, 1.7]);
        let cgto_j = screening_test_cgto(&[0.8, 2.1]);
        let intcut = 10.0;
        let cutoff2 = cgto_pair_screening_cutoff2(&cgto_j, &cgto_i, intcut);

        assert!(!cgto_pair_all_primitives_screened(
            &cgto_j, &cgto_i, cutoff2, intcut,
        ));
        assert!(cgto_pair_all_primitives_screened(
            &cgto_j,
            &cgto_i,
            Real::from_bits(cutoff2.to_bits() + 1),
            intcut,
        ));
    }

    #[test]
    fn test_hamiltonian_creation() {
        let structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        assert_eq!(h0.element_map.len(), 1);
        assert_eq!(h0.element_map[0], Element::Hydrogen);
        assert_eq!(h0.selfenergy.nrows(), 1);
    }

    #[test]
    fn test_global_origin_multipole_materialization_shifts_column_origin_descriptors() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.2, -0.3, 0.4), Point3::new(1.1, 0.5, -0.7)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nao = basis.nao();
        assert_eq!(nao, 2, "test assumes one s AO per hydrogen");

        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 0.21, 0.34, 1.2]).unwrap();
        let dipole = [
            Array2::from_shape_vec((2, 2), vec![0.01, 0.02, -0.03, 0.04]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![0.05, -0.06, 0.07, -0.08]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![-0.09, 0.10, 0.11, -0.12]).unwrap(),
        ];
        let quadrupole = [
            Array2::from_shape_vec((2, 2), vec![0.13, -0.14, 0.15, -0.16]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![0.17, 0.18, -0.19, -0.20]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![-0.21, 0.22, 0.23, -0.24]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![0.25, -0.26, 0.27, -0.28]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![-0.29, 0.30, 0.31, -0.32]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![0.33, -0.34, 0.35, -0.36]).unwrap(),
        ];
        let integrals = HamiltonianIntegrals::from_dense(
            &basis,
            overlap.clone(),
            dipole.clone(),
            quadrupole.clone(),
        );

        let local_dipole = integrals.materialize_dipole_dense(nao);
        let local_quadrupole = integrals.materialize_quadrupole_dense(nao);
        let (global_dipole, global_quadrupole) = integrals
            .materialize_global_origin_multipoles_dense(&basis, &structure)
            .unwrap();
        let ao_atom = h0_ao_atom_map(&basis, structure.natoms).unwrap();

        for row in 0..nao {
            for col in 0..nao {
                let atom = ao_atom[col];
                let position = structure.positions[atom];
                let r = [position.x, position.y, position.z];
                let s = overlap[[row, col]];
                let d = [
                    local_dipole[0][[row, col]],
                    local_dipole[1][[row, col]],
                    local_dipole[2][[row, col]],
                ];

                for component in 0..3 {
                    let expected = d[component] + r[component] * s;
                    assert!(
                        (global_dipole[component][[row, col]] - expected).abs() < 1.0e-12,
                        "global dipole component {component} mismatch at ({row}, {col})"
                    );
                }

                let qxx_shift = 2.0 * r[0] * d[0] + r[0] * r[0] * s;
                let qxy_shift = r[0] * d[1] + r[1] * d[0] + r[0] * r[1] * s;
                let qxz_shift = r[0] * d[2] + r[2] * d[0] + r[0] * r[2] * s;
                let qyy_shift = 2.0 * r[1] * d[1] + r[1] * r[1] * s;
                let qyz_shift = r[1] * d[2] + r[2] * d[1] + r[1] * r[2] * s;
                let qzz_shift = 2.0 * r[2] * d[2] + r[2] * r[2] * s;
                let trace_shift = 0.5 * (qxx_shift + qyy_shift + qzz_shift);
                let q_shift = [
                    1.5 * qxx_shift - trace_shift,
                    1.5 * qxy_shift,
                    1.5 * qxz_shift,
                    1.5 * qyy_shift - trace_shift,
                    1.5 * qyz_shift,
                    1.5 * qzz_shift - trace_shift,
                ];

                for component in 0..6 {
                    let expected = local_quadrupole[component][[row, col]] + q_shift[component];
                    assert!(
                        (global_quadrupole[component][[row, col]] - expected).abs() < 1.0e-12,
                        "global quadrupole component {component} mismatch at ({row}, {col})"
                    );
                }
            }
        }
    }

    #[test]
    fn test_gfn2_rad_matches_atomic_radius_table() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Oxygen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        for (type_idx, element) in h0.element_map.iter().enumerate() {
            let z = element.atomic_number() as usize;
            assert!((h0.rad[type_idx] - atomic_radius(z)).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_gfn2_basis_is_spd_only_for_h0_derivative_fast_path() {
        for z in 1..=gfn2_basis_data::MAX_ELEM {
            for shell in 0..gfn2_basis_data::NSHELL[z] {
                assert!(
                    gfn2_basis_data::ANG_SHELL[z][shell] <= 2,
                    "GFN2 shell basis exceeded direct H0 derivative support: z={z} shell={shell} l={}",
                    gfn2_basis_data::ANG_SHELL[z][shell]
                );
            }
        }
    }

    #[test]
    fn test_gfn2_shell_parameter_mapping_uses_angular_momentum() {
        // Mn has local shell order (d, s, p), i.e. l=(2,0,1).
        let structure =
            Structure::new(vec![Element::Manganese], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let params = Gfn2Parameters::default();
        let z = Element::Manganese.atomic_number() as usize;
        let type_idx = h0
            .element_map
            .iter()
            .position(|&e| e == Element::Manganese)
            .unwrap();
        let nsh = basis.nsh_id[type_idx];
        let ntyp = basis.nsh_id.len();

        for shell in 0..nsh {
            let idx = shell * ntyp + type_idx;
            let l = basis.cgtos[idx][0].angular;
            assert!((h0.kcn[[shell, type_idx]] - params.kcn[z][l]).abs() < 1.0e-12);
            assert!((h0.shpoly[[shell, type_idx]] - params.shpoly[z][l]).abs() < 1.0e-12);
            assert!((h0.refocc[[shell, type_idx]] - params.refocc[z][l]).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_gfn2_direct_static_h0_matches_legacy_parameter_tables() {
        let structure = Structure::new(
            vec![
                Element::Manganese,
                Element::Oxygen,
                Element::Lithium,
                Element::Oxygen,
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(2.1, 0.1, -0.2),
                Point3::new(-0.3, 0.4, 1.7),
                Point3::new(0.5, -0.2, -1.4),
            ],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let direct = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let params = Gfn2Parameters::default();
        let legacy = CoreHamiltonian::from_parameter_tables(
            &structure,
            &basis,
            H0ParameterTables {
                method: CoreMethod::Gfn2,
                selfenergy: &params.selfenergy,
                kcn: &params.kcn,
                kq1: &params.kq1,
                kq2: &params.kq2,
                hscale: &params.hscale,
                shpoly: &params.shpoly,
                refocc: &params.refocc,
                ksig: &params.ksig,
                kpi: &params.kpi,
                kdel: &params.kdel,
                angular_shell_values: true,
            },
        )
        .unwrap();

        assert_eq!(direct.element_map, legacy.element_map);
        assert_eq!(direct.selfenergy, legacy.selfenergy);
        assert_eq!(direct.kcn, legacy.kcn);
        assert_eq!(direct.kq1, legacy.kq1);
        assert_eq!(direct.kq2, legacy.kq2);
        assert_eq!(direct.shpoly, legacy.shpoly);
        assert_eq!(direct.shpoly2, legacy.shpoly2);
        assert_eq!(direct.shpoly4, legacy.shpoly4);
        assert_eq!(direct.refocc, legacy.refocc);
        assert_eq!(direct.ksig, legacy.ksig);
        assert_eq!(direct.kpi, legacy.kpi);
        assert_eq!(direct.kdel, legacy.kdel);
        assert!(direct
            .hscale
            .iter()
            .zip(legacy.hscale.iter())
            .all(|(lhs, rhs)| (lhs - rhs).abs() < 1.0e-15));
    }

    #[test]
    fn test_gxtb_h0_constructor_uses_explicit_tables_and_angular_shell_values() {
        let structure =
            Structure::new(vec![Element::Oxygen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::from_atom_cgtos(
            &structure,
            vec![vec![
                Cgto {
                    angular: 1,
                    nprim: 1,
                    exponents: vec![1.2],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![2.4],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
            ]],
        )
        .unwrap();

        let zmax = Element::Oxygen.atomic_number() as usize + 1;
        let mut selfenergy = vec![vec![]; zmax];
        let mut kcn = vec![vec![]; zmax];
        let mut kq1 = vec![vec![]; zmax];
        let mut kq2 = vec![vec![]; zmax];
        let mut hscale = vec![vec![vec![vec![0.0; 2]; 2]; zmax]; zmax];
        let mut shpoly = vec![vec![]; zmax];
        let mut shpoly2 = vec![vec![]; zmax];
        let mut shpoly4 = vec![vec![]; zmax];
        let mut refocc = vec![vec![]; zmax];
        let mut ksig = vec![vec![1.0; zmax]; zmax];
        let mut kpi = vec![vec![1.0; zmax]; zmax];
        let mut kdel = vec![vec![1.0; zmax]; zmax];
        let oxygen = Element::Oxygen.atomic_number() as usize;

        selfenergy[oxygen] = vec![-0.7, -0.3];
        kcn[oxygen] = vec![10.0, 20.0];
        kq1[oxygen] = vec![0.1, 0.2];
        kq2[oxygen] = vec![0.01, 0.02];
        shpoly[oxygen] = vec![30.0, 40.0];
        shpoly2[oxygen] = vec![50.0, 60.0];
        shpoly4[oxygen] = vec![70.0, 80.0];
        refocc[oxygen] = vec![2.0, 4.0];
        hscale[oxygen][oxygen] = vec![vec![1.0, 1.1], vec![1.2, 1.3]];
        ksig[oxygen][oxygen] = 1.4;
        kpi[oxygen][oxygen] = 1.5;
        kdel[oxygen][oxygen] = 1.6;

        let h0 = CoreHamiltonian::new_gxtb_from_tables(
            &structure,
            &basis,
            GxtbH0ParameterTables {
                selfenergy: &selfenergy,
                kcn: &kcn,
                kq1: &kq1,
                kq2: &kq2,
                hscale: &hscale,
                shpoly: &shpoly,
                shpoly2: &shpoly2,
                shpoly4: &shpoly4,
                refocc: &refocc,
                ksig: &ksig,
                kpi: &kpi,
                kdel: &kdel,
                angular_shell_values: true,
            },
        )
        .unwrap();

        assert!(h0.is_gxtb());
        assert_eq!(h0.element_map, vec![Element::Oxygen]);
        assert_eq!(h0.selfenergy[[0, 0]], -0.7);
        assert_eq!(h0.selfenergy[[1, 0]], -0.3);
        assert_eq!(h0.kcn[[0, 0]], 20.0);
        assert_eq!(h0.kcn[[1, 0]], 10.0);
        assert_eq!(h0.shpoly[[0, 0]], 40.0);
        assert_eq!(h0.shpoly[[1, 0]], 30.0);
        assert_eq!(h0.shpoly2[[0, 0]], 60.0);
        assert_eq!(h0.shpoly2[[1, 0]], 50.0);
        assert_eq!(h0.shpoly4[[0, 0]], 80.0);
        assert_eq!(h0.shpoly4[[1, 0]], 70.0);
        assert_eq!(h0.refocc[[0, 0]], 4.0);
        assert_eq!(h0.refocc[[1, 0]], 2.0);
        assert_eq!(h0.kq1[[0, 0]], 0.1);
        assert_eq!(h0.kq2[[1, 0]], 0.02);
        assert_eq!(h0.hscale[[0, 1, 0, 0]], 1.1);
        assert_eq!(h0.ksig[[0, 0]], 1.4);
        assert_eq!(h0.kpi[[0, 0]], 1.5);
        assert_eq!(h0.kdel[[0, 0]], 1.6);
    }

    #[test]
    fn test_gfn1_and_ipea1_shell_parameter_mapping_uses_shell_index() {
        let structure =
            Structure::new(vec![Element::Manganese], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::new_gfn1(&structure).unwrap();
        let z = Element::Manganese.atomic_number() as usize;

        let h0_gfn1 = CoreHamiltonian::new_gfn1(&structure, &basis).unwrap();
        let params_gfn1 = Gfn1Parameters::default();
        let type_idx = h0_gfn1
            .element_map
            .iter()
            .position(|&e| e == Element::Manganese)
            .unwrap();
        for shell in 0..basis.nsh_id[type_idx] {
            assert!((h0_gfn1.kcn[[shell, type_idx]] - params_gfn1.kcn[z][shell]).abs() < 1.0e-12);
            assert!(
                (h0_gfn1.shpoly[[shell, type_idx]] - params_gfn1.shpoly[z][shell]).abs() < 1.0e-12
            );
            assert!(
                (h0_gfn1.refocc[[shell, type_idx]] - params_gfn1.refocc[z][shell]).abs() < 1.0e-12
            );
        }

        let h0_ipea1 = CoreHamiltonian::new_ipea1(&structure, &basis).unwrap();
        let params_ipea1 = Ipea1Parameters::default();
        let type_idx = h0_ipea1
            .element_map
            .iter()
            .position(|&e| e == Element::Manganese)
            .unwrap();
        for shell in 0..basis.nsh_id[type_idx] {
            assert!((h0_ipea1.kcn[[shell, type_idx]] - params_ipea1.kcn[z][shell]).abs() < 1.0e-12);
            assert!(
                (h0_ipea1.shpoly[[shell, type_idx]] - params_ipea1.shpoly[z][shell]).abs()
                    < 1.0e-12
            );
            assert!(
                (h0_ipea1.refocc[[shell, type_idx]] - params_ipea1.refocc[z][shell]).abs()
                    < 1.0e-12
            );
        }
    }

    #[test]
    fn test_selfenergy() {
        let mut h0 =
            CoreHamiltonian::new_gfn2(&Structure::default(), &BasisSet::default()).unwrap();
        h0.selfenergy[[0, 0]] = -10.0;
        h0.element_map = vec![Element::Hydrogen];
        let h0: &dyn HamiltonianSpec = &h0;
        assert_eq!(h0.get_selfenergy(Element::Hydrogen, 0), -10.0);
    }

    #[test]
    fn test_cn_shift() {
        let mut h0 =
            CoreHamiltonian::new_gfn2(&Structure::default(), &BasisSet::default()).unwrap();
        h0.kcn[[0, 0]] = 2.5;
        h0.element_map = vec![Element::Hydrogen];
        let h0: &dyn HamiltonianSpec = &h0;
        assert_eq!(h0.get_cnshift(4.0, Element::Hydrogen, 0), 10.0);
    }

    #[test]
    fn test_charge_shift() {
        let mut h0 =
            CoreHamiltonian::new_gfn2(&Structure::default(), &BasisSet::default()).unwrap();
        h0.kq1[[0, 0]] = 1.0;
        h0.kq2[[0, 0]] = 0.5;
        h0.element_map = vec![Element::Hydrogen];
        let h0: &dyn HamiltonianSpec = &h0;
        assert_eq!(h0.get_q1shift(2.0, Element::Hydrogen, 0), 2.0);
        assert_eq!(h0.get_q2shift(2.0, Element::Hydrogen, 0), 2.0);
    }

    #[test]
    fn test_unique_elements_preserves_first_seen_order() {
        let structure = Structure::new(
            vec![
                Element::Oxygen,
                Element::Hydrogen,
                Element::Oxygen,
                Element::Carbon,
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.8, 0.0, 0.0),
                Point3::new(-0.8, 0.0, 0.0),
                Point3::new(0.0, 1.2, 0.0),
            ],
        )
        .unwrap();

        let unique = get_unique_elements(&structure);
        assert_eq!(
            unique,
            vec![Element::Oxygen, Element::Hydrogen, Element::Carbon]
        );
    }

    #[test]
    fn test_selfenergy_batch_with_derivatives() {
        let mut h0 =
            CoreHamiltonian::new_gfn2(&Structure::default(), &BasisSet::default()).unwrap();
        h0.element_map = vec![Element::Hydrogen];
        h0.selfenergy[[0, 0]] = -0.5;
        h0.kcn[[0, 0]] = 0.2;
        h0.kcn_en[[0, 0]] = 0.3;
        h0.kq1[[0, 0]] = 0.4;
        h0.kq2[[0, 0]] = 0.5;

        let mut dsedcn = vec![0.0];
        let mut dsedq = vec![0.0];
        let values = h0.get_selfenergy_batch(
            &[Element::Hydrogen],
            &[0],
            Some(&[2.0]),
            Some(&[1.5]),
            Some(&[0.1]),
            Some(&mut dsedcn),
            Some(&mut dsedq),
        );

        let expected = -0.5 - 0.2 * 2.0 - 0.3 * 2.0 * 1.5 - 0.4 * 0.1 - 0.5 * 0.1 * 0.1;
        assert!((values[0] - expected).abs() < 1e-12);
        assert!((dsedcn[0] - (-0.2 - 0.3 * 1.5)).abs() < 1e-12);
        assert!((dsedq[0] - (-0.4 - 2.0 * 0.5 * 0.1)).abs() < 1e-12);
    }

    #[test]
    fn test_selfenergy_batch_into_matches_allocating_wrapper() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Carbon],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.5, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        h0.selfenergy[[0, 0]] = -0.5;
        h0.selfenergy[[1, 1]] = -0.8;
        h0.kcn[[0, 0]] = 0.2;
        h0.kcn[[1, 1]] = 0.4;
        h0.kcn_en[[0, 0]] = 0.3;
        h0.kcn_en[[1, 1]] = 0.1;
        h0.kq1[[0, 0]] = 0.4;
        h0.kq1[[1, 1]] = 0.6;
        h0.kq2[[0, 0]] = 0.5;
        h0.kq2[[1, 1]] = 0.2;

        let elements = [Element::Hydrogen, Element::Carbon];
        let shells = [0, 1];
        let cn = [2.0, 1.5];
        let en = [1.5, 0.7];
        let q = [0.1, -0.3];

        let mut expected_dsedcn = vec![0.0; 2];
        let mut expected_dsedq = vec![0.0; 2];
        let expected = h0.get_selfenergy_batch(
            &elements,
            &shells,
            Some(&cn),
            Some(&en),
            Some(&q),
            Some(&mut expected_dsedcn),
            Some(&mut expected_dsedq),
        );

        let mut actual = vec![1.0; 2];
        let mut actual_dsedcn = vec![1.0; 2];
        let mut actual_dsedq = vec![1.0; 2];
        h0.get_selfenergy_batch_into(
            &elements,
            &shells,
            Some(&cn),
            Some(&en),
            Some(&q),
            &mut actual,
            Some(&mut actual_dsedcn),
            Some(&mut actual_dsedq),
        )
        .unwrap();

        assert_eq!(actual, expected);
        assert_eq!(actual_dsedcn, expected_dsedcn);
        assert_eq!(actual_dsedq, expected_dsedq);
    }

    #[test]
    fn test_assemble_hamiltonian_applies_selfenergy_and_distance_scaling() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nao = basis.nao();

        let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        h0.selfenergy[[0, 0]] = 1.25;
        h0.hscale[[0, 0, 0, 0]] = 1.8;
        h0.shpoly[[0, 0]] = 0.4;
        // Set radii for the test (Array1 type)
        h0.rad = Array1::from_elem(h0.ntyp, 1.0);

        let mut overlap = Array2::eye(nao);
        let ao0 = basis
            .ao2at
            .iter()
            .position(|&at| at == 0)
            .expect("atom 0 AO not found");
        let ao1 = basis
            .ao2at
            .iter()
            .position(|&at| at == 1)
            .expect("atom 1 AO not found");
        overlap[[ao0, ao1]] = 0.2;
        overlap[[ao1, ao0]] = 0.2;

        let zeros = Array2::zeros((nao, nao));
        let assembly = h0
            .assemble_hamiltonian(
                None,
                HamiltonianIntegrals::from_dense(
                    &basis,
                    overlap.clone(),
                    [zeros.clone(), zeros.clone(), zeros.clone()],
                    [
                        zeros.clone(),
                        zeros.clone(),
                        zeros.clone(),
                        zeros.clone(),
                        zeros.clone(),
                        zeros.clone(),
                    ],
                ),
                &structure,
                &basis,
            )
            .unwrap();

        let onsite_overlap_0 = overlap_cgto(
            basis.cgtos[0].first().unwrap(),
            basis.cgtos[0].first().unwrap(),
            0.0,
            &[0.0, 0.0, 0.0],
            basis.intcut,
        )[[0, 0]];
        let onsite_overlap_1 = overlap_cgto(
            basis.cgtos[0].first().unwrap(),
            basis.cgtos[0].first().unwrap(),
            0.0,
            &[0.0, 0.0, 0.0],
            basis.intcut,
        )[[0, 0]];
        assert!((assembly.hamiltonian[[ao0, ao0]] - 1.25 * onsite_overlap_0).abs() < 1e-12);
        assert!((assembly.hamiltonian[[ao1, ao1]] - 1.25 * onsite_overlap_1).abs() < 1e-12);

        // Fortran-accurate shell coupling:
        // rr = sqrt(r / (rad_i + rad_j)) = sqrt(2.0 / (1.0 + 1.0)) = 1.0
        // shpoly = (1 + 0.4*1)^2 = 1.96
        // hij = 0.5*(se_i+se_j) * hscale * shpoly = 1.25 * 1.8 * 1.96 = 4.41
        let distance = (structure.positions[0] - structure.positions[1]).norm();
        let rr = (distance / (1.0 + 1.0)).sqrt(); // rad_i = 1.0, rad_j = 1.0
        let shpoly_i = 0.4;
        let shpoly_j = 0.4;
        let shpoly = (1.0 + shpoly_i * rr) * (1.0 + shpoly_j * rr);
        let expected_hij = 0.5 * (1.25 + 1.25) * 1.8 * shpoly;
        let offdiag_overlap = overlap_cgto(
            basis.cgtos[0].first().unwrap(),
            basis.cgtos[0].first().unwrap(),
            distance * distance,
            &[distance, 0.0, 0.0],
            basis.intcut,
        )[[0, 0]];
        let expected_offdiag = expected_hij * offdiag_overlap;
        assert!((assembly.hamiltonian[[ao0, ao1]] - expected_offdiag).abs() < 1e-12);
        assert!((assembly.hamiltonian[[ao1, ao0]] - expected_offdiag).abs() < 1e-12);
    }

    #[test]
    fn test_gxtb_hamiltonian_uses_diatomic_sigma_scaled_overlap() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.7, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nao = basis.nao();

        let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        h0.method = CoreMethod::Gxtb;
        h0.selfenergy[[0, 0]] = -0.4;
        h0.hscale[[0, 0, 0, 0]] = 1.25;
        h0.shpoly[[0, 0]] = 0.0;
        h0.ksig[[0, 0]] = 2.0;
        h0.kpi[[0, 0]] = 1.0;
        h0.kdel[[0, 0]] = 1.0;
        h0.rad = Array1::from_elem(h0.ntyp, 1.0);

        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let assembly = h0
            .assemble_hamiltonian(None, integrals, &structure, &basis)
            .unwrap();

        let ao0 = basis
            .ao2at
            .iter()
            .position(|&at| at == 0)
            .expect("atom 0 AO not found");
        let ao1 = basis
            .ao2at
            .iter()
            .position(|&at| at == 1)
            .expect("atom 1 AO not found");
        let distance = (structure.positions[0] - structure.positions[1]).norm();
        let ordinary_overlap = overlap_cgto(
            basis.cgtos[0].first().unwrap(),
            basis.cgtos[0].first().unwrap(),
            distance * distance,
            &[distance, 0.0, 0.0],
            basis.intcut,
        )[[0, 0]];
        let expected_hij = 0.5 * (-0.4 + -0.4) * 1.25;
        let expected = expected_hij * 2.0 * ordinary_overlap;

        assert_eq!(nao, 2);
        assert!((assembly.hamiltonian[[ao0, ao1]] - expected).abs() < 1.0e-12);
        assert!((assembly.hamiltonian[[ao1, ao0]] - expected).abs() < 1.0e-12);
    }

    #[test]
    fn test_gxtb_fused_h0_uses_diatomic_scaled_overlap_like_binary_path() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.7, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        h0.method = CoreMethod::Gxtb;
        h0.selfenergy[[0, 0]] = -0.4;
        h0.hscale[[0, 0, 0, 0]] = 1.25;
        h0.shpoly[[0, 0]] = 0.0;
        h0.shpoly2[[0, 0]] = 0.0;
        h0.shpoly4[[0, 0]] = 0.0;
        h0.ksig[[0, 0]] = 2.0;
        h0.kpi[[0, 0]] = 1.0;
        h0.kdel[[0, 0]] = 1.0;
        h0.rad = Array1::from_elem(h0.ntyp, 1.0);

        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let assembled = h0
            .assemble_hamiltonian(None, integrals, &structure, &basis)
            .unwrap()
            .hamiltonian;
        let fused = h0
            .build_h0_dense_reference(&structure, &basis, None)
            .unwrap()
            .hamiltonian;

        let max_diff = assembled
            .iter()
            .zip(fused.iter())
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .fold(0.0, Real::max);

        assert!(
            max_diff < 1.0e-12,
            "g-xTB fused H0 must use the same diatomic-frame scaled overlap as get_hamiltonian; max diff={max_diff:.16e}"
        );
    }

    #[test]
    fn test_gxtb_hamiltonian_uses_linear_shell_polynomial_distance() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        h0.method = CoreMethod::Gxtb;
        h0.selfenergy[[0, 0]] = -0.3;
        h0.hscale[[0, 0, 0, 0]] = 1.1;
        h0.shpoly[[0, 0]] = 0.0;
        h0.shpoly2[[0, 0]] = 0.5;
        h0.shpoly4[[0, 0]] = 0.0;
        h0.ksig[[0, 0]] = 1.0;
        h0.rad = Array1::from_elem(h0.ntyp, 2.0);

        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let assembly = h0
            .assemble_hamiltonian(None, integrals, &structure, &basis)
            .unwrap();

        let ao0 = basis
            .ao2at
            .iter()
            .position(|&at| at == 0)
            .expect("atom 0 AO not found");
        let ao1 = basis
            .ao2at
            .iter()
            .position(|&at| at == 1)
            .expect("atom 1 AO not found");
        let distance = (structure.positions[0] - structure.positions[1]).norm();
        let ordinary_overlap = overlap_cgto(
            basis.cgtos[0].first().unwrap(),
            basis.cgtos[0].first().unwrap(),
            distance * distance,
            &[distance, 0.0, 0.0],
            basis.intcut,
        )[[0, 0]];
        let shell_polynomial = 1.0 + 0.5 * distance / (2.0 + 2.0);
        let expected_hij = -0.3 * 1.1 * shell_polynomial * shell_polynomial;
        let expected = expected_hij * ordinary_overlap;

        assert!((assembly.hamiltonian[[ao0, ao1]] - expected).abs() < 1.0e-12);
        assert!((assembly.hamiltonian[[ao1, ao0]] - expected).abs() < 1.0e-12);
    }

    #[test]
    fn test_gxtb_h0_paper_linear_mode_uses_recovered_shpoly2_source() {
        let mut h0 =
            CoreHamiltonian::new_gfn2(&Structure::default(), &BasisSet::default()).unwrap();
        h0.method = CoreMethod::Gxtb;
        h0.ntyp = 1;
        h0.mshell = 1;
        h0.shpoly = Array2::from_elem((1, 1), 100.0);
        h0.shpoly2 = Array2::from_elem((1, 1), 0.5);
        h0.shpoly4 = Array2::from_elem((1, 1), 7.0);

        let value = h0.paper_linear_shell_polynomial_value(0, 0, 2.0);
        let derivative = h0.paper_linear_shell_polynomial_radial_derivative(0, 0, 17.0);

        assert!((value - 2.0).abs() < 1.0e-14);
        assert!((derivative - 8.5).abs() < 1.0e-14);
    }

    #[test]
    fn test_gxtb_h0_default_shell_polynomial_uses_recovered_generic_binary_slots() {
        let mut h0 =
            CoreHamiltonian::new_gfn2(&Structure::default(), &BasisSet::default()).unwrap();
        h0.method = CoreMethod::Gxtb;
        h0.ntyp = 1;
        h0.mshell = 1;
        h0.shpoly = Array2::from_elem((1, 1), 0.25);
        h0.shpoly2 = Array2::from_elem((1, 1), 0.5);
        h0.shpoly4 = Array2::from_elem((1, 1), 0.125);

        let value = h0.shell_polynomial_value(0, 0, 4.0, 2.0, 3.0);
        let derivative = h0.shell_polynomial_radial_derivative(0, 0, 11.0, 13.0, 17.0);

        let expected_value = 1.0 + 0.25 * 4.0 + 0.5 * 2.0 + 0.125 * 3.0;
        let expected_derivative = 0.25 * 11.0 + 0.5 * 13.0 + 0.125 * 17.0;

        assert!(
            (value - expected_value).abs() < 1.0e-14,
            "default g-xTB H0 shell polynomial must consume the recovered sqrt, linear, and quadratic binary slots"
        );
        assert!(
            (derivative - expected_derivative).abs() < 1.0e-14,
            "default g-xTB H0 shell-polynomial derivative must consume the same recovered binary slots"
        );
    }

    #[test]
    fn test_gxtb_hamiltonian_uses_quadratic_shell_polynomial_slot() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.0, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        h0.method = CoreMethod::Gxtb;
        h0.selfenergy[[0, 0]] = -0.3;
        h0.hscale[[0, 0, 0, 0]] = 1.1;
        h0.shpoly[[0, 0]] = 0.0;
        h0.shpoly2[[0, 0]] = 0.0;
        h0.shpoly4[[0, 0]] = 0.25;
        h0.ksig[[0, 0]] = 1.0;
        h0.rad = Array1::from_elem(h0.ntyp, 2.0);

        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let assembly = h0
            .assemble_hamiltonian(None, integrals, &structure, &basis)
            .unwrap();

        let ao0 = basis
            .ao2at
            .iter()
            .position(|&at| at == 0)
            .expect("atom 0 AO not found");
        let ao1 = basis
            .ao2at
            .iter()
            .position(|&at| at == 1)
            .expect("atom 1 AO not found");
        let distance = (structure.positions[0] - structure.positions[1]).norm();
        let ordinary_overlap = overlap_cgto(
            basis.cgtos[0].first().unwrap(),
            basis.cgtos[0].first().unwrap(),
            distance * distance,
            &[distance, 0.0, 0.0],
            basis.intcut,
        )[[0, 0]];
        let rad_sum = 2.0 + 2.0;
        let shell_polynomial = 1.0 + 0.25 * distance * distance / rad_sum;
        let expected_hij = -0.3 * 1.1 * shell_polynomial * shell_polynomial;
        let expected = expected_hij * ordinary_overlap;

        assert!((assembly.hamiltonian[[ao0, ao1]] - expected).abs() < 1.0e-12);
        assert!((assembly.hamiltonian[[ao1, ao0]] - expected).abs() < 1.0e-12);
    }

    #[derive(Debug, Clone)]
    struct GxtbH0SourceBlockFit {
        qeff_o: Real,
        qeff_h: Real,
        max_abs_error: Real,
        oh1: [Real; 4],
        oh2: [Real; 4],
        hh: Real,
    }

    fn workspace_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("crates/tb should be two levels below workspace root")
            .to_path_buf()
    }

    fn gxtb_h0_water_structure_bohr() -> Structure {
        Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap()
    }

    #[test]
    #[cfg(feature = "recovery-tests")]
    // Opt-in: diagnostic parity reducer for g-xTB H0 overlap_cgto output before diat_trafo
    fn diagnose_gxtb_h0_overlap_cgto_raw_outputs_against_binary() {
        let table = parse_qvszp_basis_table(
            &fs::read_to_string(workspace_root().join("ref/qvSZP/q-vSZP_basis/basisq_gxtb"))
                .expect("basisq_gxtb should be readable"),
        )
        .expect("parse real q-vSZP gxtb basis table");
        let structure = gxtb_h0_water_structure_bohr();
        let basis = table
            .gxtb_h0_basis_set(&structure, &[3.01, 0.7175, 0.7175])
            .expect("build H0-adapted q-vSZP basis");
        let oxygen_shells = basis.get_atom_shells(0);
        let hydrogen_shells = basis.get_atom_shells(1);
        let rvec_oh = [
            structure.positions[1].x - structure.positions[0].x,
            structure.positions[1].y - structure.positions[0].y,
            structure.positions[1].z - structure.positions[0].z,
        ];
        let r2_oh = rvec_oh.iter().map(|value| value * value).sum::<Real>();
        let os_hs = overlap_cgto(
            &oxygen_shells[0].cgto,
            &hydrogen_shells[0].cgto,
            r2_oh,
            &rvec_oh,
            basis.intcut,
        );
        let op_hs = overlap_cgto(
            &oxygen_shells[1].cgto,
            &hydrogen_shells[0].cgto,
            r2_oh,
            &rvec_oh,
            basis.intcut,
        );
        let rvec_hh = [
            structure.positions[1].x - structure.positions[2].x,
            structure.positions[1].y - structure.positions[2].y,
            structure.positions[1].z - structure.positions[2].z,
        ];
        let r2_hh = rvec_hh.iter().map(|value| value * value).sum::<Real>();
        let hs_hs = overlap_cgto(
            &hydrogen_shells[0].cgto,
            &basis.get_atom_shells(2)[0].cgto,
            r2_hh,
            &rvec_hh,
            basis.intcut,
        );

        println!("Rust O(s)-H(s) overlap = {:.15}", os_hs[[0, 0]]);
        println!(
            "Rust O(p)-H(s) overlap = [{:.15}, {:.15}, {:.15}]",
            op_hs[[0, 0]],
            op_hs[[1, 0]],
            op_hs[[2, 0]]
        );
        println!("Rust H(s)-H(s) overlap = {:.15}", hs_hs[[0, 0]]);

        assert!(
            (os_hs[[0, 0]] - 0.5095849069868829).abs() < 3.0e-12,
            "O(s)-H(s) H0 overlap_cgto output mismatch"
        );
        assert!(
            op_hs[[0, 0]].abs() < 3.0e-12,
            "O(p_x)-H(s) H0 overlap_cgto output mismatch"
        );
        assert!(
            (op_hs[[1, 0]] - 0.23588876067932163).abs() < 3.0e-12,
            "O(p_y)-H(s) H0 overlap_cgto output mismatch"
        );
        assert!(
            (op_hs[[2, 0]] - 0.35485100782268475).abs() < 3.0e-12,
            "O(p_z)-H(s) H0 overlap_cgto output mismatch"
        );
        assert!(
            (hs_hs[[0, 0]] - 0.22394101782707865).abs() < 3.0e-12,
            "H(s)-H(s) H0 overlap_cgto output mismatch"
        );
    }

    #[test]
    #[cfg(feature = "recovery-tests")]
    // Opt-in: q-vSZP source-table recovery audit; run with --features recovery-tests
    fn gxtb_h0_qvszp_descriptor_states_reproduce_binary_overlap_source_block() {
        let table = parse_qvszp_basis_table(
            &fs::read_to_string(workspace_root().join("ref/qvSZP/q-vSZP_basis/basisq_gxtb"))
                .expect("basisq_gxtb should be readable"),
        )
        .expect("parse real q-vSZP gxtb table");
        let structure = gxtb_h0_water_structure_bohr();
        let oxygen = table
            .gxtb_h0_element_shell_descriptors(8)
            .expect("O H0 q-vSZP descriptors");
        let hydrogen = table
            .gxtb_h0_element_shell_descriptors(1)
            .expect("H H0 q-vSZP descriptors");

        let oxygen_state = QvszpDescriptorState {
            effective_charge: -0.03702146994098871,
            normalization: 1.1824487781924267,
            normalization_derivative: 0.045465854370721,
        };
        let oxygen_p_state = QvszpDescriptorState {
            normalization: 0.6325434351211138,
            normalization_derivative: 0.03808697473148575,
            ..oxygen_state
        };
        let hydrogen_state = QvszpDescriptorState {
            effective_charge: 0.3062218254099106,
            normalization: 0.5975241203560478,
            normalization_derivative: 0.1272014444471808,
        };

        let oxygen_s = oxygen[0]
            .materialized_cgto(oxygen_state)
            .expect("materialize O(s) H0 descriptor");
        let oxygen_p = oxygen[1]
            .materialized_cgto(oxygen_p_state)
            .expect("materialize O(p) H0 descriptor");
        let hydrogen_s = hydrogen[0]
            .materialized_cgto(hydrogen_state)
            .expect("materialize H(s) H0 descriptor");

        let rvec_oh = [
            structure.positions[1].x - structure.positions[0].x,
            structure.positions[1].y - structure.positions[0].y,
            structure.positions[1].z - structure.positions[0].z,
        ];
        let r2_oh = rvec_oh.iter().map(|value| value * value).sum::<Real>();
        let os_hs = overlap_cgto(&oxygen_s, &hydrogen_s, r2_oh, &rvec_oh, 25.0);
        let op_hs = overlap_cgto(&oxygen_p, &hydrogen_s, r2_oh, &rvec_oh, 25.0);

        let rvec_hh = [
            structure.positions[1].x - structure.positions[2].x,
            structure.positions[1].y - structure.positions[2].y,
            structure.positions[1].z - structure.positions[2].z,
        ];
        let r2_hh = rvec_hh.iter().map(|value| value * value).sum::<Real>();
        let hs_hs = overlap_cgto(&hydrogen_s, &hydrogen_s, r2_hh, &rvec_hh, 25.0);

        assert!(
            (os_hs[[0, 0]] - 0.5095849069868829).abs() < 3.0e-12,
            "O(s)-H(s) binary H0 source mismatch: got {}",
            os_hs[[0, 0]]
        );
        assert!(
            op_hs[[0, 0]].abs() < 3.0e-12,
            "O(p_x)-H(s) binary H0 source mismatch: got {}",
            op_hs[[0, 0]]
        );
        assert!(
            (op_hs[[1, 0]] - 0.23588876067932163).abs() < 3.0e-12,
            "O(p_y)-H(s) binary H0 source mismatch: got {}",
            op_hs[[1, 0]]
        );
        assert!(
            (op_hs[[2, 0]] - 0.35485100782268475).abs() < 3.0e-12,
            "O(p_z)-H(s) binary H0 source mismatch: got {}",
            op_hs[[2, 0]]
        );
        assert!(
            (hs_hs[[0, 0]] - 0.22394101782707865).abs() < 3.0e-12,
            "H(s)-H(s) binary H0 source mismatch: got {}",
            hs_hs[[0, 0]]
        );
    }

    #[test]
    #[cfg(feature = "recovery-tests")]
    // Opt-in: q-vSZP source-table recovery audit; run with --features recovery-tests
    fn gxtb_h0_basis_set_reproduces_binary_overlap_source_block_from_qeff_state() {
        let table = parse_qvszp_basis_table(
            &fs::read_to_string(workspace_root().join("ref/qvSZP/q-vSZP_basis/basisq_gxtb"))
                .expect("basisq_gxtb should be readable"),
        )
        .expect("parse real q-vSZP gxtb table");
        let structure = gxtb_h0_water_structure_bohr();
        let basis = table
            .gxtb_h0_basis_set(
                &structure,
                &[-0.03702146994098871, 0.3062218254099106, 0.3062218254099106],
            )
            .expect("build H0 q-vSZP basis with probed qeff state");
        let oxygen_shells = basis.get_atom_shells(0);
        let hydrogen_shells = basis.get_atom_shells(1);

        let rvec_oh = [
            structure.positions[1].x - structure.positions[0].x,
            structure.positions[1].y - structure.positions[0].y,
            structure.positions[1].z - structure.positions[0].z,
        ];
        let r2_oh = rvec_oh.iter().map(|value| value * value).sum::<Real>();
        let os_hs = overlap_cgto(
            &oxygen_shells[0].cgto,
            &hydrogen_shells[0].cgto,
            r2_oh,
            &rvec_oh,
            basis.intcut,
        );
        let op_hs = overlap_cgto(
            &oxygen_shells[1].cgto,
            &hydrogen_shells[0].cgto,
            r2_oh,
            &rvec_oh,
            basis.intcut,
        );

        let rvec_hh = [
            structure.positions[1].x - structure.positions[2].x,
            structure.positions[1].y - structure.positions[2].y,
            structure.positions[1].z - structure.positions[2].z,
        ];
        let r2_hh = rvec_hh.iter().map(|value| value * value).sum::<Real>();
        let hs_hs = overlap_cgto(
            &hydrogen_shells[0].cgto,
            &basis.get_atom_shells(2)[0].cgto,
            r2_hh,
            &rvec_hh,
            basis.intcut,
        );

        assert!(
            (os_hs[[0, 0]] - 0.5095849069868829).abs() < 3.0e-12,
            "O(s)-H(s) binary H0 source mismatch: got {}",
            os_hs[[0, 0]]
        );
        assert!(
            op_hs[[0, 0]].abs() < 3.0e-12,
            "O(p_x)-H(s) binary H0 source mismatch: got {}",
            op_hs[[0, 0]]
        );
        assert!(
            (op_hs[[1, 0]] - 0.23588876067932163).abs() < 3.0e-12,
            "O(p_y)-H(s) binary H0 source mismatch: got {}",
            op_hs[[1, 0]]
        );
        assert!(
            (op_hs[[2, 0]] - 0.35485100782268475).abs() < 3.0e-12,
            "O(p_z)-H(s) binary H0 source mismatch: got {}",
            op_hs[[2, 0]]
        );
        assert!(
            (hs_hs[[0, 0]] - 0.22394101782707865).abs() < 3.0e-12,
            "H(s)-H(s) binary H0 source mismatch: got {}",
            hs_hs[[0, 0]]
        );
    }

    fn first_four_source_values(block: &Array2<Real>) -> [Real; 4] {
        let mut values = [0.0; 4];
        for (idx, value) in block.iter().take(4).enumerate() {
            values[idx] = *value;
        }
        values
    }

    fn gxtb_h0_source_block_fit_error(
        table: &QvszpBasisTable,
        qeff_o: Real,
        qeff_h: Real,
    ) -> Option<GxtbH0SourceBlockFit> {
        const TARGET_OH1: [Real; 4] = [
            1.3096083758802068,
            0.0,
            0.6062226186961875,
            0.9119497961231474,
        ];
        const TARGET_OH2: [Real; 4] = [
            1.3096083758802068,
            0.0,
            0.6062226186961875,
            -0.9119497961231474,
        ];
        const TARGET_HH: Real = 0.6938730506311249;

        let structure = gxtb_h0_water_structure_bohr();
        let basis = table
            .gxtb_h0_basis_set(&structure, &[qeff_o, qeff_h, qeff_h])
            .ok()?;
        let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).ok()?;

        let source_block = |iat: usize, jat: usize| -> Option<Array2<Real>> {
            let pi = structure.positions[iat];
            let pj = structure.positions[jat];
            let rvec = [pi.x - pj.x, pi.y - pj.y, pi.z - pj.z];
            let r2 = rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2];
            gxtb_diatomic_scaled_overlap_block(
                &basis,
                iat,
                jat,
                basis.atom_types[iat],
                basis.atom_types[jat],
                r2,
                &rvec,
                &h0,
            )
            .ok()
        };

        let oh1 = first_four_source_values(&source_block(0, 1)?);
        let oh2 = first_four_source_values(&source_block(0, 2)?);
        let hh = source_block(1, 2)?[[0, 0]];

        let mut max_abs_error: Real = (hh - TARGET_HH).abs();
        for idx in 0..4 {
            max_abs_error = max_abs_error.max((oh1[idx] - TARGET_OH1[idx]).abs());
            max_abs_error = max_abs_error.max((oh2[idx] - TARGET_OH2[idx]).abs());
        }

        Some(GxtbH0SourceBlockFit {
            qeff_o,
            qeff_h,
            max_abs_error,
            oh1,
            oh2,
            hh,
        })
    }

    fn update_gxtb_h0_source_block_best(
        best: &mut Option<GxtbH0SourceBlockFit>,
        candidate: GxtbH0SourceBlockFit,
    ) {
        if best
            .as_ref()
            .map(|current| candidate.max_abs_error < current.max_abs_error)
            .unwrap_or(true)
        {
            *best = Some(candidate);
        }
    }

    #[test]
    #[cfg(feature = "recovery-tests")]
    // Opt-in: diagnostic parity reducer for g-xTB H0-adapted q-vSZP source blocks
    fn diagnose_gxtb_h0_qvszp_source_blocks_against_binary() {
        let table = parse_qvszp_basis_table(
            &fs::read_to_string(workspace_root().join("ref/qvSZP/q-vSZP_basis/basisq_gxtb"))
                .expect("basisq_gxtb should be readable"),
        )
        .expect("parse real q-vSZP gxtb basis table");
        let mut best: Option<GxtbH0SourceBlockFit> = None;
        update_gxtb_h0_source_block_best(
            &mut best,
            gxtb_h0_source_block_fit_error(&table, -0.03702146994098871, 0.3062218254099106)
                .expect("probed binary H0 q-vSZP state should form a valid source block"),
        );

        for io in -160..=160 {
            let qeff_o = io as Real * 0.05;
            for ih in -160..=160 {
                let qeff_h = ih as Real * 0.05;
                if let Some(candidate) = gxtb_h0_source_block_fit_error(&table, qeff_o, qeff_h) {
                    update_gxtb_h0_source_block_best(&mut best, candidate);
                }
            }
        }

        let coarse = best
            .clone()
            .expect("coarse qeff scan should find at least one valid H0 source block");
        for io in -20..=20 {
            let qeff_o = coarse.qeff_o + io as Real * 0.0025;
            for ih in -20..=20 {
                let qeff_h = coarse.qeff_h + ih as Real * 0.0025;
                if let Some(candidate) = gxtb_h0_source_block_fit_error(&table, qeff_o, qeff_h) {
                    update_gxtb_h0_source_block_best(&mut best, candidate);
                }
            }
        }

        let best = best.expect("qeff scan should find a valid H0 source block");
        println!(
            "best H0 q-vSZP source-block fit: qeff_O={:.8}, qeff_H={:.8}, max_abs_error={:.12e}",
            best.qeff_o, best.qeff_h, best.max_abs_error
        );
        println!("  O-H1 source={:?}", best.oh1);
        println!("  O-H2 source={:?}", best.oh2);
        println!("  H-H  source={:.12e}", best.hh);

        assert!(
            best.max_abs_error < 3.0e-12,
            "current H0-adapted q-vSZP source-block lowering does not reproduce binary water source blocks; best={best:?}"
        );
    }

    fn gxtb_h0_pair_gradient_test_model(z_axis: bool) -> (Structure, BasisSet, CoreHamiltonian) {
        let h_pos = if z_axis {
            Point3::new(0.0, 0.0, 1.45)
        } else {
            Point3::new(0.62, -0.31, 1.18)
        };
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), h_pos],
        )
        .unwrap();
        let basis = BasisSet::from_atom_cgtos(
            &structure,
            vec![
                vec![
                    Cgto {
                        angular: 0,
                        nprim: 2,
                        exponents: vec![5.20, 1.15],
                        coefficients: vec![0.68, 0.42],
                        gamma: 0.0,
                    },
                    Cgto {
                        angular: 1,
                        nprim: 2,
                        exponents: vec![3.10, 0.82],
                        coefficients: vec![0.61, 0.37],
                        gamma: 0.0,
                    },
                ],
                vec![Cgto {
                    angular: 0,
                    nprim: 2,
                    exponents: vec![1.30, 0.32],
                    coefficients: vec![0.79, 0.31],
                    gamma: 0.0,
                }],
            ],
        )
        .unwrap();

        let zmax = Element::Oxygen.atomic_number() as usize + 1;
        let mut selfenergy = vec![vec![]; zmax];
        let mut kcn = vec![vec![]; zmax];
        let mut kq1 = vec![vec![]; zmax];
        let mut kq2 = vec![vec![]; zmax];
        let mut hscale = vec![vec![vec![vec![1.0; 2]; 2]; zmax]; zmax];
        let mut shpoly = vec![vec![]; zmax];
        let mut shpoly2 = vec![vec![]; zmax];
        let mut shpoly4 = vec![vec![]; zmax];
        let mut refocc = vec![vec![]; zmax];
        let mut ksig = vec![vec![1.0; zmax]; zmax];
        let mut kpi = vec![vec![1.0; zmax]; zmax];
        let mut kdel = vec![vec![1.0; zmax]; zmax];

        let o = Element::Oxygen.atomic_number() as usize;
        let h = Element::Hydrogen.atomic_number() as usize;
        selfenergy[o] = vec![-0.62, -0.27];
        selfenergy[h] = vec![-0.41];
        kcn[o] = vec![0.0, 0.0];
        kcn[h] = vec![0.0];
        kq1[o] = vec![0.0, 0.0];
        kq1[h] = vec![0.0];
        kq2[o] = vec![0.0, 0.0];
        kq2[h] = vec![0.0];
        shpoly[o] = vec![0.08, -0.03];
        shpoly[h] = vec![0.05];
        shpoly2[o] = vec![-0.02, 0.04];
        shpoly2[h] = vec![0.01];
        shpoly4[o] = vec![0.015, -0.006];
        shpoly4[h] = vec![-0.004];
        refocc[o] = vec![2.0, 4.0];
        refocc[h] = vec![1.0];

        for &za in &[o, h] {
            for &zb in &[o, h] {
                hscale[za][zb] = vec![vec![1.05, 0.91], vec![1.12, 0.83]];
                ksig[za][zb] = 1.27;
                kpi[za][zb] = 0.76;
                kdel[za][zb] = 1.03;
            }
        }

        let h0 = CoreHamiltonian::new_gxtb_from_tables(
            &structure,
            &basis,
            GxtbH0ParameterTables {
                selfenergy: &selfenergy,
                kcn: &kcn,
                kq1: &kq1,
                kq2: &kq2,
                hscale: &hscale,
                shpoly: &shpoly,
                shpoly2: &shpoly2,
                shpoly4: &shpoly4,
                refocc: &refocc,
                ksig: &ksig,
                kpi: &kpi,
                kdel: &kdel,
                angular_shell_values: true,
            },
        )
        .unwrap();

        (structure, basis, h0)
    }

    fn gxtb_scaled_overlap_block_for_structure(
        structure: &Structure,
        basis: &BasisSet,
        h0: &CoreHamiltonian,
        iat: usize,
        jat: usize,
    ) -> Array2<Real> {
        let pi = structure.positions[iat];
        let pj = structure.positions[jat];
        let rvec = [pi.x - pj.x, pi.y - pj.y, pi.z - pj.z];
        let r2 = rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2];
        let type_i = h0
            .element_map
            .iter()
            .position(|&element| element == structure.elements[iat])
            .unwrap();
        let type_j = h0
            .element_map
            .iter()
            .position(|&element| element == structure.elements[jat])
            .unwrap();
        gxtb_diatomic_scaled_overlap_block(basis, iat, jat, type_i, type_j, r2, &rvec, h0).unwrap()
    }

    fn assert_gxtb_scaled_overlap_gradient_matches_central_difference(z_axis: bool) {
        let (structure, basis, h0) = gxtb_h0_pair_gradient_test_model(z_axis);
        let iat = 1;
        let jat = 0;
        let pi = structure.positions[iat];
        let pj = structure.positions[jat];
        let rvec = [pi.x - pj.x, pi.y - pj.y, pi.z - pj.z];
        let r2 = rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2];
        let type_i = h0
            .element_map
            .iter()
            .position(|&element| element == structure.elements[iat])
            .unwrap();
        let type_j = h0
            .element_map
            .iter()
            .position(|&element| element == structure.elements[jat])
            .unwrap();

        let (reference, analytic) = gxtb_diatomic_scaled_overlap_block_with_gradient(
            &basis, iat, jat, type_i, type_j, r2, &rvec, &h0,
        )
        .unwrap();

        let step = 1.0e-5;
        let mut max_error: Real = 0.0;
        let mut max_reference: Real = 0.0;
        let mut worst = (0usize, 0usize, 0usize, 0.0, 0.0);
        for dir in 0..3 {
            let mut plus = structure.clone();
            let mut minus = structure.clone();
            plus.positions[iat][dir] += step;
            minus.positions[iat][dir] -= step;
            let plus_block = gxtb_scaled_overlap_block_for_structure(&plus, &basis, &h0, iat, jat);
            let minus_block =
                gxtb_scaled_overlap_block_for_structure(&minus, &basis, &h0, iat, jat);

            for row in 0..reference.nrows() {
                for col in 0..reference.ncols() {
                    let numerical =
                        (plus_block[[row, col]] - minus_block[[row, col]]) / (2.0 * step);
                    let exact = analytic[[dir, row, col]];
                    let error = (exact - numerical).abs();
                    if error > max_error {
                        max_error = error;
                        worst = (dir, row, col, exact, numerical);
                    }
                    max_reference = max_reference.max(numerical.abs());
                }
            }
        }

        assert!(
            max_error < 2.0e-6,
            "g-xTB diatomic-frame overlap gradient mismatch: z_axis={z_axis}, max_error={max_error:.3e}, max_reference={max_reference:.3e}, worst=(dir={}, row={}, col={}, analytic={:.12e}, numerical={:.12e})",
            worst.0,
            worst.1,
            worst.2,
            worst.3,
            worst.4,
        );
    }

    #[test]
    fn test_gxtb_h0_diatomic_scaled_overlap_gradient_matches_central_difference_hcno_pair() {
        assert_gxtb_scaled_overlap_gradient_matches_central_difference(false);
    }

    #[test]
    fn test_gxtb_h0_diatomic_scaled_overlap_gradient_handles_z_axis_singularity() {
        assert_gxtb_scaled_overlap_gradient_matches_central_difference(true);
    }

    fn gxtb_h0_test_shell_selfenergy(
        structure: &Structure,
        basis: &BasisSet,
        h0: &CoreHamiltonian,
    ) -> Vec<Real> {
        let mut values = vec![0.0; basis.nsh];
        for atom in 0..structure.natoms {
            let type_idx = h0
                .element_map
                .iter()
                .position(|&element| element == structure.elements[atom])
                .unwrap();
            let is = basis.ish_at[atom];
            for local_shell in 0..basis.nsh_at[atom] {
                values[is + local_shell] = h0.get_selfenergy(type_idx, local_shell);
            }
        }
        values
    }

    fn gxtb_h0_pulay_test_density_xmat(nao: usize) -> (Array2<Real>, Array2<Real>) {
        let mut density = Array2::zeros((nao, nao));
        let mut xmat = Array2::zeros((nao, nao));
        for row in 0..nao {
            for col in row..nao {
                let delta = if row == col { 1.0 } else { 0.0 };
                let p = 0.011 * (1 + row + 3 * col) as Real + 0.17 * delta;
                let w = -0.019 * (2 + 5 * row + col) as Real + 0.23 * delta;
                density[[row, col]] = p;
                density[[col, row]] = p;
                xmat[[row, col]] = w;
                xmat[[col, row]] = w;
            }
        }
        (density, xmat)
    }

    fn gxtb_h0_fixed_basis_lagrangian_scalar(
        structure: &Structure,
        basis: &BasisSet,
        h0: &CoreHamiltonian,
        shell_selfenergy: &[Real],
        density: &Array2<Real>,
        xmat: &Array2<Real>,
    ) -> Real {
        let assembly = h0
            .build_h0_dense_reference_impl(
                structure,
                basis,
                Some(shell_selfenergy),
                None,
                None,
                true,
                None,
                None,
            )
            .expect("assemble displaced g-xTB H0/S block");
        let mut value = 0.0;
        for row in 0..basis.nao {
            for col in 0..basis.nao {
                value += density[[row, col]] * assembly.hamiltonian[[row, col]];
                value -= xmat[[row, col]] * assembly.overlap[[row, col]];
            }
        }
        value
    }

    #[test]
    fn test_gxtb_h0_pulay_lagrangian_uses_raw_overlap_derivative() {
        let (structure, basis, h0) = gxtb_h0_pair_gradient_test_model(false);
        let shell_selfenergy = gxtb_h0_test_shell_selfenergy(&structure, &basis, &h0);
        let dsedcn = vec![0.0; basis.nsh];
        let (density, xmat) = gxtb_h0_pulay_test_density_xmat(basis.nao);
        let spin_inputs = HamiltonianSpinInputs::restricted(&density, &xmat);
        let potential = Potential::new(&structure, &basis, 1, false);
        let potential_view = FinalizedScfPotential::from_owned(&potential);
        let context = build_hamiltonian_derivative_context_with_cutoff(
            &structure,
            &basis,
            basis.realspace_cutoff(None),
        )
        .expect("build H0 derivative context");

        let mut gradient = Array2::zeros((structure.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        let mut d_edcn = Array1::zeros(structure.natoms);
        let mut workspace = HamiltonianGradientWorkspace::default();
        h0.get_hamiltonian_gradient_into(
            &structure,
            &context,
            &basis,
            &spin_inputs,
            &potential_view,
            &shell_selfenergy,
            &dsedcn,
            &mut d_edcn,
            &mut gradient,
            &mut sigma,
            &mut workspace,
        )
        .expect("evaluate analytical H0/Pulay gradient");

        let step = 1.0e-5;
        let mut max_error: Real = 0.0;
        let mut max_reference: Real = 0.0;
        for atom in 0..structure.natoms {
            for cart in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                plus.positions[atom][cart] += step;
                minus.positions[atom][cart] -= step;
                let eplus = gxtb_h0_fixed_basis_lagrangian_scalar(
                    &plus,
                    &basis,
                    &h0,
                    &shell_selfenergy,
                    &density,
                    &xmat,
                );
                let eminus = gxtb_h0_fixed_basis_lagrangian_scalar(
                    &minus,
                    &basis,
                    &h0,
                    &shell_selfenergy,
                    &density,
                    &xmat,
                );
                let numerical = (eplus - eminus) / (2.0 * step);
                let analytic = gradient[[atom, cart]];
                max_error = max_error.max((analytic - numerical).abs());
                max_reference = max_reference.max(numerical.abs());
            }
        }

        assert!(
            max_error < 1.0e-6,
            "g-xTB H0/Pulay Lagrangian mismatch: max_error={max_error:.3e}, max_reference={max_reference:.3e}, gradient={gradient:?}"
        );
    }

    #[test]
    fn test_hamiltonian_derivative_context_preserves_column_lattice_vectors() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.1, 0.0, 0.0)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(2.0, 0.5, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0)),
            PeriodicBoundary::Bulk,
        );

        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let ctx =
            build_hamiltonian_derivative_context_with_cutoff(&structure, &basis, 2.2).unwrap();
        let mut has_pos_a = false;
        let mut has_neg_a = false;
        let mut has_wrong_a = false;
        for &pair in ctx.atom_pairs_for_atom(1) {
            let (_jat, [vx, vy, vz]) = ctx.atom_pair_vector(&structure, 1, pair);
            has_pos_a |= (vx - 2.1).abs() < 1.0e-12 && vy.abs() < 1.0e-12 && vz.abs() < 1.0e-12;
            has_neg_a |= (vx + 1.9).abs() < 1.0e-12 && vy.abs() < 1.0e-12 && vz.abs() < 1.0e-12;
            has_wrong_a |=
                (vx + 1.9).abs() < 1.0e-12 && (vy + 0.5).abs() < 1.0e-12 && vz.abs() < 1.0e-12;
        }
        assert!(has_pos_a);
        assert!(has_neg_a);
        assert!(!has_wrong_a);
    }

    #[test]
    fn released_qvszp_h0_adjoint_matches_per_atom_matrix_replay() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.7, 0.2, -0.1)],
        )
        .unwrap();
        let effective_charges = [0.17, -0.09];
        let table = gxtb_qvszp_basis_table();
        let basis = table
            .gxtb_h0_basis_set(&structure, &effective_charges)
            .unwrap();
        let derivative_cgtos = (0..structure.natoms)
            .map(|atom| {
                table
                    .gxtb_h0_element_shell_descriptors(1)
                    .unwrap()
                    .iter()
                    .map(|descriptor| {
                        let state = descriptor
                            .normalization_state(effective_charges[atom])
                            .unwrap();
                        Cgto {
                            angular: descriptor.angular,
                            nprim: descriptor.primitives.len(),
                            exponents: descriptor
                                .primitives
                                .iter()
                                .map(|primitive| primitive.exponent)
                                .collect(),
                            coefficients: descriptor
                                .materialized_coefficient_derivatives(state)
                                .unwrap()
                                .to_vec(),
                            gamma: 0.0,
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).unwrap();
        let shell_selfenergy = (0..basis.nsh)
            .map(|shell| {
                let atom = basis.sh2at[shell];
                h0.get_selfenergy(basis.atom_types[atom], shell - basis.ish_at[atom])
            })
            .collect::<Vec<_>>();
        let density = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
            ((row + col + 3) as Real).sin() * 0.07
        });
        let expected = Array1::from_iter((0..structure.natoms).map(|atom| {
            let derivative = gxtb_h0_qvszp_released_offsite_basis_derivative_hamiltonian(
                &h0,
                &structure,
                &basis,
                &shell_selfenergy,
                atom,
                &derivative_cgtos,
            )
            .unwrap();
            density
                .iter()
                .zip(derivative.iter())
                .map(|(density, derivative)| density * derivative)
                .sum::<Real>()
        }));

        let actual = gxtb_h0_qvszp_released_offsite_basis_derivative_adjoint(
            &h0,
            &structure,
            &basis,
            &shell_selfenergy,
            &derivative_cgtos,
            density.view(),
        )
        .unwrap();

        let context = build_hamiltonian_derivative_context_with_cutoff(
            &structure,
            &basis,
            basis.realspace_cutoff(None),
        )
        .unwrap();
        let xmat = Array2::zeros((basis.nao, basis.nao));
        let spin_inputs = HamiltonianSpinInputs::restricted(&density, &xmat);
        let potential = Potential::new(&structure, &basis, 1, false);
        let potential = FinalizedScfPotential::from_owned(&potential);
        let dsedcn = vec![0.0; basis.nsh];
        let mut fused = Array1::zeros(structure.natoms);
        let mut gradient = Array2::zeros((structure.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        let mut d_edcn = Array1::zeros(structure.natoms);
        let mut workspace = HamiltonianGradientWorkspace::default();
        h0.get_gxtb_hamiltonian_gradient_and_qvszp_adjoint_into_dual_basis(
            &structure,
            &context,
            &basis,
            &basis,
            &spin_inputs,
            &potential,
            &shell_selfenergy,
            &dsedcn,
            &derivative_cgtos,
            &mut fused,
            &mut d_edcn,
            &mut gradient,
            &mut sigma,
            &mut workspace,
        )
        .unwrap();

        for atom in 0..structure.natoms {
            assert!(
                (actual[atom] - expected[atom]).abs() <= 1.0e-14,
                "atom {atom}: direct={} matrix={}",
                actual[atom],
                expected[atom]
            );
            assert!(
                (fused[atom] - actual[atom]).abs() <= 1.0e-14,
                "atom {atom}: fused={} direct={}",
                fused[atom],
                actual[atom]
            );
        }
    }

    #[test]
    fn o12_3c_10c_periodic_context_retains_same_atom_images_for_complete_adjoint() {
        let structure = Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)])
            .unwrap()
            .with_lattice(
                Lattice::new(Matrix3::new(2.4, 0.0, 0.0, 0.0, 2.6, 0.0, 0.0, 0.0, 2.8)),
                PeriodicBoundary::Bulk,
            );
        let table = gxtb_qvszp_basis_table();
        let effective_charge = 0.17;
        let basis = table
            .gxtb_h0_basis_set(&structure, &[effective_charge])
            .unwrap();
        let descriptors = table.gxtb_h0_element_shell_descriptors(1).unwrap();
        let derivative_cgtos = vec![descriptors
            .iter()
            .map(|descriptor| {
                let state = descriptor.normalization_state(effective_charge).unwrap();
                Cgto {
                    angular: descriptor.angular,
                    nprim: descriptor.primitives.len(),
                    exponents: descriptor
                        .primitives
                        .iter()
                        .map(|primitive| primitive.exponent)
                        .collect(),
                    coefficients: descriptor
                        .materialized_coefficient_derivatives(state)
                        .unwrap()
                        .to_vec(),
                    gamma: 0.0,
                }
            })
            .collect::<Vec<_>>()];
        let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).unwrap();
        let shell_selfenergy = (0..basis.nsh_at[0])
            .map(|shell| h0.get_selfenergy(basis.atom_types[0], shell))
            .collect::<Vec<_>>();

        let context =
            build_hamiltonian_derivative_context_with_cutoff(&structure, &basis, 4.0).unwrap();
        assert!(
            !context.atom_pairs_for_atom(0).is_empty(),
            "the shared periodic traversal must retain nonzero same-atom images"
        );
        assert!(context
            .atom_pairs_for_atom(0)
            .iter()
            .all(|pair| pair.iat == 0 && pair.jat == 0 && !pair.is_central_self()));

        let released = gxtb_h0_qvszp_released_offsite_basis_derivative_hamiltonian(
            &h0,
            &structure,
            &basis,
            &shell_selfenergy,
            0,
            &derivative_cgtos,
        )
        .unwrap();
        let complete = gxtb_h0_qvszp_basis_derivative_hamiltonian(
            &h0,
            &structure,
            &basis,
            &shell_selfenergy,
            0,
            &derivative_cgtos,
        )
        .unwrap();
        assert!(released.iter().all(|value| value.abs() <= 1.0e-15));
        assert!(
            complete.iter().any(|value| value.abs() > 1.0e-8),
            "fixture must be non-vacuous and distinguish the mathematical same-atom response"
        );
    }

    #[test]
    fn test_hamiltonian_derivative_context_atom_pairs_are_exactly_sized() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.6, 0.0, 0.0),
                Point3::new(0.0, 0.7, 0.0),
            ],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let ctx =
            build_hamiltonian_derivative_context_with_cutoff(&structure, &basis, 2.0).unwrap();

        assert_eq!(ctx.atom_pairs.len(), 3);
        assert_eq!(ctx.atom_pairs.capacity(), ctx.atom_pairs.len());
    }

    #[test]
    fn test_hamiltonian_derivative_context_uses_canonical_periodic_pair_records() {
        assert!(
            std::mem::size_of::<PeriodicPair>() <= 48,
            "canonical periodic-pair records should retain integer image and multiplicity without Cartesian vectors"
        );
        let pair = PeriodicPair {
            iat: 3,
            jat: 1,
            translation_index: 17,
            image: [-1, 2, 0],
            multiplicity: 2.0,
        };
        assert_eq!(pair.iat, 3);
        assert_eq!(pair.jat, 1);
        assert_eq!(pair.translation_index, 17);
        assert_eq!(pair.image, [-1, 2, 0]);
        assert_eq!(pair.multiplicity, 2.0);
    }

    #[test]
    fn test_fused_h0_uses_direct_lattice_point_array_without_vec_translation_copy() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.7, 0.1, 0.0)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(2.0, 0.5, 0.0, 0.0, 2.2, 0.0, 0.0, 0.0, 2.4)),
            PeriodicBoundary::Bulk,
        );
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        crate::cutoff::reset_lattice_translations_for_cutoff_call_count();
        h0.build_integrals_and_hamiltonian_fused(&structure, &basis, None)
            .unwrap();

        assert_eq!(
            crate::cutoff::lattice_translations_for_cutoff_call_count(),
            0,
            "fused H0 should consume the lattice point matrix directly instead of copying through Vec<[Real; 3]>"
        );
    }

    #[test]
    fn test_hamiltonian_derivative_context_keeps_only_traversal_storage() {
        assert!(
            std::mem::size_of::<HamiltonianDerivativeContext>() <= 160,
            "HamiltonianDerivativeContext should not retain bulky translation/adjacency storage"
        );
    }

    #[test]
    fn test_hamiltonian_gradient_into_matches_wrapper() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.9, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let context = build_hamiltonian_derivative_context_with_cutoff(
            &structure,
            &basis,
            basis.realspace_cutoff(None),
        )
        .unwrap();
        let mut density = Array2::zeros((basis.nao, basis.nao));
        let mut xmat = Array2::zeros((basis.nao, basis.nao));
        density[[0, 0]] = 1.0;
        density[[0, 1]] = 0.25;
        density[[1, 0]] = 0.25;
        xmat[[0, 0]] = 0.5;
        let spin_inputs = HamiltonianSpinInputs::restricted(&density, &xmat);
        let potential = Potential::new(&structure, &basis, 1, false);
        let shell_selfenergy = vec![0.0; basis.nsh];
        let dsedcn = vec![0.0; basis.nsh];

        let mut wrapper_workspace = HamiltonianGradientWorkspace::default();
        let potential_view = FinalizedScfPotential::from_owned(&potential);
        let wrapper = h0
            .get_hamiltonian_gradient(
                &structure,
                &context,
                &basis,
                &spin_inputs,
                &potential_view,
                &shell_selfenergy,
                &dsedcn,
                &mut wrapper_workspace,
            )
            .unwrap();

        let mut gradient = Array2::zeros((structure.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        let mut d_edcn = Array1::zeros(structure.natoms);
        let mut into_workspace = HamiltonianGradientWorkspace::default();
        h0.get_hamiltonian_gradient_into(
            &structure,
            &context,
            &basis,
            &spin_inputs,
            &potential_view,
            &shell_selfenergy,
            &dsedcn,
            &mut d_edcn,
            &mut gradient,
            &mut sigma,
            &mut into_workspace,
        )
        .unwrap();

        assert_eq!(gradient, wrapper.gradient);
        assert_eq!(sigma, wrapper.sigma);
        assert_eq!(d_edcn, wrapper.d_edcn);
    }

    #[test]
    fn test_hamiltonian_gradient_into_matches_wrapper_uhf() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.9, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let context = build_hamiltonian_derivative_context_with_cutoff(
            &structure,
            &basis,
            basis.realspace_cutoff(None),
        )
        .unwrap();
        let mut charge_density = Array2::zeros((basis.nao, basis.nao));
        let mut magnet_density = Array2::zeros((basis.nao, basis.nao));
        let mut xmat = Array2::zeros((basis.nao, basis.nao));
        charge_density[[0, 0]] = 1.0;
        charge_density[[0, 1]] = 0.25;
        charge_density[[1, 0]] = 0.25;
        magnet_density[[0, 0]] = 0.15;
        magnet_density[[0, 1]] = -0.05;
        magnet_density[[1, 0]] = -0.05;
        xmat[[0, 0]] = 0.5;
        let spin_inputs =
            HamiltonianSpinInputs::unrestricted(&charge_density, &magnet_density, &xmat);
        let potential = Potential::new(&structure, &basis, 2, false);
        let shell_selfenergy = vec![0.0; basis.nsh];
        let dsedcn = vec![0.0; basis.nsh];

        let mut wrapper_workspace = HamiltonianGradientWorkspace::default();
        let potential_view = FinalizedScfPotential::from_owned(&potential);
        let wrapper = h0
            .get_hamiltonian_gradient(
                &structure,
                &context,
                &basis,
                &spin_inputs,
                &potential_view,
                &shell_selfenergy,
                &dsedcn,
                &mut wrapper_workspace,
            )
            .unwrap();

        let mut gradient = Array2::zeros((structure.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        let mut d_edcn = Array1::zeros(structure.natoms);
        let mut into_workspace = HamiltonianGradientWorkspace::default();
        h0.get_hamiltonian_gradient_into(
            &structure,
            &context,
            &basis,
            &spin_inputs,
            &potential_view,
            &shell_selfenergy,
            &dsedcn,
            &mut d_edcn,
            &mut gradient,
            &mut sigma,
            &mut into_workspace,
        )
        .unwrap();

        assert_eq!(gradient, wrapper.gradient);
        assert_eq!(sigma, wrapper.sigma);
        assert_eq!(d_edcn, wrapper.d_edcn);
    }

    #[test]
    fn test_factorized_uhf_spin_contraction_combines_density_and_overlap_force() {
        let alpha = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let beta = Array2::from_shape_vec((2, 2), vec![0.25, 0.5, 0.75, 1.0]).unwrap();
        let spin = H0UnrestrictedSpinContraction {
            charge_density: HamiltonianMatrixInput::sum(&alpha, &beta),
            magnet_density: HamiltonianMatrixInput::difference(&alpha, &beta),
            vao_charge: &[0.2, -0.3],
            vao_magnet: &[0.5, 0.7],
        };

        let (charge_density, overlap_force) = spin.density_and_overlap_force_at(1, 0);

        let expected_charge = alpha[[1, 0]] + beta[[1, 0]];
        let expected_magnet = alpha[[1, 0]] - beta[[1, 0]];
        let expected_force = -expected_charge * (0.2 - 0.3) - expected_magnet * (0.5 + 0.7);
        assert!((charge_density - expected_charge).abs() < 1.0e-12);
        assert!((overlap_force - expected_force).abs() < 1.0e-12);
    }

    #[test]
    fn composite_matrix_input_adds_an_adjoint_without_materialization() {
        let alpha = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let beta = Array2::from_shape_vec((2, 2), vec![0.25, 0.5, 0.75, 1.0]).unwrap();
        let adjoint = Array2::from_shape_vec((2, 2), vec![-0.5, 0.2, 0.3, -0.4]).unwrap();

        let input = HamiltonianMatrixInput::sum(&alpha, &beta).plus(&adjoint);

        for row in 0..2 {
            for col in 0..2 {
                assert_eq!(
                    input.value(row, col),
                    alpha[[row, col]] + beta[[row, col]] + adjoint[[row, col]]
                );
            }
        }
    }

    #[test]
    fn test_fused_h0_forward_transform_matches_component_transform_for_spd_pairs() {
        for lj in 0..=2 {
            for li in 0..=2 {
                let rows = MSAO[lj];
                let cols = MSAO[li];
                let cart_rows = MLAO[lj];
                let cart_cols = MLAO[li];
                let mut cart = [[0.0; H0_FORWARD_MAX_CART_BLOCK]; H0_FORWARD_MULTIPOLE_COMPONENTS];
                for (component, block) in cart.iter_mut().enumerate() {
                    for row in 0..cart_rows {
                        for col in 0..cart_cols {
                            let idx = row * cart_cols + col;
                            block[idx] = 0.125 * (component as Real + 1.0) + 0.25 * row as Real
                                - 0.375 * col as Real;
                        }
                    }
                }

                let mut expected =
                    [[0.0; H0_FORWARD_MAX_SPH_BLOCK]; H0_FORWARD_MULTIPOLE_COMPONENTS];
                for component in 0..H0_FORWARD_MULTIPOLE_COMPONENTS {
                    h0_forward_transform0_into(lj, li, &cart[component], &mut expected[component]);
                }

                let mut actual = [[0.0; H0_FORWARD_MAX_SPH_BLOCK]; H0_FORWARD_MULTIPOLE_COMPONENTS];
                let mut row_terms = [H0ForwardTrafoTerms::default(); 5];
                let mut col_terms = [H0ForwardTrafoTerms::default(); 5];
                let direct_copy = lj <= 1 && li <= 1;
                if !direct_copy {
                    h0_forward_fill_shell_trafo_terms(lj, rows, &mut row_terms);
                    h0_forward_fill_shell_trafo_terms(li, cols, &mut col_terms);
                }
                let mut values = [0.0; H0_FORWARD_MULTIPOLE_COMPONENTS];
                for row in 0..rows {
                    for col in 0..cols {
                        let out = row * cols + col;
                        if direct_copy {
                            let src = row * cart_cols + col;
                            for component in 0..H0_FORWARD_MULTIPOLE_COMPONENTS {
                                actual[component][out] = cart[component][src];
                            }
                        } else {
                            h0_forward_transform_cart_block_values(
                                cart_cols,
                                &row_terms[row],
                                &col_terms[col],
                                &cart,
                                &mut values,
                            );
                            for component in 0..H0_FORWARD_MULTIPOLE_COMPONENTS {
                                actual[component][out] = values[component];
                            }
                        }
                    }
                }

                for component in 0..H0_FORWARD_MULTIPOLE_COMPONENTS {
                    for idx in 0..rows * cols {
                        assert!(
                            (actual[component][idx] - expected[component][idx]).abs() < 1.0e-12,
                            "component={component} li={li} lj={lj} idx={idx}: actual={} expected={}",
                            actual[component][idx],
                            expected[component][idx]
                        );
                    }
                    for idx in rows * cols..H0_FORWARD_MAX_SPH_BLOCK {
                        assert_eq!(actual[component][idx], 0.0);
                    }
                }
            }
        }
    }

    #[test]
    fn test_fused_geometry_builder_matches_legacy_nonperiodic_path() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let legacy_integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let legacy_h0 = h0
            .assemble_hamiltonian_with_shell_selfenergy_ref(
                None,
                &legacy_integrals,
                &structure,
                &basis,
                None,
            )
            .unwrap()
            .hamiltonian;

        let (fused_integrals, fused_h0) = h0
            .build_integrals_and_hamiltonian_fused(&structure, &basis, None)
            .unwrap();
        let legacy_dipole = legacy_integrals.materialize_dipole_dense(basis.nao());
        let fused_dipole = fused_integrals.materialize_dipole_dense(basis.nao());
        let legacy_quadrupole = legacy_integrals.materialize_quadrupole_dense(basis.nao());
        let fused_quadrupole = fused_integrals.materialize_quadrupole_dense(basis.nao());

        let max_abs_diff = |a: &Array2<Real>, b: &Array2<Real>| -> Real {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, Real::max)
        };

        assert!(max_abs_diff(&legacy_integrals.overlap, &fused_integrals.overlap) < 1.0e-10);
        for k in 0..3 {
            assert!(max_abs_diff(&legacy_dipole[k], &fused_dipole[k]) < 1.0e-10);
        }
        for k in 0..6 {
            assert!(max_abs_diff(&legacy_quadrupole[k], &fused_quadrupole[k]) < 1.0e-10);
        }
        assert!(max_abs_diff(&legacy_h0, &fused_h0) < 1.0e-10);
    }

    #[test]
    fn test_fused_geometry_builder_matches_legacy_tio2_periodic_path() {
        let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/TiO2_rutile.poscar");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let legacy_integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let legacy_h0 = h0
            .assemble_hamiltonian_with_shell_selfenergy_ref(
                None,
                &legacy_integrals,
                &structure,
                &basis,
                None,
            )
            .unwrap()
            .hamiltonian;

        let (fused_integrals, fused_h0) = h0
            .build_integrals_and_hamiltonian_fused(&structure, &basis, None)
            .unwrap();
        let legacy_dipole = legacy_integrals.materialize_dipole_dense(basis.nao());
        let fused_dipole = fused_integrals.materialize_dipole_dense(basis.nao());
        let legacy_quadrupole = legacy_integrals.materialize_quadrupole_dense(basis.nao());
        let fused_quadrupole = fused_integrals.materialize_quadrupole_dense(basis.nao());

        let max_abs_diff = |a: &Array2<Real>, b: &Array2<Real>| -> Real {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, Real::max)
        };

        let overlap_diff = max_abs_diff(&legacy_integrals.overlap, &fused_integrals.overlap);
        let h0_diff = max_abs_diff(&legacy_h0, &fused_h0);
        eprintln!("TiO2 periodic fused diff overlap={overlap_diff:.16e} h0={h0_diff:.16e}");
        assert!(overlap_diff < 1.0e-10);
        for k in 0..3 {
            let diff = max_abs_diff(&legacy_dipole[k], &fused_dipole[k]);
            eprintln!("TiO2 periodic fused dipole[{k}] diff={diff:.16e}");
            assert!(diff < 1.0e-10);
        }
        for k in 0..6 {
            let diff = max_abs_diff(&legacy_quadrupole[k], &fused_quadrupole[k]);
            eprintln!("TiO2 periodic fused quadrupole[{k}] diff={diff:.16e}");
            assert!(diff < 1.0e-10);
        }
        assert!(h0_diff < 1.0e-10);
    }

    #[test]
    fn test_dense_first_h0_builder_matches_fused_builder() {
        let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/TiO2_rutile.poscar");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let dense = h0
            .build_h0_dense_reference(&structure, &basis, None)
            .unwrap();
        let dense_dipole = dense
            .dipole
            .clone()
            .expect("dense reference path must include dipole matrices");
        let dense_quadrupole = dense
            .quadrupole
            .clone()
            .expect("dense reference path must include quadrupole matrices");
        let integrals_from_dense = HamiltonianIntegrals::from_dense(
            &basis,
            dense.overlap.clone(),
            dense_dipole,
            dense_quadrupole,
        );
        let (fused_integrals, fused_h0) = h0
            .build_integrals_and_hamiltonian_fused(&structure, &basis, None)
            .unwrap();

        let max_abs_diff = |a: &Array2<Real>, b: &Array2<Real>| -> Real {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, Real::max)
        };

        assert!(max_abs_diff(&dense.overlap, &fused_integrals.overlap) < 1.0e-10);
        assert!(max_abs_diff(&dense.hamiltonian, &fused_h0) < 1.0e-10);

        let dense_dipole = integrals_from_dense.materialize_dipole_dense(basis.nao());
        let fused_dipole = fused_integrals.materialize_dipole_dense(basis.nao());
        let dense_quadrupole = integrals_from_dense.materialize_quadrupole_dense(basis.nao());
        let fused_quadrupole = fused_integrals.materialize_quadrupole_dense(basis.nao());

        for k in 0..3 {
            assert!(max_abs_diff(&dense_dipole[k], &fused_dipole[k]) < 1.0e-10);
        }
        for k in 0..6 {
            assert!(max_abs_diff(&dense_quadrupole[k], &fused_quadrupole[k]) < 1.0e-10);
        }
    }

    #[test]
    fn test_fused_accumulator_preserves_diagonal_reverse_links_like_from_dense() {
        let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/TiO2_rutile.poscar");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let dense = h0
            .build_h0_dense_reference(&structure, &basis, None)
            .unwrap();
        let dense_dipole = dense
            .dipole
            .clone()
            .expect("dense reference path must include dipole matrices");
        let dense_quadrupole = dense
            .quadrupole
            .clone()
            .expect("dense reference path must include quadrupole matrices");
        let from_dense =
            HamiltonianIntegrals::from_dense(&basis, dense.overlap, dense_dipole, dense_quadrupole);
        let (fused, _) = h0
            .build_integrals_and_hamiltonian_fused(&structure, &basis, None)
            .unwrap();

        let from_dense_diag_without_reverse = from_dense
            .multipole_blocks
            .iter()
            .filter(|block| {
                block.span.row_shell == block.span.col_shell && block.reverse_block.is_none()
            })
            .count();
        let fused_diag_without_reverse = fused
            .multipole_blocks
            .iter()
            .filter(|block| {
                block.span.row_shell == block.span.col_shell && block.reverse_block.is_none()
            })
            .count();

        assert_eq!(
            fused_diag_without_reverse, from_dense_diag_without_reverse,
            "fused accumulator diagonal reverse-link count drifted: fused={} from_dense={}",
            fused_diag_without_reverse, from_dense_diag_without_reverse
        );
    }

    #[test]
    fn test_direct_forward_h0_assembly_is_already_symmetric() {
        let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/TiO2_rutile.poscar");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let dense = h0
            .build_h0_dense_reference_without_symmetrize(&structure, &basis, None)
            .unwrap();
        let asym = dense
            .hamiltonian
            .iter()
            .zip(dense.hamiltonian.t().iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, Real::max);
        assert!(
            asym < 1.0e-12,
            "unexpected forward H0 asymmetry: {asym:.3e}"
        );
    }

    #[test]
    fn test_dense_reference_symmetrize_is_numerical_noop() {
        let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/TiO2_rutile.poscar");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let with_sym = h0
            .build_h0_dense_reference(&structure, &basis, None)
            .unwrap();
        let without_sym = h0
            .build_h0_dense_reference_without_symmetrize(&structure, &basis, None)
            .unwrap();
        let max_diff = with_sym
            .hamiltonian
            .iter()
            .zip(without_sym.hamiltonian.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, Real::max);

        assert!(
            max_diff < 1.0e-14,
            "post-pass symmetrization changed dense H0 by {max_diff:.3e}"
        );
    }

    #[test]
    fn test_dense_reference_onsite_traverses_unique_shell_pairs() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.96, 0.0, 0.0),
                Point3::new(-0.24, 0.93, 0.0),
            ],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        assert!(
            basis.nsh_at.iter().any(|&nsh| nsh > 1),
            "test structure must include at least one atom with multiple shells"
        );

        let mut timing = H0ForwardTimingSummary::default();
        h0.build_h0_dense_reference_impl(
            &structure,
            &basis,
            None,
            None,
            None,
            false,
            None,
            Some(&mut timing),
        )
        .unwrap();

        let expected_unique_pairs: usize =
            basis.nsh_at.iter().map(|&nsh| nsh * (nsh + 1) / 2).sum();

        assert_eq!(
            timing.dense_onsite_shell_pairs, expected_unique_pairs,
            "onsite shell traversal should use per-atom triangular pairs; nsh_at={:?}",
            basis.nsh_at
        );
    }

    #[test]
    #[cfg(feature = "fixtures")]
    #[cfg(feature = "recovery-tests")]
    // Opt-in: diagnostic comparison of the MnO2 H0 q-vSZP source block at the released diat_trafo boundary
    fn diagnose_mno2_h0_raw_block_against_released_diat_trafo_entry() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/gxtb/component_boundary/mno2_diat_trafo_dd.json"
        ))
        .expect("released MnO2 diat_trafo fixture");
        let mut path = workspace_root();
        path.push("tests/parity_systems/MnO2_pyrolusite.poscar");
        let mut structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        structure.num_unpaired = 6;
        let model = crate::xtb::GxtbModel::from_gxtb_tables(&structure).unwrap();
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
            .unwrap();
        let basis = &prepared.h0_basis;
        let vec_values = fixture["vec"].as_array().expect("released vector");
        let vec = [
            vec_values[0].as_f64().unwrap(),
            vec_values[1].as_f64().unwrap(),
            vec_values[2].as_f64().unwrap(),
        ];
        let r2 = vec.iter().map(|value| value * value).sum::<Real>();
        let ntyp_basis = basis.nsh_id.len().max(1);
        let mut actual = Array2::<Real>::zeros((9, 9));
        for local_ish in 0..basis.nsh_at[0] {
            let ish = basis.ish_at[0] + local_ish;
            let idx_i = local_ish * ntyp_basis + basis.sh2type[ish];
            let cgto_i = &basis.cgtos[idx_i][0];
            for local_jsh in 0..basis.nsh_at[0] {
                let jsh = basis.ish_at[0] + local_jsh;
                let idx_j = local_jsh * ntyp_basis + basis.sh2type[jsh];
                let cgto_j = &basis.cgtos[idx_j][0];
                let block = overlap_cgto(cgto_j, cgto_i, r2, &vec, basis.intcut);
                let row_offset = SMAP[local_jsh];
                let col_offset = SMAP[local_ish];
                for col in 0..block.ncols() {
                    for row in 0..block.nrows() {
                        actual[[row_offset + row, col_offset + col]] = block[[row, col]];
                    }
                }
            }
        }

        let expected = fixture["input_fortran_column_major"]
            .as_array()
            .expect("released input block");
        let mut by_shell = [[0.0_f64; 3]; 3];
        let mut worst = (0, 0, 0.0_f64, 0.0_f64);
        for col in 0..9 {
            for row in 0..9 {
                let released = expected[col * 9 + row].as_f64().unwrap();
                let error = (actual[[row, col]] - released).abs();
                let row_shell = if row < 1 {
                    0
                } else if row < 4 {
                    1
                } else {
                    2
                };
                let col_shell = if col < 1 {
                    0
                } else if col < 4 {
                    1
                } else {
                    2
                };
                by_shell[row_shell][col_shell] = by_shell[row_shell][col_shell].max(error);
                if error > worst.2 {
                    worst = (row, col, error, actual[[row, col]] - released);
                }
            }
        }
        eprintln!("MnO2 released diat_trafo input raw-overlap errors by shell: {by_shell:?}");
        eprintln!(
            "MnO2 released diat_trafo input worst row={} col={} abs={:.16e} signed={:.16e}",
            worst.0, worst.1, worst.2, worst.3
        );
        assert!(
            worst.2 <= 2.0e-14,
            "raw overlap mismatch; see diagnostic output"
        );
    }

    #[test]
    fn test_sparse_integral_bundle_materializes_legacy_dense_multipoles() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let legacy_integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let nao = basis.nao();

        let sparse_dipole = legacy_integrals.materialize_dipole_dense(nao);
        let sparse_quadrupole = legacy_integrals.materialize_quadrupole_dense(nao);
        let dense_roundtrip = HamiltonianIntegrals::from_dense(
            &basis,
            legacy_integrals.overlap.clone(),
            sparse_dipole.clone(),
            sparse_quadrupole.clone(),
        );
        let dense_dipole = dense_roundtrip.materialize_dipole_dense(nao);
        let dense_quadrupole = dense_roundtrip.materialize_quadrupole_dense(nao);

        let max_abs_diff = |a: &Array2<Real>, b: &Array2<Real>| -> Real {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, Real::max)
        };

        for k in 0..3 {
            assert!(max_abs_diff(&dense_dipole[k], &sparse_dipole[k]) < 1.0e-12);
        }
        for k in 0..6 {
            assert!(max_abs_diff(&dense_quadrupole[k], &sparse_quadrupole[k]) < 1.0e-12);
        }
    }

    #[test]
    fn test_shell_column_index_flattens_columns_and_preserves_access() {
        let index =
            ShellColumnIndex::from_columns(vec![vec![1_u32, 2_u32], Vec::new(), vec![3_u32]]);

        assert_eq!(index.len(), 3);
        assert_eq!(index.total_entries(), 3);
        assert_eq!(index.column(0), &[1_u32, 2_u32]);
        assert_eq!(index.column(1), &[] as &[u32]);
        assert_eq!(index.column(2), &[3_u32]);
    }

    #[test]
    fn test_sparse_multipole_block_accumulates_directly_into_packed_storage() {
        let span = AoShellBlockSpan {
            row_shell: 1,
            col_shell: 0,
            row_start: 3,
            col_start: 1,
            nrows: 2,
            ncols: 2,
        };
        let (block, mut values) = zeroed_test_multipole_block(span);

        block.add_dipole_value(&mut values, 0, 0, 0, 1.5);
        block.add_dipole_value(&mut values, 0, 0, 0, -0.25);
        block.add_dipole_value(&mut values, 2, 1, 1, 3.0);
        block.add_quadrupole_value(&mut values, 4, 1, 0, -2.5);
        block.add_quadrupole_value(&mut values, 4, 1, 0, 0.5);

        assert!((block.dipole_value(&values, 0, 0, 0) - 1.25).abs() < 1.0e-12);
        assert!((block.dipole_value(&values, 2, 1, 1) - 3.0).abs() < 1.0e-12);
        assert!((block.quadrupole_value(&values, 4, 1, 0) + 2.0).abs() < 1.0e-12);
    }

    #[test]
    fn test_sparse_multipole_block_metadata_omits_owned_value_vector() {
        assert!(
            std::mem::size_of::<SparseMultipoleBlock>() <= 72,
            "SparseMultipoleBlock should not retain a per-block Vec allocation handle"
        );
    }

    #[test]
    fn test_sparse_integral_accumulator_preallocates_small_block_metadata_exactly() {
        let nsh = 34;
        let small = SparseIntegralAccumulator::new(nsh, 86);
        assert!(
            nsh * nsh * std::mem::size_of::<SparseMultipoleBlock>() <= 1024 * 1024,
            "test fixture should stay under the metadata preallocation threshold"
        );
        assert_eq!(small.multipole_blocks.capacity(), nsh * nsh);

        let large_nsh = 512;
        let large = SparseIntegralAccumulator::new(large_nsh, 0);
        assert!(
            large_nsh * large_nsh * std::mem::size_of::<SparseMultipoleBlock>() > 1024 * 1024,
            "large fixture should exceed the metadata preallocation threshold"
        );
        assert_eq!(large.multipole_blocks.capacity(), 0);
    }

    #[test]
    fn test_sparse_kernel_cache_does_not_duplicate_fock_descriptors() {
        assert!(
            std::mem::size_of::<SparseIntegralKernelCache>() <= 48,
            "SparseIntegralKernelCache should keep only compact column descriptors"
        );
    }

    #[test]
    fn test_finalize_multipole_blocks_keeps_only_real_nonzero_blocks() {
        let span = AoShellBlockSpan {
            row_shell: 1,
            col_shell: 0,
            row_start: 1,
            col_start: 0,
            nrows: 1,
            ncols: 1,
        };
        let (block, mut values) = zeroed_test_multipole_block(span);
        let mut blocks = vec![block];
        blocks[0].add_dipole_value(&mut values, 0, 0, 0, 2.0);

        finalize_multipole_blocks(3, &mut blocks);

        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].span, span);
        assert_eq!(blocks[0].reverse_block, None);
        assert!((blocks[0].dipole_value(&values, 0, 0, 0) - 2.0).abs() < 1.0e-12);
    }

    #[test]
    fn test_multipole_fock_index_reflects_missing_reverse_without_stored_zero_block() {
        let span = AoShellBlockSpan {
            row_shell: 2,
            col_shell: 0,
            row_start: 4,
            col_start: 0,
            nrows: 2,
            ncols: 1,
        };
        let (block, mut values) = zeroed_test_multipole_block(span);
        let mut blocks = vec![block];
        blocks[0].add_dipole_value(&mut values, 1, 1, 0, -3.0);

        finalize_multipole_blocks(3, &mut blocks);
        let actual_index = build_multipole_shell_index(3, &blocks);
        let fock_index = build_multipole_fock_index(3, &blocks);

        assert_eq!(blocks.len(), 1);
        assert_eq!(actual_index.column(0), &[0]);
        assert_eq!(actual_index.column(1), &[] as &[usize]);
        assert_eq!(actual_index.column(2), &[] as &[usize]);
        assert_eq!(
            fock_index.column(0),
            &[MultipoleFockRef {
                block_idx: 0,
                transposed: false,
            }]
        );
        assert_eq!(fock_index.column(1), &[] as &[MultipoleFockRef]);
        assert_eq!(
            fock_index.column(2),
            &[MultipoleFockRef {
                block_idx: 0,
                transposed: true,
            }]
        );
    }

    #[test]
    fn test_multipole_fock_index_uses_real_reverse_partner_without_reflected_duplicate() {
        let forward_span = AoShellBlockSpan {
            row_shell: 1,
            col_shell: 0,
            row_start: 2,
            col_start: 0,
            nrows: 1,
            ncols: 1,
        };
        let reverse_span = AoShellBlockSpan {
            row_shell: 0,
            col_shell: 1,
            row_start: 0,
            col_start: 2,
            nrows: 1,
            ncols: 1,
        };
        let mut values = Vec::new();
        let mut blocks = vec![
            SparseMultipoleBlock::zeroed(forward_span, &mut values),
            SparseMultipoleBlock::zeroed(reverse_span, &mut values),
        ];

        finalize_multipole_blocks(2, &mut blocks);
        let fock_index = build_multipole_fock_index(2, &blocks);

        assert_eq!(fock_index.column(0).len(), 1);
        assert!(!fock_index.column(0)[0].transposed);
        assert_eq!(fock_index.column(1).len(), 1);
        assert!(!fock_index.column(1)[0].transposed);
    }

    #[test]
    fn test_sparse_kernel_cache_tracks_reflected_fock_entry_metadata() {
        let span = AoShellBlockSpan {
            row_shell: 2,
            col_shell: 0,
            row_start: 4,
            col_start: 0,
            nrows: 2,
            ncols: 1,
        };
        let (block, mut values) = zeroed_test_multipole_block(span);
        let mut blocks = vec![block];
        blocks[0].add_dipole_value(&mut values, 1, 1, 0, -3.0);

        finalize_multipole_blocks(3, &mut blocks);
        let overlap_shells = ShellColumnIndex::from_columns(vec![vec![], vec![], vec![]]);
        let multipole_shells = build_multipole_shell_index(3, &blocks);
        let multipole_fock_shells = build_multipole_fock_index(3, &blocks);
        let integrals = HamiltonianIntegrals {
            overlap: Array2::zeros((6, 6)),
            overlap_shells,
            multipole_blocks: blocks,
            multipole_values: values,
            multipole_shells,
            multipole_fock_shells,
        };

        let _cache = SparseIntegralKernelCache::from_integrals(&integrals);
        let shell2_refs = integrals.multipole_fock_refs(2);
        assert_eq!(shell2_refs.len(), 1);
        let reflected = integrals
            .multipole_fock_descriptor(shell2_refs[0])
            .expect("reflected descriptor");
        assert!(reflected.transposed);
        assert_eq!(reflected.reverse_idx, None);
        assert_eq!(reflected.col_start, span.row_start);
        assert_eq!(reflected.col_len, span.nrows);
        assert_eq!(reflected.row_start, span.col_start);
        assert_eq!(reflected.row_len, span.ncols);
    }

    #[test]
    fn test_mulliken_projection_cache_filters_invalid_targets() {
        let cache = MullikenProjectionCache::from_layout(&[0, 2], &[0, 2], 2, 2, 1, 4);

        assert_eq!(cache.shell_of_ao(0), Some(0));
        assert_eq!(cache.charge_shell_of_ao(0), Some(0));
        assert_eq!(cache.dipole_atom_of_ao(0), Some(0));
        assert_eq!(cache.quadrupole_atom_of_ao(0), Some(0));

        assert_eq!(cache.shell_of_ao(1), Some(2));
        assert_eq!(cache.charge_shell_of_ao(1), None);
        assert_eq!(cache.dipole_atom_of_ao(1), None);
        assert_eq!(cache.quadrupole_atom_of_ao(1), None);

        assert_eq!(cache.shell_of_ao(3), None);
        assert_eq!(cache.charge_shell_of_ao(3), None);
        assert_eq!(cache.dipole_atom_of_ao(3), None);
        assert_eq!(cache.quadrupole_atom_of_ao(3), None);
    }

    fn fe3o4_fieldgen_test_structure() -> Structure {
        let a = 15.8;
        let lattice = Lattice::new(Matrix3::new(a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a));
        let mut structure = Structure::new(
            vec![
                Element::Iron,
                Element::Iron,
                Element::Iron,
                Element::Oxygen,
                Element::Oxygen,
                Element::Oxygen,
                Element::Oxygen,
            ],
            vec![
                Point3::new(0.000 * a, 0.000 * a, 0.000 * a),
                Point3::new(0.500 * a, 0.500 * a, 0.500 * a),
                Point3::new(0.250 * a, 0.250 * a, 0.250 * a),
                Point3::new(0.125 * a, 0.125 * a, 0.375 * a),
                Point3::new(0.375 * a, 0.875 * a, 0.125 * a),
                Point3::new(0.875 * a, 0.375 * a, 0.875 * a),
                Point3::new(0.625 * a, 0.625 * a, 0.625 * a),
            ],
        )
        .unwrap()
        .with_lattice(lattice, PeriodicBoundary::Bulk);
        structure.num_unpaired = 4;
        structure
    }

    fn fe3o4_shell_selfenergy_for_state(
        h0: &CoreHamiltonian,
        basis: &BasisSet,
        structure: &Structure,
        state: &crate::xtb::gxtb::environment::AtomicEnvironment,
    ) -> Vec<Real> {
        let cn = state.coordination_numbers().internal();
        let mut shell_selfenergy = vec![0.0; basis.nsh];
        for iat in 0..structure.natoms {
            let type_idx = basis.atom_types[iat];
            let shell_start = basis.ish_at[iat];
            let shell_count = basis.nsh_at[iat];
            for local_shell in 0..shell_count {
                let shell = shell_start + local_shell;
                shell_selfenergy[shell] = h0.selfenergy[[local_shell, type_idx]]
                    - h0.kcn[[local_shell, type_idx]] * cn[iat];
            }
        }
        shell_selfenergy
    }

    fn matrix_stats_for_diag(label: &str, matrix: ArrayView2<'_, Real>) {
        let (n, m) = matrix.dim();
        let mut frob: Real = 0.0;
        let mut max_abs: Real = 0.0;
        let mut trace: Real = 0.0;
        let mut sym: Real = 0.0;
        for i in 0..n {
            for j in 0..m {
                let v = matrix[[i, j]];
                frob += v * v;
                max_abs = max_abs.max(v.abs());
                if i == j {
                    trace += v;
                }
                if i < m && j < n {
                    sym = sym.max((v - matrix[[j, i]]).abs());
                }
            }
        }
        println!(
            "{label}: trace={:.16e} frob={:.16e} max={:.16e} sym={:.16e}",
            trace,
            frob.sqrt(),
            max_abs,
            sym
        );
        println!(
            "{label}[18,19]={:.16e} [18,20]={:.16e} [18,21]={:.16e}",
            matrix[[18, 19]],
            matrix[[18, 20]],
            matrix[[18, 21]]
        );
    }

    #[test]
    #[cfg(feature = "recovery-tests")]
    // Opt-in: diagnostic Fe3O4/PBC H0 field generator comparison
    fn diagnose_fe3o4_h0_binary_field_generator_variants() {
        let structure = fe3o4_fieldgen_test_structure();
        let model = crate::xtb::GxtbModel::from_gxtb_tables(&structure).unwrap();
        let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();
        let prepared = model
            .prepare_pre_scf_components_with_explicit_translations(
                &structure,
                0.0,
                translations.view(),
            )
            .unwrap();
        let h0 = CoreHamiltonian::new_gxtb(&structure, &prepared.h0_basis).unwrap();
        let shell_selfenergy =
            fe3o4_shell_selfenergy_for_state(&h0, &prepared.h0_basis, &structure, &prepared.state);
        let integrals =
            build_integral_bundle_for_structure(&prepared.h0_basis, &structure).unwrap();
        let full = h0
            .assemble_hamiltonian_with_shell_selfenergy_and_translations(
                None,
                integrals,
                &structure,
                &prepared.h0_basis,
                Some(&shell_selfenergy),
                translations.view(),
            )
            .unwrap()
            .hamiltonian;
        let fused = h0
            .build_h0_dense_reference(&structure, &prepared.h0_basis, Some(&shell_selfenergy))
            .unwrap()
            .hamiltonian;

        matrix_stats_for_diag("prepared", prepared.one_electron.h_eht.view());
        matrix_stats_for_diag("full", full.view());
        matrix_stats_for_diag("fused", fused.view());
        let delta = &fused - &full;
        matrix_stats_for_diag("fused_minus_full", delta.view());

        if let Ok(dir) = std::env::var("TB_GXTB_FIELDGEN_DUMP_DIR") {
            use std::io::Write;
            let out = std::path::PathBuf::from(dir);
            std::fs::create_dir_all(&out).unwrap();
            fn write_matrix(path: &std::path::Path, matrix: ArrayView2<'_, Real>) {
                let mut f = std::fs::File::create(path).unwrap();
                let (n, m) = matrix.dim();
                writeln!(f, "{n} {m}").unwrap();
                for i in 0..n {
                    for j in 0..m {
                        if j > 0 {
                            write!(f, " ").unwrap();
                        }
                        write!(f, "{:.17e}", matrix[[i, j]]).unwrap();
                    }
                    writeln!(f).unwrap();
                }
            }
            write_matrix(
                &out.join("prepared_h_eht.txt"),
                prepared.one_electron.h_eht.view(),
            );
            write_matrix(&out.join("full_h_eht.txt"), full.view());
            write_matrix(&out.join("fused_h_eht.txt"), fused.view());
            write_matrix(&out.join("fused_minus_full.txt"), delta.view());
            let nao = prepared.h0_basis.nao();
            let dipole = prepared.integrals.materialize_dipole_dense(nao);
            for (component, matrix) in dipole.iter().enumerate() {
                let name = match component {
                    0 => "dipole_x.txt",
                    1 => "dipole_y.txt",
                    _ => "dipole_z.txt",
                };
                write_matrix(&out.join(name), matrix.view());
            }
            let mut meta = std::fs::File::create(out.join("state_meta.txt")).unwrap();
            writeln!(meta, "natoms {}", structure.natoms).unwrap();
            writeln!(meta, "nao {}", nao).unwrap();
            writeln!(meta, "nsh {}", prepared.h0_basis.nsh).unwrap();
            writeln!(meta, "translations {}", translations.nrows()).unwrap();
            write!(meta, "elements").unwrap();
            for element in &structure.elements {
                write!(meta, " {}", element.atomic_number()).unwrap();
            }
            writeln!(meta).unwrap();
            write!(meta, "eeqbc_charges").unwrap();
            for value in prepared.state.eeqbc_charges() {
                write!(meta, " {:.17e}", value).unwrap();
            }
            writeln!(meta).unwrap();
            write!(meta, "qvszp_charges").unwrap();
            for value in prepared.state.qvszp_charges() {
                write!(meta, " {:.17e}", value).unwrap();
            }
            writeln!(meta).unwrap();
            write!(meta, "internal_cn").unwrap();
            for value in prepared.state.coordination_numbers().internal() {
                write!(meta, " {:.17e}", value).unwrap();
            }
            writeln!(meta).unwrap();
            write!(meta, "qvszp_cn").unwrap();
            for value in prepared.state.coordination_numbers().qvszp() {
                write!(meta, " {:.17e}", value).unwrap();
            }
            writeln!(meta).unwrap();
            writeln!(meta, "ao_atom_shell_l").unwrap();
            for atom in 0..structure.natoms {
                let ish0 = prepared.h0_basis.ish_at[atom];
                let nsh = prepared.h0_basis.nsh_at[atom];
                for local_shell in 0..nsh {
                    let sh = ish0 + local_shell;
                    let iao = prepared.h0_basis.iao_sh[sh];
                    let nao_sh = prepared.h0_basis.nao_sh[sh];
                    let cgto_idx = prepared.h0_basis.sh2type[sh];
                    for local_ao in 0..nao_sh {
                        writeln!(meta, "{} {} {} {}", iao + local_ao, atom, sh, cgto_idx).unwrap();
                    }
                }
            }
        }
    }

    fn residual_stats(
        lhs: ArrayView2<'_, Real>,
        rhs: ArrayView2<'_, Real>,
    ) -> (Real, Real, (usize, usize)) {
        let (n, m) = lhs.dim();
        assert_eq!((n, m), rhs.dim());
        let mut frob: Real = 0.0;
        let mut max_abs: Real = 0.0;
        let mut imax = (0usize, 0usize);
        for i in 0..n {
            for j in 0..m {
                let delta = lhs[[i, j]] - rhs[[i, j]];
                frob += delta * delta;
                if delta.abs() > max_abs {
                    max_abs = delta.abs();
                    imax = (i, j);
                }
            }
        }
        (frob.sqrt(), max_abs, imax)
    }

    fn read_fortran_f64_square_matrix(path: &std::path::Path, n: usize) -> Array2<Real> {
        use std::io::Read;
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .unwrap_or_else(|err| panic!("failed to open {}: {err}", path.display()))
            .read_to_end(&mut bytes)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
        assert_eq!(bytes.len(), n * n * 8, "unexpected binary matrix size");
        let mut matrix = Array2::zeros((n, n));
        for col in 0..n {
            for row in 0..n {
                let idx = 8 * (row + n * col);
                let value = Real::from_le_bytes(bytes[idx..idx + 8].try_into().unwrap());
                matrix[[row, col]] = value;
            }
        }
        matrix
    }

    #[test]
    #[cfg(feature = "binary-audit-tests")]
    // Opt-in: requires TB_GXTB_BINARY_H0_MATRIX pointing at the recovered 43x43 binary H0 dump
    fn fe3o4_binary_anisotropy_field_reduces_h0_matrix_residual() {
        let binary_path = std::env::var("TB_GXTB_BINARY_H0_MATRIX")
            .expect("set TB_GXTB_BINARY_H0_MATRIX to the recovered binary H0 matrix dump");
        let structure = fe3o4_fieldgen_test_structure();
        let model = crate::xtb::GxtbModel::from_gxtb_tables(&structure).unwrap();
        let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();
        let prepared = model
            .prepare_pre_scf_components_with_explicit_translations(
                &structure,
                0.0,
                translations.view(),
            )
            .unwrap();
        let h0 = CoreHamiltonian::new_gxtb(&structure, &prepared.h0_basis).unwrap();
        let shell_selfenergy =
            fe3o4_shell_selfenergy_for_state(&h0, &prepared.h0_basis, &structure, &prepared.state);
        let mut fused = h0
            .build_h0_dense_reference(&structure, &prepared.h0_basis, Some(&shell_selfenergy))
            .unwrap()
            .hamiltonian;
        let binary =
            read_fortran_f64_square_matrix(std::path::Path::new(&binary_path), fused.nrows());

        let (before_frob, before_max, before_imax) = residual_stats(fused.view(), binary.view());
        let dipole = prepared.integrals.materialize_dipole_dense(fused.nrows());
        let field = gxtb_h0_binary_anisotropy_field(&structure).unwrap();
        apply_gxtb_h0_binary_anisotropy_field(
            &mut fused,
            &prepared.h0_basis,
            field.view(),
            &dipole,
        )
        .unwrap();
        let (after_frob, after_max, after_imax) = residual_stats(fused.view(), binary.view());

        println!(
            "Fe3O4 binary H0 anisotropy residual: before_frob={before_frob:.16e} before_max={before_max:.16e} before_imax={before_imax:?} after_frob={after_frob:.16e} after_max={after_max:.16e} after_imax={after_imax:?}"
        );

        assert!(before_max > 3.0e-3, "baseline residual unexpectedly small");
        assert!(
            before_frob / after_frob > 7.0,
            "recovered anisotropy field did not reduce Frobenius residual enough: before={before_frob:e} after={after_frob:e}"
        );
        assert!(
            before_max / after_max > 9.0,
            "recovered anisotropy field did not reduce max residual enough: before={before_max:e} after={after_max:e}"
        );
        assert!(
            after_frob < 2.30e-3,
            "corrected Frobenius residual too large for recovered get_anisotropy semantics: {after_frob:e}"
        );
        assert!(
            after_max < 3.60e-4,
            "corrected max residual too large for recovered get_anisotropy semantics: {after_max:e}"
        );
    }

    #[test]
    fn fe3o4_gxtb_h0_pair_blocks_reassemble_fused_h0() {
        let structure = fe3o4_fieldgen_test_structure();
        let model = crate::xtb::GxtbModel::from_gxtb_tables(&structure).unwrap();
        let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();
        let prepared = model
            .prepare_pre_scf_components_with_explicit_translations(
                &structure,
                0.0,
                translations.view(),
            )
            .unwrap();
        let h0 = CoreHamiltonian::new_gxtb(&structure, &prepared.h0_basis).unwrap();
        let shell_selfenergy =
            fe3o4_shell_selfenergy_for_state(&h0, &prepared.h0_basis, &structure, &prepared.state);
        let fused = h0
            .build_h0_dense_reference(&structure, &prepared.h0_basis, Some(&shell_selfenergy))
            .unwrap()
            .hamiltonian;
        let contributions = gxtb_h0_pair_block_contributions(
            &h0,
            &structure,
            &prepared.h0_basis,
            &shell_selfenergy,
        )
        .unwrap();

        let mut reconstructed = Array2::<Real>::zeros(fused.dim());
        for contribution in &contributions {
            for row_local in 0..contribution.nrows {
                for col_local in 0..contribution.ncols {
                    let row = contribution.row_start + row_local;
                    let col = contribution.col_start + col_local;
                    let value = contribution.value(row_local, col_local);
                    reconstructed[[row, col]] += value;
                    if contribution.mirrors_to_transpose() {
                        reconstructed[[col, row]] += value;
                    }
                }
            }
        }
        for idx in 0..fused.nrows() {
            reconstructed[[idx, idx]] = fused[[idx, idx]];
        }

        let (frob, max_abs, imax) = residual_stats(reconstructed.view(), fused.view());
        assert!(
            frob < 1.0e-13 && max_abs < 1.0e-14,
            "pair/block contributions do not reassemble fused H0: frob={frob:e} max={max_abs:e} imax={imax:?}"
        );
        assert!(
            contributions.len() > 1000,
            "Fe3O4/PBC pair/block diagnostic should expose explicit image shell blocks"
        );
    }

    #[test]
    #[cfg(feature = "binary-audit-tests")]
    // Opt-in: requires TB_GXTB_BINARY_H0_MATRIX pointing at the recovered 43x43 binary H0 dump
    fn fe3o4_h0_pair_block_accumulation_rejects_central_only_shortcut() {
        let binary_path = std::env::var("TB_GXTB_BINARY_H0_MATRIX")
            .expect("set TB_GXTB_BINARY_H0_MATRIX to the recovered binary H0 matrix dump");
        let structure = fe3o4_fieldgen_test_structure();
        let model = crate::xtb::GxtbModel::from_gxtb_tables(&structure).unwrap();
        let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();
        let prepared = model
            .prepare_pre_scf_components_with_explicit_translations(
                &structure,
                0.0,
                translations.view(),
            )
            .unwrap();
        let h0 = CoreHamiltonian::new_gxtb(&structure, &prepared.h0_basis).unwrap();
        let shell_selfenergy =
            fe3o4_shell_selfenergy_for_state(&h0, &prepared.h0_basis, &structure, &prepared.state);
        let mut fused = h0
            .build_h0_dense_reference(&structure, &prepared.h0_basis, Some(&shell_selfenergy))
            .unwrap()
            .hamiltonian;
        let binary =
            read_fortran_f64_square_matrix(std::path::Path::new(&binary_path), fused.nrows());
        let dipole = prepared.integrals.materialize_dipole_dense(fused.nrows());
        let field = gxtb_h0_binary_anisotropy_field(&structure).unwrap();
        apply_gxtb_h0_binary_anisotropy_field(
            &mut fused,
            &prepared.h0_basis,
            field.view(),
            &dipole,
        )
        .unwrap();
        let (fused_frob, fused_max, _) = residual_stats(fused.view(), binary.view());

        let contributions = gxtb_h0_pair_block_contributions(
            &h0,
            &structure,
            &prepared.h0_basis,
            &shell_selfenergy,
        )
        .unwrap();
        let mut central_only = Array2::<Real>::zeros(fused.dim());
        for contribution in &contributions {
            if contribution.translation_index != 0 {
                continue;
            }
            for row_local in 0..contribution.nrows {
                for col_local in 0..contribution.ncols {
                    let row = contribution.row_start + row_local;
                    let col = contribution.col_start + col_local;
                    let value = contribution.value(row_local, col_local);
                    central_only[[row, col]] += value;
                    if contribution.mirrors_to_transpose() {
                        central_only[[col, row]] += value;
                    }
                }
            }
        }
        for idx in 0..fused.nrows() {
            central_only[[idx, idx]] = fused[[idx, idx]] - (fused[[idx, idx]] - binary[[idx, idx]]);
        }
        central_only = central_only
            + &field_operator_from_dense_dipole(&prepared.h0_basis, field.view(), &dipole);
        let (central_frob, central_max, central_imax) =
            residual_stats(central_only.view(), binary.view());

        println!(
            "Fe3O4 H0 pair/block central-only rejection: fused_frob={fused_frob:.16e} fused_max={fused_max:.16e} central_frob={central_frob:.16e} central_max={central_max:.16e} central_imax={central_imax:?}"
        );
        assert!(
            central_frob > 50.0 * fused_frob,
            "central-only image shortcut was not strongly rejected: central={central_frob:e} fused={fused_frob:e}"
        );
        assert!(
            central_max > 100.0 * fused_max,
            "central-only image shortcut max residual was not strongly rejected: central={central_max:e} fused={fused_max:e}"
        );
    }

    fn field_operator_from_dense_dipole(
        basis: &BasisSet,
        field: ndarray::ArrayView2<'_, Real>,
        dipole: &[Array2<Real>; 3],
    ) -> Array2<Real> {
        let mut matrix = Array2::<Real>::zeros(dipole[0].dim());
        apply_gxtb_h0_binary_anisotropy_field(&mut matrix, basis, field, dipole).unwrap();
        matrix
    }

    fn trace_of_product(lhs: ArrayView2<'_, Real>, rhs: ArrayView2<'_, Real>) -> Real {
        let (n, m) = lhs.dim();
        assert_eq!((n, m), rhs.dim());
        let mut trace = 0.0;
        for i in 0..n {
            for j in 0..m {
                trace += lhs[[i, j]] * rhs[[j, i]];
            }
        }
        trace
    }

    fn s_orthonormality_residual(
        coeff: ArrayView2<'_, Real>,
        overlap: ArrayView2<'_, Real>,
    ) -> (Real, Real) {
        let n = coeff.ncols();
        let sc = overlap.dot(&coeff);
        let gram = coeff.t().dot(&sc);
        let mut frob: Real = 0.0;
        let mut max_abs: Real = 0.0;
        for i in 0..n {
            for j in 0..n {
                let target = if i == j { 1.0 } else { 0.0 };
                let delta = gram[[i, j]] - target;
                frob += delta * delta;
                max_abs = max_abs.max(delta.abs());
            }
        }
        (frob.sqrt(), max_abs)
    }

    fn generalized_roothaan_residual(
        fock: ArrayView2<'_, Real>,
        overlap: ArrayView2<'_, Real>,
        coeff: ArrayView2<'_, Real>,
        eigenvalues: &Array1<Real>,
    ) -> (Real, Real, (usize, usize)) {
        let fc = fock.dot(&coeff);
        let sc = overlap.dot(&coeff);
        let mut frob: Real = 0.0;
        let mut max_abs: Real = 0.0;
        let mut imax = (0usize, 0usize);
        for i in 0..fc.nrows() {
            for j in 0..fc.ncols() {
                let delta = fc[[i, j]] - sc[[i, j]] * eigenvalues[j];
                frob += delta * delta;
                if delta.abs() > max_abs {
                    max_abs = delta.abs();
                    imax = (i, j);
                }
            }
        }
        (frob.sqrt(), max_abs, imax)
    }

    fn density_from_coeff_and_occ(coeff: ArrayView2<'_, Real>, occ: &[Real]) -> Array2<Real> {
        let (nrows, ncols) = coeff.dim();
        assert_eq!(ncols, occ.len());
        let mut scratch = Array2::<Real>::zeros((nrows, ncols));
        for col in 0..ncols {
            for row in 0..nrows {
                scratch[[row, col]] = coeff[[row, col]] * occ[col];
            }
        }
        scratch.dot(&coeff.t())
    }

    fn aufbau_spin_occupation(norb: usize, electrons: Real) -> Vec<Real> {
        let mut occ = vec![0.0; norb];
        let mut remaining = electrons;
        for value in &mut occ {
            if remaining <= 0.0 {
                break;
            }
            let fill = remaining.min(1.0);
            *value = fill;
            remaining -= fill;
        }
        occ
    }

    fn add_vec(lhs: &[Real], rhs: &[Real]) -> Vec<Real> {
        assert_eq!(lhs.len(), rhs.len());
        lhs.iter().zip(rhs.iter()).map(|(a, b)| a + b).collect()
    }

    fn mul_vec(lhs: &[Real], rhs: &[Real]) -> Vec<Real> {
        assert_eq!(lhs.len(), rhs.len());
        lhs.iter().zip(rhs.iter()).map(|(a, b)| a * b).collect()
    }

    fn max_abs_slice_delta(lhs: &[Real], rhs: &[Real]) -> Real {
        assert_eq!(lhs.len(), rhs.len());
        lhs.iter()
            .zip(rhs.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, Real::max)
    }

    fn fe3o4_binary_mode_h0_overlap() -> (Structure, BasisSet, Array2<Real>, Array2<Real>) {
        let structure = fe3o4_fieldgen_test_structure();
        let model = crate::xtb::GxtbModel::from_gxtb_tables(&structure).unwrap();
        let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();
        let prepared = model
            .prepare_pre_scf_components_with_explicit_translations(
                &structure,
                0.0,
                translations.view(),
            )
            .unwrap();
        let h0 = CoreHamiltonian::new_gxtb(&structure, &prepared.h0_basis).unwrap();
        let shell_selfenergy =
            fe3o4_shell_selfenergy_for_state(&h0, &prepared.h0_basis, &structure, &prepared.state);
        let mut hamiltonian = h0
            .build_h0_dense_reference(&structure, &prepared.h0_basis, Some(&shell_selfenergy))
            .unwrap()
            .hamiltonian;
        let dipole = prepared
            .integrals
            .materialize_dipole_dense(hamiltonian.nrows());
        let field = gxtb_h0_binary_anisotropy_field(&structure).unwrap();
        apply_gxtb_h0_binary_anisotropy_field(
            &mut hamiltonian,
            &prepared.h0_basis,
            field.view(),
            &dipole,
        )
        .unwrap();
        (
            structure,
            prepared.h0_basis,
            hamiltonian,
            prepared.integrals.overlap,
        )
    }

    #[test]
    fn fe3o4_pbc_h0_roothaan_hall_sygvd_invariants_hold() {
        let (structure, basis, hamiltonian, overlap) = fe3o4_binary_mode_h0_overlap();
        let n = hamiltonian.nrows();
        assert_eq!(n, 43);
        assert_eq!(overlap.dim(), (n, n));

        let mut solver = crate::scf::solver::GeneralizedEigenSolver::with_algorithm(
            n,
            crate::scf::solver::ScfEigensolver::Sygvd,
        )
        .unwrap();
        let (eigenvalues, coeff) = solver.solve(&hamiltonian, &overlap).unwrap();

        let (orth_frob, orth_max) = s_orthonormality_residual(coeff.view(), overlap.view());
        let (rh_frob, rh_max, rh_imax) = generalized_roothaan_residual(
            hamiltonian.view(),
            overlap.view(),
            coeff.view(),
            &eigenvalues,
        );

        let target_electrons = crate::scf::guess::reference_electron_count(
            &CoreHamiltonian::new_gxtb(&structure, &basis).unwrap(),
            &basis,
            &structure,
        );
        let [nalpha, nbeta] = crate::wavefunction::Wavefunction::alpha_beta_electrons(
            target_electrons as Real,
            structure.num_unpaired as Real,
        );
        let occ_alpha = aufbau_spin_occupation(n, nalpha);
        let occ_beta = aufbau_spin_occupation(n, nbeta);
        let occ_total = add_vec(&occ_alpha, &occ_beta);
        let density = density_from_coeff_and_occ(coeff.view(), &occ_total);
        let electron_count = trace_of_product(density.view(), overlap.view());

        let weighted_occ = mul_vec(&occ_total, eigenvalues.as_slice().unwrap());
        let xmat = density_from_coeff_and_occ(coeff.view(), &weighted_occ);
        let band_energy_from_density = trace_of_product(density.view(), hamiltonian.view());
        let band_energy_from_orbitals: Real = weighted_occ.iter().sum();
        let weighted_trace = trace_of_product(xmat.view(), overlap.view());

        println!(
            "Fe3O4/PBC Roothaan-Hall Sygvd: n={n} target_electrons={target_electrons} nalpha={nalpha:.8} nbeta={nbeta:.8} eig_min={:.16e} eig_max={:.16e} orth_frob={orth_frob:.16e} orth_max={orth_max:.16e} rh_frob={rh_frob:.16e} rh_max={rh_max:.16e} rh_imax={rh_imax:?} electron_count={electron_count:.16e} band_density={band_energy_from_density:.16e} band_orbitals={band_energy_from_orbitals:.16e} weighted_trace={weighted_trace:.16e}",
            eigenvalues[0],
            eigenvalues[n - 1],
        );

        assert!(
            orth_frob < 1.0e-12 && orth_max < 1.0e-13,
            "C^T S C != I: frob={orth_frob:e} max={orth_max:e}"
        );
        assert!(
            rh_frob < 1.0e-12 && rh_max < 1.0e-13,
            "F C != S C eps: frob={rh_frob:e} max={rh_max:e} imax={rh_imax:?}"
        );
        assert!(
            (electron_count - target_electrons as Real).abs() < 1.0e-10,
            "density trace(P S) does not conserve valence electrons: got={electron_count:e} expected={target_electrons}"
        );
        assert!(
            (band_energy_from_density - band_energy_from_orbitals).abs() < 1.0e-11,
            "Tr(P H) and sum_i occ_i eps_i disagree: density={band_energy_from_density:e} orbital={band_energy_from_orbitals:e}"
        );
        assert!(
            (weighted_trace - band_energy_from_orbitals).abs() < 1.0e-11,
            "Tr(X S) and sum_i occ_i eps_i disagree: xmat={weighted_trace:e} orbital={band_energy_from_orbitals:e}"
        );
    }

    #[test]
    fn fe3o4_pbc_roothaan_hall_prepared_in_place_matches_direct_sygvd() {
        let (_structure, _basis, hamiltonian, overlap) = fe3o4_binary_mode_h0_overlap();
        let n = hamiltonian.nrows();

        let mut direct_solver = crate::scf::solver::GeneralizedEigenSolver::with_algorithm(
            n,
            crate::scf::solver::ScfEigensolver::Sygvd,
        )
        .unwrap();
        let (direct_eigenvalues, direct_coeff) =
            direct_solver.solve(&hamiltonian, &overlap).unwrap();

        let mut prepared_solver = crate::scf::solver::GeneralizedEigenSolver::with_algorithm(
            n,
            crate::scf::solver::ScfEigensolver::Sygvd,
        )
        .unwrap();
        prepared_solver.prepare_overlap(&overlap).unwrap();
        let mut work = hamiltonian.clone();
        let mut prepared_eigenvalues = Array1::<Real>::zeros(n);
        prepared_solver
            .solve_values_into_prepared_in_place(&mut work, &overlap, &mut prepared_eigenvalues)
            .unwrap();

        let eigen_delta = max_abs_slice_delta(
            direct_eigenvalues.as_slice().unwrap(),
            prepared_eigenvalues.as_slice().unwrap(),
        );
        let (prepared_orth_frob, prepared_orth_max) =
            s_orthonormality_residual(work.view(), overlap.view());
        let (prepared_rh_frob, prepared_rh_max, prepared_rh_imax) = generalized_roothaan_residual(
            hamiltonian.view(),
            overlap.view(),
            work.view(),
            &prepared_eigenvalues,
        );

        let occ = {
            let mut occ = vec![0.0; n];
            for value in occ.iter_mut().take(10) {
                *value = 2.0;
            }
            occ
        };
        let density_direct = density_from_coeff_and_occ(direct_coeff.view(), &occ);
        let density_prepared = density_from_coeff_and_occ(work.view(), &occ);
        let (density_frob, density_max, density_imax) =
            residual_stats(density_prepared.view(), density_direct.view());

        println!(
            "Fe3O4/PBC prepared Sygvd parity: eigen_delta={eigen_delta:.16e} prepared_orth_frob={prepared_orth_frob:.16e} prepared_orth_max={prepared_orth_max:.16e} prepared_rh_frob={prepared_rh_frob:.16e} prepared_rh_max={prepared_rh_max:.16e} prepared_rh_imax={prepared_rh_imax:?} density_frob={density_frob:.16e} density_max={density_max:.16e} density_imax={density_imax:?}"
        );

        assert!(
            eigen_delta < 1.0e-13,
            "prepared in-place Sygvd eigenvalues differ from direct solve: {eigen_delta:e}"
        );
        assert!(
            prepared_orth_frob < 1.0e-12 && prepared_orth_max < 1.0e-13,
            "prepared in-place coefficient matrix is not S-orthonormal: frob={prepared_orth_frob:e} max={prepared_orth_max:e}"
        );
        assert!(
            prepared_rh_frob < 1.0e-12 && prepared_rh_max < 1.0e-13,
            "prepared in-place coefficient matrix does not satisfy Roothaan-Hall: frob={prepared_rh_frob:e} max={prepared_rh_max:e} imax={prepared_rh_imax:?}"
        );
        assert!(
            density_frob < 1.0e-12 && density_max < 1.0e-13,
            "density from prepared in-place vectors differs from direct vectors: frob={density_frob:e} max={density_max:e} imax={density_imax:?}"
        );
    }

    #[test]
    fn roothaan_hall_unrestricted_binary_hmat_scaling_is_eigenvalue_only() {
        let (_structure, _basis, hamiltonian, overlap) = fe3o4_binary_mode_h0_overlap();
        let n = hamiltonian.nrows();

        let mut solver = crate::scf::solver::GeneralizedEigenSolver::with_algorithm(
            n,
            crate::scf::solver::ScfEigensolver::Sygvd,
        )
        .unwrap();
        let (eigenvalues, coeff) = solver.solve(&hamiltonian, &overlap).unwrap();

        let doubled_hamiltonian = hamiltonian.mapv(|value| 2.0 * value);
        let mut doubled_solver = crate::scf::solver::GeneralizedEigenSolver::with_algorithm(
            n,
            crate::scf::solver::ScfEigensolver::Sygvd,
        )
        .unwrap();
        let (doubled_eigenvalues, doubled_coeff) = doubled_solver
            .solve(&doubled_hamiltonian, &overlap)
            .unwrap();

        let scaled_reference: Vec<Real> = eigenvalues.iter().map(|value| 2.0 * value).collect();
        let eigen_delta =
            max_abs_slice_delta(doubled_eigenvalues.as_slice().unwrap(), &scaled_reference);

        let occ = {
            let mut occ = vec![0.0; n];
            for value in occ.iter_mut().take(10) {
                *value = 1.0;
            }
            occ
        };
        let density = density_from_coeff_and_occ(coeff.view(), &occ);
        let doubled_density = density_from_coeff_and_occ(doubled_coeff.view(), &occ);
        let (density_frob, density_max, density_imax) =
            residual_stats(doubled_density.view(), density.view());

        let (doubled_rh_frob, doubled_rh_max, doubled_rh_imax) = generalized_roothaan_residual(
            doubled_hamiltonian.view(),
            overlap.view(),
            doubled_coeff.view(),
            &doubled_eigenvalues,
        );

        println!(
            "Unrestricted Hmat scaling parity: eigen_delta={eigen_delta:.16e} density_frob={density_frob:.16e} density_max={density_max:.16e} density_imax={density_imax:?} doubled_rh_frob={doubled_rh_frob:.16e} doubled_rh_max={doubled_rh_max:.16e} doubled_rh_imax={doubled_rh_imax:?}"
        );

        assert!(
            eigen_delta < 1.0e-12,
            "doubling H must double generalized eigenvalues: delta={eigen_delta:e}"
        );
        assert!(
            doubled_rh_frob < 1.0e-12 && doubled_rh_max < 1.0e-13,
            "doubled Hamiltonian does not satisfy Roothaan-Hall: frob={doubled_rh_frob:e} max={doubled_rh_max:e} imax={doubled_rh_imax:?}"
        );
        assert!(
            density_frob < 1.0e-12 && density_max < 1.0e-13,
            "doubling H changed eigenvector density/projector: frob={density_frob:e} max={density_max:e} imax={density_imax:?}"
        );
    }

    #[derive(Debug, Clone)]
    struct Fe3o4FixedDensityFockFixture {
        structure: Structure,
        basis: BasisSet,
        integrals: HamiltonianIntegrals,
        density_total: Array2<Real>,
        density_alpha: Array2<Real>,
        density_beta: Array2<Real>,
        coordination_numbers: Vec<Real>,
        translations: Array2<Real>,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum ChargeFockComponent {
        Tb1Onsite,
        Tb1Offsite,
        Tb2,
        Tb3,
        Tb4,
        AesBinaryActive,
        AesPaperAll,
    }

    impl ChargeFockComponent {
        fn label(self) -> &'static str {
            match self {
                Self::Tb1Onsite => "E(1) onsite",
                Self::Tb1Offsite => "E(1) offsite",
                Self::Tb2 => "E(2)",
                Self::Tb3 => "E(3)",
                Self::Tb4 => "E(4)",
                Self::AesBinaryActive => "AES binary-active lower multipoles",
                Self::AesPaperAll => "AES all paper multipoles",
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum DenseExchangeComponent {
        Mfx,
        Ofx,
        MfxPlusOfx,
    }

    impl DenseExchangeComponent {
        fn label(self) -> &'static str {
            match self {
                Self::Mfx => "MFX",
                Self::Ofx => "OFX",
                Self::MfxPlusOfx => "MFX+OFX",
            }
        }
    }

    fn fe3o4_fixed_density_fock_fixture() -> Fe3o4FixedDensityFockFixture {
        let structure = fe3o4_fieldgen_test_structure();
        let model = crate::xtb::GxtbModel::from_gxtb_tables(&structure).unwrap();
        let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();
        let prepared = model
            .prepare_pre_scf_components_with_explicit_translations(
                &structure,
                0.0,
                translations.view(),
            )
            .unwrap();
        let coordination_numbers = prepared.state.coordination_numbers().internal().to_vec();

        let h0 = CoreHamiltonian::new_gxtb(&structure, &prepared.h0_basis).unwrap();
        let shell_selfenergy =
            fe3o4_shell_selfenergy_for_state(&h0, &prepared.h0_basis, &structure, &prepared.state);
        let mut hamiltonian = h0
            .build_h0_dense_reference(&structure, &prepared.h0_basis, Some(&shell_selfenergy))
            .unwrap()
            .hamiltonian;
        let dipole = prepared
            .integrals
            .materialize_dipole_dense(hamiltonian.nrows());
        let field = gxtb_h0_binary_anisotropy_field(&structure).unwrap();
        apply_gxtb_h0_binary_anisotropy_field(
            &mut hamiltonian,
            &prepared.h0_basis,
            field.view(),
            &dipole,
        )
        .unwrap();

        let mut solver = crate::scf::solver::GeneralizedEigenSolver::with_algorithm(
            hamiltonian.nrows(),
            crate::scf::solver::ScfEigensolver::Sygvd,
        )
        .unwrap();
        let (eigenvalues, coeff) = solver
            .solve(&hamiltonian, &prepared.integrals.overlap)
            .unwrap();
        assert_eq!(eigenvalues.len(), hamiltonian.nrows());

        let target_electrons = crate::scf::guess::reference_electron_count(
            &CoreHamiltonian::new_gxtb(&structure, &prepared.h0_basis).unwrap(),
            &prepared.h0_basis,
            &structure,
        );
        let [nalpha, nbeta] = crate::wavefunction::Wavefunction::alpha_beta_electrons(
            target_electrons as Real,
            structure.num_unpaired as Real,
        );
        let occ_alpha = aufbau_spin_occupation(hamiltonian.nrows(), nalpha);
        let occ_beta = aufbau_spin_occupation(hamiltonian.nrows(), nbeta);
        let occ_total = add_vec(&occ_alpha, &occ_beta);

        let density_alpha = density_from_coeff_and_occ(coeff.view(), &occ_alpha);
        let density_beta = density_from_coeff_and_occ(coeff.view(), &occ_beta);
        let density_total = density_from_coeff_and_occ(coeff.view(), &occ_total);
        let electron_count =
            trace_of_product(density_total.view(), prepared.integrals.overlap.view());
        assert!(
            (electron_count - target_electrons as Real).abs() < 1.0e-10,
            "fixed-density fixture electron count changed: got={electron_count:e} expected={target_electrons}"
        );

        Fe3o4FixedDensityFockFixture {
            structure,
            basis: prepared.h0_basis,
            integrals: prepared.integrals,
            density_total,
            density_alpha,
            density_beta,
            coordination_numbers,
            translations,
        }
    }

    fn make_wavefunction_for_density(
        fixture: &Fe3o4FixedDensityFockFixture,
        density_channels: &[Array2<Real>],
    ) -> crate::wavefunction::Wavefunction {
        let h0 = CoreHamiltonian::new_gxtb(&fixture.structure, &fixture.basis).unwrap();
        let target_electrons =
            crate::scf::guess::reference_electron_count(&h0, &fixture.basis, &fixture.structure);
        let mut wfn =
            crate::wavefunction::Wavefunction::new(&fixture.basis, &fixture.structure).unwrap();
        if density_channels.len() == 2 {
            wfn.nuhf = fixture.structure.num_unpaired as Real;
            wfn.initialize_occupation(target_electrons, 2);
        } else {
            wfn.initialize_occupation(target_electrons, 1);
        }
        crate::scf::guess::initialize_reference_occupations(
            &mut wfn,
            &h0,
            &fixture.basis,
            &fixture.structure,
        );
        for (ispin, density) in density_channels.iter().enumerate() {
            wfn.density[ispin].assign(density);
        }
        wfn.refresh_mulliken_channels_from_integrals(&fixture.integrals);
        wfn
    }

    fn deterministic_density_direction(nao: usize) -> Array2<Real> {
        let mut direction = Array2::<Real>::zeros((nao, nao));
        for i in 0..nao {
            for j in i..nao {
                if (17 * i + 31 * j + 7) % 19 == 0 {
                    let raw = ((13 * i + 29 * j + 11) % 23) as Real - 11.0;
                    let value = 1.0e-2 * raw / 11.0;
                    direction[[i, j]] = value;
                    direction[[j, i]] = value;
                }
            }
        }
        direction
    }

    fn add_density_scaled(
        density: &Array2<Real>,
        direction: &Array2<Real>,
        scale: Real,
    ) -> Array2<Real> {
        density + &direction.mapv(|value| scale * value)
    }

    fn trace_direction(matrix: &Array2<Real>, direction: &Array2<Real>) -> Real {
        matrix
            .iter()
            .zip(direction.iter())
            .map(|(lhs, rhs)| lhs * rhs)
            .sum()
    }

    fn fock_from_prepared_potential(
        fixture: &Fe3o4FixedDensityFockFixture,
        mut potential: ScfPotentialScratch,
        ispin: usize,
    ) -> Array2<Real> {
        prepare_shell_potential_for_fock(&mut potential, &fixture.basis, &fixture.structure);
        let mut fock = Array2::<Real>::zeros(fixture.integrals.overlap.dim());
        apply_prepared_density_dependent_potential_from_scratch_integrals(
            &mut fock,
            &fixture.integrals.overlap,
            &potential,
            &fixture.basis,
            ispin,
            1.0,
            &fixture.integrals,
        );
        fock
    }

    fn charge_component_energy_and_fock(
        component: ChargeFockComponent,
        fixture: &Fe3o4FixedDensityFockFixture,
        density: &Array2<Real>,
    ) -> (Real, Array2<Real>) {
        let wfn = make_wavefunction_for_density(fixture, &[density.clone()]);
        let qsh = &wfn.qsh[0];
        let qat = &wfn.qat[0];

        let mut potential = ScfPotentialScratch::new(&fixture.structure, &fixture.basis, 1);
        let energy = match component {
            ChargeFockComponent::Tb1Onsite => {
                let runtime = crate::xtb::GxtbShellTbRuntime::from_gxtb_tables_with_translations(
                    &fixture.structure,
                    &fixture.basis,
                    &fixture.coordination_numbers,
                    fixture.translations.view(),
                )
                .unwrap();
                runtime
                    .first_order()
                    .accumulate_onsite_potential_into(
                        &fixture.basis,
                        qat.view(),
                        qsh.view(),
                        potential.vat.column_mut(0),
                        potential.vsh.column_mut(0),
                    )
                    .unwrap();
                runtime
                    .first_order()
                    .onsite_energy(&fixture.basis, qat.view(), qsh.view())
                    .unwrap()
            }
            ChargeFockComponent::Tb1Offsite => {
                let runtime = crate::xtb::GxtbShellTbRuntime::from_gxtb_tables_with_translations(
                    &fixture.structure,
                    &fixture.basis,
                    &fixture.coordination_numbers,
                    fixture.translations.view(),
                )
                .unwrap();
                let central = runtime
                    .second_order()
                    .central_same_atom_kernel(&fixture.basis)
                    .unwrap();
                let offsite = runtime
                    .first_order()
                    .offsite_potential_from_periodic_kernel(
                        &fixture.basis,
                        runtime.second_order_cache().amat(),
                        &central,
                    )
                    .unwrap();
                for ish in 0..fixture.basis.nsh {
                    potential.vsh[[ish, 0]] += offsite[ish];
                }
                runtime
                    .first_order()
                    .offsite_energy_from_potential(qsh.view(), offsite.view())
                    .unwrap()
            }
            ChargeFockComponent::Tb2 => {
                let mut runtime =
                    crate::xtb::GxtbShellTbRuntime::from_gxtb_tables_with_translations(
                        &fixture.structure,
                        &fixture.basis,
                        &fixture.coordination_numbers,
                        fixture.translations.view(),
                    )
                    .unwrap();
                runtime
                    .second_order_cache_mut()
                    .accumulate_potential_into(qsh, potential.vsh.column_mut(0))
                    .unwrap();
                runtime.second_order_cache_mut().energy(qsh).unwrap()
            }
            ChargeFockComponent::Tb3 => {
                let runtime = crate::xtb::GxtbShellTbRuntime::from_gxtb_tables_with_translations(
                    &fixture.structure,
                    &fixture.basis,
                    &fixture.coordination_numbers,
                    fixture.translations.view(),
                )
                .unwrap();
                runtime
                    .third_order()
                    .accumulate_potential_into(
                        &fixture.basis,
                        qat.view(),
                        qsh.view(),
                        potential.vat.column_mut(0),
                        potential.vsh.column_mut(0),
                    )
                    .unwrap();
                runtime
                    .third_order()
                    .energy(&fixture.basis, qat.view(), qsh.view())
                    .unwrap()
            }
            ChargeFockComponent::Tb4 => {
                let runtime = crate::xtb::GxtbShellTbRuntime::from_gxtb_tables_with_translations(
                    &fixture.structure,
                    &fixture.basis,
                    &fixture.coordination_numbers,
                    fixture.translations.view(),
                )
                .unwrap();
                runtime
                    .fourth_order()
                    .accumulate_potential_into(qat.view(), potential.vat.column_mut(0))
                    .unwrap();
                runtime.fourth_order().energy(qat.view()).unwrap()
            }
            ChargeFockComponent::AesBinaryActive | ChargeFockComponent::AesPaperAll => {
                let weights = match component {
                    ChargeFockComponent::AesBinaryActive => {
                        crate::xtb::gxtb_aes::GxtbAesTermWeights::binary_parity_fock_defaults()
                    }
                    ChargeFockComponent::AesPaperAll => {
                        crate::xtb::gxtb_aes::GxtbAesTermWeights::all_paper_terms()
                    }
                    _ => unreachable!(),
                };
                let aes = crate::xtb::gxtb_aes::GxtbAnisotropicElectrostatics::from_gxtb_tables(
                    &fixture.structure,
                )
                .unwrap()
                // The fixed-density derivative oracle validates the paper
                // variable convention. The closed-binary cycle-1 Fock source
                // applies side-wise dipole-response scaling separately and is
                // tested in `gxtb_aes`.
                .with_dipole_response_scales(vec![1.0; fixture.structure.natoms])
                .unwrap()
                .with_term_weights(weights)
                .unwrap()
                .with_fock_term_weights(weights)
                .unwrap();
                aes.accumulate_potential_into(
                    &fixture.structure,
                    qat.as_slice().unwrap(),
                    &wfn.dpat[0],
                    &wfn.qpat[0],
                    &mut potential,
                    0,
                )
                .unwrap();
                aes.energy(
                    &fixture.structure,
                    qat.as_slice().unwrap(),
                    &wfn.dpat[0],
                    &wfn.qpat[0],
                )
                .unwrap()
            }
        };
        let fock = fock_from_prepared_potential(fixture, potential, 0);
        (energy, fock)
    }

    fn dense_exchange_energy_and_fock(
        component: DenseExchangeComponent,
        fixture: &Fe3o4FixedDensityFockFixture,
        density: &Array2<Real>,
    ) -> (Real, Array2<Real>) {
        let mut fock = vec![Array2::<Real>::zeros(density.dim())];
        let density_channels = vec![density.clone()];
        let wfn = make_wavefunction_for_density(fixture, &density_channels);
        let input = DenseFockInput {
            structure: &fixture.structure,
            basis: &fixture.basis,
            overlap: &fixture.integrals.overlap,
            density: &density_channels,
            nspin: 1,
            charge_shell_charges: wfn.qsh.first().map(|charges| charges.view()),
        };

        let energy = match component {
            DenseExchangeComponent::Mfx => {
                let mut mfx = crate::xtb::gxtb_exchange::GxtbMfxDenseFock::from_gxtb_tables_with_gxtb_defaults(
                    &fixture.structure,
                    &fixture.basis,
                )
                .unwrap();
                mfx.add_fock(input, &mut fock).unwrap();
                mfx.energy(input).unwrap()
            }
            DenseExchangeComponent::Ofx => {
                let mut ofx = crate::xtb::gxtb_exchange::GxtbOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(
                    &fixture.structure,
                    &fixture.basis,
                )
                .unwrap();
                ofx.add_fock(input, &mut fock).unwrap();
                ofx.energy(input).unwrap()
            }
            DenseExchangeComponent::MfxPlusOfx => {
                let mfx = crate::xtb::gxtb_exchange::GxtbMfxDenseFock::from_gxtb_tables_with_gxtb_defaults(
                    &fixture.structure,
                    &fixture.basis,
                )
                .unwrap();
                let ofx = crate::xtb::gxtb_exchange::GxtbOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(
                    &fixture.structure,
                    &fixture.basis,
                )
                .unwrap();
                let mut exchange =
                    crate::xtb::gxtb_exchange::GxtbMfxOfxDenseFock::new(mfx, ofx).unwrap();
                exchange.add_fock(input, &mut fock).unwrap();
                exchange.energy(input).unwrap()
            }
        };
        (energy, fock.remove(0))
    }

    fn spin_energy_and_magnet_fock(
        fixture: &Fe3o4FixedDensityFockFixture,
        density_alpha: &Array2<Real>,
        density_beta: &Array2<Real>,
    ) -> (Real, Array2<Real>) {
        let wfn =
            make_wavefunction_for_density(fixture, &[density_alpha.clone(), density_beta.clone()]);
        let spin = crate::xtb::gxtb_spin::GxtbSpinPolarization::from_gxtb_tables(
            &fixture.structure,
            &fixture.basis,
        )
        .unwrap();
        let mut potential = ScfPotentialScratch::new(&fixture.structure, &fixture.basis, 2);
        spin.add_potential_into(&wfn, &mut potential).unwrap();
        let energy = spin.energy(&wfn).unwrap();
        let magnet_fock = fock_from_prepared_potential(fixture, potential, 1);
        (energy, magnet_fock)
    }

    #[test]
    fn fe3o4_fixed_density_charge_fock_components_are_energy_derivatives() {
        let fixture = fe3o4_fixed_density_fock_fixture();
        let direction = deterministic_density_direction(fixture.basis.nao);
        let epsilon = 1.0e-5;

        for component in [
            ChargeFockComponent::Tb1Onsite,
            ChargeFockComponent::Tb1Offsite,
            ChargeFockComponent::Tb2,
            ChargeFockComponent::Tb3,
            ChargeFockComponent::Tb4,
            ChargeFockComponent::AesBinaryActive,
            ChargeFockComponent::AesPaperAll,
        ] {
            let (energy, fock) =
                charge_component_energy_and_fock(component, &fixture, &fixture.density_total);
            let density_plus = add_density_scaled(&fixture.density_total, &direction, epsilon);
            let density_minus = add_density_scaled(&fixture.density_total, &direction, -epsilon);
            let (energy_plus, _) =
                charge_component_energy_and_fock(component, &fixture, &density_plus);
            let (energy_minus, _) =
                charge_component_energy_and_fock(component, &fixture, &density_minus);
            let finite_difference = (energy_plus - energy_minus) / (2.0 * epsilon);
            let fock_direction = trace_direction(&fock, &direction);
            let delta = (finite_difference - fock_direction).abs();
            let fock_sym = max_matrix_antisymmetry(fock.view());

            println!(
                "fixed-density {}: energy={energy:.16e} fd={finite_difference:.16e} fock_dir={fock_direction:.16e} delta={delta:.16e} fock_frob={:.16e} fock_max={:.16e} fock_sym={fock_sym:.16e}",
                component.label(),
                matrix_frobenius(fock.view()),
                matrix_max_abs(fock.view()),
            );

            assert!(
                delta < 2.5e-5,
                "component {} Fock is not the fixed-density energy derivative: fd={finite_difference:e} fock={fock_direction:e} delta={delta:e}",
                component.label()
            );
            assert!(
                fock_sym < 2.0e-11,
                "component {} Fock is not symmetric: {fock_sym:e}",
                component.label()
            );
        }
    }

    #[test]
    fn fe3o4_fixed_density_spin_fock_component_is_magnetization_derivative() {
        let fixture = fe3o4_fixed_density_fock_fixture();
        let direction = deterministic_density_direction(fixture.basis.nao);
        let epsilon = 1.0e-5;

        let (energy, magnet_fock) =
            spin_energy_and_magnet_fock(&fixture, &fixture.density_alpha, &fixture.density_beta);
        let alpha_plus = add_density_scaled(&fixture.density_alpha, &direction, epsilon);
        let beta_plus = add_density_scaled(&fixture.density_beta, &direction, -epsilon);
        let alpha_minus = add_density_scaled(&fixture.density_alpha, &direction, -epsilon);
        let beta_minus = add_density_scaled(&fixture.density_beta, &direction, epsilon);
        let (energy_plus, _) = spin_energy_and_magnet_fock(&fixture, &alpha_plus, &beta_plus);
        let (energy_minus, _) = spin_energy_and_magnet_fock(&fixture, &alpha_minus, &beta_minus);
        let finite_difference = (energy_plus - energy_minus) / (2.0 * epsilon);
        let fock_direction = 2.0 * trace_direction(&magnet_fock, &direction);
        let delta = (finite_difference - fock_direction).abs();
        let fock_sym = max_matrix_antisymmetry(magnet_fock.view());

        println!(
            "fixed-density spin: energy={energy:.16e} fd={finite_difference:.16e} 2magnet_fock_dir={fock_direction:.16e} delta={delta:.16e} fock_frob={:.16e} fock_max={:.16e} fock_sym={fock_sym:.16e}",
            matrix_frobenius(magnet_fock.view()),
            matrix_max_abs(magnet_fock.view()),
        );

        assert!(
            delta < 2.5e-5,
            "spin Fock is not the fixed-density magnetization derivative: fd={finite_difference:e} fock={fock_direction:e} delta={delta:e}"
        );
        assert!(
            fock_sym < 2.0e-11,
            "spin magnet Fock is not symmetric: {fock_sym:e}"
        );
    }

    #[test]
    fn fe3o4_fixed_density_exchange_fock_components_are_energy_derivatives() {
        let fixture = fe3o4_fixed_density_fock_fixture();
        let direction = deterministic_density_direction(fixture.basis.nao);
        let epsilon = 1.0e-5;

        for component in [
            DenseExchangeComponent::Mfx,
            DenseExchangeComponent::Ofx,
            DenseExchangeComponent::MfxPlusOfx,
        ] {
            let (energy, fock) =
                dense_exchange_energy_and_fock(component, &fixture, &fixture.density_total);
            let density_plus = add_density_scaled(&fixture.density_total, &direction, epsilon);
            let density_minus = add_density_scaled(&fixture.density_total, &direction, -epsilon);
            let (energy_plus, _) =
                dense_exchange_energy_and_fock(component, &fixture, &density_plus);
            let (energy_minus, _) =
                dense_exchange_energy_and_fock(component, &fixture, &density_minus);
            let finite_difference = (energy_plus - energy_minus) / (2.0 * epsilon);
            let fock_direction = trace_direction(&fock, &direction);
            let delta = (finite_difference - fock_direction).abs();
            let fock_sym = max_matrix_antisymmetry(fock.view());

            println!(
                "fixed-density {}: energy={energy:.16e} fd={finite_difference:.16e} fock_dir={fock_direction:.16e} delta={delta:.16e} fock_frob={:.16e} fock_max={:.16e} fock_sym={fock_sym:.16e}",
                component.label(),
                matrix_frobenius(fock.view()),
                matrix_max_abs(fock.view()),
            );

            assert!(
                delta < 2.5e-5,
                "exchange component {} Fock is not the fixed-density energy derivative: fd={finite_difference:e} fock={fock_direction:e} delta={delta:e}",
                component.label()
            );
            assert!(
                fock_sym < 2.0e-11,
                "exchange component {} Fock is not symmetric: {fock_sym:e}",
                component.label()
            );
        }
    }

    #[test]
    fn fe3o4_fixed_density_component_focks_reassemble_selected_runtime_fock() {
        let _env_lock = crate::scf::test_env::gxtb_env_guard();
        let fixture = fe3o4_fixed_density_fock_fixture();
        let wfn = make_wavefunction_for_density(&fixture, &[fixture.density_total.clone()]);
        let mut runtime = crate::xtb::GxtbShellTbRuntime::from_gxtb_tables_with_translations(
            &fixture.structure,
            &fixture.basis,
            &fixture.coordination_numbers,
            fixture.translations.view(),
        )
        .unwrap();

        let mut total_potential = ScfPotentialScratch::new(&fixture.structure, &fixture.basis, 1);
        runtime
            .add_potential_into(
                &fixture.structure,
                &fixture.basis,
                &wfn,
                &mut total_potential,
            )
            .unwrap();
        let aes_weights = crate::xtb::gxtb_aes::GxtbAesTermWeights::binary_parity_fock_defaults();
        let aes = crate::xtb::gxtb_aes::GxtbAnisotropicElectrostatics::from_gxtb_tables(
            &fixture.structure,
        )
        .unwrap()
        .with_term_weights(aes_weights)
        .unwrap()
        .with_fock_term_weights(aes_weights)
        .unwrap();
        aes.accumulate_potential_into(
            &fixture.structure,
            wfn.qat[0].as_slice().unwrap(),
            &wfn.dpat[0],
            &wfn.qpat[0],
            &mut total_potential,
            0,
        )
        .unwrap();
        let total_fock = fock_from_prepared_potential(&fixture, total_potential, 0);

        let mut component_sum = Array2::<Real>::zeros(total_fock.dim());
        let qsh = &wfn.qsh[0];
        let qat = &wfn.qat[0];

        let mut tb1_onsite_potential =
            ScfPotentialScratch::new(&fixture.structure, &fixture.basis, 1);
        let mut tb1_atom = Array1::<Real>::zeros(fixture.structure.natoms);
        runtime
            .first_order()
            .accumulate_onsite_potential_into(
                &fixture.basis,
                qat.view(),
                qsh.view(),
                tb1_atom.view_mut(),
                tb1_onsite_potential.vsh.column_mut(0),
            )
            .unwrap();
        for iat in 0..tb1_atom.len() {
            tb1_onsite_potential.vat[[iat, 0]] += tb1_atom[iat];
        }
        component_sum += &fock_from_prepared_potential(&fixture, tb1_onsite_potential, 0);

        let mut tb1_offsite_potential =
            ScfPotentialScratch::new(&fixture.structure, &fixture.basis, 1);
        let offsite = runtime
            .first_order()
            .offsite_potential_from_kernel(
                &fixture.basis,
                runtime.first_order_offsite_cache().amat(),
            )
            .unwrap();
        for ish in 0..fixture.basis.nsh {
            tb1_offsite_potential.vsh[[ish, 0]] += offsite[ish];
        }
        component_sum += &fock_from_prepared_potential(&fixture, tb1_offsite_potential, 0);

        let mut tb2_potential = ScfPotentialScratch::new(&fixture.structure, &fixture.basis, 1);
        runtime
            .second_order_cache_mut()
            .accumulate_potential_into(qsh, tb2_potential.vsh.column_mut(0))
            .unwrap();
        component_sum += &fock_from_prepared_potential(&fixture, tb2_potential, 0);

        let mut tb3_potential = ScfPotentialScratch::new(&fixture.structure, &fixture.basis, 1);
        let mut tb3_shell = Array1::<Real>::zeros(fixture.basis.nsh);
        runtime
            .third_order()
            .accumulate_potential_into(
                &fixture.basis,
                qat.view(),
                qsh.view(),
                tb3_potential.vat.column_mut(0),
                tb3_shell.view_mut(),
            )
            .unwrap();
        for ish in 0..tb3_shell.len() {
            tb3_potential.vsh[[ish, 0]] += tb3_shell[ish];
        }
        component_sum += &fock_from_prepared_potential(&fixture, tb3_potential, 0);

        let mut tb4_potential = ScfPotentialScratch::new(&fixture.structure, &fixture.basis, 1);
        runtime
            .fourth_order()
            .accumulate_binary_shell_resolved_potential_into(
                &fixture.basis,
                qsh.view(),
                tb4_potential.vsh.column_mut(0),
            )
            .unwrap();
        component_sum += &fock_from_prepared_potential(&fixture, tb4_potential, 0);

        let mut aes_binary_potential =
            ScfPotentialScratch::new(&fixture.structure, &fixture.basis, 1);
        aes.accumulate_potential_into(
            &fixture.structure,
            wfn.qat[0].as_slice().unwrap(),
            &wfn.dpat[0],
            &wfn.qpat[0],
            &mut aes_binary_potential,
            0,
        )
        .unwrap();
        component_sum += &fock_from_prepared_potential(&fixture, aes_binary_potential, 0);

        let (frob, max_abs, imax) = residual_stats(component_sum.view(), total_fock.view());
        println!(
            "fixed-density selected runtime component reassembly: frob={frob:.16e} max={max_abs:.16e} imax={imax:?} sum_frob={:.16e} total_frob={:.16e}",
            matrix_frobenius(component_sum.view()),
            matrix_frobenius(total_fock.view()),
        );
        assert!(
            frob < 1.0e-11 && max_abs < 1.0e-12,
            "component Fock sum does not reassemble selected runtime Fock: frob={frob:e} max={max_abs:e} imax={imax:?}"
        );
    }

    fn matrix_frobenius(matrix: ndarray::ArrayView2<'_, Real>) -> Real {
        matrix
            .iter()
            .map(|value| value * value)
            .sum::<Real>()
            .sqrt()
    }

    fn matrix_max_abs(matrix: ndarray::ArrayView2<'_, Real>) -> Real {
        matrix.iter().map(|value| value.abs()).fold(0.0, Real::max)
    }

    fn max_matrix_antisymmetry(matrix: ndarray::ArrayView2<'_, Real>) -> Real {
        let (n, m) = matrix.dim();
        let mut max_abs: Real = 0.0;
        for i in 0..n {
            for j in 0..m {
                if j < n && i < m {
                    max_abs = max_abs.max((matrix[[i, j]] - matrix[[j, i]]).abs());
                }
            }
        }
        max_abs
    }

    fn read_direct_binary_matrix(path: &Path, n: usize) -> Array2<Real> {
        let bytes =
            fs::read(path).unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
        assert_eq!(
            bytes.len(),
            n * n * 8,
            "unexpected matrix byte count for {}",
            path.display()
        );
        let mut matrix = Array2::<Real>::zeros((n, n));
        for col in 0..n {
            for row in 0..n {
                let start = 8 * (col * n + row);
                let mut raw = [0u8; 8];
                raw.copy_from_slice(&bytes[start..start + 8]);
                matrix[[row, col]] = Real::from_le_bytes(raw);
            }
        }
        matrix
    }

    fn fe3o4_restricted_fixture_from_density(
        density_total: Array2<Real>,
    ) -> Fe3o4FixedDensityFockFixture {
        let mut structure = fe3o4_fieldgen_test_structure();
        structure.num_unpaired = 0;
        let model = crate::xtb::GxtbModel::from_gxtb_tables(&structure).unwrap();
        let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();
        let prepared = model
            .prepare_pre_scf_components_with_explicit_translations(
                &structure,
                0.0,
                translations.view(),
            )
            .unwrap();
        let coordination_numbers = prepared.state.coordination_numbers().internal().to_vec();
        let density_beta = Array2::<Real>::zeros(density_total.dim());
        Fe3o4FixedDensityFockFixture {
            structure,
            basis: prepared.h0_basis,
            integrals: prepared.integrals,
            density_alpha: density_total.clone(),
            density_beta,
            density_total,
            coordination_numbers,
            translations,
        }
    }

    #[test]
    #[cfg(feature = "binary-audit-tests")]
    // Opt-in: requires TB_GXTB_BINARY_COMPONENT_DUMP_DIR from the xtb ptrace dumper
    fn fe3o4_direct_binary_component_matrices_reassemble_binary_cycle2_fock() {
        let dump_dir = std::env::var("TB_GXTB_BINARY_COMPONENT_DUMP_DIR")
            .expect("set TB_GXTB_BINARY_COMPONENT_DUMP_DIR to binary_component_dump_cycle2_full");
        let dump_dir = PathBuf::from(dump_dir);
        let n = 43usize;
        let h0 = read_direct_binary_matrix(&dump_dir.join("binary_ints_hamiltonian.bin"), n);
        let h1 = read_direct_binary_matrix(&dump_dir.join("binary_after_addpot_h1.bin"), n);
        let fixture = fe3o4_fixed_density_fock_fixture();
        let overlap =
            read_direct_binary_fortran_array2(&dump_dir.join("binary_ints_overlap.bin"), n, n);
        let dipole =
            read_direct_binary_fortran_array3(&dump_dir.join("binary_ints_dipole.bin"), 3, n, n);
        let quadrupole = read_direct_binary_fortran_array3(
            &dump_dir.join("binary_ints_quadrupole.bin"),
            6,
            n,
            n,
        );
        let mut component_sum = Array2::<Real>::zeros((n, n));
        for component in [
            "tb1",
            "charge",
            "aes",
            "tb3_twobody",
            "tb4",
            "d4",
            "exchange",
            "repulsion",
            "spin",
        ] {
            let matrix = direct_binary_component_matrix(
                &dump_dir,
                component,
                &fixture.basis,
                &overlap,
                &dipole,
                &quadrupole,
            );
            let sym = max_matrix_antisymmetry(matrix.view());
            println!(
                "direct binary component {component}: frob={:.16e} max={:.16e} trace={:.16e} sym={sym:.16e}",
                matrix_frobenius(matrix.view()),
                matrix_max_abs(matrix.view()),
                (0..n).map(|i| matrix[[i, i]]).sum::<Real>(),
            );
            assert!(
                sym < 1.0e-12,
                "direct binary component {component} is not symmetric: {sym:e}"
            );
            component_sum += &matrix;
        }

        let target = &h1 - &h0;
        let (frob, max_abs, imax) = residual_stats(component_sum.view(), target.view());
        println!(
            "direct binary component matrix reassembly: frob={frob:.16e} max={max_abs:.16e} imax={imax:?} target_frob={:.16e} sum_frob={:.16e}",
            matrix_frobenius(target.view()),
            matrix_frobenius(component_sum.view()),
        );
        assert!(
            frob < 5.0e-12 && max_abs < 2.0e-12,
            "direct binary component matrices do not reassemble binary cycle-2 Fock update: frob={frob:e} max={max_abs:e} imax={imax:?}"
        );
    }

    #[test]
    #[cfg(feature = "binary-audit-tests")]
    // Opt-in: requires TB_GXTB_BINARY_COMPONENT_DUMP_DIR from the xtb ptrace dumper
    fn fe3o4_direct_binary_component_matrices_compare_current_rust_status() {
        let dump_dir = std::env::var("TB_GXTB_BINARY_COMPONENT_DUMP_DIR")
            .expect("set TB_GXTB_BINARY_COMPONENT_DUMP_DIR to binary_component_dump_cycle2_full");
        let dump_dir = PathBuf::from(dump_dir);
        let n = 43usize;
        let density = read_direct_binary_matrix(&dump_dir.join("binary_wfn_cycle_density.bin"), n);
        let fixture = fe3o4_restricted_fixture_from_density(density.clone());
        let overlap =
            read_direct_binary_fortran_array2(&dump_dir.join("binary_ints_overlap.bin"), n, n);
        let dipole =
            read_direct_binary_fortran_array3(&dump_dir.join("binary_ints_dipole.bin"), 3, n, n);
        let quadrupole = read_direct_binary_fortran_array3(
            &dump_dir.join("binary_ints_quadrupole.bin"),
            6,
            n,
            n,
        );

        let (_, rust_tb1) =
            charge_component_energy_and_fock(ChargeFockComponent::Tb1Onsite, &fixture, &density);

        let (_, rust_tb1_offsite) =
            charge_component_energy_and_fock(ChargeFockComponent::Tb1Offsite, &fixture, &density);
        let (_, rust_tb2) =
            charge_component_energy_and_fock(ChargeFockComponent::Tb2, &fixture, &density);
        let rust_charge = &rust_tb1_offsite + &rust_tb2;

        let (_, rust_aes) = charge_component_energy_and_fock(
            ChargeFockComponent::AesBinaryActive,
            &fixture,
            &density,
        );
        let (_, rust_tb3) =
            charge_component_energy_and_fock(ChargeFockComponent::Tb3, &fixture, &density);
        let (_, rust_tb4) =
            charge_component_energy_and_fock(ChargeFockComponent::Tb4, &fixture, &density);
        let (_, rust_exchange) =
            dense_exchange_energy_and_fock(DenseExchangeComponent::MfxPlusOfx, &fixture, &density);

        let comparisons = [
            ("tb1", rust_tb1),
            ("charge", rust_charge),
            ("aes", rust_aes),
            ("tb3_twobody", rust_tb3),
            ("tb4", rust_tb4),
            ("exchange", rust_exchange),
        ];

        let mut observed = Vec::new();
        for (label, rust_matrix) in comparisons {
            let binary_matrix = direct_binary_component_matrix(
                &dump_dir,
                label,
                &fixture.basis,
                &overlap,
                &dipole,
                &quadrupole,
            );
            let (frob, max_abs, imax) = residual_stats(rust_matrix.view(), binary_matrix.view());
            println!(
                "current Rust vs direct binary component {label}: frob={frob:.16e} max={max_abs:.16e} imax={imax:?} rust_frob={:.16e} binary_frob={:.16e}",
                matrix_frobenius(rust_matrix.view()),
                matrix_frobenius(binary_matrix.view()),
            );
            assert!(frob.is_finite() && max_abs.is_finite());
            observed.push((label, frob, max_abs));
        }

        let tb1 = observed
            .iter()
            .find(|(label, _, _)| *label == "tb1")
            .unwrap();
        let charge = observed
            .iter()
            .find(|(label, _, _)| *label == "charge")
            .unwrap();
        let exchange = observed
            .iter()
            .find(|(label, _, _)| *label == "exchange")
            .unwrap();

        assert!(
            tb1.1 < 5.0 && charge.1 < 30.0 && exchange.1 < 20.0,
            "direct component comparison exploded: tb1={:e} charge={:e} exchange={:e}",
            tb1.1,
            charge.1,
            exchange.1,
        );
    }

    fn write_matrix_tsv_for_direct_parity(path: &std::path::Path, matrix: &Array2<Real>) {
        let mut file = std::fs::File::create(path).unwrap();
        use std::io::Write;
        let (n, m) = matrix.dim();
        for i in 0..n {
            for j in 0..m {
                if j > 0 {
                    write!(file, "\t").unwrap();
                }
                write!(file, "{:.17e}", matrix[[i, j]]).unwrap();
            }
            writeln!(file).unwrap();
        }
    }

    fn write_matrix_pair_tsv_for_direct_parity(
        path_alpha: &std::path::Path,
        path_beta: &std::path::Path,
        matrices: &[Array2<Real>],
    ) {
        assert_eq!(matrices.len(), 2);
        write_matrix_tsv_for_direct_parity(path_alpha, &matrices[0]);
        write_matrix_tsv_for_direct_parity(path_beta, &matrices[1]);
    }

    fn write_vector_tsv_for_direct_parity(path: &std::path::Path, values: &[Real]) {
        let mut file = std::fs::File::create(path).unwrap();
        use std::io::Write;
        for (idx, value) in values.iter().enumerate() {
            if idx > 0 {
                write!(file, "\t").unwrap();
            }
            write!(file, "{:.17e}", value).unwrap();
        }
        writeln!(file).unwrap();
    }

    fn write_array1_tsv_for_direct_parity(
        path: &std::path::Path,
        values: ndarray::ArrayView1<'_, Real>,
    ) {
        let mut file = std::fs::File::create(path).unwrap();
        use std::io::Write;
        for (idx, value) in values.iter().enumerate() {
            if idx > 0 {
                write!(file, "\t").unwrap();
            }
            write!(file, "{:.17e}", value).unwrap();
        }
        writeln!(file).unwrap();
    }

    fn read_fortran_density_pair_bin_for_direct_parity(
        path: &std::path::Path,
        n: usize,
    ) -> (Array2<Real>, Array2<Real>) {
        let bytes = std::fs::read(path).unwrap_or_else(|err| {
            panic!(
                "failed to read binary density snapshot {}: {err}",
                path.display()
            )
        });
        let expected = 2 * n * n * std::mem::size_of::<Real>();
        assert_eq!(
            bytes.len(),
            expected,
            "unexpected binary density snapshot byte length for {}: got {} expected {}",
            path.display(),
            bytes.len(),
            expected
        );

        let mut values = Vec::<Real>::with_capacity(2 * n * n);
        for chunk in bytes.chunks_exact(8) {
            let mut word = [0_u8; 8];
            word.copy_from_slice(chunk);
            values.push(f64::from_le_bytes(word) as Real);
        }

        let mut alpha = Array2::<Real>::zeros((n, n));
        let mut beta = Array2::<Real>::zeros((n, n));
        for spin in 0..2 {
            for col in 0..n {
                for row in 0..n {
                    let idx = spin * n * n + row + col * n;
                    if spin == 0 {
                        alpha[[row, col]] = values[idx];
                    } else {
                        beta[[row, col]] = values[idx];
                    }
                }
            }
        }
        (alpha, beta)
    }

    fn maybe_override_fixture_density_from_binary_snapshot(
        mut fixture: Fe3o4FixedDensityFockFixture,
    ) -> Fe3o4FixedDensityFockFixture {
        let Some(path) = std::env::var_os("TB_GXTB_FIXED_DENSITY_BINARY_DENSITY_BIN") else {
            return fixture;
        };
        let path = std::path::PathBuf::from(path);
        let n = fixture.basis.nao;
        let (alpha, beta) = read_fortran_density_pair_bin_for_direct_parity(&path, n);
        fixture.density_alpha = alpha;
        fixture.density_beta = beta;
        fixture.density_total = &fixture.density_alpha + &fixture.density_beta;
        fixture
    }

    fn dense_exchange_spin_focks_for_direct_parity(
        component: DenseExchangeComponent,
        fixture: &Fe3o4FixedDensityFockFixture,
    ) -> Vec<Array2<Real>> {
        let mut fock = vec![
            Array2::<Real>::zeros(fixture.density_alpha.dim()),
            Array2::<Real>::zeros(fixture.density_beta.dim()),
        ];
        let density_channels = vec![fixture.density_alpha.clone(), fixture.density_beta.clone()];
        let wfn = make_wavefunction_for_density(fixture, &density_channels);
        let input = DenseFockInput {
            structure: &fixture.structure,
            basis: &fixture.basis,
            overlap: &fixture.integrals.overlap,
            density: &density_channels,
            nspin: 2,
            charge_shell_charges: wfn.qsh.first().map(|charges| charges.view()),
        };

        match component {
            DenseExchangeComponent::Mfx => {
                let mut mfx = crate::xtb::gxtb_exchange::GxtbMfxDenseFock::from_gxtb_tables_with_gxtb_defaults(
                    &fixture.structure,
                    &fixture.basis,
                )
                .unwrap();
                mfx.add_fock(input, &mut fock).unwrap();
            }
            DenseExchangeComponent::Ofx => {
                let mut ofx = crate::xtb::gxtb_exchange::GxtbOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(
                    &fixture.structure,
                    &fixture.basis,
                )
                .unwrap();
                ofx.add_fock(input, &mut fock).unwrap();
            }
            DenseExchangeComponent::MfxPlusOfx => {
                let mfx = crate::xtb::gxtb_exchange::GxtbMfxDenseFock::from_gxtb_tables_with_gxtb_defaults(
                    &fixture.structure,
                    &fixture.basis,
                )
                .unwrap();
                let ofx = crate::xtb::gxtb_exchange::GxtbOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(
                    &fixture.structure,
                    &fixture.basis,
                )
                .unwrap();
                let mut exchange =
                    crate::xtb::gxtb_exchange::GxtbMfxOfxDenseFock::new(mfx, ofx).unwrap();
                exchange.add_fock(input, &mut fock).unwrap();
            }
        }
        fock
    }

    #[test]
    fn fe3o4_dump_fixed_density_component_matrices_for_binary_parity() {
        let Some(out_dir) = std::env::var_os("TB_GXTB_DUMP_FIXED_DENSITY_COMPONENT_DIR") else {
            return;
        };
        let out_dir = std::path::PathBuf::from(out_dir);
        std::fs::create_dir_all(&out_dir).unwrap();

        let fixture =
            maybe_override_fixture_density_from_binary_snapshot(fe3o4_fixed_density_fock_fixture());

        let q_wfn = make_wavefunction_for_density(
            &fixture,
            &[fixture.density_alpha.clone(), fixture.density_beta.clone()],
        );
        for ispin in 0..q_wfn.qat.len() {
            write_array1_tsv_for_direct_parity(
                &out_dir.join(format!("rust_qat_spin{ispin}.tsv")),
                q_wfn.qat[ispin].view(),
            );
            write_array1_tsv_for_direct_parity(
                &out_dir.join(format!("rust_qsh_spin{ispin}.tsv")),
                q_wfn.qsh[ispin].view(),
            );
        }
        write_vector_tsv_for_direct_parity(
            &out_dir.join("rust_density_trace_ps.tsv"),
            &[
                trace_of_product(
                    fixture.density_alpha.view(),
                    fixture.integrals.overlap.view(),
                ),
                trace_of_product(
                    fixture.density_beta.view(),
                    fixture.integrals.overlap.view(),
                ),
                trace_of_product(
                    fixture.density_total.view(),
                    fixture.integrals.overlap.view(),
                ),
            ],
        );
        write_matrix_tsv_for_direct_parity(
            &out_dir.join("rust_overlap.tsv"),
            &fixture.integrals.overlap,
        );
        let shell_map: Vec<Real> = (0..fixture.basis.nao)
            .map(|iao| fixture.basis.ao2sh[iao] as Real)
            .collect();
        write_vector_tsv_for_direct_parity(&out_dir.join("rust_ao_to_shell.tsv"), &shell_map);
        let ao_atom_map: Vec<Real> = (0..fixture.basis.nao)
            .map(|iao| fixture.basis.ao2at[iao] as Real)
            .collect();
        write_vector_tsv_for_direct_parity(&out_dir.join("rust_ao_to_atom.tsv"), &ao_atom_map);
        let shell_atom_map: Vec<Real> = (0..fixture.basis.nsh)
            .map(|ish| fixture.basis.sh2at[ish] as Real)
            .collect();
        write_vector_tsv_for_direct_parity(
            &out_dir.join("rust_shell_to_atom.tsv"),
            &shell_atom_map,
        );

        let mut scalar_sum = Array2::<Real>::zeros(fixture.density_total.dim());
        for component in [
            ChargeFockComponent::Tb1Onsite,
            ChargeFockComponent::Tb1Offsite,
            ChargeFockComponent::Tb2,
            ChargeFockComponent::Tb3,
            ChargeFockComponent::Tb4,
        ] {
            let (_, fock) =
                charge_component_energy_and_fock(component, &fixture, &fixture.density_total);
            let label = match component {
                ChargeFockComponent::Tb1Onsite => "tb1_onsite",
                ChargeFockComponent::Tb1Offsite => "tb1_offsite",
                ChargeFockComponent::Tb2 => "tb2",
                ChargeFockComponent::Tb3 => "tb3",
                ChargeFockComponent::Tb4 => "tb4",
                _ => unreachable!(),
            };
            write_matrix_tsv_for_direct_parity(&out_dir.join(format!("rust_{label}.tsv")), &fock);
            scalar_sum += &fock;
        }
        write_matrix_tsv_for_direct_parity(
            &out_dir.join("rust_scalar_sum_tb1_tb2_tb3_tb4.tsv"),
            &scalar_sum,
        );

        let (_, aes_fock) = charge_component_energy_and_fock(
            ChargeFockComponent::AesBinaryActive,
            &fixture,
            &fixture.density_total,
        );
        write_matrix_tsv_for_direct_parity(&out_dir.join("rust_aes_binary_active.tsv"), &aes_fock);

        let (_, spin_magnet_fock) =
            spin_energy_and_magnet_fock(&fixture, &fixture.density_alpha, &fixture.density_beta);
        write_matrix_tsv_for_direct_parity(
            &out_dir.join("rust_spin_magnet.tsv"),
            &spin_magnet_fock,
        );

        let mfx =
            dense_exchange_spin_focks_for_direct_parity(DenseExchangeComponent::Mfx, &fixture);
        let ofx =
            dense_exchange_spin_focks_for_direct_parity(DenseExchangeComponent::Ofx, &fixture);
        let mfx_ofx = dense_exchange_spin_focks_for_direct_parity(
            DenseExchangeComponent::MfxPlusOfx,
            &fixture,
        );
        write_matrix_pair_tsv_for_direct_parity(
            &out_dir.join("rust_mfx_alpha.tsv"),
            &out_dir.join("rust_mfx_beta.tsv"),
            &mfx,
        );
        write_matrix_pair_tsv_for_direct_parity(
            &out_dir.join("rust_ofx_alpha.tsv"),
            &out_dir.join("rust_ofx_beta.tsv"),
            &ofx,
        );
        write_matrix_pair_tsv_for_direct_parity(
            &out_dir.join("rust_mfx_ofx_alpha.tsv"),
            &out_dir.join("rust_mfx_ofx_beta.tsv"),
            &mfx_ofx,
        );

        let mut component_sum = scalar_sum.clone();
        component_sum += &aes_fock;
        component_sum += &mfx_ofx[0];
        write_matrix_tsv_for_direct_parity(
            &out_dir.join("rust_component_sum_charge_channel_plus_exchange_alpha.tsv"),
            &component_sum,
        );

        println!(
            "direct parity component dump: out={} scalar_frob={:.16e} aes_frob={:.16e} spin_frob={:.16e} mfx_ofx_alpha_frob={:.16e} mfx_ofx_beta_frob={:.16e}",
            out_dir.display(),
            matrix_frobenius(scalar_sum.view()),
            matrix_frobenius(aes_fock.view()),
            matrix_frobenius(spin_magnet_fock.view()),
            matrix_frobenius(mfx_ofx[0].view()),
            matrix_frobenius(mfx_ofx[1].view()),
        );
    }

    fn read_direct_binary_vector(path: &Path, n: usize) -> Array1<Real> {
        let bytes =
            fs::read(path).unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
        assert_eq!(
            bytes.len(),
            n * 8,
            "unexpected vector byte count for {}",
            path.display()
        );
        let mut vector = Array1::<Real>::zeros(n);
        for i in 0..n {
            let start = 8 * i;
            let mut raw = [0u8; 8];
            raw.copy_from_slice(&bytes[start..start + 8]);
            vector[i] = Real::from_le_bytes(raw);
        }
        vector
    }

    fn vector_residual_stats(
        lhs: ArrayView1<'_, Real>,
        rhs: ArrayView1<'_, Real>,
    ) -> (Real, Real, usize) {
        assert_eq!(lhs.len(), rhs.len());
        let mut frob2 = 0.0;
        let mut max_abs = 0.0;
        let mut imax = 0usize;
        for i in 0..lhs.len() {
            let diff = lhs[i] - rhs[i];
            frob2 += diff * diff;
            if diff.abs() > max_abs {
                max_abs = diff.abs();
                imax = i;
            }
        }
        (frob2.sqrt(), max_abs, imax)
    }

    fn shell_scalar_fock_from_shell_potential_and_overlap(
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        shell_potential: ArrayView1<'_, Real>,
    ) -> Array2<Real> {
        assert_eq!(overlap.dim(), (basis.nao, basis.nao));
        assert_eq!(shell_potential.len(), basis.nsh);
        let mut matrix = Array2::<Real>::zeros((basis.nao, basis.nao));
        for imu in 0..basis.nao {
            let ish = basis.ao2sh[imu];
            for inu in 0..basis.nao {
                let jsh = basis.ao2sh[inu];
                matrix[[imu, inu]] =
                    -0.5 * overlap[[imu, inu]] * (shell_potential[ish] + shell_potential[jsh]);
            }
        }
        matrix
    }

    fn direct_binary_dump_dir() -> PathBuf {
        if let Some(path) = std::env::var_os("TB_GXTB_DIRECT_BINARY_DUMP_DIR") {
            return PathBuf::from(path);
        }
        if let Some(path) = std::env::var_os("TB_GXTB_BINARY_COMPONENT_DUMP_DIR") {
            return PathBuf::from(path);
        }
        panic!("set TB_GXTB_DIRECT_BINARY_DUMP_DIR or TB_GXTB_BINARY_COMPONENT_DUMP_DIR");
    }

    fn read_direct_binary_values(path: &std::path::Path) -> Vec<Real> {
        let bytes = std::fs::read(path).unwrap_or_else(|err| {
            panic!(
                "failed to read direct-binary dump {}: {err}",
                path.display()
            )
        });
        assert_eq!(
            bytes.len() % std::mem::size_of::<Real>(),
            0,
            "direct-binary dump {} has non-f64 byte count {}",
            path.display(),
            bytes.len()
        );
        let mut values = Vec::<Real>::with_capacity(bytes.len() / 8);
        for chunk in bytes.chunks_exact(8) {
            let mut word = [0_u8; 8];
            word.copy_from_slice(chunk);
            values.push(f64::from_le_bytes(word) as Real);
        }
        values
    }

    fn read_direct_binary_fortran_array2(
        path: &std::path::Path,
        nrow: usize,
        ncol: usize,
    ) -> Array2<Real> {
        let values = read_direct_binary_values(path);
        assert_eq!(
            values.len(),
            nrow * ncol,
            "unexpected element count for {}",
            path.display()
        );
        let mut matrix = Array2::<Real>::zeros((nrow, ncol));
        for col in 0..ncol {
            for row in 0..nrow {
                matrix[[row, col]] = values[row + col * nrow];
            }
        }
        matrix
    }

    fn read_direct_binary_fortran_array3(
        path: &std::path::Path,
        n0: usize,
        n1: usize,
        n2: usize,
    ) -> ndarray::Array3<Real> {
        let values = read_direct_binary_values(path);
        assert_eq!(
            values.len(),
            n0 * n1 * n2,
            "unexpected element count for {}",
            path.display()
        );
        let mut array = ndarray::Array3::<Real>::zeros((n0, n1, n2));
        for k in 0..n2 {
            for j in 0..n1 {
                for i in 0..n0 {
                    array[[i, j, k]] = values[i + j * n0 + k * n0 * n1];
                }
            }
        }
        array
    }

    fn direct_binary_component_scalar_potential(
        dir: &std::path::Path,
        component: &str,
        basis: &BasisSet,
    ) -> Vec<Real> {
        let nat = basis.nsh_at.len();
        let nsh = basis.nsh;
        let nao = basis.nao;
        let vat = read_direct_binary_fortran_array2(
            &dir.join(format!("{component}_vat_delta.bin")),
            nat,
            1,
        );
        let vsh = read_direct_binary_fortran_array2(
            &dir.join(format!("{component}_vsh_delta.bin")),
            nsh,
            1,
        );
        let vao = read_direct_binary_fortran_array2(
            &dir.join(format!("{component}_vao_delta.bin")),
            nao,
            1,
        );

        (0..nao)
            .map(|iao| vat[[basis.ao2at[iao], 0]] + vsh[[basis.ao2sh[iao], 0]] + vao[[iao, 0]])
            .collect()
    }

    fn direct_binary_scalar_component_matrix(
        overlap: &Array2<Real>,
        potential: &[Real],
    ) -> Array2<Real> {
        let n = overlap.nrows();
        assert_eq!(overlap.ncols(), n);
        assert_eq!(potential.len(), n);
        let mut matrix = Array2::<Real>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                matrix[[i, j]] = -0.5 * overlap[[i, j]] * (potential[i] + potential[j]);
            }
        }
        matrix
    }

    fn direct_binary_multipole_component_matrix(
        dir: &std::path::Path,
        component: &str,
        basis: &BasisSet,
        dipole: &ndarray::Array3<Real>,
        quadrupole: &ndarray::Array3<Real>,
    ) -> Array2<Real> {
        let nat = basis.nsh_at.len();
        let nao = basis.nao;
        let vdp = read_direct_binary_fortran_array3(
            &dir.join(format!("{component}_vdp_delta.bin")),
            3,
            nat,
            1,
        );
        let vqp = read_direct_binary_fortran_array3(
            &dir.join(format!("{component}_vqp_delta.bin")),
            6,
            nat,
            1,
        );
        let mut matrix = Array2::<Real>::zeros((nao, nao));
        for i in 0..nao {
            let ai = basis.ao2at[i];
            for j in 0..nao {
                let aj = basis.ao2at[j];
                let mut value = 0.0;
                for xyz in 0..3 {
                    value -= 0.5
                        * (dipole[[xyz, i, j]] * vdp[[xyz, aj, 0]]
                            + dipole[[xyz, j, i]] * vdp[[xyz, ai, 0]]);
                }
                for q in 0..6 {
                    value -= 0.5
                        * (quadrupole[[q, i, j]] * vqp[[q, aj, 0]]
                            + quadrupole[[q, j, i]] * vqp[[q, ai, 0]]);
                }
                matrix[[i, j]] = value;
            }
        }
        matrix
    }

    fn direct_binary_kao_component_matrix(
        dir: &std::path::Path,
        component: &str,
        nao: usize,
    ) -> Array2<Real> {
        let kao = read_direct_binary_fortran_array3(
            &dir.join(format!("{component}_kao_delta.bin")),
            nao,
            nao,
            1,
        );
        let mut matrix = Array2::<Real>::zeros((nao, nao));
        for j in 0..nao {
            for i in 0..nao {
                matrix[[i, j]] = kao[[i, j, 0]];
            }
        }
        matrix
    }

    fn direct_binary_component_matrix(
        dir: &std::path::Path,
        component: &str,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        dipole: &ndarray::Array3<Real>,
        quadrupole: &ndarray::Array3<Real>,
    ) -> Array2<Real> {
        let potential = direct_binary_component_scalar_potential(dir, component, basis);
        let mut matrix = direct_binary_scalar_component_matrix(overlap, &potential);
        matrix +=
            &direct_binary_multipole_component_matrix(dir, component, basis, dipole, quadrupole);
        matrix += &direct_binary_kao_component_matrix(dir, component, basis.nao);
        matrix
    }

    fn assert_component_stats(
        label: &str,
        matrix: &Array2<Real>,
        expected_frob: Real,
        expected_max: Real,
        expected_trace: Real,
        tol: Real,
    ) {
        let frob = matrix_frobenius(matrix.view());
        let max_abs = matrix_max_abs(matrix.view());
        let trace = (0..matrix.nrows()).map(|i| matrix[[i, i]]).sum::<Real>();
        let asym = max_matrix_antisymmetry(matrix.view());
        println!(
            "direct binary {label}: frob={frob:.16e} max={max_abs:.16e} trace={trace:.16e} asym={asym:.16e}"
        );
        assert!(
            (frob - expected_frob).abs() < tol,
            "{label} Frobenius mismatch: got {frob:e}, expected {expected_frob:e}"
        );
        assert!(
            (max_abs - expected_max).abs() < tol,
            "{label} max mismatch: got {max_abs:e}, expected {expected_max:e}"
        );
        assert!(
            (trace - expected_trace).abs() < tol,
            "{label} trace mismatch: got {trace:e}, expected {expected_trace:e}"
        );
        assert!(asym < 5.0e-13, "{label} matrix is not symmetric: {asym:e}");
    }

    fn direct_binary_fe3o4_maps_and_integrals() -> (
        BasisSet,
        Array2<Real>,
        ndarray::Array3<Real>,
        ndarray::Array3<Real>,
        std::path::PathBuf,
    ) {
        let dir = direct_binary_dump_dir();
        let fixture = fe3o4_fixed_density_fock_fixture();
        let nao = fixture.basis.nao;
        let overlap =
            read_direct_binary_fortran_array2(&dir.join("binary_ints_overlap.bin"), nao, nao);
        let dipole =
            read_direct_binary_fortran_array3(&dir.join("binary_ints_dipole.bin"), 3, nao, nao);
        let quadrupole =
            read_direct_binary_fortran_array3(&dir.join("binary_ints_quadrupole.bin"), 6, nao, nao);
        (fixture.basis, overlap, dipole, quadrupole, dir)
    }

    #[test]
    #[cfg(feature = "binary-audit-tests")]
    // Opt-in: requires TB_GXTB_BINARY_COMPONENT_DUMP_DIR from the xtb ptrace dumper
    fn fe3o4_direct_binary_charge_component_matches_recovered_binary_semantics() {
        let dump_dir = direct_binary_dump_dir();
        let n = 43usize;
        let density = read_direct_binary_matrix(&dump_dir.join("binary_wfn_cycle_density.bin"), n);
        let fixture = fe3o4_restricted_fixture_from_density(density);

        let bin_qsh = read_direct_binary_vector(
            &dump_dir.join("binary_wfn_cycle_qsh.bin"),
            fixture.basis.nsh,
        );
        let bin_vsh =
            read_direct_binary_vector(&dump_dir.join("charge_vsh_delta.bin"), fixture.basis.nsh);

        let first_order =
            crate::xtb::gxtb_shell_tb::GxtbFirstOrderShellTb::from_gxtb_tables_with_discontinuity_mode(
                &fixture.structure,
                &fixture.basis,
                &fixture.coordination_numbers,
                crate::xtb::gxtb_shell_tb::GxtbTb1DiscontinuityMode::BinaryHalf,
            )
            .unwrap();
        let second_order = crate::xtb::GxtbSecondOrderShellTb::from_gxtb_tables(
            &fixture.structure,
            &fixture.basis,
            &fixture.coordination_numbers,
        )
        .unwrap();
        let mut released_component_coulomb = second_order.effective_coulomb().clone();
        released_component_coulomb.charge.hubbard_screening = None;
        let mut released_component_cache = crate::coulomb::shell::shell_coulomb_cache(
            &released_component_coulomb,
            &fixture.structure,
            &fixture.basis,
        )
        .unwrap();
        let mut recovered_vsh = Array1::zeros(fixture.basis.nsh);
        released_component_cache
            .accumulate_potential_into(&bin_qsh, recovered_vsh.view_mut())
            .unwrap();
        recovered_vsh += &first_order
            .offsite_potential_from_kernel(&fixture.basis, released_component_cache.amat())
            .unwrap();
        let (v_frob, v_max, v_imax) = vector_residual_stats(recovered_vsh.view(), bin_vsh.view());
        println!(
            "direct binary charge potential recovered: frob={v_frob:.16e} max={v_max:.16e} imax={v_imax}"
        );
        assert!(
            v_frob < 5.0e-12 && v_max < 2.0e-12,
            "recovered binary charge shell potential mismatch: frob={v_frob:e} max={v_max:e} imax={v_imax}"
        );

        let overlap = read_direct_binary_matrix(&dump_dir.join("binary_ints_overlap.bin"), n);
        let recovered_fock = shell_scalar_fock_from_shell_potential_and_overlap(
            &fixture.basis,
            overlap.view(),
            recovered_vsh.view(),
        );
        let binary_fock = shell_scalar_fock_from_shell_potential_and_overlap(
            &fixture.basis,
            overlap.view(),
            bin_vsh.view(),
        );
        let (f_frob, f_max, f_imax) = residual_stats(recovered_fock.view(), binary_fock.view());
        println!(
            "direct binary charge Fock recovered: frob={f_frob:.16e} max={f_max:.16e} imax={f_imax:?} recovered_frob={:.16e} binary_frob={:.16e}",
            matrix_frobenius(recovered_fock.view()),
            matrix_frobenius(binary_fock.view()),
        );
        assert!(
            f_frob < 5.0e-12 && f_max < 2.0e-12,
            "recovered binary charge component matrix mismatch: frob={f_frob:e} max={f_max:e} imax={f_imax:?}"
        );
    }

    #[test]
    #[cfg(feature = "binary-audit-tests")]
    // Opt-in: requires TB_GXTB_BINARY_COMPONENT_DUMP_DIR from the xtb ptrace dumper
    fn fe3o4_direct_binary_fourthorder_component_matches_recovered_shell_semantics() {
        let dump_dir = direct_binary_dump_dir();
        let n = 43usize;
        let density = read_direct_binary_matrix(&dump_dir.join("binary_wfn_cycle_density.bin"), n);
        let fixture = fe3o4_restricted_fixture_from_density(density);
        let bin_qsh = read_direct_binary_vector(
            &dump_dir.join("binary_wfn_cycle_qsh.bin"),
            fixture.basis.nsh,
        );
        let bin_vsh =
            read_direct_binary_vector(&dump_dir.join("tb4_vsh_delta.bin"), fixture.basis.nsh);

        let fourth =
            crate::xtb::GxtbFourthOrderAtomTb::from_gxtb_tables(&fixture.structure, &fixture.basis)
                .unwrap();
        let recovered_vsh = fourth
            .binary_shell_resolved_potential(&fixture.basis, bin_qsh.view())
            .unwrap();

        let (v_frob, v_max, v_imax) = vector_residual_stats(recovered_vsh.view(), bin_vsh.view());
        println!(
            "direct binary TB4 shell potential recovered: frob={v_frob:.16e} max={v_max:.16e} imax={v_imax} recovered_norm={:.16e} binary_norm={:.16e}",
            recovered_vsh.dot(&recovered_vsh).sqrt(),
            bin_vsh.dot(&bin_vsh).sqrt(),
        );
        assert!(
            v_frob < 5.0e-12 && v_max < 2.0e-12,
            "recovered binary TB4 shell potential mismatch: frob={v_frob:e} max={v_max:e} imax={v_imax}"
        );

        let overlap = read_direct_binary_matrix(&dump_dir.join("binary_ints_overlap.bin"), n);
        let recovered_fock = shell_scalar_fock_from_shell_potential_and_overlap(
            &fixture.basis,
            overlap.view(),
            recovered_vsh.view(),
        );
        let binary_fock = shell_scalar_fock_from_shell_potential_and_overlap(
            &fixture.basis,
            overlap.view(),
            bin_vsh.view(),
        );
        let (f_frob, f_max, f_imax) = residual_stats(recovered_fock.view(), binary_fock.view());
        assert!(
            f_frob < 5.0e-12 && f_max < 2.0e-12,
            "recovered binary TB4 component matrix mismatch: frob={f_frob:e} max={f_max:e} imax={f_imax:?}"
        );
    }

    #[test]
    #[cfg(feature = "binary-audit-tests")]
    // Opt-in: requires TB_GXTB_BINARY_COMPONENT_DUMP_DIR from the xtb ptrace dumper
    fn fe3o4_direct_binary_thirdorder_pbc_gate_matches_zero_component() {
        let dump_dir = direct_binary_dump_dir();
        let n = 43usize;
        let density = read_direct_binary_matrix(&dump_dir.join("binary_wfn_cycle_density.bin"), n);
        let fixture = fe3o4_restricted_fixture_from_density(density);

        for field in ["vat", "vsh", "vao", "vdp", "vqp", "kao"] {
            let path = dump_dir.join(format!("tb3_twobody_{field}_delta.bin"));
            let values = fs::read(&path)
                .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
            let mut norm2 = 0.0;
            let mut max_abs = 0.0;
            for chunk in values.chunks_exact(8) {
                let mut raw = [0u8; 8];
                raw.copy_from_slice(chunk);
                let value = Real::from_le_bytes(raw);
                norm2 += value * value;
                if value.abs() > max_abs {
                    max_abs = value.abs();
                }
            }
            assert!(
                norm2.sqrt() < 1.0e-15 && max_abs < 1.0e-15,
                "binary TB3 field {field} was not zero: frob={:e} max={max_abs:e}",
                norm2.sqrt()
            );
        }

        let mode =
            crate::xtb::GxtbThirdOrderShellTb::binary_gating_for_structure(&fixture.structure);
        assert_eq!(mode, crate::xtb::GxtbThirdOrderGatingMode::BinaryPbcZero);
    }

    #[test]
    #[cfg(feature = "binary-audit-tests")]
    // Opt-in: requires TB_GXTB_DIRECT_BINARY_DUMP_DIR with the Fe3O4/PBC cycle-2 binary dump
    fn fe3o4_direct_binary_aes_component_matches_recovered_vmp_semantics() {
        let (basis, overlap, dipole, quadrupole, dir) = direct_binary_fe3o4_maps_and_integrals();
        let aes =
            direct_binary_component_matrix(&dir, "aes", &basis, &overlap, &dipole, &quadrupole);
        assert_component_stats(
            "AES",
            &aes,
            4.4715568026127156e-1,
            1.2065836221206580e-1,
            1.5413175772787782e-1,
            2.0e-14,
        );

        let scalar_only = direct_binary_scalar_component_matrix(
            &overlap,
            &direct_binary_component_scalar_potential(&dir, "aes", &basis),
        );
        let vmp_only = &aes - &scalar_only;
        assert!(
            matrix_frobenius(vmp_only.view()) > 4.0e-1,
            "AES parity must include the dipole/quadrupole vmp part"
        );
    }

    #[test]
    #[cfg(feature = "binary-audit-tests")]
    // Opt-in: requires TB_GXTB_DIRECT_BINARY_DUMP_DIR with the Fe3O4/PBC cycle-2 binary dump
    fn fe3o4_direct_binary_exchange_component_matches_recovered_kao_semantics() {
        let (basis, overlap, dipole, quadrupole, dir) = direct_binary_fe3o4_maps_and_integrals();
        let exchange = direct_binary_component_matrix(
            &dir,
            "exchange",
            &basis,
            &overlap,
            &dipole,
            &quadrupole,
        );
        assert_component_stats(
            "exchange",
            &exchange,
            2.4381539554736253e-1,
            6.2393053682636990e-2,
            -1.2073132829318410e0,
            2.0e-14,
        );

        let scalar_only = direct_binary_scalar_component_matrix(
            &overlap,
            &direct_binary_component_scalar_potential(&dir, "exchange", &basis),
        );
        let kao_only = direct_binary_kao_component_matrix(&dir, "exchange", basis.nao);
        let without_kao_residual = matrix_frobenius((&exchange - &scalar_only).view());
        assert!(
            (without_kao_residual - matrix_frobenius(kao_only.view())).abs() < 1.0e-14,
            "exchange dense kao addend is not isolated correctly"
        );
        assert!(
            matrix_frobenius(kao_only.view()) > 1.5e-1,
            "exchange parity requires the dense kao addend"
        );
    }

    #[test]
    #[cfg(feature = "binary-audit-tests")]
    // Opt-in: requires TB_GXTB_DIRECT_BINARY_DUMP_DIR with the Fe3O4/PBC cycle-2 binary dump
    fn fe3o4_direct_binary_exchange_generator_fields_reassemble_exchange_component() {
        let (basis, overlap, dipole, quadrupole, dir) = direct_binary_fe3o4_maps_and_integrals();
        let exchange_from_component = direct_binary_component_matrix(
            &dir,
            "exchange",
            &basis,
            &overlap,
            &dipole,
            &quadrupole,
        );

        let exchange_vsh =
            read_direct_binary_vector(&dir.join("exchange_vsh_delta.bin"), basis.nsh);
        let recovered_scalar = shell_scalar_fock_from_shell_potential_and_overlap(
            &basis,
            overlap.view(),
            exchange_vsh.view(),
        );
        let recovered_kao = direct_binary_kao_component_matrix(&dir, "exchange", basis.nao);
        let recovered_generator_matrix = &recovered_scalar + &recovered_kao;

        let (frob, max_abs, imax) = residual_stats(
            recovered_generator_matrix.view(),
            exchange_from_component.view(),
        );
        println!(
            "direct binary exchange generator fields: frob={frob:.16e} max={max_abs:.16e} imax={imax:?} scalar_frob={:.16e} kao_frob={:.16e}",
            matrix_frobenius(recovered_scalar.view()),
            matrix_frobenius(recovered_kao.view())
        );
        assert!(
            frob < 5.0e-14 && max_abs < 5.0e-15,
            "exchange generator field reassembly mismatch: frob={frob:e} max={max_abs:e} imax={imax:?}"
        );

        let density =
            read_direct_binary_matrix(&dir.join("binary_wfn_cycle_density.bin"), basis.nao);
        let fixture = fe3o4_restricted_fixture_from_density(density);
        let (_, paper_exchange) = dense_exchange_energy_and_fock(
            DenseExchangeComponent::MfxPlusOfx,
            &fixture,
            &fixture.density_total,
        );
        let paper_residual = matrix_frobenius((&paper_exchange - &exchange_from_component).view());
        println!(
            "paper MFX+OFX vs recovered binary exchange generator residual={paper_residual:.16e}"
        );
        assert!(
            paper_residual > 1.0e-1,
            "paper MFX+OFX unexpectedly already equals the binary exchange generator"
        );
    }

    #[test]
    #[cfg(feature = "binary-audit-tests")]
    // Opt-in: requires TB_GXTB_DIRECT_BINARY_DUMP_DIR with the Fe3O4/PBC cycle-2 binary dump
    fn fe3o4_direct_binary_d4_and_repulsion_components_match_scalar_vat_semantics() {
        let (basis, overlap, dipole, quadrupole, dir) = direct_binary_fe3o4_maps_and_integrals();
        let d4 = direct_binary_component_matrix(&dir, "d4", &basis, &overlap, &dipole, &quadrupole);
        assert_component_stats(
            "D4",
            &d4,
            4.6176966030493100e-3,
            1.2513761371701932e-3,
            -2.3976864936790030e-2,
            2.0e-15,
        );

        let repulsion = direct_binary_component_matrix(
            &dir,
            "repulsion",
            &basis,
            &overlap,
            &dipole,
            &quadrupole,
        );
        assert_component_stats(
            "repulsion",
            &repulsion,
            3.8735312709627674e-3,
            1.2984113887903304e-3,
            -1.3002416612251008e-2,
            2.0e-15,
        );
    }

    #[test]
    #[cfg(feature = "binary-audit-tests")]
    // Opt-in: requires TB_GXTB_DIRECT_BINARY_DUMP_DIR with the Fe3O4/PBC cycle-2 binary dump
    fn fe3o4_direct_binary_high_value_components_reassemble_binary_fock_update() {
        let (basis, overlap, dipole, quadrupole, dir) = direct_binary_fe3o4_maps_and_integrals();
        let nao = basis.nao;
        let h0 =
            read_direct_binary_fortran_array2(&dir.join("binary_ints_hamiltonian.bin"), nao, nao);
        let h1_after =
            read_direct_binary_fortran_array2(&dir.join("binary_after_addpot_h1.bin"), nao, nao);

        let mut component_sum = Array2::<Real>::zeros((nao, nao));
        for component in [
            "tb1",
            "charge",
            "aes",
            "tb3_twobody",
            "tb4",
            "d4",
            "exchange",
            "repulsion",
        ] {
            component_sum += &direct_binary_component_matrix(
                &dir,
                component,
                &basis,
                &overlap,
                &dipole,
                &quadrupole,
            );
        }

        let target = &h1_after - &h0;
        let (frob, max_abs, imax) = residual_stats(component_sum.view(), target.view());
        println!(
            "direct binary high-value component reassembly: frob={frob:.16e} max={max_abs:.16e} imax={imax:?} sum_frob={:.16e} target_frob={:.16e}",
            matrix_frobenius(component_sum.view()),
            matrix_frobenius(target.view())
        );
        assert!(
            frob < 2.0e-14 && max_abs < 2.0e-15,
            "direct binary component sum does not reassemble H1-H0: frob={frob:e} max={max_abs:e} imax={imax:?}"
        );
    }
    #[test]
    fn gxtb_addanisotropich1_matrix_replays_recovered_binary_three_loop_contract() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Helium],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::from_atom_cgtos(
            &structure,
            vec![
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.0],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                }],
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.2],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                }],
            ],
        )
        .unwrap();

        let scalar_potential = array![0.4, -0.25];
        let scalar_integral = array![[1.0, 0.11], [0.11, 1.0]];
        let vector_potential = array![[0.3, -0.4, 0.5], [-0.2, 0.7, -0.6]];
        let vector_integrals = [
            array![[0.0, 0.21], [0.21, 0.0]],
            array![[0.0, -0.13], [-0.13, 0.0]],
            array![[0.0, 0.08], [0.08, 0.0]],
        ];
        let quadrupole_potential = array![
            [0.10, -0.20, 0.30, -0.40, 0.50, -0.60],
            [-0.05, 0.15, -0.25, 0.35, -0.45, 0.55]
        ];
        let quadrupole_integrals = [
            array![[0.0, 0.031], [0.031, 0.0]],
            array![[0.0, -0.027], [-0.027, 0.0]],
            array![[0.0, 0.019], [0.019, 0.0]],
            array![[0.0, -0.011], [-0.011, 0.0]],
            array![[0.0, 0.007], [0.007, 0.0]],
            array![[0.0, -0.005], [-0.005, 0.0]],
        ];

        let mut actual = Array2::zeros((basis.nao(), basis.nao()));
        apply_gxtb_addanisotropich1_matrix(
            &mut actual,
            &basis,
            GxtbAddAnisotropicH1MatrixSources {
                scalar_potential: Some(scalar_potential.view()),
                scalar_integral: Some(scalar_integral.view()),
                vector_potential: Some(vector_potential.view()),
                vector_integrals: Some(&vector_integrals),
                quadrupole_potential: Some(quadrupole_potential.view()),
                quadrupole_integrals: Some(&quadrupole_integrals),
            },
        )
        .unwrap();

        // The decompiled addanisotropich1_ loops are atom-pair half-sum
        // contractions.  This expected matrix deliberately replays the three
        // loops independently rather than relying on any H0-specific shortcut.
        let ao_atom = [0usize, 1usize];
        let mut expected = Array2::zeros((basis.nao(), basis.nao()));
        for row in 0..basis.nao() {
            for col in 0..basis.nao() {
                let row_atom = ao_atom[row];
                let col_atom = ao_atom[col];
                let mut value = 0.5
                    * (scalar_potential[row_atom] + scalar_potential[col_atom])
                    * scalar_integral[[row, col]];
                for component in 0..3 {
                    value += 0.5
                        * (vector_potential[[row_atom, component]]
                            + vector_potential[[col_atom, component]])
                        * vector_integrals[component][[row, col]];
                }
                for component in 0..6 {
                    value += 0.5
                        * (quadrupole_potential[[row_atom, component]]
                            + quadrupole_potential[[col_atom, component]])
                        * quadrupole_integrals[component][[row, col]];
                }
                expected[[row, col]] = value;
            }
        }
        expected = (&expected + &expected.t()) * 0.5;

        for ((row, col), value) in actual.indexed_iter() {
            assert!(
                (value - expected[[row, col]]).abs() <= 1.0e-15,
                "addanisotropich1 loop replay mismatch at ({row}, {col}): got {value:.16e}, expected {:.16e}",
                expected[[row, col]]
            );
        }
    }

    #[test]
    fn gxtb_add_vmp_to_h1_callsites_are_dipole_then_quadrupole_not_spin_blocks() {
        let calls = gxtb_add_vmp_to_h1_recovered_rank_call_sites();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].call_address, GXTB_ADD_VMP_TO_H1_CALL_DIPOLE);
        assert_eq!(calls[0].add_pot_to_h1_symbol_offset, 0x410);
        assert_eq!(calls[0].rank, GxtbAddVmpToH1Rank::Dipole);
        assert_eq!(calls[0].components, 3);
        assert_eq!(calls[0].integral_descriptor_offset, 0xb0);
        assert_eq!(calls[0].potential_descriptor_offset, 0x110);

        assert_eq!(calls[1].call_address, GXTB_ADD_VMP_TO_H1_CALL_QUADRUPOLE);
        assert_eq!(calls[1].add_pot_to_h1_symbol_offset, 0x438);
        assert_eq!(calls[1].rank, GxtbAddVmpToH1Rank::Quadrupole);
        assert_eq!(calls[1].components, 6);
        assert_eq!(calls[1].integral_descriptor_offset, 0x120);
        assert_eq!(calls[1].potential_descriptor_offset, 0x180);
        assert_eq!(calls[0].packed_target, calls[1].packed_target);
    }

    #[test]
    fn gxtb_h0_binary_anisotropy_wrapper_is_the_vector_addanisotropich1_loop() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Helium],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::from_atom_cgtos(
            &structure,
            vec![
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.0],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                }],
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.2],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                }],
            ],
        )
        .unwrap();

        let field = array![[0.3, -0.4, 0.5], [-0.2, 0.7, -0.6]];
        let dipole = [
            array![[0.0, 0.21], [0.21, 0.0]],
            array![[0.0, -0.13], [-0.13, 0.0]],
            array![[0.0, 0.08], [0.08, 0.0]],
        ];

        let mut wrapper = Array2::zeros((basis.nao(), basis.nao()));
        apply_gxtb_h0_binary_anisotropy_field(&mut wrapper, &basis, field.view(), &dipole).unwrap();

        let mut generic = Array2::zeros((basis.nao(), basis.nao()));
        apply_gxtb_addanisotropich1_matrix(
            &mut generic,
            &basis,
            GxtbAddAnisotropicH1MatrixSources {
                vector_potential: Some(field.view()),
                vector_integrals: Some(&dipole),
                ..Default::default()
            },
        )
        .unwrap();

        for ((row, col), value) in wrapper.indexed_iter() {
            assert!(
                (value - generic[[row, col]]).abs() <= 1.0e-15,
                "H0 H1 wrapper should be the vector addanisotropich1 loop at ({row}, {col})"
            );
        }
    }

    #[test]
    fn gxtb_h0_diatomic_scale_uses_binary_harmonic_sigma_pi_delta_average() {
        let carbon = 6usize;
        let sulfur = 16usize;
        for bond_type in [BondType::Sigma, BondType::Pi, BondType::Delta] {
            let channel = gxtb_diatomic_channel(bond_type);
            let lhs = gxtb_xtb_param_data::H0_DIAT_SCALE[carbon - 1][channel];
            let rhs = gxtb_xtb_param_data::H0_DIAT_SCALE[sulfur - 1][channel];
            let expected = if lhs == 0.0 || rhs == 0.0 {
                0.0
            } else {
                2.0 / (1.0 / lhs + 1.0 / rhs)
            };
            let actual = gxtb_h0_diatomic_scale(carbon, sulfur, bond_type).unwrap();
            assert!(
                (actual - expected).abs() <= 1.0e-15,
                "H0 diatomic-frame {bond_type:?} scale should use the recovered harmonic mean"
            );
        }
    }
}
