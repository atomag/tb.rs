//! Core Hamiltonian (H0) implementation
//!
//! Reference: tblite/src/tblite/xtb/h0.f90
//!
//! This module implements the tight-binding Hamiltonian parameters
//! and construction for GFN methods.

use crate::adjlist::AdjacencyList;
use crate::basis::r#type::Cgto;
use crate::basis::BasisSet;
use crate::ceh::diat_trafo::diat_trafo;
use crate::cutoff::{lattice_points_for_structure_cutoff, lattice_translations_for_cutoff};
use crate::integral::multipole::{multipole_cgto_into, MultipoleCgtoWorkspace};
use crate::integral::multipole_grad::{
    multipole_grad_cgto_h0_weighted_contract_spd_into, MultipoleGradH0DirectWorkspace,
};
use crate::integral::overlap::{
    form_product, horizontal_shift, overlap_1d, overlap_cgto, LMAP, LX, MAXL, MAXL2, MLAO, MSAO,
    SMAP, SQRT_PI3,
};
use crate::parallel::{balanced_ranges, thread_count_from_env};
use crate::scf::potential::FinalizedScfPotential;
use crate::xtb::gfn1::Gfn1Parameters;
use crate::xtb::ipea1::Ipea1Parameters;
use crate::xtb::spec::{BondType, HamiltonianSpec};
use crate::xtb::{gfn2_basis_data, gfn2_h0_data, gxtb_xtb_param_data};
use mctc::data::{atomic_radius, covalent_radius_full, pauling_en};
use mctc::env::{Error, Real, Result};
use mctc::io::{Element, Structure};
use ndarray::{Array1, Array2, Array4, ArrayView2};
use std::mem::size_of;
use std::ops::Range;
use std::time::{Duration, Instant};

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

    pub(crate) fn debug_sparse_summary_if_requested(&self, label: &str) {
        if std::env::var_os("TB_DEBUG_SPARSE_INTS").is_none() {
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
    for row in span.row_start..(span.row_start + span.nrows) {
        for col in span.col_start..(span.col_start + span.ncols) {
            if overlap[[row, col]] != 0.0 {
                return true;
            }
        }
    }
    false
}

fn sparse_multipole_block_from_dense(
    span: AoShellBlockSpan,
    dipole: &[Array2<Real>; 3],
    quadrupole: &[Array2<Real>; 6],
    values: &mut Vec<Real>,
) -> Option<SparseMultipoleBlock> {
    let mut dipole_values = std::array::from_fn(|_| vec![0.0; span.nrows * span.ncols]);
    let mut quadrupole_values = std::array::from_fn(|_| vec![0.0; span.nrows * span.ncols]);
    let mut any_nonzero = false;

    for row_offset in 0..span.nrows {
        let row = span.row_start + row_offset;
        for col_offset in 0..span.ncols {
            let col = span.col_start + col_offset;
            let idx = row_offset * span.ncols + col_offset;
            for component in 0..3 {
                let value = dipole[component][[row, col]];
                dipole_values[component][idx] = value;
                any_nonzero |= value != 0.0;
            }
            for component in 0..6 {
                let value = quadrupole[component][[row, col]];
                quadrupole_values[component][idx] = value;
                any_nonzero |= value != 0.0;
            }
        }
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
            let idx0 = r0 + c0;
            let scale0 = row_terms.coeff[0] * col_terms.coeff[0];
            for component in 0..H0_FORWARD_MULTIPOLE_COMPONENTS {
                out[component] = scale0 * cart[component][idx0];
            }
        }
        (2, 1) => {
            let idx0 = r0 + c0;
            let idx1 = row_terms.idx[1] * cart_cols + c0;
            let scale0 = row_terms.coeff[0] * col_terms.coeff[0];
            let scale1 = row_terms.coeff[1] * col_terms.coeff[0];
            for component in 0..H0_FORWARD_MULTIPOLE_COMPONENTS {
                let cart_component = &cart[component];
                out[component] = scale0 * cart_component[idx0] + scale1 * cart_component[idx1];
            }
        }
        (3, 1) => {
            let idx0 = r0 + c0;
            let idx1 = row_terms.idx[1] * cart_cols + c0;
            let idx2 = row_terms.idx[2] * cart_cols + c0;
            let scale0 = row_terms.coeff[0] * col_terms.coeff[0];
            let scale1 = row_terms.coeff[1] * col_terms.coeff[0];
            let scale2 = row_terms.coeff[2] * col_terms.coeff[0];
            for component in 0..H0_FORWARD_MULTIPOLE_COMPONENTS {
                let cart_component = &cart[component];
                out[component] = scale0 * cart_component[idx0]
                    + scale1 * cart_component[idx1]
                    + scale2 * cart_component[idx2];
            }
        }
        (1, 2) => {
            let idx0 = r0 + c0;
            let idx1 = r0 + col_terms.idx[1];
            let scale0 = row_terms.coeff[0] * col_terms.coeff[0];
            let scale1 = row_terms.coeff[0] * col_terms.coeff[1];
            for component in 0..H0_FORWARD_MULTIPOLE_COMPONENTS {
                let cart_component = &cart[component];
                out[component] = scale0 * cart_component[idx0] + scale1 * cart_component[idx1];
            }
        }
        (1, 3) => {
            let idx0 = r0 + c0;
            let idx1 = r0 + col_terms.idx[1];
            let idx2 = r0 + col_terms.idx[2];
            let scale0 = row_terms.coeff[0] * col_terms.coeff[0];
            let scale1 = row_terms.coeff[0] * col_terms.coeff[1];
            let scale2 = row_terms.coeff[0] * col_terms.coeff[2];
            for component in 0..H0_FORWARD_MULTIPOLE_COMPONENTS {
                let cart_component = &cart[component];
                out[component] = scale0 * cart_component[idx0]
                    + scale1 * cart_component[idx1]
                    + scale2 * cart_component[idx2];
            }
        }
        _ => {
            for component in 0..H0_FORWARD_MULTIPOLE_COMPONENTS {
                let cart_component = &cart[component];
                let mut sum = 0.0;
                for jt in 0..row_terms.n {
                    let jj = row_terms.idx[jt];
                    let dj = row_terms.coeff[jt];
                    let row_start = jj * cart_cols;
                    for it in 0..col_terms.n {
                        sum += dj
                            * cart_component[row_start + col_terms.idx[it]]
                            * col_terms.coeff[it];
                    }
                }
                out[component] = sum;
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

    for row_offset in 0..span.nrows {
        let row = span.row_start + row_offset;
        for col_offset in 0..span.ncols {
            let col = span.col_start + col_offset;
            if direct_copy {
                let idx = row_offset * cart_cols + col_offset;
                for component in 0..H0_FORWARD_MULTIPOLE_COMPONENTS {
                    values[component] = cart[component][idx];
                }
            } else {
                h0_forward_transform_cart_block_values(
                    cart_cols,
                    &row_terms[row_offset],
                    &col_terms[col_offset],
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
    for ip in 0..cgto_i.nprim {
        let ai = cgto_i.exponents[ip];
        for jp in 0..cgto_j.nprim {
            let aj = cgto_j.exponents[jp];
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

    for ip in 0..cgto_i.nprim {
        for jp in 0..cgto_j.nprim {
            let eab = cgto_i.exponents[ip] + cgto_j.exponents[jp];
            let oab: Real = 1.0 / eab;
            let est = cgto_i.exponents[ip] * cgto_j.exponents[jp] * r2 * oab;
            if est > intcut {
                continue;
            }

            let oab_sqrt = oab.sqrt();
            let pre = (-est).exp() * SQRT_PI3 * oab_sqrt * oab_sqrt * oab_sqrt;
            primitive_contributed = true;
            let rpi = [
                -vec[0] * cgto_j.exponents[jp] * oab,
                -vec[1] * cgto_j.exponents[jp] * oab,
                -vec[2] * cgto_j.exponents[jp] * oab,
            ];
            let rpj = [
                vec[0] * cgto_i.exponents[ip] * oab,
                vec[1] * cgto_i.exponents[ip] * oab,
                vec[2] * cgto_i.exponents[ip] * oab,
            ];

            let mut s1d = [0.0; MAXL2 + 3];
            for l in 0..=max_lsum + 2 {
                s1d[l] = overlap_1d(l, eab);
            }
            let cc = cgto_i.coefficients[ip] * cgto_j.coefficients[jp] * pre;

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

            for mlj in 0..cart_rows {
                let row_offset = mlj * cart_cols;
                let lj_cart = [
                    LX[0][mlj + LMAP[lj]],
                    LX[1][mlj + LMAP[lj]],
                    LX[2][mlj + LMAP[lj]],
                ];
                for mli in 0..cart_cols {
                    let li_cart = [
                        LX[0][mli + LMAP[li]],
                        LX[1][mli + LMAP[li]],
                        LX[2][mli + LMAP[li]],
                    ];
                    let mx = one_dim[0][li_cart[0]][lj_cart[0]];
                    let my = one_dim[1][li_cart[1]][lj_cart[1]];
                    let mz = one_dim[2][li_cart[2]][lj_cart[2]];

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

                    let idx = row_offset + mli;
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
    /// Atomic radii for each element type [ntyp]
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
    Some(harmonic_mean(
        gxtb_xtb_param_data::H0_DIAT_SCALE[zi][channel],
        gxtb_xtb_param_data::H0_DIAT_SCALE[zj][channel],
    ))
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

    fn shell_polynomial_value(
        &self,
        element_type: usize,
        shell: usize,
        sqrt_arg: Real,
        linear_arg: Real,
        quadratic_arg: Real,
    ) -> Real {
        1.0 + self.get_shpoly(element_type, shell) * sqrt_arg
            + self.get_shpoly2(element_type, shell) * linear_arg
            + self.get_shpoly4(element_type, shell) * quadratic_arg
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
                .unwrap_or(0);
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
                .unwrap_or(0);
            let shell_start_i = shell_offsets[i];
            let shell_end_i = shell_offsets[i + 1];

            for j in (i + 1)..species.len() {
                let element_j = species[j];
                let type_j = self
                    .element_map
                    .iter()
                    .position(|&e| e == element_j)
                    .unwrap_or(0);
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
        let n = elements
            .len()
            .min(shells.len())
            .min(cn.map_or(usize::MAX, |v| v.len()))
            .min(en.map_or(usize::MAX, |v| v.len()))
            .min(q.map_or(usize::MAX, |v| v.len()));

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
        mut dsedcn: Option<&mut [Real]>,
        mut dsedq: Option<&mut [Real]>,
    ) -> Result<()> {
        let n = elements
            .len()
            .min(shells.len())
            .min(cn.map_or(usize::MAX, |v| v.len()))
            .min(en.map_or(usize::MAX, |v| v.len()))
            .min(q.map_or(usize::MAX, |v| v.len()));

        if values.len() < n {
            return Err(Error::InvalidInput(format!(
                "selfenergy output length {} is smaller than required {}",
                values.len(),
                n
            )));
        }
        if let Some(out) = dsedcn.as_ref() {
            if out.len() < n {
                return Err(Error::InvalidInput(format!(
                    "selfenergy dsedcn length {} is smaller than required {}",
                    out.len(),
                    n
                )));
            }
        }
        if let Some(out) = dsedq.as_ref() {
            if out.len() < n {
                return Err(Error::InvalidInput(format!(
                    "selfenergy dsedq length {} is smaller than required {}",
                    out.len(),
                    n
                )));
            }
        }

        values.iter_mut().take(n).for_each(|value| *value = 0.0);
        if let Some(out) = dsedcn.as_deref_mut() {
            out.iter_mut().take(n).for_each(|value| *value = 0.0);
        }
        if let Some(out) = dsedq.as_deref_mut() {
            out.iter_mut().take(n).for_each(|value| *value = 0.0);
        }

        for i in 0..n {
            let et = self
                .element_map
                .iter()
                .position(|&e| e == elements[i])
                .unwrap_or(0);
            let sh = shells[i];
            if et >= self.ntyp || sh >= self.mshell {
                continue;
            }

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

        let cutoff = basis.realspace_cutoff(None);
        let translations_started = timing.as_ref().map(|_| Instant::now());
        let translations = lattice_points_for_structure_cutoff(structure, cutoff)?;
        if let (Some(stats), Some(started)) = (timing.as_deref_mut(), translations_started) {
            stats.translations_time += started.elapsed();
        }
        let adjacency_started = timing.as_ref().map(|_| Instant::now());
        let adjacency = AdjacencyList::from_structure_with_cartesian_translations(
            structure,
            &translations,
            cutoff,
            false,
        );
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
            let pos_i = structure.positions[iat];
            let start = adjacency.inl()[iat];
            let end = adjacency.inl()[iat + 1];

            for idx in start..end {
                let jat = adjacency.nlat()[idx];
                let itr = adjacency.nltr()[idx];
                let type_j = atom_type_indices[jat];
                let js = basis.ish_at[jat];
                let nsh_j = basis.nsh_at[jat];
                let pos_j = structure.positions[jat];
                let vec = [
                    pos_i.x - pos_j.x - translations[[0, itr]],
                    pos_i.y - pos_j.y - translations[[1, itr]],
                    pos_i.z - pos_j.z - translations[[2, itr]],
                ];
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
        let mut timing = H0ForwardTimingSummary::from_env();
        let total_started = timing.as_ref().map(|_| Instant::now());
        let mut sparse_accumulator = SparseIntegralAccumulator::new(basis.nsh, basis.nao());
        let dense = self.build_h0_dense_reference_impl(
            structure,
            basis,
            shell_selfenergy,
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
        ensure_direct_h0_derivative_support(basis, workspace.h0_metadata.shell_meta())?;
        if let (Some(stats), Some(started)) = (timing.as_mut(), prep_started) {
            stats.preparation_time += started.elapsed();
        }

        let atom_work = context.atom_work();
        let total_work = context.total_shell_pair_work();
        let thread_count = thread_count_from_env("TB_H0_THREADS", nat, total_work, 20_000);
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
                context,
                workspace.h0_metadata.atom_type_indices(),
                workspace.h0_metadata.shell_meta(),
                workspace.h0_metadata.shell_pair_screening_cutoff2(),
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
                    let atom_potentials = &atom_potentials;
                    handles.push(scope.spawn(move || {
                        h0_gradient_partial_for_range(
                            range,
                            self,
                            structure,
                            basis,
                            context,
                            atom_type_indices,
                            shell_meta,
                            shell_pair_screening_cutoff2,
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
}

/// Exact density/X-matrix input used by Hamiltonian derivatives.
#[derive(Debug, Clone, Copy)]
pub enum HamiltonianMatrixInput<'a> {
    Materialized(&'a Array2<Real>),
    Sum(&'a Array2<Real>, &'a Array2<Real>),
    Difference(&'a Array2<Real>, &'a Array2<Real>),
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

    #[inline]
    pub fn dim(self) -> (usize, usize) {
        match self {
            Self::Materialized(matrix) => matrix.dim(),
            Self::Sum(left, _) | Self::Difference(left, _) => left.dim(),
        }
    }

    #[inline]
    pub fn value(self, row: usize, col: usize) -> Real {
        match self {
            Self::Materialized(matrix) => matrix[[row, col]],
            Self::Sum(left, right) => left[[row, col]] + right[[row, col]],
            Self::Difference(left, right) => left[[row, col]] - right[[row, col]],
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
        std::env::var_os("TB_DEBUG_H0_FORWARD_TIMING").map(|_| Self::default())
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
    timing: H0GradientTimingSummary,
}

impl H0GradientPartial {
    fn new(nat: usize, collect_timing: bool) -> Self {
        Self {
            gradient: vec![0.0; 3 * nat],
            sigma: [0.0; 9],
            d_edcn: vec![0.0; nat],
            timing: if collect_timing {
                H0GradientTimingSummary::default()
            } else {
                H0GradientTimingSummary {
                    total_time: Duration::ZERO,
                    preparation_time: Duration::ZERO,
                    kernel_time: Duration::ZERO,
                    contraction_time: Duration::ZERO,
                    shell_pairs: 0,
                    kernel_calls: 0,
                }
            },
        }
    }

    fn add_gradient_pair(&mut self, iat: usize, jat: usize, d_g: &[Real; 3]) {
        for dir in 0..3 {
            self.gradient[3 * iat + dir] += d_g[dir];
            self.gradient[3 * jat + dir] -= d_g[dir];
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
        std::env::var_os("TB_DEBUG_H0_TIMING").map(|_| Self::default())
    }

    fn emit(&self) {
        eprintln!(
            "DBG_H0_TIMING total_ms={:.3} shell_pairs={} kernel_calls={}",
            1_000.0 * self.total_time.as_secs_f64(),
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
    context: &HamiltonianDerivativeContext,
    atom_type_indices: &[usize],
    shell_meta: &[H0ShellMeta],
    shell_pair_screening_cutoff2: &[Real],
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
            context,
            atom_type_indices,
            shell_meta,
            shell_pair_screening_cutoff2,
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
            context,
            atom_type_indices,
            shell_meta,
            shell_pair_screening_cutoff2,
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
}

impl Default for H0MultipoleGradDirectWorkspaceCache {
    fn default() -> Self {
        let count = 3 * 3;
        Self {
            entries: (0..count)
                .map(|_| MultipoleGradH0DirectWorkspace::default())
                .collect(),
        }
    }
}

impl H0MultipoleGradDirectWorkspaceCache {
    #[inline]
    fn get_mut(
        &mut self,
        angular_j: usize,
        angular_i: usize,
    ) -> &mut MultipoleGradH0DirectWorkspace {
        debug_assert!(angular_j <= 2);
        debug_assert!(angular_i <= 2);
        let idx = angular_j * 3 + angular_i;
        &mut self.entries[idx]
    }
}

#[inline]
fn can_use_direct_h0_derivative_shell(cgto: &Cgto) -> bool {
    cgto.angular <= 2
}

fn ensure_direct_h0_derivative_support(basis: &BasisSet, shell_meta: &[H0ShellMeta]) -> Result<()> {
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
        if !can_use_direct_h0_derivative_shell(cgto) {
            return Err(Error::InvalidInput(format!(
                "GFN2 H0 derivative supports only s/p/d shells in the optimized path, got shell={ish} l={}",
                cgto.angular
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
    hij: Real,
) -> bool {
    workspace.ensure_dims_from_angular(angular_j, angular_i);
    debug_assert_eq!(workspace.nao_i_stride(), nao_i);

    if angular_j <= 1 && angular_i <= 1 {
        let mut any_cart_weight = false;
        {
            let (cart_density, cart_dstmp_coeff) = workspace.cartesian_weight_buffers_mut();
            for iao in 0..nao_i {
                for jao in 0..nao_j {
                    let row = jj + jao;
                    let col = ii + iao;
                    let ij = jao * nao_i + iao;
                    let (pij, overlap_force) = spin.density_and_overlap_force_at(row, col);
                    let hpij = pij * hij;
                    let dstmp_coeff =
                        overlap_force + 2.0 * hpij - 2.0 * charge_xmat.value(row, col);
                    cart_density[ij] = pij;
                    cart_dstmp_coeff[ij] = dstmp_coeff;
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
        for iao in 0..nao_i {
            for jao in 0..nao_j {
                let row = jj + jao;
                let col = ii + iao;
                let ij = jao * nao_i + iao;
                let (pij, overlap_force) = spin.density_and_overlap_force_at(row, col);
                let hpij = pij * hij;
                let dstmp_coeff = overlap_force + 2.0 * hpij - 2.0 * charge_xmat.value(row, col);
                sph_density[ij] = pij;
                sph_dstmp_coeff[ij] = dstmp_coeff;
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
fn h0_gradient_partial_for_range_with_spin<S: H0SpinContraction>(
    atom_range: Range<usize>,
    h0: &CoreHamiltonian,
    nat: usize,
    structure: &Structure,
    basis: &BasisSet,
    context: &HamiltonianDerivativeContext,
    atom_type_indices: &[usize],
    shell_meta: &[H0ShellMeta],
    shell_pair_screening_cutoff2: &[Real],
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

            let rr = ((r2.sqrt()) / (h0.rad[type_j] + h0.rad[type_i]).max(1.0e-12)).sqrt();

            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let meta_i = shell_meta[ish];
                let ii = meta_i.iao_start;
                let nao_i = meta_i.nao;
                let cgto_i = &basis.cgtos[meta_i.cgto_index][0];
                let shpolyi = 1.0 + meta_i.shpoly * rr;

                for local_jsh in 0..nsh_j {
                    let jsh = js + local_jsh;
                    let meta_j = shell_meta[jsh];
                    let jj = meta_j.iao_start;
                    let nao_j = meta_j.nao;
                    let cgto_j = &basis.cgtos[meta_j.cgto_index][0];

                    if r2 > shell_pair_screening_cutoff2[shell_pair_key(basis.nsh, jsh, ish)] {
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
                    let hij = 0.5 * (shell_selfenergy[ish] + shell_selfenergy[jsh]) * hs;
                    let dhdcni = dsedcn[ish] * hs;
                    let dhdcnj = dsedcn[jsh] * hs;
                    let mut d_g = [0.0; 3];
                    let mut dcni = 0.0;
                    let mut dcnj = 0.0;

                    let direct_workspace =
                        multipole_grad_direct_workspaces.get_mut(cgto_j.angular, cgto_i.angular);
                    let contraction_started = collect_timing.then(Instant::now);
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
                        hij,
                    );
                    if let Some(started) = contraction_started {
                        partial.timing.contraction_time += started.elapsed();
                    }

                    if has_direct_weights {
                        let kernel_started = collect_timing.then(Instant::now);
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
                        if let Some(started) = kernel_started {
                            partial.timing.kernel_calls += 1;
                            partial.timing.kernel_time += started.elapsed();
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

    diat_trafo(
        &mut block_overlap,
        rvec,
        h0.get_diatomic_scale(type_j, type_i, BondType::Sigma),
        h0.get_diatomic_scale(type_j, type_i, BondType::Pi),
        h0.get_diatomic_scale(type_j, type_i, BondType::Delta),
        nsh_j,
        nsh_i,
    );
    Ok(block_overlap)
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
    for col_shell in 0..basis.nsh {
        let cgto_i = basis
            .cgtos
            .get(shell_cgto_indices[col_shell])
            .and_then(|shells| shells.first())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing CGTO for shell-pair screening column shell {col_shell}"
                ))
            })?;
        for row_shell in 0..basis.nsh {
            let cgto_j = basis
                .cgtos
                .get(shell_cgto_indices[row_shell])
                .and_then(|shells| shells.first())
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing CGTO for shell-pair screening row shell {row_shell}"
                    ))
                })?;
            out[shell_pair_key(basis.nsh, row_shell, col_shell)] =
                cgto_pair_screening_cutoff2(cgto_j, cgto_i, intcut);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
trait H0SpinContraction {
    fn density_and_overlap_force_at(&self, row: usize, col: usize) -> (Real, Real);
}

struct H0RestrictedSpinContraction<'a> {
    charge_density: HamiltonianMatrixInput<'a>,
    vao_charge: &'a [Real],
}

impl H0SpinContraction for H0RestrictedSpinContraction<'_> {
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

/// Result from Hamiltonian gradient calculation
#[derive(Debug, Clone)]
pub struct HamiltonianGradientResult {
    /// Electronic gradient [natoms, 3]
    pub gradient: Array2<Real>,
    /// Electronic stress tensor [3, 3]
    pub sigma: Array2<Real>,
    /// Derivative of the electronic energy with respect to coordination number [natoms]
    pub d_edcn: Array1<Real>,
}

/// One offsite atom-pair traversal item for H0 derivatives.
#[derive(Debug, Clone, Copy)]
struct H0DerivativeAtomPair {
    jat: u32,
    translation_idx: u32,
}

/// Driver-owned periodic traversal objects for the H0 derivative path.
#[derive(Debug, Clone)]
pub struct HamiltonianDerivativeContext {
    /// Cartesian lattice translations [3, n_trans], shared by compact atom-pair records.
    translations: Array2<Real>,
    /// Offsite atom-pair traversal records in the same atom/list order as `adjacency`.
    atom_pairs: Vec<H0DerivativeAtomPair>,
    /// Prefix offsets into `atom_pairs`, one range per source atom.
    atom_pair_offsets: Vec<usize>,
    /// Shell-pair work units per source atom, after self/zero-distance pairs are removed.
    atom_work: Vec<usize>,
    total_shell_pair_work: usize,
}

impl HamiltonianDerivativeContext {
    #[inline]
    fn atom_pairs_for_atom(&self, iat: usize) -> &[H0DerivativeAtomPair] {
        let start = self.atom_pair_offsets[iat];
        let end = self.atom_pair_offsets[iat + 1];
        &self.atom_pairs[start..end]
    }

    #[inline]
    fn atom_pair_vector(
        &self,
        structure: &Structure,
        iat: usize,
        pair: H0DerivativeAtomPair,
    ) -> (usize, [Real; 3]) {
        let jat = pair.jat as usize;
        let itr = pair.translation_idx as usize;
        debug_assert!(iat < structure.natoms);
        debug_assert!(jat < structure.natoms);
        debug_assert!(itr < self.translations.ncols());

        let pos_i = structure.positions[iat];
        let pos_j = structure.positions[jat];
        (
            jat,
            [
                pos_i.x - pos_j.x - self.translations[[0, itr]],
                pos_i.y - pos_j.y - self.translations[[1, itr]],
                pos_i.z - pos_j.z - self.translations[[2, itr]],
            ],
        )
    }

    #[inline]
    fn atom_work(&self) -> &[usize] {
        &self.atom_work
    }

    #[inline]
    fn total_shell_pair_work(&self) -> usize {
        self.total_shell_pair_work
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
    let translations = lattice_points_for_structure_cutoff(structure, cutoff)?;
    let (atom_pairs, atom_pair_offsets, atom_work, total_shell_pair_work) =
        build_h0_derivative_atom_pair_traversal(structure, basis, cutoff, &translations);

    Ok(HamiltonianDerivativeContext {
        translations,
        atom_pairs,
        atom_pair_offsets,
        atom_work,
        total_shell_pair_work,
    })
}

fn build_h0_derivative_atom_pair_traversal(
    structure: &Structure,
    basis: &BasisSet,
    cutoff: Real,
    translations: &Array2<Real>,
) -> (Vec<H0DerivativeAtomPair>, Vec<usize>, Vec<usize>, usize) {
    let nat = structure.natoms;
    let mut atom_work = vec![0usize; nat];
    let mut total_shell_pair_work = 0usize;
    let cutoff2 = cutoff * cutoff;
    let self_tol = adjacency_self_tolerance(cutoff2);

    let mut atom_pair_counts = vec![0usize; nat];
    for iat in 0..nat {
        let nsh_i = basis.nsh_at[iat];
        visit_h0_derivative_atom_pairs_for_atom(
            structure,
            cutoff2,
            self_tol,
            translations,
            iat,
            |jat, _translation_idx| {
                atom_pair_counts[iat] += 1;
                let pair_work = nsh_i * basis.nsh_at[jat];
                atom_work[iat] += pair_work;
                total_shell_pair_work += pair_work;
            },
        );
    }

    let total_atom_pairs = atom_pair_counts.iter().sum();
    let mut atom_pairs = Vec::with_capacity(total_atom_pairs);
    let mut atom_pair_offsets = Vec::with_capacity(nat + 1);
    for iat in 0..nat {
        atom_pair_offsets.push(atom_pairs.len());
        visit_h0_derivative_atom_pairs_for_atom(
            structure,
            cutoff2,
            self_tol,
            translations,
            iat,
            |jat, translation_idx| {
                atom_pairs.push(H0DerivativeAtomPair {
                    jat: u32::try_from(jat).expect("H0 derivative atom index exceeds u32"),
                    translation_idx: u32::try_from(translation_idx)
                        .expect("H0 derivative translation index exceeds u32"),
                });
            },
        );
    }
    atom_pair_offsets.push(atom_pairs.len());
    debug_assert_eq!(atom_pairs.len(), total_atom_pairs);

    (
        atom_pairs,
        atom_pair_offsets,
        atom_work,
        total_shell_pair_work,
    )
}

fn visit_h0_derivative_atom_pairs_for_atom<F>(
    structure: &Structure,
    cutoff2: Real,
    self_tol: Real,
    translations: &Array2<Real>,
    iat: usize,
    mut visit: F,
) where
    F: FnMut(usize, usize),
{
    let pos_i = structure.positions[iat];
    for jat in 0..=iat {
        if iat == jat {
            continue;
        }
        let pos_j = structure.positions[jat];
        for itr in 0..translations.ncols() {
            let vec = [
                pos_i.x - pos_j.x - translations[[0, itr]],
                pos_i.y - pos_j.y - translations[[1, itr]],
                pos_i.z - pos_j.z - translations[[2, itr]],
            ];
            let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
            if r2 < self_tol || r2 > cutoff2 {
                continue;
            }
            visit(jat, itr);
        }
    }
}

fn adjacency_self_tolerance(value: Real) -> Real {
    let x = value.abs();
    if x == 0.0 {
        Real::from_bits(1)
    } else {
        Real::from_bits(x.to_bits() + 1) - x
    }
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
            .unwrap_or(0);
        self.get_selfenergy(element_type, shell) as f64
    }

    fn get_cnshift(&self, cn: f64, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);
        self.apply_cn_shift(element_type, shell, cn as Real) as f64
    }

    fn get_cnenshift(&self, cn: f64, en: f64, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);
        self.apply_cn_en_shift(element_type, shell, cn as Real, en as Real) as f64
    }

    fn get_q1shift(&self, q: f64, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);
        if element_type < self.ntyp && shell < self.mshell {
            self.kq1[[shell, element_type]] as f64 * q
        } else {
            0.0
        }
    }

    fn get_q2shift(&self, q: f64, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);
        if element_type < self.ntyp && shell < self.mshell {
            self.kq2[[shell, element_type]] as f64 * q * q
        } else {
            0.0
        }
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
            .unwrap_or(0);
        let type_j = self
            .element_map
            .iter()
            .position(|&e| e == element_j)
            .unwrap_or(0);
        self.get_hscale(type_i, type_j, shell_i, shell_j) as f64
    }

    fn get_shpoly(&self, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);
        self.get_shpoly(element_type, shell) as f64
    }

    fn get_reference_occ(&self, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);
        self.get_reference_occ(element_type, shell) as f64
    }

    fn get_diat_scale(&self, element_i: Element, element_j: Element, bond_type: BondType) -> f64 {
        let type_i = self
            .element_map
            .iter()
            .position(|&e| e == element_i)
            .unwrap_or(0);
        let type_j = self
            .element_map
            .iter()
            .position(|&e| e == element_j)
            .unwrap_or(0);
        self.get_diatomic_scale(type_i, type_j, bond_type) as f64
    }
}

#[cfg(test)]
#[path = "test_hamiltonian.rs"]
mod test_hamiltonian;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scf::geometry::build_integral_bundle_for_structure;
    use crate::scf::potential::Potential;
    use crate::xtb::gfn2::Gfn2Parameters;
    use crate::xtb::qvszp::{parse_qvszp_basis_table, QvszpBasisTable, QvszpDescriptorState};
    use mctc::data::atomic_radius;
    use mctc::io::{read_structure, CoordinateUnit, Element, Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};
    use ndarray::Array2;
    use std::fs;
    use std::path::{Path, PathBuf};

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
            .expect("crates/tblite should be two levels below workspace root")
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
    #[ignore = "diagnostic parity reducer for g-xTB H0 overlap_cgto output before diat_trafo"]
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
    #[ignore = "diagnostic parity reducer for g-xTB H0-adapted q-vSZP source blocks"]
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
    fn test_hamiltonian_derivative_context_uses_compact_atom_pair_records() {
        assert!(
            std::mem::size_of::<H0DerivativeAtomPair>() <= 8,
            "H0 derivative atom-pair traversal should store compact indices, not full Cartesian vectors"
        );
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
}
