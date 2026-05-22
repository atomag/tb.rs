//! Core Hamiltonian (H0) implementation
//!
//! Reference: tblite/src/tblite/xtb/h0.f90
//!
//! This module implements the tight-binding Hamiltonian parameters
//! and construction for GFN methods.

use crate::adjlist::AdjacencyList;
use crate::basis::r#type::Cgto;
use crate::basis::BasisSet;
use crate::cutoff::get_lattice_points_cutoff;
use crate::integral::multipole::{multipole_cgto_into, MultipoleCgtoWorkspace};
use crate::integral::multipole_grad::{
    multipole_grad_cgto_h0_weighted_contract_spd_into, multipole_grad_cgto_h0_weighted_into,
    MultipoleGradH0DirectWorkspace, MultipoleGradH0Workspace,
};
use crate::integral::overlap::{
    form_product, horizontal_shift, overlap_1d, overlap_cgto, LMAP, LX, MAXL, MAXL2, MLAO, MSAO,
    SQRT_PI3,
};
use crate::scf::potential::FinalizedScfPotential;
use crate::xtb::gfn2::Gfn2Parameters;
use crate::xtb::spec::{BondType, HamiltonianSpec};
use mctc::data::atomic_radius;
use mctc::env::{Error, Real, Result};
use mctc::io::{Element, PeriodicBoundary, Structure};
use ndarray::{Array1, Array2, Array4};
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
    values: Vec<Real>,
}

impl SparseMultipoleBlock {
    fn zeroed(span: AoShellBlockSpan) -> Self {
        let block_len = span.nrows * span.ncols;
        Self {
            span,
            reverse_block: None,
            values: vec![0.0; 9 * block_len],
        }
    }

    fn from_component_arrays(
        span: AoShellBlockSpan,
        dipole: [Vec<Real>; 3],
        quadrupole: [Vec<Real>; 6],
    ) -> Self {
        let block_len = span.nrows * span.ncols;
        let mut block = Self::zeroed(span);
        for component in 0..3 {
            let start = component * block_len;
            block.values[start..start + block_len].copy_from_slice(&dipole[component]);
        }
        for component in 0..6 {
            let start = (3 + component) * block_len;
            block.values[start..start + block_len].copy_from_slice(&quadrupole[component]);
        }
        block
    }

    fn block_len(&self) -> usize {
        self.span.nrows * self.span.ncols
    }

    pub(crate) fn values(&self) -> &[Real] {
        &self.values
    }

    #[inline]
    fn component_index(&self, component: usize, row_offset: usize, col_offset: usize) -> usize {
        component * self.block_len() + row_offset * self.span.ncols + col_offset
    }

    #[inline]
    fn add_dipole_value(
        &mut self,
        component: usize,
        row_offset: usize,
        col_offset: usize,
        value: Real,
    ) {
        let idx = self.component_index(component, row_offset, col_offset);
        self.values[idx] += value;
    }

    #[inline]
    fn add_quadrupole_value(
        &mut self,
        component: usize,
        row_offset: usize,
        col_offset: usize,
        value: Real,
    ) {
        let idx = self.component_index(3 + component, row_offset, col_offset);
        self.values[idx] += value;
    }

    #[inline]
    fn add_multipole_values(
        &mut self,
        row_offset: usize,
        col_offset: usize,
        dipole_values: [Real; 3],
        quadrupole_values: [Real; 6],
    ) {
        let block_len = self.block_len();
        let value_idx = row_offset * self.span.ncols + col_offset;
        for component in 0..3 {
            self.values[component * block_len + value_idx] += dipole_values[component];
        }
        for component in 0..6 {
            self.values[(3 + component) * block_len + value_idx] += quadrupole_values[component];
        }
    }

    pub(crate) fn dipole_value(
        &self,
        component: usize,
        row_offset: usize,
        col_offset: usize,
    ) -> Real {
        self.values[self.component_index(component, row_offset, col_offset)]
    }

    pub(crate) fn quadrupole_value(
        &self,
        component: usize,
        row_offset: usize,
        col_offset: usize,
    ) -> Real {
        self.values[self.component_index(3 + component, row_offset, col_offset)]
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
    /// Multipole block indices keyed by AO-column shell.
    pub multipole_shells: ShellColumnIndex<usize>,
    /// Multipole traversal refs keyed by AO-column shell for sparse Fock assembly.
    pub multipole_fock_shells: ShellColumnIndex<MultipoleFockRef>,
}

#[derive(Debug, Clone)]
pub(crate) struct SparseIntegralKernelCache {
    overlap_columns: Vec<Option<SparseShellColumnDescriptor>>,
    multipole_columns: Vec<Option<SparseShellColumnDescriptor>>,
    multipole_block_ids_by_shell: Vec<Vec<usize>>,
    multipole_fock_refs_by_shell: Vec<Vec<SparseMultipoleFockDescriptor>>,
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
        let mut multipole_block_ids_by_shell = vec![Vec::new(); integrals.multipole_shells.len()];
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
            multipole_block_ids_by_shell[col_shell].extend_from_slice(block_ids);
        }

        let mut multipole_fock_refs_by_shell =
            vec![Vec::new(); integrals.multipole_fock_shells.len()];
        for entry_col_shell in 0..integrals.multipole_fock_shells.len() {
            let refs = integrals.multipole_fock_refs(entry_col_shell);
            let mut descriptors = Vec::with_capacity(refs.len());
            for fock_ref in refs {
                let block = &integrals.multipole_blocks[fock_ref.block_idx];
                let (col_shell, row_shell, col_start, row_start, col_len, row_len) =
                    if fock_ref.transposed {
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
                descriptors.push(SparseMultipoleFockDescriptor {
                    block_idx: fock_ref.block_idx,
                    reverse_idx: block.reverse_block,
                    transposed: fock_ref.transposed,
                    col_shell,
                    row_shell,
                    col_start,
                    row_start,
                    col_len,
                    row_len,
                });
            }
            multipole_fock_refs_by_shell[entry_col_shell] = descriptors;
        }

        Self {
            overlap_columns,
            multipole_columns,
            multipole_block_ids_by_shell,
            multipole_fock_refs_by_shell,
        }
    }

    pub(crate) fn overlap_column(&self, col_shell: usize) -> Option<SparseShellColumnDescriptor> {
        self.overlap_columns.get(col_shell).copied().flatten()
    }

    pub(crate) fn multipole_column(&self, col_shell: usize) -> Option<SparseShellColumnDescriptor> {
        self.multipole_columns.get(col_shell).copied().flatten()
    }

    pub(crate) fn multipole_block_ids(&self, col_shell: usize) -> &[usize] {
        self.multipole_block_ids_by_shell
            .get(col_shell)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub(crate) fn multipole_fock_refs(&self, col_shell: usize) -> &[SparseMultipoleFockDescriptor] {
        self.multipole_fock_refs_by_shell
            .get(col_shell)
            .map(Vec::as_slice)
            .unwrap_or(&[])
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
                if let Some(block) = sparse_multipole_block_from_dense(span, &dipole, &quadrupole) {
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
            multipole_shells,
            multipole_fock_shells,
        }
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

    pub fn materialize_dipole_dense(&self, nao: usize) -> [Array2<Real>; 3] {
        let mut dense = std::array::from_fn(|_| Array2::zeros((nao, nao)));
        for block in &self.multipole_blocks {
            for row_offset in 0..block.span.nrows {
                let row = block.span.row_start + row_offset;
                for col_offset in 0..block.span.ncols {
                    let col = block.span.col_start + col_offset;
                    for (component, matrix) in dense.iter_mut().enumerate() {
                        matrix[[row, col]] += block.dipole_value(component, row_offset, col_offset);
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
                            block.quadrupole_value(component, row_offset, col_offset);
                    }
                }
            }
        }
        dense
    }

    pub(crate) fn debug_sparse_summary_if_requested(&self, label: &str) {
        if std::env::var_os("CTB_DEBUG_SPARSE_INTS").is_none() {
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
        let value_count = self
            .multipole_blocks
            .iter()
            .map(|block| block.values.len())
            .sum::<usize>();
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

    any_nonzero.then_some(SparseMultipoleBlock {
        ..SparseMultipoleBlock::from_component_arrays(span, dipole_values, quadrupole_values)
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

const H0_FORWARD_ONE_DIM_CACHE_ANGULAR: usize = MAXL + 1;
const H0_FORWARD_MULTIPOLE_COMPONENTS: usize = 10;
const H0_FORWARD_MAX_CART_BLOCK: usize = 36;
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

            for mli in 0..cart_cols {
                let li_cart = [
                    LX[0][mli + LMAP[li]],
                    LX[1][mli + LMAP[li]],
                    LX[2][mli + LMAP[li]],
                ];
                for mlj in 0..cart_rows {
                    let lj_cart = [
                        LX[0][mlj + LMAP[lj]],
                        LX[1][mlj + LMAP[lj]],
                        LX[2][mlj + LMAP[lj]],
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

                    let idx = mlj * cart_cols + mli;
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

    let mut sphr = [[0.0; H0_FORWARD_MAX_SPH_BLOCK]; H0_FORWARD_MULTIPOLE_COMPONENTS];
    for component in 0..H0_FORWARD_MULTIPOLE_COMPONENTS {
        h0_forward_transform0_into(lj, li, &cart[component], &mut sphr[component]);
    }

    let mut overlap_nonzero = false;
    let mut reverse_overlap_nonzero = false;

    for row_offset in 0..rows {
        let row = span.row_start + row_offset;
        for col_offset in 0..cols {
            let col = span.col_start + col_offset;
            let idx = row_offset * cols + col_offset;
            let s = sphr[0][idx];
            overlap[[row, col]] += s;
            hamiltonian[[row, col]] += hij * s;
            overlap_nonzero |= s != 0.0;

            let d_values = [sphr[1][idx], sphr[2][idx], sphr[3][idx]];
            let qxx = sphr[4][idx];
            let qxy = sphr[5][idx];
            let qxz = sphr[6][idx];
            let qyy = sphr[7][idx];
            let qyz = sphr[8][idx];
            let qzz = sphr[9][idx];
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

    Some((overlap_nonzero, reverse_overlap_nonzero))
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
    dipole: Option<[Array2<Real>; 3]>,
    quadrupole: Option<[Array2<Real>; 6]>,
    hamiltonian: Array2<Real>,
}

#[derive(Debug)]
struct SparseIntegralAccumulator {
    nsh: usize,
    overlap_columns: Vec<Vec<AoShellBlockSpan>>,
    overlap_seen: Vec<bool>,
    multipole_blocks: Vec<SparseMultipoleBlock>,
    multipole_index: Vec<usize>,
}

impl SparseIntegralAccumulator {
    fn new(nsh: usize) -> Self {
        let shell_pair_count = nsh
            .checked_mul(nsh)
            .expect("basis shell-pair index overflow");
        Self {
            nsh,
            overlap_columns: vec![Vec::new(); nsh],
            // A shell-pair span is uniquely identified by (column shell, row shell)
            // after construction, so dense tables avoid hashing every periodic hit.
            overlap_seen: vec![false; shell_pair_count],
            multipole_blocks: Vec::new(),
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
        let mut block = SparseMultipoleBlock::zeroed(span);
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
    /// Distance scaling polynomial [mshell, ntyp]
    pub shpoly: Array2<Real>,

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

impl CoreHamiltonian {
    /// Create a new GFN2-xTB Hamiltonian
    ///
    /// # Arguments
    /// * `structure` - Molecular structure
    /// * `basis` - Basis set
    pub fn new_gfn2(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        // Get unique element types
        let unique_elements = get_unique_elements(structure);
        let ntyp = unique_elements.len().max(1);
        let mshell = basis.max_shell_per_element();

        let params = Gfn2Parameters::default();

        // Allocate arrays
        let mut selfenergy = Array2::zeros((mshell, ntyp));
        let mut kcn = Array2::zeros((mshell, ntyp));
        let kcn_en = Array2::zeros((mshell, ntyp));
        let mut kq1 = Array2::zeros((mshell, ntyp));
        let mut kq2 = Array2::zeros((mshell, ntyp));
        let mut hscale = Array4::zeros((mshell, mshell, ntyp, ntyp));
        let mut shpoly = Array2::zeros((mshell, ntyp));
        let mut rad = Array1::zeros(ntyp);
        let mut refocc = Array2::zeros((mshell, ntyp));
        let mut ksig = Array2::ones((ntyp, ntyp));
        let mut kpi = Array2::ones((ntyp, ntyp));
        let mut kdel = Array2::ones((ntyp, ntyp));

        // Populate parameters from Gfn2Parameters
        for (type_idx, &element) in unique_elements.iter().enumerate() {
            let z = element.atomic_number() as usize;
            rad[[type_idx]] = shell_cutoff_radius(z);

            // Populate selfenergy
            for shell in 0..mshell {
                if shell < params.selfenergy[z].len() {
                    selfenergy[[shell, type_idx]] = params.selfenergy[z][shell];
                }
            }

            // Populate kcn
            for shell in 0..mshell {
                let idx = shell * ntyp + type_idx;
                let ang = basis
                    .cgtos
                    .get(idx)
                    .and_then(|shells| shells.first())
                    .map(|cgto| cgto.angular);
                if let Some(ang) = ang {
                    if shell < basis.nsh_id[type_idx] && ang < params.kcn[z].len() {
                        kcn[[shell, type_idx]] = params.kcn[z][ang];
                    }
                }
            }

            // Populate kq1 and kq2 (charge shifts)
            for shell in 0..mshell {
                if shell < params.kq1[z].len() {
                    kq1[[shell, type_idx]] = params.kq1[z][shell];
                }
                if shell < params.kq2[z].len() {
                    kq2[[shell, type_idx]] = params.kq2[z][shell];
                }
            }

            // Populate shpoly
            for shell in 0..mshell {
                let idx = shell * ntyp + type_idx;
                let ang = basis
                    .cgtos
                    .get(idx)
                    .and_then(|shells| shells.first())
                    .map(|cgto| cgto.angular);
                if let Some(ang) = ang {
                    if shell < basis.nsh_id[type_idx] && ang < params.shpoly[z].len() {
                        shpoly[[shell, type_idx]] = params.shpoly[z][ang];
                    }
                }
            }

            // Populate refocc
            for shell in 0..mshell {
                let idx = shell * ntyp + type_idx;
                let ang = basis
                    .cgtos
                    .get(idx)
                    .and_then(|shells| shells.first())
                    .map(|cgto| cgto.angular);
                if let Some(ang) = ang {
                    if shell < basis.nsh_id[type_idx] && ang < params.refocc[z].len() {
                        refocc[[shell, type_idx]] = params.refocc[z][ang];
                    }
                }
            }

            // Populate hscale (element-element specific)
            for (other_type_idx, &other_element) in unique_elements.iter().enumerate() {
                let other_z = other_element.atomic_number() as usize;

                for shell_i in 0..mshell {
                    for shell_j in 0..mshell {
                        if shell_i < params.hscale[z][other_z].len()
                            && shell_j < params.hscale[z][other_z][shell_i].len()
                        {
                            hscale[[shell_i, shell_j, type_idx, other_type_idx]] =
                                params.hscale[z][other_z][shell_i][shell_j];
                        }
                    }
                }

                // Populate diatomic scaling
                ksig[[type_idx, other_type_idx]] = params.ksig[z][other_z];
                kpi[[type_idx, other_type_idx]] = params.kpi[z][other_z];
                kdel[[type_idx, other_type_idx]] = params.kdel[z][other_z];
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
            rad,
            refocc,
            ksig,
            kpi,
            kdel,
        })
    }

    /// Create a new GFN1-xTB Hamiltonian
    pub fn new_gfn1(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        use crate::xtb::gfn1::Gfn1Parameters;

        // Get unique element types
        let unique_elements = get_unique_elements(structure);
        let ntyp = unique_elements.len().max(1);
        let mshell = basis.max_shell_per_element();

        let params = Gfn1Parameters::default();

        // Allocate arrays
        let mut selfenergy = Array2::zeros((mshell, ntyp));
        let mut kcn = Array2::zeros((mshell, ntyp));
        let kcn_en = Array2::zeros((mshell, ntyp));
        let mut kq1 = Array2::zeros((mshell, ntyp));
        let mut kq2 = Array2::zeros((mshell, ntyp));
        let mut hscale = Array4::zeros((mshell, mshell, ntyp, ntyp));
        let mut shpoly = Array2::zeros((mshell, ntyp));
        let mut rad = Array1::zeros(ntyp);
        let mut refocc = Array2::zeros((mshell, ntyp));
        let mut ksig = Array2::ones((ntyp, ntyp));
        let mut kpi = Array2::ones((ntyp, ntyp));
        let mut kdel = Array2::ones((ntyp, ntyp));

        // Populate parameters from Gfn1Parameters
        for (type_idx, &element) in unique_elements.iter().enumerate() {
            let z = element.atomic_number() as usize;
            rad[[type_idx]] = shell_cutoff_radius(z);

            // Populate selfenergy
            for shell in 0..mshell {
                if shell < params.selfenergy[z].len() {
                    selfenergy[[shell, type_idx]] = params.selfenergy[z][shell];
                }
            }

            // Populate kcn
            for shell in 0..mshell {
                if shell < params.kcn[z].len() {
                    kcn[[shell, type_idx]] = params.kcn[z][shell];
                }
            }

            // Populate kq1 and kq2 (charge shifts)
            for shell in 0..mshell {
                if shell < params.kq1[z].len() {
                    kq1[[shell, type_idx]] = params.kq1[z][shell];
                }
                if shell < params.kq2[z].len() {
                    kq2[[shell, type_idx]] = params.kq2[z][shell];
                }
            }

            // Populate shpoly
            for shell in 0..mshell {
                if shell < params.shpoly[z].len() {
                    shpoly[[shell, type_idx]] = params.shpoly[z][shell];
                }
            }

            // Populate refocc
            for shell in 0..mshell {
                if shell < params.refocc[z].len() {
                    refocc[[shell, type_idx]] = params.refocc[z][shell];
                }
            }

            // Populate hscale (element-element specific)
            for (other_type_idx, &other_element) in unique_elements.iter().enumerate() {
                let other_z = other_element.atomic_number() as usize;

                for shell_i in 0..mshell {
                    for shell_j in 0..mshell {
                        if shell_i < params.hscale[z][other_z].len()
                            && shell_j < params.hscale[z][other_z][shell_i].len()
                        {
                            hscale[[shell_i, shell_j, type_idx, other_type_idx]] =
                                params.hscale[z][other_z][shell_i][shell_j];
                        }
                    }
                }

                // Populate diatomic scaling
                ksig[[type_idx, other_type_idx]] = params.ksig[z][other_z];
                kpi[[type_idx, other_type_idx]] = params.kpi[z][other_z];
                kdel[[type_idx, other_type_idx]] = params.kdel[z][other_z];
            }
        }

        Ok(Self {
            method: CoreMethod::Gfn1,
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
            rad,
            refocc,
            ksig,
            kpi,
            kdel,
        })
    }

    /// Create a new IPEA1-xTB Hamiltonian
    pub fn new_ipea1(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        use crate::xtb::ipea1::Ipea1Parameters;

        // Get unique element types
        let unique_elements = get_unique_elements(structure);
        let ntyp = unique_elements.len().max(1);
        let mshell = basis.max_shell_per_element();

        let params = Ipea1Parameters::default();

        // Allocate arrays
        let mut selfenergy = Array2::zeros((mshell, ntyp));
        let mut kcn = Array2::zeros((mshell, ntyp));
        let kcn_en = Array2::zeros((mshell, ntyp));
        let mut kq1 = Array2::zeros((mshell, ntyp));
        let mut kq2 = Array2::zeros((mshell, ntyp));
        let mut hscale = Array4::zeros((mshell, mshell, ntyp, ntyp));
        let mut shpoly = Array2::zeros((mshell, ntyp));
        let mut rad = Array1::zeros(ntyp);
        let mut refocc = Array2::zeros((mshell, ntyp));
        let mut ksig = Array2::ones((ntyp, ntyp));
        let mut kpi = Array2::ones((ntyp, ntyp));
        let mut kdel = Array2::ones((ntyp, ntyp));

        // Populate parameters from Ipea1Parameters
        for (type_idx, &element) in unique_elements.iter().enumerate() {
            let z = element.atomic_number() as usize;
            rad[[type_idx]] = shell_cutoff_radius(z);

            // Populate selfenergy
            for shell in 0..mshell {
                if shell < params.selfenergy[z].len() {
                    selfenergy[[shell, type_idx]] = params.selfenergy[z][shell];
                }
            }

            // Populate kcn
            for shell in 0..mshell {
                if shell < params.kcn[z].len() {
                    kcn[[shell, type_idx]] = params.kcn[z][shell];
                }
            }

            // Populate kq1 and kq2 (charge shifts)
            for shell in 0..mshell {
                if shell < params.kq1[z].len() {
                    kq1[[shell, type_idx]] = params.kq1[z][shell];
                }
                if shell < params.kq2[z].len() {
                    kq2[[shell, type_idx]] = params.kq2[z][shell];
                }
            }

            // Populate shpoly
            for shell in 0..mshell {
                if shell < params.shpoly[z].len() {
                    shpoly[[shell, type_idx]] = params.shpoly[z][shell];
                }
            }

            // Populate refocc
            for shell in 0..mshell {
                if shell < params.refocc[z].len() {
                    refocc[[shell, type_idx]] = params.refocc[z][shell];
                }
            }

            // Populate hscale (element-element specific)
            for (other_type_idx, &other_element) in unique_elements.iter().enumerate() {
                let other_z = other_element.atomic_number() as usize;

                for shell_i in 0..mshell {
                    for shell_j in 0..mshell {
                        if shell_i < params.hscale[z][other_z].len()
                            && shell_j < params.hscale[z][other_z][shell_i].len()
                        {
                            hscale[[shell_i, shell_j, type_idx, other_type_idx]] =
                                params.hscale[z][other_z][shell_i][shell_j];
                        }
                    }
                }

                // Populate diatomic scaling
                ksig[[type_idx, other_type_idx]] = params.ksig[z][other_z];
                kpi[[type_idx, other_type_idx]] = params.kpi[z][other_z];
                kdel[[type_idx, other_type_idx]] = params.kdel[z][other_z];
            }
        }

        Ok(Self {
            method: CoreMethod::Ipea1,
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
            rad,
            refocc,
            ksig,
            kpi,
            kdel,
        })
    }

    /// Returns true when this Hamiltonian was constructed from GFN2 parameters.
    pub fn is_gfn2(&self) -> bool {
        matches!(self.method, CoreMethod::Gfn2)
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

    pub(crate) fn assemble_hamiltonian_with_shell_selfenergy_ref(
        &self,
        base: Option<&Array2<Real>>,
        integrals: &HamiltonianIntegrals,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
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

        let cutoff = basis.realspace_cutoff(None);
        let cutoff2 = cutoff * cutoff;
        let translations = lattice_translations_for_cutoff(structure, cutoff)?;
        let ntyp_basis = basis.nsh_id.len().max(1);

        // Fortran-style AO Hamiltonian assembly:
        // hij = 0.5 * (self_i + self_j) * hscale * shpoly    for inter-atomic terms
        // hij = 0.5 * (self_i + self_j)                      for onsite terms
        // H(mu,nu) += S(mu,nu) * hij
        for iat in 0..structure.natoms {
            let element_i = structure.elements[iat];
            let type_i = self
                .element_map
                .iter()
                .position(|&e| e == element_i)
                .unwrap_or(0);
            let is = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];
            let pos_i = structure.positions[iat];

            for jat in 0..structure.natoms {
                let element_j = structure.elements[jat];
                let type_j = self
                    .element_map
                    .iter()
                    .position(|&e| e == element_j)
                    .unwrap_or(0);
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
                                let shpoly_i = self.get_shpoly(type_i, local_ish);
                                let shpoly_j = self.get_shpoly(type_j, local_jsh);
                                let rad_i = self.rad[type_i];
                                let rad_j = self.rad[type_j];
                                let rad_sum = (rad_i + rad_j).max(1.0e-12);
                                // Fortran: rr = sqrt(sqrt(r2) / (rad_i + rad_j)) = sqrt(r / (rad_i + rad_j))
                                let rr = (distance / rad_sum).max(0.0).sqrt();
                                let shpoly = (1.0 + shpoly_i * rr) * (1.0 + shpoly_j * rr);
                                hij *= hscale * shpoly;
                            }

                            if hij == 0.0 {
                                continue;
                            }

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
        let translations_vec = lattice_translations_for_cutoff(structure, cutoff)?;
        if let (Some(stats), Some(started)) = (timing.as_deref_mut(), translations_started) {
            stats.translations_time += started.elapsed();
        }
        let mut translations = Array2::zeros((3, translations_vec.len().max(1)));
        for (itr, tr) in translations_vec.iter().enumerate() {
            translations[[0, itr]] = tr[0];
            translations[[1, itr]] = tr[1];
            translations[[2, itr]] = tr[2];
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

        let mut atom_type_indices = Vec::new();
        prepare_atom_type_indices(structure, self, &mut atom_type_indices)?;
        let mut shell_cgto_indices = Vec::new();
        prepare_shell_cgto_indices(basis, &mut shell_cgto_indices)?;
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
                let rr = (distance / (self.rad[type_j] + self.rad[type_i]).max(1.0e-12))
                    .max(0.0)
                    .sqrt();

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
                    let shpoly_i = 1.0 + self.get_shpoly(type_i, local_ish) * rr;
                    let nao_i = basis.nao_sh[ish];

                    for local_jsh in 0..nsh_j {
                        let jsh = js + local_jsh;
                        let se_j = shell_selfenergy
                            .map(|se| se[jsh])
                            .unwrap_or_else(|| self.get_selfenergy(type_j, local_jsh));
                        let hscale = self.get_hscale(type_j, type_i, local_jsh, local_ish);
                        let shpoly_j = 1.0 + self.get_shpoly(type_j, local_jsh) * rr;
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
            dipole,
            quadrupole,
            hamiltonian,
        })
    }

    fn build_h0_dense_reference(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
    ) -> Result<DenseH0Assembly> {
        self.build_h0_dense_reference_impl(structure, basis, shell_selfenergy, None, true, None)
    }

    fn build_h0_dense_reference_without_symmetrize(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
    ) -> Result<DenseH0Assembly> {
        self.build_h0_dense_reference_impl(structure, basis, shell_selfenergy, None, false, None)
    }

    pub(crate) fn build_integrals_and_hamiltonian_fused(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
    ) -> Result<(HamiltonianIntegrals, Array2<Real>)> {
        let mut timing = H0ForwardTimingSummary::from_env();
        let total_started = timing.as_ref().map(|_| Instant::now());
        let mut sparse_accumulator = SparseIntegralAccumulator::new(basis.nsh);
        let dense = self.build_h0_dense_reference_impl(
            structure,
            basis,
            shell_selfenergy,
            Some(&mut sparse_accumulator),
            true,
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
            magnet_density.as_ref().map(|_| pot.vao.column(1).to_vec())
        } else {
            None
        };
        let atom_potentials = build_h0_derivative_atom_potentials(pot, nat);

        let prep_started = timing.as_ref().map(|_| Instant::now());
        prepare_atom_type_indices(structure, self, &mut workspace.atom_type_indices)?;
        prepare_shell_metadata(
            basis,
            self,
            &workspace.atom_type_indices,
            &mut workspace.shell_meta,
        )?;
        if let (Some(stats), Some(started)) = (timing.as_mut(), prep_started) {
            stats.preparation_time += started.elapsed();
        }

        let atom_work = context.atom_work();
        let total_work = context.total_shell_pair_work();
        let ranges = h0_gradient_atom_ranges(atom_work, h0_gradient_thread_count(nat, total_work));
        let collect_timing = timing.is_some();
        let partials = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(ranges.len());
            for range in ranges {
                let vao_magnet = vao_magnet.as_deref();
                let vao_charge = vao_charge.as_slice();
                let atom_type_indices = workspace.atom_type_indices.as_slice();
                let shell_meta = workspace.shell_meta.as_slice();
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
        });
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
                    dcni += dsedcn[ish] * spin_inputs.charge_density[[ii + iao, ii + iao]];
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

/// Spin-resolved density/X-matrix views for Hamiltonian derivatives.
#[derive(Debug, Clone, Copy)]
pub struct HamiltonianSpinInputs<'a> {
    pub charge_density: &'a Array2<Real>,
    pub magnet_density: Option<&'a Array2<Real>>,
    pub charge_xmat: &'a Array2<Real>,
}

impl<'a> HamiltonianSpinInputs<'a> {
    pub fn restricted(density: &'a Array2<Real>, xmat: &'a Array2<Real>) -> Self {
        Self {
            charge_density: density,
            magnet_density: None,
            charge_xmat: xmat,
        }
    }

    pub fn unrestricted(
        charge_density: &'a Array2<Real>,
        magnet_density: &'a Array2<Real>,
        charge_xmat: &'a Array2<Real>,
    ) -> Self {
        Self {
            charge_density,
            magnet_density: Some(magnet_density),
            charge_xmat,
        }
    }
}

/// Reusable scratch for Hamiltonian-gradient kernel and loop metadata.
#[derive(Debug, Clone, Default)]
pub struct HamiltonianGradientWorkspace {
    pub multipole_grad: MultipoleGradH0Workspace,
    atom_type_indices: Vec<usize>,
    shell_meta: Vec<H0ShellMeta>,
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
        std::env::var_os("CTB_DEBUG_H0_FORWARD_TIMING").map(|_| Self::default())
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
        std::env::var_os("CTB_DEBUG_H0_TIMING").map(|_| Self::default())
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

fn h0_gradient_thread_count(nat: usize, total_work: usize) -> usize {
    if nat < 2 || total_work < 20_000 {
        return 1;
    }
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let requested = std::env::var("CTB_H0_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(available);
    let work_limited = (total_work / 20_000).max(1);
    requested.min(available).min(work_limited).min(nat).max(1)
}

fn h0_gradient_atom_ranges(atom_work: &[usize], thread_count: usize) -> Vec<Range<usize>> {
    let nat = atom_work.len();
    let thread_count = thread_count.min(nat).max(1);
    if thread_count == 1 {
        return std::iter::once(0..nat)
            .filter(|range| !range.is_empty())
            .collect();
    }

    let total_work: usize = atom_work.iter().sum();
    let target = total_work.div_ceil(thread_count).max(1);
    let mut ranges = Vec::with_capacity(thread_count);
    let mut start = 0usize;
    let mut work = 0usize;
    for (iat, &atom_cost) in atom_work.iter().enumerate() {
        work += atom_cost;
        let remaining_atoms = nat - iat - 1;
        let remaining_ranges = thread_count - ranges.len() - 1;
        if ranges.len() + 1 < thread_count && work >= target && remaining_atoms >= remaining_ranges
        {
            ranges.push(start..iat + 1);
            start = iat + 1;
            work = 0;
        }
    }
    if start < nat {
        ranges.push(start..nat);
    }
    ranges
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
            basis,
            context,
            atom_type_indices,
            shell_meta,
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
            basis,
            context,
            atom_type_indices,
            shell_meta,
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
struct H0MultipoleGradWorkspaceCache {
    entries: Vec<MultipoleGradH0Workspace>,
}

impl Default for H0MultipoleGradWorkspaceCache {
    fn default() -> Self {
        let count = (MAXL + 1) * (MAXL + 1);
        Self {
            entries: (0..count)
                .map(|_| MultipoleGradH0Workspace::default())
                .collect(),
        }
    }
}

impl H0MultipoleGradWorkspaceCache {
    #[inline]
    fn get_mut(&mut self, angular_j: usize, angular_i: usize) -> &mut MultipoleGradH0Workspace {
        let idx = angular_j * (MAXL + 1) + angular_i;
        &mut self.entries[idx]
    }
}

#[derive(Debug, Clone)]
struct H0MultipoleGradDirectWorkspaceCache {
    entries: Vec<MultipoleGradH0DirectWorkspace>,
}

impl Default for H0MultipoleGradDirectWorkspaceCache {
    fn default() -> Self {
        let count = (MAXL + 1) * (MAXL + 1);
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
        let idx = angular_j * (MAXL + 1) + angular_i;
        &mut self.entries[idx]
    }
}

#[inline]
fn use_direct_h0_derivative_contraction() -> bool {
    std::env::var_os("TBLITE_H0_DERIVATIVE_LEGACY").is_none()
}

#[inline]
fn can_use_direct_h0_derivative_contraction(cgtoj: &Cgto, cgtoi: &Cgto) -> bool {
    cgtoj.angular <= 2 && cgtoi.angular <= 2
}

#[allow(clippy::too_many_arguments)]
fn prepare_h0_direct_weights_with_spin<S: H0SpinContraction>(
    workspace: &mut MultipoleGradH0DirectWorkspace,
    angular_j: usize,
    angular_i: usize,
    spin: &S,
    charge_xmat: &Array2<Real>,
    ii: usize,
    jj: usize,
    nao_i: usize,
    nao_j: usize,
    hij: Real,
) {
    workspace.ensure_dims_from_angular(angular_j, angular_i);
    debug_assert_eq!(workspace.nao_i_stride(), nao_i);
    let (sph_density, sph_dstmp_coeff) = workspace.spherical_weight_buffers_mut();
    for iao in 0..nao_i {
        for jao in 0..nao_j {
            let row = jj + jao;
            let col = ii + iao;
            let ij = jao * nao_i + iao;
            let pij = spin.charge_density_at(row, col);
            let hpij = pij * hij;
            sph_density[ij] = pij;
            sph_dstmp_coeff[ij] =
                spin.overlap_force_at(row, col, pij) + 2.0 * hpij - 2.0 * charge_xmat[[row, col]];
        }
    }
    workspace.back_transform_spherical_weights(angular_j, angular_i);
}

#[allow(clippy::too_many_arguments)]
fn h0_gradient_partial_for_range_with_spin<S: H0SpinContraction>(
    atom_range: Range<usize>,
    h0: &CoreHamiltonian,
    nat: usize,
    basis: &BasisSet,
    context: &HamiltonianDerivativeContext,
    atom_type_indices: &[usize],
    shell_meta: &[H0ShellMeta],
    spin: &S,
    charge_xmat: &Array2<Real>,
    atom_potentials: &H0DerivativeAtomPotentials,
    shell_selfenergy: &[Real],
    dsedcn: &[Real],
    collect_timing: bool,
) -> Result<H0GradientPartial> {
    let mut partial = H0GradientPartial::new(nat, collect_timing);
    let use_direct_contract = use_direct_h0_derivative_contraction();
    let mut multipole_grad_workspaces = H0MultipoleGradWorkspaceCache::default();
    let mut multipole_grad_direct_workspaces = H0MultipoleGradDirectWorkspaceCache::default();

    for iat in atom_range {
        let type_i = atom_type_indices[iat];
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];

        for pair in context.atom_pairs_for_atom(iat) {
            debug_assert_eq!(pair.iat, iat);
            let jat = pair.jat;
            let type_j = atom_type_indices[jat];
            let js = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let vec = pair.vec;
            let r2 = pair.r2;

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

                    if use_direct_contract
                        && can_use_direct_h0_derivative_contraction(cgto_j, cgto_i)
                    {
                        let direct_workspace = multipole_grad_direct_workspaces
                            .get_mut(cgto_j.angular, cgto_i.angular);
                        let contraction_started = collect_timing.then(Instant::now);
                        prepare_h0_direct_weights_with_spin(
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
                    } else {
                        let multipole_grad =
                            multipole_grad_workspaces.get_mut(cgto_j.angular, cgto_i.angular);
                        let kernel_started = collect_timing.then(Instant::now);
                        multipole_grad_cgto_h0_weighted_into(
                            cgto_j,
                            cgto_i,
                            r2,
                            &vec,
                            basis.intcut,
                            vdp_i,
                            vdp_j,
                            vqp_i,
                            vqp_j,
                            multipole_grad,
                        );
                        if let Some(started) = kernel_started {
                            partial.timing.kernel_calls += 1;
                            partial.timing.kernel_time += started.elapsed();
                        }

                        let contraction_started = collect_timing.then(Instant::now);
                        let kernel_slices = h0_weighted_kernel_slices(&multipole_grad);
                        accumulate_shell_pair_weighted_with_spin(
                            &kernel_slices,
                            multipole_grad.nao_i_stride(),
                            spin,
                            charge_xmat,
                            ii,
                            jj,
                            nao_i,
                            nao_j,
                            hij,
                            dhdcni,
                            dhdcnj,
                            &dsv,
                            &mut d_g,
                            &mut dcni,
                            &mut dcnj,
                        );
                        if let Some(started) = contraction_started {
                            partial.timing.contraction_time += started.elapsed();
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
    h0: &CoreHamiltonian,
    out: &mut Vec<usize>,
) -> Result<()> {
    out.clear();
    out.reserve(structure.natoms);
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

struct H0WeightedKernelSlices<'a> {
    stmp: &'a [Real],
    dstmp: [&'a [Real]; 3],
    weighted: [&'a [Real]; 3],
}

fn h0_weighted_kernel_slices(workspace: &MultipoleGradH0Workspace) -> H0WeightedKernelSlices<'_> {
    H0WeightedKernelSlices {
        stmp: &workspace.stmp,
        dstmp: [
            workspace.dstmp_component(0),
            workspace.dstmp_component(1),
            workspace.dstmp_component(2),
        ],
        weighted: [
            workspace.h0_weighted_component(0),
            workspace.h0_weighted_component(1),
            workspace.h0_weighted_component(2),
        ],
    }
}

#[allow(clippy::too_many_arguments)]
trait H0SpinContraction {
    fn charge_density_at(&self, row: usize, col: usize) -> Real;

    fn overlap_force_at(&self, row: usize, col: usize, charge_density: Real) -> Real;
}

struct H0RestrictedSpinContraction<'a> {
    charge_density: &'a Array2<Real>,
    vao_charge: &'a [Real],
}

impl H0SpinContraction for H0RestrictedSpinContraction<'_> {
    #[inline]
    fn charge_density_at(&self, row: usize, col: usize) -> Real {
        self.charge_density[[row, col]]
    }

    #[inline]
    fn overlap_force_at(&self, row: usize, col: usize, charge_density: Real) -> Real {
        -charge_density * (self.vao_charge[row] + self.vao_charge[col])
    }
}

struct H0UnrestrictedSpinContraction<'a> {
    charge_density: &'a Array2<Real>,
    magnet_density: &'a Array2<Real>,
    vao_charge: &'a [Real],
    vao_magnet: &'a [Real],
}

impl H0SpinContraction for H0UnrestrictedSpinContraction<'_> {
    #[inline]
    fn charge_density_at(&self, row: usize, col: usize) -> Real {
        self.charge_density[[row, col]]
    }

    #[inline]
    fn overlap_force_at(&self, row: usize, col: usize, charge_density: Real) -> Real {
        let charge_force = -charge_density * (self.vao_charge[row] + self.vao_charge[col]);
        let magnet_density = self.magnet_density[[row, col]];
        let magnet_force = -magnet_density * (self.vao_magnet[row] + self.vao_magnet[col]);
        charge_force + magnet_force
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_shell_pair_weighted_with_spin<S: H0SpinContraction>(
    kernel: &H0WeightedKernelSlices<'_>,
    nao_i_stride: usize,
    spin: &S,
    charge_xmat: &Array2<Real>,
    ii: usize,
    jj: usize,
    nao_i: usize,
    nao_j: usize,
    hij: Real,
    dhdcni: Real,
    dhdcnj: Real,
    dsv: &[Real; 3],
    d_g: &mut [Real; 3],
    dcni: &mut Real,
    dcnj: &mut Real,
) {
    for iao in 0..nao_i {
        for jao in 0..nao_j {
            let row = jj + jao;
            let col = ii + iao;
            let ij = jao * nao_i_stride + iao;

            let pij = spin.charge_density_at(row, col);
            let hpij = pij * hij;
            let dstmp_coeff =
                spin.overlap_force_at(row, col, pij) + 2.0 * hpij - 2.0 * charge_xmat[[row, col]];
            for dir in 0..3 {
                d_g[dir] += dstmp_coeff * kernel.dstmp[dir][ij]
                    + 2.0 * hpij * kernel.stmp[ij] * dsv[dir]
                    - pij * kernel.weighted[dir][ij];
            }

            *dcni += dhdcni * pij * kernel.stmp[ij];
            *dcnj += dhdcnj * pij * kernel.stmp[ij];
        }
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
    iat: usize,
    jat: usize,
    vec: [Real; 3],
    r2: Real,
}

/// Driver-owned periodic traversal objects for the H0 derivative path.
#[derive(Debug, Clone)]
pub struct HamiltonianDerivativeContext {
    /// Cartesian lattice translation vectors [3, ntrans].
    pub translations: Array2<Real>,
    /// Reduced CSR adjacency map referencing `translations`.
    pub adjacency: AdjacencyList,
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
    let translations = if let Some(ref lattice) = structure.lattice {
        let periodic = periodic_flags(structure.periodic);
        let mut lattice_arr = Array2::zeros((3, 3));
        for row in 0..3 {
            for col in 0..3 {
                lattice_arr[[row, col]] = lattice.vectors[(row, col)];
            }
        }
        get_lattice_points_cutoff(&periodic, lattice_arr.view(), cutoff)?
    } else {
        let mut trans = Array2::zeros((3, 1));
        trans[[0, 0]] = 0.0;
        trans[[1, 0]] = 0.0;
        trans[[2, 0]] = 0.0;
        trans
    };

    let adjacency = AdjacencyList::from_structure_with_cartesian_translations(
        structure,
        &translations,
        cutoff,
        false,
    );
    let (atom_pairs, atom_pair_offsets, atom_work, total_shell_pair_work) =
        build_h0_derivative_atom_pair_traversal(structure, basis, &translations, &adjacency);

    Ok(HamiltonianDerivativeContext {
        translations,
        adjacency,
        atom_pairs,
        atom_pair_offsets,
        atom_work,
        total_shell_pair_work,
    })
}

fn build_h0_derivative_atom_pair_traversal(
    structure: &Structure,
    basis: &BasisSet,
    translations: &Array2<Real>,
    adjacency: &AdjacencyList,
) -> (Vec<H0DerivativeAtomPair>, Vec<usize>, Vec<usize>, usize) {
    let nat = structure.natoms;
    let mut atom_pairs = Vec::new();
    let mut atom_pair_offsets = Vec::with_capacity(nat + 1);
    let mut atom_work = vec![0usize; nat];
    let mut total_shell_pair_work = 0usize;

    for (iat, atom_work_i) in atom_work.iter_mut().enumerate() {
        atom_pair_offsets.push(atom_pairs.len());
        let pos_i = structure.positions[iat];
        let nsh_i = basis.nsh_at[iat];
        let start = adjacency.inl()[iat];
        let end = adjacency.inl()[iat + 1];
        for idx in start..end {
            let jat = adjacency.nlat()[idx];
            if iat == jat {
                continue;
            }
            let itr = adjacency.nltr()[idx];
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

            atom_pairs.push(H0DerivativeAtomPair { iat, jat, vec, r2 });
            let pair_work = nsh_i * basis.nsh_at[jat];
            *atom_work_i += pair_work;
            total_shell_pair_work += pair_work;
        }
    }
    atom_pair_offsets.push(atom_pairs.len());

    (
        atom_pairs,
        atom_pair_offsets,
        atom_work,
        total_shell_pair_work,
    )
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

fn periodic_flags(periodic: PeriodicBoundary) -> [bool; 3] {
    match periodic {
        PeriodicBoundary::None => [false, false, false],
        PeriodicBoundary::Chain => [true, false, false],
        PeriodicBoundary::Slab => [true, true, false],
        PeriodicBoundary::Bulk => [true, true, true],
    }
}

fn lattice_translations_for_cutoff(structure: &Structure, cutoff: Real) -> Result<Vec<[Real; 3]>> {
    let Some(lattice) = structure.lattice.as_ref() else {
        return Ok(vec![[0.0, 0.0, 0.0]]);
    };

    let periodic = periodic_flags(structure.periodic);
    if !periodic.iter().any(|&p| p) {
        return Ok(vec![[0.0, 0.0, 0.0]]);
    }

    let lat = Array2::from_shape_vec(
        (3, 3),
        vec![
            lattice.vectors[(0, 0)],
            lattice.vectors[(0, 1)],
            lattice.vectors[(0, 2)],
            lattice.vectors[(1, 0)],
            lattice.vectors[(1, 1)],
            lattice.vectors[(1, 2)],
            lattice.vectors[(2, 0)],
            lattice.vectors[(2, 1)],
            lattice.vectors[(2, 2)],
        ],
    )
    .map_err(|e| {
        Error::InvalidInput(format!("invalid lattice shape for translation setup: {e}"))
    })?;

    let trans = get_lattice_points_cutoff(&periodic, lat.view(), cutoff)?;
    let mut out = Vec::with_capacity(trans.ncols());
    for i in 0..trans.ncols() {
        out.push([trans[[0, i]], trans[[1, i]], trans[[2, i]]]);
    }
    Ok(out)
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
    use mctc::data::atomic_radius;
    use mctc::io::{read_structure, CoordinateUnit, Element, Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};
    use ndarray::Array2;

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
    fn test_hamiltonian_derivative_context_preserves_column_lattice_vectors() {
        let structure = Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)])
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
        for itr in 0..ctx.translations.ncols() {
            let tx = ctx.translations[[0, itr]];
            let ty = ctx.translations[[1, itr]];
            let tz = ctx.translations[[2, itr]];
            has_pos_a |= (tx - 2.0).abs() < 1.0e-12 && ty.abs() < 1.0e-12 && tz.abs() < 1.0e-12;
            has_neg_a |= (tx + 2.0).abs() < 1.0e-12 && ty.abs() < 1.0e-12 && tz.abs() < 1.0e-12;
            has_wrong_a |=
                (tx - 2.0).abs() < 1.0e-12 && (ty - 0.5).abs() < 1.0e-12 && tz.abs() < 1.0e-12;
        }
        assert!(has_pos_a);
        assert!(has_neg_a);
        assert!(!has_wrong_a);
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
        h0.build_h0_dense_reference_impl(&structure, &basis, None, None, false, Some(&mut timing))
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
        let mut block = SparseMultipoleBlock::zeroed(span);

        block.add_dipole_value(0, 0, 0, 1.5);
        block.add_dipole_value(0, 0, 0, -0.25);
        block.add_dipole_value(2, 1, 1, 3.0);
        block.add_quadrupole_value(4, 1, 0, -2.5);
        block.add_quadrupole_value(4, 1, 0, 0.5);

        assert!((block.dipole_value(0, 0, 0) - 1.25).abs() < 1.0e-12);
        assert!((block.dipole_value(2, 1, 1) - 3.0).abs() < 1.0e-12);
        assert!((block.quadrupole_value(4, 1, 0) + 2.0).abs() < 1.0e-12);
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
        let mut blocks = vec![SparseMultipoleBlock::zeroed(span)];
        blocks[0].add_dipole_value(0, 0, 0, 2.0);

        finalize_multipole_blocks(3, &mut blocks);

        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].span, span);
        assert_eq!(blocks[0].reverse_block, None);
        assert!((blocks[0].dipole_value(0, 0, 0) - 2.0).abs() < 1.0e-12);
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
        let mut blocks = vec![SparseMultipoleBlock::zeroed(span)];
        blocks[0].add_dipole_value(1, 1, 0, -3.0);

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
        let mut blocks = vec![
            SparseMultipoleBlock::zeroed(forward_span),
            SparseMultipoleBlock::zeroed(reverse_span),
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
        let mut blocks = vec![SparseMultipoleBlock::zeroed(span)];
        blocks[0].add_dipole_value(1, 1, 0, -3.0);

        finalize_multipole_blocks(3, &mut blocks);
        let overlap_shells = ShellColumnIndex::from_columns(vec![vec![], vec![], vec![]]);
        let multipole_shells = build_multipole_shell_index(3, &blocks);
        let multipole_fock_shells = build_multipole_fock_index(3, &blocks);
        let integrals = HamiltonianIntegrals {
            overlap: Array2::zeros((6, 6)),
            overlap_shells,
            multipole_blocks: blocks,
            multipole_shells,
            multipole_fock_shells,
        };

        let cache = SparseIntegralKernelCache::from_integrals(&integrals);
        let shell2_refs = cache.multipole_fock_refs(2);
        assert_eq!(shell2_refs.len(), 1);
        let reflected = shell2_refs[0];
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
