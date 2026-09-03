//! Method-neutral sparse Hamiltonian integral storage and traversal caches.
//!
//! This module owns the prepared overlap/multipole representation consumed by
//! SCF, wavefunction projection, and method adapters. Method modules construct
//! and transform these values through inherent implementations, while the data
//! contract remains independent of xTB and CEH implementation namespaces.

use crate::basis::BasisSet;
use mctc::env::Real;
use ndarray::Array2;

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
    pub(crate) fn from_columns(columns: Vec<Vec<T>>) -> Self {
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

    pub(crate) fn offset_count(&self) -> usize {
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
    pub(crate) value_start: usize,
}

impl SparseMultipoleBlock {
    pub(crate) fn zeroed(span: AoShellBlockSpan, values: &mut Vec<Real>) -> Self {
        let value_start = values.len();
        values.resize(value_start + Self::value_len_for_span(span), 0.0);
        Self {
            span,
            reverse_block: None,
            value_start,
        }
    }

    pub(crate) fn from_component_arrays(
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

    pub(crate) fn value_len_for_span(span: AoShellBlockSpan) -> usize {
        9 * span.nrows * span.ncols
    }

    pub(crate) fn block_len(&self) -> usize {
        self.span.nrows * self.span.ncols
    }

    #[inline]
    pub(crate) fn component_index(
        &self,
        component: usize,
        row_offset: usize,
        col_offset: usize,
    ) -> usize {
        component * self.block_len() + row_offset * self.span.ncols + col_offset
    }

    #[inline]
    pub(crate) fn value_index(
        &self,
        component: usize,
        row_offset: usize,
        col_offset: usize,
    ) -> usize {
        self.value_start + self.component_index(component, row_offset, col_offset)
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn add_dipole_value(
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
    pub(crate) fn add_quadrupole_value(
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
    pub(crate) fn add_multipole_values(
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
    pub(crate) multipole_values: Vec<Real>,
    /// Multipole block indices keyed by AO-column shell.
    pub multipole_shells: ShellColumnIndex<usize>,
    /// Multipole traversal refs keyed by AO-column shell for sparse Fock assembly.
    pub multipole_fock_shells: ShellColumnIndex<MultipoleFockRef>,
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
            if let Some(span) = integrals.overlap_shells.column(col_shell).first() {
                overlap_columns[col_shell] = Some(SparseShellColumnDescriptor {
                    col_shell,
                    col_start: span.col_start,
                    ncols: span.ncols,
                });
            }
        }

        let mut multipole_columns = vec![None; integrals.multipole_shells.len()];
        for col_shell in 0..integrals.multipole_shells.len() {
            let block_ids = integrals.multipole_shells.column(col_shell);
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
        let layout = basis.layout();
        debug_assert!(layout.is_consistent());
        Self::from_layout(
            layout.ao_to_shell,
            layout.ao_to_atom,
            nsh,
            nat,
            nat,
            layout.nao,
        )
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
